#%%
import basix
import numpy as np
import scipy.sparse as sp
from basix import CellType, ElementFamily, LagrangeVariant
from dolfinx import mesh, fem
from mpi4py import MPI
import ufl
from dolfinx.fem import form, assemble_matrix
from dolfinx.fem.petsc import interpolation_matrix, discrete_gradient
from numpy.linalg import norm
import cupy as cp

def curlcurl_reference_matrix(element, quadrature_degree=2):

    """Computes reference matrix over a reference tet
    (12, ndofs, ndofs) where 12 is the number of coefficients for the Piola map. The first 6 are for the curl-curl part, the last 6 are for the mass part."""
    pts, wts = basix.make_quadrature(element.cell_type, quadrature_degree)

    tab = element.tabulate(1, pts) #Evaluate the element basis functions and their first derivatives at the quadrature points.
    phi = tab[0] # Undifferentiated basis functions
    dx, dy, dz = tab[1], tab[2], tab[3]
    curl = np.stack(
        [
            dy[..., 2] - dz[..., 1],
            dz[..., 0] - dx[..., 2],
            dx[..., 1] - dy[..., 0],
        ],
        axis=-1,
    )

    mass_matrix = np.einsum("q,qia,qjb->abij", wts, phi, phi)
    stiffness_matrix = np.einsum("q,qia,qjb->abij", wts, curl, curl)

    # 3x3 Tensor is symmetric 
    SYM = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]

    out = []
    for src in (mass_matrix, stiffness_matrix):
        for a, b in SYM:
            out.append(src[a, b] if a == b else src[a, b] + src[b, a])
    return np.ascontiguousarray(np.array(out))


def permutation_classes(mesh):
    """(class index per cell, unique permutation codes). uniq gives the permutation class codes for each cell, and cls gives the index of the class for each cell.
    For cell(c) clas[c] = k means that cell c belongs to the k-th permutation class, and uniq[k] gives the unique permutation code for that class."""
    mesh.topology.create_cell_permutations()
    perm = mesh.topology.get_cell_permutation_info()
    uniq, cls = np.unique(perm, return_inverse=True)
    return cls.astype(np.int32), uniq.astype(np.uint32)



def dense_transform(V, which, uperms):
    """Function returns the transformation matrices for each cell.
    A_cell = T · (reference matrix) · Tᵗ. Transformation Matrix is given via basix."""

    dof_dim = V.dofmap.list.shape[1] # Number of dofs per cell
    out = np.empty((len(uperms), dof_dim, dof_dim))
    element = V.element

    if which == "I" or not element.needs_dof_transformations:
        out[:] = np.eye(dof_dim)
        return out

    fn = {
        "T": element.T_apply,
        "Tt": element.Tt_apply,
        "Tt_inv": element.Tt_inv_apply,
    }[which]

    for k, p in enumerate(uperms):
        buf = np.ascontiguousarray(np.eye(dof_dim))
        fn(buf.reshape(-1), np.array([p], dtype=np.uint32), dof_dim)
        out[k] = buf
    return out

def piola_map(mesh):
    """Compute the coefficients for each cell, which are used to transform the reference matrix to the actual cell matrix. Jacobian is constant as we are using affine tetrahedra.
    12 coefficients per cell: 6 for the curl-curl part, 6 for the mass part."""
    v = mesh.geometry.x[mesh.geometry.dofmaps[0]] # Physical coords, shape is (n_cells, nodes per cell, dim)
    e0 = v[:, 1] - v[:, 0]
    e1 = v[:, 2] - v[:, 0]
    e2 = v[:, 3] - v[:, 0]

    J = np.stack([e0, e1, e2], axis=-1)
    detJ = np.abs(np.linalg.det(J))
    Jinv = np.linalg.inv(J)

    G = np.einsum("cab,cdb->cad", Jinv, Jinv) # G = inv(J) times inv(J) transposed
    H = np.einsum("cba,cbd->cad", J, J) # H = J transposed times J

    coef = np.empty((len(J), 12))
    SYM = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    for k, (a, b) in enumerate(SYM):
        coef[:, k]     = detJ * G[:, a, b]
        coef[:, k + 6] = H[:, a, b] / detJ
    return coef

def fold_interpolation(V_src, V_dst, element_src, element_dst, uperms):
    """
        B_folded[p] = Td_p · B_ref · Ts_p. These create a small cell matrices for each permutation class.
        The actual cell matrices are then given by B_cell[c] = B_folded[clas[c]].            
    """

    B_ref_cell = np.ascontiguousarray(basix.compute_interpolation_operator(element_src, element_dst))
    Ts = dense_transform(V_src, "Tt", uperms) 
    Td = dense_transform(V_dst, "Tt_inv", uperms)

    return np.einsum("pdi,ij,pjs->pds", Td, B_ref_cell, Ts, optimize=True)


def discrete_gradient_reference_matrix(element_h1, element_curl):

    pts = element_curl.points # Nédélec interpolation points
    nq, tdim = pts.shape
    tab = element_h1.tabulate(1, pts) 
    dphi = tab[1:, :, :, 0].reshape(tdim * nq, -1)   # (tdim*nq, n0)
    ref_mat = element_curl.interpolation_matrix @ dphi
    return ref_mat


def fold_discrete_gradient(V_lagrange, V_nedelec, element_lagrange, element_nedelec, uperms):
    # Step 1: reference-cell matrix, shape (140, 56)
    G_ref = discrete_gradient_reference_matrix(element_lagrange, element_nedelec)

    # Step 2: transformation matrices, one per class
    Ts = dense_transform(V_lagrange, "Tt", uperms)      # shape (n_classes, 56, 56)
    Td = dense_transform(V_nedelec, "Tt_inv", uperms)   # shape (n_classes, 140, 140)

    # Step 3: for each class, sandwich G_ref between its two transformations
    n_classes = len(uperms)
    G_folded = np.zeros((n_classes, G_ref.shape[0], G_ref.shape[1]))   # (n_classes, 140, 56)

    for p in range(n_classes):
        G_folded[p] = Td[p] @ G_ref @ Ts[p]    # (140,140) @ (140,56) @ (56,56) → (140,56)

    return G_folded


def boundary_dof_mask(V):
    """Gives an array 0s and 1s"""
    msh = V.mesh
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    facets = mesh.exterior_facet_indices(msh.topology)
    bdofs = fem.locate_dofs_topological(V, tdim - 1, facets)

    mask = np.zeros(V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts)
    #Identify all the dofs on the boundary
    mask[bdofs] = 1
    return mask

class TransferOperator:
    def __init__(self, V_src, V_dst, element_src, element_dst, uperms):
        self.V_src = V_src
        self.V_dst = V_dst
        self.element_src = element_src
        self.element_dst = element_dst
        self.uperms = uperms
        self.clas, _ = permutation_classes(V_src.mesh)
        self.B_folded = fold_interpolation(V_src, V_dst, element_src, element_dst, uperms)
        self.n_src = V_src.dofmap.index_map.size_local
        self.n_dst = V_dst.dofmap.index_map.size_local
        dofmap_src = V_src.dofmap.list           # (n_cells, dofs per cell in V_src)
        dofmap_dst = V_dst.dofmap.list           # (n_cells, dofs per cell in V_dst)

        # Need to identify the cells that share a dof. Flatten the dofmap, identify the the uniq
        flat_dof = dofmap_dst.ravel()
        scale = np.bincount(flat_dof,minlength=self.n_dst)[:self.n_dst]

        self.B_folded = cp.asarray(self.B_folded)
        self.clas = cp.asarray(self.clas)
        self.dofmap_src = cp.asarray(dofmap_src)
        self.dofmap_dst = cp.asarray(dofmap_dst)
        self.scale = cp.asarray(scale)

        self.interior_src = cp.asarray(1.0 - boundary_dof_mask(V_src)[:self.n_src]) #0 in array give bdofs
        self.interior_dst = cp.asarray(1.0 - boundary_dof_mask(V_dst)[:self.n_dst])

    def prolong(self, x):

        x = cp.asarray(x)
        xin = self.interior_src * x
        y_cell = cp.einsum("ijk,ik->ij", self.B_folded[self.clas], xin[self.dofmap_src], optimize=True)
        # y_cell shape is (ncells, dofs per cell in V_dst), and its local.
        
        # Scatter add
        y = cp.bincount(self.dofmap_dst.ravel(), weights=y_cell.ravel(), minlength=self.n_dst)
        
        # Only keep the owned dofs, not the ghosts
        y_scat = y[:self.n_dst] / self.scale
        return y_scat * self.interior_dst


    def restrict(self, x):

        x = cp.asarray(x)
        xin = self.interior_dst * x
        xs = xin / self.scale

        y_cell = cp.einsum("ijk,ij->ik", self.B_folded[self.clas], xs[self.dofmap_dst], optimize=True)

        # Scatter add
        y = cp.bincount(self.dofmap_src.ravel(), weights=y_cell.ravel(), minlength=self.n_src)

        y_scat = y[:self.n_src]
        return y_scat * self.interior_src


def apply_transfer(x, V_src, V_dst, B_folded, clas):
    """Calculate y = B @ x without explicitly constructing B."""

    dofmap_src = V_src.dofmap.list
    dofmap_dst = V_dst.dofmap.list

    # i = cell, j = dof per cell in V_dst, k = dof per cell in V_src
    y_cell = np.einsum("ijk,ik->ij", B_folded[clas], x[dofmap_src], optimize=True)

    nd = V_dst.dofmap.index_map.size_local
    mult = np.bincount(dofmap_dst.ravel(), minlength=nd)[:nd].astype(float)
    y = np.bincount(dofmap_dst.ravel(), weights=y_cell.ravel(), minlength=nd)
    return y[:nd] / mult


def apply_transfer_transpose(x, V_src, V_dst, B_folded, clas):
    """Transpose of apply transfer. Going from high order to low order. Restriction operator."""
    
    dofmap_src = V_src.dofmap.list # (number of cells, dofs per cell)
    dofmap_dst = V_dst.dofmap.list

    n_src = V_src.dofmap.index_map.size_local
    n_dst = V_dst.dofmap.index_map.size_local

    mult = np.bincount(dofmap_dst.ravel(), minlength=n_dst)[:n_dst].astype(float)
    xs = x / mult

    # bincount will tell us how many times each dof appears across all the cells. For shared dofs, we need to divide by the number of times they appear.

    y_cell = np.einsum("ijk,ij->ik", B_folded[clas], xs[
        dofmap_dst
    ], optimize=True)

    y = np.bincount(dofmap_src.ravel(), weights=y_cell.ravel(), minlength=n_src)[:n_src]

    return y


class CurlCurlMatFree:
    """Matrix free operator for curl-curl + mass. This is a linear operator that can be used with Krylov solvers."""

    def __init__(self, V, folded_ref, cell_coef, clas, dofmap):
        self.V = V
        self.folded_ref = folded_ref
        self.cell_coef = cell_coef
        self.clas = clas
        self.dofmap = dofmap
        self.ndofs = V.dofmap.index_map.size_local
        self.n_classes = len(folded_ref)

        self.cells_in_class = [
            np.flatnonzero(clas == k) for k in range(self.n_classes)
        ]
        self.dofs_in_class = [dofmap[cells] for cells in self.cells_in_class]
        self.coef_in_class = [cell_coef[cells] for cells in self.cells_in_class]
        self.diag_ref = np.einsum("pkaa->pka", folded_ref)

        # Converts the numpy to cupy arrays for GPU computation
        self.folded_ref = cp.asarray(self.folded_ref)
        self.diag_ref = cp.asarray(self.diag_ref)
        self.dofs_in_class = [cp.asarray(d) for d in self.dofs_in_class]
        self.coef_in_class = [cp.asarray(c) for c in self.coef_in_class]

        self.boundary = cp.asarray(boundary_dof_mask(V)[:self.ndofs])
        self.interior = 1.0 - self.boundary


    def matvec(self, x):
        """y = A x, without ever forming A (or even A_cell)."""
        x = cp.asarray(x)
        x_in = self.interior * x
        y = cp.zeros(self.ndofs)
        for k in range(self.n_classes):
            dofs = self.dofs_in_class[k]
            x_local = x_in[dofs]

            folded_x = cp.einsum("kab,cb->cka", self.folded_ref[k], x_local,
                                 optimize=True)
            y_local = cp.einsum("ck,cka->ca", self.coef_in_class[k], folded_x,
                                optimize=True)

            y += cp.bincount(dofs.ravel(), weights=y_local.ravel(),
                             minlength=self.ndofs)
        # zero boundary rows, then identity on boundary rows
        return self.interior * y + self.boundary * x
    
    def diagonal(self):
        d = cp.zeros(self.ndofs)
        for k in range(self.n_classes):
            dofs = self.dofs_in_class[k]
            d_local = cp.einsum("ck,ka->ca", self.coef_in_class[k],
                                self.diag_ref[k], optimize=True)
            d += cp.bincount(dofs.ravel(), weights=d_local.ravel(),
                             minlength=self.ndofs)
        # interior diagonal as before, 1 on boundary (identity rows)
        return self.interior * d + self.boundary

def rel(a, b):
    if isinstance(a, np.ndarray):
        a = cp.asarray(a)
    if isinstance(b, np.ndarray):
        b = cp.asarray(b)
    return np.linalg.norm(a - b) / np.linalg.norm(b)


if __name__ == "__main__":
    n = 16
    msh = mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n)
    cell_coef = piola_map(msh)
    clas, uperms = permutation_classes(msh)

    def create_nedelec_elem(p):
        return basix.create_element(ElementFamily.N1E, CellType.tetrahedron, p,
                                    lagrange_variant=LagrangeVariant.legendre)

    p = 1
    elem1 = create_nedelec_elem(p)
    V1 = fem.functionspace(msh, basix.ufl.wrap_element(elem1))

    refs1 = curlcurl_reference_matrix(elem1, quadrature_degree=2 * p + 2)
    T1 = dense_transform(V1, "T", uperms)
    Tt1 = dense_transform(V1, "Tt", uperms)
    folded_ref1 = np.einsum("pai,kij,pjb->pkab", T1, refs1, Tt1, optimize=True)

    A1 = CurlCurlMatFree(V1, folded_ref1, cell_coef, clas, V1.dofmap.list)

    u, v = ufl.TrialFunction(V1), ufl.TestFunction(V1)
    a1 = form((ufl.inner(ufl.curl(u), ufl.curl(v)) + ufl.inner(u, v)) * ufl.dx)

    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)
    bfacets = mesh.exterior_facet_indices(msh.topology)
    bc1 = fem.dirichletbc(fem.Function(V1), fem.locate_dofs_topological(V1, tdim - 1, bfacets))

    A1_assem = assemble_matrix(a1, bcs=[bc1])
    A1_assem.scatter_reverse()
    A1_sp = A1_assem.to_scipy()

    x = np.random.default_rng(0).standard_normal(A1.ndofs)
    print("matvec:  ", rel(A1.matvec(x), A1_sp @ x))
    print("diagonal:", rel(A1.diagonal(), A1_sp.diagonal()))

    elem2 = create_nedelec_elem(2)
    V2 = fem.functionspace(msh, basix.ufl.wrap_element(elem2))
    u1 = fem.Function(V1)
    u1.x.array[:] = x
    u2 = fem.Function(V2)
    u2.interpolate(u1)

    P12 = TransferOperator(V1, V2, elem1, elem2, uperms)
    print("prolong: ", rel(P12.prolong(x), u2.x.array * P12.interior_dst.get()))
