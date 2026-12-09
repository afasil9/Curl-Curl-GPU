"""Curl-curl + mass bilinear form on degree-1 Nedelec (AMS coarse matrix), plus load/error forms per finest degree.

FFCx compiles this file into curlcurl.c / curlcurl.h (see CMakeLists.txt). The element must
match the one main.cpp uses for level 0 (N1E, degree 1, legendre variant), otherwise
dolfinx::fem::create_form rejects the function space.
"""

import basix
from basix.ufl import element
from ufl import FunctionSpace, Mesh, TestFunction, TrialFunction, curl, dx, inner
from ufl import Coefficient, Constant, SpatialCoordinate, as_vector, pi, sin

e = element("N1curl", "tetrahedron", 1, lagrange_variant=basix.LagrangeVariant.legendre)
mesh = Mesh(element("Lagrange", "tetrahedron", 1, shape=(3,)))
V = FunctionSpace(mesh, e)

u = TrialFunction(V)
v = TestFunction(V)

alpha = Constant(mesh)
beta = Constant(mesh)

a = alpha * inner(curl(u), curl(v)) * dx + beta * inner(u, v) * dx

x = SpatialCoordinate(mesh)
u_ex = as_vector((sin(pi*x[1])*sin(pi*x[2]),
                  sin(pi*x[0])*sin(pi*x[2]),
                  sin(pi*x[0])*sin(pi*x[1])))

f = curl(alpha*curl(u_ex)) + beta * u_ex

forms = [a]

FINE_DEGREES = range(2, 6)
for k in FINE_DEGREES:
    Vk = FunctionSpace(mesh, element("N1curl", "tetrahedron", k, lagrange_variant=basix.LagrangeVariant.legendre))
    uh = Coefficient(Vk)                                                           # the computed solution
    globals()[f"uh_p{k}"] = uh
    globals()[f"L_p{k}"] = inner(f, TestFunction(Vk)) * dx                         # load vector b_i = ∫ f·φ_i
    globals()[f"M_L2_p{k}"] = inner(uh - u_ex, uh - u_ex) * dx                     # ‖u_h − u‖²
    globals()[f"M_curl_p{k}"] = inner(curl(uh - u_ex), curl(uh - u_ex)) * dx       # ‖curl(u_h − u)‖²
    forms += [globals()[f"L_p{k}"], globals()[f"M_L2_p{k}"], globals()[f"M_curl_p{k}"]]
    # Dirichlet data: u_ex at the degree-k interpolation points. FFCx names each expression after
    # its variable, so every degree needs its own (all named u_ex would collide).
    globals()[f"uD_p{k}"] = as_vector([u_ex[i] for i in range(3)])
del uh

# Interpolate u_ex into degree-k N1curl in C++: create_expression + fem::interpolate (main.cpp)
expressions = [(globals()[f"uD_p{k}"],
                element("N1curl", "tetrahedron", k,
                        lagrange_variant=basix.LagrangeVariant.legendre).basix_element.points)
               for k in FINE_DEGREES]
