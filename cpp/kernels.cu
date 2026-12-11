#include <stdio.h>
#include "kernels.h"
#include <cstdlib>


void checkcuda(cudaError_t result, const char* file, int line)
{
    if (result != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s:%d: %s\n", file, line, cudaGetErrorString(result));
        exit(EXIT_FAILURE);
    }
}

#define CUDA_CHECK(call) checkcuda((call), __FILE__, __LINE__)


// y = Ax
__global__ void matvec_kernel(level_gpu L, const double* x, double* y){
    // Thread index
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // printf("Thread %d: blockIdx.x = %d, blockDim.x = %d, threadIdx.x = %d\n", i, blockIdx.x, blockDim.x, threadIdx.x);

    // Perform matrix-vector multiplication for this thread per cell
    // Total threads required = n_cells * number of dofs per cell

    if (i < L.n_cells * L.nd) {
        int cell = i / L.nd; // which cell
        int dof = i % L.nd;  // which row in that cell
        int p = L.clas[cell];

        double sum = 0.0;
        
        // L.dofmap is a flat array of size (ncells * nd). Need to access the dofs for each cell
        // such that dofs[0] starts at cell 0 and dofs[1] starts at cell 1 local dofs.
        // Address of dofs should start at dof 0 of each cell.
        const std::int32_t* dofs = L.dofmap + cell * L.nd;
        // Each cell has 12 coefficients.
        const double* coeffs = L.coeffs + cell * 12;

        // folded = n_classes, 12, nd , nd -> 1D array. Folded[0] is class p row 0 col 1.
        const double* folded = L.folded + p * 12 * L.nd * L.nd;

        // Coeffs[k] * Tp R[k] Tp^t
        // Skip classes are nd * nd. Skipping rows is rowidx * nd, col is j.
        #pragma unroll 4

        for (int j = 0; j < L.nd; ++j){
            const int dofj = dofs[j];
            const double xj = (1 - L.bc_mask[dofj]) * x[dofj];
            double a = 0.0;
            for (int k = 0; k < 12; ++k){
                a += coeffs[k] * folded[k * L.nd * L.nd + j * L.nd + dof];
            }
            sum += a * xj;
        }

        // Sum calculates locally so we need to map it gloablly.
        atomicAdd(&y[dofs[dof]], sum); // Use atomicAdd to avoid race conditions when multiple threads write to the same location

    }

}

__global__ void matvec_bc_kernel(level_gpu L, const double* x, double* y){
    // Thread index
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < L.ndofs) {
        // Apply boundary conditions: y[i] = 0 if bc_mask[i] == 1
        if (L.bc_mask[i] == 1) {
            y[i] = x[i];
        }
    }
}

__global__ void prolongation(const level_gpu L_low, const level_gpu L_high, const double* x_low, double* y_high, const double* interp){
    // Thread index
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread does one row * vector multiplcation

    if (i < L_high.n_cells * L_high.nd) {
        int cell = i / L_high.nd;
        int row = i % L_high.nd;
        int p = L_high.clas[cell];

        const std::int32_t* dofs_high = L_high.dofmap + cell * L_high.nd;
        const std::int32_t* dofs_low = L_low.dofmap + cell * L_low.nd;

        const double* M = interp + p * L_high.nd * L_low.nd;

        double sum = 0.0;
        for (int j = 0; j < L_low.nd; ++j) {
            int g = dofs_low[j];
            sum += M[row * L_low.nd + j] * (1.0 - L_low.bc_mask[g]) * x_low[g];
        }

        // Need to scale by inv_mult

        sum *= (1.0 - L_high.bc_mask[dofs_high[row]]) * L_high.inv_mult[dofs_high[row]];

        atomicAdd(&y_high[dofs_high[row]], sum);
    }
}


__global__ void restriction(const level_gpu L_low, const level_gpu L_high, const double* x_high, double* y_low, const double* interp){
    // Thread index
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < L_low.n_cells * L_low.nd) {
        int cell = i / L_low.nd;
        int col = i % L_low.nd;
        int p = L_low.clas[cell];

    
        const std::int32_t* dofs_high = L_high.dofmap + cell * L_high.nd;
        const std::int32_t* dofs_low = L_low.dofmap + cell * L_low.nd;

        // M is pointer to cell whole matrix for class p. It points to the first entry of the interpolation matrix.

        //            col=0   col=1   ...  col=19
        //    row 0  [ M[0]    M[1]    ...  M[19]  ]
        //    row 1  [ M[20]   M[21]   ...  M[39]  ]
        //    row 2  [ M[40]   M[41]   ...  M[59]  ]
        
        // For restriction, we need to multiply column with x.

        const double* M = interp + p * L_high.nd * L_low.nd;

        double sum = 0.0;
        for (int j = 0; j < L_high.nd; ++j) {
            int g = dofs_high[j];
            sum += M[j * L_low.nd + col] * (1.0 - L_high.bc_mask[g]) * L_high.inv_mult[g] * x_high[g];
        }

        sum *= (1.0 - L_low.bc_mask[dofs_low[col]]);

        atomicAdd(&y_low[dofs_low[col]], sum);
    }
    // Each thread does one row * vector multiplcation
}

//hiptmair_smooth(r):
    //step 1: z = ω · D_e⁻¹ · r
    //step 2: w = r − A z
    //step 3: t = ω · D_n⁻¹ · Gᵀ w
    //step 4: z = z + G t

__global__ void scale(double a, const double* x, double* y, const double* d, int n)
{
    // For hiptmair smoother, we need to scale:
    //z  = ω · D_e⁻¹ · r
    // Thread index

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] * d[i];
    }
}

__global__ void subtract(const double* x, double* y, int n)
{
    // Az is computed in matvec r - w, where w = Az

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = x[i] - y[i];
    }
}

__global__ void add(const double* x, double* y, int n)
{
    // z = z + G t
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = x[i] + y[i];
    }
}


void launch_hiptmair(const hiptmair_gpu& gpu, const double* r, double* z, void* stream)
{
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int threads_per_block = 256;
    const int n_curl = gpu.N1_curl->ndofs;   // size of r, z, w
    const int n_h1   = gpu.H1->ndofs;        // size of t
    int n_blocks          = (n_curl + threads_per_block - 1) / threads_per_block;
    int n_blocks_Lagrange = (n_h1 + threads_per_block - 1) / threads_per_block;

    // Step 1: z = ω · D_e⁻¹ · r
    scale<<<n_blocks, threads_per_block, 0, s>>>(gpu.omega, r, z, gpu.D_e_inv, n_curl);
    CUDA_CHECK(cudaGetLastError());

    // Step 2: w = r − A z
    launch_matvec_bc(*gpu.N1_curl, z, gpu.w, s);
    subtract<<<n_blocks, threads_per_block, 0, s>>>(r, gpu.w, n_curl);
    CUDA_CHECK(cudaGetLastError());

    // Step 3: t = ω · D_n⁻¹ · Gᵀ w
    launch_restriction_kernel(*gpu.H1, *gpu.N1_curl, gpu.w, gpu.t, gpu.G, s);
    scale<<<n_blocks_Lagrange, threads_per_block, 0, s>>>(gpu.omega, gpu.t, gpu.t, gpu.D_n_inv, n_h1);
    CUDA_CHECK(cudaGetLastError());

    // Step 4: z = z + G t   (G t goes into w first: the transfer launcher zeroes its output)
    launch_prolongation_kernel(*gpu.H1, *gpu.N1_curl, gpu.t, gpu.w, gpu.G, s);
    add<<<n_blocks, threads_per_block, 0, s>>>(gpu.w, z, n_curl);
    CUDA_CHECK(cudaGetLastError());
}




void launch_restriction_kernel(const level_gpu L_low, const level_gpu L_high, const double* x_high, double* y_low, const double* interp, void* stream){
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int threads_per_block = 256;

    CUDA_CHECK(cudaMemsetAsync(y_low, 0, sizeof(double) * L_low.ndofs, s));

    // Transfer data
    int n_threads = L_low.n_cells * L_low.nd;
    int n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
    restriction<<<n_blocks, threads_per_block, 0, s>>>(L_low, L_high, x_high, y_low, interp);
    CUDA_CHECK(cudaGetLastError());
}

const void* device_copy(const void* host, std::size_t bytes)
{
    void* device;
    CUDA_CHECK(cudaMalloc(&device, bytes));
    // Copy data from host to device
    CUDA_CHECK(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
    return device;
}

double* device_alloc(std::size_t n)
{
    // Allocate memory on the device
    double* device;
    CUDA_CHECK(cudaMalloc(&device, n *sizeof(double)));
    return device;
}


void launch_matvec_bc(const level_gpu& L, const double* x, double* y, void* stream)
{
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int threads_per_block = 256;

    // y = 0 
    CUDA_CHECK(cudaMemsetAsync(y, 0, sizeof(double) * L.ndofs, s));

    // matvec
    int n_threads = L.n_cells * L.nd;
    int n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
    matvec_kernel<<<n_blocks, threads_per_block, 0, s>>>(L, x, y);
    CUDA_CHECK(cudaGetLastError());

    // Apply boundary conditions
    int n_threads_bc = L.ndofs;
    int n_blocks_bc = (n_threads_bc + threads_per_block - 1) / threads_per_block;
    matvec_bc_kernel<<<n_blocks_bc, threads_per_block, 0, s>>>(L, x, y);
    CUDA_CHECK(cudaGetLastError());
}

void launch_prolongation_kernel(const level_gpu L_low, const level_gpu L_high, const double* x_low, double* y_high, const double* interp, void* stream){
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int threads_per_block = 256;

    CUDA_CHECK(cudaMemsetAsync(y_high, 0, sizeof(double) * L_high.ndofs, s));

    // Transfer data
    int n_threads = L_high.n_cells * L_high.nd;
    int n_blocks = (n_threads + threads_per_block - 1) / threads_per_block;
    prolongation<<<n_blocks, threads_per_block, 0, s>>>(L_low, L_high, x_low, y_high, interp);
    CUDA_CHECK(cudaGetLastError());
}

void free_level(const level_gpu& L){
    CUDA_CHECK(cudaFree(const_cast<std::int32_t*>(L.dofmap)));
    CUDA_CHECK(cudaFree(const_cast<std::int32_t*>(L.clas)));
    CUDA_CHECK(cudaFree(const_cast<double*>(L.coeffs)));
    CUDA_CHECK(cudaFree(const_cast<double*>(L.folded)));
    CUDA_CHECK(cudaFree(const_cast<double*>(L.bc_mask)));
    CUDA_CHECK(cudaFree(const_cast<double*>(L.inv_mult)));
}

void free_gradient(const level_gpu& G){
    CUDA_CHECK(cudaFree(const_cast<std::int32_t*>(G.dofmap)));
    CUDA_CHECK(cudaFree(const_cast<std::int32_t*>(G.clas)));
    CUDA_CHECK(cudaFree(const_cast<double*>(G.bc_mask)));
}

void free_device(const void* device_ptr)
{
    CUDA_CHECK(cudaFree(const_cast<void*>(device_ptr)));
}

std::vector<double> gpu_matvec(const level_gpu& L, const std::vector<double>& x){
    
    const double* d_x; //GPU copy of the input vector x (x is from the host)

    d_x = to_device(x.data(), x.size()); // Copy input vector x to device

    double* d_y; // Create a pointer to hold GPU copy of y
    // Allocate memory for output y
    CUDA_CHECK(cudaMalloc(&d_y, sizeof(double) * L.ndofs));

    // All the GPU work (zero y, matvec, boundary rows) on the default stream
    launch_matvec_bc(L, d_x, d_y, nullptr);

    // Wait for the GPU before reading y; also reports errors raised while the kernels ran
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy result back to host
    std::vector<double> y(L.ndofs);
    CUDA_CHECK(cudaMemcpy(y.data(), d_y, sizeof(double) * L.ndofs, cudaMemcpyDeviceToHost));

    // Free device memory
    CUDA_CHECK(cudaFree(const_cast<double*>(d_x)));
    CUDA_CHECK(cudaFree(d_y));

    return y;
}