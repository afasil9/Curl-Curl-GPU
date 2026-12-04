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
        for (int k = 0; k < 12; ++k){
            for (int j = 0; j < L.nd; ++j){
                sum += coeffs[k] * folded[k * L.nd * L.nd + dof * L.nd + j] * (1 - L.bc_mask[dofs[j]]) * x[dofs[j]];
            }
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

const void* device_copy(const void* host, std::size_t bytes)
{
    void* device;
    CUDA_CHECK(cudaMalloc(&device, bytes));
    // Copy data from host to device
    CUDA_CHECK(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
    return device;
}

std::vector<double> gpu_matvec(const level_gpu& L, const std::vector<double>& x){
    
    const double* d_x; //GPU copy of the input vector x (x is from the host)

    d_x = to_device(x.data(), x.size()); // Copy input vector x to device

    double* d_y; // Create a pointer to hold GPU copy of y
    // Allocate memory for output y
    CUDA_CHECK(cudaMalloc(&d_y, sizeof(double) * L.ndofs));

    // Assign 0s to d_y
    CUDA_CHECK(cudaMemset(d_y, 0, sizeof(double) * L.ndofs));

    int n_cells = L.n_cells;
    int nd = L.nd;
    int n_threads = n_cells * nd;
    int n_blocks = (n_threads + 255) / 256;
    int threads_per_block = 256;

    matvec_kernel<<<n_blocks, threads_per_block>>>(L, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());       // launch errors (bad config, e.g. 0 blocks)
    CUDA_CHECK(cudaDeviceSynchronize());  // errors while the kernel ran (e.g. illegal address)

    int n_threads_bc = L.ndofs;
    int n_blocks_bc = (n_threads_bc + 255) / 256;
    matvec_bc_kernel<<<n_blocks_bc, threads_per_block>>>(L, d_x, d_y);
    CUDA_CHECK(cudaGetLastError());       // launch errors (bad config, e.g. 0 blocks)
    CUDA_CHECK(cudaDeviceSynchronize());  // errors while the kernel ran (e.g. illegal address)

    // Copy result back to host
    std::vector<double> y(L.ndofs);
    CUDA_CHECK(cudaMemcpy(y.data(), d_y, sizeof(double) * L.ndofs, cudaMemcpyDeviceToHost));

    // Free device memory
    CUDA_CHECK(cudaFree(const_cast<double*>(d_x)));
    CUDA_CHECK(cudaFree(d_y));

    return y;
}