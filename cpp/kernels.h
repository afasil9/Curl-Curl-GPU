#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

struct level_gpu
{
    int n_cells = 0, nd = 0, ndofs = 0;
    const std::int32_t* dofmap  = nullptr;  // (n_cells, nd)
    const std::int32_t* clas    = nullptr;  // (n_cells)
    const double*       coeffs  = nullptr;  // (n_cells, 12)
    const double*       folded  = nullptr;  // (n_class, 12, nd, nd)
    const double*       bc_mask = nullptr;  // (ndofs)
    const double*       inv_mult = nullptr;  // (ndofs)
};


struct hiptmair_gpu
{
    const level_gpu* N1_curl  = nullptr;  // Nedelec level
    const level_gpu* H1 = nullptr;        // Lagrange space of the same degree
    const double* G       = nullptr;      // folded discrete gradient, (n_class, N1.nd, H1.nd)
    const double* D_n_inv = nullptr;      // Inverse of diagonal of G^T A G, (H1.ndofs)
    const double* D_e_inv = nullptr;      // Inverse of diagonal of A, (N1.ndofs)
    double omega = 0.0;
    double* w = nullptr;                  
    double* t = nullptr;                  
};

double* device_alloc(std::size_t n);
const void* device_copy(const void* host, std::size_t bytes);

template <typename T>
const T* to_device(const T* host, std::size_t n)
{ return static_cast<const T*>(device_copy(host, n * sizeof(T))); }

template <typename T>
const T* to_device(const std::vector<T>& v) { return to_device(v.data(), v.size()); }

void launch_matvec_bc(const level_gpu& L, const double* x, double* y, void* stream);
void launch_prolongation_kernel(const level_gpu L_low, const level_gpu L_high, const double* x_low, double* y_high, const double* interp, void* stream);
void launch_restriction_kernel(const level_gpu L_low, const level_gpu L_high, const double* x_high, double* y_low, const double* interp, void* stream);
void launch_hiptmair(const hiptmair_gpu& gpu, const double* r, double* z, void* stream);

std::vector<double> gpu_matvec(const level_gpu& L, const std::vector<double>& x);

void free_level(const level_gpu& L);
void free_gradient(const level_gpu& G);

void free_device(const void* device_ptr);