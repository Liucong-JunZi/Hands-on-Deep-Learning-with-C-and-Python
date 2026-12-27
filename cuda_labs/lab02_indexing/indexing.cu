#include "indexing.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA Error %s:%d: %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err));            \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)


__global__ void axpy_1d(const float* x, float* y, float a, float b, int n){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < n){
        y[idx]= a* x[idx]+b;
    }
};          // y[i] = a*x[i] + b
__global__ void mat_add_2d_row(const float* A, const float* B, float* C, int rows, int cols){
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if(row < rows && col< cols){
        C[row*cols+col]=A[row*cols+col]+B[row*cols+col];
    }
}; // C[r*cols+c] = A + B

__global__ void mat_add_2d_col(const float* A, const float* B, float* C, int rows, int cols){
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if(row < rows && col< cols){
        C[row+col*rows]=A[row+col*rows]+B[row+col*rows];
    }
}; // C[r*cols+c] = A + B




void launch_axpy_1d(const float* h_x, float* h_y, float a, float b, int n){
    size_t bytes = n * sizeof(float);
    float *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
    int blocksize =256;
    int gridsize=(n+blocksize-1)/blocksize;
    axpy_1d<<<gridsize, blocksize>>>(d_x, d_y,a,b, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
     

};
void launch_mat_add_2d(const float* h_a, const float* h_b, float* h_c, int rows, int cols, bool col_is_x){
    size_t bytes = rows * cols * sizeof(float);
    float *d_a= nullptr, *d_b = nullptr,*d_c = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    int width = cols;
    int height = rows;
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,(height + block.y - 1) / block.y);

    if(col_is_x == true){
        mat_add_2d_row<<<grid, block>>>(d_a, d_b,d_c,rows,cols);
    }
    else{
        mat_add_2d_col<<<grid, block>>>(d_a, d_b,d_c,rows,cols);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

};
