#include "conv1d.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#define radius 1
#define lenth 3
#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA Error %s:%d: %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err));            \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)

__global__ float conv1d_naive(const float* h_in, const float* h_w, float* h_out, int n){
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < n){
    h_out[idx] =h_in[idx]*h_w[0] + h_in[idx+1]*h_w[1] +h_in[idx+2]*h_w[2];

    }

};
__global__ float launch_conv1d_smem(const float* h_in, const float* h_w, float* h_out, int n){
    __shared__ float s_data[256]; 
};
float launch_conv1d_naive(const float* h_in, const float* h_w, float* h_out, int n){
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    size_t bytes = n * sizeof(float);
    float *d_in = nullptr, *d_w = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_w, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));


}
float launch_conv1d_smem(const float* h_in, const float* h_w, float* h_out, int n){

};