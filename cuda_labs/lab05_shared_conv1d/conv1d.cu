#include "conv1d.h"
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

__global__ void conv1d_naive(const float* h_in, const float* h_w, float* h_out, int n){
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < n-6){
        int i = 6;
        while(i>= 0){
            h_out[idx] += h_in[idx+i]*h_w[i];
            i--;
        }
    }
    
};
__global__ void conv1d_smem(const float* h_in, const float* h_w, float* h_out, int n){
    __shared__ float tile[256 + 6];
    int tid = threadIdx.x;                  // Block 内编号: 0 ~ 255
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < 6){
        tile[tid] = 0.0f;
    }
    if(idx < n && idx >= 6){
        tile[tid] = h_in[idx-6];

    }
    
    __syncthreads();
    if(idx < n){
        int i = 6;
        while(i>= 0){
            h_out[idx] += tile[tid+i]*h_w[i];
            i--;
        }
    }
};

float launch_conv1d_naive(const float* h_in, const float* h_w, float* h_out, int n){
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    size_t bytes = n * sizeof(float);
    //float *h_in = nullptr, *h_w = nullptr, *h_out = nullptr;
    float *d_in = nullptr, *d_w = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaHostRegister((void*)h_in,  bytes,cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister((void*)h_w,   7 * sizeof(float), cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister((void*)h_out, bytes,cudaHostRegisterDefault));

    CUDA_CHECK(cudaMalloc(&d_in,  bytes));
    CUDA_CHECK(cudaMalloc(&d_w,   7 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));

    CUDA_CHECK(cudaMemcpy(d_in ,h_in, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w ,h_w, 7 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out,h_out + 6, bytes-6*sizeof(float), cudaMemcpyHostToDevice));

    float ms = 0.0f;
    int blocksize =256;
    int gridsize=(n+blocksize-1)/blocksize;

    CUDA_CHECK(cudaEventRecord(start));
    conv1d_naive<<<gridsize, blocksize>>>(d_in,d_w,d_out,n);

    for(int j = 0 ; j < 6 ;j++){
        for(int i = 0 ; i<j ; i++){
            h_out[j] += h_in[i]*h_w[6-j+i];
        }
    }
    
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));


    CUDA_CHECK(cudaGetLastError());


    //CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaHostUnregister((void*)h_in));
    CUDA_CHECK(cudaHostUnregister((void*)h_w));
    CUDA_CHECK(cudaHostUnregister((void*)h_out));
    return ms;


}
float launch_conv1d_smem(const float* h_in, const float* h_w, float* h_out, int n){
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    size_t bytes = n * sizeof(float);
    //float *h_in = nullptr, *h_w = nullptr, *h_out = nullptr;
    float *d_in = nullptr, *d_w = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaHostRegister((void*)h_in,  bytes,cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister((void*)h_w,   7 * sizeof(float), cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister((void*)h_out, bytes,cudaHostRegisterDefault));


    CUDA_CHECK(cudaMalloc(&d_in,  bytes));
    CUDA_CHECK(cudaMalloc(&d_w,   7 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));



    CUDA_CHECK(cudaMemcpy(d_in ,h_in, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w ,h_w, 7 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out,h_out, bytes, cudaMemcpyHostToDevice));
    float ms = 0.0f;
    int blocksize =256;
    int gridsize=(n+blocksize-1)/blocksize;

    CUDA_CHECK(cudaEventRecord(start));

    conv1d_smem<<<gridsize, blocksize>>>(d_in,d_w,d_out,n);

    CUDA_CHECK(cudaEventRecord(stop));

    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));


    CUDA_CHECK(cudaGetLastError());
    

    //CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaHostUnregister((void*)h_in));
    CUDA_CHECK(cudaHostUnregister((void*)h_w));
    CUDA_CHECK(cudaHostUnregister((void*)h_out));
    return ms;
};