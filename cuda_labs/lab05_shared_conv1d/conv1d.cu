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

__global__ float conv1d_naive(const float* h_in, const float* h_w, float* h_out, int n){
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(2<idx < n){
    h_out[idx] =h_in[idx-3]*h_w[0] +h_in[idx-2]*h_w[1] +h_in[idx-1]*h_w[2] +h_in[idx]*h_w[3] +h_in[idx+1]*h_w[4] +h_in[idx+2]*h_w[5] +h_in[idx+3]*h_w[6] ;

    }
    if(idx<=2){
        switch(idx){
            case(0){
                h_out[idx] =h_in[idx]*h_w[3] +h_in[idx+1]*h_w[4] +h_in[idx+2]*h_w[5] +h_in[idx+3]*h_w[6] ;
            }
            case(1){
                h_out[idx] =h_in[idx-1]*h_w[2] +h_in[idx]*h_w[3] +h_in[idx+1]*h_w[4] +h_in[idx+2]*h_w[5] +h_in[idx+3]*h_w[6] ;
            }
            case(2){
                h_out[idx] =h_in[idx-2]*h_w[1] +h_in[idx-1]*h_w[2] +h_in[idx]*h_w[3] +h_in[idx+1]*h_w[4] +h_in[idx+2]*h_w[5] +h_in[idx+3]*h_w[6] ;
            }
        
        }
    }

};
__global__ float launch_conv1d_smem(const float* h_in, const float* h_w, float* h_out, int n){
    __shared__ float tile[256 + 2 * 3];
    int tid = threadIdx.x;                  // Block 内编号: 0 ~ 255
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid<6){
        int left = idx - R;
        tile[tid] = (left >= 0 && left < n) ? in[left] : 0.0f;
    }
    

};

float launch_conv1d_naive(const float* h_in, const float* h_w, float* h_out, int n){
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    size_t bytes = n * sizeof(float);
    float *h_in = nullptr, *h_w = nullptr, *h_out = nullptr;
    float *d_in = nullptr, *d_w = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_in, bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_w, 3 * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_out, bytes, cudaHostAllocDefault));

    CUDA_CHECK(cudaMemcpy(&d_in ,h_in, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(&d_w ,h_w, 3 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(&d_out,h_out, bytes, cudaMemcpyHostToDevice));
    float ms = 0.0f;
    int blocksize =256;
    int gridsize=(n+blocksize-1)/blocksize;
     CUDA_CHECK(cudaEventRecord(start));
    conv1d_naive<<<gridsize, blocksize>>>(d_in,d_w,d_out,n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));


    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    //CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));


    return ms;


}
float launch_conv1d_smem(const float* h_in, const float* h_w, float* h_out, int n){
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    size_t bytes = n * sizeof(float);
    float *h_in = nullptr, *h_w = nullptr, *h_out = nullptr;
    float *d_in = nullptr, *d_w = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_in, bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_w, 3 * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_out, bytes, cudaHostAllocDefault));

    CUDA_CHECK(cudaMemcpy(&d_in ,h_in, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(&d_w ,h_w, 3 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(&d_out,h_out, bytes, cudaMemcpyHostToDevice));
    float ms = 0.0f;
    int blocksize =256;
    int gridsize=(n+blocksize-1)/blocksize;

    CUDA_CHECK(cudaEventRecord(start));

    conv1d_conv1d_smem<<<gridsize, blocksize>>>(d_in,d_w,d_out,n);

    CUDA_CHECK(cudaEventRecord(stop));

    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));


    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    //CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));


    return ms;
};