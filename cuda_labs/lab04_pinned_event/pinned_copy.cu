#include "pinned_copy.h"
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



__global__ void vec_add_kernel(const float *A, const float *B, float *C,int N){
    int idx =blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < N){
        C[idx] = A[idx] + B[idx];   
    }
}

void bench_h2d_d2h(size_t bytes, bool pinned, float* h2d_gbs, float* d2h_gbs){
    void* h_ptr = nullptr;
    void* d_ptr = nullptr;
    cudaEvent_t start1, stop1, start2, stop2;
    CUDA_CHECK(cudaEventCreate(&start1));
    CUDA_CHECK(cudaEventCreate(&stop1));
    CUDA_CHECK(cudaEventCreate(&start2));
    CUDA_CHECK(cudaEventCreate(&stop2));


    float ms;

    if(pinned == true){
        
        CUDA_CHECK(cudaHostAlloc(&h_ptr, bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaMalloc(&d_ptr, bytes));

        CUDA_CHECK(cudaEventRecord(start1));
        //实际拷贝区
        CUDA_CHECK(cudaEventSynchronize(start1));
        CUDA_CHECK(cudaMemcpy(d_ptr, h_ptr, bytes, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(stop1));
        CUDA_CHECK(cudaEventSynchronize(stop1)); 
        CUDA_CHECK(cudaEventElapsedTime(&ms, start1, stop1));
        CUDA_CHECK(cudaEventDestroy(start1));
        CUDA_CHECK(cudaEventDestroy(stop1));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        *h2d_gbs = (bytes / (ms*1e6));

        CUDA_CHECK(cudaEventRecord(start2));
        //实际拷贝区
        CUDA_CHECK(cudaEventSynchronize(start2));
        CUDA_CHECK(cudaMemcpy(h_ptr, d_ptr, bytes, cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaEventRecord(stop2));
        CUDA_CHECK(cudaEventSynchronize(stop2)); 
        CUDA_CHECK(cudaEventElapsedTime(&ms, start2, stop2));
        CUDA_CHECK(cudaEventDestroy(start2));
        CUDA_CHECK(cudaEventDestroy(stop2));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        *d2h_gbs = (bytes / (ms*1e6));




    }
    

    else{
        
        h_ptr = malloc(bytes);
        CUDA_CHECK(cudaMalloc(&d_ptr, bytes));

        CUDA_CHECK(cudaEventRecord(start1));
        //实际拷贝区
        CUDA_CHECK(cudaEventSynchronize(start1));
        CUDA_CHECK(cudaMemcpy(d_ptr, h_ptr, bytes, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(stop1));
        CUDA_CHECK(cudaEventSynchronize(stop1)); 

        CUDA_CHECK(cudaEventElapsedTime(&ms, start1, stop1));
        CUDA_CHECK(cudaEventDestroy(start1));
        CUDA_CHECK(cudaEventDestroy(stop1));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        *h2d_gbs = (bytes / (ms*1e6));

        CUDA_CHECK(cudaEventRecord(start2));
        //实际拷贝区
        CUDA_CHECK(cudaEventSynchronize(start2));
        CUDA_CHECK(cudaMemcpy(h_ptr, d_ptr, bytes, cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaEventRecord(stop2));
        CUDA_CHECK(cudaEventSynchronize(stop2)); 

        CUDA_CHECK(cudaEventElapsedTime(&ms, start2, stop2));
        CUDA_CHECK(cudaEventDestroy(start2));
        CUDA_CHECK(cudaEventDestroy(stop2));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        *d2h_gbs = (bytes / (ms*1e6));

    }

    CUDA_CHECK(cudaFree(d_ptr));
    if(pinned == true){
        CUDA_CHECK(cudaFreeHost(h_ptr));
    }
    else{
        free(h_ptr);
    }
};

