#include "reduce.h"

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
#define blocksize 256



__global__ void reduce_v1_divergent(const float* d_in, float* d_out, int n){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    __shared__ float sdata[blocksize];

    sdata[tid] = (idx < n) ? d_in[idx] : 0.0f;
    __syncthreads();


    for (int s = 1; s < blockDim.x; s *= 2){ 

        if (tid % (2*s) == 0){
            sdata[tid] += sdata[tid+s];
        }
        __syncthreads();
    }//二叉树循环(block内部)

    if(tid == 0){
        atomicAdd(d_out, sdata[0]);//跨block计算内容结果
    }

    
};

__global__ void reduce_v2_sequential(const float* d_in, float* d_out, int n){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    __shared__ float sdata[blocksize];

    sdata[tid] = (idx < n) ? d_in[idx] : 0.0f;
    __syncthreads();

    


        

        for (int s = blockDim.x / 2; s >0; s >>= 1){ 

            if (tid<s){
                sdata[tid] += sdata[tid + s] ; 
            }
            __syncthreads();
        }
        if(tid ==0){
            atomicAdd(d_out, sdata[0]);
        }

        

};
__global__ void reduce_v3_first_add(const float* d_in, float* d_out, int n){
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x*2 + threadIdx.x;
    __shared__ float sdata[blocksize];
    float sum = (idx < n) ? d_in[idx] : 0.0f;
    if (idx + blockDim.x < n) sum += d_in[idx + blockDim.x];
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
    }

    if(tid == 0){
        atomicAdd(d_out, sdata[0]);//跨block计算内容结果
    }
    
};



float launch_reduce_v1_divergent(const float* h_in, float* h_out, int n){
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    size_t bytes = n * sizeof(float);
    float *d_in = nullptr,  *d_out = nullptr;

    CUDA_CHECK(cudaHostRegister((void*)h_in,  bytes,cudaHostRegisterDefault));
    
    CUDA_CHECK(cudaHostRegister((void*)h_out, sizeof(float),cudaHostRegisterDefault));

    CUDA_CHECK(cudaMalloc(&d_in,  bytes));
    CUDA_CHECK(cudaMalloc(&d_out,sizeof(float) ));
    CUDA_CHECK(cudaMemcpy(d_in ,h_in, bytes, cudaMemcpyHostToDevice));
   
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
    float ms = 0.0f;
    int gridsize = (n + blocksize - 1) / blocksize;

    CUDA_CHECK(cudaEventRecord(start));
    reduce_v1_divergent<<<gridsize,blocksize>>>(d_in, d_out, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaHostUnregister((void*)h_in));
    CUDA_CHECK(cudaHostUnregister((void*)h_out));

    return bytes/(ms*1e6);
};
float launch_reduce_v2_sequential(const float* h_in, float* h_out, int n){
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    size_t bytes = n * sizeof(float);
    float *d_in = nullptr,  *d_out = nullptr;

    CUDA_CHECK(cudaHostRegister((void*)h_in,  bytes,cudaHostRegisterDefault));
    
    CUDA_CHECK(cudaHostRegister((void*)h_out, sizeof(float),cudaHostRegisterDefault));

    CUDA_CHECK(cudaMalloc(&d_in,  bytes));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in ,h_in, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
    int gridsize = (n + blocksize - 1) / blocksize;
    float ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(start));
    reduce_v2_sequential<<<gridsize,blocksize>>>(d_in, d_out, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaHostUnregister((void*)h_in));
    CUDA_CHECK(cudaHostUnregister((void*)h_out));

    return bytes/(ms*1e6);
};
float launch_reduce_v3_first_add(const float* h_in, float* h_out, int n){
    cudaEvent_t start,stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    size_t bytes = n * sizeof(float);
    float *d_in = nullptr,  *d_out = nullptr;

    CUDA_CHECK(cudaHostRegister((void*)h_in,  bytes,cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister((void*)h_out, sizeof(float),cudaHostRegisterDefault));

    CUDA_CHECK(cudaMalloc(&d_in,  bytes));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_out, 0, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in ,h_in, bytes, cudaMemcpyHostToDevice));
   
    

    float ms = 0.0f;

    int gridsize = (n + 2 * blocksize - 1) / (2 * blocksize);
    CUDA_CHECK(cudaEventRecord(start));
    reduce_v3_first_add<<<gridsize,blocksize>>>(d_in, d_out, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaHostUnregister((void*)h_in));
    CUDA_CHECK(cudaHostUnregister((void*)h_out));

    return bytes/(ms*1e6);
};
