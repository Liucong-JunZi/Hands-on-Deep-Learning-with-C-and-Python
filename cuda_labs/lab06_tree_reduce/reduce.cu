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



__global__ void reduce_v1_divergent(const float* h_in, float* h_out, int n){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    __shared__ float sdata[blockDim.x];

    sdata[tid] = (idx < n) ? h_in[idx] : 0.0f;
    __syncthreads();

    if(idx < n){


        float sum = 0.0f;

        for (int s = 1; s < blockDim.x; s *= 2){ 

            if (idx % (2*s) == 0){
                sum += sdata[tid + s] ; 
            }

        }

        *h_out= sum;

    }
};
__global__ void reduce_v2_sequential(const float* h_in, float* h_out, int n){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    __shared__ float sdata[blockDim.x];

    sdata[tid] = (idx < n) ? h_in[idx] : 0.0f;
    __syncthreads();

    if(idx < n){


        float sum = 0.0f;

        for (int s = blockDim.x / 2; s >0; s >> 1){ 

            if (idx % (2*s) == 0){
                sum += sdata[tid + s] ; 
            }

        }

        *h_out= sum;

    }

};
__global__ void reduce_v3_first_add(const float* h_in, float* h_out, int n){

    
};


float launch_reduce_v1_divergent(const float* h_in, float* h_out, int n){

};
float launch_reduce_v2_sequential(const float* h_in, float* h_out, int n){

};
float launch_reduce_v3_first_add(const float* h_in, float* h_out, int n){

};
