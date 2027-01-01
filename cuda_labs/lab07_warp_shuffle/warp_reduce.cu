#include "warp_reduce.h"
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
#define BLOCK_SIZE 256
__global__ void smem_tree_reduce(const float* d_in, float* d_out, int n){
   int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    __shared__ float sdata[BLOCK_SIZE];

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

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void warp_shfl_reduce(const float* d_in, float* d_out, int n){
    float val = 0.0f;
    __shared__ float sdata[8];
    int tid  = threadIdx.x;
    int lane = tid & 31;           
    int wid  = tid >> 5; 
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        val += d_in[i];
    }
    val = warp_reduce_sum(val); 
    if(lane == 0) sdata[wid] = val;
   
    
    __syncthreads();
    if (wid == 0) {                          // 第 2 轮：只让 Warp 0 把这 8 个数再归约
    val = (lane < 8) ? sdata[lane] : 0.0f;
    val = warp_reduce_sum(val);
    if (lane == 0) atomicAdd(d_out, val); // 全 Block 只做 1 次 atomicAdd！
}
    
    
};


float launch_smem_tree_reduce(const float* h_in, float* h_out, int n){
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
    int blocksize = BLOCK_SIZE;
    int gridsize = (n + blocksize - 1) / blocksize;
    float ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(start));
    smem_tree_reduce<<<gridsize,blocksize>>>(d_in, d_out, n);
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
float launch_warp_shfl_reduce(const float* h_in, float* h_out, int n){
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
    int blocksize = BLOCK_SIZE;
    int gridsize = (n + blocksize - 1) / blocksize;
    // Limit the grid size to 160
    if (gridsize > 160) gridsize = 160;
    float ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(start));
    warp_shfl_reduce<<<gridsize,blocksize>>>(d_in, d_out, n);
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

