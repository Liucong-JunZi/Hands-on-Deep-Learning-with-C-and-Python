#include "conv1d.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define K 257
#define PAD (K - 1)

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
    if(idx < n-PAD){
        int i = PAD;
        float sum = 0.0f;
        while (i >= 0) {
            sum += h_in[idx + i] * h_w[i];   // naive 里换成 h_in[idx + i] * h_w[i]
            i--;
        }
        h_out[idx] = sum; 
    }
    
};
__global__ void conv1d_smem(const float* h_in, const float* h_w, float* h_out, int n){
    __shared__ float tile[256 + PAD];
    int tid = threadIdx.x;                  // Block 内编号: 0 ~ 255
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < PAD){
        tile[tid] = 0.0f;
    }
    if(idx < n && idx >= PAD){
        tile[tid] = h_in[idx-PAD];
        if (tid < PAD) {
        int g = idx + 256 - PAD;
        tile[256 + tid] =  h_in[g] ;
    }
    }
    
    
    __syncthreads();
    if(idx < n){
        int i = PAD;
        float sum = 0.0f;
        while (i >= 0) {
            sum += tile[tid + i] * h_w[i];   // naive 里换成 h_in[idx + i] * h_w[i]
            i--;
        }
        h_out[idx] = sum; 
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
    CUDA_CHECK(cudaHostRegister((void*)h_w,   K * sizeof(float), cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister((void*)h_out, bytes,cudaHostRegisterDefault));

    CUDA_CHECK(cudaMalloc(&d_in,  bytes));
    CUDA_CHECK(cudaMalloc(&d_w,   K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));

    CUDA_CHECK(cudaMemcpy(d_in ,h_in, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w ,h_w, K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out,h_out + PAD, bytes-PAD*sizeof(float), cudaMemcpyHostToDevice));

    float ms = 0.0f;
    int blocksize =256;
    int gridsize=(n+blocksize-1)/blocksize;

    CUDA_CHECK(cudaEventRecord(start));
    conv1d_naive<<<gridsize, blocksize>>>(d_in,d_w,d_out,n);

    for(int j = 0 ; j < PAD ;j++){
        for(int i = 0 ; i<j ; i++){
            h_out[j] += h_in[i]*h_w[PAD-j+i];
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
    CUDA_CHECK(cudaHostRegister((void*)h_w,   K * sizeof(float), cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister((void*)h_out, bytes,cudaHostRegisterDefault));


    CUDA_CHECK(cudaMalloc(&d_in,  bytes));
    CUDA_CHECK(cudaMalloc(&d_w,   K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));



    CUDA_CHECK(cudaMemcpy(d_in ,h_in, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w ,h_w, K * sizeof(float), cudaMemcpyHostToDevice));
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

// GPU 只算 [PAD, n) 这一段：完全不需要 if (idx < PAD) 边界补 0！
__global__ void conv1d_smem_no_head(const float* d_in, const float* d_w, float* d_out, int n) {
    __shared__ float tile[256 + PAD];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x + PAD;  // 直接从 PAD 开始！

    // 因为 idx >= PAD，idx - PAD >= 0 恒成立，无需左边界补 0 判断
    if (idx < n) {
        tile[tid] = d_in[idx - PAD];
    }
    if (tid < PAD) {
        int g = idx + 256 - PAD;
        tile[256 + tid] = (g < n) ? d_in[g] : 0.0f;
    }

    __syncthreads();
    if (idx < n) {
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            sum += tile[tid + i] * d_w[i];
        }
        d_out[idx] = sum;
    }
}

float launch_conv1d_smem_cpu_head(const float* h_in, const float* h_w, float* h_out, int n) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    size_t bytes = n * sizeof(float);
    float *d_in = nullptr, *d_w = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaHostRegister((void*)h_in,  bytes,             cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister((void*)h_w,   K * sizeof(float), cudaHostRegisterDefault));
    CUDA_CHECK(cudaHostRegister((void*)h_out, bytes,             cudaHostRegisterDefault));

    CUDA_CHECK(cudaMalloc(&d_in,  bytes));
    CUDA_CHECK(cudaMalloc(&d_w,   K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));

    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes,             cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w,  h_w,  K * sizeof(float), cudaMemcpyHostToDevice));

    int blocksize = 256;
    int tail = (n > PAD) ? (n - PAD) : 0;
    int gridsize = (tail + blocksize - 1) / blocksize;
    float ms = 0.0f;

    CUDA_CHECK(cudaEventRecord(start));
    // ① GPU 异步算 [PAD, n)（无左边界分支）
    if (tail > 0) {
        conv1d_smem_no_head<<<gridsize, blocksize>>>(d_in, d_w, d_out, n);
    }
    // ② CPU 同时算头部 [0, PAD)（与 GPU 重叠执行！）
    int head = (n < PAD) ? n : PAD;
    for (int j = 0; j < head; ++j) {
        float sum = 0.0f;
        for (int i = 0; i <= j; ++i) {
            sum += h_in[i] * h_w[PAD - j + i];
        }
        h_out[j] = sum;
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaGetLastError());
    // 只拷回尾部 [PAD, n)，直接拼到 h_out + PAD 后面（地址连续！）
    if (tail > 0) {
        CUDA_CHECK(cudaMemcpy(h_out + PAD, d_out + PAD, tail * sizeof(float), cudaMemcpyDeviceToHost));
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaHostUnregister((void*)h_in));
    CUDA_CHECK(cudaHostUnregister((void*)h_w));
    CUDA_CHECK(cudaHostUnregister((void*)h_out));
    return ms;
}
