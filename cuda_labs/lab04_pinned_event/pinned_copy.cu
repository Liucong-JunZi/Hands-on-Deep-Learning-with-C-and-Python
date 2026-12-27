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





bench_h2d_d2h(size_t bytes, bool pinned, float* h2d_gbs, float* d2h_gbs){
    void* h_ptr = nullptr;

    if(pinned == true){
        CUDA_CHECK(cudaHostAlloc(&h_ptr, bytes, cudaHostAllocDefault));
    }
    

    else{
        h_ptr = std::malloc(bytes);
    }


};

