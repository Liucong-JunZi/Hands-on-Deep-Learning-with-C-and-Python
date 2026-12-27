#include "grid_stride.h"
#include <vector>
#include <cstdio> 
#include <cmath> 
#include <cuda_runtime.h>
#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA Error %s:%d: %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err));            \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)
int main(){
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int sm =prop.multiProcessorCount;
    int n = 100000003;
    for(int k : {1, 4, 8,32,64}){
        
        std::vector<float> h_a(n),h_b(n),h_c(n,0.0f);
        for(int i = 0 ;i< n;i++){
            h_a[i]=sinf(static_cast<float>(i));
            h_b[i] = -0.5f * static_cast<float>(i % 13);
        }
        float time_one = launch_vec_add_1to1(h_a.data(), h_b.data(), h_c.data(), n);
        float time_multip = launch_vec_add_stride(h_a.data(), h_b.data(), h_c.data(), n,k*sm);
        // 有效带宽 (GB/s) = 3.0 * n * sizeof(float) / (ms * 1e6)
        float daikuan_one = 3.0 * n * sizeof(float)/ (time_one*1e6);
        float daikuan_multip = 3.0 * n * sizeof(float)/ (time_multip*1e6);
        printf("一对一带宽为:%fGB/s,当倍数k为%d时,多线程带宽为%fGB/s\n",daikuan_one,k,daikuan_multip);
    }
    
    return 0;
}
//cudaDeviceProp prop;
//CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
//printf("GPU: %s | SMs: %d\n", prop.name, prop.multiProcessorCount);
