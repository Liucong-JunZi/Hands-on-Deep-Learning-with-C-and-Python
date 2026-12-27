#include "grid_stride.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA Error %s:%d: %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err));            \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)

int main() {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int sm = prop.multiProcessorCount;
    printf("GPU: %s | SMs: %d\n", prop.name, sm);

    int n = 100000000;
    std::vector<float> h_a(n), h_b(n), h_c(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        h_a[i] = sinf(static_cast<float>(i));
        h_b[i] = -0.5f * static_cast<float>(i % 13);
    }

    for (int k : {1, 4, 8, 32, 64}) {
        float time_one    = launch_vec_add_1to1(h_a.data(), h_b.data(), h_c.data(), n);
        float time_multip = launch_vec_add_stride(h_a.data(), h_b.data(), h_c.data(), n, k * sm);

        double daikuan_one    = 3.0 * n * sizeof(float) / (time_one * 1e6);
        double daikuan_multip = 3.0 * n * sizeof(float) / (time_multip * 1e6);
        printf("1-to-1: %.2f GB/s | stride (k=%2d, grid=%4d): %.2f GB/s\n",
               daikuan_one, k, k * sm, daikuan_multip);
    }

    float max_diff = 0.0f;
    for (int i = 0; i < n; ++i) {
        max_diff = fmaxf(max_diff, fabsf(h_c[i] - (h_a[i] + h_b[i])));
    }
    printf("[%s] N=%d max_diff=%.6e\n",
           (max_diff == 0.0f ? "PASS" : "FAIL"), n, max_diff);
    return 0;
}
