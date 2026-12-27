// 台阶 1：只学【显存管理 + 拷贝 + cudaEvent 计时】（约 65 行）
// 编译运行：nvcc -O2 -arch=sm_75 01_memory_and_timing.cu -o demo01 && ./demo01

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

// 错误检查宏：任何 CUDA API 失败时立刻打印文件名、行号和原因并退出
#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA Error %s:%d: %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err));            \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)

int main() {
    // ---- 第 1 步：选卡 & 查看显卡有几个 SM ----
    CUDA_CHECK(cudaSetDevice(0));  // 选中 0 号 GPU
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s | SMs: %d\n", prop.name, prop.multiProcessorCount);

    const int n = 16 * 1024 * 1024;  // 1600 万个 float（64 MB）
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);

    // ---- 第 2 步：认识 3 种内存分配方式 ----
    // (a) Host 锁页内存（Pinned）：不会被系统换页，DMA 直传 PCIe，带宽最高
    float* h_pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_pinned, bytes, cudaHostAllocDefault));
    for (int i = 0; i < n; ++i) h_pinned[i] = 1.0f;

    // (b) Device 显存（GPU 专用）：绝大多数张量都放这里
    float* d_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, bytes));

    // (c) Unified Memory 统一内存：CPU/GPU 共用同一个指针，适合存少量小变量
    int* m_flag = nullptr;
    CUDA_CHECK(cudaMallocManaged(&m_flag, sizeof(int)));
    *m_flag = 0;

    // ---- 第 3 步：清零（注意 cudaMemset 按【字节】填，通常只用来清零 0）----
    CUDA_CHECK(cudaMemset(d_buf, 0, bytes));

    // ---- 第 4 步：用 cudaEvent 精确测一次 H2D 拷贝耗时与带宽 ----
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 先预热 1 次（避开冷启动噪声）
    CUDA_CHECK(cudaMemcpy(d_buf, h_pinned, bytes, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_buf, h_pinned, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));  // 必须等 GPU 盖好 stop 时间戳！

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    printf("Pinned H2D (64 MB): %.3f ms | BW: %.2f GB/s\n", ms, bytes / (ms * 1e6));

    // ---- 第 5 步：成对释放资源（Pinned 必须用 cudaFreeHost，不能用 free！）----
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_buf));
    CUDA_CHECK(cudaFree(m_flag));
    CUDA_CHECK(cudaFreeHost(h_pinned));
    return 0;
}
