// 台阶 3：只学【2 条 Stream 接力 + CUDA Graph 捕获与重放】（约 75 行）
// 编译运行：nvcc -O2 -arch=sm_75 03_streams_and_graph.cu -o demo03 && ./demo03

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

__global__ void tiny_add(float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] += 1.0f;
}

int main() {
    const int n = 1024;
    const size_t bytes = n * sizeof(float);
    const int num_kernels = 50;  // 模拟 Decode 一次发射 50 个小 kernel
    const int steps = 100;

    float *h_x = nullptr, *d_x = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_x, bytes, cudaHostAllocDefault));
    for (int i = 0; i < n; ++i) h_x[i] = 0.0f;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));

    // ---- 第 1 步：创建 2 条独立 Stream + 跨流接力事件 ----
    cudaStream_t stream_copy, stream_compute;
    CUDA_CHECK(cudaStreamCreate(&stream_copy));
    CUDA_CHECK(cudaStreamCreate(&stream_compute));

    cudaEvent_t ev_copied, start, stop;
    CUDA_CHECK(cudaEventCreate(&ev_copied));
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 拷贝流把数据搬上 GPU → 打标记 ev_copied → 计算流等标记到达再开算（不阻塞 CPU！）
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x, bytes, cudaMemcpyHostToDevice, stream_copy));
    CUDA_CHECK(cudaEventRecord(ev_copied, stream_copy));
    CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_copied, 0));

    // Warmup
    tiny_add<<<4, 256, 0, stream_compute>>>(d_x, n);
    CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    // ---- 第 2 步：测普通 Eager 循环（每步发 50 次 kernel）----
    CUDA_CHECK(cudaEventRecord(start, stream_compute));
    for (int s = 0; s < steps; ++s) {
        for (int k = 0; k < num_kernels; ++k) {
            tiny_add<<<4, 256, 0, stream_compute>>>(d_x, n);
        }
    }
    CUDA_CHECK(cudaEventRecord(stop, stream_compute));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float eager_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&eager_ms, start, stop));

    // ---- 第 3 步：录成 CUDA Graph（只录 1 次，每步只需 1 次 Launch！）----
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream_compute, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < num_kernels; ++k) {
        tiny_add<<<4, 256, 0, stream_compute>>>(d_x, n);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream_compute, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Warmup Graph
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream_compute));
    CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    CUDA_CHECK(cudaEventRecord(start, stream_compute));
    for (int s = 0; s < steps; ++s) {
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream_compute));
    }
    CUDA_CHECK(cudaEventRecord(stop, stream_compute));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float graph_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&graph_ms, start, stop));

    printf("Eager (50 launches/step): %.2f us/step\n", eager_ms * 1000.0f / steps);
    printf("Graph ( 1 launch /step) : %.2f us/step (speedup: %.2fx)\n",
           graph_ms * 1000.0f / steps, eager_ms / graph_ms);

    // ---- 第 4 步：逆序释放 ----
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(ev_copied));
    CUDA_CHECK(cudaStreamDestroy(stream_compute));
    CUDA_CHECK(cudaStreamDestroy(stream_copy));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFreeHost(h_x));
    return 0;
}
