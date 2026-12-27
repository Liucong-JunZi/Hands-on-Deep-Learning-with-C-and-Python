#include "engine.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA Error %s:%d: %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err));            \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)

// =========================================================================
// Device 端：全部 ~10 个高频 Kernel 内置原语集中在这里！
//   同步与Warp: __syncthreads, __shfl_down_sync, __shfl_xor_sync
//   原子操作:   atomicAdd, atomicMin, atomicCAS
//   高速数学:   rsqrtf, fmaxf, __expf
// =========================================================================

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max_all(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        // __shfl_xor_sync 蝴蝶归约：结束后 32 个 lane 都拿到最大值
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    val = warp_reduce_max_all(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? smem[threadIdx.x] : -INFINITY;
    if (wid == 0) {
        val = warp_reduce_max_all(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();
    return smem[0];
}

// 模拟 Decode 单步：RMSNorm + 极简 Softmax-like score + 原子统计
__global__ void mini_decode_kernel(
    const float* __restrict__ kv_in,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int* __restrict__ stats_sum,
    int* __restrict__ stats_min,
    int* __restrict__ cas_lock,
    int hidden_size,
    float eps
) {
    int row = blockIdx.x;
    const float* x = kv_in + static_cast<size_t>(row) * hidden_size;
    float* y       = out   + static_cast<size_t>(row) * hidden_size;

    // 1) 平方和 (rsqrtf) + 行最大值 (fmaxf / __shfl_xor_sync)
    float sum_sq = 0.0f;
    float local_max = -INFINITY;
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
        local_max = fmaxf(local_max, v);
    }
    float total_sq = block_reduce_sum(sum_sq);
    float inv_rms  = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    float row_max  = block_reduce_max(local_max);

    // 2) 写出：RMSNorm * weight + 一点 __expf 演示
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float norm_v = x[i] * inv_rms * weight[i];
        float gate   = __expf(fminf(x[i] - row_max, 0.0f));
        y[i] = norm_v * gate;
    }

    // 3) 三个原子原语演示（仅每个 Block 的 0 号线程更新，避免热点竞争）
    if (threadIdx.x == 0) {
        atomicAdd(stats_sum, 1);
        atomicMin(stats_min, row);
        atomicCAS(cas_lock, 0, 1);  // 若值为 0 则抢锁写成 1
    }
}

// =========================================================================
// 进阶可选 API 备忘函数（单卡 T4 默认不执行外部依赖路径，只做记忆参照）
// =========================================================================
static void showcase_advanced_apis_note(float* d_kv) {
    // ⑦ 跨进程 IPC：让另一个进程直接访问同一块显存（零拷贝）
    cudaIpcMemHandle_t handle;
    CUDA_CHECK(cudaIpcGetMemHandle(&handle, d_kv));
    // 另一个进程中:
    //   void* remote_ptr = nullptr;
    //   cudaIpcOpenMemHandle(&remote_ptr, handle, cudaIpcMemLazyEnablePeerAccess);
    //   ...
    //   cudaIpcCloseMemHandle(remote_ptr);

    // ⑧ 多卡 P2P（需 >=2 张支持 P2P 的 GPU）:
    //   cudaDeviceEnablePeerAccess(peer_dev, 0);
    //   cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, stream);

    // ⑨ 外部信号量（需 Vulkan / POSIX fd 外部引擎）:
    //   cudaImportExternalSemaphore(&ext_sem, &desc);
    //   cudaWaitExternalSemaphoresAsync(&ext_sem, &params, 1, stream);
    //   cudaSignalExternalSemaphoresAsync(&ext_sem, &params, 1, stream);
    (void)handle;
}

EngineReport run_mini_kv_engine(int rows, int hidden_size, int repeats) {
    EngineReport rep;
    const size_t elems = static_cast<size_t>(rows) * hidden_size;
    const size_t bytes = elems * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(hidden_size) * sizeof(float);

    // ---------------- ① 设备 / 体检 / Occupancy ----------------
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    rep.sm_count = prop.multiProcessorCount;

    int min_grid = 0, best_block = 0;
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
        &min_grid, &best_block, mini_decode_kernel, 0, 0));
    rep.recommended_block = best_block;
    int block = (best_block >= 256) ? 256 : best_block;

    // 调大 Shared Mem / L1 缓存偏好（底层属性控制 API）
    CUDA_CHECK(cudaFuncSetAttribute(
        mini_decode_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    // ---------------- ② 显存管理全家桶 ----------------
    float* h_pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_pinned, bytes, cudaHostAllocDefault));
    for (size_t i = 0; i < elems; ++i) {
        h_pinned[i] = sinf(static_cast<float>(i % 97)) * 0.5f;
    }

    float *d_kv = nullptr, *d_weight = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kv, bytes));
    CUDA_CHECK(cudaMalloc(&d_weight, w_bytes));

    // 统一内存（Managed Memory）存小型统计变量，方便 CPU 直接读
    int *m_sum = nullptr, *m_min = nullptr, *m_cas = nullptr;
    CUDA_CHECK(cudaMallocManaged(&m_sum, sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&m_min, sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&m_cas, sizeof(int)));

    // ---------------- ④ Stream 与 Event ----------------
    cudaStream_t stream_copy, stream_compute;
    CUDA_CHECK(cudaStreamCreate(&stream_copy));
    CUDA_CHECK(cudaStreamCreate(&stream_compute));

    // 流有序异步分配（cudaMallocAsync / cudaFreeAsync）
    CUDA_CHECK(cudaMallocAsync(&d_out, bytes, stream_compute));

    cudaEvent_t ev_copied, ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_copied));
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    // ---------------- ③ 清零与异步搬运 ----------------
    std::vector<float> h_w(hidden_size, 1.0f);
    CUDA_CHECK(cudaMemset(d_out, 0, bytes));
    CUDA_CHECK(cudaMemsetAsync(m_sum, 0, sizeof(int), stream_copy));
    CUDA_CHECK(cudaMemsetAsync(m_cas, 0, sizeof(int), stream_copy));
    *m_min = 999999;

    CUDA_CHECK(cudaMemcpy(d_weight, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyAsync(d_kv, h_pinned, bytes, cudaMemcpyHostToDevice, stream_copy));
    CUDA_CHECK(cudaEventRecord(ev_copied, stream_copy));

    // 计算流等待拷贝流完成后再开算（多流接力标准写法！）
    CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_copied, 0));

    // Warmup
    mini_decode_kernel<<<rows, block, 0, stream_compute>>>(
        d_kv, d_weight, d_out, m_sum, m_min, m_cas, hidden_size, 1e-6f);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    // ---------------- ⑤ Event 精确计时：Eager ----------------
    CUDA_CHECK(cudaEventRecord(ev_start, stream_compute));
    for (int i = 0; i < repeats; ++i) {
        mini_decode_kernel<<<rows, block, 0, stream_compute>>>(
            d_kv, d_weight, d_out, m_sum, m_min, m_cas, hidden_size, 1e-6f);
    }
    CUDA_CHECK(cudaEventRecord(ev_stop, stream_compute));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    CUDA_CHECK(cudaEventElapsedTime(&rep.eager_ms, ev_start, ev_stop));
    rep.eager_ms /= repeats;

    std::vector<float> h_eager(elems);
    CUDA_CHECK(cudaMemcpy(h_eager.data(), d_out, bytes, cudaMemcpyDeviceToHost));

    // ---------------- ⑥ CUDA Graph 捕获与重放 ----------------
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream_compute, cudaStreamCaptureModeGlobal));
    mini_decode_kernel<<<rows, block, 0, stream_compute>>>(
        d_kv, d_weight, d_out, m_sum, m_min, m_cas, hidden_size, 1e-6f);
    CUDA_CHECK(cudaStreamEndCapture(stream_compute, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Warmup Graph
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream_compute));
    CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    CUDA_CHECK(cudaEventRecord(ev_start, stream_compute));
    for (int i = 0; i < repeats; ++i) {
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream_compute));
    }
    CUDA_CHECK(cudaEventRecord(ev_stop, stream_compute));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    CUDA_CHECK(cudaEventElapsedTime(&rep.graph_ms, ev_start, ev_stop));
    rep.graph_ms /= repeats;

    std::vector<float> h_graph(elems);
    CUDA_CHECK(cudaMemcpy(h_graph.data(), d_out, bytes, cudaMemcpyDeviceToHost));

    // 校验 Eager vs Graph 一致性
    for (size_t i = 0; i < elems; ++i) {
        rep.max_diff = fmaxf(rep.max_diff, fabsf(h_eager[i] - h_graph[i]));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    rep.global_min_bucket = *m_min;
    rep.cas_flag = *m_cas;

    // ⑦ 进阶 IPC 演示
    showcase_advanced_apis_note(d_kv);

    // ---------------- 清理资源（逆序释放） ----------------
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaEventDestroy(ev_copied));
    CUDA_CHECK(cudaFreeAsync(d_out, stream_compute));
    CUDA_CHECK(cudaStreamSynchronize(stream_compute));
    CUDA_CHECK(cudaStreamDestroy(stream_compute));
    CUDA_CHECK(cudaStreamDestroy(stream_copy));
    CUDA_CHECK(cudaFree(d_kv));
    CUDA_CHECK(cudaFree(d_weight));
    CUDA_CHECK(cudaFree(m_sum));
    CUDA_CHECK(cudaFree(m_min));
    CUDA_CHECK(cudaFree(m_cas));
    CUDA_CHECK(cudaFreeHost(h_pinned));
    return rep;
}
