#include "engine.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// CUDA_CHECK: 包装所有返回 cudaError_t 的 Runtime API
// 作用: 出错时打印文件名、行号与可读错误原因并立刻退出（CUDA 不会自动抛异常）
//   - cudaGetErrorString(err): 将错误码转成可读字符串
#define CUDA_CHECK(call) do {                                            \
    cudaError_t err = (call);                                            \
    if (err != cudaSuccess) {                                            \
        fprintf(stderr, "CUDA Error %s:%d: %s\n",                        \
                __FILE__, __LINE__, cudaGetErrorString(err));            \
        exit(EXIT_FAILURE);                                              \
    }                                                                    \
} while (0)

// =========================================================================
// Device 端：全部 ~10 个高频 Kernel 内置原语（逐个带用法注释）
// =========================================================================

// __device__: 只能被 GPU 端函数调用、在 GPU 上执行
// __forceinline__: 建议编译器直接内联展开，消除函数调用开销
__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        // __shfl_down_sync(mask, var, delta):
        //   - mask=0xffffffff: 参与通信的 32 个 lane（必须全 Warp 一起到达，不可放进部分线程的 if！）
        //   - var=val: 当前线程要共享的寄存器值
        //   - delta=offset: 从 (lane + offset) 号线程把值拉过来（不走 Shared Memory、不要 __syncthreads）
        //   - 结束时只有 lane 0 拿到完整总和
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max_all(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        // __shfl_xor_sync(mask, var, laneMask):
        //   - 蝴蝶交换：当前 lane 与 (lane ^ offset) 号线程互换数值
        //   - 结束后 32 个 lane【全部】拿到同一个最大值（省掉广播步骤）
        // fmaxf(a, b): GPU 硬件单精度取最大值指令（自动正确处理 NaN/负数）
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    // __shared__: 分配在 SM 片上共享内存，同一 Block 内所有线程可见，延迟仅 ~20-30 cycles
    __shared__ float smem[32];  // 最多支持 1024 线程 = 32 个 Warp
    int lane = threadIdx.x & 31;  // 等价于 threadIdx.x % 32（Warp 内编号 0..31）
    int wid  = threadIdx.x >> 5;  // 等价于 threadIdx.x / 32（Warp 编号）

    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;

    // __syncthreads(): Block 内栅栏同步，确保所有 Warp 都已写入 smem 后再往下读
    // 坑: 绝不能放进只有部分线程进入的 if 里（会死锁），也不能跨 Block 同步！
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = val;
    }
    __syncthreads();  // 确保广播回全 Block 前 smem[0] 已写完
    return smem[0];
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

// __global__: Host 启动、Device 执行的 Kernel 函数，返回值必须是 void
// __restrict__: 向编译器承诺各指针指向的内存不重叠，便于生成只读缓存/向量化指令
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
    int row = blockIdx.x;  // 1 个 Block 处理 1 行（1 个 token）
    const float* x = kv_in + static_cast<size_t>(row) * hidden_size;
    float* y       = out   + static_cast<size_t>(row) * hidden_size;

    // 1) Grid/Block-Stride 遍历当前行：算平方和 + 行最大值
    float sum_sq = 0.0f;
    float local_max = -INFINITY;  // 坑: 求最大值初始值必须是 -INFINITY，不能是 0.0f！
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float v = x[i];
        sum_sq += v * v;
        local_max = fmaxf(local_max, v);
    }
    float total_sq = block_reduce_sum(sum_sq);

    // rsqrtf(x): 硬件快速倒数平方根 1.0f / sqrtf(x)，RMSNorm/LayerNorm 标配
    float inv_rms  = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    float row_max  = block_reduce_max(local_max);

    // 2) 写出：RMSNorm * weight * 简化版 exp gate
    for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        float norm_v = x[i] * inv_rms * weight[i];
        // __expf(x): 快速硬件近似 e^x（走 SFU 单元，比标准 expf 快，精度略低，Softmax 常用）
        float gate   = __expf(fminf(x[i] - row_max, 0.0f));
        y[i] = norm_v * gate;
    }

    // 3) 三个高频原子原语演示（仅每个 Block 的 0 号线程写全局，避免热点竞争）
    if (threadIdx.x == 0) {
        // atomicAdd(addr, val): 原子地执行 *addr += val，并返回【修改前】的旧值
        atomicAdd(stats_sum, 1);
        // atomicMin(addr, val): 原子地执行 *addr = min(*addr, val)，返回旧值（如 cuda-girth 求最小环长）
        atomicMin(stats_min, row);
        // atomicCAS(addr, compare, val): Compare-And-Swap
        //   若 *addr == compare，则写入 val；否则不改；总是返回【修改前】的旧值（无锁编程/抢锁核心）
        atomicCAS(cas_lock, 0, 1);
    }
}

// =========================================================================
// 进阶可选 API 备忘函数（单卡 T4 可运行 IPC；多卡 P2P 与外部信号量为注释对照）
// =========================================================================
static void showcase_advanced_apis_note(float* d_kv) {
    // ⑦ 跨进程 IPC（Inter-Process Communication）: 让多进程零拷贝共享同一块显存
    cudaIpcMemHandle_t handle;
    // cudaIpcGetMemHandle(&handle, devPtr): 把本进程显存指针打包成可跨进程传递的句柄（64B）
    CUDA_CHECK(cudaIpcGetMemHandle(&handle, d_kv));
    // 另一进程中:
    //   cudaIpcOpenMemHandle(&remote_ptr, handle, cudaIpcMemLazyEnablePeerAccess):
    //     将句柄映射成另一进程可用的显存指针（不发生数据拷贝）
    //   cudaIpcCloseMemHandle(remote_ptr):
    //     解除映射（不会释放原进程显存，原进程仍负责 cudaFree）

    // ⑧ 多卡 P2P（Peer-to-Peer，卡对卡直传，绕过 CPU 内存）:
    //   cudaDeviceEnablePeerAccess(peer_dev, 0):
    //     开启当前卡直接访问 peer_dev 卡显存的 NVLink/PCIe 通道（第 2 个参数保留为 0）
    //   cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, stream):
    //     异步把 src_dev 卡上显存直接拷到 dst_dev 卡

    // ⑨ 外部信号量（与 Vulkan / 视频解码器 / 异构引擎同步接力）:
    //   cudaImportExternalSemaphore(&ext_sem, &desc):
    //     从 OS fd/handle 导入外部信号量对象
    //   cudaWaitExternalSemaphoresAsync(&ext_sem, &params, 1, stream):
    //     让 CUDA stream 等待外部硬件发出的“已完成”信号再开算
    //   cudaSignalExternalSemaphoresAsync(&ext_sem, &params, 1, stream):
    //     CUDA stream 算完后通知外部硬件可以接力
    (void)handle;
}

EngineReport run_mini_kv_engine(int rows, int hidden_size, int repeats) {
    EngineReport rep;
    const size_t elems   = static_cast<size_t>(rows) * hidden_size;
    const size_t bytes   = elems * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(hidden_size) * sizeof(float);

    // ---------------- ① 设备 / 体检 / Occupancy / 属性控制 ----------------
    // cudaSetDevice(deviceId): 指定当前 Host 线程后续所有 CUDA 操作落到哪张 GPU（单卡为 0）
    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp prop;
    // cudaGetDeviceProperties(&prop, deviceId): 读取显卡硬件参数（name, multiProcessorCount, sharedMemPerBlock 等）
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    rep.sm_count = prop.multiProcessorCount;

    int min_grid = 0, best_block = 0;
    // cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, func, dynamicSMemSize, blockSizeLimit):
    //   自动计算能让 SM 理论 Occupancy 最高（同时能填满显卡）的推荐 blockSize 和最小 gridSize
    CUDA_CHECK(cudaOccupancyMaxPotentialBlockSize(
        &min_grid, &best_block, mini_decode_kernel, 0, 0));
    rep.recommended_block = best_block;
    int block = (best_block >= 256) ? 256 : best_block;

    // cudaFuncSetAttribute(func, attr, value): 精细调节某个 kernel 的硬件资源属性
    //   此处 PreferredSharedMemoryCarveout = MaxShared 表示尽量多划 Shared Mem（减少 L1）
    CUDA_CHECK(cudaFuncSetAttribute(
        mini_decode_kernel,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));

    // ---------------- ② 显存管理全家桶 ----------------
    float* h_pinned = nullptr;
    // cudaHostAlloc(&ptr, size, flags): 在 Host 上分配【锁页内存 Pinned Memory】
    //   不会被操作系统 swap 换页，GPU DMA 可直传 PCIe；flags=cudaHostAllocDefault 为常规锁页
    //   坑: 必须配对用 cudaFreeHost() 释放，绝不能用 free()！
    CUDA_CHECK(cudaHostAlloc(&h_pinned, bytes, cudaHostAllocDefault));
    for (size_t i = 0; i < elems; ++i) {
        h_pinned[i] = sinf(static_cast<float>(i % 97)) * 0.5f;
    }

    float *d_kv = nullptr, *d_weight = nullptr, *d_out = nullptr;
    // cudaMalloc(&devPtr, size): 在 GPU 显存上分配 size 字节（返回 Device 指针，默认 256B 对齐）
    CUDA_CHECK(cudaMalloc(&d_kv, bytes));
    CUDA_CHECK(cudaMalloc(&d_weight, w_bytes));

    // cudaMallocManaged(&devPtr, size): 分配【统一内存 Unified Memory】
    //   CPU 和 GPU 共用同一个指针，驱动按需在两侧自动迁页（适合少量控制变量/原型开发）
    int *m_sum = nullptr, *m_min = nullptr, *m_cas = nullptr;
    CUDA_CHECK(cudaMallocManaged(&m_sum, sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&m_min, sizeof(int)));
    CUDA_CHECK(cudaMallocManaged(&m_cas, sizeof(int)));

    // ---------------- ④ Stream 与 Event ----------------
    cudaStream_t stream_copy, stream_compute;
    // cudaStreamCreate(&stream): 创建一条独立的异步任务队列（不同非默认流之间可并发重叠）
    CUDA_CHECK(cudaStreamCreate(&stream_copy));
    CUDA_CHECK(cudaStreamCreate(&stream_compute));

    // cudaMallocAsync(&devPtr, size, stream): 流有序显存池异步分配（无需全局同步，快于频繁 cudaMalloc）
    CUDA_CHECK(cudaMallocAsync(&d_out, bytes, stream_compute));

    cudaEvent_t ev_copied, ev_start, ev_stop;
    // cudaEventCreate(&event): 创建一个可插入 Stream 的 GPU 事件书签（用于跨流同步或高精度计时）
    CUDA_CHECK(cudaEventCreate(&ev_copied));
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    // ---------------- ③ 清零与异步搬运 ----------------
    std::vector<float> h_w(hidden_size, 1.0f);
    // cudaMemset(devPtr, value, countBytes): 按【字节】填充显存（坑: 只能安全填 0，填 1 会变成 0x01010101）
    CUDA_CHECK(cudaMemset(d_out, 0, bytes));
    // cudaMemsetAsync(devPtr, value, countBytes, stream): 异步版按字节填充，排进指定 stream
    CUDA_CHECK(cudaMemsetAsync(m_sum, 0, sizeof(int), stream_copy));
    CUDA_CHECK(cudaMemsetAsync(m_cas, 0, sizeof(int), stream_copy));
    *m_min = 999999;

    // cudaMemcpy(dst, src, bytes, kind): 同步内存拷贝，阻塞 CPU 直到完成
    //   kind: cudaMemcpyHostToDevice / DeviceToHost / DeviceToDevice
    CUDA_CHECK(cudaMemcpy(d_weight, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
    // cudaMemcpyAsync(dst, src, bytes, kind, stream): 异步拷贝（Host 端必须是 Pinned Memory 才真异步！）
    CUDA_CHECK(cudaMemcpyAsync(d_kv, h_pinned, bytes, cudaMemcpyHostToDevice, stream_copy));
    // cudaEventRecord(event, stream): 往 stream 队列插入打卡标记（GPU 跑到该位置才触发/记时间戳）
    CUDA_CHECK(cudaEventRecord(ev_copied, stream_copy));

    // cudaStreamWaitEvent(stream, event, flags): 让 stream_compute 等 ev_copied 触发后再往下跑
    //   只卡 GPU 端依赖，【不阻塞 CPU】，是多流接力/通信计算重叠的标准写法！
    CUDA_CHECK(cudaStreamWaitEvent(stream_compute, ev_copied, 0));

    // Warmup（避开冷启动与降频噪声）
    mini_decode_kernel<<<rows, block, 0, stream_compute>>>(
        d_kv, d_weight, d_out, m_sum, m_min, m_cas, hidden_size, 1e-6f);
    // cudaGetLastError(): 非阻塞检查最近一次 <<<...>>> 的【启动期错误】（如 block 超限、参数非法）
    CUDA_CHECK(cudaGetLastError());
    // cudaStreamSynchronize(stream): 阻塞 CPU 直到指定 stream 的前面任务全部完成
    CUDA_CHECK(cudaStreamSynchronize(stream_compute));

    // ---------------- ⑤ Event 精确计时：Eager ----------------
    CUDA_CHECK(cudaEventRecord(ev_start, stream_compute));
    for (int i = 0; i < repeats; ++i) {
        mini_decode_kernel<<<rows, block, 0, stream_compute>>>(
            d_kv, d_weight, d_out, m_sum, m_min, m_cas, hidden_size, 1e-6f);
    }
    CUDA_CHECK(cudaEventRecord(ev_stop, stream_compute));
    // cudaEventSynchronize(event): 阻塞 CPU 直到 GPU 盖好 ev_stop 时间戳（ElapsedTime 前必加！）
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    // cudaEventElapsedTime(&ms, start, stop): 计算两个事件之间的 GPU 实际耗时（单位: 毫秒 ms）
    CUDA_CHECK(cudaEventElapsedTime(&rep.eager_ms, ev_start, ev_stop));
    rep.eager_ms /= repeats;

    std::vector<float> h_eager(elems);
    CUDA_CHECK(cudaMemcpy(h_eager.data(), d_out, bytes, cudaMemcpyDeviceToHost));

    // ---------------- ⑥ CUDA Graph 捕获与重放 ----------------
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    // cudaStreamBeginCapture(stream, mode): 开启图捕获（此后往该非默认 stream 发射的 kernel 只录制、不真算）
    //   坑: Capture 期间禁止 CPU-GPU 同步（如 cudaDeviceSynchronize / 同步 cudaMemcpy）！
    CUDA_CHECK(cudaStreamBeginCapture(stream_compute, cudaStreamCaptureModeGlobal));
    mini_decode_kernel<<<rows, block, 0, stream_compute>>>(
        d_kv, d_weight, d_out, m_sum, m_min, m_cas, hidden_size, 1e-6f);
    // cudaStreamEndCapture(stream, &graph): 结束捕获，生成 DAG 蓝图对象 cudaGraph_t
    CUDA_CHECK(cudaStreamEndCapture(stream_compute, &graph));
    // cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0): 把蓝图实例化成可执行对象 cudaGraphExec_t
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Warmup Graph（捕获阶段没真执行，至少 Launch 一次输出才有值）
    // cudaGraphLaunch(graphExec, stream): 只需 1 次 CPU 调用，把整张图提交到 stream 执行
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
    // cudaDeviceSynchronize(): 阻塞 CPU 直到整张 GPU 所有流全部执行完毕并捕获执行期错误
    //   （读取 Unified Memory 变量 m_min / m_cas 前必须确保 GPU 已写完！）
    CUDA_CHECK(cudaDeviceSynchronize());
    rep.global_min_bucket = *m_min;
    rep.cas_flag = *m_cas;

    // ⑦ 进阶 IPC 演示
    showcase_advanced_apis_note(d_kv);

    // ---------------- 清理资源（逆序释放，避免悬垂依赖） ----------------
    // cudaGraphExecDestroy / cudaGraphDestroy: 分别释放可执行实例与蓝图对象
    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    // cudaEventDestroy: 释放事件句柄
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaEventDestroy(ev_copied));
    // cudaFreeAsync(devPtr, stream): 把显存归还给流有序内存池（需等待 stream 执行完后再销毁流）
    CUDA_CHECK(cudaFreeAsync(d_out, stream_compute));
    CUDA_CHECK(cudaStreamSynchronize(stream_compute));
    // cudaStreamDestroy: 销毁异步流
    CUDA_CHECK(cudaStreamDestroy(stream_compute));
    CUDA_CHECK(cudaStreamDestroy(stream_copy));
    // cudaFree: 释放 Device 显存（cudaMalloc 与 cudaMallocManaged 都用它释放）
    CUDA_CHECK(cudaFree(d_kv));
    CUDA_CHECK(cudaFree(d_weight));
    CUDA_CHECK(cudaFree(m_sum));
    CUDA_CHECK(cudaFree(m_min));
    CUDA_CHECK(cudaFree(m_cas));
    // cudaFreeHost: 释放 cudaHostAlloc 分配的 Pinned Memory（不能用 free()！）
    CUDA_CHECK(cudaFreeHost(h_pinned));
    return rep;
}
