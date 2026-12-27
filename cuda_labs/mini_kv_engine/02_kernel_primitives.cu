// 台阶 2：只学【~10 个高频 Kernel 内置原语】，拆成 3 个互不干扰的迷你 Kernel！
// 编译运行：nvcc -O2 -arch=sm_75 02_kernel_primitives.cu -o demo02 && ./demo02
//
// 小结地图：
//   - demo_reduce_sum   : __shared__, __syncthreads, __shfl_down_sync
//   - demo_math_and_max : fmaxf, __shfl_xor_sync, rsqrtf, __expf
//   - demo_atomics      : atomicAdd, atomicMin, atomicCAS

#include <cuda_runtime.h>
#include <cmath>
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

// ---------------- 小例 1：1 个 Warp（32 线程）直接用寄存器求和 ----------------
// 数据流（以 offset=16,8,4,2,1 折半）：
//   lane 0 陆续加进 lane 16, 8, 4, 2, 1 的值 → 最后 lane 0 拿到总和
__global__ void demo_reduce_sum(const float* in, float* out) {
    float val = in[threadIdx.x];  // 32 个线程各拿 1 个数

    // ① __shfl_down_sync: 从 (lane + offset) 号线程直接把值拉进寄存器
    //    注意：32 个线程必须【一起】执行这行，不能包在只有部分线程进入的 if 里
    for (int offset = 16; offset > 0; offset = offset / 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    // ② __shared__ + __syncthreads 演示（放进片上共享内存再同步）
    __shared__ float smem[32];
    smem[threadIdx.x] = val;
    __syncthreads();  // 同一个 Block 内所有线程互相等待写完

    if (threadIdx.x == 0) {
        *out = smem[0];  // 0 号线程把总和写回显存
    }
}

// ---------------- 小例 2：最大值 + 倒数平方根 + 快速 exp ----------------
__global__ void demo_math_and_max(const float* in, float* out) {
    float val = in[threadIdx.x];

    // ① fmaxf: 单精度硬件取最大值；__shfl_xor_sync: 蝴蝶交换，结束后 32 人【都】拿到最大值
    float row_max = val;
    for (int offset = 16; offset > 0; offset = offset / 2) {
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, offset));
    }

    // ② rsqrtf: 硬件快速 1 / sqrt(x)（RMSNorm 标配）
    float inv_sqrt = rsqrtf(val * val + 1e-6f);

    // ③ __expf: 硬件快速近似 e^x（Softmax 标配，减去最大值防溢出）
    float safe_exp = __expf(val - row_max);

    out[threadIdx.x] = inv_sqrt * safe_exp;
}

// ---------------- 小例 3：3 个常用原子操作（避免多线程同时写互相覆盖）----------------
__global__ void demo_atomics(int* sum_out, int* min_out, int* lock_out) {
    int tid = threadIdx.x;
    atomicAdd(sum_out, 1);           // 原子加：32 个线程都 +1 → 结果一定是 32
    atomicMin(min_out, tid + 10);    // 原子取小：结果一定是 10
    atomicCAS(lock_out, 0, tid + 1); // 原子比较交换：只有第 1 个看到 0 的线程能写成功！
}

int main() {
    float h_in[32], h_out[32];
    for (int i = 0; i < 32; ++i) h_in[i] = static_cast<float>(i + 1);  // 1..32，总和 = 528

    float *d_in = nullptr, *d_sum = nullptr, *d_math = nullptr;
    int *d_asum = nullptr, *d_amin = nullptr, *d_lock = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_math, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_asum, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_amin, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_lock, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_in, h_in, 32 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_asum, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(d_lock, 0, sizeof(int)));
    int init_min = 999;
    CUDA_CHECK(cudaMemcpy(d_amin, &init_min, sizeof(int), cudaMemcpyHostToDevice));

    demo_reduce_sum<<<1, 32>>>(d_in, d_sum);
    demo_math_and_max<<<1, 32>>>(d_in, d_math);
    demo_atomics<<<1, 32>>>(d_asum, d_amin, d_lock);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float got_sum = 0.0f;
    int got_asum = 0, got_amin = 0, got_lock = 0;
    CUDA_CHECK(cudaMemcpy(&got_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out, d_math, 32 * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_asum, d_asum, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_amin, d_amin, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_lock, d_lock, sizeof(int), cudaMemcpyDeviceToHost));

    printf("[1] demo_reduce_sum : %.1f (expected 528.0)\n", got_sum);
    printf("[2] demo_math_max   : out[31] = %.6f (val=32, max=32)\n", h_out[31]);
    printf("[3] demo_atomics    : atomicAdd=%d (exp 32), atomicMin=%d (exp 10), atomicCAS winner=%d\n",
           got_asum, got_amin, got_lock);

    CUDA_CHECK(cudaFree(d_in));   CUDA_CHECK(cudaFree(d_sum));  CUDA_CHECK(cudaFree(d_math));
    CUDA_CHECK(cudaFree(d_asum)); CUDA_CHECK(cudaFree(d_amin)); CUDA_CHECK(cudaFree(d_lock));
    return 0;
}
