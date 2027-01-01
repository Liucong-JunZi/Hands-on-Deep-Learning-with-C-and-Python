# Lab 07：Warp Shuffle 归约（`__shfl_down_sync` 算子标配）

> **难度**：⭐⭐⭐☆☆ ｜ **核心技能**：`__shfl_down_sync`、无 Shared Memory 归约、`block_reduce_sum` 模板  
> **与 AI Infra / 面试联系**：**Online Softmax、RMSNorm、LayerNorm、FlashAttention** 几乎每个大模型 kernel 都会用到这个函数。

---

## 1. 学习目标
- 理解 **Warp Shuffle** 如何让同一 Warp 内 32 个线程**直接通过寄存器交换数据**（不走 Shared Memory、不要 `__syncthreads()`）；
- 手写可复用的 `warp_reduce_sum` 与 `block_reduce_sum`。

## 算子公式与手算例子
$$\text{lane } i \leftarrow \text{lane } i + \text{lane } (i + \text{offset}), \quad \text{offset} = 16, 8, 4, 2, 1$$
- **手算例（简化成 4 线程）**：`val = [3, 1, 4, 2]`
  - `offset = 2`：`lane 0 = 3+4 = 7`，`lane 1 = 1+2 = 3`
  - `offset = 1`：`lane 0 = 7+3 = 10`（`lane 0` 拿到总和 `10`！）
- 同样把 `+` 换成 `fmaxf` 就得到 `warp_reduce_max`：`max([3,1,4,2]) = 4`。

## 2. 前置环境与编译命令
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo warp_reduce.cu main.cpp -o lab07
./lab07
ncu --set full -k regex:reduce --launch-skip 2 --launch-count 2 -o lab07_ncu ./lab07
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab07_warp_shuffle/
├── README.md
├── warp_reduce.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── warp_reduce.cu     # CUDA 实现：__global__ kernel + warp_reduce.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "warp_reduce.h"，负责造数据、对拍与打印指标
```
`warp_reduce.h` 接口声明：
```cpp
#pragma once
float launch_smem_tree_reduce(const float* h_in, float* h_out, int n);
float launch_warp_shfl_reduce(const float* h_in, float* h_out, int n, int block_size = 256);
```
标准模板（背熟它！）：
```cpp
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}
```
用 `__shared__ float smem[32];` 只存每个 Warp 的 `lane == 0` 的结果，再用 Warp 0 做第二次 `warp_reduce_sum`！

## 4. 分步任务与测试用例
- [ ] 实现 `warp_reduce_sum` 与 `block_reduce_sum`（支持任意 `blockDim.x <= 1024` 且为 32 的倍数）；
- [ ] 用它在 `N = 1 << 24` 上对比 **Lab 06 `reduce_v2`**；
- [ ] 额外实现 `warp_reduce_max`（把 `+=` 改成 `fmaxf`，**Lab 13 Online Softmax 直接复用！**）；
- [ ] 测试当 `blockDim.x = 128, 256, 512, 1024` 时结果均正确。

## 5. 预期输出样例
```text
[PASS] smem_tree_reduce : X.XX ms (XXX GB/s)
[PASS] warp_shfl_reduce : X.XX ms (XXX GB/s)  rel_err=X.XXe-07
```

## 6. 故意踩坑 / 常见报错对照
1. **在 `if (idx < n)` 里直接调 `__shfl_down_sync(0xffffffff, ...)`**：如果最后一个 Block 有部分线程没进 `if`，`0xffffffff` 掩码会匹配不到它们，导致**死锁或读到未定义值**！（应让越界线程先设 `val = 0.0f`，全体一起进入 shuffle。）
2. **混淆 `shfl_down_sync` 的结果位置**：`warp_reduce_sum` 结束后，**只有 `lane == 0` 拿到完整总和**；若想让全 Warp 32 个线程都拿到总和，改用 `__shfl_xor_sync` 或广播 `__shfl_sync(0xffffffff, val, 0)`！

## 7. 观察与思考题（面试高频）
1. 为什么 `__shfl_down_sync` 比 `__shared__` 更快？（不占用共享内存带宽、不插入 `__syncthreads()` 栅栏。）
2. 对比 `__shfl_down_sync` 和 `__shfl_xor_sync`（蝴蝶归约）的区别，各自适合什么场景？
3. 在 `ncu` 中对比 Lab 06 与 Lab 07 的 **Shared Memory 访问量** 和 **`Barrier Stall`**。

## 8. 本地实验记录
- 测试环境：Colab Tesla T4 (`sm_75`, 40 SMs, `320 GB/s`), `N = 1, 255, 256, 257, 16,777,216 (1 << 24)` — **全部 `[PASS]`**（`double` 参考累加）
- 裸跑 `./lab07` 带宽（`CUDA Event`, `N = 1<<24`）：
  - `smem_tree_reduce` (`grid=65536`)：`69.41 GB/s`（`rel_err = 5.11e-08`）
  - `warp_shfl_reduce` (`grid=160` + `Grid-Stride` + `smem[8]` 1-atomic/block)：**`219.85 GB/s`**（`rel_err = 1.19e-07`）
- 20 轮预热对照实验（`5 warmup + 20 runs`）：
  - `with __syncthreads` (`grid=160`): `min = 0.2886 ms (232.55 GB/s)`, `med = 0.2908 ms (230.74 GB/s)`
  - `NO __syncthreads` (`grid=160`): `min = 0.2882 ms (232.84 GB/s)`, `med = 0.2915 ms (230.20 GB/s)`
  - `smem[8]` 1-atomic/blk (`grid=160`): `min = 0.2882 ms (232.84 GB/s)`, `med = 0.2911 ms (230.56 GB/s)`
  - `smem[8]` 1-atomic/blk (`grid=320`): **`min = 0.2806 ms (239.13 GB/s)`, `med = 0.2836 ms (236.59 GB/s)`**
  - 踩坑对比：`grid=65536` 且每 Warp 各发 `atomicAdd`（`524,288` 次）时仅 **`36.16 GB/s`**！
- **`ncu` 精确指标对比（`N = 1<<24`, `--launch-skip 8 --launch-count 2`）**：
  - `Duration`：`1.60 ms` → **`324.86 µs`（`4.93×` 提速！相对 Lab 06 v1 `2.75 ms` 共 `8.46×`！）**
  - `DRAM Throughput`：`17.79%` → **`85.64%`**（吃满 T4 显存带宽墙！）
  - `L1/TEX Throughput`：`85.80%` → **`28.20%`**（彻底消除 Shared Memory 拥堵！）
  - `Executed Instructions`：`52,166,656` → **`4,232,864`**（暴降 **`12.3×`**，相对 Lab 06 v1 `154.9M` 降 **`36.6×`**！）
  - `Active Warps (Occupancy)`：`90.34%` → **`101.02%`**
