# Lab 03：Grid-Stride Loop（固定线程数处理任意大规模数据）

> **难度**：⭐☆☆☆☆ ｜ **核心技能**：Grid-Stride Loop、`cudaDeviceProp`、SM 并行度  
> **与 AI Infra / 面试联系**：生产级算子库（cuBLAS / FlashAttention / PyTorch）广泛采用 Grid-Stride Loop 提升硬件复用与可扩展性。

---

## 1. 学习目标
- 掌握 **Grid-Stride Loop** 写法，让固定数量的 Block 处理任意大小 `N` 的数组；
- 学会用 `cudaGetDeviceProperties` 查询当前 GPU 的 `multiProcessorCount`（SM 数量）。

## 算子公式与手算例子
- **算子**：$c_i = a_i + b_i$（同 Lab 01）
- **线程映射公式**（`stride = blockDim.x * gridDim.x`）：
  $$i = \text{idx},\; \text{idx} + \text{stride},\; \text{idx} + 2\cdot\text{stride},\; \dots < n$$
- **手算例**：设 `n = 10`, 总线程数 `stride = 4`：
  - `idx = 0` 处理 `i = 0, 4, 8`
  - `idx = 1` 处理 `i = 1, 5, 9`
  - `idx = 2` 处理 `i = 2, 6`
  - `idx = 3` 处理 `i = 3, 7`

## 2. 前置环境与编译命令
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo grid_stride.cu main.cpp -o lab03
./lab03
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab03_grid_stride/
├── README.md
├── grid_stride.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── grid_stride.cu     # CUDA 实现：__global__ kernel + grid_stride.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "grid_stride.h"，负责造数据、对拍与打印指标
```
`grid_stride.h` 接口声明：
```cpp
#pragma once
float launch_vec_add_1to1(const float* d_a, const float* d_b, float* d_c, int n);
float launch_vec_add_stride(const float* d_a, const float* d_b, float* d_c, int n, int grid_mult);
```
核心写法：
```cpp
__global__ void vec_add_stride(const float* a, const float* b, float* c, int n) {
    int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}
```

## 4. 分步任务与测试用例
- [ ] 查询 `prop.multiProcessorCount`（如 A100 为 108，H100 为 132）；
- [ ] 分别实现并对比 **A: 1 线程 1 元素（`grid = ceil(N/256)`）** 与 **B: Grid-Stride Loop（`grid = 1*SM, 8*SM, 32*SM`）**；
- [ ] 测试规模：`N = 100,000,000`（1 亿 float ≈ 400 MB/数组，共 ~1.2 GB，注意检查显卡显存够不够！不够可改 `1 << 26`）；
- [ ] 用 `CUDA Event` 测量两种方式耗时并计算有效 HBM 带宽 `GB/s`（`3 * N * 4 / time_s / 1e9`）。

## 5. 预期输出样例
```text
GPU: <型号> | SMs: 108
[PASS] 1-elem-per-thread   : X.XX ms (XXX GB/s)
[PASS] stride (grid=1*SM)  : X.XX ms (XXX GB/s)
[PASS] stride (grid=32*SM) : X.XX ms (XXX GB/s)
```

## 6. 故意踩坑 / 常见报错对照
1. **`int` 溢出**：当 `N` 非常大时，`idx` 和 `stride` 计算最好用 `size_t` 或确认在 `int` 范围内。
2. **`grid` 太小（如只起 `1` 个 Block）**：只用到了 1 个 SM，带宽会暴跌几十倍。
3. **显存不足（OOM）**：`N = 1e8` 三个数组约 1.2 GB；若用 `cudaMalloc` 忘了检查返回值，后面全错。

## 7. 观察与思考题（面试高频）
1. 为什么 `grid = 32 * num_SMs` 通常远快于 `grid = 1 * num_SMs`？
2. 相比“1 线程 1 元素”，Grid-Stride Loop 在 **线程创建/销毁开销** 和 **单线程数据复用（如先读一个公共常量）** 上有什么优势？
3. 在一个线程循环里，相邻线程在每一轮 `i` 访问的显存地址是否依然保持**合并访存（Coalesced）**？

## 8. 本地实验记录（Tesla T4, 40 SMs, 理论带宽 ~320 GB/s）
- GPU SM 数量：`40`
- `1-to-1`：**`261.7–264.1 GB/s`**（约 **82% 峰值带宽**）
- `stride`（`blocksize = 256`）：
  - `k = 1`（40 Blocks，25% Occupancy）：`146.83 GB/s`
  - `k = 4`（160 Blocks，100% Occupancy）：`203.45 GB/s`（**+39%**）
  - `k = 8`（320 Blocks）：`210.76 GB/s`
  - `k = 32`（1280 Blocks）：`227.00 GB/s`
  - `k = 64`（2560 Blocks）：`233.19 GB/s`
- 踩坑与结论：
  1. 首次把 `cudaMalloc/cudaMemcpy/cudaFree` 包进 `cudaEvent` 测出只有 `2.6–3.4 GB/s`（PCIe + 分配耗时）；改为 warmup 1 次并只包 kernel 后立刻恢复 `~262 GB/s`。
  2. T4 上 `vec_add` 极简，Grid-Stride 多出循环/分支开销，纯带宽略低于 `1-to-1`；但 `k=1 → 4 → 64` 清晰验证了 Occupancy 对掩盖显存延迟的作用。
