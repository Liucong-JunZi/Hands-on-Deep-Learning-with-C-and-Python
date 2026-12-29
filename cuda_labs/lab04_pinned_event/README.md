# Lab 04：Pinned Memory + 异步拷贝 + CUDA Event 精准计时

> **难度**：⭐⭐☆☆☆ ｜ **核心技能**：`cudaHostAlloc`、DMA、`cudaEventElapsedTime`  
> **与 AI Infra / 面试联系**：**多级 KV Cache（HBM ↔ DRAM）** 与 DataLoader 的性能瓶颈常常就卡在“是不是 Pinned Memory”。

---

## 1. 学习目标
- 理解 **Pageable Memory（普通 `malloc`/`new`）** vs **Pinned Memory（锁页内存 `cudaHostAlloc`）** 的 DMA 传输差异；
- 掌握唯一靠谱的 GPU 计时模板：**Warmup + `cudaEventRecord` + `cudaEventSynchronize` + `cudaEventElapsedTime`**。

## 算子公式与手算例子
- **有效传输带宽公式**：
  $$\text{BW (GB/s)} = \frac{\text{bytes}}{\text{time\_ms} \times 10^{-3} \times 10^9} = \frac{\text{bytes}}{\text{time\_ms} \times 10^6}$$
- **手算例**：拷贝 `256 MB`（`268,435,456` 字节）耗时 `10.0 ms`：
  - $\text{BW} = 268{,}435{,}456 / (10.0 \times 10^6) \approx \mathbf{26.8\text{ GB/s}}$（接近 PCIe 4.0 x16 实测上限）

## 2. 前置环境与编译命令
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo pinned_copy.cu main.cpp -o lab04
./lab04
# 可选：对比 PCIe 带宽理论上限（如 PCIe 4.0 x16 单向理论 ~31.5 GB/s，实测 ~25 GB/s）
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab04_pinned_event/
├── README.md
├── pinned_copy.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── pinned_copy.cu     # CUDA 实现：__global__ kernel + pinned_copy.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "pinned_copy.h"，负责造数据、对拍与打印指标
```
`pinned_copy.h` 接口声明：
```cpp
#pragma once
#include <cstddef>
void bench_h2d_d2h(size_t bytes, bool pinned, float* h2d_gbs, float* d2h_gbs);
```
测试传输大小：`bytes = 64 MB, 256 MB, 512 MB`。

## 4. 分步任务与测试用例
- [ ] 用 `malloc` 分配 Host 内存，用 `cudaEvent` 分别测 **H2D** 与 **D2H** 带宽（至少预热 2 次、测 10 次取中位数）；
- [ ] 用 `cudaHostAlloc(&h_ptr, bytes, cudaHostAllocDefault)` 分配锁页内存，测同样大小的 **H2D** 与 **D2H** 带宽；
- [ ] 对照实验：再用 `std::chrono::high_resolution_clock` **不加 `cudaDeviceSynchronize()`** 直接包住 `cudaMemcpyAsync`，看看会测出多少“虚假的极小耗时”！
- [ ] 释放资源时，Pinned Memory 必须用 **`cudaFreeHost`**（不能用 `free()`！）。

## 5. 预期输出样例
```text
Size = 256 MB:
  Pageable H2D : XX.X GB/s | D2H : XX.X GB/s
  Pinned   H2D : XX.X GB/s | D2H : XX.X GB/s  (明显接近 PCIe 上限)
```

## 6. 故意踩坑 / 常见报错对照
1. **用 `free()` 释放 `cudaHostAlloc` 内存**：会直接崩溃或引发未定义行为，必须用 `cudaFreeHost()`。
2. **忘记在 `cudaEventElapsedTime` 前调 `cudaEventSynchronize(stop)`**：会返回 `cudaErrorNotReady` 或垃圾值。
3. **没有 Warmup**：首次拷贝包含驱动页表建立开销，结果偏慢。

## 7. 观察与思考题（面试高频）
1. 为什么普通 `malloc` 内存做 H2D 拷贝比 Pinned Memory 慢？（提示：CPU 端多了一次 Staging Buffer 中转，防操作系统换页。）
2. 既然 Pinned Memory 这么快，为什么不能把机器上所有内存都锁成 Pinned Memory？
3. 为什么 PyTorch `DataLoader(pin_memory=True)` 能加速训练？这和 **多级 KV Cache（DRAM→HBM）** 有什么关系？

## 8. 本地实验记录
- 测试环境：Colab Tesla T4 (`sm_75`, PCIe Gen3 x16 理论单向 `15.75 GB/s`)，`bytes = 102,400,000` (`~97.7 MiB`)
- Pageable H2D / D2H：`3.13 GB/s` / `1.02 GB/s`
- Pinned H2D / D2H：`12.20 GB/s` / `13.08 GB/s`（H2D 快 **3.9×**，D2H 快 **12.8×**！）
- 不加同步的假耗时：`____ ms`（可选对照）
