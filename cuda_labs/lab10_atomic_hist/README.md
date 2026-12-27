# Lab 10：原子操作竞争实验（`atomicAdd` / 私有直方图优化）

> **难度**：⭐⭐☆☆☆ ｜ **核心技能**：`atomicAdd`、Shared Memory 私有化（Privatization）、热点竞争  
> **与 AI Infra / 面试联系**：**直接关联你的简历项目 `cuda-girth`（`atomicCAS` / `atomicMin`）**！做完这题就能在面试里把“为什么减少原子竞争能提速”讲得有数据有原理。

---

## 1. 学习目标
- 量化全局内存 `atomicAdd` 在**高竞争场景**下的性能灾难；
- 学会用 **Block 级 Shared Memory 私有化**把全局原子冲突降低几个数量级。

## 算子公式与手算例子
$$\text{hist}[b] = \sum_{i=0}^{n-1} \mathbb{1}(\text{data}[i] == b), \quad b \in [0, 255]$$
- **手算例**：`data = [2, 5, 2, 2, 5, 0]`
  - 输出：`hist[0] = 1, hist[2] = 3, hist[5] = 2`，其余全 `0`（所有桶之和 = `n = 6`）。

## 2. 前置环境与编译命令
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo histogram.cu main.cpp -o lab10
./lab10
ncu --set full -k regex:hist --launch-skip 1 --launch-count 2 -o lab10_ncu ./lab10
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab10_atomic_hist/
├── README.md
├── histogram.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── histogram.cu     # CUDA 实现：__global__ kernel + histogram.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "histogram.h"，负责造数据、对拍与打印指标
```
`histogram.h` 接口声明：
```cpp
#pragma once
#include <cstdint>
float launch_hist_global(const uint8_t* h_data, uint32_t* h_hist, int n);
float launch_hist_smem(const uint8_t* h_data, uint32_t* h_hist, int n);
```
统计 `N = 1 << 25` 个 `uint8_t`（范围 `0..255`）的直方图 `hist[256]`：
- `hist_global`：所有线程直接 `atomicAdd(&global_hist[data[i]], 1)`；
- `hist_smem`：每个 Block 初始化 `__shared__ uint32_t local_hist[256]` → `__syncthreads()` → 块内原子累加 → `__syncthreads()` → 一次性 `atomicAdd` 回 `global_hist`。

## 4. 分步任务与测试用例
- [ ] 测试 **两种分布**：
  1. **均匀分布**（`0..255` 随机）；
  2. **极端倾斜分布**（所有元素全是 `42`！模拟图算法/MoE 路由热点）；
- [ ] 每次启动 kernel 前记得用 `cudaMemset(d_hist, 0, 256 * sizeof(uint32_t))` 清零；
- [ ] 与 CPU 统计结果逐桶完全比对（要求 **0 差异**）。

## 5. 预期输出样例
```text
[Uniform]  global: XX.XX ms | smem: X.XX ms (speedup X.XXx) | [PASS]
[Skewed42] global: XX.XX ms | smem: X.XX ms (speedup X.XXx) | [PASS]
```

## 6. 故意踩坑 / 常见报错对照
1. **忘记清零 `local_hist` 或 `global_hist`**：重复运行多次结果会一直往上叠加。
2. **忘记两次 `__syncthreads()`**：第一次在清零后、第二次在把 `local_hist` 写回全局前；漏任何一次都会错。

## 7. 观察与思考题（面试高频）
1. 对比 `Uniform` 和 `Skewed42`，为什么 `Skewed42` 下 `hist_global` 慢了那么多？
2. 迁移到你的 **`cuda-girth`**：当大图里存在超级节点（Degree 很大）时，多个线程同时对 `best_girth` 做 `atomicMin` 会发生什么？怎么优化？（提示：先在寄存器/Warp 内求局部最小值，再 `atomicMin` 回全局！）

## 8. 本地实验记录
- Uniform (`global` vs `smem`)：`____ ms` vs `____ ms`
- Skewed42 (`global` vs `smem`)：`____ ms` vs `____ ms`
- 迁移到 `cuda-girth` 的优化灵感：`________`
