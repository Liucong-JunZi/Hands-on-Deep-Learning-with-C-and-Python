# Lab 06：共享内存树形归约（`Reduce Sum` 面试必考题）

> **难度**：⭐⭐☆☆☆ ｜ **核心技能**：Tree Reduction、Warp Divergence、Block-to-Grid 两阶段归约  
> **与 AI Infra / 面试联系**：Softmax、RMSNorm、LayerNorm、Loss 计算全部建立在 **并行归约（Reduction）** 之上，是 CUDA 面试第一高频手写题。

---

## 1. 学习目标
- 独立手写无 bug 的 **Shared Memory Tree Reduction**；
- 亲手量化 **跨步折半（严重分支发散）** vs **顺序寻址（消除 Warp Divergence & Bank Conflict）** 的性能差异。

## 算子公式与手算例子
$$s = \sum_{i=0}^{n-1} x_i$$
- **手算例（树形归约）**：`x = [1, 2, 3, 4, 5, 6, 7, 8]`（`BLOCK = 8`）
  - 步 1（`stride=4`）：`[1+5, 2+6, 3+7, 4+8] = [6, 8, 10, 12]`
  - 步 2（`stride=2`）：`[6+10, 8+12] = [16, 20]`
  - 步 3（`stride=1`）：`[16+20] = [36]`

## 2. 前置环境与编译命令
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo reduce.cu main.cpp -o lab06
./lab06
ncu --set full -k regex:reduce --launch-skip 2 --launch-count 2 -o lab06_ncu ./lab06
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab06_tree_reduce/
├── README.md
├── reduce.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── reduce.cu     # CUDA 实现：__global__ kernel + reduce.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "reduce.h"，负责造数据、对拍与打印指标
```
`reduce.h` 接口声明：
```cpp
#pragma once
float launch_reduce_v1_divergent(const float* h_in, float* h_out, int n);
float launch_reduce_v2_sequential(const float* h_in, float* h_out, int n);
float launch_reduce_v3_first_add(const float* h_in, float* h_out, int n);
```
- `v1`（跨步，发散严重）：`for (int s = 1; s < blockDim.x; s *= 2) { if (tid % (2*s) == 0) smem[tid] += smem[tid + s]; __syncthreads(); }`
- `v2`（顺序寻址，推荐）：`for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (tid < s) smem[tid] += smem[tid + s]; __syncthreads(); }`
- 每个 Block 的部分和 `smem[0]` 写到 `block_sums[blockIdx.x]`（或 `atomicAdd` 汇总）。

## 4. 分步任务与测试用例
- [ ] 实现 `v1` 和 `v2`，**注意 CPU 参考值用 `double` 累加**（避免大数组 FP32 累加精度损失误判！）；
- [ ] 额外优化（可选 `v3`）：每个线程先在 Global Memory 读 2 个元素相加再进 `smem`（消除“一半线程搬进来啥也不干”的浪费）；
- [ ] 测试 `N = 1, 255, 256, 257, (1 << 24)`；
- [ ] 用 `CUDA Event` 测耗时与有效带宽 `GB/s`（`N * 4 / time_s / 1e9`）。

## 5. 预期输出样例
```text
[PASS] reduce_v1 (divergent)  : X.XX ms (XXX GB/s) rel_err=X.XXe-07
[PASS] reduce_v2 (sequential) : X.XX ms (XXX GB/s) rel_err=X.XXe-07
[PASS] reduce_v3 (first_add)  : X.XX ms (XXX GB/s) rel_err=X.XXe-07
```

## 6. 故意踩坑 / 常见报错对照
1. **越界线程没往 `smem[tid]` 填 `0.0f`**：当 `N` 不是 `BLOCK` 倍数时，末尾未初始化的 Shared Memory 垃圾值会被加进总和！
2. **用 `float` 做 CPU 串行累加参考**：`1 << 24` 个数累加时 FP32 会丢低位精度，导致误以为 GPU 算错了（要用 `double`）。
3. **只靠 `v1` 的 `tid % (2*s)`**：取模指令本身开销极高 + Warp 发散严重。

## 7. 观察与思考题（面试高频）
1. `v1` 里为什么 `if (tid % (2*s) == 0)` 会让同一个 Warp 内部严重发散？`v2` 的 `if (tid < s)` 怎么缓解了这个问题？
2. `v2` 的 `for` 循环中，当 `s <= 16`（只剩 1 个 Warp 在干活）时，继续调用 `__syncthreads()` 有什么浪费？下一题 `Lab 07` 会怎么干掉它？
3. 在 `ncu` 中查看 `v1` vs `v2` 的 **`Branch Efficiency`** 和 **`smsp__sass_average_branch_targets_threads_uniform.pct`**。

> **Bank Conflict 易错直觉（`BLOCK = 256`、`v2` 第一轮 `s = 128`）**  
> 问：下标 `159 / 191 / 223 / 255` 取模 32 全等于 **31**（都在 **Bank 31**），`sdata[tid] += sdata[tid + 128]` 不会冲突吗？  
> 答：**不会！** Bank Conflict **只发生在同一个 Warp（32 线程）的同一条访存指令内部**。这 4 个下标分别属于 4 个不同的 Warp：
> - Warp 0 (`tid 0..31`) → `sdata[128..159]`（含 `159`）→ Bank `0..31`，**0 冲突**
> - Warp 1 (`tid 32..63`) → `sdata[160..191]`（含 `191`）→ Bank `0..31`，**0 冲突**
> - Warp 2 (`tid 64..95`) → `sdata[192..223]`（含 `223`）→ Bank `0..31`，**0 冲突**
> - Warp 3 (`tid 96..127`) → `sdata[224..255]`（含 `255`）→ Bank `0..31`，**0 冲突**
>
> （且 `sdata[tid]` 与 `sdata[tid + 128]` 是两条独立的访存指令，各自均 0 冲突。）

## 8. 本地实验记录
- 测试环境：Colab Tesla T4 (`sm_75`, 40 SMs, `320 GB/s`), `N = 1, 255, 256, 257, 16,777,216 (1 << 24)` — **全部 `[PASS]`**（`double` 参考累加）
- `v1` / `v2` / `v3` 带宽（`CUDA Event`，`N = 1<<24`）：
  - `reduce_v1_divergent`（跨步取模）：**`39.00 GB/s`**（`rel_err = 1.87e-07`，`1.00×`）
  - `reduce_v2_sequential`（顺序寻址）：**`64.13 GB/s`**（`rel_err = 1.19e-07`，**`1.64×`**）
  - `reduce_v3_first_add`（加载预加 + `grid` 减半）：**`119.37 GB/s`**（`rel_err = 8.69e-07`，**`3.06×`**）
- `ncu --set full` 关键差异（`N = 1<<24`）：
  - **Duration**：`2.75 ms` → `1.60 ms` → **`0.83 ms`**
  - **Grid Size**：`65,536` → `65,536` → **`32,768`**
  - **Executed Instructions**：`154.9M` → `52.2M` → **`27.9M`**（砍掉 **`5.5×`** 指令！）
  - **DRAM Throughput**：`10.28%` (`32.9 GB/s`) → `18.02%` (`57.6 GB/s`) → **`34.22%` (`109.4 GB/s`)**
  - **L1/TEX Cache Throughput**：`49.82%` → **`85.80%`** → **`85.41%`**（Shared Memory 管线成为新瓶颈 → 引出 Lab 07 Warp Shuffle！）
  - **ALU Pipe**：`v1` 高达 `50.8%`（`tid % (2*s)` 取模开销）→ `v2` `20.3%` → `v3` `26.3%`
  - **Achieved Occupancy**：`94.23%` / `90.25%` / `90.35%`
  - **Branch Efficiency**：均为 `100%`（编译器采用 predication 谓词优化）；`Avg. Not Predicated Off Threads Per Warp` = `24.47 / 19.94 / 20.73`
  - **L2 Slice 不均**：`v1` 最高 slice 比均值高 **`+44.41%`**（大量 `atomicAdd` / `RED` 砸向同一地址）
