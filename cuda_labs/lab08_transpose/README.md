# Lab 08：矩阵转置（Coalescing & Shared Memory Bank Conflict 教科书实验）

> **难度**：⭐⭐⭐☆☆ ｜ **核心技能**：合并访存、Shared Memory、**Bank Conflict**、`tile[32][33]` padding  
> **与 AI Infra / 面试联系**：**面试官最爱用 `ncu` 问的硬件微架构题**——从朴素版到 `+1` padding 把 Bank Conflict 干到 0。

---

## 1. 学习目标
- 亲眼在 `ncu` 里看到 **Global Memory 非合并写** 和 **32-way Shared Memory Bank Conflict**；
- 学会用 **`__shared__ float tile[32][33];`** 一行改动彻底消除 Bank Conflict！

## 算子公式与手算例子
$$B[c \cdot \text{rows} + r] = A[r \cdot \text{cols} + c] \quad (B = A^T)$$
- **手算例**（`2×3` 转置成 `3×2`）：
  $$A = \begin{bmatrix}1 & 2 & 3\\4 & 5 & 6\end{bmatrix} \implies B = \begin{bmatrix}1 & 4\\2 & 5\\3 & 6\end{bmatrix}$$
- **有效带宽公式**：`2 * rows * cols * 4 / time_s / 1e9`（读 1 次 + 写 1 次）

## 2. 前置环境与编译命令
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo transpose.cu main.cpp -o lab08
./lab08
ncu --metrics \
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
  l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
  dram__bytes.sum \
  -k regex:transpose ./lab08
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab08_transpose/
├── README.md
├── transpose.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── transpose.cu     # CUDA 实现：__global__ kernel + transpose.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "transpose.h"，负责造数据、对拍与打印指标
```
`transpose.h` 接口声明：
```cpp
#pragma once
float launch_transpose_naive(const float* h_in, float* h_out, int rows, int cols);
float launch_transpose_smem(const float* h_in, float* h_out, int rows, int cols);
float launch_transpose_smem_pad(const float* h_in, float* h_out, int rows, int cols);
```
矩阵大小 `4096 × 4096`（`float`，约 64 MB 读 + 64 MB 写）：
- `transpose_naive`：直接 `out[col * rows + row] = in[row * cols + col];`
- `transpose_smem`：`__shared__ float tile[32][32];`（读合并、写合并，但读 `tile[tx][ty]` 发生 **32-way Bank Conflict**）
- `transpose_smem_pad`：`__shared__ float tile[32][33];`（消除 Bank Conflict）

## 4. 分步任务与测试用例
- [ ] 实现 3 个版本（`TILE = 32, BLOCK_ROWS = 8` 经典写法，每个线程处理 4 个元素）；
- [ ] 验证 **方阵 `4096×4096`** 和 **非方阵 `2047×4099`**（边界检查）全部 `max_diff == 0`；
- [ ] 用 `CUDA Event` 打印 3 个版本的耗时与有效带宽（`2 * rows * cols * 4 / time_s / 1e9`）以及占显卡峰值带宽的百分比；
- [ ] 用上面的 `ncu` 命令对比 `v2` 与 `v3` 的 `bank_conflicts_op_ld.sum`！

## 5. 预期输出样例
```text
[PASS] transpose_naive    : X.XX ms (XXX GB/s, XX% peak)
[PASS] transpose_smem     : X.XX ms (XXX GB/s, XX% peak)
[PASS] transpose_smem_pad : X.XX ms (XXX GB/s, XX% peak)
```

## 6. 故意踩坑 / 常见报错对照
1. **非方阵忘记分别检查 `in` 和 `out` 的边界**：`in` 索引 `(row, col)` 和 `out` 索引 `(t_col, t_row)` 是转置后的两套坐标！
2. **漏掉 `__syncthreads()`**：写入 `tile` 后、从 `tile` 读出前必须同步。

## 7. 观察与思考题（面试高频）
1. Shared Memory 共有多少个 Bank？每个 Bank 宽度是多少字节？
2. 为什么 `tile[32][32]` 按列读 `tile[threadIdx.x][threadIdx.y]` 会触发 **32-way Bank Conflict**？改成 `tile[32][33]` 后，相邻行的同一列分别落在哪几个 Bank？
3. 如果不用 `+1` padding，还有什么办法消除 Bank Conflict？（提示：**XOR Swizzle**，CUTLASS / FlashAttention 常用！）

## 8. 本地实验记录
- `naive` / `smem` / `smem_pad` 带宽：`____` / `____` / `____ GB/s`
- `ncu` Bank Conflict (`v2` vs `v3`)：`____` vs `____`
