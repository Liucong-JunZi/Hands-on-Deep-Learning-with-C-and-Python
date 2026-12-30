# Lab 05：`__shared__` + `__syncthreads()` 分块一维卷积

> **难度**：⭐⭐☆☆☆ ｜ **核心技能**：Shared Memory、Halo 边界、`__syncthreads()`、Race Condition  
> **与 AI Infra / 面试联系**：任何需要邻居数据复用的算子（Conv / Attention Tiling / Stencil）都靠 Shared Memory 减少重复 HBM 读取。

---

## 1. 学习目标
- 掌握 **Shared Memory（片上共享内存）** 搬运与 **Halo（左右光环边界）** 处理；
- 亲眼看到删掉 `__syncthreads()` 会导致什么灾难性的竞态条件（Race Condition）。

## 算子公式与手算例子
$$\text{out}[i] = \sum_{k=-R}^{R} \text{in}[i + k] \cdot w[k + R] \quad (R = 3,\; \text{越界补 } 0)$$

| 形状参数 | 取值 | 说明 |
| :--- | :--- | :--- |
| 输入长度 `in` | `n` | 测试 `n = 1, 7, 256, 257, 1000003` |
| 卷积核长度 `w` | `K = 2*R + 1 = 7` | 固定半径 `R = 3` |
| 步长 `stride` | `1` | 每个输出 `out[i]` 对齐输入中心 `in[i]` |
| 填充 `padding` | `R = 3`（`same` 零填充） | `i + k < 0` 或 `i + k >= n` 时视作 `0.0f` |
| 输出长度 `out` | `n` | `(n + 2*3 - 7) / 1 + 1 = n` |
| 线程块 / 共享内存 | `BLOCK = 256` / `tile[262]` | `tile[tid + R]` 存 `in[idx]`；左右各留 `R = 3` 个 Halo 槽位 |

- 简化手算例（设 `R = 1`）：`in = [1, 2, 3, 4]`, `w = [1, 0, -1]`
  - `out[0] = 0*1 + 1*0 + 2*(-1) = -2`
  - `out[1] = 1*1 + 2*0 + 3*(-1) = -2`
  - `out[2] = 2*1 + 3*0 + 4*(-1) = -2`
  - `out[3] = 3*1 + 4*0 + 0*(-1) = 3`

## 2. 前置环境与编译命令
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo conv1d.cu main.cpp -o lab05
./lab05
compute-sanitizer --tool racecheck ./lab05
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab05_shared_conv1d/
├── README.md
├── conv1d.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── conv1d.cu     # CUDA 实现：__global__ kernel + conv1d.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "conv1d.h"，负责造数据、对拍与打印指标
```
`conv1d.h` 接口声明：
```cpp
#pragma once
float launch_conv1d_naive(const float* h_in, const float* h_w, float* h_out, int n);
float launch_conv1d_smem(const float* h_in, const float* h_w, float* h_out, int n);
```
半径 `R = 3`（核大小 `2*R + 1 = 7`）：
```cpp
__global__ void conv1d_naive(const float* in, const float* w, float* out, int n);
__global__ void conv1d_smem (const float* in, const float* w, float* out, int n);
```
`__shared__ float tile[BLOCK + 2 * R];`（`BLOCK = 256`）

## 4. 分步任务与测试用例
- [ ] 实现 `conv1d_naive`（直接从 Global Memory 读 7 个元素）作为基线；
- [ ] 实现 `conv1d_smem`（每个 Block 先搬中心 `BLOCK` 个元素 + 左右各 `R` 个 Halo 元素进 `tile`，超出 `[0, n)` 补 `0`，再 `__syncthreads()`，最后只读 `tile` 计算）；
- [ ] 校验 `n = 1, 7, 256, 257, 1000003`（含随机数/负数），`max_diff < 1e-5`；
- [ ] **对照实验**：临时注释掉 `__syncthreads()` 跑 10 次，再用 `compute-sanitizer --tool racecheck` 检查！

## 5. 预期输出样例
```text
[PASS] conv1d_naive  n=1000003  max_diff=0.000000e+00  time=X.XXX ms
[PASS] conv1d_smem   n=1000003  max_diff=0.000000e+00  time=X.XXX ms (speedup X.XXx)
```

## 6. 故意踩坑 / 常见报错对照
1. **Halo 边界越界**：`idx - R < 0` 或 `idx + R >= n` 必须补 `0.0f`（否则越界读非法地址）。
2. **把 `__syncthreads()` 放进 `if (idx < n)` 里**：**致命死锁/UB！** `__syncthreads()` 必须由同一个 Block 里的**所有线程**共同到达。
3. **误以为 `__syncthreads()` 能跨 Block 同步**：它只同步**同一个 Block 内**的线程！

## 7. 观察与思考题（面试高频）
1. 在半径 `R = 3` 时，`conv1d_naive` 每个输出元素发几次 Global Memory 读？`conv1d_smem` 平均发几次？
2. 如果 `R` 很大（比如 64），Shared Memory 大小不够怎么办？
3. 为什么 `nvcc` 下 **`compute-sanitizer --tool racecheck`** 是排查 `__shared__` 同步 bug 的神器？

## 8. 本地实验记录
- 测试环境：Colab Tesla T4 (`sm_75`)，左填充因果卷积
- `n = 1024, K = 7`（首轮无 warmup）：`conv1d_naive` `0.144736 ms` vs `conv1d_smem` `0.035616 ms`
- `n = 1 << 24 (16.78M)` 真实压测：
  - `K = 7`（循环内 `h_out[idx] +=`）：`naive` `1.2736 ms` vs `smem` `1.3328 ms`
  - `K = 7`（改寄存器 `sum` 累加）：`naive` `0.7453 ms` vs `smem` `0.7389 ms`（**`~182 GB/s`**，`1.80×` 提速）
  - `K = 65`：`naive` `3.6119 ms` vs `smem` **`3.4374 ms`**
  - `K = 257`（连续 3 轮）：
    - `naive`：`23.3858 ms` / `15.9379 ms` / `12.3966 ms`
    - `smem`：`23.1514 ms` / `15.6956 ms` / `12.1724 ms`
    - **`smem_no_head + CPU算头部`**：**`23.0362 ms`** / **`15.6262 ms`** / **`12.1126 ms`**（3 轮全胜，GPU 跳过左边界分支 + CPU 重叠算前 `PAD` 个）
- `racecheck` 输出摘要：`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`
- 备注：`compute-sanitizer --tool racecheck` 下测速会因 `__shared__` 插桩变反，真实耗时需裸跑 `./lab05`。
