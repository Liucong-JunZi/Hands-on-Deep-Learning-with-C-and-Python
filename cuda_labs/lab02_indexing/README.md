# Lab 02：Runtime API 与一维 / 二维线程索引

> **难度**：⭐☆☆☆☆ ｜ **核心技能**：`cuda_runtime.h`、`dim3`、2D 索引、边界保护  
> **与 AI Infra / 面试联系**：图像处理、矩阵运算、Attention QK^T 等二维/多维张量算子的基本映射功底。

---

## 1. 学习目标
- 用更常用的 **Runtime API** 完成 `CUDA` 内存管理与 `<<<grid, block>>>` 启动；
- 熟练编写 **1D 向量算子（AXPY）** 与 **2D 矩阵加法**；
- 养成“**任何 kernel 第一反应先写越界保护**”的工程习惯。

## 算子公式与手算例子
1. **1D AXPY**：$y_i = a \cdot x_i + b$
   - 例：`a = 2, b = -1`, `x = [1, 3, 5]` → `y = [1, 5, 9]`
2. **2D 矩阵加法**（行主序下标 `idx = r * cols + c`）：$C_{r,c} = A_{r,c} + B_{r,c}$
   - 例：$\begin{bmatrix}1 & 2\\3 & 4\end{bmatrix} + \begin{bmatrix}10 & 20\\30 & 40\end{bmatrix} = \begin{bmatrix}11 & 22\\33 & 44\end{bmatrix}$

## 2. 前置环境与编译命令
```bash
nvcc -O2 -std=c++17 -arch=sm_75 -lineinfo indexing.cu main.cpp -o lab02
./lab02
# 必做内存越界检查
compute-sanitizer ./lab02
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab02_indexing/
├── README.md
├── indexing.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── indexing.cu     # CUDA 实现：__global__ kernel + indexing.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "indexing.h"，负责造数据、对拍与打印指标
```
`indexing.h` 接口声明：
```cpp
#pragma once
void launch_axpy_1d(const float* h_x, float* h_y, float a, float b, int n);
void launch_mat_add_2d(const float* h_a, const float* h_b, float* h_c, int rows, int cols, bool col_is_x = true);
```
实现两个 kernel：
```cpp
__global__ void axpy_1d(const float* x, float* y, float a, float b, int n);          // y[i] = a*x[i] + b
__global__ void mat_add_2d(const float* A, const float* B, float* C, int rows, int cols); // C[r*cols+c] = A + B
```
提示：`dim3 block(32, 8);` `dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);`

## 4. 分步任务与测试用例
- [ ] 写一个 `CUDA_CHECK(call)` 宏（用 `cudaGetErrorString`）；
- [ ] `axpy_1d`：测试 `n = 1, 255, 256, 257, 1000003`；
- [ ] `mat_add_2d`：测试非方阵且非 32 倍数：**`rows = 503, cols = 777`**、**`rows = 1, cols = 1`**、**`rows = 4096, cols = 4096`**；
- [ ] 对比 `dim3 block(32, 8)`（`row` 对应 `y`，`col` 对应 `x`）和**故意把 `x/y` 映射反过来**（`row` 对应 `x`，`col` 对应 `y`）的 `CUDA Event` 耗时差异！
- [ ] 使用随位置变化的输入（例如 `A[r*cols+c] = r * 0.1f + c * 0.01f`）和 CPU 对拍。

## 5. 预期输出样例
```text
[PASS] axpy_1d    n=1000003       max_diff=0.000000e+00
[PASS] mat_add_2d 503x777         max_diff=0.000000e+00
[PASS] mat_add_2d 4096x4096       row=y,col=x: X.XXX ms | row=x,col=y: Y.YYY ms
```

## 6. 故意踩坑 / 常见报错对照
1. **`gridDim.x` 和 `gridDim.y` 写反**：测试非方阵 `503x777` 时立刻会出现一半数据还是 0 或越界！
2. **忘记在 `mat_add_2d` 后调 `cudaGetLastError()`**：kernel 启动失败（例如 `block.x * block.y > 1024`）时是静默失败！
3. **`block(32, 8)` 把 `col` 绑到 `threadIdx.y`**：同一个 Warp 里 32 个线程按列跳着读显存，严重**非合并访存**。

## 7. 观察与思考题（面试高频）
1. 为什么行主序矩阵里，通常要把 **`threadIdx.x` 映射到 `col`（连续维度）**？
2. 单个 Block 最多允许多少个线程（常见 GPU 是 1024）？`dim3 block(64, 32)` 会报什么错？

## 8. 本地实验记录
- [ ] `compute-sanitizer` 0 error
- `4096×4096` 正确映射耗时：`____ ms` vs 写反映射耗时：`____ ms`
- 原因笔记：`________`
