# Lab 13：Online Softmax（FlashAttention 的数学核心）

> **难度**：⭐⭐⭐⭐☆ ｜ **核心技能**：数值稳定 Softmax、Online `(m, d)` 递推、Warp Shuffle、`__expf`  
> **与 AI Infra / 面试联系**：**FlashAttention 之所以不用把 $N \times N$ 注意力矩阵写回 HBM，核心就靠 Online Softmax！** 面试手写题常客。

---

## 1. 学习目标
- 对比 **Safe Softmax（3 趟遍历）** 与 **Online Softmax（2 趟遍历）**；
- 独立推导并写对两个分块的 Online 合并公式：
  $$m_{new} = \max(m_a, m_b), \quad d_{new} = d_a \cdot e^{m_a - m_{new}} + d_b \cdot e^{m_b - m_{new}}$$

## 算子公式与手算例子
$$\text{softmax}(x)_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}}, \quad m = \max_j x_j$$
- **Online 合并公式**（两块 `(m_a, d_a)` 和 `(m_b, d_b)`）：
  $$m_{new} = \max(m_a, m_b), \quad d_{new} = d_a e^{m_a - m_{new}} + d_b e^{m_b - m_{new}}$$
- **手算例**：`x = [1, 3]`，左块 `(m_a=1, d_a=1)`，右块 `(m_b=3, d_b=1)`：
  - $m_{new} = 3$，$d_{new} = 1 \cdot e^{1-3} + 1 \cdot e^{3-3} = e^{-2} + 1 \approx 1.1353$
  - 输出：$[e^{-2}/1.1353,\; 1/1.1353] \approx [0.1192,\; 0.8808]$（和为 `1.0`！）

## 2. 前置环境与编译命令
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo softmax.cu main.cpp -o lab13
./lab13
ncu --set full -k regex:softmax --launch-skip 2 --launch-count 2 -o lab13_ncu ./lab13
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab13_online_softmax/
├── README.md
├── softmax.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── softmax.cu     # CUDA 实现：__global__ kernel + softmax.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "softmax.h"，负责造数据、对拍与打印指标
```
`softmax.h` 接口声明：
```cpp
#pragma once
float launch_safe_softmax(const float* h_in, float* h_out, int rows, int cols);
float launch_online_softmax(const float* h_in, float* h_out, int rows, int cols);
```
输入矩阵 `[rows, cols]`（例如 `rows = 4096, cols = 4096`），**1 个 Block 处理 1 行**，复用 Lab 07 的 `warp_reduce_max` / `warp_reduce_sum`：
- `safe_softmax`（3 趟）：① 求行最大值 `m` → ② 求 `d = sum(exp(x - m))` → ③ 写出 `exp(x - m) / d`；
- `online_softmax`（2 趟）：① **1 次遍历同时维护 `(m, d)`**，Block 归约时用上面的合并公式 → ② 写出 `exp(x - m) / d`。

## 4. 分步任务与测试用例
- [ ] 实现 `safe_softmax` 和 `online_softmax`；
- [ ] **防溢出测试**：故意把输入某列设成 **`+1000.0f`**、另一列设成 **`-1000.0f`**，确认输出无 `NaN / Inf` 且每行之和 `sum == 1.0f`；
- [ ] 与 CPU `double` 参考（或 PyTorch `torch.softmax(dim=-1)`）对比，`max_diff < 1e-5`；
- [ ] 用 `CUDA Event` 对比两版耗时与有效带宽（`2 * rows * cols * 4 / time_s / 1e9`）。

## 5. 预期输出样例
```text
[PASS] safe_softmax   4096x4096 : X.XX ms (XXX GB/s) max_diff=X.XXe-07
[PASS] online_softmax 4096x4096 : X.XX ms (XXX GB/s) max_diff=X.XXe-07
[PASS] extreme (+1000/-1000)    : no NaN/Inf, row_sum_err=X.XXe-07
```

## 6. 故意踩坑 / 常见报错对照
1. **初始值错误**：`m` 必须初始化为 **`-INFINITY`**（不是 `0.0f`！否则整行都是负数时 `m` 会算错成 `0`）。
2. **合并 `(m, d)` 时用普通 `warp_reduce_sum`**：错误！不同线程的 `m` 不一样，不能直接把 `d` 相加，必须**成对传递 `(m, d)` 并乘修正因子 `expf(m_old - m_new)`**！
3. **写 `exp(x)` 而不是 `exp(x - m)`**：遇到 `x = 1000` 直接溢出成 `Inf / Inf = NaN`！

## 7. 观察与思考题（面试高频）
1. 为什么 Online Softmax 能让 **FlashAttention** 只扫一遍 K/V 就能精确算出 Attention 输出？
2. 当 `cols` 很小时（如 `cols <= 1024`），能否把整行放进寄存器 / Shared Memory，做到**只读 1 次 Global Memory**？
3. 为什么 `expf(x)` 和 `__expf(x)` 在精度与速度上有差异？

## 8. 本地实验记录
- `safe_softmax` vs `online_softmax`：`____ ms` vs `____ ms`
- `ncu` 访存字节数对比：`________`
