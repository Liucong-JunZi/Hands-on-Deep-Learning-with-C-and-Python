# Lab 12：CUDA Graph 手动捕获与重放（消除 Launch Overhead）

> **难度**：⭐⭐⭐☆☆ ｜ **核心技能**：`cudaStreamBeginCapture`、`cudaGraphInstantiate`、`cudaGraphLaunch`、`nsys`  
> **与 AI Infra / 面试联系**：vLLM / SGLang **Decode 阶段提速的核心武器**，直接消除小 kernel 之间的 GPU 空泡。

---

## 1. 学习目标
- 用 **CUDA C++ API** 亲手完成 `BeginCapture → EndCapture → Instantiate → Launch` 全流程；
- 亲眼在 **`nsys`** 时间线上对比“普通循环 Launch 的大片空白” vs “CUDA Graph Replay 的紧贴执行”。

## 算子公式与手算例子
- 连续执行 `M = 50` 次小 kernel（如 `axpy`）：$y = f_M(\cdots f_2(f_1(x)))$
- **手算对比**：
  - 设单次 GPU 计算仅 `2 µs`，CPU 单次 launch 开销 `8 µs`；
  - **Eager 循环**：`50 × 10 µs ≈ 500 µs`（大部分是空白间隙！）
  - **CUDA Graph Replay**：`1 次 cudaGraphLaunch (~9 µs) + 50 × 2 µs ≈ 109 µs`（**~4.5× 提速**）。

## 2. 前置环境与编译命令
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo graph_demo.cu main.cpp -o lab12
./lab12
nsys profile -t cuda,nvtx,osrt -o lab12_report ./lab12
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab12_cuda_graph/
├── README.md
├── graph_demo.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── graph_demo.cu     # CUDA 实现：__global__ kernel + graph_demo.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "graph_demo.h"，负责造数据、对拍与打印指标
```
`graph_demo.h` 接口声明：
```cpp
#pragma once
float run_eager_loop(float* h_x, float* h_y, int n, int num_kernels, int steps);
float run_cuda_graph(float* h_x, float* h_y, int n, int num_kernels, int steps);
```
模拟 LLM Decode：**连续发射 50 个很小很短的 kernel**（如 `N = 2048` 的 `axpy`），重复执行 `100` 步：
- **模式 A（Eager 循环）**：每步循环 `50` 次 `<<<grid, block, 0, stream>>>`；
- **模式 B（CUDA Graph）**：预热 1 次 → 捕获这 50 个 kernel → 实例化 `graphExec` → 每步只调 **1 次 `cudaGraphLaunch(graphExec, stream)`**。

## 4. 分步任务与测试用例
- [ ] 完成模式 A 和模式 B，用 `CUDA Event` 测 100 步平均单步耗时（`us/step`）；
- [ ] **动态数据验证**：在第 1 次 `cudaGraphLaunch` 后，往同一块静态输入 buffer `d_x` 里 `cudaMemcpy` 新数值（**地址不变！**），再 `cudaGraphLaunch` 一次，验证输出确实跟着变了；
- [ ] 用 **NVTX** 标注 `"eager_steps"` 与 `"graph_steps"`，在 `nsys` 里对比两条时间线！

## 5. 预期输出样例
```text
[PASS] eager_loop (50 launches/step) : XXX.X us/step
[PASS] cuda_graph (1 launch/step)    :  XX.X us/step (speedup X.XXx)
[PASS] dynamic input via static buf  : max_diff=0.000000e+00
```

## 6. 故意踩坑 / 常见报错对照
1. **在 Capture 期间调用 `cudaDeviceSynchronize()` 或 `cudaMemcpy`（同步版）**：会立刻报错 `operation not permitted when stream is capturing`！
2. **忘记捕获完成后要 `Launch` 一次结果才有值**：Capture 阶段**只记录、不真算**。
3. **默认流 `0` 不能直接 BeginCapture**：必须创建非默认 `cudaStream_t stream;`！

## 7. 观察与思考题（面试高频）
1. 如果把 `N` 从 `2048` 改大到 `1 << 24`，模式 A 和模式 B 的差距会变大还是变小？为什么？（联想 Prefill vs Decode！）
2. 为什么 **PyTorch `torch.profiler`** 包住 Capture 阶段会数据失真，而 **`nsys`** 能看清 Replay 图内每个 kernel？

## 8. 本地实验记录
- `eager` vs `cuda_graph` (`N=2048`)：`____ us` vs `____ us`
- `eager` vs `cuda_graph` (`N=1<<24`)：`____ us` vs `____ us`
- 结论笔记：`________`
