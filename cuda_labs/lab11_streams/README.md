# Lab 11：CUDA Stream 多流流水线（计算与拷贝重叠）

> **难度**：⭐⭐⭐☆☆ ｜ **核心技能**：`cudaStream_t`、`cudaMemcpyAsync`、H2D/Compute/D2H 重叠、`nsys` 时间线  
> **与 AI Infra / 面试联系**：**多卡 NCCL 计算与通信重叠**、**多级 KV Cache 预取（DRAM → HBM）** 的底层机制全是 CUDA Stream！

---

## 1. 学习目标
- 学会创建与销毁非默认 `cudaStream_t`；
- 亲眼在 **`nsys`** 时间线上看到 **上一块的 Kernel 与下一块的 H2D/D2H 拷贝并行重叠**。

## 算子公式与手算例子
- **切块流水线公式**：总数组 `N` 切成 `K = 4` 块，每块大小 `chunk = ceil(N / K)`；
  - 串行总耗时 ≈ $\sum T_{H2D} + \sum T_{Kernel} + \sum T_{D2H}$
  - 流水线理想耗时 ≈ $T_{H2D}^{(0)} + K \cdot \max(T_{H2D}, T_{Kernel}, T_{D2H}) + T_{D2H}^{(K-1)}$
- **手算例**：每块 `H2D=2ms, Kernel=2ms, D2H=2ms`（`K=4`）：
  - 串行：`4 * 6 = 24 ms`
  - 理想流水线：约 `12 ms`（重叠接近 **2× 加速**！）

## 2. 前置环境与编译命令
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo pipeline.cu main.cpp -o lab11
nsys profile -t cuda,nvtx,osrt -o lab11_report ./lab11
# 把 lab11_report.nsys-rep 下载到本地用 Nsight Systems GUI 打开看时间线！
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab11_streams/
├── README.md
├── pipeline.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── pipeline.cu     # CUDA 实现：__global__ kernel + pipeline.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "pipeline.h"，负责造数据、对拍与打印指标
```
`pipeline.h` 接口声明：
```cpp
#pragma once
float launch_serial_pipeline(const float* h_in, float* h_out, int n);
float launch_multi_stream_pipeline(const float* h_in, float* h_out, int n, int num_streams = 4);
```
把 `N = 1 << 26` 个 float 切成 `K = 4` 个 chunk，使用：
- **Pinned Memory**（必须！普通 `malloc` 无法真异步重叠，见 Lab 04）
- 写一个计算稍微重一点的 kernel（例如对每个元素做 50 次 `sinf/cosf/fmaf`），让计算耗时与 H2D 拷贝耗时**数量级接近**，重叠效果最明显！

## 4. 分步任务与测试用例
- [ ] 实现 **版本 A（单默认流串行）**：`H2D(all) → Kernel(all) → D2H(all)`；
- [ ] 实现 **版本 B（4 条流流水线）**：循环 `for (int i = 0; i < K; ++i)` 分别在 `streams[i]` 上发起 `cudaMemcpyAsync(H2D) → kernel<<<..., streams[i]>>> → cudaMemcpyAsync(D2H)`；
- [ ] 用 **NVTX** 给两个版本分别打点（`nvtxRangePushA("serial")` / `nvtxRangePushA("pipelined")`）；
- [ ] 验证两种方式结果一致，并对比总耗时。

## 5. 预期输出样例
```text
[PASS] serial    (1 stream) : XX.XX ms
[PASS] pipelined (4 streams): XX.XX ms (speedup X.XXx)
```

## 6. 故意踩坑 / 常见报错对照
1. **用了普通 `malloc` 而不是 `cudaHostAlloc`**：虽然写了 `cudaMemcpyAsync`，但底层会自动退化成同步拷贝，在 `nsys` 里完全没有重叠！
2. **默认流隐式同步**：如果中间混用默认流（`stream = 0`），会把其他非默认流全部卡住！（可了解 `--default-stream per-thread`。）

## 7. 观察与思考题（面试高频）
1. 为什么在 `nsys` 里，版本 B 确实出现了 **H2D 与 Kernel 重叠**，甚至能看到 **H2D 和 D2H 同时进行**？（现代 GPU 有独立 Copy Engine！）
2. 迁移到 LLM 推理：如果想让 **AllReduce 通信** 和 **下一层计算** 重叠，应该怎么安排 Stream 和 `cudaEventWait`？

## 8. 本地实验记录
- `serial` vs `pipelined`：`____ ms` vs `____ ms`
- `nsys` 是否观察到重叠：`____`
