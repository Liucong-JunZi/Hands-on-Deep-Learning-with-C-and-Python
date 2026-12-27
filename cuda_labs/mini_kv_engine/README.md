# `mini_kv_engine`（小白友好拆分版：3 个 60 行小台阶 + 1 页进阶备忘）

> **设计原则**：每个 `.cu` 只讲 **1 个主题**、大约 **60 行**、独立编译运行；去掉所有妨碍阅读的高手缩写（用 `% 32` 和 `/ 32` 代替位运算，不堆 `__restrict__` / `__forceinline__` / `#pragma unroll`）。

| 顺序 | 文件 | 只学这一件事 | 编译运行（Colab T4：`sm_75`） |
|---|---|---|---|
| 1 | [01_memory_and_timing.cu](01_memory_and_timing.cu) | **显存管理 + `cudaEvent` 计时**（直接衔接 `Lab 04`） | `nvcc -O2 -arch=sm_75 01_memory_and_timing.cu -o demo01 && ./demo01` |
| 2 | [02_kernel_primitives.cu](02_kernel_primitives.cu) | **Kernel 内置原语**（`__shared__` / `__syncthreads` / Warp Shuffle / 3 个原子 / 3 个数学函数） | `nvcc -O2 -arch=sm_75 02_kernel_primitives.cu -o demo02 && ./demo02` |
| 3 | [03_streams_and_graph.cu](03_streams_and_graph.cu) | **多流接力 + CUDA Graph 加速** | `nvcc -O2 -arch=sm_75 03_streams_and_graph.cu -o demo03 && ./demo03` |
| 4 | [ADVANCED_APIS.md](ADVANCED_APIS.md) | 只看不写：IPC / 多卡 P2P / 外部信号量 / 属性控制 | 查字典用，不干扰主线 |
