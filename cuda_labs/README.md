# CUDA 实战实验手册（15 Labs · 纯 Runtime API 版）

> 按真实系统课程标准编写：全部基于工业界主流 **CUDA Runtime API (`cuda_runtime.h`)**，每个 Lab 均含 **学习目标 → 前置编译命令 → 接口契约 → 边界测试用例 → 预期输出 → 故意踩坑 → 面试思考题 → 实验记录**。
> 建议在 Colab / NVIDIA GPU 服务器上按顺序刷；每做完 1 个，在本地目录提交你的 `.cu` / `.py` 和 `nsys` / `ncu` 报告。

---

## 实验索引

### 第一阶段：CUDA Runtime 语法、内存与启动模型
| # | 实验题目 | 难度 | 核心技能 |
|---|---|---|---|
| 01 | [Runtime API 最小闭环（`vec_add` + `CUDA_CHECK`）](lab01_runtime_vec_add/README.md) | ⭐☆☆☆☆ | `cudaMalloc` · `<<<grid, block>>>` · `CUDA_CHECK` |
| 02 | [Runtime API 与一维 / 二维线程索引](lab02_indexing/README.md) | ⭐☆☆☆☆ | `dim3` · 2D 索引 · 越界保护 |
| 03 | [Grid-Stride Loop（任意大规模数据）](lab03_grid_stride/README.md) | ⭐☆☆☆☆ | Grid-Stride · SM 数量 |
| 04 | [Pinned Memory + 异步拷贝 + CUDA Event](lab04_pinned_event/README.md) | ⭐⭐☆☆☆ | `cudaHostAlloc` · DMA · 精准计时 |

### 第二阶段：共享内存、Warp 与访存优化
| # | 实验题目 | 难度 | 核心技能 |
|---|---|---|---|
| 05 | [`__shared__` + `__syncthreads()` 分块一维卷积](lab05_shared_conv1d/README.md) | ⭐⭐☆☆☆ | Shared Mem · Halo · Race Check |
| 06 | [共享内存树形归约（`Reduce Sum`）](lab06_tree_reduce/README.md) | ⭐⭐☆☆☆ | Tree Reduction · Warp Divergence |
| 07 | [Warp Shuffle 归约（`__shfl_down_sync`）](lab07_warp_shuffle/README.md) | ⭐⭐⭐☆☆ | Warp Shuffle · 无同步归约 |
| 08 | [矩阵转置（Coalescing & Bank Conflict）](lab08_transpose/README.md) | ⭐⭐⭐☆☆ | 合并访存 · `tile[32][33]` |
| 09 | [向量化访存（`float4` / `half2`）](lab09_vectorized/README.md) | ⭐⭐☆☆☆ | 128-bit Load/Store · Tail |

### 第三阶段：流并发、原子操作与 CUDA Graph
| # | 实验题目 | 难度 | 核心技能 |
|---|---|---|---|
| 10 | [原子操作竞争实验（`atomicAdd` / 私有直方图）](lab10_atomic_hist/README.md) | ⭐⭐☆☆☆ | 原子热点 · 关联 `cuda-girth` |
| 11 | [CUDA Stream 多流流水线](lab11_streams/README.md) | ⭐⭐⭐☆☆ | 异步重叠 · `nsys` 时间线 |
| 12 | [CUDA Graph 手动捕获与重放](lab12_cuda_graph/README.md) | ⭐⭐⭐☆☆ | Capture/Replay · 消除空泡 |

### 第四阶段：LLM 推理必考算子 + 简历级调优报告
| # | 实验题目 | 难度 | 核心技能 |
|---|---|---|---|
| 13 | [Online Softmax（FlashAttention 核心）](lab13_online_softmax/README.md) | ⭐⭐⭐⭐☆ | Online `(m, d)` · 防溢出 |
| 14 | [Fused `Add + RMSNorm`](lab14_fused_add_rmsnorm/README.md) | ⭐⭐⭐⭐☆ | 融合 · `half2` · 接入 `dzyy-vllm` |
| 15 | [完整性能调优报告（可直接写进简历）](lab15_perf_report/README.md) | ⭐⭐⭐⭐⭐ | `nsys` · `ncu` · Roofline |

---

## 常用编译、查错与剖析命令速查

```bash
# 0) 查询 GPU 算力（Colab T4=7.5 → sm_75, A100=8.0 → sm_80, L4=8.9 → sm_89）
nvidia-smi --query-gpu=name,compute_cap --format=csv

# 1) Runtime API 编译（标准 .h / .cu / main.cpp，加 -lineinfo 方便 ncu 定位源码行）
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo <module>.cu main.cpp -o lab

# 2) 内存越界 & Shared Memory 竞态检查
compute-sanitizer ./lab
compute-sanitizer --tool racecheck ./lab

# 3) 全局时间线（下载 .nsys-rep 用 Nsight Systems GUI 打开）
nsys profile -t cuda,nvtx,osrt -o lab_report ./lab

# 4) 单 Kernel 深度剖析（Roofline / Stall / Bank Conflict）
ncu --set full -k regex:your_kernel --launch-skip 3 --launch-count 3 -o lab_ncu ./lab
```
