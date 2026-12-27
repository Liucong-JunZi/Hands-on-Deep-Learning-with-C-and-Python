# AI Infra 实战实验手册（25 Labs · 从 CUDA 到求职闭环）

> 前 15 题为纯 **CUDA Runtime API (`cuda_runtime.h`)** 实战；后 10 题基于 **44 条全国真实 AI Infra JD** 覆盖 **Triton / 量化 / PagedAttention / SGLang Radix / Continuous Batching / TP+NCCL / MoE+EP / P/D 分离 / 简历模拟面试**。
> 每个 Lab 均含 **学习目标 → 公式与手算例 → 运行命令 → 接口契约 → 任务与测试 → 思考题 → 实验记录**。

> **速通背诵项目**：想一次性把全部 ~39 个 CUDA Runtime API + ~10 个 Kernel 内置原语串起来记住，先看 [mini_kv_engine/](mini_kv_engine/README.md)！

---

## 实验索引

### 第一阶段：CUDA Runtime 语法、内存与启动模型
| # | 实验题目 | 难度 | 核心技能 |
|---|---|---|---|
| 01 | [Runtime API 最小闭环（`vec_add` + `CUDA_CHECK`）](lab01_runtime_vec_add/README.md) | ⭐☆☆☆☆ | `cudaMalloc` · `<<<grid, block>>>` · ✅ 已完成 |
| 02 | [Runtime API 与一维 / 二维线程索引](lab02_indexing/README.md) | ⭐☆☆☆☆ | `dim3` · FMA · 越界保护 · ✅ 已完成 |
| 03 | [Grid-Stride Loop（任意大规模数据）](lab03_grid_stride/README.md) | ⭐☆☆☆☆ | Grid-Stride · T4 实测 · ✅ 已完成 |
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

### 第四阶段：LLM 推理必考 CUDA 算子 + 调优报告
| # | 实验题目 | 难度 | 核心技能 |
|---|---|---|---|
| 13 | [Online Softmax（FlashAttention 核心）](lab13_online_softmax/README.md) | ⭐⭐⭐⭐☆ | Online `(m, d)` · 防溢出 |
| 14 | [Fused `Add + RMSNorm`](lab14_fused_add_rmsnorm/README.md) | ⭐⭐⭐⭐☆ | 融合 · `half2` · 接入 `dzyy-vllm` |
| 15 | [完整性能调优报告（可直接写进简历）](lab15_perf_report/README.md) | ⭐⭐⭐⭐⭐ | `nsys` · `ncu` · Roofline |

### 第五阶段：Triton 与低精度量化（JD 高频）
| # | 实验题目 | 难度 | 核心技能 |
|---|---|---|---|
| 16 | [Triton 手写 `Add + RMSNorm`](lab16_triton_rmsnorm/README.md) | ⭐⭐⭐☆☆ | `@triton.jit` · 三方对比 (23% JD) |
| 17 | [Triton 分块 `GEMM` 与 `@triton.autotune`](lab17_triton_autotune_gemm/README.md) | ⭐⭐⭐⭐☆ | Tiling · `num_warps/stages` |
| 18 | [模型量化（INT8 / W4A16 / FP8 / KV 量化）](lab18_quant_int8_fp8/README.md) | ⭐⭐⭐☆☆ | Outlier · RMSE/Cosine (39% JD) |

### 第六阶段：LLM 推理引擎核心（vLLM & SGLang）
| # | 实验题目 | 难度 | 核心技能 |
|---|---|---|---|
| 19 | [手写迷你 `PagedAttention` 块表管理器](lab19_kv_cache_paged/README.md) | ⭐⭐⭐☆☆ | Block Table · 碎片率 (36–50% JD) |
| 20 | [Prefix Caching：`vLLM` Hash vs `SGLang` Radix](lab20_prefix_radix/README.md) | ⭐⭐⭐☆☆ | Radix Tree · 命中率 (43% JD) |
| 21 | [Continuous Batching 与 Chunked Prefill 仿真](lab21_continuous_batching/README.md) | ⭐⭐⭐☆☆ | 调度 · TTFT/TPOT (61% JD) |

### 第七阶段：分布式、多卡、MoE 与生产架构
| # | 实验题目 | 难度 | 核心技能 |
|---|---|---|---|
| 22 | [Megatron TP 切分与 `NCCL` 通信估算](lab22_tp_nccl_sim/README.md) | ⭐⭐⭐⭐☆ | Column/Row · Ring AllReduce (23% JD) |
| 23 | [MoE Top-K Router 与 Expert Parallel（EP）](lab23_moe_ep_router/README.md) | ⭐⭐⭐⭐☆ | All-to-All · 负载倾斜 (34% JD) |
| 24 | [系统设计：P/D 分离与多级 KV Cache](lab24_pd_disagg_design/README.md) | ⭐⭐⭐⭐☆ | HBM→DRAM→NVMe · RDMA (16% JD) |

### 第八阶段：求职闭环
| # | 实验题目 | 难度 | 核心技能 |
|---|---|---|---|
| 25 | [AI Infra 定向简历 + 10 道模拟深挖拷问](lab25_resume_and_mock/README.md) | ⭐⭐⭐⭐⭐ | STAR 量化 · 27 届本科投递闭环 |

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
