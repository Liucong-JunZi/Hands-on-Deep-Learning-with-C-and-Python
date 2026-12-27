# Lab 25：求职闭环 — AI Infra 定向简历 + 模拟拷问

> **难度**：⭐⭐⭐⭐⭐ ｜ **核心技能**：STAR 量化表达、ATS 对齐、2 分钟项目深挖口述  
> **与 AI Infra / 面试联系**：把前面 24 个 Lab + 你自己的 `cuda-girth` + `AIMO3` 铜牌打包成**能直接拿去投递 27 届本科 AI Infra 实习的终极产出**。

## 1. 交付清单
- [ ] **1 份定向 1 页 PDF 简历**（求职意向改成 `AI Infra / 大模型推理优化实习`）：
  1. **代表项目 1**：`CUDA/Triton 算子与推理调优`（填入 **Lab 08 / Lab 13 / Lab 14 / Lab 15 / Lab 16** 的真实 T4/A100 测量数据）
  2. **代表项目 2**：`cuda-girth`（补上 **Lab 10** 启发的原子竞争分析与真实加速比 / `ncu` 指标）
  3. **代表项目 3**：`dzyy-vllm`（KV Cache / Continuous Batching / CUDA Graph / 量化理解）或 `pi-bettergoal` / `JUNzi Web`
- [ ] **技能栏对齐 44 条 JD 高频词**（只写你真会的！）：`C++17/20, Python, CUDA Runtime, Triton, PyTorch, vLLM, SGLang, Nsight (nsys/ncu), Roofline, KV Cache, CUDA Graph, Linux`
- [ ] **10 道高频深挖模拟口述自检**（每题限时 90 秒）：
  1. `cuda-girth` 中 `atomicCAS` / `atomicMin` 竞争怎么定位和优化？
  2. `Grid-Stride Loop` 实测里 `k=1` 为什么比 `k=4` 慢很多？
  3. `CUDA Event` 计时为什么不能包 `cudaMemcpy`？为什么必须 warmup？
  4. `a*x+b` 在 GPU 和 CPU 对拍差 `4.77e-7` 怎么回事？
  5. `Bank Conflict` 为什么 `tile[32][33]` 能消除？
  6. `Warp Shuffle` 为什么比 Shared Memory 归约快？
  7. `Online Softmax` 的 `(m, d)` 合并公式怎么推导？
  8. `CUDA Graph` 为什么适合 Decode 不适合 Prefill？静态 buffer `copy_()` 作用？
  9. `vLLM` PagedAttention vs `SGLang` RadixAttention 区别？
  10. 什么时候用 `P/D 分离`？什么时候不该用？

## 2. 目标投递第一梯队（来自全国 150 条实抓数据）
- 宇树科技（推理加速实习）、智元机器人（具身 AI Infra 实习）、MiniMax（GPU 故障治理实习）、千寻智能（训练 Infra 实习）、华为（27 届 AI Infra / 实习）、明汯/亦赋/思勰量化（C++/CUDA 高薪实习）
