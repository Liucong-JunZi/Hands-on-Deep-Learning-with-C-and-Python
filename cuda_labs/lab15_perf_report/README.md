# Lab 15：完整性能调优报告（`nsys` + `ncu` + Roofline · 直接写进简历！）

> **难度**：⭐⭐⭐⭐⭐ ｜ **核心技能**：性能工程闭环、Roofline、`nsys`/`ncu` 证据链、简历量化表达  
> **与 AI Infra / 面试联系**：**星环 45–65K JD 原话**——*“相信测量而非猜测，能独立完成「定位 → 假设 → 改动 → 验证」的完整闭环”*。

---

## 1. 学习目标
- 从 **Lab 08（Transpose）**、**Lab 13（Online Softmax）**、**Lab 14（Fused Add+RMSNorm）** 或你自己的 **`cuda-girth`** 中任选 **1 个**，产出 1 份**能经得起面试官 10 分钟深挖的性能调优报告**；
- 把它变成你简历上最硬核的量化 bullets。

## 2. 报告必须包含的 5 个章节（直接写在本目录下的 `REPORT.md`）

1. **硬件与基线环境**
   - GPU 型号、CUDA 版本、驱动版本、PyTorch 版本
   - 理论峰值 FP16/FP32 算力（TFLOPS）、理论峰值 HBM 带宽（GB/s）、拐点 **Ridge Point**
2. **无插桩基线测量（Before）**
   - 明确计时方式（`CUDA Event` / `do_bench`、warmup 次数、repeats、中位数/P95）
   - 基线耗时、有效带宽（`GB/s`）或吞吐（`tokens/s`）、**占理论上限百分比**
3. **`nsys` / `ncu` 定位证据**
   - 贴出关键数字或截图（例如：`Long Scoreboard` 占比、`Bank Conflicts`、`Memory Throughput %`、Roofline 落点、Kernel 间空泡）
   - 明确写出一句话假设：*“我认为瓶颈是 ______，证据是 ______。”*
4. **优化改动（Diff 摘要）**
   - 贴出关键改动（如：标量 → `half2`/`float4`、Shared Memory `+1` padding、Warp Shuffle、CUDA Graph、私有直方图减少 `atomicCAS` 竞争）
5. **无插桩复测验证（After）**
   - 相同负载下 Before vs After 对比表（耗时、带宽、加速比、误差 `max_diff`、如果是端到端则填 `TTFT / TPOT / tokens/s`）

## 3. 简历 Bullet 自检模板（真实数据填好再写）
```markdown
- 针对 <场景/算子> 的 <瓶颈类型，如 Memory-bound / Bank Conflict / Launch Overhead>，
  使用 nsys/ncu 与 Roofline 定位到 <具体量化指标，如 32-way Bank Conflict / 带宽利用率仅 XX%>；
- 实施 <核心改动，如 tile[32][33] padding / half2 向量化 / Warp Shuffle 归约 / 原地融合>，
  在 <GPU 型号> 上通过正确性对拍（max_diff ≤ X），单算子提速 Yx、有效带宽达 Z GB/s（峰值 W%）。
```

## 4. 验收标准（2 分钟口述通关）
- [ ] 能不看稿子，在 **2 分钟内**讲清楚：**基线怎么测 → 工具抓到什么证据 → 为什么这么改 → 改完提升了多少 → 还有什么没做到极限**；
- [ ] 能回答面试官追问：*“如果再给你 1 周，下一步还会怎么优化？”*（如：`PTX/SASS` 检查、异步拷贝 `cp.async`、XOR Swizzle、FP8 量化、持久化 kernel 等）。

## 5. 本地实验记录
- 选定目标项目：`________`
- `REPORT.md` 完成：[ ]
- 简历版本已同步更新：[ ]
