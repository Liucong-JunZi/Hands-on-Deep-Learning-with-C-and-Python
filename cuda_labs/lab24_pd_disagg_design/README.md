# Lab 24：系统设计题 — P/D 分离与多级 KV Cache

> **难度**：⭐⭐⭐⭐☆ ｜ **核心技能**：Prefill/Decode Disaggregation、HBM→DRAM→NVMe、SLO 估算  
> **与 AI Infra / 面试联系**：**星环 45–65K / 华为 27 届等生产级架构高频面试题**！

## 1. 学习目标
- 用**第一性原理数值估算**解释为什么需要 **P/D 分离** 与 **多级 KV Cache 池化**；
- 写出 1 份 1 页的系统设计文档 `DESIGN.md`。

## 估算公式与手算例子
- **Prefill → Decode 单请求 KV 传输耗时**：
  $$T_{\text{kv\_xfer}} = \frac{\text{prompt\_len} \times \text{bytes\_per\_token}}{\text{network\_bw}}$$
- 例：`prompt_len = 4096`、`112 KB/token` → `KV ≈ 448 MB`：
  - 经 `400 Gbps (50 GB/s)` IB/RDMA：`448 MB / 50 GB/s ≈ 9.0 ms`（可接受！）
  - 经普通 `10 Gbps (1.25 GB/s)` 以太网：`448 MB / 1.25 GB/s ≈ 358 ms`（**彻底炸裂！**）

## 2. 本实验任务（写 `DESIGN.md`）
- [ ] 画出 **Prefill 集群 → KV 传输层（RDMA/NIXL/Mooncake）→ Decode 集群** 的架构图（Mermaid）；
- [ ] 分别填出 **4K / 32K / 128K 上下文** 在 HBM / DRAM / NVMe 三层的容量与传输耗时估算；
- [ ] 回答面试追问：**什么时候不该开 P/D 分离？**（流量小 / 短 prompt / 没有高速 RDMA 网络时，额外传输和调度复杂度划不来。）

## 3. 本地实验记录
- `DESIGN.md` 完成：[ ]
