# Lab 19：手写迷你 `PagedAttention` 块表管理器

> **难度**：⭐⭐⭐☆☆ ｜ **核心技能**：Logical→Physical Block Table、显存碎片率、KV Cache 容量公式  
> **与 AI Infra / 面试联系**：**`vLLM` 50% + `KV Cache` 36%** 必考核心！对应本地 [dzyy-vllm/vllm-v1](../../dzyy-vllm/vllm-v1/README.md)。

## 1. 学习目标
- 用纯 Python/C++ 手写一个可运行的 **`BlockManager`（allocate / free / append_token）**；
- 量化对比 **连续预分配 KV Cache** vs **PagedAttention 分页分配（`block_size=16`）** 的显存浪费率。

## 算子公式与手算例子
- **单个 Token 的 KV Cache 显存（字节）**：
  $$\text{bytes/token} = 2 \times L \times H_{kv} \times d \times \text{dtype\_bytes}$$
- 例（Qwen3/Llama 近似）：`L=28, H_kv=8, d=128, FP16(2B)` → `2 * 28 * 8 * 128 * 2 = 114,688 B ≈ 112 KB/token`（128K 上下文单条请求 ≈ **14 GB**！）。

## 2. 运行命令
```bash
python paged_kv_sim.py
```

## 3. 目录结构与接口契约
```text
lab19_kv_cache_paged/
├── README.md
└── paged_kv_sim.py
```

## 4. 分步任务与测试用例
- [ ] 实现 `BlockManager(total_blocks, block_size=16)`：维护 `free_blocks` 队列与每个请求的 `block_table`；
- [ ] 模拟 100 条变长请求（长度 10~2000，含并发到达与提前结束释放）；
- [ ] 对比 **连续预分配（按 max_len=2048 预留）** vs **分页 KV（按需申请 block）** 的**显存利用率与最大并发 batch size**。

## 5. 观察与思考题
1. PagedAttention 彻底消除了哪两种碎片，还保留了哪一种？（内部碎片最多只有最后一个 block 的 `block_size - 1` 个 token。）
2. **GQA（Grouped-Query Attention）** 为什么能把 KV Cache 显存砍成原来的 `H_kv / H_q`？

## 6. 本地实验记录
- 连续预分配利用率：`____%` vs 分页 KV 利用率：`____%`
