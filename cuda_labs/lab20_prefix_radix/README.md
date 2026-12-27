# Lab 20：Prefix Caching 对比（`vLLM` Hash vs `SGLang` RadixAttention）

> **难度**：⭐⭐⭐☆☆ ｜ **核心技能**：Prefix Hash、Radix Tree、LRU 淘汰、前缀命中率  
> **与 AI Infra / 面试联系**：44 条真实 JD 中 **`SGLang` 43% 几乎追平 `vLLM` 50%！** 这题让你一次讲清两家框架的核心差异。

## 1. 学习目标
- 分别实现极简版 **Hash Prefix Index** 与 **Radix Tree（压缩前缀树）**；
- 模拟多轮对话 / 共享 System Prompt 流量，统计 **Token 级前缀命中率** 与 **省下的 Prefill 计算量**。

## 算子公式与手算例子
- **前缀命中率**：
  $$\text{hit\_rate} = \frac{\sum \text{reused\_prompt\_tokens}}{\sum \text{total\_prompt\_tokens}}$$
- 例：10 条请求共享 512-token system prompt，每条额外 user prompt 128 tokens → 命中 `9 * 512 / (10 * 640) = 72%`！

## 2. 运行命令
```bash
python prefix_compare.py
```

## 3. 目录结构与接口契约
```text
lab20_prefix_radix/
├── README.md
└── prefix_compare.py
```

## 4. 分步任务与测试用例
- [ ] 实现 Hash 按固定 `block_size=16` 逐块哈希匹配（`block_hash = hash(parent_hash, tokens)`）；
- [ ] 实现简易 Radix Tree 插入/最长前缀匹配（支持任意长度边界切分）；
- [ ] 用包含 **非 `block_size` 对齐前缀** 的多轮对话工作负载对比两者命中率与实现复杂度。

## 5. 观察与思考题
1. 为什么 Hash Prefix Caching 的 `parent_hash` 必须把前面所有块串起来？
2. 对照本地 [dzyy-vllm/vllm-v3/src/data/prefix/](../../dzyy-vllm/vllm-v3/src/data/prefix/) 里的 `hash_index.py` 和 `radix_index.py`，总结工程上怎么处理 **引用计数 + LRU 驱逐**。

## 6. 本地实验记录
- Hash 命中率：`____%` vs Radix 命中率：`____%`
