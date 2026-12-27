# Lab 21：Continuous Batching 与 Chunked Prefill 调度仿真

> **难度**：⭐⭐⭐☆☆ ｜ **核心技能**：Iteration-level Scheduling、Chunked Prefill、TTFT/TPOT/Goodput  
> **与 AI Infra / 面试联系**：**`调度` 出现 27/44（61%）**！直接对应本地 [dzyy-vllm/vllm-v2](../../dzyy-vllm/vllm-v2/README.md)。

## 1. 学习目标
- 对比 **Static Batching** vs **Continuous Batching** vs **Chunked Prefill（限制单步 token 预算）**；
- 画出长 prefill 插入时，已有 Decode 请求 **TPOT 抖动**如何被 Chunked Prefill 压平。

## 算子公式与手算例子
- `TTFT = t_first_token - t_arrival`
- `TPOT = (t_last_token - t_first_token) / (output_tokens - 1)`
- 例：1 条长请求 2048 prompt + 4 条正在 decode 的短请求；若 `token_budget = 256`，长 prompt 被切成 `8` 个 chunk，每步只花 `256` token 预算，避免卡死 4 条 decode 请求！

## 2. 运行命令
```bash
python scheduler_sim.py
```

## 3. 目录结构与接口契约
```text
lab21_continuous_batching/
├── README.md
└── scheduler_sim.py
```

## 4. 分步任务与测试用例
- [ ] 实现简单耗时模型 `step_ms(prefill_tokens, decode_tokens)`；
- [ ] 模拟混合到达流量（短请求 + 突发 2048-token 长请求）；
- [ ] 输出 3 种调度策略的 **P50/P95 TTFT、P50/P95 TPOT、总体 tokens/s**。

## 5. 观察与思考题
1. 为什么 **Static Batching** 的 GPU 利用率很低？（短请求必须干等最长的请求生成完。）
2. **Chunked Prefill** 的 `max_num_batched_tokens` 设得太大或太小分别有什么副作用？

## 6. 本地实验记录
- Static vs Continuous vs Chunked：P95 TPOT `____` / `____` / `____ ms`
