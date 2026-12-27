# Lab 23：MoE Top-K Router 与 Expert Parallel（EP）负载均衡

> **难度**：⭐⭐⭐⭐☆ ｜ **核心技能**：Top-K Routing、Dispatch/Combine（All-to-All）、负载不均（Straggler）  
> **与 AI Infra / 面试联系**：**`MoE` 34% + `EP` 18%**（DeepSeek / Qwen3-MoE 标配）！直接对应本地 [dzyy-vllm/vllm-v5/smoke.py](../../dzyy-vllm/vllm-v5/smoke.py)。

## 1. 学习目标
- 实现一个极简 **MoE 层（`num_experts=8, top_k=2`）**：Gate → Softmax → Top-K → 按专家分组计算 → 加权合并；
- 模拟 **热门专家（负载倾斜）**，量化专家并行（EP）里的“木桶效应（Straggler）”。

## 算子公式与手算例子
$$y = \sum_{i \in \text{TopK}(G(x))} g_i(x) \cdot E_i(x)$$
- 例：`top_k=2`，某 token 选到专家 `(2, 5)`，门控权重 `(0.7, 0.3)` → `y = 0.7 * E_2(x) + 0.3 * E_5(x)`。

## 2. 运行命令
```bash
python moe_ep_lab.py
```

## 3. 目录结构与接口契约
```text
lab23_moe_ep_router/
├── README.md
└── moe_ep_lab.py
```

## 4. 分步任务与测试用例
- [ ] 实现 PyTorch 参考版 MoE 前向；
- [ ] 统计均匀路由 vs 倾斜路由下每个专家收到的 token 数，计算 **`max_load / avg_load`**；
- [ ] 估算 `EP` 下 **All-to-All** 通信量（每个 token 送往 `top_k` 个专家再收回）。

## 5. 观察与思考题
1. 为什么 **EP（专家并行）** 通信用的是 **`All-to-All`** 而不是 `AllReduce`？
2. 为什么 DeepSeek / Qwen3-MoE 推理里要做 **Grouped GEMM** 或 **负载均衡/冗余专家**？

## 6. 本地实验记录
- 倾斜路由 `max_load / avg_load`：`____`
- （可选）跑通 `dzyy-vllm/vllm-v5/smoke.py`：[ ]
