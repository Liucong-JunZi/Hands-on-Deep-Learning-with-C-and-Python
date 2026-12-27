# Lab 18：模型量化基础（INT8 / W4A16 / FP8 与 KV Cache 量化）

> **难度**：⭐⭐⭐☆☆ ｜ **核心技能**：Symmetric/Asymmetric 量化、Per-Channel / Per-Group、RMSE / Cosine 精度对齐  
> **与 AI Infra / 面试联系**：44 条真实 JD 中 **`量化` 出现 17/44（39%）**、`FP8` 占 11%，对应你本地 [dzyy-vllm/vllm-v6](../../dzyy-vllm/vllm-v6/README.md)。

## 1. 学习目标
- 亲手实现 **Per-Tensor / Per-Channel / Per-Group（group_size=128）** 量化与反量化；
- 量化分析量化前后的 **显存压缩比、有效带宽节省与数值误差（RMSE / Cosine）**。

## 算子公式与手算例子
- **对称量化（INT8，范围为 `[-127, 127]`）**：
  $$s = \frac{\max |x|}{127}, \quad q = \text{round}(x / s), \quad \hat{x} = q \cdot s$$
- 例：`x = [-2.0, 0.5, 1.0, 2.0]` → `s = 2/127 ≈ 0.01575` → `q = [-127, 32, 64, 127]`。

## 2. 运行命令
```bash
python quant_lab.py
```

## 3. 目录结构与接口契约
```text
lab18_quant_int8_fp8/
├── README.md
└── quant_lab.py
```

## 4. 分步任务与测试用例
- [ ] 实现 INT8 对称量化（per-tensor vs per-channel）与 **模拟 W4A16 group-wise（`group_size=128`）**；
- [ ] 故意往权重/激活里注入 **1 个 outlier（如 `100.0`）**，对比 per-tensor vs per-channel 的 **RMSE 与 Cosine 相似度**；
- [ ] （进阶）阅读 `dzyy-vllm/vllm-v6/README.md`，对比 **FP8 E4M3** 与 **INT8** 在异常值场景下的差异。

## 5. 观察与思考题
1. 为什么 LLM 推理 Decode 阶段做 **W4A16 / FP8** 量化能大幅提速？（直接从 Roofline 带宽角度答！）
2. **SmoothQuant** 和 **AWQ** 分别是怎么解决 activation outlier（激活异常值）的？

## 6. 本地实验记录
- outlier 注入下 RMSE：per-tensor `____` vs per-channel `____`
