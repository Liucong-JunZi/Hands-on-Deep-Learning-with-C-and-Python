# Lab 14：Fused `Add + RMSNorm`（真实 LLM 推理融合算子）

> **难度**：⭐⭐⭐⭐☆ ｜ **核心技能**：算子融合、`half2`、FP32 累加、Warp Shuffle、`pybind11 / load_inline`  
> **与 AI Infra / 面试联系**：Qwen3 / Llama 每层调用 2 次（28 层就是 56 次/token！）。直接对标你仓库里 [layernorm.py](../../dzyy-vllm/vllm-v3/src/compute/layers/layernorm.py)。

---

## 1. 学习目标
- 自己从零实现并优化 **`residual += x; x = rmsnorm(residual, weight, eps)`** 原地融合 kernel；
- 用 `torch.utils.cpp_extension.load_inline`（或 `pybind11`）接入 PyTorch，并与 Eager 实现做精度/带宽/端到端对比。

## 算子公式与手算例子
$$r = \text{residual} + x, \qquad y = \frac{r}{\sqrt{\frac{1}{H}\sum_{j=0}^{H-1} r_j^2 + \varepsilon}} \odot w$$
- **手算例**（`H = 2, eps = 0`）：`x = [1, 2]`, `residual = [2, 2]`, `w = [1, 0.5]`
  - `r = [3, 4]` → 均方 = $(9 + 16)/2 = 12.5$ → $\text{rms} = \sqrt{12.5} \approx 3.5355$
  - `y = [3/3.5355 * 1, 4/3.5355 * 0.5] ≈ [0.8485, 0.5657]`（原地写回 `x` 和 `residual`）

## 2. 前置环境与编译命令
```bash
# 运行 Python 验证 + 基准测试（确保装了 torch + nvcc）
python bench_and_verify.py --tokens 1 8 32 512 --hidden 2048

# 用 ncu 检查有效带宽与 Roofline 位置
ncu --set full -k regex:fused_add_rmsnorm --launch-skip 5 --launch-count 3 \
  -o lab14_ncu python bench_and_verify.py --tokens 32 --hidden 2048 --iters 20
```

## 3. 目录结构与接口契约
```text
lab14_fused_add_rmsnorm/
├── README.md
├── fused_add_rmsnorm.cu     # 你自己手写实现（先 scalar，再 half2/float4 向量化）
└── bench_and_verify.py      # 编译加载 + 精度对拍 + CUDA Event 测速 + 带宽计算
```
公式：
$$\text{residual} \leftarrow \text{residual} + x, \qquad x \leftarrow \frac{\text{residual}}{\sqrt{\frac{1}{H}\sum_{j=0}^{H-1} \text{residual}_j^2 + \varepsilon}} \odot w$$

## 4. 分步任务与测试用例
- [ ] **v1（标量 FP16）**：1 个 Block 处理 1 行，FP32 累加求平方和，复用 Lab 07 的 `block_reduce_sum`；
- [ ] **v2（`half2` 向量化）**：参考 Lab 09，处理好 `hidden_size` 非偶数的 fallback；
- [ ] （进阶）**v3（寄存器缓存 `residual`）**：尝试把 Pass 1 读进来的 `residual` 缓存在线程寄存器或 Shared Memory 里，避免 Pass 2 再读 HBM/L1；
- [ ] 测试 **`tokens = [1, 8, 32, 512]`**、**`hidden = 1024, 2048, 4096`**、**非偶数 `hidden = 1023`**；
- [ ] 计算有效 HBM 带宽 `GB/s` 与占显卡峰值带宽的百分比。

## 5. 预期输出样例
```text
GPU: <型号> | hidden_size=2048 | dtype=fp16
  tokens |  ref (us) | cuda (us) | speedup | eff BW (GB/s) |   max_diff
------------------------------------------------------------------------
       1 |     XX.XX |      X.XX |   X.XXx |         XXX.X |   0.00XXXX
       8 |     XX.XX |      X.XX |   X.XXx |         XXX.X |   0.00XXXX
      32 |     XX.XX |      X.XX |   X.XXx |         XXX.X |   0.00XXXX
     512 |     XX.XX |      X.XX |   X.XXx |         XXX.X |   0.00XXXX
```

## 6. 故意踩坑 / 常见报错对照
1. **用 FP16 累加平方和**：`hidden_size = 4096` 时大概率直接溢出成 `Inf`（FP16 最大值仅 `65504`！）→ 必须用 **FP32 累加**。
2. **输入张量不连续（non-contiguous）**：必须 `TORCH_CHECK(x.is_contiguous())` 防静默错算。
3. **非原地分配新输出**：破坏 **CUDA Graph** 的静态地址复用！

## 7. 观察与思考题（面试高频）
1. 融合前 vs 融合后，**少了几次 HBM 读写**？请手算 `AI = FLOPs / Bytes`，证明它属于极端的 **Memory-bound**！
2. 把你的算子插进 `dzyy-vllm/vllm-v3/src/compute/layers/layernorm.py` 后，如果单算子快了 2–3x，但端到端 `TPOT` 只快了 4%，你怎么用 **Amdahl 定律**向面试官解释？

## 8. 本地实验记录
- `v1` vs `v2` vs `v3` (`tokens=32, hidden=2048`)：`____` / `____` / `____ us`
- 峰值带宽占比：`____%`
- 接入 `dzyy-vllm` 后端到端 `TPOT` 变化：`____`
