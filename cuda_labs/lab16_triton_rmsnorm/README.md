# Lab 16：Triton 手写 `Add + RMSNorm`（对比 Lab 14 CUDA）

> **难度**：⭐⭐⭐☆☆ ｜ **核心技能**：`@triton.jit`、`tl.load/store`、`triton.testing.do_bench`  
> **与 AI Infra / 面试联系**：44 条全国真实 AI Infra JD 中 **`Triton` 出现 10/44（23%）**；写完这题你就能把 **PyTorch vs CUDA vs Triton** 的开发效率与带宽对比讲透！

## 1. 学习目标
- 掌握 Triton 的 Program ID (`tl.program_id(0)`)、掩码访存 (`mask=`) 与块内归约 (`tl.sum`)；
- 用同一套测试对拍 **PyTorch Eager**、**Lab 14 CUDA** 与 **Triton**。

## 算子公式与手算例子
$$r = \text{residual} + x, \qquad y = \frac{r}{\sqrt{\frac{1}{H}\sum_{j=0}^{H-1} r_j^2 + \varepsilon}} \odot w$$
- 例：`H=2, eps=0, x=[1,2], residual=[2,2], w=[1,0.5]` → `r=[3,4]`, `y≈[0.8485, 0.5657]`

## 2. 前置环境与运行命令
```bash
pip install triton torch
python triton_rmsnorm.py --tokens 1 8 32 512 --hidden 2048
```

## 3. 目录结构与接口契约
```text
lab16_triton_rmsnorm/
├── README.md
└── triton_rmsnorm.py   # @triton.jit kernel + 精度对拍 + do_bench 测速
```

## 4. 分步任务与测试用例
- [ ] 用 `@triton.jit` 实现 `fused_add_rmsnorm_kernel`（**FP32 累加**）；
- [ ] 使用 `triton.testing.do_bench` 测 `tokens = [1, 8, 32, 512]`, `hidden = [1024, 2048, 4096, 1023]`（测非 2 的幂次 mask 边界！）；
- [ ] 输出对比表：PyTorch / CUDA (Lab 14) / Triton 耗时、`speedup`、有效带宽 `GB/s`、`max_diff`。

## 5. 观察与思考题
1. Triton 自动帮你做了哪些 CUDA 里必须手写的事情（如 Shared Memory、Warp Shuffle、向量化）？
2. 什么时候 **CUDA 仍然不可替代**？（极端小 batch、自定义同步/原子逻辑、极限 PTX 调优）

## 6. 本地实验记录
- `tokens=32, hidden=2048`：PyTorch `____ us` | CUDA `____ us` | Triton `____ us`
- 峰值带宽占比：`____%`
