# Lab 17：Triton 分块 `GEMM` 与 `@triton.autotune`

> **难度**：⭐⭐⭐⭐☆ ｜ **核心技能**：Tiled MatMul、`@triton.autotune`、`num_warps` / `num_stages`、Compute-bound Roofline  
> **与 AI Infra / 面试联系**：理解 `torch.compile(mode="max-autotune")` 底层到底在调什么参数，补齐“算力受限（平顶）”经验。

## 1. 学习目标
- 实现带 **2D Tiling + FP32 累加** 的 Triton `matmul`；
- 用 `@triton.autotune` 自动搜索最优 `(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)`。

## 算子公式与手算例子
$$C_{m,n} = \sum_{k=0}^{K-1} A_{m,k} B_{k,n}, \qquad \text{TFLOPS} = \frac{2 M N K}{\text{time\_s} \times 10^{12}}$$
- 例：`M=N=K=4096`，总计算量 = $2 \times 4096^3 \approx 137.4\text{ GFLOPs}$。

## 2. 前置环境与运行命令
```bash
python triton_gemm.py --m 1024 --n 4096 --k 4096
```

## 3. 目录结构与接口契约
```text
lab17_triton_autotune_gemm/
├── README.md
└── triton_gemm.py
```

## 4. 分步任务与测试用例
- [ ] 实现分块 `matmul_kernel`（FP16 输入、`tl.dot`、FP32 累加）；
- [ ] 添加至少 4 组 `triton.Config` 给 `@triton.autotune`；
- [ ] 分别测 **Decode 形状 (`M=8, N=4096, K=4096`)** 与 **Prefill 形状 (`M=2048, N=4096, K=4096`)**，对比 `torch.matmul`（cuBLAS）的 `TFLOPS` 与 `max_diff`。

## 5. 观察与思考题
1. 为什么 `num_stages`（软件流水线预取）在 Ampere/Hopper 上影响巨大？
2. 对比 `M=8` 与 `M=2048` 时，最优 `BLOCK_M` 为什么完全不同？

## 6. 本地实验记录
- `M=2048, N=4096, K=4096`：Triton `____ TFLOPS` vs cuBLAS `____ TFLOPS`
