# Lab 22：Megatron TP 切分与 `NCCL` 通信耗时估算

> **难度**：⭐⭐⭐⭐☆ ｜ **核心技能**：Column/Row Parallel、AllReduce Ring 公式、计算通信重叠  
> **与 AI Infra / 面试联系**：**`并行` 57% + `通信` 55% + `NCCL` 23%**！对应本地 [dzyy-vllm/vllm-v4](../../dzyy-vllm/vllm-v4/README.md)。

## 1. 学习目标
- 推导并验证 **MLP（ColumnParallel → GeLU/SiLU → RowParallel）** 在 `TP` 下的切分与 **只需要 1 次 AllReduce** 的原因；
- 学会用 **Ring AllReduce 带宽公式**估算多卡通信耗时，并与计算耗时比较。

## 算子公式与手算例子
- **Ring AllReduce 传输量（`P` 张卡，数据量 `M` 字节）**：
  $$\text{bytes\_per\_rank} = 2 \cdot \frac{P - 1}{P} \cdot M$$
- 例：`P = 8` 卡、单次激活 `M = 16 MB`、NVLink 单向带宽 `300 GB/s` → `2 * (7/8) * 16 MB / 300 GB/s ≈ 93 µs`（还没算延迟！）。

## 2. 运行命令
```bash
python tp_verify.py
```

## 3. 目录结构与接口契约
```text
lab22_tp_nccl_sim/
├── README.md
└── tp_verify.py   # 单机 PyTorch 模拟 TP=2/4 切分并与全量 MLP 对拍 + 通信估算
```

## 4. 分步任务与测试用例
- [ ] 用 PyTorch 实现全量 SwiGLU MLP 与 **TP=4 切分版**（验证 `max_diff < 1e-4`）；
- [ ] 打印每一层 TP 通信字节数，分别估算在 **NVLink（300 GB/s）** vs **PCIe（25 GB/s）** 下的通信耗时；
- [ ] 有多卡时直接跑 `torchrun --nproc_per_node=2` 验证真实 `dist.all_reduce`。

## 5. 观察与思考题
1. 为什么 **RowParallel** 后需要 `AllReduce`，而 **ColumnParallel** 后不需要？
2. 为什么 **TP 通常只放机内（NVLink），很少跨机（IB/RoCE）**？

## 6. 本地实验记录
- TP=4 与全量 MLP `max_diff`：`____`
- NVLink vs PCIe 估算耗时：`____ us` vs `____ us`
