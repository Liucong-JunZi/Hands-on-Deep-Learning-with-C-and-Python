# Lab 09：向量化访存（`float4` / `half2` 压榨带宽）

> **难度**：⭐⭐☆☆☆ ｜ **核心技能**：`float4` / `half2`、`reinterpret_cast`、128-bit Load/Store、Tail Handling  
> **与 AI Infra / 面试联系**：大模型推理中 `RMSNorm` / `Elementwise` / `RoPE` 想贴住 Roofline 左斜坡，几乎必用 `float4`（16B）或 `half2` 向量化。

---

## 1. 学习目标
- 用 **`float4`（一次读写 16 字节，对应 PTX `ld.global.v4.f32`）** 改造 `vec_add`；
- 正确处理末尾 **非 4 倍数** 的 tail 元素，并验证地址对齐要求。

## 算子公式与手算例子
$$c_i = a_i + b_i, \quad \text{按 4 个元素打包成 } \text{float4 } (x, y, z, w)$$
- **手算例**（`n = 6` → `vec_n = 6 / 4 = 1` 个 `float4`，剩 `tail = 2` 个标量）：
  - `float4` 处理索引 `[0, 1, 2, 3]`（1 条 16B `ld.global.v4.f32` 指令！）
  - `tail` 循环处理索引 `[4, 5]`（2 个普通 `float`）

## 2. 前置环境与编译命令
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo vec_add_vec4.cu main.cpp -o lab09
./lab09
# 看看 PTX 里是不是真的生成了 ld.global.v4.f32 / st.global.v4.f32！
nvcc -ptx -O3 -arch=sm_75 vec_add_vec4.cu -o lab09.ptx && grep -E "ld\.global\.v4|st\.global\.v4" lab09.ptx
```

## 3. 目录结构与接口契约（标准 `.h / .cu / main.cpp`）
```text
lab09_vectorized/
├── README.md
├── vec_add_vec4.h      # 纯 C++ 声明：暴露 Host 启动/测速函数（不泄露 <cuda_runtime.h>）
├── vec_add_vec4.cu     # CUDA 实现：__global__ kernel + vec_add_vec4.h 中声明的函数
└── main.cpp       # 纯 C++ 入口：只 #include "vec_add_vec4.h"，负责造数据、对拍与打印指标
```
`vec_add_vec4.h` 接口声明：
```cpp
#pragma once
float launch_vec_add_scalar(const float* h_a, const float* h_b, float* h_c, int n);
float launch_vec_add_float4(const float* h_a, const float* h_b, float* h_c, int n);
```
核心代码提示：
```cpp
int vec_n = n / 4;
const float4* a4 = reinterpret_cast<const float4*>(a);
const float4* b4 = reinterpret_cast<const float4*>(b);
float4*       c4 = reinterpret_cast<float4*>(c);
```
并把剩下 `vec_n * 4` ~ `n - 1` 的元素单独处理！

## 4. 分步任务与测试用例
- [ ] 实现标量版 `vec_add_f32` 和向量化版 `vec_add_f4`（含 tail 处理）；
- [ ] （进阶）再写一版 FP16 的 `vec_add_h2`（`half2` 或 `uint4` 一次 8 个 half = 16 字节）；
- [ ] 测试规模：`N = 1, 3, 4, 7, 1000003, (1 << 26)`；
- [ ] 用 `CUDA Event` 对比标量 vs 向量化的耗时、带宽和占显卡峰值带宽的百分比；
- [ ] 用 `ncu` 对比两者的 **`Executed Instructions`（执行指令数）**！

## 5. 预期输出样例
```text
[PASS] scalar  N=67108864 : X.XX ms (XXX GB/s, XX% peak)
[PASS] float4  N=67108864 : X.XX ms (XXX GB/s, XX% peak)
[PASS] tail    N=1000003  : max_diff=0.000000e+00
```

## 6. 故意踩坑 / 常见报错对照
1. **地址未 16 字节对齐**：若传入一个偏移了 1 个 `float`（4 字节）的指针再强转 `float4*`，会直接触发 `misaligned address` 运行时错误！（`cudaMalloc` 默认保证 256 字节对齐。）
2. **忘记处理 tail 元素**：测 `N = 1000003` 时最后 3 个元素不会被算到！

## 7. 观察与思考题（面试高频）
1. 同样读 16 字节，为什么 1 条 `ld.global.v4.f32` 通常比 4 条 `ld.global.f32` 更快？（指令发射次数降为 1/4、LSU 吞吐更高。）
2. 如果标量版已经达到峰值带宽的 90%，改成 `float4` 后加速比大概会怎样？为什么？
3. 在什么场景下 `uint4`（16B = 8 个 FP16/BF16）比 `half2`（4B）更香？

## 8. 本地实验记录
- `scalar` vs `float4` 耗时 / 带宽：`____` vs `____`
- `ncu` 指令数下降比例：`____`
