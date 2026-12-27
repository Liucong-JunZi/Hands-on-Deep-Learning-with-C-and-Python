# Lab 01：CUDA Runtime API 最小闭环（`vec_add` + `CUDA_CHECK`）

> **难度**：⭐☆☆☆☆ ｜ **核心技能**：`cuda_runtime.h`、`cudaMalloc`、`cudaMemcpy`、`<<<grid, block>>>`、错误检查宏  
> **与 AI Infra / 面试联系**：**44 条真实 AI Infra JD 中 `CUDA` 占 18/44、日常工程几乎全部使用 Runtime API**。本实验建立你后续所有 CUDA 算子实验的统一工程骨架。

---

## 1. 学习目标
- 掌握 **CUDA Runtime API** 最标准的 6 步骨架：分配显存 → 拷贝输入 → 启动 Kernel → 错误检查/同步 → 拷回结果 → 释放显存；
- 写出可复用的 `CUDA_CHECK(call)` 宏，养成检查启动错误（`cudaGetLastError()`）的习惯；
- 学会使用 `compute-sanitizer` 做零容忍越界检查。

## 算子公式与手算例子
$$c_i = a_i + b_i, \quad i \in [0, n)$$
- 输入：`a = [1.0, -2.5, 3.0]`, `b = [4.0, 0.5, -1.0]`
- 输出：`c = [5.0, -2.0, 2.0]`

## 2. 前置环境与编译命令
```bash
# 查看 GPU 算力（Colab T4=7.5 → sm_75, A100=8.0 → sm_80, L4=8.9 → sm_89）
nvidia-smi --query-gpu=name,compute_cap --format=csv

# 编译并运行（把 sm_75 换成你的显卡算力）
# nvcc 会自动把 .cu 交给 GPU 编译器、把 .cpp 交给 g++，最后链接在一起
nvcc -O2 -std=c++17 -arch=sm_75 -lineinfo vec_add.cu main.cpp -o lab01
./lab01

# 必做内存越界检查
compute-sanitizer ./lab01
```

## 3. 目录结构与接口契约（大项目标准三文件拆分）
```text
lab01_runtime_vec_add/
├── README.md
├── vec_add.h      # 纯 C++ 声明：暴露 Host 侧启动函数（不出现 <<<...>>> 或 __global__）
├── vec_add.cu     # CUDA 实现：__global__ vec_add kernel + launch_vec_add(...)
└── main.cpp       # 纯 C++ 入口：构造边界数据、调用 launch_vec_add、对拍 max_diff
```
`vec_add.h` 声明（`main.cpp` 只 `#include "vec_add.h"`，不用懂 CUDA 语法）：
```cpp
#pragma once
void launch_vec_add(const float* h_a, const float* h_b, float* h_c, int n);
```
`vec_add.cu` 内部实现：
```cpp
__global__ void vec_add_kernel(const float* a, const float* b, float* c, int n);
// 在 launch_vec_add 里完成：cudaMalloc → cudaMemcpy(H2D) → <<<grid, block>>> → cudaGetLastError → cudaDeviceSynchronize → cudaMemcpy(D2H) → cudaFree
```

## 4. 分步任务与测试用例
- [ ] 实现 `CUDA_CHECK(call)` 宏（打印文件名、行号、`cudaGetErrorString(err)` 并退出）；
- [ ] `vec_add.cu` 实现 `vec_add_kernel`（必写 `if (idx < n)`）和 `launch_vec_add`（`cudaMalloc` → `cudaMemcpy(H2D)` → `vec_add_kernel<<<grid, block>>>` → `cudaGetLastError()` → `cudaDeviceSynchronize()` → `cudaMemcpy(D2H)` → `cudaFree`）；
- [ ] `main.cpp` 只 `#include "vec_add.h"`，构造数据、调用 `launch_vec_add` 并与 CPU 对拍；
- [ ] **防假通过测试数据**：不要全填 `1.0f + 2.0f`！请用随索引变化且含负数/小数的输入（如 `a[i] = sinf(i)`, `b[i] = -0.5f * (i % 13)`）；
- [ ] 覆盖至少 **4 组边界规模**：`N = 1`、`N = 256`、`N = 257`、`N = 1000003`；
- [ ] 与 CPU 参考结果逐元素比对，输出 `max_abs_diff`。

## 5. 预期输出样例
```text
[PASS] N=1        max_diff=0.000000e+00
[PASS] N=256      max_diff=0.000000e+00
[PASS] N=257      max_diff=0.000000e+00
[PASS] N=1000003  max_diff=0.000000e+00
```

## 6. 故意踩坑 / 常见报错对照
1. **去掉 `if (idx < n)`**：跑 `N = 1000003` 时多出来的线程会越界写显存（`compute-sanitizer ./lab01` 会立刻抓出来！）。
2. **`grid = n / block` 忘了向上取整**：跑 `N = 257` 时第 257 个元素根本没算，直接 FAIL。
3. **忘记在 `<<<...>>>` 后调 `cudaGetLastError()`**：如果把 `block` 改成 `2048`（超过单 Block 上限 1024），启动会静默失败！
4. **把 `cudaMemcpy` 的字节数写成元素个数 `n`**：只拷了前 1/4 的数据，结果全错。

## 7. 观察与思考题（面试高频）
1. 函数修饰符 **`__global__`**、**`__device__`**、**`__host__`** 分别代表谁调用、在哪运行？为什么 `__global__` 返回值必须是 `void`？
2. 为什么 CUDA Kernel 启动是**异步的**？`cudaGetLastError()` 和 `cudaDeviceSynchronize()` 分别捕获哪一类错误？
3. 一维向量索引为什么写作 `int idx = blockIdx.x * blockDim.x + threadIdx.x;`？`grid = (n + block - 1) / block` 为什么不会漏掉尾巴元素？

## 8. 本地实验记录
- GPU 型号 / 算力：`________` / `sm___`
- [ ] 代码完成并通过 4 组边界测试
- [ ] 已执行 `compute-sanitizer ./lab01`（0 error）
- 关键观察笔记：`________`
