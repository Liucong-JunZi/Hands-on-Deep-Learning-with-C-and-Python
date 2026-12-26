# Lab 01：CUDA Driver API 最小闭环（`vec_add.ptx` + `cuLaunchKernel`）

> **难度**：⭐☆☆☆☆ ｜ **核心技能**：`cuda.h`、`PTX`、`cuLaunchKernel`、错误检查宏  
> **与 AI Infra / 面试联系**：PyTorch / vLLM / Triton 底层最终都走 Driver API；`torch.profiler` 里耗掉 6–7µs 的 `cuLaunchKernel` 就是本实验的主角。

---

## 1. 学习目标
- 亲手区分 **Driver API（`cuda.h` / `libcuda.so`）** 与 **Runtime API（`cuda_runtime.h`）**；
- 走通 `.cu → .ptx → cuModuleLoad → cuModuleGetFunction → cuLaunchKernel` 完整链路；
- 学会打开 `.ptx` 看一眼真正的 GPU 中间汇编。

## 2. 前置环境与编译命令
```bash
# 查看 GPU 算力（如 8.0 → sm_80，8.6 → sm_86，8.9 → sm_89，9.0 → sm_90）
nvidia-smi --query-gpu=name,compute_cap --format=csv

# 1) 把设备端 kernel 编译为 PTX（把 sm_80 换成你的算力）
nvcc -ptx -arch=sm_80 vec_add.cu -o vec_add.ptx

# 2) 用普通 g++ 编译主机端代码并链接 libcuda
g++ -O2 -std=c++17 main.cpp -lcuda -o vec_add_driver

# 3) 运行（确保 vec_add.ptx 在当前目录）
./vec_add_driver
```

## 3. 目录结构与接口契约
```text
lab01_driver_api/
├── README.md
├── vec_add.cu     # 只放设备端 kernel（不需要 main，不需要 <<<...>>>）
└── main.cpp       # 纯 Host 代码，通过 Driver API 加载并启动 PTX
```
Kernel 精确签名（必须加 `extern "C"`）：
```cpp
extern "C" __global__ void vec_add(const float* a, const float* b, float* c, int n);
```

## 4. 分步任务与测试用例
- [ ] 实现 `CU_CHECK(call)` 宏（打印文件名、行号、`cuGetErrorString` 错误信息并退出）；
- [ ] `main.cpp` 完成：`cuInit(0)` → `cuDeviceGet` → `cuCtxCreate` → `cuModuleLoad` → `cuModuleGetFunction` → `cuMemAlloc` / `cuMemcpyHtoD` → `cuLaunchKernel` → `cuCtxSynchronize` / `cuMemcpyDtoH` → 逆序释放；
- [ ] **防假通过测试数据**：不要全填 `1.0f + 2.0f`！请用随索引变化且含负数/小数的输入（如 `a[i] = sinf(i)`, `b[i] = -0.5f * (i % 13)`），否则下标算错也可能蒙混过关；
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
1. **去掉 `extern "C"`**：运行 `cuModuleGetFunction` 会报 `CUDA_ERROR_NOT_FOUND`（C++ 名字修饰导致找不到 `"vec_add"`）。
2. **`args[]` 漏写 `&`**：如把 `&d_a` 写成 `d_a`，或 `n` 的地址生命周期结束 → `CUDA_ERROR_ILLEGAL_ADDRESS`。
3. **PTX 文件路径不对**：会报 `CUDA_ERROR_FILE_NOT_FOUND`（检查是否在包含 `vec_add.ptx` 的目录下运行）。
4. **去掉 `if (idx < n)`**：跑 `N = 1000003` 时多出的线程会越界写显存（可用 `compute-sanitizer ./vec_add_driver` 抓到！）。

## 7. 观察与思考题（面试高频）
1. 执行 `cat vec_add.ptx`，找到 `add.f32`、`ld.global.f32`、`st.global.f32` 这几条 PTX 指令，它们分别对应哪行 C++？
2. 为什么 **Runtime API** 的 `<<<grid, block>>>` 本质上是 `cuLaunchKernel` 的语法糖？
3. 如果把 `cuLaunchKernel` 放在循环里执行 1000 次（`N=256`），在 `nsys` 里 `cuLaunchKernel` 的 CPU 耗时和 GPU kernel 执行耗时谁更长？

## 8. 本地实验记录
- GPU 型号 / 算力：`________` / `sm___`
- [ ] 代码完成并通过 4 组边界测试
- [ ] 已执行 `compute-sanitizer ./vec_add_driver`（0 error）
- [ ] 已阅读生成的 `vec_add.ptx`
- 关键观察笔记：`________`
