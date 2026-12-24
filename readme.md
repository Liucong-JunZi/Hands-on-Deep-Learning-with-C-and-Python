# C++20 深度学习矩阵库 TODO List

目标：用严格 **C++20** 从零实现一个可训练简单神经网络（MLP / MNIST）的轻量级矩阵/张量库。

## 当前已完成

- [x] 配置 CMake C++20 标准（[CMakeLists.txt](CMakeLists.txt)）
- [x] 配置 VS Code C++20 IDE 检查（`.vscode/c_cpp_properties.json`、`.clangd`）
- [x] 固定维度模板结构体 `Matrix2D<T, N, M>`、`Matrix3D<T, N, M, K>`（[matrixmutipulation.cpp](matrixmutipulation.cpp)）

---

## Phase 1：固定维度矩阵练手（C++20 基础）

- [ ] 清理 `matrixmutipulation.cpp` 末尾未完成的 `template <typename T>`
- [ ] 在 `CMakeLists.txt` 中添加 `add_executable` / `add_library` 并导出 `compile_commands.json`
- [ ] 定义 C++20 `Numeric` concept 约束元素类型
- [ ] 实现 `constexpr` 矩阵乘法 `multiply_matrices`（`A(N×M) * B(M×P) -> C(N×P)`）
- [ ] 实现 `transpose`（`N×M -> M×N`）
- [ ] 实现 `is_full_rank`（$2\times 2$/$3\times 3$ 行列式 + 通用列主元高斯消元）
- [ ] 用 `static_assert` 验证编译期求值结果

## Phase 2：动态 `Tensor<T>` 核心数据结构

- [ ] 拆分头文件与源文件（例如 `include/`、`src/`、`tests/`）
- [ ] 实现堆上连续存储 `Tensor<T>`（`std::vector<T>` + `shape`）
- [ ] 实现 `stride` 计算与 `index` 寻址
- [ ] 实现视图 / 形状变换：`reshape`、`transpose`、`slice`
- [ ] 实现初始化工具：`zeros`、`ones`、`randn`、`xavier_uniform`、`he_uniform`
- [ ] 维度检查与错误处理（抛出异常或断言）

## Phase 3：基础算子层

- [ ] 逐元素运算：`+`、`-`、`*`、`/`、`exp`、`log`、`sqrt`、`pow`
- [ ] 广播机制（Broadcasting，至少支持 bias 加法）
- [ ] 归约运算（沿指定 axis）：`sum`、`mean`、`max`、`argmax`
- [ ] 矩阵乘法：`matmul`（2D）与批量 `bmm`（3D）

## Phase 4：深度学习算子与层

- [ ] 激活函数：`ReLU`、`Sigmoid`、`Tanh`、`GELU`
- [ ] 数值稳定的 `Softmax` / `LogSoftmax`（减去最大值防溢出）
- [ ] 损失函数：`MSE`、`CrossEntropy`
- [ ] 基础层：`Linear`（`XW + b`）、`LayerNorm` / `BatchNorm`
- [ ] （可选）`Conv2d` / `MaxPool2d`

## Phase 5：自动求导（Autograd）与训练

- [ ] 为 `Tensor` 添加 `data`、`grad`、`requires_grad`
- [ ] 构建计算图节点与 `backward` 闭包
- [ ] 实现拓扑排序反向传播（Reverse-mode Autodiff）
- [ ] 实现优化器：`SGD`（含 momentum）、`Adam` / `AdamW`
- [ ] 跑通最小训练闭环：XOR / 二分类
- [ ] 跑通 MNIST 2 层 MLP 训练与评估

## Phase 6：测试与性能优化

- [ ] 单元测试（矩阵算子边界情况、空矩阵、除零/NaN 检查）
- [ ] 数值梯度检查（finite difference 对拍 `backward`）
- [ ] 与 NumPy / PyTorch 结果对齐验证
- [ ] `matmul` 循环分块（tiling / cache-friendly）与循环顺序优化
- [ ] （进阶）SIMD（ARM NEON / AVX）、多线程（OpenMP）
- [ ] （进阶）Apple Silicon Accelerate / Metal 或 CUDA 后端

---

## 构建参考

```bash
cmake -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build
```
