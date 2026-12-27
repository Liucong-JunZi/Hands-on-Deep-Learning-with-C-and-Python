# `mini-kv-engine`：一个项目记住全部 ~39 个 CUDA Runtime API + ~10 个 Kernel 原语

> **目的**：不再死背枯燥的 API 手册！把全部高频 + 进阶 CUDA API 串成一条真实的故事线：  
> **选卡体检 → 开 KV 池 → 清零搬运 → 建流开算（含 10 个 Kernel 原语）→ Event 掐表 → 录成 CUDA Graph → 进阶 IPC / P2P / 外部信号量**

## 目录结构（标准三文件）
```text
mini_kv_engine/
├── README.md     # API 记忆地图（打勾自检）
├── engine.h      # 纯 C++ 声明
├── engine.cu     # CUDA 实现（带 7 个阶段的清晰 TODO 注释 + Kernel 内置原语）
└── main.cpp      # 测试入口：跑通单步 Decode 对比 Eager vs CUDA Graph
```

## 编译与运行（Colab T4：`sm_75`）
```bash
nvcc -O3 -std=c++17 -arch=sm_75 -lineinfo engine.cu main.cpp -o mini_kv_engine
./mini_kv_engine
compute-sanitizer ./mini_kv_engine
```

## 完整 API 打卡地图

### Host 端：9 类 ~39 个 Runtime API
- **① 设备/错误/同步（6）**：`cudaSetDevice` · `cudaGetDeviceProperties` · `cudaOccupancyMaxPotentialBlockSize` · `cudaGetLastError` · `cudaGetErrorString` · `cudaDeviceSynchronize`
- **② 显存管理（7）**：`cudaMalloc` / `cudaFree` · `cudaHostAlloc` / `cudaFreeHost` · `cudaMallocManaged` · `cudaMallocAsync` / `cudaFreeAsync`
- **③ 拷贝与清零（4）**：`cudaMemcpy` / `cudaMemcpyAsync` · `cudaMemset` / `cudaMemsetAsync`
- **④ 流与并发（4）**：`cudaStreamCreate` / `cudaStreamDestroy` / `cudaStreamSynchronize` / `cudaStreamWaitEvent`
- **⑤ 计时 Event（5）**：`cudaEventCreate` / `cudaEventRecord` / `cudaEventSynchronize` / `cudaEventElapsedTime` / `cudaEventDestroy`
- **⑥ CUDA Graph（6）**：`cudaStreamBeginCapture` / `cudaStreamEndCapture` / `cudaGraphInstantiate` / `cudaGraphLaunch` / `cudaGraphDestroy` / `cudaGraphExecDestroy`
- **⑦ 进阶底层/属性（1）**：`cudaFuncSetAttribute`（调整 Shared Mem / L1 切分）
- **⑧ 进阶跨进程 IPC（3，多进程可选）**：`cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle` / `cudaIpcCloseMemHandle`
- **⑨ 进阶多卡 P2P & 外部信号量（5，多卡/异构可选）**：`cudaDeviceEnablePeerAccess` · `cudaMemcpyPeerAsync` · `cudaImportExternalSemaphore` · `cudaSignalExternalSemaphoresAsync` · `cudaWaitExternalSemaphoresAsync`

### Device 端：~10 个 Kernel 内置原语
- **同步与 Warp 通信（3）**：`__syncthreads()` · `__shfl_down_sync()` · `__shfl_xor_sync()`
- **原子操作（3）**：`atomicAdd()` · `atomicMin()` · `atomicCAS()`
- **高速数学（3）**：`rsqrtf()` · `fmaxf()` · `__expf()`
- **访存/修饰符**：`__shared__` · `__restrict__` · `__forceinline__`
