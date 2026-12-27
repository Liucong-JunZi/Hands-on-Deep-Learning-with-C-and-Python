# 进阶 CUDA API 备忘（只看不背，用到再查）

这几类单卡 T4 平时用不到，专门从主线代码里挪出来，知道它们“干嘛用”就够了：

## 1. 流有序显存池（避免频繁 `cudaMalloc` 阻塞）
- `cudaMallocAsync(&ptr, bytes, stream)` / `cudaFreeAsync(ptr, stream)`
- `cudaMemsetAsync(ptr, 0, bytes, stream)`

## 2. 自动推荐 Block 与资源偏好
- `cudaOccupancyMaxPotentialBlockSize(&minGrid, &blockSize, kernel, 0, 0)`：自动算理论 Occupancy 最高的 `blockSize`。
- `cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared)`：调大 Shared Memory 比例。

## 3. 跨进程 IPC（多进程零拷贝共享同一块显存）
- `cudaIpcGetMemHandle(&handle, devPtr)`：本进程把显存打包成句柄。
- `cudaIpcOpenMemHandle(&remotePtr, handle, cudaIpcMemLazyEnablePeerAccess)`：另一进程直接映射。
- `cudaIpcCloseMemHandle(remotePtr)`：解除映射（不释放原进程显存）。

## 4. 多卡 P2P（绕过 CPU 内存直接卡对卡传输）
- `cudaDeviceEnablePeerAccess(peerDev, 0)`
- `cudaMemcpyPeerAsync(dst, dstDev, src, srcDev, bytes, stream)`

## 5. 外部信号量（与 Vulkan / 视频解码器等异构硬件同步）
- `cudaImportExternalSemaphore(&extSem, &desc)`
- `cudaWaitExternalSemaphoresAsync(&extSem, &params, 1, stream)`
- `cudaSignalExternalSemaphoresAsync(&extSem, &params, 1, stream)`
