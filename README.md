# gpu-systems

Standalone low-level GPU and Computer Vision systems modules written in CUDA C++, PyTorch C++ extensions, and Python.

## Modules

| # | Module | Focus | Status |
| --- | --- | --- | --- |
| 01 | [01-vlm-patch-kv-cache](projects/01-vlm-patch-kv-cache/) | Fused CUDA patch extraction & preallocated KV-cache for VLM inference | Benchmark v1 complete |
| 02 | [02-shared-mem-separable-conv](projects/02-shared-mem-separable-conv/) | Shared memory tiled separable 2D convolution (`cv_shared_ops`) | Benchmark v1 complete |
| 03 | [03-cuda-optical-flow](projects/03-cuda-optical-flow/) | Shared-memory Lucas-Kanade optical flow & pyramid (`cv_flow_ops`) | Benchmark v1 complete |
| 04 | [04-tiled-gemm](projects/04-tiled-gemm/) | Naive, shared-memory, register-tiled and tensor-core matrix multiplication (`gemm_ops`) | Benchmark v1 complete |
| 05 | [05-gaussian-splat-2d](projects/05-gaussian-splat-2d/) | 2D Gaussian splatting: fit an image with learnable splats (PyTorch reference renderer) | PyTorch v1 complete |
