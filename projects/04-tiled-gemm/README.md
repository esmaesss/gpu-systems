# 04 - Tiled GEMM: from naive to tensor cores

Custom CUDA C++ PyTorch extension (`gemm_ops`) for row-major matrix multiplication `C[M,N] = A[M,K] @ B[K,N]`, in five kernels.

## Kernels

- **`naive`**: one thread per output element, all reads from global memory.
- **`tiled`**: `32x32` shared-memory tiles of A and B, loaded cooperatively.
- **`regtile`**: `64x64` block tile, `16x16` threads, each accumulating a `4x4` output patch in registers.
- **`wmma`**: fp16 inputs, fp32 accumulate, `16x16x16` tensor-core fragments read directly from global memory.
- **`wmma_tiled`**: same tensor-core math, with operands staged in shared memory. A block of 16 warps computes a `64x64` tile, stepping 32 along K, and each thread copies 4 fp16 values at once.

Both wmma kernels require M, N, K divisible by 16.

## Verification & Benchmark (RTX 4050 Laptop, WSL2)

Relative error vs an fp64 reference: `1.3e-7` to `5.0e-7` (fp32 kernels), `2.9e-4` (wmma kernels). Tests include sizes that are not multiples of the block tile size.

Throughput at `2048x2048x2048` (all rows from the same run):

| Kernel | Time | TFLOPS |
| --- | --- | --- |
| naive | 32.27 ms | 0.53 |
| tiled | 20.77 ms | 0.83 |
| regtile | 5.84 ms | 2.94 |
| torch fp32 | 4.11 ms | 4.18 |
| wmma | 4.81 ms | 3.57 |
| wmma_tiled | 3.05 ms | 5.64 |
| torch fp16 | 0.94 ms | 18.30 |

Shared-memory staging makes the tensor-core kernel about 1.6x faster. Timings vary between runs on a laptop GPU.

## Build & Run

```bash
source ~/projects/vlm-cuda-kv-cache/.venv/bin/activate
CC=gcc-9 CXX=g++-9 NVCC_PREPEND_FLAGS="-ccbin g++-9" TORCH_CUDA_ARCH_LIST="8.6+PTX" python3 setup.py build_ext --inplace
python3 -m gemm_opt.benchmark
```
