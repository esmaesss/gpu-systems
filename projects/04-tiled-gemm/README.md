# 04 - Tiled GEMM: from naive to tensor cores

Custom CUDA C++ PyTorch extension (`gemm_ops`) for row-major matrix multiplication `C[M,N] = A[M,K] @ B[K,N]`, in four kernels.

## Kernels

- **`naive`**: one thread per output element, all reads from global memory.
- **`tiled`**: `32x32` shared-memory tiles of A and B, loaded cooperatively.
- **`regtile`**: `64x64` block tile, `16x16` threads, each accumulating a `4x4` output patch in registers.
- **`wmma`**: fp16 inputs, fp32 accumulate, `16x16x16` tensor-core fragments. No shared-memory staging yet. Requires M, N, K divisible by 16.

## Verification & Benchmark (RTX 4050 Laptop, WSL2)

Relative error vs an fp64 reference: `2.0e-7` to `5.0e-7` (fp32 kernels), `2.9e-4` (wmma). The fp32 kernels are also tested on sizes that are not multiples of the tile size.

Throughput at `2048x2048x2048`:

| Kernel | Time | TFLOPS |
| --- | --- | --- |
| naive | 26.75 ms | 0.64 |
| tiled | 18.37 ms | 0.94 |
| regtile | 4.82 ms | 3.57 |
| torch fp32 | 3.28 ms | 5.23 |
| wmma | 3.89 ms | 4.42 |
| torch fp16 | 0.98 ms | 17.50 |

## Build & Run

```bash
CC=gcc-9 CXX=g++-9 NVCC_PREPEND_FLAGS="-ccbin g++-9" TORCH_CUDA_ARCH_LIST="8.6+PTX" python3 setup.py build_ext --inplace
python3 -m gemm_opt.benchmark
```

## Next Steps

- Stage wmma operands through shared memory.
