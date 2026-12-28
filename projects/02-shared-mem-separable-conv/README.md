# 02 - Shared Memory Separable 2D Convolution

Custom CUDA C++ PyTorch extension (`cv_shared_ops`) implementing 2-pass separable 2D convolution (`horizontal` + `vertical`) using `__shared__` memory tiles with halo loading and clamp-to-edge boundary handling.

## Architecture

- **`csrc/separable_conv.cu`**: `16x16` output tile with halo elements loaded into shared memory (`+1` padding column/row to mitigate bank conflicts), synchronized via `__syncthreads()`.
- **`cv_opt/filters.py`**: Gaussian 1D kernel generator, `SharedSeparableConv2d` module, and `F.conv2d` reference comparison.
- **`cv_opt/benchmark.py`**: Numerical accuracy check and `cuda.Event` latency benchmark.

## Verification & Benchmark (WSL2 / CUDA)

- **Numerical Parity (`2x3xHxW`, `radius=2`, `fp32`)**: `max_abs_diff <= 2.4e-07` against reference 2D convolution for `256x256`, `250x250`, `100x37` and `45x80` (the last three leave partial `16x16` tiles at the image edge).
- **Latency (`4x3x512x512`, `radius=3`, `fp32`, 3 runs)**:
  - `cuda_shared_2pass`: `0.44–0.48 ms`
  - `pytorch_ref_2d`: `1.10–1.29 ms` (~2.3–2.7x speedup)

> Earlier versions returned per-thread before `__syncthreads()` when a thread's output pixel was outside the image. Those threads skipped loading their share of the shared-memory tile, so sizes not divisible by 16 gave wrong results (`max_abs_diff = 0.76` at `250x250`). Only the block-uniform exit remains; the bounds check moved to the final write.

## Build & Run

```bash
source ~/projects/vlm-cuda-kv-cache/.venv/bin/activate
CC=gcc-9 CXX=g++-9 NVCC_PREPEND_FLAGS="-ccbin g++-9" TORCH_CUDA_ARCH_LIST="8.6+PTX" python setup.py build_ext --inplace
python -m cv_opt.benchmark
```
