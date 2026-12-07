# 02 - Shared Memory Separable 2D Convolution

Custom CUDA C++ PyTorch extension (`cv_shared_ops`) implementing 2-pass separable 2D convolution (`horizontal` + `vertical`) using `__shared__` memory tiles with halo loading and clamp-to-edge boundary handling.

## Architecture

- **`csrc/separable_conv.cu`**: `16x16` output tile with halo elements loaded into shared memory (`+1` padding column/row to mitigate bank conflicts), synchronized via `__syncthreads()`.
- **`cv_opt/filters.py`**: Gaussian 1D kernel generator, `SharedSeparableConv2d` module, and `F.conv2d` reference comparison.
- **`cv_opt/benchmark.py`**: Numerical accuracy check and `cuda.Event` latency benchmark.

## Verification & Benchmark (WSL2 / CUDA)

- **Numerical Parity (`2x3x256x256`, `radius=2`, `fp32`)**: `max_abs_diff = 2.98e-07` against reference 2D convolution.
- **Latency (`4x3x512x512`, `radius=3`, `fp32`)**:
  - `cuda_shared_2pass`: `0.527 ms`
  - `pytorch_ref_2d`: `1.355 ms` (~2.57x speedup)

## Build & Run

```bash
TORCH_CUDA_ARCH_LIST="8.6" pip install --no-build-isolation -e .
python -m cv_opt.benchmark
```
