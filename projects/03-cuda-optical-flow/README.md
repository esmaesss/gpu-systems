# 03 - CUDA Windowed Lucas-Kanade Optical Flow

Custom CUDA C++ PyTorch extension (`cv_flow_ops`) implementing shared-memory tiled spatial/temporal derivatives (`Ix`, `Iy`, `It`) and windowed structure-tensor Lucas-Kanade optical flow (`[B, 1, H, W] -> [B, 2, H, W]`), plus coarse-to-fine pyramid support (`PyramidLucasKanadeFlow`).

## Architecture

- **`csrc/optical_flow.cu`**: Shared-memory tiled derivative computation (`TILE_W=16, TILE_H=16`, clamp-to-edge halo) and structure-tensor aggregation (`Ixx`, `Iyy`, `Ixy`, `Ixt`, `Iyt`) solving regularized `2x2` normal equations for `(u, v)`.
- **`flow_opt/flow.py`**: `LucasKanadeFlow` module, `make_shifted_sequence` synthetic ground-truth generator, and PyTorch reference implementation.
- **`flow_opt/pyramid.py`**: Coarse-to-fine multi-scale optical flow with frame warping (`warp_frame`) for larger displacements.
- **`flow_opt/benchmark.py`**: Numerical parity (`ref_max_diff`), synthetic motion endpoint error (`gt_epe`), and `cuda.Event` latency/FPS benchmarks.

## Verification & Benchmark (WSL2 / CUDA)

- **Numerical Parity & Synthetic Motion (`1x1x256x256`, `r=3`, `dx=1.0, dy=-0.5`)**: `ref_max_diff = 2.07e-04` (from `--use_fast_math` and pixels right at the validity cutoff), `gt_epe = 0.1263 px`.
- **Pyramid (`3` levels, `360x640`, interior EPE)**: `(1, -0.5)`: `0.044 px`; `(4, -3)`: `0.143 px`; `(8, 5)`: `0.372 px` (single-level: `0.139` / `1.108` / `3.209 px`).
- **Throughput (`1x1x720x1280`, `r=3`, `fp32`, 3 runs)**:
  - `cuda_lk_shared`: `2.25–5.17 ms` (high run-to-run variance on WSL2 laptop GPU)
  - `pytorch_ref`: `2.27–2.48 ms`
  - No reliable speedup over the PyTorch reference yet; profiling is a TODO.

## Validity Criterion

Flow is solved only where the structure tensor is well conditioned: `det > eps * trace^2` (default `eps = 1e-3`). `det / trace^2` lies in `[0, 0.25]` and is independent of intensity scale, contrast and window size; small values indicate flat regions or single edges (aperture problem), where flow is set to `0`.

> Earlier versions used an absolute `det > 1e-4`. On `[0, 1]` images `det` is ~`1e-6`–`3e-5`, so every pixel was rejected and flow was identically zero (`gt_epe = 1.118 px` = full motion magnitude). The kernels also returned early per-thread before `__syncthreads()`, which broke shared-memory loading for sizes not divisible by 16.

## Build & Run

```bash
CC=gcc-9 CXX=g++-9 NVCC_PREPEND_FLAGS="-ccbin g++-9" TORCH_CUDA_ARCH_LIST="8.6+PTX" pip install --no-build-isolation -e .
python -m flow_opt.benchmark
```
