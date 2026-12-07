# 03 - CUDA Windowed Lucas-Kanade Optical Flow

Custom CUDA C++ PyTorch extension (`cv_flow_ops`) implementing shared-memory tiled spatial/temporal derivatives (`Ix`, `Iy`, `It`) and windowed structure-tensor Lucas-Kanade optical flow (`[B, 1, H, W] -> [B, 2, H, W]`).

## Architecture

- **`csrc/optical_flow.cu`**: Shared-memory tiled derivative computation (`TILE_W=16, TILE_H=16`, clamp-to-edge halo) and structure-tensor aggregation (`Ixx`, `Iyy`, `Ixy`, `Ixt`, `Iyt`) solving regularized `2x2` normal equations for `(u, v)`.
- **`flow_opt/flow.py`**: `LucasKanadeFlow` module, `make_shifted_sequence` synthetic ground-truth generator, and PyTorch reference implementation.
- **`flow_opt/benchmark.py`**: Numerical parity (`ref_max_diff`), synthetic motion endpoint error (`gt_epe`), and `cuda.Event` latency/FPS benchmarks.

## Verification & Benchmark (WSL2 / CUDA)

- **Numerical Parity & Synthetic Motion (`1x1x256x256`, `r=3`, `dx=1.0, dy=-0.5`)**: `ref_max_diff = 0.00e+00`, `gt_epe = 1.1180 px`.
- **Throughput (`1x1x720x1280`, `r=3`, `fp32`)**:
  - `cuda_lk_shared`: `7.663 ms` (`130.5 FPS`)
  - `pytorch_ref`: `2.722 ms` (`367.3 FPS`)
  - *Systems note*: Separating horizontal/vertical structure-tensor passes via intermediate global buffers (`h_xx..h_yt`) increased global memory traffic compared to single-pass window accumulation (`4.901 ms`), motivating fused/single-pass shared-memory optimization in the next iteration.

## Build & Run

```bash
CC=gcc-9 CXX=g++-9 TORCH_CUDA_ARCH_LIST="8.6" pip install --no-build-isolation -e .
python -m flow_opt.benchmark
```
