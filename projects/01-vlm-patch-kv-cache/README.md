# 01 - Fused CUDA Patch Tokenizer & Preallocated KV-Cache

Custom CUDA C++ PyTorch extension (`vlm_cuda_ops`) that fuses image patch extraction and channel-wise normalization (`[B, C, H, W] -> [B, N, C*P*P]`), paired with a contiguous preallocated KV-cache autoregressive decode loop.

## Architecture

- **`csrc/patch_tokenizer.cu`**: Thread-per-element CUDA kernel mapping output patch coordinates `(b, patch_idx, patch_feat_idx)` back to `(b, c, y, x)` and applying `(val - mean[c]) * inv_std[c]` in a single pass.
- **`vlm_opt/kv_cache.py`**: Preallocated `[B, H, max_seq_len, D]` key/value buffers avoiding per-step tensor concatenation.
- **`vlm_opt/model.py`**: Minimal Vision-Language causal decoder comparing uncached recomputation against cached incremental decoding.

## Verification & Benchmark (WSL2 / CUDA)

- **Numerical Parity (`224x224`, `patch_size=16`, `fp32`)**: `shape=(2, 196, 768)`, `max_abs_diff = 2.38e-07` against `Tensor.unfold` reference.
- **Autoregressive Decode (`64` new tokens, `fp16`)**:
  - `kv_cache=False`: `105.71 ms`
  - `kv_cache=True`: `100.71 ms`

## Build & Run

```bash
pip install --no-build-isolation -e .
python -m vlm_opt.benchmark
```
