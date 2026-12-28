# 05 - 2D Gaussian Splatting

Fit an image with `N` soft, coloured, semi-transparent 2D Gaussians ("splats") by gradient descent. This is the core of 3D Gaussian Splatting without the camera: render the splats, compare with the target, backpropagate, update every splat.

![Training progress](assets/progress.png)

*1000 splats fitting a 128x128 test image: random start, step 50, 200, 500, 2000, and the target.*

## How it works

Each splat has 9 learnable numbers: position (2), scale along its two axes (2), rotation (1), RGB colour (3) and opacity (1). Raw values are squashed into valid ranges (`sigmoid` for position, colour and opacity, `exp` for scale).

For every pixel, splats are blended front to back:

- `alpha_i = opacity_i * exp(-0.5 * (u^2 + v^2))`, where `(u, v)` is the pixel's offset from the splat centre, rotated into the splat's axes and divided by its scales
- `T_i = (1 - alpha_0) * ... * (1 - alpha_{i-1})` is the light still passing through
- `pixel = sum_i alpha_i * T_i * colour_i`

This is the same alpha compositing a 3D Gaussian Splatting rasterizer performs per pixel, after projecting 3D Gaussians to the screen and sorting them by depth.

## Files

- **`splat2d/gaussians.py`**: `Gaussians2D` parameters and `render_torch`, a plain-PyTorch reference renderer that builds an `N x (H*W)` table of every splat against every pixel.
- **`splat2d/target.py`**: a generated test image (flat regions, sharp edges, thin lines, curves) and a photo loader (centre crop + resize).
- **`splat2d/train.py`**: Adam optimisation of the MSE loss with a step learning-rate decay; prints PSNR and saves `outputs/progress.png` and `outputs/result.png`.

## Results (PyTorch reference, RTX 4050 Laptop, WSL2)

| Image | Splats | Steps | PSNR | Time per step | Peak GPU memory |
| --- | --- | --- | --- | --- | --- |
| 96x96 | 500 | 500 | 28.7 dB | 19 ms | 327 MiB |
| 128x128 | 1000 | 2000 | 36.5 dB | 69–142 ms | 1095 MiB |

Memory and time grow with `N x H x W`, because the reference renderer evaluates every splat at every pixel. The 128x128 timing doubled between runs as the laptop GPU throttled thermally. This is the motivation for the next step: a tile-based CUDA renderer where each 16x16 pixel tile only processes the splats that overlap it.

## Run

```bash
source ~/projects/vlm-cuda-kv-cache/.venv/bin/activate
cd projects/05-gaussian-splat-2d
python -m splat2d.train                                      # ~10 s, safe default
python -m splat2d.train --image photo.jpg                    # fit your own photo
python -m splat2d.train --size 128 --num 1000 --iters 2000   # sharper; minutes, heats the GPU
```

## Next Steps

- CUDA forward kernel: per-splat bounding boxes, tile binning, one thread block per 16x16 tile with splats staged in shared memory.
- CUDA backward kernel and a `torch.autograd.Function`, then compare speed and memory with `render_torch`.
