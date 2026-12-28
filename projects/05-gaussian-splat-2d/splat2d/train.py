"""Fit an image with 2D Gaussian splats by gradient descent.

python -m splat2d.train                       # generated test picture, ~10 s
python -m splat2d.train --image photo.jpg     # your own photo
python -m splat2d.train --size 128 --num 1000 --iters 2000   # longer, sharper (minutes; heats the GPU)
"""
import argparse
import math
import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from splat2d.gaussians import Gaussians2D, render_torch
from splat2d.target import load_image, make_test_image


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Peak signal-to-noise ratio in dB. Higher is better; 30+ looks very close."""
    mse = torch.mean((a - b) ** 2).item()
    return 10 * math.log10(1.0 / max(mse, 1e-10))


def to_pil(img: torch.Tensor, scale: int = 1) -> Image.Image:
    arr = (img.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    pil = Image.fromarray(arr)
    return pil.resize((pil.width * scale, pil.height * scale), Image.NEAREST) if scale > 1 else pil


def save_strip(frames, path: str) -> None:
    """Save labelled snapshots side by side: [(label, image), ...]."""
    w, h = frames[0][1].size
    strip = Image.new("RGB", (w * len(frames), h + 22), "white")
    d = ImageDraw.Draw(strip)
    for i, (label, im) in enumerate(frames):
        strip.paste(im, (i * w, 22))
        d.text((i * w + 6, 5), label, fill="black")
    strip.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="photo to fit (default: generated test picture)")
    ap.add_argument("--size", type=int, default=96, help="image is resized to size x size")
    ap.add_argument("--num", type=int, default=500, help="number of Gaussian splats")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    torch.manual_seed(0)
    dev = "cuda"
    target = (load_image(args.image, args.size) if args.image else make_test_image(args.size)).to(dev)
    H, W, _ = target.shape
    model = Gaussians2D(args.num, H, W).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Big steps first, then smaller ones to settle: lr x0.3 at 60% and again at 85%.
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=[int(0.6 * args.iters), int(0.85 * args.iters)], gamma=0.3)

    os.makedirs(args.out, exist_ok=True)
    snap_at = {0, 50, 200, 500, args.iters}
    scale = max(1, 256 // args.size)          # enlarge small images in the saved strip
    frames = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()

    for it in range(args.iters + 1):
        img = render_torch(*model.params(), H, W)
        loss = torch.mean((img - target) ** 2)            # how different from the target
        if it in snap_at:
            frames.append((f"step {it}", to_pil(img, scale)))
        if it % 250 == 0 or it == args.iters:
            print(f"step {it:5d}  loss {loss.item():.5f}  PSNR {psnr(img, target):5.2f} dB")
        if it == args.iters:
            break
        opt.zero_grad()
        loss.backward()                                   # how should each number change?
        opt.step()                                        # change it a little
        sched.step()

    torch.cuda.synchronize()
    secs = time.time() - t0
    frames.append(("target", to_pil(target, scale)))
    save_strip(frames, os.path.join(args.out, "progress.png"))
    to_pil(img).save(os.path.join(args.out, "result.png"))
    print(f"\n{args.num} splats, {H}x{W} image, {args.iters} steps")
    print(f"time {secs:.1f} s ({1000 * secs / args.iters:.1f} ms/step)   "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
    print(f"saved {args.out}/progress.png and {args.out}/result.png")


if __name__ == "__main__":
    main()
