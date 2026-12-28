"""Target images to fit: a generated test picture, or any photo on disk."""
import math

import numpy as np
import torch
from PIL import Image, ImageDraw


def make_test_image(size: int = 128) -> torch.Tensor:
    """Colourful shapes on a gradient: flat areas, sharp edges, thin lines and curves."""
    s = size
    yy, xx = np.mgrid[0:s, 0:s] / (s - 1)
    bg = np.stack([0.15 + 0.5 * xx, 0.25 + 0.4 * yy, 0.55 - 0.3 * xx], axis=-1)
    img = Image.fromarray((bg * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.ellipse([0.08 * s, 0.10 * s, 0.48 * s, 0.50 * s], fill=(240, 200, 40))       # sun
    d.rectangle([0.55 * s, 0.15 * s, 0.90 * s, 0.45 * s], fill=(30, 30, 60))       # dark box
    d.polygon([(0.10 * s, 0.92 * s), (0.45 * s, 0.55 * s), (0.80 * s, 0.92 * s)], fill=(220, 60, 70))  # red roof
    d.ellipse([0.62 * s, 0.58 * s, 0.92 * s, 0.88 * s], outline=(255, 255, 255), width=max(1, s // 64))  # thin ring
    for i in range(6):                                                              # stripes
        x = (0.57 + 0.05 * i) * s
        d.line([(x, 0.18 * s), (x, 0.42 * s)], fill=(90, 200, 255), width=max(1, s // 128))
    pts = [(0.05 * s + t * 0.9 * s, 0.52 * s + 0.04 * s * math.sin(t * 12)) for t in np.linspace(0, 1, 60)]
    d.line(pts, fill=(255, 255, 255), width=max(1, s // 100))                      # wavy line
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)             # [H, W, 3] in 0..1


def load_image(path: str, size: int) -> torch.Tensor:
    """Load a photo, crop the centre square, resize to size x size."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    m = min(w, h)
    img = img.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2)).resize((size, size), Image.LANCZOS)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
