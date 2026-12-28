"""2D Gaussian splats and a plain-PyTorch renderer (the reference for the CUDA version)."""
import math

import torch
import torch.nn as nn


class Gaussians2D(nn.Module):
    """N soft, coloured, semi-transparent ellipses.

    Each splat has 9 learnable numbers, stored "raw" (any real value) and
    squashed into a valid range when used:
      position  (2) -> sigmoid -> 0..W, 0..H pixels
      scale     (2) -> exp     -> radius along its two axes, in pixels (> 0)
      rotation  (1) -> angle in radians (any value is fine)
      colour    (3) -> sigmoid -> RGB in 0..1
      opacity   (1) -> sigmoid -> 0..1
    """

    def __init__(self, num: int, height: int, width: int, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.height, self.width = height, width
        spacing = math.sqrt(height * width / num)          # average distance between splats
        self.pos_raw = nn.Parameter(torch.randn(num, 2, generator=g) * 1.5)
        self.log_scale = nn.Parameter(torch.full((num, 2), math.log(0.8 * spacing)))
        self.rotation = nn.Parameter(torch.rand(num, generator=g) * math.pi)
        self.color_raw = nn.Parameter(torch.randn(num, 3, generator=g) * 0.5)
        self.opacity_raw = nn.Parameter(torch.zeros(num))   # sigmoid(0) = 0.5

    def params(self):
        size = torch.tensor([self.width, self.height], device=self.pos_raw.device, dtype=torch.float32)
        return (
            torch.sigmoid(self.pos_raw) * size,
            torch.exp(self.log_scale),
            self.rotation,
            torch.sigmoid(self.color_raw),
            torch.sigmoid(self.opacity_raw),
        )


def render_torch(means, scales, rotations, colors, opacities, height: int, width: int,
                 background: float = 0.0) -> torch.Tensor:
    """Draw N splats into an [H, W, 3] image, front (index 0) to back.

    Builds an N x (H*W) table: every splat against every pixel. Simple and
    exact, but memory grows as N * H * W -- the reason for the CUDA version.
    """
    dev = means.device
    ys, xs = torch.meshgrid(torch.arange(height, device=dev, dtype=torch.float32) + 0.5,
                            torch.arange(width, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
    pix = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)           # [P, 2] pixel centres

    # 1. Offset of every pixel from every splat centre.            [N, P]
    dx = pix[None, :, 0] - means[:, None, 0]
    dy = pix[None, :, 1] - means[:, None, 1]
    # 2. Rotate the offset into the splat's own axes, divide by its radii.
    c, s = torch.cos(rotations)[:, None], torch.sin(rotations)[:, None]
    u = (c * dx + s * dy) / scales[:, 0:1]
    v = (-s * dx + c * dy) / scales[:, 1:2]
    # 3. Gaussian bell: 1 at the centre, fading to 0 away from it.
    alpha = (opacities[:, None] * torch.exp(-0.5 * (u * u + v * v))).clamp(max=0.99)
    # 4. Front-to-back blending. T = light still passing through
    #    after all splats in front: T_i = (1-a_0)(1-a_1)...(1-a_{i-1}).
    one_minus = 1.0 - alpha
    T = torch.cumprod(torch.cat([torch.ones_like(one_minus[:1]), one_minus[:-1]], dim=0), dim=0)
    weight = alpha * T                                                    # how much splat i shows
    rgb = weight.t() @ colors                                             # [P, 3]
    rgb = rgb + (T[-1] * one_minus[-1])[:, None] * background             # what shows through at the end
    return rgb.reshape(height, width, 3)
