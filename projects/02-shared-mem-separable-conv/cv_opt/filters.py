import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import cv_shared_ops
    _HAS_CV_OPS = True
except ImportError:
    _HAS_CV_OPS = False


def gaussian_kernel_1d(radius: int = 2, sigma: float = 1.0, device: str = "cuda", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    kernel = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    return kernel.to(dtype=dtype)


class SharedSeparableConv2d(nn.Module):
    def __init__(self, radius: int = 2, sigma: float = 1.0, use_shared_cuda: bool = True) -> None:
        super().__init__()
        if radius < 1 or radius > 8:
            raise ValueError("radius must be between 1 and 8")
        self.radius = radius
        self.sigma = sigma
        self.use_shared_cuda = use_shared_cuda and _HAS_CV_OPS
        self.register_buffer("kernel_1d", gaussian_kernel_1d(radius=radius, sigma=sigma, device="cpu", dtype=torch.float32))

    def reference_conv2d(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        k1d = self.kernel_1d.to(device=x.device, dtype=x.dtype)
        k2d = torch.outer(k1d, k1d).view(1, 1, 2 * self.radius + 1, 2 * self.radius + 1)
        weight = k2d.repeat(c, 1, 1, 1)
        padded = F.pad(x, (self.radius, self.radius, self.radius, self.radius), mode="replicate")
        return F.conv2d(padded, weight, groups=c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_shared_cuda and x.is_cuda and x.dtype == torch.float32:
            k1d = self.kernel_1d.to(device=x.device, dtype=torch.float32)
            return cv_shared_ops.separable_conv2d(x, k1d, self.radius)
        return self.reference_conv2d(x)
