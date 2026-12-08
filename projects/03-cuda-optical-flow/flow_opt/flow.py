import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import cv_flow_ops
    _HAS_FLOW_OPS = True
except ImportError:
    _HAS_FLOW_OPS = False


def make_shifted_sequence(batch_size: int = 1, h: int = 256, w: int = 256, dx: float = 1.0, dy: float = -0.5, device: str = "cuda"):
    yy, xx = torch.meshgrid(
        torch.linspace(-4.0, 4.0, h, device=device, dtype=torch.float32),
        torch.linspace(-4.0, 4.0, w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    pattern = 0.5 + 0.35 * torch.sin(2.2 * xx + 1.4 * yy) * torch.cos(1.7 * xx - 2.1 * yy) + 0.15 * torch.exp(-0.25 * (xx * xx + yy * yy))
    prev_frame = pattern.unsqueeze(0).unsqueeze(0).repeat(batch_size, 1, 1, 1)

    norm_dx = 2.0 * dx / max(w - 1, 1)
    norm_dy = 2.0 * dy / max(h - 1, 1)
    grid_y, grid_x = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32) - norm_dy,
        torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32) - norm_dx,
        indexing="ij",
    )
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).repeat(batch_size, 1, 1, 1)
    curr_frame = F.grid_sample(prev_frame, grid, mode="bilinear", padding_mode="border", align_corners=True)
    gt_flow = torch.stack([
        torch.full((batch_size, h, w), dx, device=device, dtype=torch.float32),
        torch.full((batch_size, h, w), dy, device=device, dtype=torch.float32),
    ], dim=1)
    return prev_frame, curr_frame, gt_flow


class LucasKanadeFlow(nn.Module):
    def __init__(self, win_radius: int = 3, eps: float = 1e-3, use_cuda: bool = True) -> None:
        super().__init__()
        if win_radius < 1 or win_radius > 6:
            raise ValueError("win_radius must be between 1 and 6")
        self.win_radius = win_radius
        self.eps = eps
        self.use_cuda = use_cuda and _HAS_FLOW_OPS

    def reference_flow(self, prev_frame: torch.Tensor, curr_frame: torch.Tensor) -> torch.Tensor:
        b, _, h, w = prev_frame.shape
        p_pad = F.pad(prev_frame, (1, 1, 1, 1), mode="replicate")
        ix = 0.5 * (p_pad[:, :, 1:-1, 2:] - p_pad[:, :, 1:-1, :-2])
        iy = 0.5 * (p_pad[:, :, 2:, 1:-1] - p_pad[:, :, :-2, 1:-1])
        it = curr_frame - prev_frame

        ixx = ix * ix
        iyy = iy * iy
        ixy = ix * iy
        ixt = ix * it
        iyt = iy * it

        k_size = 2 * self.win_radius + 1
        box = torch.ones((1, 1, k_size, k_size), device=prev_frame.device, dtype=prev_frame.dtype)
        pad = self.win_radius

        s_xx = F.conv2d(F.pad(ixx, (pad, pad, pad, pad), mode="replicate"), box).squeeze(1)
        s_yy = F.conv2d(F.pad(iyy, (pad, pad, pad, pad), mode="replicate"), box).squeeze(1)
        s_xy = F.conv2d(F.pad(ixy, (pad, pad, pad, pad), mode="replicate"), box).squeeze(1)
        s_xt = F.conv2d(F.pad(ixt, (pad, pad, pad, pad), mode="replicate"), box).squeeze(1)
        s_yt = F.conv2d(F.pad(iyt, (pad, pad, pad, pad), mode="replicate"), box).squeeze(1)

        # eps is a relative threshold on det / trace^2 (in [0, 0.25]), so it is
        # independent of intensity scale; see vert_sum_and_solve_kernel.
        det = s_xx * s_yy - s_xy * s_xy
        tr = s_xx + s_yy
        valid = (tr > 1e-12) & (det > self.eps * tr * tr)
        safe_det = torch.where(valid, det, torch.ones_like(det))
        inv_det = torch.where(valid, 1.0 / safe_det, torch.zeros_like(det))
        u = inv_det * (-s_yy * s_xt + s_xy * s_yt)
        v = inv_det * (s_xy * s_xt - s_xx * s_yt)
        return torch.stack([u, v], dim=1)

    def forward(self, prev_frame: torch.Tensor, curr_frame: torch.Tensor) -> torch.Tensor:
        if self.use_cuda and prev_frame.is_cuda and curr_frame.is_cuda and prev_frame.dtype == torch.float32:
            return cv_flow_ops.lucas_kanade_flow(prev_frame, curr_frame, self.win_radius, float(self.eps))
        return self.reference_flow(prev_frame, curr_frame)
