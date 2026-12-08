import torch
import torch.nn as nn
import torch.nn.functional as F

from flow_opt.flow import LucasKanadeFlow


def warp_frame(frame: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    _, _, h, w = frame.shape
    base_y, base_x = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=frame.device, dtype=frame.dtype),
        torch.linspace(-1.0, 1.0, w, device=frame.device, dtype=frame.dtype),
        indexing="ij",
    )
    u = flow[:, 0] * (2.0 / max(w - 1, 1))
    v = flow[:, 1] * (2.0 / max(h - 1, 1))
    grid_x = base_x.unsqueeze(0) + u
    grid_y = base_y.unsqueeze(0) + v
    grid = torch.stack([grid_x, grid_y], dim=-1)
    return F.grid_sample(frame, grid, mode="bilinear", padding_mode="border", align_corners=True)


class PyramidLucasKanadeFlow(nn.Module):
    def __init__(self, levels: int = 3, win_radius: int = 3, eps: float = 1e-4, use_cuda: bool = True) -> None:
        super().__init__()
        if levels < 1 or levels > 5:
            raise ValueError("levels must be between 1 and 5")
        self.levels = levels
        self.lk = LucasKanadeFlow(win_radius=win_radius, eps=eps, use_cuda=use_cuda)

    def _build_pyramid(self, frame: torch.Tensor) -> list[torch.Tensor]:
        pyr = [frame]
        cur = frame
        for _ in range(1, self.levels):
            if cur.shape[-2] < 16 or cur.shape[-1] < 16:
                break
            cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
            pyr.append(cur)
        pyr.reverse()
        return pyr

    def forward(self, prev_frame: torch.Tensor, curr_frame: torch.Tensor) -> torch.Tensor:
        prev_pyr = self._build_pyramid(prev_frame)
        curr_pyr = self._build_pyramid(curr_frame)

        flow = None
        for idx, (p_lvl, c_lvl) in enumerate(zip(prev_pyr, curr_pyr)):
            h, w = p_lvl.shape[-2], p_lvl.shape[-1]
            if flow is None:
                flow = torch.zeros((p_lvl.shape[0], 2, h, w), device=p_lvl.device, dtype=p_lvl.dtype)
            else:
                flow = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False) * 2.0

            warped_curr = warp_frame(c_lvl, flow) if idx > 0 else c_lvl
            delta_flow = self.lk(p_lvl, warped_curr)
            flow = flow + delta_flow

        return flow
