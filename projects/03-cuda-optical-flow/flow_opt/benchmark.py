import torch
from flow_opt.flow import LucasKanadeFlow, make_shifted_sequence


def verify_flow(h: int = 256, w: int = 256, win_radius: int = 3, dx: float = 1.0, dy: float = -0.5) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    prev_f, curr_f, gt_flow = make_shifted_sequence(batch_size=1, h=h, w=w, dx=dx, dy=dy, device="cuda")
    lk_cuda = LucasKanadeFlow(win_radius=win_radius, use_cuda=True).cuda()
    lk_ref = LucasKanadeFlow(win_radius=win_radius, use_cuda=False).cuda()

    pred_cuda = lk_cuda(prev_f, curr_f)
    pred_ref = lk_ref.reference_flow(prev_f, curr_f)

    max_diff = (pred_cuda - pred_ref).abs().max().item()
    epe_cuda = torch.linalg.norm(pred_cuda - gt_flow, dim=1).mean().item()
    print(f"[Flow Check] shape={tuple(pred_cuda.shape)} ref_max_diff={max_diff:.2e} gt_epe={epe_cuda:.4f} px")


def benchmark_flow(batch_size: int = 1, h: int = 720, w: int = 1280, win_radius: int = 3, warmup: int = 10, iters: int = 50) -> None:
    device = "cuda"
    prev_f, curr_f, _ = make_shifted_sequence(batch_size=batch_size, h=h, w=w, dx=1.2, dy=-0.8, device=device)
    lk_cuda = LucasKanadeFlow(win_radius=win_radius, use_cuda=True).cuda()
    lk_ref = LucasKanadeFlow(win_radius=win_radius, use_cuda=False).cuda()

    for name, fn in [("cuda_lk_shared", lk_cuda), ("pytorch_ref", lk_ref.reference_flow)]:
        for _ in range(warmup):
            _ = fn(prev_f, curr_f)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            _ = fn(prev_f, curr_f)
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / iters
        fps = 1000.0 / ms
        print(f"[Flow | {name:14s}] avg_latency={ms:.3f} ms ({fps:.1f} FPS) @ {batch_size}x1x{h}x{w}, r={win_radius}")


if __name__ == "__main__":
    verify_flow()
    benchmark_flow()
