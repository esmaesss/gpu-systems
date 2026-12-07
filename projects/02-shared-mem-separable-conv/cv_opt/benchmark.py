import torch
from cv_opt.filters import SharedSeparableConv2d


def verify_shared_conv(batch_size: int = 2, channels: int = 3, h: int = 256, w: int = 256, radius: int = 2) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    x = torch.rand(batch_size, channels, h, w, device="cuda", dtype=torch.float32)
    op_cuda = SharedSeparableConv2d(radius=radius, sigma=1.2, use_shared_cuda=True).cuda()
    op_ref = SharedSeparableConv2d(radius=radius, sigma=1.2, use_shared_cuda=False).cuda()
    out_cuda = op_cuda(x)
    out_ref = op_ref.reference_conv2d(x)
    diff = (out_cuda - out_ref).abs().max().item()
    print(f"[Shared Conv Check] shape={tuple(out_cuda.shape)} radius={radius} max_abs_diff={diff:.2e}")


def benchmark_conv(batch_size: int = 4, channels: int = 3, h: int = 512, w: int = 512, radius: int = 3, warmup: int = 10, iters: int = 50) -> None:
    device = "cuda"
    x = torch.rand(batch_size, channels, h, w, device=device, dtype=torch.float32)
    op_cuda = SharedSeparableConv2d(radius=radius, sigma=1.4, use_shared_cuda=True).cuda()
    op_ref = SharedSeparableConv2d(radius=radius, sigma=1.4, use_shared_cuda=False).cuda()

    for name, fn in [("cuda_shared_2pass", op_cuda), ("pytorch_ref_2d", op_ref.reference_conv2d)]:
        for _ in range(warmup):
            _ = fn(x)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            _ = fn(x)
        e.record()
        torch.cuda.synchronize()
        print(f"[Conv | {name:16s}] avg_latency={s.elapsed_time(e)/iters:.3f} ms ({batch_size}x{channels}x{h}x{w}, r={radius})")


if __name__ == "__main__":
    verify_shared_conv()
    benchmark_conv()
