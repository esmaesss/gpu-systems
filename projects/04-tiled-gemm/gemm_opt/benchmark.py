import torch
import gemm_ops

FP32_VARIANTS = ["naive", "tiled", "regtile"]


def make_fns(A, B):
    """Return {name: function}. fp16 copies are made once, outside the timer."""
    Ah, Bh = A.half(), B.half()
    fns = {name: (lambda n=name: gemm_ops.gemm_fp32(A, B, n)) for name in FP32_VARIANTS}
    fns["torch_fp32"] = lambda: A @ B
    fns["wmma"] = lambda: gemm_ops.gemm_wmma(Ah, Bh)
    fns["wmma_tiled"] = lambda: gemm_ops.gemm_wmma_tiled(Ah, Bh)
    fns["torch_fp16"] = lambda: Ah @ Bh
    return fns


def verify():
    torch.manual_seed(0)
    # Odd sizes check the edge handling; 512 also checks the wmma path.
    for (M, K, N) in [(257, 129, 301), (1000, 777, 333), (512, 512, 512), (80, 48, 112)]:
        A = torch.randn(M, K, device="cuda")
        B = torch.randn(K, N, device="cuda")
        ref = A.double() @ B.double()
        fns = make_fns(A, B)
        names = FP32_VARIANTS + (["wmma", "wmma_tiled"] if M % 16 == 0 and N % 16 == 0 and K % 16 == 0 else [])
        for name in names:
            out = fns[name]().double()
            rel = ((out - ref).norm() / ref.norm()).item()
            ok = rel < (1e-2 if name.startswith("wmma") else 1e-5)
            print(f"[Check] {M}x{K} @ {K}x{N}  {name:8s} rel_err={rel:.2e}  {'OK' if ok else 'FAIL'}")


def bench(size=2048, warmup=5, iters=20):
    A = torch.randn(size, size, device="cuda")
    B = torch.randn(size, size, device="cuda")
    flops = 2.0 * size ** 3
    for name, fn in make_fns(A, B).items():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / iters
        print(f"[Bench {size}] {name:10s} {ms:8.3f} ms  {flops / ms / 1e9:7.2f} TFLOPS")


if __name__ == "__main__":
    verify()
    bench(1024)
    bench(2048)
