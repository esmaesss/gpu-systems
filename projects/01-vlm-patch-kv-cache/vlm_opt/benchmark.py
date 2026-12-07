import torch
from vlm_opt.model import MiniVLMInferenceEngine, PatchTokenizer

def verify_patch_kernel(batch_size=2, h=224, w=224, patch_size=16):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    x = torch.rand(batch_size, 3, h, w, device="cuda", dtype=torch.float32)
    out_cuda = PatchTokenizer(patch_size=patch_size, use_fused_cuda=True).cuda()(x)
    out_ref = PatchTokenizer(patch_size=patch_size, use_fused_cuda=False).cuda()._reference_tokenize(x)
    print(f"[Patch Kernel Check] shape={tuple(out_cuda.shape)} max_abs_diff={(out_cuda - out_ref).abs().max().item():.2e}")

def benchmark_generation(batch_size=1, img_size=224, prompt_len=32, max_new_tokens=64, warmup=5, iters=20):
    device, dtype = "cuda", torch.float16
    model = MiniVLMInferenceEngine(d_model=512, num_heads=8, num_layers=4, patch_size=16, max_seq_len=1024, use_fused_cuda=True).to(device=device, dtype=dtype).eval()
    images = torch.rand(batch_size, 3, img_size, img_size, device=device, dtype=torch.float32)
    prompt_ids = torch.randint(0, 32000, (batch_size, prompt_len), device=device)
    for use_cache in (False, True):
        for _ in range(warmup):
            _ = model.generate(images, prompt_ids, max_new_tokens=max_new_tokens, use_kv_cache=use_cache)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            _ = model.generate(images, prompt_ids, max_new_tokens=max_new_tokens, use_kv_cache=use_cache)
        e.record()
        torch.cuda.synchronize()
        print(f"[Generate | kv_cache={str(use_cache):5s}] avg_latency={s.elapsed_time(e)/iters:.2f} ms for {max_new_tokens} tokens")

if __name__ == "__main__":
    verify_patch_kernel()
    benchmark_generation()
