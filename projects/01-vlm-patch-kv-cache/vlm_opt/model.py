import torch
import torch.nn as nn
import torch.nn.functional as F

from vlm_opt.kv_cache import CacheConfig, PreallocatedKVCache

try:
    import vlm_cuda_ops
    _HAS_CUDA_OPS = True
except ImportError:
    _HAS_CUDA_OPS = False


class PatchTokenizer(nn.Module):
    def __init__(self, patch_size=16, mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711), use_fused_cuda=True):
        super().__init__()
        self.patch_size = patch_size
        self.use_fused_cuda = use_fused_cuda and _HAS_CUDA_OPS
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def _reference_tokenize(self, x):
        b, c, h, w = x.shape
        p = self.patch_size
        mean = self.mean.view(1, c, 1, 1).to(dtype=x.dtype, device=x.device)
        std = self.std.view(1, c, 1, 1).to(dtype=x.dtype, device=x.device)
        x_norm = (x - mean) / std
        patches = x_norm.unfold(2, p, p).unfold(3, p, p)
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()
        return patches.view(b, -1, c * p * p)

    def forward(self, images):
        if self.use_fused_cuda and images.is_cuda and images.dtype == torch.float32:
            return vlm_cuda_ops.fused_patch_tokenize(images.to(dtype=torch.float32), self.mean.to(dtype=torch.float32), self.std.to(dtype=torch.float32), self.patch_size)
        return self._reference_tokenize(images)


class CachedCausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, layer_idx):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.layer_idx = layer_idx
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, kv_cache=None, is_causal=True):
        bsz, seq_len, _ = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        if kv_cache is not None:
            k_all, v_all = kv_cache.update(self.layer_idx, k, v)
        else:
            k_all, v_all = k, v
        attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=None, dropout_p=0.0, is_causal=(is_causal and seq_len > 1))
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(attn_out)


class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, mlp_ratio, layer_idx):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CachedCausalSelfAttention(d_model, num_heads, layer_idx)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = d_model * mlp_ratio
        self.mlp = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, d_model))

    def forward(self, x, kv_cache=None):
        x = x + self.attn(self.norm1(x), kv_cache=kv_cache, is_causal=True)
        x = x + self.mlp(self.norm2(x))
        return x


class MiniVLMInferenceEngine(nn.Module):
    def __init__(self, vocab_size=32000, d_model=512, num_heads=8, num_layers=4, patch_size=16, max_seq_len=1024, use_fused_cuda=True):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.patch_tokenizer = PatchTokenizer(patch_size=patch_size, use_fused_cuda=use_fused_cuda)
        self.vision_proj = nn.Linear(3 * patch_size * patch_size, d_model)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([DecoderBlock(d_model, num_heads, mlp_ratio=4, layer_idx=i) for i in range(num_layers)])
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def create_cache(self, batch_size, dtype, device):
        cfg = CacheConfig(batch_size=batch_size, num_layers=self.num_layers, num_heads=self.num_heads, head_dim=self.d_model // self.num_heads, max_seq_len=self.max_seq_len, dtype=dtype, device=device)
        return PreallocatedKVCache(cfg)

    @torch.inference_mode()
    def generate(self, images, prompt_ids, max_new_tokens=32, use_kv_cache=True):
        device, dtype = images.device, next(self.parameters()).dtype
        bsz = images.size(0)
        patches = self.patch_tokenizer(images.to(dtype=torch.float32))
        vis_embeds = self.vision_proj(patches.to(dtype=dtype))
        txt_embeds = self.tok_emb(prompt_ids)
        hidden = torch.cat([vis_embeds, txt_embeds], dim=1)
        prefill_len = hidden.size(1)
        pos_ids = torch.arange(0, prefill_len, device=device).unsqueeze(0).expand(bsz, -1)
        hidden = hidden + self.pos_emb(pos_ids)
        cache = self.create_cache(bsz, dtype, str(device)) if use_kv_cache else None
        for block in self.blocks:
            hidden = block(hidden, kv_cache=cache)
        if cache is not None:
            cache.advance(prefill_len)
        logits = self.lm_head(self.norm_f(hidden[:, -1:, :]))
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated = [next_token]
        cur_pos = prefill_len
        for _ in range(max_new_tokens - 1):
            if use_kv_cache and cache is not None:
                p_idx = torch.tensor([[cur_pos]], device=device).expand(bsz, -1)
                step_hidden = self.tok_emb(next_token) + self.pos_emb(p_idx)
                for block in self.blocks:
                    step_hidden = block(step_hidden, kv_cache=cache)
                cache.advance(1)
                step_logits = self.lm_head(self.norm_f(step_hidden))
            else:
                prompt_ids = torch.cat([prompt_ids, next_token], dim=1)
                full_seq = torch.cat([vis_embeds, self.tok_emb(prompt_ids)], dim=1)
                p_ids = torch.arange(0, full_seq.size(1), device=device).unsqueeze(0).expand(bsz, -1)
                h = full_seq + self.pos_emb(p_ids)
                for block in self.blocks:
                    h = block(h, kv_cache=None)
                step_logits = self.lm_head(self.norm_f(h[:, -1:, :]))
            next_token = torch.argmax(step_logits[:, -1, :], dim=-1, keepdim=True)
            generated.append(next_token)
            cur_pos += 1
        return torch.cat(generated, dim=1)
