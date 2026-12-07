from dataclasses import dataclass
import torch


@dataclass
class CacheConfig:
    batch_size: int
    num_layers: int
    num_heads: int
    head_dim: int
    max_seq_len: int
    dtype: torch.dtype = torch.float16
    device: str = "cuda"


class PreallocatedKVCache:
    def __init__(self, cfg: CacheConfig) -> None:
        self.cfg = cfg
        self.seq_len = 0
        shape = (cfg.batch_size, cfg.num_heads, cfg.max_seq_len, cfg.head_dim)
        self.k_cache = [torch.empty(shape, dtype=cfg.dtype, device=cfg.device) for _ in range(cfg.num_layers)]
        self.v_cache = [torch.empty(shape, dtype=cfg.dtype, device=cfg.device) for _ in range(cfg.num_layers)]

    def reset(self) -> None:
        self.seq_len = 0

    def update(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor):
        if k_new.shape != v_new.shape:
            raise ValueError("k_new and v_new must have identical shapes")
        t_new = k_new.size(2)
        start = self.seq_len
        end = start + t_new
        if end > self.cfg.max_seq_len:
            raise RuntimeError(f"KV cache overflow: requested end={end} > max_seq_len={self.cfg.max_seq_len}")
        self.k_cache[layer_idx][:, :, start:end, :] = k_new
        self.v_cache[layer_idx][:, :, start:end, :] = v_new
        return self.k_cache[layer_idx][:, :, :end, :], self.v_cache[layer_idx][:, :, :end, :]

    def advance(self, num_tokens: int) -> None:
        next_len = self.seq_len + num_tokens
        if next_len > self.cfg.max_seq_len:
            raise RuntimeError("Cannot advance KV cache beyond max_seq_len")
        self.seq_len = next_len

    def memory_bytes(self) -> int:
        per_tensor = self.cfg.batch_size * self.cfg.num_heads * self.cfg.max_seq_len * self.cfg.head_dim * torch.tensor([], dtype=self.cfg.dtype).element_size()
        return per_tensor * self.cfg.num_layers * 2
