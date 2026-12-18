"""Module 3 (Scalable V2): Causal Transformer Working Memory + Vectorized Episodic Bank.

Upgrades from V1:
  1. CausalWorkingMemory: Replaces sequential GRU with a Causal Transformer using
     PyTorch's native `scaled_dot_product_attention` (auto-dispatches to
     FlashAttention on A100/H100/H200) for fully parallel sequence training +
     sliding context buffer for fast online step inference.
  2. EpisodicMemoryBank: Fully vectorized ring-buffer writes (zero Python loops)
     and chunked top-k cosine attention retrieval.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalMemoryBlock(nn.Module):
    """Pre-LN Causal Transformer block with PyTorch SDPA (FlashAttention-ready)."""

    def __init__(self, dim: int = 256, heads: int = 4, mlp_ratio: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.dropout = dropout
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        attn = attn.transpose(1, 2).reshape(b, t, d)
        x = x + self.proj(attn)
        x = x + self.mlp(self.norm2(x))
        return x


class WorkingMemory(nn.Module):
    """Parallelizable Causal Transformer working memory with sliding online context."""

    def __init__(
        self,
        embed_dim: int = 256,
        action_dim: int = 35,
        num_layers: int = 2,
        heads: int = 4,
        max_window: int = 6,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.max_window = max_window
        self.in_proj = nn.Sequential(
            nn.Linear(embed_dim + action_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, max_window, embed_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [CausalMemoryBlock(dim=embed_dim, heads=heads) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(embed_dim)
        # V5 Exact Long-Horizon Memory residual (100% train == eval identical!)
        # Input: [z_start (D), z_t - z_start (D)]
        self.episode_mem_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        nn.init.zeros_(self.episode_mem_proj[-1].weight)
        nn.init.zeros_(self.episode_mem_proj[-1].bias)

    def forward(
        self,
        z_seq: torch.Tensor,
        prev_act_seq: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        ep_ctx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """z_seq: [B, T, D], prev_act_seq: [B, T, A], h_prev: cached token window [B, W, D] or None,
        ep_ctx: optional exact full-episode context [B, T, 2*D] = [z_start, z_t - z_start].

        Returns:
          mem_seq: [B, T, D] aligned with z_seq
          h_next:  updated sliding token window [B, <=max_window, D] for next online step
        """
        tokens = self.in_proj(torch.cat([z_seq.float(), prev_act_seq.float()], dim=-1))
        t_new = tokens.shape[1]

        if h_prev is not None:
            full = torch.cat([h_prev.to(tokens.dtype), tokens], dim=1)
        else:
            full = tokens

        if full.shape[1] > self.max_window:
            full = full[:, -self.max_window :]

        x = full + self.pos_emb[:, : full.shape[1]]
        for blk in self.blocks:
            x = blk(x)
        x = self.out_norm(x)
        out = x[:, -t_new:]
        if ep_ctx is not None:
            out = out + self.episode_mem_proj(ep_ctx.float())
        return out, full.detach()


class EpisodicMemoryBank(nn.Module):
    """Vectorized key-value latent memory bank (zero Python loops, DDP-safe)."""

    def __init__(
        self,
        key_dim: int = 256,
        val_dim: int = 256,
        capacity: int = 4096,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.capacity = capacity
        self.temperature = temperature
        self.register_buffer("keys", torch.zeros(capacity, key_dim))
        self.register_buffer("values", torch.zeros(capacity, val_dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def write(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Vectorized batch ring-buffer write for [N, D] keys and values."""
        k = F.normalize(keys.detach().float(), dim=-1)
        v = values.detach().float()
        n = k.shape[0]
        if n == 0:
            return
        if n >= self.capacity:
            self.keys.copy_(k[-self.capacity :])
            self.values.copy_(v[-self.capacity :])
            self.ptr.zero_()
            self.count.fill_(self.capacity)
            return

        start = int(self.ptr.item())
        idxs = (torch.arange(n, device=k.device) + start) % self.capacity
        self.keys[idxs] = k
        self.values[idxs] = v
        self.ptr.fill_((start + n) % self.capacity)
        self.count.fill_(min(self.capacity, int(self.count.item()) + n))

    def read(self, query: torch.Tensor, top_k: int = 8) -> torch.Tensor:
        """Top-k cosine-attention episodic recall for query [B, D] -> [B, val_dim]."""
        n_valid = int(self.count.item())
        if n_valid == 0:
            return torch.zeros(
                query.shape[0], self.values.shape[-1], device=query.device, dtype=query.dtype
            )
        q = F.normalize(query.float(), dim=-1)
        k = self.keys[:n_valid]
        v = self.values[:n_valid]
        sim = (q @ k.T) / self.temperature
        k_eff = min(top_k, n_valid)
        vals, idxs = torch.topk(sim, k=k_eff, dim=-1)
        weights = F.softmax(vals, dim=-1)
        retrieved = v[idxs]
        return torch.sum(weights.unsqueeze(-1) * retrieved, dim=1).to(query.dtype)
