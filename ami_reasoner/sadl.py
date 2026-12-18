"""Self-contained SADL Spectral Anti-Collapse Regularizer & Effective Rank metric."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def effective_rank(z: torch.Tensor, eps: float = 1e-8) -> float:
    """Compute Roy-Vetterli spectral effective rank of [N, D] latent embeddings."""
    x = z.detach().float()
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if x.shape[0] < 2:
        return 1.0
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    p = s / (s.sum() + eps)
    ent = -(p * torch.log(p + eps)).sum()
    return float(torch.exp(ent).item())


class SADLRegularizer(nn.Module):
    """VICReg / SADL-inspired variance + covariance + uniformity anti-collapse loss.

    Prevents continuous latent reasoning thoughts z_0..z_K from collapsing onto a
    degenerate subspace during multi-step JEPA training.
    """

    def __init__(self, var_weight: float = 1.0, cov_weight: float = 0.04, target_std: float = 1.0) -> None:
        super().__init__()
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.target_std = target_std

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        x = z.float()
        if x.ndim > 2:
            x = x.reshape(-1, x.shape[-1])
        n, d = x.shape
        if n < 2:
            zero = x.new_zeros(())
            return {"loss": zero, "var_loss": zero, "cov_loss": zero}

        x_centered = x - x.mean(dim=0, keepdim=True)
        std = torch.sqrt(x_centered.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(self.target_std - std).mean()

        cov = (x_centered.T @ x_centered) / max(1, n - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.pow(2).sum() / d

        total = self.var_weight * var_loss + self.cov_weight * cov_loss
        return {"loss": total, "var_loss": var_loss.detach(), "cov_loss": cov_loss.detach()}
