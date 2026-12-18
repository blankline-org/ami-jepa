"""Module 2 & 3: JEPA Reasoning-Step World Model + Exact [z_start, z_t - z_start] Progress Memory."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sadl import SADLRegularizer


class ReasoningProjector(nn.Module):
    """Projects frozen/LoRA LLM hidden states [B, H] into normalized JEPA latent space [B, D]."""

    def __init__(self, hidden_dim: int, latent_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h.float())


class JEPAStepWorldModel(nn.Module):
    """Predicts the latent state z_{t+1} of the next math/science reasoning step.

    Incorporates:
      1. Exact [z_start, z_t - z_start] full-problem progress memory (100% train == eval identical,
         zero-initialized residual so it never corrupts initial step representations).
      2. Residual MLP predictor conditioned on (z_t, z_goal, progress_mem).
      3. SADL spectral anti-collapse regularization on both projected and predicted latents.
    """

    def __init__(self, latent_dim: int = 256, hidden_mult: int = 2) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        # Exact [z_start, z_t - z_start] full-problem progress memory (zero-init output)
        self.progress_mem = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        nn.init.zeros_(self.progress_mem[-1].weight)
        nn.init.zeros_(self.progress_mem[-1].bias)

        # Next-step JEPA latent predictor
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim * 3, latent_dim * hidden_mult),
            nn.LayerNorm(latent_dim * hidden_mult),
            nn.GELU(),
            nn.Linear(latent_dim * hidden_mult, latent_dim),
        )
        self.out_norm = nn.LayerNorm(latent_dim)
        self.sadl = SADLRegularizer(var_weight=1.0, cov_weight=0.04)

    def predict_next(
        self,
        z_t: torch.Tensor,
        z_start: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> torch.Tensor:
        """Predict z_{t+1} given current step z_t, problem start z_start, and goal anchor z_goal."""
        prog = self.progress_mem(torch.cat([z_start, z_t - z_start], dim=-1))
        z_ctx = z_t + prog
        delta = self.predictor(torch.cat([z_ctx, z_goal, z_t - z_start], dim=-1))
        return self.out_norm(z_t + delta)

    def compute_loss(
        self,
        z_seq: torch.Tensor,
        z_goal: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """z_seq: [B, T, D] sequence of reasoning step latents (t=0 is problem statement)."""
        b, t, d = z_seq.shape
        z_start = z_seq[:, :1].expand(b, t - 1, d)
        z_cur = z_seq[:, :-1]
        z_tgt = z_seq[:, 1:].detach()
        z_g = z_goal.unsqueeze(1).expand(b, t - 1, d)

        z_pred = self.predict_next(z_cur, z_start, z_g)
        mse = (z_pred - z_tgt).pow(2).mean(dim=-1)  # [B, T-1]
        cos = F.cosine_similarity(z_pred, z_tgt, dim=-1)  # [B, T-1]

        if valid_mask is not None:
            m = valid_mask[:, 1:].float()
            denom = m.sum().clamp_min(1.0)
            pred_loss = (mse * m).sum() / denom + 0.5 * ((1.0 - cos) * m).sum() / denom
            mean_cos = (cos * m).sum() / denom
        else:
            pred_loss = mse.mean() + 0.5 * (1.0 - cos).mean()
            mean_cos = cos.mean()

        sadl_out = self.sadl(z_seq.reshape(-1, d))
        total = pred_loss + 0.5 * sadl_out["loss"]
        return {
            "loss": total,
            "pred_loss": pred_loss.detach(),
            "sadl_loss": sadl_out["loss"].detach(),
            "step_cos": mean_cos.detach(),
            "z_pred": z_pred,
        }
