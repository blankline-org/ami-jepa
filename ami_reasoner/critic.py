"""Module 4: Differentiable Reasoning Energy Critic for System-2 Latent Verification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReasoningEnergyCritic(nn.Module):
    """Scores candidate math/science reasoning trajectories in continuous JEPA latent space.

    Lower energy = more logically consistent, valid reasoning trajectory toward a correct solution.
    Combines:
      1. Step Transition Energy: scores whether (z_t -> z_{t+1}) matches the JEPA world model
         AND is consistent with the original problem z_start.
      2. Terminal Solution Energy: scores whether the final reasoning state z_final solves z_start.
      3. Uncertainty Head: calibrated to actual JEPA step prediction error.
    """

    def __init__(self, latent_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.step_energy_net = nn.Sequential(
            nn.Linear(latent_dim * 4, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, latent_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim // 2, 1),
        )
        self.terminal_energy_net = nn.Sequential(
            nn.Linear(latent_dim * 3, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent_dim, 1),
        )
        self.uncertainty_net = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim // 2),
            nn.GELU(),
            nn.Linear(latent_dim // 2, 1),
        )

    def score_trajectory(
        self,
        z_seq: torch.Tensor,
        z_pred_next: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute scalar energy [B] for each reasoning trajectory z_seq: [B, T, D]."""
        b, t, d = z_seq.shape
        z_start = z_seq[:, :1].expand(b, t - 1, d)
        z_cur = z_seq[:, :-1]
        z_nxt = z_seq[:, 1:]
        err_vec = z_nxt - z_pred_next

        # 1. Stepwise transition energy
        step_in = torch.cat([z_cur, z_nxt, err_vec, z_nxt - z_start], dim=-1)
        step_e = F.softplus(self.step_energy_net(step_in).squeeze(-1))  # [B, T-1]
        wm_err = err_vec.pow(2).mean(dim=-1)  # [B, T-1]

        if valid_mask is not None:
            m = valid_mask[:, 1:].float()
            denom = m.sum(dim=-1).clamp_min(1.0)
            mean_step_e = (step_e * m).sum(dim=-1) / denom
            mean_wm_err = (wm_err * m).sum(dim=-1) / denom
            last_idx = valid_mask.long().sum(dim=-1).clamp(min=1) - 1
            z_final = z_seq[torch.arange(b, device=z_seq.device), last_idx]
        else:
            mean_step_e = step_e.mean(dim=-1)
            mean_wm_err = wm_err.mean(dim=-1)
            z_final = z_seq[:, -1]

        # 2. Terminal solution verification energy
        z0 = z_seq[:, 0]
        term_in = torch.cat([z0, z_final, z_final - z0], dim=-1)
        term_e = F.softplus(self.terminal_energy_net(term_in).squeeze(-1))  # [B]

        # 3. Calibrated uncertainty
        unc = F.softplus(self.uncertainty_net(torch.cat([z0, z_final], dim=-1)).squeeze(-1))

        total_energy = mean_step_e + term_e + 0.25 * mean_wm_err
        return {
            "total_energy": total_energy,
            "step_energy": mean_step_e,
            "terminal_energy": term_e,
            "wm_err": mean_wm_err,
            "uncertainty": unc,
        }

    def contrastive_loss(
        self,
        pos_scores: dict[str, torch.Tensor],
        neg_scores: dict[str, torch.Tensor],
        margin: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Margin + BCE energy contrast: E(correct) << E(wrong), plus uncertainty calibration."""
        e_pos = pos_scores["total_energy"]
        e_neg = neg_scores["total_energy"]

        # Margin ranking loss + logistic energy contrast + L2 energy anchor (prevents unbounded drift!)
        margin_loss = F.relu(margin + e_pos - e_neg).mean()
        bce_loss = F.softplus(e_pos - e_neg).mean()
        e_reg = 0.02 * (e_pos.pow(2) + e_neg.pow(2)).mean()
        unc_loss = F.mse_loss(pos_scores["uncertainty"], pos_scores["wm_err"].detach())

        total = margin_loss + bce_loss + e_reg + 0.25 * unc_loss
        with torch.no_grad():
            pair_acc = (e_pos < e_neg).float().mean()
        return {
            "loss": total,
            "pair_acc": pair_acc,
            "e_pos": e_pos.detach().mean(),
            "e_neg": e_neg.detach().mean(),
        }
