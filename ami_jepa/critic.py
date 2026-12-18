"""Module 4: Differentiable Energy / Cost Critic.

Computes scalar energy ("discomfort") over imagined future latent states so
the System-2 planner can evaluate trajectories before acting:
  1. Goal Energy: cosine + learned distance to active subgoal latent target.
  2. Intrinsic Uncertainty / Curiosity (ExpJEPA-inspired): predicts expected
     world-model prediction error so the Configurator knows when to switch
     from System-1 reflex to System-2 deliberate planning (or explore).
  3. Safety / Constraint Barrier: learned scalar penalty for unsafe states/actions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EnergyCritic(nn.Module):
    """Differentiable Cost/Critic module scoring imagined (z, goal, action) states."""

    def __init__(self, embed_dim: int = 256, action_dim: int = 35) -> None:
        super().__init__()
        # Learned goal-progress energy head (low = close to subgoal)
        self.goal_net = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        # Intrinsic uncertainty / expected prediction error head
        self.uncertainty_net = nn.Sequential(
            nn.Linear(embed_dim + action_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        # Safety / constraint barrier head (0 = safe, >0 = unsafe)
        self.safety_net = nn.Sequential(
            nn.Linear(embed_dim + action_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def energy(
        self,
        z: torch.Tensor,
        z_goal: torch.Tensor,
        action: torch.Tensor | None = None,
        w_goal: float = 1.0,
        w_unc: float = 0.2,
        w_safe: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Compute scalar cost components for z [B, (H,) D] and z_goal [B, (H,) D]."""
        cos_dist = 1.0 - F.cosine_similarity(z.float(), z_goal.float(), dim=-1)
        learned_goal = F.softplus(self.goal_net(torch.cat([z.float(), z_goal.float()], dim=-1)).squeeze(-1))
        e_goal = 0.5 * cos_dist + 0.5 * learned_goal

        if action is not None:
            za = torch.cat([z.float(), action.float()], dim=-1)
            e_unc = F.softplus(self.uncertainty_net(za).squeeze(-1))
            e_safe = F.softplus(self.safety_net(za).squeeze(-1))
        else:
            e_unc = torch.zeros_like(e_goal)
            e_safe = torch.zeros_like(e_goal)

        total = w_goal * e_goal + w_unc * e_unc + w_safe * e_safe
        return {
            "total": total,
            "goal": e_goal,
            "uncertainty": e_unc,
            "safety": e_safe,
        }

    def train_losses(
        self,
        z: torch.Tensor,
        z_next: torch.Tensor,
        z_goal: torch.Tensor,
        action: torch.Tensor,
        actual_pred_error: torch.Tensor,
        unsafe_label: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Train Critic so goal energy decreases along expert steps and uncertainty matches true error."""
        e_now = self.energy(z, z_goal, action)
        e_next = self.energy(z_next, z_goal)

        # Monotonic progress loss: moving from z -> z_next should lower goal energy
        progress_loss = F.relu(e_next["goal"] - e_now["goal"] + 0.05).mean()
        # Terminal alignment: z_goal compared to itself should have ~0 goal energy
        zero_goal_loss = self.energy(z_goal, z_goal)["goal"].pow(2).mean()
        # Uncertainty calibration against actual world-model prediction MSE
        unc_loss = F.smooth_l1_loss(e_now["uncertainty"], actual_pred_error.detach())

        if unsafe_label is not None:
            safe_loss = F.smooth_l1_loss(e_now["safety"], unsafe_label.float())
        else:
            safe_loss = e_now["safety"].pow(2).mean() * 0.05

        total = progress_loss + zero_goal_loss + unc_loss + safe_loss
        return {
            "loss": total,
            "progress_loss": progress_loss.detach(),
            "unc_loss": unc_loss.detach(),
            "safe_loss": safe_loss.detach(),
        }
