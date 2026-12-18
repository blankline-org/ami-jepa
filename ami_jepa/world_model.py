"""Module 2: 2-Level Hierarchical JEPA World Model (H-JEPA).

Implements Yann LeCun's multi-timescale Hierarchical JEPA:
  - Level 1 (Fast Motor Dynamics): Official SADL/INTACT `ARPredictor` predicting
    short-horizon latent states z_{t+1} conditioned on motor actions a_t.
  - Level 2 (Slow Abstract Macro Dynamics): Strided macro-encoder & predictor
    forecasting abstract milestone states s^{(2)}_{t+K} conditioned on active
    subgoal intent g_t, with its own SADL anti-collapse regularizer so the
    higher hierarchy level never collapses.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _paths  # noqa: F401
from module import ARPredictor, Embedder  # type: ignore
from cka_losses import OfficialSADLRegularizer
from .perception import LayerNormProjector


class HierarchicalJEPAWorldModel(nn.Module):
    """2-Level H-JEPA: fast motor predictor (L1) + slow abstract subgoal predictor (L2)."""

    def __init__(
        self,
        embed_dim: int = 256,
        macro_dim: int = 128,
        action_dim: int = 35,
        history_size: int = 3,
        macro_stride: int = 4,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.macro_dim = macro_dim
        self.action_dim = action_dim
        self.history_size = history_size
        self.macro_stride = macro_stride

        # --- Level 1: Fast Motor World Model (official ARPredictor) ---
        self.action_encoder = Embedder(input_dim=action_dim, emb_dim=embed_dim)
        self.l1_predictor = ARPredictor(
            num_frames=history_size,
            depth=4,
            heads=8,
            mlp_dim=1024,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
            dim_head=32,
            dropout=0.05,
        )
        self.l1_proj = LayerNormProjector(embed_dim, hidden_dim=1024, output_dim=embed_dim)

        # --- Level 2: Slow Abstract World Model (Macro-JEPA) ---
        self.macro_encoder = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, macro_dim),
        )
        self.macro_projector = LayerNormProjector(macro_dim, hidden_dim=512, output_dim=macro_dim)
        self.macro_predictor = nn.Sequential(
            nn.Linear(macro_dim + embed_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, macro_dim),
        )
        self.macro_to_l1 = nn.Sequential(
            nn.Linear(macro_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, embed_dim),
        )
        self.macro_sadl = OfficialSADLRegularizer(sigreg_weight=0.015, sadl_weight=0.01)

    def encode_macro(self, z_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lift L1 latent sequence [B, T, D] -> L2 abstract (h_macro, s_macro) [B, T, M]."""
        h_m = self.macro_encoder(z_seq)
        s_m = self.macro_projector(h_m)
        return h_m, s_m

    def predict_l1(self, z_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        """Predict next L1 states z_{1..T-1} using causal sliding windows."""
        b, t, d = z_seq.shape
        act_emb = self.action_encoder(act_seq)
        prefix = min(self.history_size, t - 1)
        starts = list(range(t - prefix))
        contexts = torch.cat([z_seq[:, i : i + prefix] for i in starts], dim=0)
        actions = torch.cat([act_emb[:, i : i + prefix] for i in starts], dim=0)
        raw = self.l1_predictor(contexts, actions)
        proj = self.l1_proj(raw.reshape(-1, d)).reshape_as(raw)
        windows = proj.split(b, dim=0)
        return torch.cat([windows[0]] + [w[:, -1:] for w in windows[1:]], dim=1)

    def rollout_l1(self, z_start: torch.Tensor, action_plan: torch.Tensor) -> torch.Tensor:
        """Differentiable multi-step imagination rollout from z_start [B, D] and actions [B, H, A]."""
        b, horizon, _ = action_plan.shape
        z_hist = [z_start]
        a_hist = []
        preds = []
        for step in range(horizon):
            a_hist.append(action_plan[:, step : step + 1])
            ctx_z = torch.stack(z_hist[-self.history_size :], dim=1)  # [B, <=H, D]
            ctx_a = torch.cat(a_hist[-self.history_size :], dim=1)    # [B, <=H, A]
            a_emb = self.action_encoder(ctx_a)
            raw = self.l1_predictor(ctx_z, a_emb)[:, -1]
            z_next = self.l1_proj(raw)
            preds.append(z_next)
            z_hist.append(z_next)
        return torch.stack(preds, dim=1)  # [B, H, D]

    def predict_l2(self, s_macro: torch.Tensor, subgoal_intent: torch.Tensor) -> torch.Tensor:
        """Predict abstract state K steps ahead from s_macro [B, M] and subgoal intent [B, D]."""
        return self.macro_projector(self.macro_predictor(torch.cat([s_macro, subgoal_intent], dim=-1)))

    def plan_l2_waypoint(
        self,
        z_start: torch.Tensor,
        z_goal: torch.Tensor,
        init_intent: torch.Tensor,
        opt_steps: int = 4,
        lr: float = 0.1,
    ) -> torch.Tensor:
        """Optimize a Level-2 macro intent so predicted macro state approaches z_goal,
        then decode that macro state into an intermediate Level-1 waypoint z_waypoint."""
        _, s_start = self.encode_macro(z_start.detach())
        intent = init_intent.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            for _ in range(opt_steps):
                s_next = self.predict_l2(s_start, intent)
                z_wp = self.macro_to_l1(s_next)
                cost = (1.0 - F.cosine_similarity(z_wp, z_goal.detach(), dim=-1)).mean()
                (grad,) = torch.autograd.grad(cost, intent)
                intent = (intent.detach() - lr * grad.clamp(-2.0, 2.0)).requires_grad_(True)
        with torch.no_grad():
            s_final = self.predict_l2(s_start, intent.detach())
            return self.macro_to_l1(s_final)

    def compute_losses(
        self,
        z_seq: torch.Tensor,
        act_seq: torch.Tensor,
        subgoal_intent: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Joint Level-1 motor dynamics + Level-2 macro dynamics + Level-2 SADL loss."""
        # Level 1 prediction MSE
        z_pred = self.predict_l1(z_seq, act_seq)
        l1_loss = F.mse_loss(z_pred, z_seq[:, 1:].detach())

        # Level 2 macro prediction + SADL anti-collapse
        h_m, s_m = self.encode_macro(z_seq.detach())
        stride = min(self.macro_stride, z_seq.shape[1] - 1)
        s_pred = self.predict_l2(s_m[:, 0], subgoal_intent)
        l2_loss = F.mse_loss(s_pred, s_m[:, stride].detach())
        l2_sadl = self.macro_sadl(h_m, s_m)["loss"]

        # Decode macro target back to L1 latent hint
        z_macro_hint = self.macro_to_l1(s_pred)
        hint_loss = F.mse_loss(z_macro_hint, z_seq[:, stride].detach())

        total = l1_loss + l2_loss + l2_sadl + 0.25 * hint_loss
        return {
            "loss": total,
            "l1_loss": l1_loss.detach(),
            "l2_loss": l2_loss.detach(),
            "l2_sadl": l2_sadl.detach(),
            "hint_loss": hint_loss.detach(),
        }
