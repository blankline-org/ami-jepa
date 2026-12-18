"""Module 5: Dual-Mode Actor (System-1 INTACT Reflex + System-2 Gradient Planner).

Implements Yann LeCun's two-mode Actor:
  - System 1 (Fast Reflex): Official INTACT 4-slot `IntentActionActor` fused with
    Working Memory + Episodic Recall + TangentBundleMorphism (<2 ms on GPU).
  - System 2 (Deliberate Imagination): Differentiable gradient-based planning
    through the H-JEPA World Model + Energy Critic, refining the System-1 proposal
    before executing in the real environment when uncertainty/cost is high.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _paths  # noqa: F401
from module import IntentActionActor  # type: ignore
from .world_model import HierarchicalJEPAWorldModel
from .critic import EnergyCritic


class TangentBundleMorphism(nn.Module):
    """Self-contained Tangent-Bundle language-to-displacement morphism (MIT, from open_solved_jepa).

    Orthogonally decomposes frozen SigLIP e(u) into object/spatial locus e_locus(u)
    and odd-symmetric polarity/tempo fiber v_dir(u), mapping (sg(z_t), u) -> m_hat.
    """

    def __init__(
        self,
        siglip_dim: int = 768,
        latent_dim: int = 256,
        fiber_rank: int = 16,
        w_lex: torch.Tensor | None = None,
        u_act: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.siglip_dim = siglip_dim
        self.latent_dim = latent_dim
        self.fiber_rank = fiber_rank

        if w_lex is None:
            w_lex = torch.zeros(siglip_dim, 7)
        if u_act is None:
            u_act = torch.zeros(siglip_dim, 7)
        self.register_buffer("w_lex", w_lex.float())
        self.register_buffer("u_act", u_act.float())

        self.fiber_linear = nn.Linear(6, fiber_rank, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.fiber_linear.weight)

        self.tempo_beta = nn.Parameter(torch.tensor(0.5))
        self.locus_proj = nn.Sequential(
            nn.Linear(siglip_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.jacobian_net = nn.Sequential(
            nn.Linear(latent_dim + 256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim * fiber_rank),
        )

    def decompose_siglip(
        self, e_siglip: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = F.normalize(e_siglip.float(), dim=-1)
        c_lex = e @ self.w_lex
        c_dir = c_lex[:, :6]
        c_tempo = c_lex[:, 6]
        proj_a = e @ self.u_act
        e_locus = F.normalize(e - proj_a @ self.u_act.T, dim=-1)
        sparse_dir = c_dir * c_dir.abs().square()
        sparse_dir = F.normalize(sparse_dir, dim=-1, eps=1e-6)
        v_dir = F.normalize(self.fiber_linear(sparse_dir), dim=-1, eps=1e-6)
        beta = self.tempo_beta.clamp(0.05, 2.0)
        gamma = torch.exp(beta * torch.tanh(2.5 * c_tempo)).unsqueeze(-1)
        return e_locus, v_dir, gamma

    def forward(
        self,
        z_t: torch.Tensor,
        e_siglip: torch.Tensor,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_in = z_t.detach().float() if detach_state else z_t.float()
        e_locus, v_dir, gamma = self.decompose_siglip(e_siglip)
        v_scaled = gamma * v_dir
        base_cond = torch.cat([z_in, self.locus_proj(e_locus)], dim=-1)
        jac = self.jacobian_net(base_cond).view(-1, self.latent_dim, self.fiber_rank)
        m_hat = torch.bmm(jac, v_scaled.unsqueeze(-1)).squeeze(-1)
        return m_hat, v_scaled


class DualModeActor(nn.Module):
    """System-1 INTACT reflex actor + System-2 differentiable latent-space planner."""

    def __init__(
        self,
        embed_dim: int = 256,
        action_dim: int = 35,
        siglip_dim: int = 768,
        fiber_rank: int = 16,
        w_lex: torch.Tensor | None = None,
        u_act: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dim = action_dim

        # Fuse current latent z_t + working memory + episodic recall into context state
        self.state_mem_fuse = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        # Tangent-bundle language-to-displacement mapper (from open_solved_jepa)
        # If calibrated SigLIP subspaces (w_lex, u_act) aren't provided, initialize
        # orthonormal bases so the fiber map is active (non-zero) instead of dead zeros.
        if w_lex is None:
            g = torch.Generator().manual_seed(7)
            q, _ = torch.linalg.qr(torch.randn(siglip_dim, 7, generator=g))
            w_lex = q
        if u_act is None:
            u_act = w_lex.clone()
        self.tangent_head = TangentBundleMorphism(
            siglip_dim=siglip_dim,
            latent_dim=embed_dim,
            fiber_rank=fiber_rank,
            w_lex=w_lex,
            u_act=u_act,
        )
        # Official INTACT 4-slot fast reflex actor
        self.intent_actor = IntentActionActor(
            embed_dim=embed_dim,
            action_emb_dim=embed_dim,
            action_dim=action_dim,
            hidden_dim=1024,
            depth=3,
            dropout=0.0,
            feature_layout="four_slot",
        )

    def fuse_state(
        self,
        z_t: torch.Tensor,
        working_mem: torch.Tensor,
        episodic_mem: torch.Tensor,
    ) -> torch.Tensor:
        return self.state_mem_fuse(
            torch.cat([z_t.float(), working_mem.float(), episodic_mem.float()], dim=-1)
        )

    def system1_propose(
        self,
        z_fused: torch.Tensor,
        intent_m: torch.Tensor,
        prev_action_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast single-pass System-1 proposal -> (mean_action [B, A], log_std [B, A])."""
        return self.intent_actor(z_fused.float(), intent_m.float(), prev_action_emb.float())

    def system2_plan(
        self,
        z_start: torch.Tensor,
        z_goal: torch.Tensor,
        init_action: torch.Tensor,
        world_model: HierarchicalJEPAWorldModel,
        critic: EnergyCritic,
        init_intent: torch.Tensor | None = None,
        horizon: int = 3,
        opt_steps: int = 6,
        lr: float = 0.08,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """True 2-Level Hierarchical System-2 planning through H-JEPA + Critic.

        Stage 1 (Level-2 Macro): Optimize a slow macro intent to produce an
          intermediate latent waypoint z_waypoint toward z_goal.
        Stage 2 (Level-1 Motor): Warm-start from System-1's action proposal and
          optimize a short motor plan [B, H, A] through Level-1 rollout + Critic
          toward the blended (z_waypoint, z_goal) target.
        """
        b = z_start.shape[0]
        plan = init_action.detach().unsqueeze(1).repeat(1, horizon, 1).clone().requires_grad_(True)

        # Freeze model parameters during planning gradient steps
        wm_req = [p.requires_grad for p in world_model.parameters()]
        cr_req = [p.requires_grad for p in critic.parameters()]
        for p in world_model.parameters():
            p.requires_grad_(False)
        for p in critic.parameters():
            p.requires_grad_(False)

        best_plan = plan.detach().clone()
        best_energy = torch.full((b,), float("inf"), device=z_start.device)

        try:
            # Stage 1: Level-2 Macro Waypoint Planning
            if init_intent is not None:
                z_wp = world_model.plan_l2_waypoint(z_start, z_goal, init_intent, opt_steps=3)
                # Blend intermediate macro waypoint with terminal goal
                z_target = 0.5 * z_wp + 0.5 * z_goal.detach()
            else:
                z_target = z_goal.detach()
            z_target_seq = z_target.unsqueeze(1).expand(b, horizon, -1)

            # Stage 2: Level-1 Motor Trajectory Optimization
            with torch.enable_grad():
                for _ in range(opt_steps):
                    imagined_z = world_model.rollout_l1(z_start.detach(), plan)
                    energies = critic.energy(imagined_z, z_target_seq, plan)["total"].mean(dim=1)  # [B]
                    improved = energies.detach() < best_energy
                    best_energy = torch.where(improved, energies.detach(), best_energy)
                    best_plan = torch.where(improved[:, None, None], plan.detach(), best_plan)

                    (grad,) = torch.autograd.grad(energies.sum(), plan)
                    plan = (plan.detach() - lr * grad.clamp(-2.0, 2.0)).clamp(-1.0, 1.0).requires_grad_(True)
        finally:
            for p, req in zip(world_model.parameters(), wm_req):
                p.requires_grad_(req)
            for p, req in zip(critic.parameters(), cr_req):
                p.requires_grad_(req)

        return best_plan[:, 0], best_energy

    def action_nll(
        self,
        z_fused: torch.Tensor,
        intent_m: torch.Tensor,
        prev_action_emb: torch.Tensor,
        target_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.system1_propose(z_fused, intent_m, prev_action_emb)
        log_std = log_std.clamp(-1.5, 1.0)  # keep precision bounded (max ~20x) as MAE -> 0
        tgt = target_action.float()
        gauss_nll = 0.5 * ((tgt - mean).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean()
        l1_term = F.smooth_l1_loss(mean, tgt, beta=0.02)
        return 0.25 * gauss_nll + 2.5 * l1_term, (mean - tgt).abs().mean().detach()
