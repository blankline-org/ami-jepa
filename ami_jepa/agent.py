"""Unified 6-Module AMI-JEPA Agent tying Perception, H-JEPA World Model,
Working + Episodic Memory, Energy Critic, Dual-Mode Actor, and Configurator.
"""

from __future__ import annotations

from typing import Callable
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _paths  # noqa: F401
from cka_losses import tangent_hybrid_loss, effective_rank
from .perception import ClutterResistantPerception
from .world_model import HierarchicalJEPAWorldModel
from .memory import WorkingMemory, EpisodicMemoryBank
from .critic import EnergyCritic
from .actor import DualModeActor
from .configurator import ExecutiveConfigurator, ConfiguratorDecision


class AMIJEPAAgent(nn.Module):
    """Complete 6-module LeCun-style cognitive architecture built on SADL + INTACT."""

    def __init__(
        self,
        proprio_dim: int = 12,
        embed_dim: int = 256,
        macro_dim: int = 128,
        action_dim: int = 35,
        siglip_dim: int = 768,
        backbone: str = "fast_cnn",
        freeze_backbone: bool = False,
        history_size: int = 3,
        macro_stride: int = 4,
        mem_layers: int = 2,
        mem_heads: int = 4,
        episodic_capacity: int = 4096,
        w_lex: torch.Tensor | None = None,
        u_act: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dim = action_dim

        # Module 1: Clutter-Resistant Perception + LayerNorm SADL
        self.perception = ClutterResistantPerception(
            proprio_dim=proprio_dim,
            embed_dim=embed_dim,
            query_dim=siglip_dim,
            backbone=backbone,
            freeze_backbone=freeze_backbone,
        )
        # Module 2: 2-Level Hierarchical JEPA World Model (L1 motor + L2 macro)
        self.world_model = HierarchicalJEPAWorldModel(
            embed_dim=embed_dim,
            macro_dim=macro_dim,
            action_dim=action_dim,
            history_size=history_size,
            macro_stride=macro_stride,
        )
        # Module 3: Causal Transformer Working Memory + Vectorized Episodic Latent Bank
        self.working_memory = WorkingMemory(
            embed_dim=embed_dim,
            action_dim=action_dim,
            num_layers=mem_layers,
            heads=mem_heads,
        )
        self.episodic_memory = EpisodicMemoryBank(
            key_dim=embed_dim,
            val_dim=embed_dim,
            capacity=episodic_capacity,
        )

        # Module 4: Differentiable Energy / Cost Critic
        self.critic = EnergyCritic(embed_dim=embed_dim, action_dim=action_dim)

        # Module 5: Dual-Mode Actor (System-1 INTACT + System-2 2-Level H-JEPA Planner)
        self.actor = DualModeActor(
            embed_dim=embed_dim,
            action_dim=action_dim,
            siglip_dim=siglip_dim,
            w_lex=w_lex,
            u_act=u_act,
        )
        # Module 6: Executive Configurator (Checklist + System-1/2 Router + Selective LLM Hook)
        self.configurator = ExecutiveConfigurator(embed_dim=embed_dim, siglip_dim=siglip_dim)

    def training_step_losses(
        self,
        img_seq: torch.Tensor,
        proprio_seq: torch.Tensor,
        act_seq: torch.Tensor,
        goal_text_emb: torch.Tensor,
        subgoal_done_label: torch.Tensor | None = None,
        update_episodic: bool = True,
        compute_rank: bool = True,
        wrist_seq: torch.Tensor | None = None,
        prev_act_seq: torch.Tensor | None = None,
        start_img: torch.Tensor | None = None,
        start_wrist: torch.Tensor | None = None,
        start_proprio: torch.Tensor | None = None,
        ep_frac: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute joint end-to-end training losses across all 6 differentiable modules."""
        b, t = img_seq.shape[:2]

        # 1. Dual-View Perception + L1 SADL anti-collapse
        h_seq, z_seq = self.perception.encode(
            img_seq, proprio_seq, goal_query=goal_text_emb, wrist_img=wrist_seq
        )
        l1_sadl = self.perception.sadl_loss(h_seq, z_seq)["loss"]

        # 2. Working Memory + Full-Episode Long-Horizon Context + Episodic Recall
        if prev_act_seq is not None:
            prev_acts = prev_act_seq
        else:
            prev_acts = torch.cat([torch.zeros_like(act_seq[:, :1]), act_seq[:, :-1]], dim=1)

        ep_ctx = None
        if start_img is not None and start_proprio is not None:
            with torch.no_grad():
                _, z_start = self.perception.encode(
                    start_img, start_proprio, goal_query=goal_text_emb, wrist_img=start_wrist
                )
            z_start_exp = z_start.unsqueeze(1).expand(b, t, -1)
            # Exact train == eval episode memory: [z_start, z_t - z_start]
            ep_ctx = torch.cat([z_start_exp, z_seq.detach() - z_start_exp], dim=-1)

        mem_seq, _ = self.working_memory(z_seq.detach(), prev_acts, ep_ctx=ep_ctx)
        tm1 = t - 1
        z_all = z_seq[:, :-1].reshape(b * tm1, self.embed_dim)
        z_next_all = z_seq[:, 1:].reshape(b * tm1, self.embed_dim)
        mem_all = mem_seq[:, :-1].reshape(b * tm1, self.embed_dim)
        goal_all = goal_text_emb.unsqueeze(1).expand(b, tm1, -1).reshape(b * tm1, -1)
        act_all = act_seq[:, :-1].reshape(b * tm1, self.action_dim)
        ep_recall_all = self.episodic_memory.read(z_all.detach())

        # 3. Tangent-Bundle language-to-displacement intent across ALL T-1 steps!
        m_hat_all, v_scaled_all = self.actor.tangent_head(z_all, goal_all, detach_state=True)
        dz_target_all = (z_next_all - z_all).detach()
        t_out = tangent_hybrid_loss(m_hat_all, dz_target_all, v_scaled_all)

        z0 = z_seq[:, 0]
        m_hat = m_hat_all.view(b, tm1, self.embed_dim)[:, 0]
        dz_target = dz_target_all.view(b, tm1, self.embed_dim)[:, 0]

        # 4. 2-Level Hierarchical JEPA World Model (L1 motor + L2 macro + L2 SADL)
        wm_out = self.world_model.compute_losses(z_seq, act_seq, subgoal_intent=m_hat.detach())

        # 5. Energy Critic (goal progress + uncertainty calibrated to actual L1 pred error)
        z_goal_target = self.configurator.goal_latent(goal_text_emb)
        z_pred_1 = self.world_model.predict_l1(z_seq.detach(), act_seq)[:, 0]
        actual_err = (z_pred_1 - z_seq[:, 1].detach()).pow(2).mean(dim=-1)
        cr_out = self.critic.train_losses(
            z=z0.detach(),
            z_next=z_seq[:, 1].detach(),
            z_goal=z_goal_target,
            action=act_seq[:, 0],
            actual_pred_error=actual_err,
        )

        # 6. System-1 INTACT Actor across ALL T-1 steps (5x denser supervision + full drop-phase & causal memory coverage!)
        z_fused_all = self.actor.fuse_state(z_all, mem_all, ep_recall_all)
        prev_emb_all = self.world_model.action_encoder(prev_acts[:, :-1]).reshape(b * tm1, -1)
        m_phys_all = z_next_all - z_all
        act_loss_phys, act_mae_phys = self.actor.action_nll(z_fused_all, m_phys_all, prev_emb_all, act_all)
        act_loss_goal, _ = self.actor.action_nll(z_fused_all, m_hat_all, prev_emb_all, act_all)
        act_loss = 0.5 * act_loss_phys + 0.5 * act_loss_goal
        act_mae = act_mae_phys

        # 7. Configurator subgoal-completion + goal-latent alignment
        done_logits = self.configurator.predict_subgoal_done(z_seq[:, -1].detach(), mem_seq[:, -1], goal_text_emb)
        if subgoal_done_label is None:
            subgoal_done_label = torch.ones(b, device=img_seq.device)
        cfg_done_loss = F.binary_cross_entropy_with_logits(done_logits, subgoal_done_label.float())
        cfg_goal_loss = F.mse_loss(z_goal_target, z_seq[:, -1].detach())

        # Populate episodic bank with observed displacements (skip inside XLA graph compilation)
        if update_episodic:
            self.episodic_memory.write(z0, dz_target)

        total = (
            l1_sadl
            + wm_out["loss"]
            + t_out["loss"]
            + cr_out["loss"]
            + act_loss
            + 0.5 * (cfg_done_loss + cfg_goal_loss)
        )
        eff_r = (
            torch.tensor(effective_rank(z_seq.reshape(-1, self.embed_dim)), device=img_seq.device)
            if compute_rank
            else torch.zeros((), device=img_seq.device)
        )
        return {
            "loss": total,
            "l1_sadl": l1_sadl.detach(),
            "wm_loss": wm_out["loss"].detach(),
            "l2_sadl": wm_out["l2_sadl"],
            "tangent_loss": t_out["loss"].detach(),
            "critic_loss": cr_out["loss"].detach(),
            "action_loss": act_loss.detach(),
            "action_mae": act_mae,
            "cfg_loss": (cfg_done_loss + cfg_goal_loss).detach(),
            "z_eff_rank": eff_r,
        }

    def step(
        self,
        img: torch.Tensor,
        proprio: torch.Tensor,
        prev_action: torch.Tensor,
        checklist_embs: list[torch.Tensor],
        h_mem: torch.Tensor | None = None,
        force_system2: bool = False,
        llm_callback: Callable[[str], str] | None = None,
        wrist_img: torch.Tensor | None = None,
        ep_state: dict[str, torch.Tensor | float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, ConfiguratorDecision]:
        """Single online closed-loop step across all 6 modules."""
        idx = min(self.configurator._active_idx, len(checklist_embs) - 1)
        active_goal_emb = checklist_embs[idx]

        with torch.no_grad():
            _, z_t = self.perception.encode(img, proprio, goal_query=active_goal_emb, wrist_img=wrist_img)
            ep_ctx = None
            if ep_state is not None:
                if "z_start" not in ep_state:
                    ep_state["z_start"] = z_t.detach().clone()
                z_s = ep_state["z_start"]  # type: ignore
                # Exact train == eval episode memory: [z_start, z_t - z_start]
                ep_ctx = torch.cat([z_s.unsqueeze(1), (z_t - z_s).unsqueeze(1)], dim=-1)

            mem_out, h_next = self.working_memory(
                z_t.unsqueeze(1), prev_action.unsqueeze(1), h_mem, ep_ctx=ep_ctx
            )
            w_mem = mem_out[:, 0]
            ep_mem = self.episodic_memory.read(z_t)
            z_fused = self.actor.fuse_state(z_t, w_mem, ep_mem)
            m_t, _ = self.actor.tangent_head(z_t, active_goal_emb, detach_state=True)
            prev_emb = self.world_model.action_encoder(prev_action.unsqueeze(1))[:, 0]

            # System-1 fast proposal
            s1_action, _ = self.actor.system1_propose(z_fused, m_t, prev_emb)
            s1_action = s1_action.clamp(-1.0, 1.0)

            # Evaluate proposal with Energy Critic
            z_goal = self.configurator.goal_latent(active_goal_emb)
            cr = self.critic.energy(z_t, z_goal, s1_action)
            decision = self.configurator.route(
                z_t=z_t,
                working_mem=w_mem,
                checklist_embs=checklist_embs,
                critic_energy=float(cr["total"].mean().item()),
                critic_uncertainty=float(cr["uncertainty"].mean().item()),
                llm_callback=llm_callback,
            )

        if force_system2 or decision.use_system2:
            action, _ = self.actor.system2_plan(
                z_start=z_t,
                z_goal=z_goal,
                init_action=s1_action,
                world_model=self.world_model,
                critic=self.critic,
                init_intent=m_t,
                horizon=3,
                opt_steps=5,
            )
        else:
            action = s1_action

        return action, h_next, decision
