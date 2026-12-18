"""Unified AMI-JEPA-Reasoner combining Frozen/LoRA LLM Perception, SADL JEPA Step World Model,
Exact [z_start, z_t - z_start] Progress Memory, and Differentiable Energy Critic System-2 Search.
"""

from __future__ import annotations

from typing import Any
import torch
import torch.nn as nn

from .sadl import effective_rank
from .world_model import ReasoningProjector, JEPAStepWorldModel
from .critic import ReasoningEnergyCritic


class AMIJEPAReasoner(nn.Module):
    """6-module AMI-JEPA adapted for symbolic Math & Science reasoning."""

    def __init__(self, hidden_dim: int, latent_dim: int = 256) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.projector = ReasoningProjector(hidden_dim=hidden_dim, latent_dim=latent_dim)
        self.goal_proj = ReasoningProjector(hidden_dim=hidden_dim, latent_dim=latent_dim)
        self.world_model = JEPAStepWorldModel(latent_dim=latent_dim)
        self.critic = ReasoningEnergyCritic(latent_dim=latent_dim)

    def forward_trajectory(
        self,
        h_seq: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Project step hidden states h_seq [B, T, H] -> z_seq [B, T, D], run JEPA WM & Energy Critic."""
        z_seq = self.projector(h_seq)
        z_goal = self.goal_proj(h_seq[:, 0])
        wm_out = self.world_model.compute_loss(z_seq, z_goal, valid_mask=valid_mask)
        scores = self.critic.score_trajectory(z_seq, wm_out["z_pred"].detach(), valid_mask=valid_mask)
        return z_seq, wm_out, scores

    def compute_training_losses(
        self,
        h_pos: torch.Tensor,
        mask_pos: torch.Tensor,
        h_neg: torch.Tensor,
        mask_neg: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Jointly train SADL JEPA Step World Model (on valid traces) + Contrastive Energy Critic."""
        z_pos, wm_pos, scores_pos = self.forward_trajectory(h_pos, valid_mask=mask_pos)
        _, wm_neg, scores_neg = self.forward_trajectory(h_neg, valid_mask=mask_neg)

        cr_out = self.critic.contrastive_loss(scores_pos, scores_neg, margin=1.0)
        total = wm_pos["loss"] + cr_out["loss"]

        with torch.no_grad():
            valid_z = z_pos[mask_pos.bool()] if mask_pos is not None else z_pos.reshape(-1, self.latent_dim)
            rank = torch.tensor(effective_rank(valid_z), device=h_pos.device)

        return {
            "loss": total,
            "wm_loss": wm_pos["pred_loss"],
            "sadl_loss": wm_pos["sadl_loss"],
            "step_cos": wm_pos["step_cos"],
            "critic_loss": cr_out["loss"].detach(),
            "pair_acc": cr_out["pair_acc"],
            "e_pos": cr_out["e_pos"],
            "e_neg": cr_out["e_neg"],
            "eff_rank": rank,
        }

    @torch.no_grad()
    def score_candidates(
        self,
        h_cands: torch.Tensor,
        mask_cands: torch.Tensor,
    ) -> torch.Tensor:
        """Return scalar Energy [K] for K candidate reasoning trajectories (lower = better)."""
        _, _, scores = self.forward_trajectory(h_cands, valid_mask=mask_cands)
        return scores["total_energy"]


@torch.no_grad()
def encode_reasoning_steps(
    llm: Any,
    tokenizer: Any,
    problem: str,
    steps: list[str],
    device: torch.device,
    max_len: int = 384,
) -> torch.Tensor:
    """Encode a problem + list of reasoning steps into [T, H] last-layer hidden states in 1 forward pass.

    Each step's representation is extracted at the exact end-of-step token boundary so there is
    zero leakage from future steps and only 1 LLM forward pass per trajectory!
    """
    segments = [f"Question: {problem.strip()}\n"] + [f"{s.strip()}\n" for s in steps if s.strip()]
    if len(segments) < 2:
        segments.append("Answer: unknown\n")

    all_ids: list[int] = []
    step_end_idxs: list[int] = []
    for seg in segments:
        ids = tokenizer.encode(seg, add_special_tokens=(len(all_ids) == 0))
        if not ids:
            continue
        if len(all_ids) + len(ids) > max_len:
            rem = max_len - len(all_ids)
            if rem <= 0:
                break
            ids = ids[:rem]
        all_ids.extend(ids)
        step_end_idxs.append(len(all_ids) - 1)
        if len(all_ids) >= max_len:
            break

    if len(step_end_idxs) < 2:
        step_end_idxs = [0, max(0, len(all_ids) - 1)]

    input_ids = torch.tensor([all_ids], dtype=torch.long, device=device)
    out = llm(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    last_h = out.hidden_states[-1][0].float()  # [L, H]
    idxs = torch.tensor(step_end_idxs, dtype=torch.long, device=device)
    return last_h.index_select(0, idxs)  # [T, H]
