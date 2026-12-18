"""Module 6: Executive Configurator (Subgoal Checklist + System-1/2 Router + Selective LLM Hook).

Orchestrates the other 5 modules:
  1. Tracks a multi-step subgoal checklist [g_1, g_2, ..., g_M] and uses a
     learned completion detector on (z_t, working_mem, g_active) to advance
     automatically from subgoal k -> k+1.
  2. Routes between System 1 (fast <2ms reflex) and System 2 (deliberate H-JEPA
     imagination planning) based on Critic energy/uncertainty.
  3. Provides a VL-JEPA-style Selective Decoding / LLM Planner hook: only invokes
     a discrete LLM/decoder when a subgoal finishes, an anomaly triggers, or
     natural-language/code output is explicitly requested.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import torch
import torch.nn as nn


@dataclass
class ConfiguratorDecision:
    active_subgoal_idx: int
    subgoal_done_prob: float
    use_system2: bool
    trigger_text_decoder: bool
    critic_energy: float
    critic_uncertainty: float


class ExecutiveConfigurator(nn.Module):
    """Module 6: Subgoal manager, System-1/2 gate, and selective LLM/text hook."""

    def __init__(
        self,
        embed_dim: int = 256,
        siglip_dim: int = 768,
        uncertainty_threshold: float = 0.45,
        completion_threshold: float = 0.70,
    ) -> None:
        super().__init__()
        self.uncertainty_threshold = uncertainty_threshold
        self.completion_threshold = completion_threshold

        # Learned subgoal completion detector: (z_t, working_mem, active_goal_emb) -> logit
        self.completion_head = nn.Sequential(
            nn.Linear(embed_dim * 2 + siglip_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        # Maps a text subgoal embedding -> target latent goal z_goal for Critic / L2 H-JEPA
        self.text_to_goal_latent = nn.Sequential(
            nn.Linear(siglip_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self._active_idx = 0

    def reset_checklist(self) -> None:
        self._active_idx = 0

    def predict_subgoal_done(
        self,
        z_t: torch.Tensor,
        working_mem: torch.Tensor,
        goal_text_emb: torch.Tensor,
    ) -> torch.Tensor:
        """Return completion logits [B] for active subgoal."""
        x = torch.cat([z_t.float(), working_mem.float(), goal_text_emb.float()], dim=-1)
        return self.completion_head(x).squeeze(-1)

    def goal_latent(self, goal_text_emb: torch.Tensor) -> torch.Tensor:
        return self.text_to_goal_latent(goal_text_emb.float())

    @torch.no_grad()
    def route(
        self,
        z_t: torch.Tensor,
        working_mem: torch.Tensor,
        checklist_embs: list[torch.Tensor],
        critic_energy: float,
        critic_uncertainty: float,
        llm_callback: Callable[[str], str] | None = None,
    ) -> ConfiguratorDecision:
        """Advance checklist if current subgoal is done and decide System-1 vs System-2."""
        idx = min(self._active_idx, len(checklist_embs) - 1)
        active_emb = checklist_embs[idx]
        done_prob = float(torch.sigmoid(self.predict_subgoal_done(z_t, working_mem, active_emb)).mean().item())

        trigger_text = False
        if done_prob >= self.completion_threshold and self._active_idx < len(checklist_embs) - 1:
            self._active_idx += 1
            trigger_text = True
            if llm_callback is not None:
                llm_callback(f"Subgoal {idx + 1}/{len(checklist_embs)} completed; advancing.")

        use_system2 = critic_uncertainty >= self.uncertainty_threshold
        if use_system2:
            trigger_text = True

        return ConfiguratorDecision(
            active_subgoal_idx=self._active_idx,
            subgoal_done_prob=done_prob,
            use_system2=use_system2,
            trigger_text_decoder=trigger_text,
            critic_energy=critic_energy,
            critic_uncertainty=critic_uncertainty,
        )
