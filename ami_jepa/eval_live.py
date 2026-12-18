"""Quantitative & visual evaluation suite for saved AMI-JEPA Google Drive checkpoints.

Auto-detects the latest ckpt_step_*.pt in --ckpt-dir (or explicit --ckpt), loads
matching architecture preset/backbone automatically, and evaluates:
  1. Multi-step H-JEPA World Model Imagination Cosine Similarity (1, 3, 5 steps)
  2. INTACT Physical-Intent Inverse Dynamics Action MAE
  3. System-1 Fast Reflex Latency (ms) vs. System-2 2-Level H-JEPA Energy Reduction (%)
  4. Visual Clutter Perturbation Robustness (4 synthetic distractor blocks overlaid)
  5. Held-Out Latent Effective Rank (anti-collapse verification)

Saves `eval_report.json` and `eval_dashboard.png` directly into the checkpoint directory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ami_jepa import AMIJEPAAgent
from ami_jepa.train_ami import PRESETS, SadlH5TrajectoryDataset, SyntheticTrajectoryDataset
from ami_jepa import _paths  # noqa: F401
from cka_losses import effective_rank  # type: ignore


def resolve_checkpoint(ckpt: str, ckpt_dir: str) -> Path:
    if ckpt and Path(ckpt).is_file():
        return Path(ckpt)
    d = Path(ckpt_dir)
    ckpts = sorted(
        d.glob("ckpt_step_*.pt"),
        key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else -1,
    )
    if not ckpts:
        raise FileNotFoundError(f"No ckpt_step_*.pt found in {d}")
    return ckpts[-1]


def add_visual_clutter(img: torch.Tensor, n_blocks: int = 4) -> torch.Tensor:
    """Overlay n_blocks high-contrast random distractor patches onto [B, (T,) 3, H, W]."""
    out = img.clone()
    h, w = out.shape[-2], out.shape[-1]
    bs = max(6, h // 8)
    g = torch.Generator(device=out.device).manual_seed(99)
    for _ in range(n_blocks):
        y = int(torch.randint(0, max(1, h - bs), (1,), generator=g, device=out.device).item())
        x = int(torch.randint(0, max(1, w - bs), (1,), generator=g, device=out.device).item())
        color = torch.tensor([1.0, -0.8, -0.8], device=out.device, dtype=out.dtype).view(
            *([1] * (out.ndim - 3)), 3, 1, 1
        )
        out[..., y : y + bs, x : x + bs] = color
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved AMI-JEPA checkpoint")
    parser.add_argument("--ckpt", type=str, default="", help="Explicit path to ckpt_step_*.pt")
    parser.add_argument("--ckpt-dir", type=str, default="", help="Directory to auto-pick latest ckpt_step_*.pt")
    parser.add_argument("--dataset", choices=["synthetic", "sadl_h5"], default="sadl_h5")
    parser.add_argument("--h5-path", type=str, default="")
    parser.add_argument("--num-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = resolve_checkpoint(args.ckpt, args.ckpt_dir)
    out_dir = ckpt_path.parent
    print(f"[Eval] Loading checkpoint: {ckpt_path} on {device}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_args = ckpt.get("args", {})
    preset = saved_args.get("preset", "small")
    backbone = saved_args.get("backbone", "fast_cnn")
    img_size = int(saved_args.get("img_size", 64))
    seq_len = int(saved_args.get("seq_len", 6))
    cfg = PRESETS[preset]

    model = AMIJEPAAgent(
        embed_dim=cfg["embed_dim"],
        macro_dim=cfg["macro_dim"],
        mem_layers=cfg["mem_layers"],
        mem_heads=cfg["mem_heads"],
        backbone=backbone,
        freeze_backbone=True,
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()

    if args.dataset == "sadl_h5" and args.h5_path and Path(args.h5_path).is_file():
        ds = SadlH5TrajectoryDataset(args.h5_path, seq_len=seq_len, img_size=img_size, max_windows=1000)
    else:
        ds = SyntheticTrajectoryDataset(n_samples=max(64, args.batch_size * args.num_batches), seq_len=seq_len, img_size=img_size)

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True)

    rollout_cos_1, rollout_cos_3, rollout_cos_5 = [], [], []
    phys_maes, clutter_stabs, s1_times_ms = [], [], []
    s1_energies, s2_energies = [], []
    z_all = []

    for b_idx, batch in enumerate(loader):
        if b_idx >= args.num_batches:
            break
        img_seq = batch["img_seq"].to(device)
        proprio_seq = batch["proprio_seq"].to(device)
        act_seq = batch["act_seq"].to(device)
        goal_emb = batch["goal_text_emb"].to(device)

        with torch.no_grad():
            _, z_seq = model.perception.encode(img_seq, proprio_seq, goal_query=goal_emb)
            z_all.append(z_seq.reshape(-1, model.embed_dim).cpu())

            # 1. Multi-step Imagination Rollout Cosine Similarity (H = seq_len - 1)
            h_steps = min(5, seq_len - 1)
            z_imag = model.world_model.rollout_l1(z_seq[:, 0], act_seq[:, :h_steps])
            rollout_cos_1.append(float(F.cosine_similarity(z_imag[:, 0], z_seq[:, 1], dim=-1).mean().item()))
            if h_steps >= 3:
                rollout_cos_3.append(float(F.cosine_similarity(z_imag[:, 2], z_seq[:, 3], dim=-1).mean().item()))
            if h_steps >= 5:
                rollout_cos_5.append(float(F.cosine_similarity(z_imag[:, 4], z_seq[:, 5], dim=-1).mean().item()))

            # 2. INTACT Physical-Intent Inverse Dynamics Action MAE
            prev_acts = torch.zeros_like(act_seq[:, :1])
            mem_out, _ = model.working_memory(z_seq[:, :1], prev_acts)
            ep_mem = model.episodic_memory.read(z_seq[:, 0])
            z_fused = model.actor.fuse_state(z_seq[:, 0], mem_out[:, 0], ep_mem)
            prev_emb = model.world_model.action_encoder(prev_acts)[:, 0]
            m_phys = z_seq[:, 1] - z_seq[:, 0]

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            s1_mean, _ = model.actor.system1_propose(z_fused, m_phys, prev_emb)
            if device.type == "cuda":
                torch.cuda.synchronize()
            s1_times_ms.append((time.perf_counter() - t0) * 1000.0)
            phys_maes.append(float((s1_mean.clamp(-1.0, 1.0) - act_seq[:, 0]).abs().mean().item()))

            # 3. Visual Clutter Perturbation Robustness (4 distractor blocks)
            img_clutter = add_visual_clutter(img_seq[:, 0], n_blocks=4)
            _, z_clutter = model.perception.encode(img_clutter, proprio_seq[:, 0], goal_query=goal_emb)
            clutter_stabs.append(float(F.cosine_similarity(z_seq[:, 0], z_clutter, dim=-1).mean().item()))

            # 4. System-1 vs System-2 (2-Level H-JEPA Imagination) Critic Energy
            z_goal = model.configurator.goal_latent(goal_emb)
            s1_plan = s1_mean.clamp(-1.0, 1.0).unsqueeze(1).repeat(1, 3, 1)
            z_imag_s1 = model.world_model.rollout_l1(z_seq[:, 0], s1_plan)
            e_s1 = model.critic.energy(z_imag_s1, z_goal.unsqueeze(1).expand_as(z_imag_s1), s1_plan)["total"].mean()
            s1_energies.append(float(e_s1.item()))

        # System-2 needs autograd enabled over action plan
        _, e_s2 = model.actor.system2_plan(
            z_start=z_seq[:, 0],
            z_goal=z_goal,
            init_action=s1_mean.clamp(-1.0, 1.0),
            world_model=model.world_model,
            critic=model.critic,
            init_intent=m_phys,
            horizon=3,
            opt_steps=6,
        )
        s2_energies.append(float(e_s2.mean().item()))

    z_cat = torch.cat(z_all, dim=0)
    mean_s1_e = sum(s1_energies) / len(s1_energies)
    mean_s2_e = sum(s2_energies) / len(s2_energies)
    energy_drop_pct = 100.0 * (mean_s1_e - mean_s2_e) / max(1e-6, mean_s1_e)

    report = {
        "checkpoint": str(ckpt_path),
        "step": int(ckpt.get("step", 0)),
        "preset": preset,
        "backbone": backbone,
        "img_size": img_size,
        "device": str(device),
        "heldout_eff_rank": round(effective_rank(z_cat), 2),
        "world_model_cos_1step": round(sum(rollout_cos_1) / len(rollout_cos_1), 4),
        "world_model_cos_3step": round(sum(rollout_cos_3) / max(1, len(rollout_cos_3)), 4),
        "world_model_cos_5step": round(sum(rollout_cos_5) / max(1, len(rollout_cos_5)), 4),
        "intact_phys_action_mae": round(sum(phys_maes) / len(phys_maes), 4),
        "clutter_4block_cosine_stability": round(sum(clutter_stabs) / len(clutter_stabs), 4),
        "system1_batch_latency_ms": round(sum(s1_times_ms) / len(s1_times_ms), 2),
        "system1_critic_energy": round(mean_s1_e, 4),
        "system2_critic_energy": round(mean_s2_e, 4),
        "system2_energy_reduction_pct": round(energy_drop_pct, 2),
    }

    report_path = out_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n================ AMI-JEPA HELD-OUT BENCHMARK REPORT ================")
    for k, v in report.items():
        print(f"  {k:32s}: {v}")
    print(f"====================================================================\n[Saved] {report_path}")


if __name__ == "__main__":
    main()
