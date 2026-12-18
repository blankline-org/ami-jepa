"""Track A: Live 3D MuJoCo LIBERO Closed-Loop Evaluator + HUD Rollout Video Recorder.

Evaluates a trained AMI-JEPA checkpoint inside live 3D LIBERO MuJoCo environments
(targeting LIBERO-10 long-horizon checklists & LIBERO-Object clutter), maintaining
Causal Transformer Working Memory across the entire episode, dynamically gating
System-1 (<5 ms reflex) vs. System-2 (2-Level H-JEPA imagination), and recording
3D rollout GIFs with a live HUD overlay directly to Google Drive!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.makedirs("./.tmp_mujoco", exist_ok=True)
os.environ.setdefault("TMPDIR", "./.tmp_mujoco")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ami_jepa import AMIJEPAAgent, _paths  # noqa: F401
from ami_jepa.train_ami import PRESETS
from ami_jepa.eval_live import resolve_checkpoint, add_visual_clutter


def draw_hud(
    frame_rgb: np.ndarray,
    instruction: str,
    step: int,
    mode_tag: str,
    latency_ms: float,
    succeeded: bool,
) -> np.ndarray:
    """Annotate 3D MuJoCo frame with live AMI-JEPA System-1 / System-2 HUD."""
    img = Image.fromarray(frame_rgb).resize((256, 256), Image.BILINEAR)
    draw = ImageDraw.Draw(img)
    # Top bar
    draw.rectangle([0, 0, 256, 32], fill=(15, 23, 42))
    badge_color = (234, 88, 12) if "SYS-2" in mode_tag else (22, 163, 74)
    draw.rectangle([4, 4, 152, 26], fill=badge_color)
    draw.text((8, 9), f"{mode_tag} ({latency_ms:.1f}ms)", fill=(255, 255, 255))
    draw.text((160, 9), f"step {step:03d}", fill=(226, 232, 240))
    # Bottom bar
    draw.rectangle([0, 228, 256, 256], fill=(15, 23, 42))
    short_ins = instruction[:34] + ("..." if len(instruction) > 34 else "")
    draw.text((6, 236), short_ins, fill=(248, 250, 252))
    if succeeded:
        draw.rectangle([168, 200, 252, 224], fill=(22, 163, 74))
        draw.text((178, 206), "SUCCESS!", fill=(255, 255, 255))
    return np.asarray(img)


def run_ami_episode(
    env: Any,
    init_state: np.ndarray,
    model: AMIJEPAAgent,
    e_siglip: torch.Tensor,
    proprio_mean: np.ndarray,
    proprio_std: np.ndarray,
    img_size: int,
    device: torch.device,
    instruction: str,
    max_steps: int = 240,
    replan_every: int = 5,
    clutter_blocks: int = 0,
    record_frames: bool = False,
) -> dict[str, Any]:
    from dataset import extract_proprio_from_env_obs  # type: ignore
    from eval_mujoco import reset_env_done  # type: ignore

    env.reset()
    reset_env_done(env)
    obs = env.set_init_state(init_state)
    reset_env_done(env)
    for _ in range(3):
        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

    model.configurator.reset_checklist()
    h_mem = None
    ep_state: dict[str, Any] = {}
    prev_action = torch.zeros(1, 35, device=device)
    checklist = [e_siglip.to(device)]
    action_queue: list[np.ndarray] = []
    frames: list[np.ndarray] = []
    latencies: list[float] = []
    eef_traj: list[np.ndarray] = []
    grip_closed_steps = 0
    sys2_triggers = 0
    succeeded = False
    last_mode = "SYS-1"
    last_lat = 0.0

    # Track object Z heights and target/basket positions for forensic step-by-step tracing
    obj_keys = [k for k in obs.keys() if k.endswith("_pos") and not k.startswith("robot")]
    init_obj_z = {k: float(obs[k][2]) for k in obj_keys if len(np.asarray(obs[k]).reshape(-1)) >= 3}
    bsk_key = next((k for k in obj_keys if "basket" in k), None)
    ins_low = instruction.lower()
    tgt_key = next((k for k in obj_keys if k != bsk_key and k.replace("_pos", "").split("_")[0] in ins_low), None)
    if tgt_key is None and init_obj_z:
        tgt_key = next((k for k in init_obj_z if k != bsk_key), next(iter(init_obj_z)))
    max_obj_lift = 0.0
    trace_log: list[str] = []

    for step in range(max_steps):
        if len(action_queue) == 0:
            raw_av = obs["agentview_image"].copy()  # raw unflipped HDF5 orientation
            av = (torch.from_numpy(raw_av).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 - 0.5) / 0.5
            raw_wr = obs["robot0_eye_in_hand_image"].copy()
            wr = (torch.from_numpy(raw_wr).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 - 0.5) / 0.5
            if av.shape[-2] != img_size or av.shape[-1] != img_size:
                av = F.interpolate(av, size=(img_size, img_size), mode="bilinear", align_corners=False)
                wr = F.interpolate(wr, size=(img_size, img_size), mode="bilinear", align_corners=False)
            if clutter_blocks > 0:
                av = add_visual_clutter(av, n_blocks=clutter_blocks)

            pr_np = (extract_proprio_from_env_obs(obs) - proprio_mean) / np.maximum(proprio_std, 1e-4)
            pr = torch.from_numpy(pr_np).unsqueeze(0).float().to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            act_flat, h_mem, dec = model.step(
                img=av,
                proprio=pr,
                prev_action=prev_action,
                checklist_embs=checklist,
                h_mem=h_mem,
                wrist_img=wr,
                ep_state=ep_state,
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            last_lat = (time.perf_counter() - t0) * 1000.0
            latencies.append(last_lat)
            if dec.use_system2:
                sys2_triggers += 1
                last_mode = "SYS-2"
            else:
                last_mode = "SYS-1"

            prev_action = act_flat.detach()
            chunk = act_flat[0].view(5, 7).detach().cpu().numpy()
            action_queue = [chunk[k] for k in range(min(replan_every, 5))]

        a_exec = action_queue.pop(0)
        reset_env_done(env)
        obs, reward, done, _ = env.step(a_exec.astype(np.float64))
        eef_traj.append(np.asarray(obs["robot0_eef_pos"], dtype=np.float32).copy())
        if a_exec[6] > 0.25:
            grip_closed_steps += 1
        for k, z0 in init_obj_z.items():
            if k in obs:
                max_obj_lift = max(max_obj_lift, float(obs[k][2]) - z0)
        if reward > 0 or env.check_success():
            succeeded = True

        if step % 40 == 0 or succeeded or step == max_steps - 1:
            eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
            if tgt_key and tgt_key in obs:
                obj = np.asarray(obs[tgt_key], dtype=np.float32)
                d_eo = float(np.linalg.norm(eef - obj) * 100.0)
                lift_cm = float((obj[2] - init_obj_z.get(tgt_key, float(obj[2]))) * 100.0)
                d_ob = float(np.linalg.norm(obj[:2] - np.asarray(obs[bsk_key], dtype=np.float32)[:2]) * 100.0) if (bsk_key and bsk_key in obs) else -1.0
                trace_log.append(f"t={step:3d}: d(eef,obj)={d_eo:4.1f}cm lift={lift_cm:+4.1f}cm d(obj,bsk)={d_ob:4.1f}cm grip={a_exec[6]:+.2f}")
            else:
                trace_log.append(f"t={step:3d}: eef={np.round(eef,2).tolist()} grip={a_exec[6]:+.2f}")

        if record_frames and (step % 2 == 0 or succeeded):
            vis = obs["agentview_image"][::-1].copy()
            frames.append(draw_hud(vis, instruction, step, last_mode, last_lat, succeeded))

        if succeeded:
            break

    # Diagnose exact point of failure if episode did not succeed
    eef_arr = np.stack(eef_traj, axis=0) if eef_traj else np.zeros((1, 3), dtype=np.float32)
    total_travel = float(np.linalg.norm(np.diff(eef_arr, axis=0), axis=-1).sum()) if len(eef_arr) > 1 else 0.0
    if succeeded:
        failure_mode = "SUCCESS"
    elif total_travel < 0.12:
        failure_mode = "FROZEN"
    elif grip_closed_steps < 5:
        failure_mode = "NEVER_CLOSED_GRIP"
    elif max_obj_lift < 0.04:
        failure_mode = "MISSED_GRASP"
    else:
        failure_mode = "LIFTED_BUT_MISSED_DROP"

    return {
        "succeeded": succeeded,
        "failure_mode": failure_mode,
        "max_obj_lift_cm": round(max_obj_lift * 100.0, 1),
        "total_travel_m": round(total_travel, 2),
        "steps": step + 1,
        "mean_latency_ms": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        "sys2_triggers": sys2_triggers,
        "frames": frames,
        "trace": trace_log,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 3D MuJoCo LIBERO Evaluator for AMI-JEPA")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--ckpt-dir", type=str, required=True)
    parser.add_argument("--suites", nargs="+", default=["libero_10", "libero_object"])
    parser.add_argument("--episodes-per-task", type=int, default=3)
    parser.add_argument("--clutter-blocks", type=int, default=0, help="Overlay N distractor blocks for clutter stress test")
    parser.add_argument("--record-gifs", action="store_true")
    parser.add_argument("--use-system2", action="store_true", help="Enable Critic-gated System-2 planning during rollout")
    parser.add_argument("--max-steps", type=int, default=280)
    parser.add_argument("--replan-every", type=int, default=5, help="Execute N actions per chunk before replanning (1-5)")
    args = parser.parse_args()

    from libero.libero import benchmark  # type: ignore
    from dataset import SigLIPEmbedder  # type: ignore
    from eval_mujoco import make_task_env  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = resolve_checkpoint(args.ckpt, args.ckpt_dir)
    out_dir = ckpt_path.parent
    gif_dir = out_dir / ("gifs_clutter" if args.clutter_blocks > 0 else "gifs_libero")
    gif_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    s_args = ckpt.get("args", {})
    preset = s_args.get("preset", "base")
    backbone = s_args.get("backbone", "vit_small_patch14_dinov2.lvd142m")
    img_size = int(s_args.get("img_size", 112))
    cfg = PRESETS[preset]

    siglip = SigLIPEmbedder(device=str(device))
    if hasattr(siglip, "build_lexical_action_subspace"):
        w_lex, u_act = siglip.build_lexical_action_subspace()
    else:
        w_lex, u_act = None, None

    model = AMIJEPAAgent(
        embed_dim=cfg["embed_dim"],
        macro_dim=cfg["macro_dim"],
        mem_layers=cfg["mem_layers"],
        mem_heads=cfg["mem_heads"],
        backbone=backbone,
        freeze_backbone=True,
        w_lex=w_lex,
        u_act=u_act,
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    if not args.use_system2:
        model.configurator.uncertainty_threshold = 999.0

    p_mean = ckpt.get("proprio_mean")
    p_std = ckpt.get("proprio_std")
    proprio_mean = np.zeros(12, dtype=np.float32) if p_mean is None else np.asarray(p_mean, dtype=np.float32)
    proprio_std = np.ones(12, dtype=np.float32) if p_std is None else np.asarray(p_std, dtype=np.float32)

    b_dict = benchmark.get_benchmark_dict()
    suite_results: dict[str, Any] = {}

    for suite_name in args.suites:
        suite = b_dict[suite_name]()
        n_tasks = suite.get_num_tasks()
        suite_succ = 0
        suite_total = 0
        lat_all = []
        fail_counts: dict[str, int] = {}
        print(f"\n=== Evaluating {suite_name} ({n_tasks} tasks x {args.episodes_per_task} eps, clutter={args.clutter_blocks}) ===")

        for tid in range(n_tasks):
            task = suite.get_task(tid)
            init_states = suite.get_task_init_states(tid)
            e_txt = siglip.encode_texts([task.language.strip()])  # [1, 768]
            env = make_task_env(task, resolution=128)
            t_succ = 0
            t_fails: list[str] = []
            first_fail_trace: list[str] = []
            for ep in range(min(args.episodes_per_task, len(init_states))):
                res = run_ami_episode(
                    env=env,
                    init_state=init_states[ep],
                    model=model,
                    e_siglip=e_txt,
                    proprio_mean=proprio_mean,
                    proprio_std=proprio_std,
                    img_size=img_size,
                    device=device,
                    instruction=task.language.strip(),
                    max_steps=args.max_steps,
                    replan_every=args.replan_every,
                    clutter_blocks=args.clutter_blocks,
                    record_frames=(args.record_gifs and ep == 0 and tid < 3),
                )
                suite_total += 1
                lat_all.append(res["mean_latency_ms"])
                if res["succeeded"]:
                    t_succ += 1
                    suite_succ += 1
                else:
                    fm = res["failure_mode"]
                    t_fails.append(f"{fm}(lift={res['max_obj_lift_cm']}cm)")
                    fail_counts[fm] = fail_counts.get(fm, 0) + 1
                    if not first_fail_trace and res.get("trace"):
                        first_fail_trace = res["trace"]
                if res["frames"]:
                    gif_path = gif_dir / f"{suite_name}_task{tid:02d}.gif"
                    pil_frames = [Image.fromarray(f) for f in res["frames"]]
                    pil_frames[0].save(
                        gif_path, save_all=True, append_images=pil_frames[1:], duration=80, loop=0
                    )
            env.close()
            fail_str = (" | fails: " + ", ".join(t_fails)) if t_fails else " | PERFECT"
            print(f"  [{suite_name}] Task {tid:02d}: {t_succ}/{args.episodes_per_task}{fail_str} | {task.language[:40]}")
            if first_fail_trace:
                print("      trace:", " | ".join(first_fail_trace))

        sr = 100.0 * suite_succ / max(1, suite_total)
        suite_results[suite_name] = {
            "success_rate_pct": round(sr, 2),
            "succeeded": suite_succ,
            "total": suite_total,
            "mean_latency_ms": round(float(np.mean(lat_all)) if lat_all else 0.0, 2),
            "failure_breakdown": fail_counts,
        }
        print(f"  >>> {suite_name} Success Rate: {sr:.1f}% ({suite_succ}/{suite_total}) | Failures: {fail_counts}")

    report_name = "libero_clutter_report.json" if args.clutter_blocks > 0 else "libero_eval_report.json"
    report_path = out_dir / report_name
    report = {
        "checkpoint": str(ckpt_path),
        "preset": preset,
        "backbone": backbone,
        "clutter_blocks": args.clutter_blocks,
        "suites": suite_results,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[Saved] {report_path} | GIFs in {gif_dir}")


if __name__ == "__main__":
    main()
