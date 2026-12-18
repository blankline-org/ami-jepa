"""Scalable DDP + bf16 training script for the 6-Module AMI-JEPA architecture.

Usage:
  # Local CPU / single-GPU quick smoke test (synthetic multi-step data):
  python train_ami.py --dataset synthetic --preset small --steps 5 --batch-size 4 --out-dir ./runs_test

  # Single GPU (A100/H100/H200) on real LIBERO 40-task corpus with DINOv2 trunk:
  python train_ami.py --dataset libero --preset base --backbone vit_small_patch14_dinov2.lvd142m --freeze-backbone --steps 4000 --batch-size 64 --out-dir ./runs_libero

  # Multi-GPU DDP via torchrun:
  torchrun --nproc_per_node=4 train_ami.py --dataset libero --preset large --backbone vit_base_patch14_dinov2.lvd142m --freeze-backbone --steps 8000 --batch-size 32 --out-dir ./runs_ddp
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ami_jepa import AMIJEPAAgent

PRESETS: dict[str, dict[str, Any]] = {
    "small": {"embed_dim": 256, "macro_dim": 128, "mem_layers": 2, "mem_heads": 4},
    "base":  {"embed_dim": 512, "macro_dim": 256, "mem_layers": 4, "mem_heads": 8},
    "large": {"embed_dim": 768, "macro_dim": 384, "mem_layers": 6, "mem_heads": 12},
}


class SyntheticTrajectoryDataset(Dataset):
    """Fast synthetic multi-step dataset for CPU/GPU pipeline & DDP verification."""

    def __init__(self, n_samples: int = 256, seq_len: int = 6, img_size: int = 64) -> None:
        self.n_samples = n_samples
        self.seq_len = seq_len
        self.img_size = img_size

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        g = torch.Generator().manual_seed(idx + 1234)
        return {
            "img_seq": torch.randn(self.seq_len, 3, self.img_size, self.img_size, generator=g),
            "proprio_seq": torch.randn(self.seq_len, 12, generator=g),
            "act_seq": torch.randn(self.seq_len, 35, generator=g).clamp(-1.0, 1.0),
            "goal_text_emb": torch.randn(768, generator=g),
            "subgoal_done": torch.tensor(float(idx % 2)),
        }


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def setup_distributed(use_xla: bool = False) -> tuple[int, int, int, torch.device, Any]:
    if use_xla:
        import torch_xla.core.xla_model as xm  # type: ignore

        device = xm.xla_device()
        rank = xm.get_ordinal()
        world_size = xm.xrt_world_size()
        return rank, world_size, rank, device, xm

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device, None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device, None


class SadlH5TrajectoryDataset(Dataset):
    """Loads real visual trajectories (pixels + actions) from DavidSunok/SADL .h5 files."""

    def __init__(self, h5_path: str, seq_len: int = 6, img_size: int = 64, max_windows: int = 8000) -> None:
        try:
            import hdf5plugin  # noqa: F401  # registers Blosc/LZ4/Zstd HDF5 filters
        except ImportError:
            pass
        import h5py
        import numpy as np

        self.h5_path = str(h5_path)
        self.seq_len = seq_len
        self.img_size = img_size
        self._h5 = None

        with h5py.File(self.h5_path, "r") as f:
            keys = list(f.keys())
            self.pixel_key = "pixels" if "pixels" in keys else next(k for k in keys if f[k].ndim == 4)
            self.action_key = "action" if "action" in keys else next(k for k in keys if "act" in k.lower())
            n_total = int(f[self.pixel_key].shape[0])
            self.raw_act_dim = int(f[self.action_key].shape[-1])
            ep_lens = None
            for k in ("ep_len", "episode_len", "episode_lengths", "lengths"):
                if k in f:
                    ep_lens = np.asarray(f[k][:], dtype=np.int64).reshape(-1)
                    break

        starts: list[int] = []
        if ep_lens is not None and len(ep_lens) > 0:
            offset = 0
            for length in ep_lens:
                if length >= seq_len:
                    for s in range(0, int(length) - seq_len + 1, max(1, seq_len // 2)):
                        starts.append(offset + s)
                offset += int(length)
        else:
            starts = list(range(0, max(1, n_total - seq_len), max(1, seq_len // 2)))

        if len(starts) > max_windows:
            step = len(starts) / float(max_windows)
            starts = [starts[int(i * step)] for i in range(max_windows)]
        self.starts = starts

        # Deterministic projection from physical target_pos (if present in .h5) -> 768-D goal embedding
        g = torch.Generator().manual_seed(abs(hash(Path(h5_path).stem)) % (2**31))
        self.task_goal_emb = torch.nn.functional.normalize(torch.randn(768, generator=g), dim=-1)
        self.target_proj = torch.randn(2, 768, generator=g) / (2.0 ** 0.5)

    def _open(self) -> None:
        if self._h5 is None:
            try:
                import hdf5plugin  # noqa: F401
            except ImportError:
                pass
            import h5py
            self._h5 = h5py.File(self.h5_path, "r")

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        self._open()
        s = self.starts[idx]
        e = s + self.seq_len
        pix = torch.from_numpy(self._h5[self.pixel_key][s:e]).float()  # [T, H, W, 3] or [T, 3, H, W]
        if pix.ndim == 4 and pix.shape[-1] in (1, 3):
            pix = pix.permute(0, 3, 1, 2)
        if pix.max() > 1.5:
            pix = pix / 255.0
        pix = (pix - 0.5) / 0.5  # zero-center real pixels for higher encoder effective rank
        if pix.shape[-2] != self.img_size or pix.shape[-1] != self.img_size:
            pix = torch.nn.functional.interpolate(
                pix, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
            )

        act = torch.from_numpy(self._h5[self.action_key][s:e]).float()
        if act.ndim == 1:
            act = act.unsqueeze(-1)
        # Tile real actions across 35-D so there are no constant-zero dims causing NLL variance collapse
        if act.shape[-1] < 35:
            reps = (35 + act.shape[-1] - 1) // act.shape[-1]
            act = act.repeat(1, reps)[:, :35]
        elif act.shape[-1] > 35:
            act = act[:, :35]
        act = act.clamp(-1.0, 1.0)

        if "observation" in self._h5:
            obs_raw = torch.from_numpy(self._h5["observation"][s:e]).float()
            proprio = torch.zeros(self.seq_len, 12, dtype=torch.float32)
            d_obs = min(12, obs_raw.shape[-1])
            proprio[:, :d_obs] = obs_raw[:, :d_obs]
        else:
            proprio = torch.zeros(self.seq_len, 12, dtype=torch.float32)
            proprio[:, : min(12, act.shape[-1])] = act[:, : min(12, act.shape[-1])]
        if "target_pos" in self._h5:
            tpos = torch.from_numpy(self._h5["target_pos"][s]).float().reshape(-1)[:2]
            goal_emb = torch.nn.functional.normalize(self.task_goal_emb + tpos @ self.target_proj, dim=-1)
        else:
            goal_emb = self.task_goal_emb.clone()

        return {
            "img_seq": pix,
            "proprio_seq": proprio,
            "act_seq": act,
            "goal_text_emb": goal_emb,
            "subgoal_done": torch.tensor(1.0),
        }


def build_dataset(args: argparse.Namespace) -> tuple[Dataset, torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
    if args.dataset == "synthetic":
        return SyntheticTrajectoryDataset(n_samples=256, seq_len=args.seq_len, img_size=args.img_size), None, None, {}

    if args.dataset == "sadl_h5":
        if not args.h5_path or not Path(args.h5_path).is_file():
            raise FileNotFoundError(f"Please provide a valid --h5-path (got: {args.h5_path!r})")
        return SadlH5TrajectoryDataset(args.h5_path, seq_len=args.seq_len, img_size=args.img_size), None, None, {}

    if args.dataset == "libero":
        from ami_jepa import _paths  # noqa: F401
        from dataset import LiberoMultiStrideDataset, SigLIPEmbedder, load_four_suite_corpus  # type: ignore

        siglip = SigLIPEmbedder(device="cuda" if torch.cuda.is_available() else "cpu")
        if hasattr(siglip, "build_lexical_action_subspace"):
            w_lex, u_act = siglip.build_lexical_action_subspace()
        else:
            w_lex, u_act = None, None
        corpus = load_four_suite_corpus(
            siglip=siglip,
            train_demos_per_task=args.train_demos,
            extra_data_root=args.libero_root,
        )
        raw_ds = LiberoMultiStrideDataset(
            corpus["train_episodes"],
            text_emb_map=corpus["text_emb_map"],
            window_frames=args.seq_len,
            samples_per_epoch=max(4096, args.steps * args.batch_size),
        )
        img_size = args.img_size
        episodes = corpus["train_episodes"]
        text_emb_map = corpus["text_emb_map"]
        seq_len = args.seq_len

        # Group episodes by task instruction for uniform task-balanced sampling
        task_to_eps: dict[str, list[Any]] = {}
        for ep in episodes:
            task_to_eps.setdefault(ep.instruction, []).append(ep)
        task_keys = list(task_to_eps.keys())

        class LiberoAdapter(Dataset):
            def __len__(self) -> int:
                return len(raw_ds)

            def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
                import numpy as np

                # Sample task uniformly, then demo uniformly (prevents under-training any single task)
                t_key = task_keys[np.random.randint(0, len(task_keys))]
                t_eps = task_to_eps[t_key]
                ep = t_eps[np.random.randint(0, len(t_eps))]
                L = len(ep.actions)
                # Multi-stride tempo augmentation weighted toward eval replan_every=5
                stride = int(np.random.choice([2, 5, 5, 8]))
                # Allow t0 all the way to L - stride - 1 so the tail drop/gripper-release phase is ALWAYS covered!
                max_start = max(1, L - stride - 1)
                t0 = int(np.random.randint(0, max_start))
                frame_idxs = [min(t0 + k * stride, L - 1) for k in range(seq_len)]

                pix = (torch.from_numpy(ep.agentview[frame_idxs]).float() / 255.0 - 0.5) / 0.5
                wr = (torch.from_numpy(ep.wrist[frame_idxs]).float() / 255.0 - 0.5) / 0.5
                s_pix = (torch.from_numpy(ep.agentview[0]).float() / 255.0 - 0.5) / 0.5
                s_wr = (torch.from_numpy(ep.wrist[0]).float() / 255.0 - 0.5) / 0.5

                if pix.shape[-2] != img_size or pix.shape[-1] != img_size:
                    pix = torch.nn.functional.interpolate(pix, size=(img_size, img_size), mode="bilinear", align_corners=False)
                    wr = torch.nn.functional.interpolate(wr, size=(img_size, img_size), mode="bilinear", align_corners=False)
                    s_pix = torch.nn.functional.interpolate(s_pix.unsqueeze(0), size=(img_size, img_size), mode="bilinear", align_corners=False)[0]
                    s_wr = torch.nn.functional.interpolate(s_wr.unsqueeze(0), size=(img_size, img_size), mode="bilinear", align_corners=False)[0]

                act_chunks, prev_chunks = [], []
                for fi in frame_idxs:
                    ch = raw_ds._resample_action_chunk(ep.actions, fi, stride, 5)
                    act_chunks.append(ch.reshape(-1))
                    if fi - stride >= 0:
                        pch = raw_ds._resample_action_chunk(ep.actions, fi - stride, stride, 5)
                    else:
                        pch = np.zeros((5, 7), dtype=np.float32)
                        avail = min(fi, 5)
                        if avail > 0:
                            pch[-avail:] = ep.actions[fi - avail : fi]
                    prev_chunks.append(pch.reshape(-1))

                return {
                    "img_seq": pix,
                    "wrist_seq": wr,
                    "proprio_seq": torch.from_numpy(ep.proprio[frame_idxs]).float(),
                    "act_seq": torch.from_numpy(np.stack(act_chunks, axis=0)).float(),
                    "prev_act_seq": torch.from_numpy(np.stack(prev_chunks, axis=0)).float(),
                    "start_img": s_pix,
                    "start_wrist": s_wr,
                    "start_proprio": torch.from_numpy(ep.proprio[0]).float(),
                    "ep_frac": torch.tensor(float(t0) / float(max(1, L - 1)), dtype=torch.float32),
                    "goal_text_emb": text_emb_map[ep.instruction].float(),
                    "subgoal_done": torch.tensor(float(t0 >= 0.85 * (L - 1)), dtype=torch.float32),
                }

        meta = {
            "proprio_mean": corpus.get("proprio_mean"),
            "proprio_std": corpus.get("proprio_std"),
        }
        return LiberoAdapter(), w_lex, u_act, meta

    raise ValueError(f"Unsupported dataset: {args.dataset}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scalable DDP + bf16 trainer for AMI-JEPA")
    parser.add_argument("--dataset", choices=["synthetic", "sadl_h5", "libero"], default="synthetic")
    parser.add_argument("--h5-path", type=str, default="", help="Path to DavidSunok/SADL .h5 dataset (for --dataset sadl_h5)")
    parser.add_argument("--libero-root", type=str, default="./data/libero", help="Root directory containing LIBERO HDF5 suites")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="small")
    parser.add_argument("--backbone", type=str, default="fast_cnn")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=6)
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--train-demos", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--xla", action="store_true", help="Run on Google Cloud / Colab / Kaggle TPU via torch_xla")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--auto-resume", action="store_true", help="Automatically resume from latest ckpt_step_*.pt in --out-dir")
    parser.add_argument("--out-dir", type=str, default="./runs_ami")
    args = parser.parse_args()

    rank, world_size, local_rank, device, xm = setup_distributed(use_xla=args.xla)
    is_main = rank == 0
    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    ds, w_lex, u_act, ds_meta = build_dataset(args)
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=True,
        num_workers=0 if args.dataset in ("synthetic", "sadl_h5") else 4,
        pin_memory=(device.type == "cuda"),
    )

    cfg = PRESETS[args.preset]
    model = AMIJEPAAgent(
        embed_dim=cfg["embed_dim"],
        macro_dim=cfg["macro_dim"],
        mem_layers=cfg["mem_layers"],
        mem_heads=cfg["mem_heads"],
        backbone=args.backbone,
        freeze_backbone=args.freeze_backbone,
        w_lex=w_lex,
        u_act=u_act,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    start_step = 0
    resume_path = ""
    # If --auto-resume is set, prefer the latest checkpoint already saved in out_dir
    if args.auto_resume and out_dir.is_dir():
        ckpts = sorted(
            out_dir.glob("ckpt_step_*.pt"),
            key=lambda p: int(p.stem.split("_")[-1]) if p.stem.split("_")[-1].isdigit() else -1,
        )
        if ckpts:
            resume_path = str(ckpts[-1])
    if not resume_path and args.resume:
        resume_path = args.resume

    if resume_path and Path(resume_path).is_file():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        if not missing and not unexpected and "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except Exception:
                pass
        start_step = int(ckpt.get("step", 0))
        if is_main:
            print(f"[Resume] Loaded checkpoint from {resume_path} at step {start_step} (missing={len(missing)}, unexpected={len(unexpected)})")

    if world_size > 1 and not args.xla:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    raw_model: AMIJEPAAgent = model.module if isinstance(model, DDP) else model
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    log_every = args.log_every if args.log_every > 0 else max(1, min(50, args.steps // 5))

    if is_main:
        n_total = sum(p.numel() for p in raw_model.parameters())
        n_train = sum(p.numel() for p in trainable_params)
        print(
            f"[AMI-JEPA] preset={args.preset} backbone={args.backbone} device={device} "
            f"world_size={world_size} bf16={use_bf16} params={n_train:,}/{n_total:,}"
        )

    metrics_path = out_dir / "metrics.jsonl"
    data_iter = iter(loader)
    epoch = 0
    t_start = time.perf_counter()

    for step in range(start_step + 1, args.steps + 1):
        try:
            batch = next(data_iter)
        except StopIteration:
            epoch += 1
            if sampler is not None:
                sampler.set_epoch(epoch)
            data_iter = iter(loader)
            batch = next(data_iter)

        lr_now = cosine_lr(step - 1, args.steps, args.lr, min(args.warmup_steps, max(1, args.steps // 5)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        img_seq = batch["img_seq"].to(device, non_blocking=True)
        wrist_seq = batch["wrist_seq"].to(device, non_blocking=True) if "wrist_seq" in batch else None
        proprio_seq = batch["proprio_seq"].to(device, non_blocking=True)
        act_seq = batch["act_seq"].to(device, non_blocking=True)
        prev_act_seq = batch["prev_act_seq"].to(device, non_blocking=True) if "prev_act_seq" in batch else None
        start_img = batch["start_img"].to(device, non_blocking=True) if "start_img" in batch else None
        start_wrist = batch["start_wrist"].to(device, non_blocking=True) if "start_wrist" in batch else None
        start_proprio = batch["start_proprio"].to(device, non_blocking=True) if "start_proprio" in batch else None
        ep_frac = batch["ep_frac"].to(device, non_blocking=True) if "ep_frac" in batch else None
        goal_emb = batch["goal_text_emb"].to(device, non_blocking=True)
        done_lbl = batch["subgoal_done"].to(device, non_blocking=True)

        should_log = (step == 1 or step % log_every == 0 or step == args.steps)
        optimizer.zero_grad(set_to_none=True)
        if args.xla:
            out = raw_model.training_step_losses(
                img_seq, proprio_seq, act_seq, goal_emb,
                subgoal_done_label=done_lbl,
                update_episodic=False,
                compute_rank=should_log,
                wrist_seq=wrist_seq,
                prev_act_seq=prev_act_seq,
                start_img=start_img,
                start_wrist=start_wrist,
                start_proprio=start_proprio,
                ep_frac=ep_frac,
            )
            loss = out["loss"]
            loss.backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            xm.optimizer_step(optimizer, barrier=True)
        else:
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                out = raw_model.training_step_losses(
                    img_seq, proprio_seq, act_seq, goal_emb,
                    subgoal_done_label=done_lbl,
                    update_episodic=True,
                    compute_rank=should_log,
                    wrist_seq=wrist_seq,
                    prev_act_seq=prev_act_seq,
                    start_img=start_img,
                    start_wrist=start_wrist,
                    start_proprio=start_proprio,
                    ep_frac=ep_frac,
                )
                loss = out["loss"]
            loss.backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            optimizer.step()

        if is_main and should_log:
            grad_norm = float(grad_norm_t.item())
            rec = {
                "step": step,
                "lr": lr_now,
                "loss": float(loss.item()),
                "l1_sadl": float(out["l1_sadl"].item()),
                "l2_sadl": float(out["l2_sadl"].item()),
                "wm_loss": float(out["wm_loss"].item()),
                "critic_loss": float(out["critic_loss"].item()),
                "action_mae": float(out["action_mae"].item()),
                "z_eff_rank": float(out["z_eff_rank"].item()),
                "grad_norm": grad_norm,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  step {step:4d}/{args.steps} | loss={rec['loss']:.4f} | "
                f"wm={rec['wm_loss']:.3f} | cr={rec['critic_loss']:.3f} | "
                f"mae={rec['action_mae']:.3f} | rank={rec['z_eff_rank']:.1f} | "
                f"gnorm={grad_norm:.2f}"
            )

        if is_main and (step % args.save_every == 0 or step == args.steps):
            ckpt_file = out_dir / f"ckpt_step_{step}.pt"
            state_to_save = {
                "step": step,
                "args": vars(args),
                "model": {k: v.cpu() for k, v in raw_model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "proprio_mean": ds_meta.get("proprio_mean"),
                "proprio_std": ds_meta.get("proprio_std"),
            }
            torch.save(state_to_save, ckpt_file)
            print(f"  [Saved] {ckpt_file}")

    if world_size > 1 and not args.xla:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
