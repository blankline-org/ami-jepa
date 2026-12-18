# AMI-JEPA: Unified 6-Module World-Model Architecture for 3D Robotics & Math/Science Reasoning

An open-source PyTorch implementation of Yann LeCun's **6-module Autonomous Machine Intelligence (AMI)** blueprint — combining **SADL spectral anti-collapse**, **exact `[z_start, z_t - z_start]` progress memory**, and a **Differentiable Energy Critic (System-2)** — verified across **two completely different domains** on a single Colab GPU:

1. **Part 1 — Embodied 3D Robotics (`ami_jepa/`):** **66M params, ~16.7 ms (~60 Hz)** closed-loop control in live 3D MuJoCo (`LIBERO`), reaching **`73.3% (22/30)` under heavy 4-block visual clutter** in 10k steps.
2. **Part 2 — Symbolic Math & Science Reasoning (`ami_reasoner/`):** A tiny **7.2M-param** AMI-JEPA head trained in **53.6 seconds** on top of a frozen `Qwen2.5-1.5B` (0 LLM weights modified), jumping **`34.7% → 52.0%`** on held-out **GSM8K** (`+7.3%` over `Majority@8`) and **`25.3% → 50.7%` (2.0×)** on **ARC-Challenge Science** with **zero CoT tokens generated**!

| **LIBERO-Object (4-Block Clutter) — 3/3 PERFECT** | **LIBERO-Object (4-Block Clutter) — 3/3 PERFECT** | **LIBERO-10 (Long-Horizon 2-Object)** |
| :---: | :---: | :---: |
| ![Clutter Soup](assets/clutter_soup_perfect.gif) | ![Clutter Salad Dressing](assets/clutter_dressing_perfect.gif) | ![LIBERO-10 Long-Horizon](assets/libero10_long_horizon.gif) |
| *73.3% (22/30) under live 4-block occlusion @ 16.95 ms* | *Zero-drop clutter invariance via Frozen DINOv2 + SpatialSoftmax* | *Exact `[z_start, z_t - z_start]` full-episode memory* |

---

## Key Highlights (100% Honest Benchmarks)

- **Zero-Drop Clutter Resistance (`73.3%` under 4-Block Occlusion):** Matches `open_solved_jepa` (V0)'s **clean** `LIBERO-Object` score (`73.3%`) *while 4 random distractor blocks are overlaid live onto every camera frame* — with **6× fewer training steps** (`10k` vs `60k`).
- **66M Parameters & ~16.7 ms (~60 Hz) Closed-Loop Control:** ~100× smaller and 12–18× faster than 7B VLA policies (`OpenVLA`).
- **Exact `[z_start, z_t - z_start]` Long-Horizon Memory:** Zero-initialized full-episode scene-change residual that is 100% identical between training and live evaluation, unlocking 2-object sequential tasks and stove-turning tasks in `LIBERO-10`.
- **Anti-Collapse World Model (`reacher.h5`):** Held-out effective rank `15.1`, 1/3/5-step latent rollout cosine `0.977 / 0.967 / 0.962`, clutter cosine stability `0.975`, and `33.4%` critic energy reduction under System-2 planning.

---

## Live 3D MuJoCo Benchmark Scorecard (LIBERO)

Evaluated across 10 tasks × 3 episodes (30 episodes per suite) in live headless 3D MuJoCo (`MUJOCO_GL=egl`, `replan_every=5`). All raw JSON reports are included in [`results/`](results/).

| Model | Params | Steps | Closed-Loop Latency | `LIBERO-Object` (Clean) | `LIBERO-Object` (4-Block Clutter) | `LIBERO-10` (Long-Horizon) |
|---|---:|---:|---:|---:|---:|---:|
| `open_solved_jepa` (V0)* | 15M | 60,000 | ~15 ms | `73.3%` (22/30) | `0.0%`* | `16.7%` (5/30) |
| **AMI-JEPA (Round 3 — V3 Hybrid)** | 66M | 4,000 | 17.6 ms | `66.7%` (20/30) | `63.3%` (19/30) | `10.0%` (3/30) |
| **AMI-JEPA (Round 6 — V6 Full-Tail)** | 66M | 10,000 | **16.7 ms** | `66.7%` (20/30) | **`73.3%` (22/30)** | **`13.3%` (4/30)** |
| *Reference: Diffusion Policy / Octo* | ~100M | — | ~50–100 ms | `85.6%` / `85.7%` | — | `48.5%` / `51.1%` |
| *Reference: OpenVLA* | 7,000M | — | ~200–300 ms | `88.4%` | — | `53.7%` |

*\*`open_solved_jepa` V0 published reference numbers (`73.3%` Clean Object, `16.7%` LIBERO-10, `0.0%` bimanual clutter). AMI-JEPA reaches `73.3%` under 4-block visual clutter in 10k steps on 1 GPU, while larger VLA/Diffusion baselines remain ahead on clean long-horizon accuracy.*

### Held-Out Visual World-Model Verification (`reacher.h5`)

![Reacher Evaluation Dashboard](assets/reacher_eval_dashboard.png)

Full metrics in [`results/reacher_eval_report.json`](results/reacher_eval_report.json):
- **Held-out Effective Rank (SADL):** `15.1` (zero collapse)
- **1 / 3 / 5-Step Latent Rollout Cosine:** `0.9773` / `0.9669` / `0.9623`
- **INTACT Physical-Intent Action MAE:** `0.0306`
- **4-Block Clutter Cosine Stability:** `0.9754`
- **System-2 Planning Critic Energy Drop:** `-33.44%` (`0.5506 → 0.3665`)

---

## Part 2 — Math & Science Reasoning (`ami_reasoner/`: GSM8K & ARC-Challenge)

Applying the **exact same 3 AMI-JEPA primitives** (**SADL anti-collapse + `[z_start, z_t - z_start]` problem-progress memory + Differentiable Energy Critic**) to continuous reasoning-step latents extracted from a **100% frozen** `Qwen/Qwen2.5-1.5B-Instruct` backbone (`7.2M` trainable params, trained in **53.6 seconds** on 1 L4 GPU on on-policy contrastive pairs):

![AMI-JEPA-Reasoner Dashboard](assets/reasoner_dashboard.png)

Evaluated strictly apples-to-apples (identical prompt, `200`-token budget, and `K=8` rollouts) on **150 held-out GSM8K** and **150 held-out ARC-Challenge** test problems. Raw report in [`results/reasoner_eval_report.json`](results/reasoner_eval_report.json):

| Benchmark (150 Held-Out Test Problems Each) | Base `Qwen2.5-1.5B` (Sys-1 Greedy) | `Majority@8` (Self-Consistency) | **AMI-JEPA-Reasoner (7.2M)** | Gain |
|---|---:|---:|---:|---:|
| **GSM8K Math** | `34.7%` | `44.7%` | **`52.0%`** *(Best-E: `47.3%`)* | **`+17.3%`** vs Sys-1 · **`+7.3%`** vs `Maj@8` |
| **ARC-Challenge Science** *(0 CoT tokens!)* | `25.3%` | — | **`50.7%`** | **`+25.4%`** (**2.0×** jump!) |
| **Held-Out Energy Separation** | — | — | **`E+ = 0.28` vs `E- = 1.52`** | **5.4×** clean separation |
| **SADL Latent Thought Effective Rank** | — | — | **`285.6` / `512`** | Zero collapse |

- **1-Click Colab Notebook:** [`ami_jepa_reasoner_colab.ipynb`](ami_jepa_reasoner_colab.ipynb)
- **Source Package:** `ami_reasoner/` (`sadl.py`, `world_model.py`, `critic.py`, `reasoner.py`, `train_reasoner.py`, `eval_reasoner.py`)

---

## Architecture: 6-Module AMI-JEPA

```text
[AgentView + Wrist Cameras] ──► (1) ClutterResistantPerception
                                    ├── Frozen DINOv2 (ViT-S/14) + Goal-Conditioned Cross-Attention
                                    ├── Trainable 16x16 SpatialSoftmax Keypoint Branch
                                    └── LayerNorm Projector + Official SADL Anti-Collapse
                                           │
                                           ▼ z_t
(2) 2-Level H-JEPA World Model ◄───────────┼───────────► (3) Causal Working Memory (SDPA)
    ├── L1 Motor Predictor                 │                 + Exact [z_start, z_t - z_start] Residual
    └── L2 Strided Macro Predictor + SADL  │                 + Vectorized Episodic Memory Bank
                                           │
                                           ▼
(4) Differentiable Energy Critic ◄─────────┼───────────► (5) Dual-Mode Actor
    (Goal Energy + Uncertainty + Barrier)  │                 ├── System-1: INTACT 4-Slot Reflex (~16 ms)
                                           │                 └── System-2: H-JEPA Gradient Planner
                                           ▼
                             (6) Executive Configurator
                         (Subgoal Checklist + Sys-1/Sys-2 Router)
```

### Repository Structure
- `ami_jepa/perception.py` — Module 1: Frozen DINOv2 + Goal-Conditioned Spatial Pooler + `16×16` SpatialSoftmax + SADL.
- `ami_jepa/world_model.py` — Module 2: 2-Level Hierarchical JEPA World Model (L1 motor + L2 macro).
- `ami_jepa/memory.py` — Module 3: FlashAttention-ready Causal Working Memory + Exact `[z_start, z_t - z_start]` Episode Memory + Vectorized Episodic Bank.
- `ami_jepa/critic.py` — Module 4: Differentiable Energy / Uncertainty / Safety Critic.
- `ami_jepa/actor.py` — Module 5: Self-contained `TangentBundleMorphism` + Dual-Mode System-1/System-2 Actor.
- `ami_jepa/configurator.py` — Module 6: Executive Configurator & System-1/2 Router.
- `ami_jepa/agent.py` — Unified `AMIJEPAAgent` with all-step (`T-1`) vectorized INTACT supervision.
- `ami_jepa/train_ami.py` — Scalable DDP / `bf16` / TPU-XLA / `--auto-resume` trainer (`synthetic`, `sadl_h5`, `libero`).
- `ami_jepa/eval_libero_mujoco.py` — Live 3D MuJoCo LIBERO evaluator with HUD GIF recorder, 4-block clutter stress test, and automatic centimeter-level failure tracing.
- `ami_jepa_free_run.ipynb` — 1-click Google Colab notebook (A100 / L4 / T4).

---

## Quickstart (1-Click Colab or Local GPU)

### Option A — Google Colab (Recommended)
1. Open [`ami_jepa_free_run.ipynb`](ami_jepa_free_run.ipynb) in Google Colab (`GPU: L4 or A100 + High-RAM`).
2. Run **Cell 1 → Cell 2 → Cell 14/15** to clone dependencies, download LIBERO suites, train with `--auto-resume`, and run live 3D MuJoCo evaluations with HUD GIF recording.

### Option B — Local Linux / CUDA Machine
```bash
git clone --recursive https://github.com/vanwayplus/open_solved_jepa.git
git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git
pip install -r requirements.txt
pip install --no-deps -e ./LIBERO

# Train AMI-JEPA on 40-task LIBERO
python ami_jepa/train_ami.py \
  --dataset libero --libero-root ./data/libero \
  --preset base --backbone vit_small_patch14_dinov2.lvd142m --freeze-backbone \
  --train-demos 45 --lr 1e-4 --steps 10000 --batch-size 64 --auto-resume \
  --out-dir ./checkpoints/ami_jepa_v6

# Evaluate live in 3D MuJoCo (Clean + 4-Block Clutter + LIBERO-10)
PYTHONPATH=./LIBERO MUJOCO_GL=egl python ami_jepa/eval_libero_mujoco.py \
  --ckpt-dir ./checkpoints/ami_jepa_v6 --suites libero_object --clutter-blocks 4 --replan-every 5 --record-gifs
```

---

## Acknowledgements & Credits

This work builds directly on top of the open-source JEPA robotics community:
- **SADL** (`zju3dv/SADL`) — Spectral / CKA anti-collapse regularization for JEPA representations.
- **INTACT-JEPA** & **`open_solved_jepa`** (`vanwayplus/open_solved_jepa`) — Tangent-bundle action chunking & LIBERO dataset/MuJoCo evaluation utilities.
- **Yann LeCun's AMI Blueprint** (*A Path Towards Autonomous Machine Intelligence*) — Architectural inspiration for the 6-module cognitive split.
- **DINOv2** (`Meta AI`) & **SigLIP** (`Google`) — Pretrained visual and language encoders.

## License
Released under the [MIT License](LICENSE).
