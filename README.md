# AMI-JEPA: 6-Module World-Model Robotics (Work-in-Progress Research Repo)

An open-source PyTorch implementation of Yann LeCun's **6-module Autonomous Machine Intelligence (AMI)** blueprint (Clutter-Resistant Perception, 2-Level H-JEPA World Model, Causal Working Memory + `[z_start, z_t - z_start]` Episode Memory, Differentiable Energy Critic, Dual-Mode Actor, and Executive Configurator) built on top of `SADL` and `open_solved_jepa`.

> **Current Status (Honest Research Baseline):** This repository documents our early single-GPU (`10k`-step, `112px`, `3` episodes/task) prototype on LIBERO and an early hidden-state verifier prototype (`ami_reasoner/`). It is **not** yet competitive with state-of-the-art LIBERO policies (`97–99.6%` at 50 episodes/task), and is currently being scaled up (`224px`, `DINOv2-ViT-B`, 50 demos/task, 50-episode standard evaluation, and physical object-shift / `LIBERO-Pro` generalization benchmarks).

| **LIBERO-Object (4-Square AgentView Occlusion)** | **LIBERO-Object (4-Square AgentView Occlusion)** | **LIBERO-10 (Long-Horizon)** |
| :---: | :---: | :---: |
| ![Occlusion Soup](assets/clutter_soup_perfect.gif) | ![Occlusion Salad Dressing](assets/clutter_dressing_perfect.gif) | ![LIBERO-10 Long-Horizon](assets/libero10_long_horizon.gif) |
| *Sample rollout (seed 99 fixed squares on agentview)* | *Sample rollout (wrist camera unoccluded)* | *Sample 2-object sequential rollout* |

---

## Part 1 — Embodied 3D Robotics (`ami_jepa/`: LIBERO Prototype)

### Preliminary LIBERO Results vs. Published SOTA
*Note: Our V3/V6 prototype runs used **3 episodes/task (30 total)** for fast iteration (`--max-steps 520` for `libero_10`, `280` for `libero_object`), whereas standard LIBERO evaluation uses **50 episodes/task (500/suite) over 3 seeds**. The 4-square occlusion test overlays 4 fixed-seed red squares (~6% area) on `agentview` only (wrist camera untouched) and is not directly comparable to `open_solved_jepa` V0's bimanual clutter test.*

| Model | Params | Eval Protocol | `LIBERO-Object` (Clean) | `LIBERO-10` (Long) | Notes |
|---|---:|---|---:|---:|---|
| **AMI-JEPA (V3, 4k steps, 112px)** | 66M | 3 eps/task (30 total) | `66.7%` (20/30) | `10.0%` (3/30) | `63.3%` (19/30) w/ 4-sq `agentview` occlusion |
| **AMI-JEPA (V6, 10k steps, 112px)** | 66M | 3 eps/task (30 total) | `66.7%` (20/30) | `13.3%` (4/30) | `73.3%` (22/30) w/ 4-sq `agentview` occlusion (~16.7 ms) |
| `open_solved_jepa` (V0, 60k steps) | 15M | 3 eps/task | `73.3%` | `16.7%` | Reference JEPA+INTACT baseline |
| Diffusion Policy (from scratch) | — | 50 eps/task × 3 seeds | `92.5%` | `50.5%` | From OpenVLA Table 12 |
| Octo (fine-tuned) | 93M | 50 eps/task × 3 seeds | `85.7%` | `51.1%` | From OpenVLA Table 12 |
| OpenVLA | 7B | 50 eps/task × 3 seeds | `88.4%` | `53.7%` | From OpenVLA Table 12 |
| π0 (fine-tuned) | 3B | 50 eps/task | `98.8%` | `85.2%` | From OpenVLA-OFT Table I |
| OpenVLA-OFT | 7B | 50 eps/task × 3 seeds | `98.4%` | `94.5%` | From OpenVLA-OFT Table I |
| VLA-Adapter | ~0.6B | 50 eps/task | `99.2%` | `95.0%` | Small VLA SOTA (`97.3%` avg) |
| Cosmos-Policy | 2B | 50 eps/task × 3 seeds | `100.0%` | `97.6%` | NVIDIA video-world-model policy |

Raw JSON reports for V3/V6 are stored in [`results/`](results/).

### Active Research Target: Generalization Under Physical Shifts (`LIBERO-Pro` / `LIBERO-Plus`)
Standard LIBERO is nearly saturated (`97–99.6%`), yet large 3B–7B VLAs still collapse when object positions, tasks, or robot start poses change (`LIBERO-Pro` object-moved: `OpenVLA 0.0%`, `π0 0.0%`, `QuoVLA 36.0%`). Our active roadmap is:
1. Scale `AMI-JEPA` (`224px`, `DINOv2-ViT-B`, all 50 demos/task, domain randomization, 40k+ steps) to `90%+` under the **standard 50-episode/task** LIBERO protocol.
2. Benchmark directly on physical object-position shifts, lighting/background perturbations (`LIBERO-Plus` / `LIBERO-Pro`), and log exact **FLOPs per executed action** (`FlopCounterMode`).

### Held-Out Visual World-Model Diagnostics (`reacher.h5`)
![Reacher Evaluation Dashboard](assets/reacher_eval_dashboard.png)

Metrics in [`results/reacher_eval_report.json`](results/reacher_eval_report.json): held-out SADL effective rank `15.1`, 1/3/5-step rollout cosine `0.9773 / 0.9669 / 0.9623`, INTACT physical-intent action MAE `0.0306`, 4-square cosine stability `0.9754`. *(Note: identity/copy baseline and independent critic verification remain to be added.)*

---

## Part 2 — Experimental Hidden-State Reasoner (`ami_reasoner/` — WIP)

`ami_reasoner/` is an **early work-in-progress** prototype testing a 7.2M-param SADL JEPA + Energy Critic head on top of frozen `Qwen/Qwen2.5-1.5B-Instruct` hidden states (150-problem pilot splits in [`results/reasoner_eval_report.json`](results/reasoner_eval_report.json)).

> **Important Baseline Caveat:** Our initial `eval_reasoner.py` used a raw non-chat prompt capped at 200 tokens, causing plain `Qwen2.5-1.5B-Instruct` to score only `34.7%` on GSM8K and `25.3%` (chance) on ARC-Challenge — far below Qwen's published scores (`73.2%` GSM8K, `54.7%` ARC-C) when prompted properly with its `chat_template`. Therefore, the `52.0%` / `50.7%` pilot numbers do **not** yet beat a properly prompted plain model, and still require a proper `chat_template` evaluation + plain MLP probe ablation before drawing conclusions.

---

## Architecture & Repository Structure

- `ami_jepa/perception.py` — Frozen DINOv2 + Goal-Conditioned Spatial Pooler + `SpatialSoftmax2D` + SADL.
- `ami_jepa/world_model.py` — 2-Level Hierarchical JEPA World Model (L1 motor + L2 macro).
- `ami_jepa/memory.py` — Causal Transformer Working Memory + `[z_start, z_t - z_start]` Episode Memory + Vectorized Episodic Bank.
- `ami_jepa/critic.py` — Differentiable Energy / Uncertainty / Safety Critic.
- `ami_jepa/actor.py` — Self-contained `TangentBundleMorphism` + Dual-Mode System-1/System-2 Actor.
- `ami_jepa/configurator.py` — Executive Configurator & System-1/2 Router.
- `ami_jepa/agent.py`, `train_ami.py`, `eval_libero_mujoco.py` — Unified agent, DDP/`bf16`/`--auto-resume` trainer, and headless MuJoCo evaluator.
- `ami_jepa_free_run.ipynb` — Google Colab notebook for robotics experiments.
- `ami_reasoner/` & `ami_jepa_reasoner_colab.ipynb` — WIP reasoning verifier prototype.

---

## Acknowledgements & License
Built on top of open-source work from **SADL** (`zju3dv/SADL`), **INTACT-JEPA** / **`open_solved_jepa`** (`vanwayplus/open_solved_jepa`), **DINOv2** (Meta AI), **SigLIP** (Google), and **LIBERO**. Released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
