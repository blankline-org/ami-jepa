"""Apples-to-Apples Held-Out Benchmark Evaluator on GSM8K (Math) + ARC-Challenge (Science).

Compares on the exact same held-out test problems:
  1. Base LLM (System-1 Greedy)
  2. Base LLM + Majority Vote (Self-Consistency, K candidates, no Critic)
  3. AMI-JEPA System-2 (SADL JEPA World Model + Differentiable Energy Critic selection)
  4. AMI-JEPA System-2 Energy-Weighted Vote (combines Critic Energy with consensus)

Saves `reasoner_eval_report.json` and a 3-panel `reasoner_dashboard.png` directly to `--out-dir`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ami_reasoner import AMIJEPAReasoner, encode_reasoning_steps
from ami_reasoner.train_reasoner import parse_gsm8k_answer, split_reasoning_steps, pad_batch


def parse_arc_choice(text: str, valid_labels: list[str]) -> str | None:
    m = re.findall(r"(?:Final Answer|Answer|choice is)\s*[:\-]?\s*\(?([A-E1-5])\)?", text, flags=re.IGNORECASE)
    for c in reversed(m):
        if c.upper() in valid_labels:
            return c.upper()
    m2 = re.findall(r"\b([A-E])\b", text)
    for c in reversed(m2):
        if c.upper() in valid_labels:
            return c.upper()
    return None


@torch.no_grad()
def eval_gsm8k(
    llm: Any,
    tokenizer: Any,
    reasoner: AMIJEPAReasoner,
    device: torch.device,
    n_eval: int = 100,
    k_cands: int = 6,
) -> dict[str, Any]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    n_eval = min(n_eval, len(ds))

    s1_ok = maj_ok = jepa_ok = ew_ok = 0
    e_correct, e_wrong = [], []

    print(f"\n=== Evaluating GSM8K Held-Out Test ({n_eval} problems, K={k_cands}) ===")
    for i in range(n_eval):
        prob = ds[i]["question"].strip()
        gold = parse_gsm8k_answer(ds[i]["answer"])
        prompt = (
            "Solve the following math problem step by step. End your final line with '#### <number>'.\n\n"
            f"Question: {prob}\nSolution:\n"
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=320).to(device)
        p_len = inputs["input_ids"].shape[1]

        # 1. System-1 Greedy
        g_out = llm.generate(**inputs, max_new_tokens=200, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        g_txt = tokenizer.decode(g_out[0][p_len:], skip_special_tokens=True).strip()
        g_ans = parse_gsm8k_answer(g_txt)
        if g_ans == gold:
            s1_ok += 1

        # 2. Sample K candidates (include greedy as cand 0 + K-1 sampled)
        s_out = llm.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            num_return_sequences=max(1, k_cands - 1),
            pad_token_id=tokenizer.eos_token_id,
        )
        cand_texts = [g_txt] + [tokenizer.decode(seq[p_len:], skip_special_tokens=True).strip() for seq in s_out]
        cand_ans = [parse_gsm8k_answer(t) for t in cand_texts]

        # Majority vote baseline
        valid_a = [a for a in cand_ans if a is not None]
        maj_ans = Counter(valid_a).most_common(1)[0][0] if valid_a else None
        if maj_ans == gold:
            maj_ok += 1

        # 3. AMI-JEPA System-2 Energy Critic scoring
        h_list = [encode_reasoning_steps(llm, tokenizer, prob, split_reasoning_steps(t), device) for t in cand_texts]
        h_pad, m_pad = pad_batch(h_list, device)
        energies = reasoner.score_candidates(h_pad, m_pad).cpu().numpy()

        for a, e in zip(cand_ans, energies):
            if a == gold:
                e_correct.append(float(e))
            else:
                e_wrong.append(float(e))

        best_idx = int(np.argmin(energies))
        if cand_ans[best_idx] == gold:
            jepa_ok += 1

        # Energy-weighted vote (exp(-energy))
        weights = np.exp(-(energies - energies.min()))
        score_map: dict[str, float] = {}
        for a, w in zip(cand_ans, weights):
            if a is not None:
                score_map[a] = score_map.get(a, 0.0) + float(w)
        ew_ans = max(score_map.items(), key=lambda kv: kv[1])[0] if score_map else None
        if ew_ans == gold:
            ew_ok += 1

        if (i + 1) % 25 == 0 or (i + 1) == n_eval:
            print(
                f"  [{i+1:3d}/{n_eval}] Sys-1={100*s1_ok/(i+1):.1f}% | "
                f"Maj@{k_cands}={100*maj_ok/(i+1):.1f}% | "
                f"AMI-JEPA Best={100*jepa_ok/(i+1):.1f}% | "
                f"AMI-JEPA E-Vote={100*ew_ok/(i+1):.1f}%"
            )

    return {
        "n_eval": n_eval,
        "k_cands": k_cands,
        "system1_greedy_pct": round(100.0 * s1_ok / n_eval, 2),
        "majority_vote_pct": round(100.0 * maj_ok / n_eval, 2),
        "ami_jepa_best_pct": round(100.0 * jepa_ok / n_eval, 2),
        "ami_jepa_evote_pct": round(100.0 * ew_ok / n_eval, 2),
        "mean_energy_correct": round(float(np.mean(e_correct)) if e_correct else 0.0, 4),
        "mean_energy_wrong": round(float(np.mean(e_wrong)) if e_wrong else 0.0, 4),
    }


@torch.no_grad()
def eval_arc_science(
    llm: Any,
    tokenizer: Any,
    reasoner: AMIJEPAReasoner,
    device: torch.device,
    n_eval: int = 100,
) -> dict[str, Any]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    n_eval = min(n_eval, len(ds))

    s1_ok = jepa_ok = 0
    print(f"\n=== Evaluating ARC-Challenge Science Held-Out Test ({n_eval} problems) ===")
    for i in range(n_eval):
        ex = ds[i]
        q = ex["question"].strip()
        labels = [l.upper() for l in ex["choices"]["label"]]
        texts = ex["choices"]["text"]
        gold = ex["answerKey"].strip().upper()
        opts = "\n".join(f"{l}) {t}" for l, t in zip(labels, texts))
        prob = f"{q}\nChoices:\n{opts}"

        # 1. System-1 Greedy
        prompt = f"Answer this science question step by step. End with 'Final Answer: <letter>'.\n\n{prob}\nSolution:\n"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=320).to(device)
        p_len = inputs["input_ids"].shape[1]
        g_out = llm.generate(**inputs, max_new_tokens=96, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        g_txt = tokenizer.decode(g_out[0][p_len:], skip_special_tokens=True).strip()
        if parse_arc_choice(g_txt, labels) == gold:
            s1_ok += 1

        # 2. AMI-JEPA System-2 Energy Critic directly scores each science choice in latent space!
        cand_steps = [
            split_reasoning_steps(f"Let's evaluate the science concept. The best choice is {l}) {t}. Final Answer: {l}")
            for l, t in zip(labels, texts)
        ]
        h_list = [encode_reasoning_steps(llm, tokenizer, prob, st, device) for st in cand_steps]
        h_pad, m_pad = pad_batch(h_list, device)
        energies = reasoner.score_candidates(h_pad, m_pad).cpu().numpy()
        best_label = labels[int(np.argmin(energies))]
        if best_label == gold:
            jepa_ok += 1

        if (i + 1) % 25 == 0 or (i + 1) == n_eval:
            print(f"  [{i+1:3d}/{n_eval}] Sys-1 Greedy={100*s1_ok/(i+1):.1f}% | AMI-JEPA Energy={100*jepa_ok/(i+1):.1f}%")

    return {
        "n_eval": n_eval,
        "system1_greedy_pct": round(100.0 * s1_ok / n_eval, 2),
        "ami_jepa_energy_pct": round(100.0 * jepa_ok / n_eval, 2),
    }


def save_dashboard(report: dict[str, Any], out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    metrics_path = out_dir / "metrics.jsonl"
    steps, pair_accs, ranks = [], [], []
    if metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                steps.append(r["step"])
                pair_accs.append(r["pair_acc"] * 100.0)
                ranks.append(r["eff_rank"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    if steps:
        axes[0].plot(steps, pair_accs, color="#2563eb", lw=2, label="Critic Pair Acc (%)")
        axes[0].set_title("Energy Critic Training Accuracy")
        axes[0].set_xlabel("Step"); axes[0].set_ylabel("%"); axes[0].grid(alpha=0.3); axes[0].legend()

        axes[1].plot(steps, ranks, color="#16a34a", lw=2, label="SADL Eff. Rank")
        axes[1].set_title("Latent Thought Effective Rank (SADL)")
        axes[1].set_xlabel("Step"); axes[1].grid(alpha=0.3); axes[1].legend()

    g = report["gsm8k"]
    a = report["arc_challenge"]
    labels = ["GSM8K\nSys-1", "GSM8K\nMaj@K", "GSM8K\nAMI-JEPA", "ARC\nSys-1", "ARC\nAMI-JEPA"]
    vals = [
        g["system1_greedy_pct"], g["majority_vote_pct"], g["ami_jepa_evote_pct"],
        a["system1_greedy_pct"], a["ami_jepa_energy_pct"],
    ]
    colors = ["#94a3b8", "#60a5fa", "#16a34a", "#94a3b8", "#16a34a"]
    axes[2].bar(labels, vals, color=colors)
    axes[2].set_ylim(0, 100)
    axes[2].set_title("Held-Out Math & Science Benchmarks (%)")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "reasoner_dashboard.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AMI-JEPA-Reasoner on GSM8K + ARC-Challenge")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--n-gsm8k", type=int, default=100)
    parser.add_argument("--n-arc", type=int, default=100)
    parser.add_argument("--k-cands", type=int, default=6)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ckpt = torch.load(out_dir / "reasoner_ckpt.pt", map_location="cpu", weights_only=False)
    model_name = ckpt["model"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Eval] Loading frozen backbone {model_name} + AMI-JEPA-Reasoner on {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    llm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    llm.eval()

    reasoner = AMIJEPAReasoner(hidden_dim=int(ckpt["hidden_dim"]), latent_dim=int(ckpt["latent_dim"])).to(device)
    reasoner.load_state_dict(ckpt["reasoner"])
    reasoner.eval()

    gsm_res = eval_gsm8k(llm, tokenizer, reasoner, device, n_eval=args.n_gsm8k, k_cands=args.k_cands)
    arc_res = eval_arc_science(llm, tokenizer, reasoner, device, n_eval=args.n_arc)

    report = {"model": model_name, "gsm8k": gsm_res, "arc_challenge": arc_res}
    rep_path = out_dir / "reasoner_eval_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_dashboard(report, out_dir)

    print("\n================ AMI-JEPA-REASONER FINAL SCORECARD ================")
    print(f"  Backbone              : {model_name}")
    print(f"  GSM8K Sys-1 Greedy    : {gsm_res['system1_greedy_pct']:.1f}%")
    print(f"  GSM8K Majority@{args.k_cands}     : {gsm_res['majority_vote_pct']:.1f}%")
    print(f"  GSM8K AMI-JEPA Best   : {gsm_res['ami_jepa_best_pct']:.1f}%")
    print(f"  GSM8K AMI-JEPA E-Vote : {gsm_res['ami_jepa_evote_pct']:.1f}%  (E+={gsm_res['mean_energy_correct']:.2f} vs E-={gsm_res['mean_energy_wrong']:.2f})")
    print(f"  ARC-Sci Sys-1 Greedy  : {arc_res['system1_greedy_pct']:.1f}%")
    print(f"  ARC-Sci AMI-JEPA      : {arc_res['ami_jepa_energy_pct']:.1f}%")
    print("===================================================================")
    print(f"[Saved] {rep_path} & {out_dir / 'reasoner_dashboard.png'}")


if __name__ == "__main__":
    main()
