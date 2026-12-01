#!/usr/bin/env python3
"""Generate final publication-grade figures for V2 (Overtrained 0.6B + Soup)
and V3/V3b (True Puro-2B Bugfix Recovery & Head-to-Head Verification)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_v3_2b_figure(res_dir: Path):
    curves = json.loads((res_dir / "v2_v3_full_curves.json").read_text())["2b"]
    eval_dir = res_dir / "eval_v2v3"
    e_dn = json.loads((eval_dir / "eval_v3_2b_dense_2k5.json").read_text())
    e_v1 = json.loads((eval_dir / "eval_v3_2b_moe_v1_2k5.json").read_text())
    e_fx = json.loads((eval_dir / "eval_v3b_2b_moe_fixed_2k5.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)

    # Panel A: True Puro-2B Validation Loss Curve (250..4750)
    ax = axes[0, 0]
    its = sorted(int(k) for k in curves["val_moe_fixed"])
    toks = [it * 512 * 4096 / 1e9 for it in its]
    ax.plot(toks, [curves["val_dense"][str(i)] for i in its], "--o", color="#1f2937", lw=2.1, ms=4,
            label=f"2B Dense FP8 ({curves['dense_med_ms']/1000:.2f} s/it)")
    ax.plot(toks, [curves["val_moe_v1"][str(i)] for i in its], ":s", color="#dc2626", lw=2.0, ms=4,
            label=f"2B MoE v1 Pre-Fix ({curves['moe_v1_med_ms']/1000:.2f} s/it)")
    ax.plot(toks, [curves["val_moe_fixed"][str(i)] for i in its], "-^", color="#059669", lw=2.4, ms=5,
            label=f"2B MoE FIXED ({curves['moe_fixed_med_ms']/1000:.2f} s/it, -13.7%)")
    ax.set_xlabel("Training Tokens (B, Full 1.445T Phase 1)")
    ax.set_ylabel("Validation LM Loss (nats)")
    ax.set_title("(a) True Puro-2B (28L/2048H Untied) Head-to-Head Loss", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel B: Gradient Norm Detachment & Recovery
    ax = axes[0, 1]
    gws = sorted(int(k) for k in curves["grad_norm_250w"])
    gtoks = [w * 512 * 4096 / 1e9 for w in gws]
    ax.plot(gtoks, [curves["grad_norm_250w"][str(w)]["dense"] for w in gws], "--o", color="#1f2937", lw=2.0, ms=4, label="2B Dense FP8")
    ax.plot(gtoks, [curves["grad_norm_250w"][str(w)]["moe_v1"] for w in gws], ":s", color="#dc2626", lw=2.0, ms=4, label="2B MoE v1 (Pre-Fix Norm Drift)")
    ax.plot(gtoks, [curves["grad_norm_250w"][str(w)]["moe_fixed"] for w in gws], "-^", color="#059669", lw=2.3, ms=5, label="2B MoE FIXED (Per-Expert Hyperball)")
    ax.set_ylim(0.2, 1.5)
    ax.set_xlabel("Training Tokens (B)")
    ax.set_ylabel("250-Step Mean Gradient Norm")
    ax.set_title("(b) Gradient Norm Detachment (v1) vs Clean Decay (FIXED)", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel C: Per-Expert fc2 Frobenius Norm Drift @ iter 2,500
    ax = axes[1, 0]
    layers = ["Layer 0", "Layer 14", "Layer 27"]
    x = np.arange(len(layers))
    w = 0.34
    pre_ratio = [1.5846, 1.2038, 1.2824]
    fix_ratio = [1.00251, 1.00183, 1.00156]
    b1 = ax.bar(x - w/2, pre_ratio, w, color="#dc2626", alpha=0.85, label="2B MoE v1 (main_param attr dropped)")
    b2 = ax.bar(x + w/2, fix_ratio, w, color="#059669", alpha=0.90, label="2B MoE FIXED (per-expert sphere locked)")
    ax.axhline(1.0, color="#6b7280", ls="--", lw=1.2, label="Exact Sphere Invariance (1.000×)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.015, f"{h:.3f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_ylim(0.95, 1.72)
    ax.set_ylabel("Max / Min Expert fc2 Frobenius Norm Ratio")
    ax.set_title("(c) Per-Expert Hyperball Sphere Invariance @ iter 2,500", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.2)

    # Panel D: 8-Benchmark Mini-Puro @ iter 2,500 (5.24B tok)
    ax = axes[1, 1]
    bkeys = [
        ("arc_easy", "acc_norm", "ARC-E"),
        ("arc_challenge", "acc_norm", "ARC-C"),
        ("hellaswag", "acc_norm", "HellaSwag"),
        ("lambada_openai", "acc", "LAMBADA"),
        ("piqa", "acc_norm", "PIQA"),
        ("winogrande", "acc", "WinoG"),
        ("mmlu", "acc", "MMLU"),
        ("ceval", "acc", "C-Eval"),
    ]
    xb = np.arange(len(bkeys))
    wb = 0.26
    s_dn = [e_dn["tasks"][k][m]*100 for k, m, _ in bkeys]
    s_v1 = [e_v1["tasks"][k][m]*100 for k, m, _ in bkeys]
    s_fx = [e_fx["tasks"][k][m]*100 for k, m, _ in bkeys]
    ax.bar(xb - wb, s_dn, wb, color="#374151", label=f"2B Dense FP8 (Avg-8: {e_dn['avg_all']*100:.2f}%)")
    ax.bar(xb,      s_v1, wb, color="#dc2626", alpha=0.80, label=f"2B MoE v1 (Avg-8: {e_v1['avg_all']*100:.2f}%)")
    ax.bar(xb + wb, s_fx, wb, color="#059669", label=f"2B MoE FIXED (Avg-8: {e_fx['avg_all']*100:.2f}%, 7/8 wins)")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, _, lbl in bkeys], fontsize=8.5, rotation=15)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(d) True Puro-2B 8-Benchmark Mini-Puro @ 5.24B Tokens", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.0)

    plt.tight_layout()
    out = res_dir / "v3_2b_bugfix_and_h2h.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def make_v2_0b6_figure(res_dir: Path):
    curves = json.loads((res_dir / "v2_v3_full_curves.json").read_text())["0b6_nemotron"]
    eval_dir = res_dir / "eval_v2v3"

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=160)

    # Panel A: 0.6B Head-to-Head Val Loss on Full 1.445T Nemotron
    ax = axes[0]
    its_d = sorted(int(k) for k in curves["val_dense"])
    its_m = sorted(int(k) for k in curves["val_moe"])
    ax.plot([i*512*4096/1e9 for i in its_d], [curves["val_dense"][str(i)] for i in its_d],
            "--o", color="#1f2937", lw=2.0, ms=4, label=f"0.6B Dense ({curves['dense_med_ms']/1000:.2f} s/it)")
    ax.plot([i*512*4096/1e9 for i in its_m], [curves["val_moe"][str(i)] for i in its_m],
            "-^", color="#059669", lw=2.2, ms=4.5, label=f"0.6B MoE k=2 ({curves['moe_med_ms']/1000:.2f} s/it, -9.2%)")
    ax.set_xlabel("Training Tokens (B, Full 1.445T Phase 1)")
    ax.set_ylabel("Validation LM Loss (nats)")
    ax.set_title(f"(a) V2 0.6B Overtrained Val Curve (MoE wins {curves['wins']})", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel B: 8-Benchmark Progression (0.6B MoE vs 0.6B Dense vs 2B Dense @ 10.5B)
    ax = axes[1]
    moe_pts = []
    for step, fname in [(2500, "eval_v2_0b6_moe_2k5.json"), (5000, "eval_v2_0b6_moe_5k.json"),
                        (7500, "eval_v2_0b6_moe_7k5.json"), (10000, "eval_v2_0b6_moe_10k.json"),
                        (12500, "eval_v2_0b6_moe_12k5.json"), (15000, "eval_v2_0b6_moe_15k.json")]:
        fp = eval_dir / fname
        if fp.exists():
            d = json.loads(fp.read_text())
            moe_pts.append((step*512*4096/1e9, d["avg_all"]*100))
    dn_pts = []
    for step, fname in [(2500, "eval_v2_0b6_dense_2k5.json"), (5000, "eval_v2_0b6_dense_5k.json"),
                        (7500, "eval_v2_0b6_dense_7k5.json"), (10000, "eval_v2_0b6_dense_10k.json")]:
        fp = eval_dir / fname
        if fp.exists():
            d = json.loads(fp.read_text())
            dn_pts.append((step*512*4096/1e9, d["avg_all"]*100))
    e_2b_dn = json.loads((eval_dir / "eval_v3_2b_dense_5k.json").read_text())
    ax.plot([p[0] for p in dn_pts], [p[1] for p in dn_pts], "--o", color="#1f2937", lw=2.0, ms=5, label="0.6B Dense (377M non-emb)")
    ax.plot([p[0] for p in moe_pts], [p[1] for p in moe_pts], "-^", color="#059669", lw=2.3, ms=5.5, label="0.6B MoE k=2 (220M active)")
    ax.axhline(e_2b_dn["avg_all"]*100, color="#2563eb", ls=":", lw=1.8, label=f"2B Dense @ 10.5B ({e_2b_dn['avg_all']*100:.2f}%)")
    ax.set_xlabel("Training Tokens (B)")
    ax.set_ylabel("8-Benchmark Mini-Puro Avg (%)")
    ax.set_title("(b) 8-Bench Trajectory: 0.6B MoE @ 31.5B > 2B Dense", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2)

    # Panel C: Checkpoint Soup Compatibility on MoE
    ax = axes[2]
    e15 = json.loads((eval_dir / "eval_v2_0b6_moe_15k.json").read_text())
    es2 = json.loads((eval_dir / "eval_v2_0b6_moe_soup2.json").read_text())
    es3 = json.loads((eval_dir / "eval_v2_0b6_moe_soup3.json").read_text())
    metrics = [
        ("Avg-8", e15["avg_all"]*100, es2["avg_all"]*100, es3["avg_all"]*100),
        ("ARC-C", e15["tasks"]["arc_challenge"]["acc_norm"]*100, es2["tasks"]["arc_challenge"]["acc_norm"]*100, es3["tasks"]["arc_challenge"]["acc_norm"]*100),
        ("WinoG", e15["tasks"]["winogrande"]["acc"]*100, es2["tasks"]["winogrande"]["acc"]*100, es3["tasks"]["winogrande"]["acc"]*100),
        ("MMLU",  e15["tasks"]["mmlu"]["acc"]*100, es2["tasks"]["mmlu"]["acc"]*100, es3["tasks"]["mmlu"]["acc"]*100),
        ("C-Eval", e15["tasks"]["ceval"]["acc"]*100, es2["tasks"]["ceval"]["acc"]*100, es3["tasks"]["ceval"]["acc"]*100),
    ]
    xm = np.arange(len(metrics))
    wm = 0.25
    ax.bar(xm - wm, [m[1] for m in metrics], wm, color="#059669", label="Single 15k (Final)")
    ax.bar(xm,      [m[2] for m in metrics], wm, color="#2563eb", label="Soup-2 (12.5k+15k)")
    ax.bar(xm + wm, [m[3] for m in metrics], wm, color="#7c3aed", alpha=0.82, label="Soup-3 (10k+12.5k+15k)")
    ax.set_xticks(xm)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8.8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(c) MoE Weight-Space Checkpoint Soup Verification", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.0)

    plt.tight_layout()
    out = res_dir / "v2_0b6_overtrained_and_soup.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    res = Path("results")
    make_v3_2b_figure(res)
    make_v2_0b6_figure(res)
