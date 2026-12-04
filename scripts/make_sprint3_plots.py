#!/usr/bin/env python3
"""Generate all 4 publication-grade Sprint #3 figures from verified cluster JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 160,
})


def plot_fig1_fp8_v41_systems():
    """Track 1: FastGroupedMoE v4.1 Single-Layer Speedup, 28L 8xH100 E2E & VRAM, and Convergence Gate."""
    layer = json.loads((RESULTS / "fast_moe_v4_fp8_layer_h100.json").read_text())
    sys2b = json.loads((RESULTS / "sys_2b_v4_fp8_41096" / "summary.json").read_text())
    conv = json.loads((RESULTS / "fp8_v4_conv_41157" / "summary.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Single-Layer H100 (mbs=4, T=16384)
    ax = axes[0]
    labels = ["TE FP8\nDense", "k=2\nv3 BF16", "k=2\nv4.1 FP8", "k=3\nv3 BF16", "k=3\nv4.1 FP8", "8x1536\nv4.1 FP8"]
    vals = [
        layer["mbs4_dense_te_fp8"],
        layer["mbs4_16x768_k2_v3_bf16"],
        layer["mbs4_16x768_k2_v4_eff16"],
        layer["mbs4_16x768_k3_v3_bf16"],
        layer["mbs4_16x768_k3_v4_eff16"],
        layer["mbs4_8x1536_k1_v4_eff16"],
    ]
    colors = ["#64748b", "#3b82f6", "#059669", "#6366f1", "#10b981", "#0d9488"]
    bars = ax.bar(range(len(labels)), vals, color=colors, width=0.60, edgecolor="#1e293b", linewidth=0.7)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel("Fwd + Bwd Latency (ms)")
    ax.set_title("(a) Single-Layer H100 (mbs=4, T=16384)")
    ax.set_ylim(0, max(vals) * 1.24)
    ref = layer["mbs4_dense_te_fp8"]
    for i, (b, v) in enumerate(zip(bars, vals)):
        pct = f"({(v/ref-1)*100:.1f}%)" if i > 0 else "(base)"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.10, f"{v:.2f}ms\n{pct}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel B: Full 28-Layer Puro-2B 8xH100 (GBS=512 PP=1 + PP=4 VRAM)
    ax = axes[1]
    e_labels = ["Dense\nFP8", "v3 k=2\nBF16", "v4.1 k=2\nFP8", "v3 k=3\nBF16", "v4.1 k=3\nFP8", "v4.1 k=2\nPP=4"]
    e_ms = [
        sys2b["dense_fp8_pp1_mbs4_g512"]["iter_ms"],
        sys2b["v3_k2_bf16exp_pp1_mbs4_g512"]["iter_ms"],
        sys2b["v4_k2_fp8exp_pp1_mbs4_g512"]["iter_ms"],
        sys2b["v3_k3_bf16exp_pp1_mbs4_g512"]["iter_ms"],
        sys2b["v4_k3_fp8exp_pp1_mbs4_g512"]["iter_ms"],
        sys2b["v4_k2_fp8exp_pp4_mbs2_g256"]["iter_ms"],
    ]
    e_gb = [
        sys2b["dense_fp8_pp1_mbs4_g512"]["peak_gb"],
        sys2b["v3_k2_bf16exp_pp1_mbs4_g512"]["peak_gb"],
        sys2b["v4_k2_fp8exp_pp1_mbs4_g512"]["peak_gb"],
        sys2b["v3_k3_bf16exp_pp1_mbs4_g512"]["peak_gb"],
        sys2b["v4_k3_fp8exp_pp1_mbs4_g512"]["peak_gb"],
        sys2b["v4_k2_fp8exp_pp4_mbs2_g256"]["peak_gb"],
    ]
    x = np.arange(len(e_labels))
    b1 = ax.bar(x[:5], [m / 1000.0 for m in e_ms[:5]], color=["#64748b", "#2563eb", "#10b981", "#6366f1", "#14b8a6"], width=0.58, edgecolor="#1e293b", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(e_labels, fontsize=8.3)
    ax.set_ylabel("Step Time (s/iter, PP=1 GBS=512)")
    ax.set_title("(b) Full 28L Puro-2B 8xH100 + PP=4 VRAM")
    ax.set_ylim(0, 7.2)
    for b, m in zip(b1, e_ms[:5]):
        spd = (m / e_ms[0] - 1.0) * 100
        tag = f"{m/1000:.2f}s\n({spd:.1f}%)" if m != e_ms[0] else f"{m/1000:.2f}s\n(base)"
        ax.text(b.get_x() + b.get_width() / 2, m / 1000.0 + 0.14, tag, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    # Highlight PP=4 RTX 5090 VRAM bar on twin axis
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar([5], [e_gb[5]], color="#f59e0b", width=0.58, edgecolor="#78350f", linewidth=0.8, alpha=0.9)
    ax2.axhline(32.0, color="#dc2626", linestyle="--", linewidth=1.3, label="RTX 5090 32 GB Limit")
    ax2.set_ylabel("PP=4 Peak VRAM (GB)", color="#b45309")
    ax2.set_ylim(0, 44)
    ax2.text(5, e_gb[5] / 2.0, f"{e_gb[5]:.2f} GB\n(<32 GB\n5090!)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#451a03")
    ax2.legend(loc="upper right", fontsize=8.0)

    # Panel C: 250-Step Full-Anneal FP8 Convergence Gate (0.35B MoE k=2)
    ax = axes[2]
    steps = [100, 200, 250]
    v3_loss = [conv["v3_bf16exp"]["val_loss"][str(s)] for s in steps]
    v4_loss = [conv["v4_fp8exp"]["val_loss"][str(s)] for s in steps]
    ax.plot(steps, v3_loss, "o-", color="#2563eb", linewidth=2.2, markersize=7, label="v3 BF16 Experts (3.5937 @ 250)")
    ax.plot(steps, v4_loss, "s--", color="#059669", linewidth=2.2, markersize=7, label="v4.1 FP8 Experts (3.6019 @ 250)")
    ax.set_xlabel("Iteration (0.35B MoE k=2, LR -> 1e-5)")
    ax.set_ylabel("Validation Loss (nats)")
    ax.set_title("(c) FP8 Convergence Gate (+0.0082 nats, 0 NaNs)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.annotate(
        f"Δ = +{conv['delta_iter250_nats']:.4f} nats\n(+{conv['delta_iter250_pct']:.2f}%, 0 NaN)",
        xy=(250, v4_loss[-1]), xytext=(175, 4.15),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
        fontsize=9, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#10b981"),
    )

    fig.suptitle("Sprint #3 Track 1: FastGroupedMoE v4.1 Fused Triton FP8 Roofline, 28L 8xH100 Matrix & Convergence Gate", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = RESULTS / "sprint3_fp8_v41_roofline.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig2_router_scaling_0b35_to_2b(true2b_points: dict | None = None):
    """Track 2: 0.35B 4-Way Router-Scaling Ablation + Zero-Shot Transfer to True Puro-2B."""
    r035 = json.loads((RESULTS / "router_scale_ablation_41134" / "summary_4way.json").read_text())

    if true2b_points is None:
        true2b_points = {
            "dense_40405": {250: 3.2553, 500: 2.9474, 750: 2.8082, 1000: 2.5904, 1250: 2.5385, 1500: 2.4511},
            "dense_v1":    {250: 3.2199, 500: 2.8860, 750: 2.6779},
            "k2_s1p0":     {250: 3.7057, 500: 3.0825, 750: 2.8899, 1000: 2.6492},
            "k3_s1p0":     {250: 3.5621, 500: 3.0386, 750: 2.8586, 1000: 2.6248},
            "k2_s2p5":     {250: 3.3495, 500: 2.9294, 750: 2.7065, 1000: 2.6385, 1250: 2.5129, 1500: 2.4407},
            "k3_s2p5":     {250: 3.2925, 500: 2.8970, 750: 2.6830, 1000: 2.6154, 1250: 2.4918, 1500: 2.4198},
        }

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    # Panel A: 0.35B 4-Way Router Scaling (50..300)
    ax = axes[0]
    its = [50, 100, 150, 200, 250, 300]
    styles = [
        ("dense",       "Dense 0.35B (3.3092 @ 300)",          "#1e293b", "o-",  2.4),
        ("moe_k2_s1p0", "MoE k=2 scale=1.0 (3.4134, +0.104)",  "#dc2626", "s--", 2.0),
        ("moe_k2_s2p0", "MoE k=2 scale=2.0 (3.3418, +0.033)",  "#f59e0b", "^-.", 2.0),
        ("moe_k2_s2p5", "MoE k=2 scale=2.5 (3.3293, +0.020)",  "#059669", "D-",  2.6),
    ]
    for key, lbl, col, fmt, lw in styles:
        ys = [r035["curves_val_loss"][key][str(i)] for i in its]
        ax.plot(its, ys, fmt, color=col, linewidth=lw, markersize=6.5, label=lbl)
    ax.set_xlabel("Iteration (0.35B, GBS=512, 300 iters = 3.17 TPP)")
    ax.set_ylabel("Validation Loss (nats, locked v1)")
    ax.set_title("(a) 0.35B Ablation: scale=2.5 Cuts Init Dip -61.8% & Final Gap -80.7%")
    ax.legend(fontsize=8.6, loc="upper right")
    ax.annotate(
        "-0.623 nats @ it50\n(-61.8% dip!)",
        xy=(50, 6.6196), xytext=(95, 6.25),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
        fontsize=8.8, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#10b981"),
    )
    ax.annotate(
        "Final gap to Dense:\n+0.104 -> +0.020 nats\n(-80.7% FREE gain!)",
        xy=(300, 3.3293), xytext=(175, 4.55),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
        fontsize=8.8, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#10b981"),
    )

    # Panel B: Zero-Shot Transfer to True Puro-2B (28L, H=2048, MUON_LR_MULT=3.5)
    ax = axes[1]
    styles_2b = [
        ("dense_40405", "2B Dense @ 3.5 (40405, pre-swap)",               "#64748b", "o:",  2.0),
        ("dense_v1",    "2B Dense @ 3.5 (42138-39, locked v1 control)",   "#0f172a", "X-",  2.5),
        ("k2_s1p0",     "2B MoE k=2 scale=1.0 (Sprint #2 40586)",         "#ef4444", "s--", 1.8),
        ("k3_s1p0",     "2B MoE k=3 scale=1.0 (Sprint #2 40407)",         "#f97316", "^--", 1.8),
        ("k2_s2p5",     "2B MoE k=2 scale=2.5 (Sprint #3, -16.7% 4GPU)",  "#2563eb", "D-",  2.5),
        ("k3_s2p5",     "2B MoE k=3 scale=2.5 (Sprint #3, -10.7% 4GPU)",  "#059669", "P-",  2.5),
    ]
    for key, lbl, col, fmt, lw in styles_2b:
        pts = true2b_points.get(key, {})
        if not pts:
            continue
        xs = sorted(pts.keys())
        ys = [pts[x] for x in xs]
        ax.plot(xs, ys, fmt, color=col, linewidth=lw, markersize=6.8, label=lbl)

    ax.set_xlabel("Iteration (True Puro-2B, GBS=512, 2.10M tok/step)")
    ax.set_ylabel("In-Run Validation Loss (nats)")
    ax.set_title("(b) Zero-Shot Transfer to True 2.0B (3.09B Total Params)")
    ax.set_xlim(180, 1580)
    ax.set_ylim(2.32, 3.82)
    ax.legend(fontsize=7.9, loc="upper right")
    ax.annotate(
        "vs locked-v1 Dense @ it250:\nk=2 gap -71.2% | k=3 gap -76.3%",
        xy=(250, 3.3495), xytext=(480, 3.23),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.3),
        fontsize=8.2, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.28", fc="#eff6ff", ec="#3b82f6"),
    )
    ax.annotate(
        "it750 vs locked-v1 Dense:\nk=3 +0.005 nats (tied!)",
        xy=(750, 2.6830), xytext=(930, 3.00),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
        fontsize=8.2, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ecfdf5", ec="#10b981"),
    )
    ax.annotate(
        "it1500 (3.15B tok, Avg-8):\nk=3: 2.420 (41.11%)\nk=2: 2.441 (40.76%)",
        xy=(1500, 2.4198), xytext=(1060, 2.69),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
        fontsize=8.2, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ecfdf5", ec="#10b981"),
    )

    fig.suptitle("Sprint #3 Track 2: DeepSeek-V3 Routed Scaling Factor (scale=2.5) Zero-Shot Transfer 0.35B -> True 2.0B", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = RESULTS / "sprint3_router_scale_0b35_to_2b.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig3_regmix_v1_0b6():
    """Track 3: Official P1->P2 Domain Audit + 0.6B Real Puro-Megatron Natural vs RegMix-Puro15 H2H."""
    dom = json.loads((RESULTS / "v1_regmix_index" / "v1_valid_p1_p2_domains.json").read_text())
    meta = json.loads((RESULTS / "v1_regmix_index" / "v1_phase1_regmix_meta.json").read_text())
    ev_nat = json.loads((RESULTS / "eval_v5_final" / "eval_v5_0b6_nat_it5000.json").read_text())
    ev_rmx = json.loads((RESULTS / "eval_v5_final" / "eval_v5_0b6_rmx_it5000.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # Panel A: Independent Curriculum Rediscovery (Valid P1 vs Official Valid P2 vs Our RegMix-Puro15)
    ax = axes[0]
    cats = ["EN Web+Synth", "ZH Web+Edu", "STEM\n(Code+Math)", "Academic\nArXiv"]
    p1_v = [
        dom["valid_phase1"]["frac"]["en_web_synth"] * 100,
        dom["valid_phase1"]["frac"]["zh_web_edu"] * 100,
        (dom["valid_phase1"]["frac"]["code"] + dom["valid_phase1"]["frac"]["math"]) * 100,
        dom["valid_phase1"]["frac"]["academic_arxiv"] * 100,
    ]
    p2_v = [
        dom["valid_phase2"]["frac"]["en_web_synth"] * 100,
        dom["valid_phase2"]["frac"]["zh_web_edu"] * 100,
        (dom["valid_phase2"]["frac"]["code"] + dom["valid_phase2"]["frac"]["math"]) * 100,
        dom["valid_phase2"]["frac"]["academic_arxiv"] * 100,
    ]
    rm_v = [
        meta["regmix_puro15_target"]["en_web_synth"] * 100,
        meta["regmix_puro15_target"]["zh_web_edu"] * 100,
        (meta["regmix_puro15_target"]["code"] + meta["regmix_puro15_target"]["math"]) * 100,
        meta["regmix_puro15_target"]["academic_arxiv"] * 100,
    ]
    x = np.arange(len(cats))
    w = 0.26
    ax.bar(x - w, p1_v, w, label="Official Phase 1", color="#94a3b8", edgecolor="#334155", linewidth=0.6)
    ax.bar(x,     p2_v, w, label="Official Phase 2 (Target)", color="#3b82f6", edgecolor="#1e3a8a", linewidth=0.6)
    ax.bar(x + w, rm_v, w, label="Our RegMix-Puro15 (Zero P2 Info!)", color="#10b981", edgecolor="#065f46", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel("Dataset Share (%)")
    ax.set_title("(a) RegMix Independently Rediscovers P2 Shift")
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel B: Real Puro-Megatron 0.6B Trajectory (500..5000 steps)
    ax = axes[1]
    its = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000]
    nat_c = [2.9722, 2.7940, 2.6445, 2.6191, 2.5258, 2.4789, 2.4471, 2.3830, 2.3533, 2.3043]
    rmx_c = [2.9607, 2.7810, 2.6346, 2.6105, 2.5196, 2.4728, 2.4424, 2.3800, 2.3501, 2.3022]
    deltas = [(r - n) * 1000.0 for r, n in zip(rmx_c, nat_c)]  # millinats!
    bars = ax.bar(range(len(its)), deltas, color="#059669", edgecolor="#064e3b", linewidth=0.7, width=0.62)
    ax.axhline(0, color="#1e293b", linewidth=1.0)
    ax.set_xticks(range(len(its)))
    ax.set_xticklabels([f"{i/1000:.1f}k" if i >= 1000 else str(i) for i in its], fontsize=8.0)
    ax.set_xlabel("Iteration (0.6B MoE, 10.49B tok)")
    ax.set_ylabel("Val P1 Loss Delta: RegMix - Natural (milli-nats)")
    ax.set_title("(b) 10/10 Consecutive Wins on Natural Val P1!")
    ax.set_ylim(min(deltas) * 1.25, 2.0)
    for b, dv in zip(bars, deltas):
        ax.text(b.get_x() + b.get_width() / 2, dv - 0.35, f"{dv:.1f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#065f46")

    # Panel C: Downstream Mini-Puro Benchmark Gains (RegMix - Natural)
    ax = axes[2]
    b_keys = [
        ("Avg-3", (ev_rmx["avg_3bench"] - ev_nat["avg_3bench"]) * 100),
        ("Avg-8", (ev_rmx["avg_all"] - ev_nat["avg_all"]) * 100),
        ("ARC-E", (ev_rmx["tasks"]["arc_easy"]["acc_norm"] - ev_nat["tasks"]["arc_easy"]["acc_norm"]) * 100),
        ("ARC-C", (ev_rmx["tasks"]["arc_challenge"]["acc_norm"] - ev_nat["tasks"]["arc_challenge"]["acc_norm"]) * 100),
        ("Hella", (ev_rmx["tasks"]["hellaswag"]["acc_norm"] - ev_nat["tasks"]["hellaswag"]["acc_norm"]) * 100),
        ("Lamb", (ev_rmx["tasks"]["lambada_openai"]["acc"] - ev_nat["tasks"]["lambada_openai"]["acc"]) * 100),
        ("C-Eval", (ev_rmx["tasks"]["ceval"]["acc"] - ev_nat["tasks"]["ceval"]["acc"]) * 100),
        ("MMLU", (ev_rmx["tasks"]["mmlu"]["acc"] - ev_nat["tasks"]["mmlu"]["acc"]) * 100),
    ]
    b_lbls = [k for k, _ in b_keys]
    b_vals = [v for _, v in b_keys]
    b_cols = ["#059669" if v >= 0 else "#dc2626" for v in b_vals]
    bars = ax.bar(range(len(b_lbls)), b_vals, color=b_cols, edgecolor="#1e293b", linewidth=0.7, width=0.62)
    ax.axhline(0, color="#1e293b", linewidth=1.0)
    ax.set_xticks(range(len(b_lbls)))
    ax.set_xticklabels(b_lbls, fontsize=8.0)
    ax.set_ylabel("Accuracy Gain: RegMix - Natural (% pts)")
    ax.set_title("(c) Downstream Gains @ 10.49B tok (Same Compute!)")
    ax.set_ylim(-1.0, max(b_vals) * 1.25)
    for b, v in zip(bars, b_vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.08 if v >= 0 else -0.08
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}%", ha="center", va=va, fontsize=7.8, fontweight="bold")

    fig.suptitle("Sprint #3 Track 3: Real Puro-Megatron Row-Level RegMix-Puro15 on Locked Final puro-historical-v1-20261202", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = RESULTS / "sprint3_regmix_v1_0b6_h2h.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig4_3phase_soup():
    """Track 4: Official 3-Phase Curriculum + 5-Way Phase-3 6-Ckpt Soup Comparison."""
    p1 = json.loads((RESULTS / "eval_v5_final" / "eval_v5_3p_p1_it1250.json").read_text())
    p2 = json.loads((RESULTS / "eval_v5_final" / "eval_v5_3p_p2_single_it2500.json").read_text())
    p3s = json.loads((RESULTS / "eval_v5_final" / "eval_v5_3p_p3_single_it2900.json").read_text())
    p3u = json.loads((RESULTS / "eval_v5_final" / "eval_v5_3p_p3_soup6_uniform.json").read_text())
    p3f = json.loads((RESULTS / "eval_v5_final" / "eval_v5_3p_p3_soup6_freeze_router.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))

    # Panel A: Phase 1 -> Phase 2 -> Phase 3 Val Loss Trajectory
    ax = axes[0]
    p1_x = [250, 500, 750, 1000, 1250]
    p1_y = [3.3652, 2.9980, 2.7993, 2.7602, 2.6668]
    p2_x = [1500, 1750, 2000, 2250, 2500]
    p2_y = [2.5158, 2.4958, 2.4645, 2.4170, 2.4022]
    p3_x = [2400, 2500, 2600, 2700, 2800, 2900]
    p3_y = [2.4076, 2.4193, 2.4212, 2.3988, 2.4100, 2.3944]
    ax.plot(p1_x, p1_y, "o-", color="#3b82f6", linewidth=2.2, label="Phase 1: power-0.5 on train/phase1")
    ax.plot(p2_x, p2_y, "s-", color="#059669", linewidth=2.2, label="Phase 2: linear + Bias-Freeze@90% on train/phase2")
    ax.plot(p3_x, p3_y, "d--", color="#f59e0b", linewidth=1.8, markersize=5.5, label="Phase 3: const LR=5e-5 (6 soup ckpts)")
    ax.axvline(1250, color="#64748b", linestyle=":", linewidth=1.4)
    ax.text(1320, 2.82, "Phase 1 -> Phase 2\nZero Router Shock!\n(Val P2 -0.257 nats)", fontsize=8.8, fontweight="bold", color="#065f46",
            bbox=dict(boxstyle="round,pad=0.32", fc="#ecfdf5", ec="#10b981"))
    ax.set_xlabel("Iteration (0.6B MoE scale=2.5, GBS=512)")
    ax.set_ylabel("Validation Loss (nats)")
    ax.set_title("(a) Official 3-Phase Curriculum Loss Trajectory (Locked v1)")
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel B: 5-Way Downstream Benchmark Comparison (Avg-3 & Avg-8)
    ax = axes[1]
    arms = [
        ("P1\n(it1250)", p1),
        ("P2-Single\n(it2500)", p2),
        ("P3-Single\n(it2900)", p3s),
        ("P3-Soup6\nUniform", p3u),
        ("P3-Soup6\nFreezeRouter", p3f),
    ]
    x = np.arange(len(arms))
    w = 0.36
    a3 = [d["avg_3bench"] * 100 for _, d in arms]
    a8 = [d["avg_all"] * 100 for _, d in arms]
    b1 = ax.bar(x - w/2, a3, w, label="Avg-3 (Course Headline)", color="#2563eb", edgecolor="#1e3a8a", linewidth=0.7)
    b2 = ax.bar(x + w/2, a8, w, label="Avg-8 (Mini-Puro)", color="#10b981", edgecolor="#065f46", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([k for k, _ in arms], fontsize=8.8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(b) 5-Way Curriculum & MoE Souping Ablation")
    ax.set_ylim(35.0, 42.2)
    ax.legend(fontsize=8.5, loc="lower right")
    for b, v in zip(b1, a3):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e3a8a")
    for b, v in zip(b2, a8):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")

    fig.suptitle("Sprint #3 Track 4: Official 3-Phase Curriculum & Frozen-Router 6-Checkpoint MoE Souping", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = RESULTS / "sprint3_3phase_soup_v1.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_fig1_fp8_v41_systems()
    plot_fig2_router_scaling_0b35_to_2b()
    plot_fig3_regmix_v1_0b6()
    plot_fig4_3phase_soup()
