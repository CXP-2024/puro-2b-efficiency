#!/usr/bin/env python3
"""Generate all 4 publication-grade Sprint #4 figures from verified local JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
EVAL_DIR = RESULTS / "eval_s4_puro15"

plt.rcParams.update({
    "font.size": 10.2,
    "axes.titlesize": 11.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 160,
})


def load_puro15(name: str) -> dict:
    return json.loads((EVAL_DIR / f"puro15_{name}.json").read_text(encoding="utf-8"))


def task_score(data: dict, key: str) -> float:
    v = data["tasks"][key]
    if key in ("arc_challenge", "arc_easy", "hellaswag", "piqa", "social_iqa"):
        return float(v.get("acc_norm", v.get("acc"))) * 100.0
    if key in ("humaneval", "mbpp"):
        return float(v.get("pass@1", v.get("acc"))) * 100.0
    return float(v["acc"]) * 100.0


def plot_fig1_grand_knockout():
    """Fig 1: True-2B 10.49B (5k steps) 4-in-1 Grand Knockout — Val Curves, Official Puro-15 Bars, Pareto Frontier."""
    vc = json.loads((RESULTS / "s4_2b_10b_val_curves.json").read_text(encoding="utf-8"))
    runs = vc["runs"]

    dn5 = load_puro15("s4_2b_dn_nat_it5000")
    k25 = load_puro15("s4_2b_k2_4in1_it5000")
    k35 = load_puro15("s4_2b_k3_4in1_it5000")
    iso = load_puro15("s4_2b_iso35_k2_it3850")
    dn2 = load_puro15("2b_dn35_2k")
    k22 = load_puro15("v5_2b_k2_s2p5_it2000")
    k32 = load_puro15("v5_2b_k3_s2p5_it2000")

    fig, axes = plt.subplots(1, 3, figsize=(16.4, 4.9))

    # Panel (a): In-run Validation Loss Curves (iter 500..5000, zooming out cold-start 250)
    ax = axes[0]
    steps = [s for s in range(500, 5001, 250)]
    toks = [s * 2.097152 / 1000.0 for s in steps]

    dn_y = [runs["s4_2b_10b_dense_nat"]["in_run_val_loss"][str(s)] for s in steps]
    k2_y = [runs["s4_2b_10b_moe_k2_4in1"]["in_run_val_loss"][str(s)] for s in steps]
    k3_y = [runs["s4_2b_10b_moe_k3_4in1"]["in_run_val_loss"][str(s)] for s in steps]

    iso_steps = [3000, 3250, 3500, 3750, 3850]
    iso_toks = [s * 2.097152 / 1000.0 for s in iso_steps]
    iso_y = [
        runs["s4_2b_iso35_k2"]["in_run_val_loss"]["3000"],
        runs["s4_2b_iso35_k2"]["in_run_val_loss"]["3250"],
        runs["s4_2b_iso35_k2"]["in_run_val_loss"]["3500"],
        runs["s4_2b_iso35_k2"]["in_run_val_loss"]["3750"],
        runs["s4_2b_iso35_k2"]["in_run_full_val_3850"],
    ]

    ax.plot(toks, dn_y, "o-", color="#475569", lw=2.0, ms=4.2, label="Official 2B Dense (10.80 s/it, 1.00x)")
    ax.plot(toks, k2_y, "s--", color="#2563eb", lw=1.9, ms=4.0, label="2B MoE k=2 4-in-1 (9.07 s/it, -16.0%)")
    ax.plot(toks, k3_y, "D-", color="#059669", lw=2.3, ms=4.4, label="2B MoE k=3 4-in-1 (9.65 s/it, -10.6%)")
    ax.plot(iso_toks, iso_y, "^:", color="#d97706", lw=2.1, ms=5.5, label="k=2 Iso-35% Anneal (0.653x H100)")

    ax.set_xlabel("Training Tokens (B, Locked v1 Phase 1)")
    ax.set_ylabel("In-Run Natural Validation Loss (nats)")
    ax.set_title("(a) True-2B Validation Trajectory (iter 500–5,000)")
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)
    ax.annotate(
        "k=3 4-in-1: 19/19 wins\nover Dense (iter 500–5000)\nFull val: 2.1366 vs 2.1433",
        xy=(10.486, 2.1429), xytext=(1.5, 2.18),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.35, connectionstyle="arc3,rad=0.12"),
        fontsize=8.1, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.32", fc="#ecfdf5", ec="#10b981"),
    )

    # Panel (b): Official Puro-15 Finale Bar Chart (RK11, MC4, Official Avg15)
    ax = axes[1]
    models = [
        ("Dense @5k (1.00x)", dn5, "#64748b"),
        ("k=2 Iso-35% @3.85k (0.653x)", iso, "#f59e0b"),
        ("k=2 4-in-1 @5k (0.840x)", k25, "#3b82f6"),
        ("k=3 4-in-1 @5k (0.894x)", k35, "#059669"),
    ]
    groups = ["RK-11\n(Reasoning)", "MC-4\n(Math+Code)", "Official\nAvg-15"]
    x = np.arange(len(groups))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (lbl, d, col), off in zip(models, offsets):
        vals = [d["avg_puro11_rk"] * 100.0, d["avg_puro4_mc"] * 100.0, d["avg_puro15"] * 100.0]
        bars = ax.bar(x + off, vals, width=w, color=col, edgecolor="#1e293b", lw=0.65, label=lbl)
        for idx, (b, v) in enumerate(zip(bars, vals)):
            v_str = f"{v + 1e-9:.2f}"
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.75,
                v_str,
                ha="center", va="bottom", fontsize=7.2,
                fontweight="bold" if col == "#059669" else "normal",
                rotation=90 if idx != 2 else 0,
                color="#065f46" if col == "#059669" else "#1e293b",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Official Puro-2B Accuracy / Pass@1 (%)")
    ax.set_title("(b) Official Puro-15 Finale (64,464 Qs, LR→1e-5)")
    ax.set_ylim(0, 61.0)
    ax.legend(fontsize=7.7, loc="upper center", ncol=2, framealpha=0.94, columnspacing=0.9, handletextpad=0.4)
    ax.annotate(
        "k=3 4-in-1 vs Dense:\n+0.56 pp Avg15\n+1.55 pp MC-4\n(HumanEval +5.49 pp!)",
        xy=(2 + 1.5 * w, 35.10 + 3.5), xytext=(0.52, 23.8),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4, connectionstyle="arc3,rad=-0.22"),
        fontsize=7.9, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.30", fc="#ecfdf5", ec="#10b981"),
    )

    # Panel (c): Actual H100 Compute vs Official Avg-15 Pareto Frontier (Full-Anneal True-2B Checkpoints)
    ax = axes[2]
    # Exact 4xH100 GPU-hours: steps * step_time_s / 3600 * 4
    # 2k runs (4.19B): Dense 10.80 s/it -> 24.00h; k2 9.15 s/it -> 20.33h; k3 9.80 s/it -> 21.78h
    dn_pts = [(24.00, dn2["avg_puro15"] * 100.0), (60.00, dn5["avg_puro15"] * 100.0)]
    k2_pts = [(20.33, k22["avg_puro15"] * 100.0), (39.18, iso["avg_puro15"] * 100.0), (50.39, k25["avg_puro15"] * 100.0)]
    k3_pts = [(21.78, k32["avg_puro15"] * 100.0), (53.61, k35["avg_puro15"] * 100.0)]

    # Smooth log-linear dense frontier reference
    xs_line = np.linspace(19.0, 70.0, 100)
    slope = (dn_pts[1][1] - dn_pts[0][1]) / np.log(dn_pts[1][0] / dn_pts[0][0])
    ys_dense = dn_pts[0][1] + slope * np.log(xs_line / dn_pts[0][0])
    ax.plot(xs_line, ys_dense, "--", color="#94a3b8", lw=1.4, label="Dense Log-Compute Trend")

    ax.plot([p[0] for p in dn_pts], [p[1] for p in dn_pts], "o-", color="#475569", lw=2.0, ms=7.5, label="Official 2B Dense (Natural)")
    ax.plot([p[0] for p in k2_pts], [p[1] for p in k2_pts], "s-", color="#2563eb", lw=1.9, ms=7.0, label="2B MoE k=2 (v5 @2k / 4-in-1)")
    ax.plot([p[0] for p in k3_pts], [p[1] for p in k3_pts], "D-", color="#059669", lw=2.4, ms=8.0, label="2B MoE k=3 (v5 @2k / 4-in-1)")

    # Highlight iso-Avg15 compute saving horizontal arrow from k=3@5k to Dense curve
    h_dense_iso = 60.00 * np.exp((k35["avg_puro15"] * 100.0 - dn5["avg_puro15"] * 100.0) / slope)
    ax.annotate(
        "", xy=(53.61, k35["avg_puro15"] * 100.0), xytext=(h_dense_iso, k35["avg_puro15"] * 100.0),
        arrowprops=dict(arrowstyle="<->", color="#dc2626", lw=1.8),
    )
    ax.text(
        (53.61 + h_dense_iso) / 2.0, k35["avg_puro15"] * 100.0 + 0.24,
        "-22.2% H100 GPU-h\n(-35.6% est. 5090!)",
        ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#b91c1c",
    )

    # Clean non-overlapping point labels
    ax.text(25.2, dn_pts[0][1] - 0.34, "Dense 2k\n30.82%", fontsize=7.5, color="#334155")
    ax.text(21.0, k3_pts[0][1] + 0.30, "k=3 2k\n30.86%", fontsize=7.5, color="#065f46", ha="right")
    ax.annotate(
        "Iso-35% k=2\n33.18%", xy=(39.18, iso["avg_puro15"] * 100.0), xytext=(33.0, 33.75),
        arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.0),
        fontsize=7.5, fontweight="bold", color="#b45309", ha="center",
    )
    ax.annotate(
        "k=2 5k\n34.06%", xy=(50.39, k25["avg_puro15"] * 100.0), xytext=(49.5, 32.15),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.0),
        fontsize=7.5, fontweight="bold", color="#1d4ed8", ha="center",
    )
    ax.text(60.6, dn5["avg_puro15"] * 100.0 - 0.56, "Dense 5k\n34.54%", fontsize=7.5, color="#334155")
    ax.text(52.2, k35["avg_puro15"] * 100.0 + 0.24, "k=3 5k\n35.10%", fontsize=8.0, fontweight="bold", color="#065f46", ha="right")

    ax.set_xlabel("Actual 4xH100 Training Compute (GPU-hours)")
    ax.set_ylabel("Official Puro-15 Average (%)")
    ax.set_title("(c) True-2B Compute–Quality Pareto (All LR→1e-5)")
    ax.set_xlim(14.5, 72.5)
    ax.set_ylim(29.8, 36.6)
    ax.legend(fontsize=7.6, loc="lower right", framealpha=0.92)

    fig.suptitle(
        "Sprint #4 Grand Knockout: True Puro-2B (10.49B Tokens, Locked v1) — k=3 4-in-1 Sweeps Official Dense on Val Loss & Puro-15",
        fontsize=12.6, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out = RESULTS / "sprint4_2b_10b_grand_knockout.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def plot_fig2_puro15_profile():
    """Fig 2: Per-Benchmark Delta Across All 15 Official Puro-2B Tasks (2B @10.49B) + 0.6B Natural vs RegMix 4/4 Math+Code Sweep."""
    dn5 = load_puro15("s4_2b_dn_nat_it5000")
    k25 = load_puro15("s4_2b_k2_4in1_it5000")
    k35 = load_puro15("s4_2b_k3_4in1_it5000")
    b6n = load_puro15("0b6_nat_5k")
    b6r = load_puro15("0b6_rmx_5k")

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): All 15 Official Puro-2B Benchmarks — Delta vs Official 2B Dense @5,000
    ax = axes[0]
    tasks_ordered = [
        ("humaneval", "HumanEval (MC)"),
        ("boolq", "BoolQ (RK)"),
        ("mbpp", "MBPP-San (MC)"),
        ("piqa", "PIQA (RK)"),
        ("arc_challenge", "ARC-C (RK)"),
        ("math500", "MATH-500 (MC)"),
        ("bbh", "BBH-23 (RK)"),
        ("hellaswag", "HellaSwag (RK)"),
        ("arc_easy", "ARC-E (RK)"),
        ("mmlu", "MMLU (RK)"),
        ("winogrande", "WinoGrande (RK)"),
        ("mmlu_pro", "MMLU-Pro (RK)"),
        ("social_iqa", "SocialIQA (RK)"),
        ("commonsense_qa", "CSQA (RK)"),
        ("gsm8k", "GSM8K (MC)"),
    ]
    labels = [t[1] for t in tasks_ordered]
    d_k3 = [task_score(k35, k) - task_score(dn5, k) for k, _ in tasks_ordered]
    d_k2 = [task_score(k25, k) - task_score(dn5, k) for k, _ in tasks_ordered]

    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y - h / 2, d_k3, height=h, color="#059669", edgecolor="#064e3b", lw=0.6, label="k=3 4-in-1 vs Dense (Avg15: +0.56 pp, 10/15 wins)")
    ax.barh(y + h / 2, d_k2, height=h, color="#3b82f6", edgecolor="#1e3a8a", lw=0.6, alpha=0.88, label="k=2 4-in-1 vs Dense (Avg15: -0.48 pp, MC4: +0.27 pp)")
    ax.axvline(0.0, color="#1e293b", lw=1.1)

    for i, (v3, v2) in enumerate(zip(d_k3, d_k2)):
        ax.text(v3 + (0.14 if v3 >= 0 else -0.14), i - h / 2, f"{v3:+.2f}", va="center",
                ha="left" if v3 >= 0 else "right", fontsize=7.5, fontweight="bold", color="#065f46")
        ax.text(v2 + (0.14 if v2 >= 0 else -0.14), i + h / 2, f"{v2:+.2f}", va="center",
                ha="left" if v2 >= 0 else "right", fontsize=7.2, color="#1d4ed8")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(-3.4, 6.7)
    ax.set_xlabel("Accuracy / Pass@1 Delta vs Official 2B Dense @10.49B (percentage points)")
    ax.set_title("(a) True-2B @10.49B: Per-Task Delta Across All 15 Official Puro-2B Benchmarks")
    ax.legend(fontsize=8.1, loc="lower right", framealpha=0.94)

    # Panel (b): 0.6B MoE @10.49B Exact-Iso-Compute RegMix-Puro15 vs Natural (Official Puro-15 + 4/4 MC Sweep)
    ax = axes[1]
    metrics = [
        ("ARC-E", task_score(b6n, "arc_easy"), task_score(b6r, "arc_easy")),
        ("ARC-C", task_score(b6n, "arc_challenge"), task_score(b6r, "arc_challenge")),
        ("BoolQ", task_score(b6n, "boolq"), task_score(b6r, "boolq")),
        ("RK-11", b6n["avg_puro11_rk"] * 100.0, b6r["avg_puro11_rk"] * 100.0),
        ("Avg-15", b6n["avg_puro15"] * 100.0, b6r["avg_puro15"] * 100.0),
        ("GSM8K", task_score(b6n, "gsm8k"), task_score(b6r, "gsm8k")),
        ("MATH-500", task_score(b6n, "math500"), task_score(b6r, "math500")),
        ("HumanEval", task_score(b6n, "humaneval"), task_score(b6r, "humaneval")),
        ("MBPP-San", task_score(b6n, "mbpp"), task_score(b6r, "mbpp")),
        ("MC-4 Avg", b6n["avg_puro4_mc"] * 100.0, b6r["avg_puro4_mc"] * 100.0),
    ]
    x = np.arange(len(metrics))
    w = 0.36
    nat_v = [m[1] for m in metrics]
    rmx_v = [m[2] for m in metrics]
    b1 = ax.bar(x - w / 2, nat_v, width=w, color="#64748b", edgecolor="#1e293b", lw=0.6, label="0.6B MoE Natural v1 (Avg15: 30.61%)")
    b2 = ax.bar(x + w / 2, rmx_v, width=w, color="#0d9488", edgecolor="#134e4a", lw=0.6, label="0.6B MoE RegMix-Puro15 (Avg15: 31.20%, +0.59 pp)")

    for i, (vn, vr) in enumerate(zip(nat_v, rmx_v)):
        diff = vr - vn
        top = max(vn, vr)
        ax.text(
            i, top + 1.0, f"{diff:+.2f}",
            ha="center", va="bottom", fontsize=7.6,
            fontweight="bold", color="#0f766e" if diff >= 0 else "#b91c1c",
        )

    ax.axvline(4.5, color="#94a3b8", ls="--", lw=1.1)
    ax.text(2.0, 64.5, "Reasoning & Overall", ha="center", fontsize=8.5, fontweight="bold", color="#334155")
    ax.text(7.1, 41.0, "Math & Code: 4/4 SWEEP!\n(MC-4 +1.25 pp / +22% rel\nMATH 5x, MBPP +3.50 pp)", ha="center", fontsize=8.4, fontweight="bold", color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.35", fc="#f0fdfa", ec="#14b8a6"))
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("Official Puro-2B Score (%)")
    ax.set_title("(b) 0.6B @10.49B Iso-Compute: RegMix-Puro15 Beats 2B Dense@4.19B!")
    ax.set_ylim(0, 79)
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.94)

    fig.suptitle(
        "Sprint #4 Official 15-Benchmark Evaluation (Zero-Padding KV-Cache Verified 4/4 PASS): Detailed Breakdown",
        fontsize=12.6, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = RESULTS / "sprint4_puro15_benchmark_profile.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def plot_fig3_systems_cushion():
    """Fig 3: RTX 5090 Systems Safety Cushion — PP=4 <32 GB VRAM Layout Sweep (43494+44607) & Zero-Sync CUDA-Graph Cushion (43073)."""
    pp4 = json.loads((RESULTS / "sys_pp4_5090_preflight_43494" / "summary.json").read_text(encoding="utf-8"))
    sel = json.loads((RESULTS / "sys_pp4_selrec_44607" / "summary.json").read_text(encoding="utf-8"))
    cg = json.loads((RESULTS / "s4_moe_cudagraph_cushion.json").read_text(encoding="utf-8"))["cases"]

    fig, axes = plt.subplots(1, 2, figsize=(16.2, 5.1), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): PP=4 Step Time & Stage-0 Peak VRAM (<32 GB RTX 5090 Ceiling)
    ax = axes[0]
    configs = [
        ("Dense\n9991\nmbs=2", pp4["01_dense_official_9991"]["iter_ms"], pp4["01_dense_official_9991"]["peak_gb"], "#64748b"),
        ("v3 k=2\n9991\n(OOM!)", pp4["02_v3_k2_official_9991"]["iter_ms"], pp4["02_v3_k2_official_9991"]["peak_gb"], "#ef4444"),
        ("v3 k=3\n9991\n(OOM!)", pp4["04_v3_k3_official_9991"]["iter_ms"], pp4["04_v3_k3_official_9991"]["peak_gb"], "#dc2626"),
        ("v3 k=2\n8884\n(SAFE!)", pp4["09_v3_k2_bal_8884"]["iter_ms"], pp4["09_v3_k2_bal_8884"]["peak_gb"], "#059669"),
        ("v3 k=3\n7885\n(SAFE!)", pp4["13_v3_k3_bal_7885"]["iter_ms"], pp4["13_v3_k3_bal_7885"]["peak_gb"], "#10b981"),
        ("v4.1 k=2\n7885\n(SAFE!)", pp4["12_v4_k2_bal_7885"]["iter_ms"], pp4["12_v4_k2_bal_7885"]["peak_gb"], "#0ea5e9"),
        ("v4.1 k=2\n8884 m4\nsel-attn", sel["06_v4_k2_8884_mbs4_sel_attn"]["iter_ms"], sel["06_v4_k2_8884_mbs4_sel_attn"]["peak_gb"], "#f59e0b"),
    ]
    x = np.arange(len(configs))
    w = 0.36
    ms_vals = [c[1] for c in configs]
    gb_vals = [c[2] for c in configs]
    cols = [c[3] for c in configs]

    b_ms = ax.bar(x - w / 2, [m / 1000.0 for m in ms_vals], width=w, color=cols, edgecolor="#1e293b", lw=0.7, alpha=0.92, label="Step Time (s/iter, left axis)")
    ax.set_ylabel("PP=4 Step Time (s/iter, 4xH100 DP=1)", fontweight="bold")
    ax.set_ylim(0, 2.75)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in configs], fontsize=8.0)
    ax.set_title("(a) PP=4 RTX 5090 Layout Sweep: Rebalancing Fixes 32 GB OOM & Cuts Latency")

    for i, (b, m) in enumerate(zip(b_ms, ms_vals)):
        ax.text(b.get_x() + b.get_width() / 2, m / 1000.0 + 0.04, f"{m/1000:.2f}s", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    vram_cols = ["#94a3b8" if g < 32.0 else "#991b1b" for g in gb_vals]
    b_gb = ax2.bar(x + w / 2, gb_vals, width=w, color=vram_cols, edgecolor="#1e293b", lw=0.7, hatch="//", alpha=0.82, label="Stage-0 Peak VRAM (GB, right axis)")
    ax2.axhline(32.0, color="#dc2626", ls="--", lw=1.6, label="RTX 5090 32 GB Limit")
    ax2.set_ylabel("Stage-0 Peak Allocated VRAM @ DP=1 (GB)", color="#7f1d1d", fontweight="bold")
    ax2.set_ylim(0, 52)
    for b, g in zip(b_gb, gb_vals):
        y_pos = g + 0.9 if g >= 32.0 else g - 3.6
        ax2.text(
            b.get_x() + b.get_width() / 2, y_pos, f"{g:.1f}G", ha="center", va="bottom", fontsize=7.3,
            fontweight="bold", color="#991b1b" if g >= 32.0 else "#065f46",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
        )

    # Combined legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left", framealpha=0.93)

    # Panel (b): Single-Layer Zero-Sync CUDA-Graph Cushion (mbs=2 & mbs=4)
    ax = axes[1]
    cg_items = [
        ("Dense\nBF16\n(m2)", "mbs2_dense_bf16"),
        ("16x768\nk=2 v3\n(m2)", "mbs2_16x768_k2_v3_bf16"),
        ("16x768\nk=3 v3\n(m2)", "mbs2_16x768_k3_v3_bf16"),
        ("8x1536\nk=1 v4\n(m2)", "mbs2_8x1536_k1_v4_fp8"),
        ("Dense\nBF16\n(m4)", "mbs4_dense_bf16"),
        ("16x768\nk=2 v4\n(m4)", "mbs4_16x768_k2_v4_fp8"),
        ("16x768\nk=3 v4\n(m4)", "mbs4_16x768_k3_v4_fp8"),
        ("8x1536\nk=1 v4\n(m4)", "mbs4_8x1536_k1_v4_fp8"),
    ]
    xc = np.arange(len(cg_items))
    wc = 0.36
    eager = [cg[k]["eager_ms"] for _, k in cg_items]
    graph = [cg[k]["graph_ms"] for _, k in cg_items]

    ax.bar(xc - wc / 2, eager, width=wc, color="#94a3b8", edgecolor="#1e293b", lw=0.65, label="Eager Fwd+Bwd (ms)")
    ax.bar(xc + wc / 2, graph, width=wc, color="#2563eb", edgecolor="#1e3a8a", lw=0.65, label="CUDA-Graph Fwd+Bwd (0 syncs)")

    for i, ((_, k), e, g) in enumerate(zip(cg_items, eager, graph)):
        top = max(e, g)
        if "vs_dense_bf16_pct" in cg[k]:
            gg = cg[k]["graph_gain_pct"]
            vd = cg[k]["vs_dense_bf16_pct"]
            ax.text(i, top + 0.14, f"{g:.2f}ms\nCG {gg:.1f}%\n({vd:.0f}%)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1e3a8a")
        else:
            ax.text(i, top + 0.14, f"{e:.2f}ms\n(base)", ha="center", va="bottom", fontsize=7.2, color="#475569")

    ax.axvline(3.5, color="#64748b", ls=":", lw=1.3)
    ax.text(1.5, 5.55, "mbs=2 (T=8,192:\n5090 PP=4 Batch)", ha="center", fontsize=8.3, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f8fafc", ec="#cbd5e1"))
    ax.text(5.7, 7.65, "mbs=4 (T=16,384: Full Compute)", ha="center", fontsize=8.3, fontweight="bold", color="#1e3a8a",
            bbox=dict(boxstyle="round,pad=0.25", fc="#eff6ff", ec="#93c5fd"))
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in cg_items], fontsize=7.8)
    ax.set_ylabel("Single-Layer Fwd + Bwd Latency (ms)")
    ax.set_title("(b) Single-Layer Zero-Sync CUDA-Graph Cushion (Job 43073)")
    ax.set_ylim(0, 8.55)
    ax.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    fig.suptitle(
        "Sprint #4 RTX 5090 Systems Safety Cushion: Rebalanced PP=4 (<32 GB Guaranteed) & Zero-Sync CUDA-Graph Speedup",
        fontsize=12.6, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = RESULTS / "sprint4_pp4_5090_systems_cushion.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def plot_fig4_data_audits():
    """Fig 4: Full 438.95B Phase-1 RegMix-Puro15 Epoch Safety & Full 960B Phase-2 10-Decile Monotonic Curriculum."""
    p1 = json.loads((RESULTS / "v1_regmix_full439b" / "v1_phase1_regmix_meta.json").read_text(encoding="utf-8"))
    p2 = json.loads((RESULTS / "v1_regmix_full439b" / "v1_phase2_960b_curriculum_audit.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 4.9))

    # Panel (a): Full 438.95B Phase-1 Observed vs RegMix-Puro15 + Exact Domain Epochs
    ax = axes[0]
    doms = ["en_web_synth", "zh_web_edu", "code", "math", "academic_arxiv"]
    dom_labels = ["EN Web+Synth", "ZH Web+Edu", "Code", "Math", "ArXiv"]
    obs = [p1["observed_frac"][d] * 100.0 for d in doms]
    tgt = [p1["regmix_puro15_target"][d] * 100.0 for d in doms]
    ep = [p1["mean_domain_epochs"][d] for d in doms]

    x = np.arange(len(doms))
    w = 0.34
    ax.bar(x - w / 2, obs, width=w, color="#64748b", edgecolor="#1e293b", lw=0.65, label="Official Phase-1 Share (438.95B)")
    ax.bar(x + w / 2, tgt, width=w, color="#0d9488", edgecolor="#134e4a", lw=0.65, label="RegMix-Puro15 Target (438.09B)")
    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Token Share (%)")
    ax.set_ylim(0, 72)
    ax.set_title("(a) Full 438.95B Phase-1 Index (26,164 Shards) & Epoch Audit")

    for i, (vo, vt) in enumerate(zip(obs, tgt)):
        ax.text(i - w / 2, vo + 0.9, f"{vo:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#334155")
        ax.text(i + w / 2, vt + 0.9, f"{vt:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0f766e")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, ep, "D-", color="#d97706", lw=2.2, ms=7.2, label="Full-438B Domain Epochs (right)")
    ax2.axhline(4.0, color="#dc2626", ls="--", lw=1.4, label="Muennighoff 4.0x Zero-Degradation Ceiling")
    ep_offsets = [(0.0, 0.22), (0.0, -0.40), (0.0, 0.22), (0.0, 0.22), (0.18, 0.26)]
    for i, (e, (dx, dy)) in enumerate(zip(ep, ep_offsets)):
        ax2.text(
            i + dx, e + dy, f"{e:.2f}x", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#92400e",
            bbox=dict(boxstyle="round,pad=0.16", fc="#fffbeb", ec="#f59e0b", lw=0.7, alpha=0.94),
        )
    ax2.set_ylabel("Full-438B Domain Epochs (x)", color="#b45309", fontweight="bold")
    ax2.set_ylim(0, 4.75)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper right", framealpha=0.93)

    # Panel (b): Full 960B Phase-2 10-Decile Curriculum Trajectory
    ax = axes[1]
    decs = [d["decile"] for d in p2["deciles"]]
    en_d = [d["frac"]["en_web_synth"] * 100.0 for d in p2["deciles"]]
    zh_d = [d["frac"]["zh_web_edu"] * 100.0 for d in p2["deciles"]]
    ma_d = [d["frac"]["math"] * 100.0 for d in p2["deciles"]]
    co_d = [d["frac"]["code"] * 100.0 for d in p2["deciles"]]
    ar_d = [d["frac"]["academic_arxiv"] * 100.0 for d in p2["deciles"]]

    ax.plot(decs, en_d, "o-", color="#475569", lw=2.2, ms=5.5, label=f"EN Web+Synth ({en_d[0]:.1f}% → {en_d[-1]:.1f}%)")
    ax.plot(decs, ma_d, "D-", color="#dc2626", lw=2.5, ms=6.2, label=f"Math ({ma_d[0]:.1f}% → {ma_d[-1]:.1f}%, +7.9 pp!)")
    ax.plot(decs, zh_d, "s-", color="#2563eb", lw=2.0, ms=5.2, label=f"ZH Web+Edu ({zh_d[0]:.1f}% → {zh_d[-1]:.1f}%)")
    ax.plot(decs, co_d, "^-", color="#059669", lw=2.0, ms=5.5, label=f"Code ({co_d[0]:.1f}% → {co_d[-1]:.1f}%)")
    ax.plot(decs, ar_d, "v:", color="#9333ea", lw=1.8, ms=5.0, label=f"ArXiv ({ar_d[0]:.2f}% → {ar_d[-1]:.2f}%)")

    ax.set_xticks(decs)
    ax.set_xticklabels([f"D{i}\n({(i-1)*96}–{i*96}B)" for i in decs], fontsize=7.6)
    ax.set_xlabel("Official Phase-2 Progression Decile (57,218 Shards = 960B Tokens)")
    ax.set_ylabel("Domain Token Share (%)")
    ax.set_title("(b) Full 960B Phase-2 Audit: Strictly Monotonic Quality Curriculum")
    ax.set_ylim(-1.5, 62)
    ax.legend(fontsize=8.0, loc="center left", bbox_to_anchor=(0.01, 0.56), framealpha=0.93)
    ax.annotate(
        "D10 Peak STEM:\nMath 27.86% + Code 9.70%\n= 37.56% STEM!\n-> PRESERVE official order!",
        xy=(10, ma_d[-1]), xytext=(5.6, 33.5),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.4),
        fontsize=8.1, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.30", fc="#fef2f2", ec="#ef4444"),
    )

    fig.suptitle(
        "Sprint #4 Production Data Pipeline (0 GPU FairShare Cost!): RegMix Phase 1 (439B) + Preserve Monotonic Phase 2 (960B)",
        fontsize=12.4, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = RESULTS / "sprint4_full439b_and_960b_curriculum.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def main():
    plot_fig1_grand_knockout()
    plot_fig2_puro15_profile()
    plot_fig3_systems_cushion()
    plot_fig4_data_audits()
    print("All 4 Sprint #4 plots generated successfully.")


if __name__ == "__main__":
    main()
