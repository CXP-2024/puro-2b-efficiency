#!/usr/bin/env python3
"""Generate publication-grade Sprint #2 figures:
  1. results/sprint2_regmix_nemotron10.png (10-domain Nemotron-inclusive RegMix weights + 450M iso-loss curves)
  2. results/sprint2_fair_2b_and_router_tpp.png (Fair True-2B 3-way H2H + Universal Router-Warmup TPP Collapse)
  3. results/sprint2_fast_moe_v3_scaling.png (FastGroupedMoE v3 layer + 28L 8xH100 PP=1,2,4 wall-clock bars)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def plot_regmix_nemotron10():
    d = RES / "regmix_nemotron10"
    ana = json.loads((d / "regmix_nemotron10_analysis.json").read_text(encoding="utf-8"))
    nat = json.loads((d / "verify_natural_combined.json").read_text(encoding="utf-8"))
    bal = json.loads((d / "verify_regmix_balanced.json").read_text(encoding="utf-8"))
    p15 = json.loads((d / "verify_regmix_puro15.json").read_text(encoding="utf-8"))

    domains = ana["domains"]
    short_labels = [
        "Pub EN Web", "Pub SynthEdu", "Pub ZH Web", "Pub Math", "Pub Code", "Pub ArXiv",
        "Nem HQ-Web", "Nem HQ-Synth", "Nem Math 4+", "Nem SynthCode"
    ]
    w_nat = [ana["natural_weights"][k] * 100 for k in domains]
    w_p15 = [ana["optimal_mixtures"]["regmix_puro15"]["weights"][k] * 100 for k in domains]
    w_bal = [ana["optimal_mixtures"]["regmix_balanced"]["weights"][k] * 100 for k in domains]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=170)

    ax = axes[0]
    y = np.arange(len(domains))
    h = 0.27
    ax.barh(y + h, w_nat, height=h, color="#64748b", alpha=0.88, label="Natural Combined Phase 1 (458.9B)")
    ax.barh(y,     w_p15, height=h, color="#2563eb", alpha=0.92, label="RegMix-Puro15 Optimal (LOOCV R²=0.816)")
    ax.barh(y - h, w_bal, height=h, color="#059669", alpha=0.88, label="RegMix-Balanced Optimal")
    ax.axhline(5.5, color="#94a3b8", linestyle="--", linewidth=1.0)
    ax.text(26.2, 5.65, "Nemotron 55.3% ↑", fontsize=8.2, color="#475569", ha="right")
    ax.text(26.2, 5.20, "Public 44.7% ↓", fontsize=8.2, color="#475569", ha="right")
    ax.set_yticks(y)
    ax.set_yticklabels(short_labels, fontsize=8.8)
    ax.set_xlabel("Sampling Weight (%)")
    ax.set_title("10-Domain Nemotron-Inclusive RegMix Optimal Weights", fontweight="bold", fontsize=10.8)
    ax.set_xlim(0, 28)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right")

    ax = axes[1]
    for obj, col, ls, lbl in [
        (nat, "#475569", "--", "Natural Combined (puro15=3.2524, bal=3.0396)"),
        (bal, "#059669", "-.", "RegMix-Balanced (bal=2.9914, +18.4% tok save)"),
        (p15, "#2563eb", "-",  "RegMix-Puro15 (puro15=3.2177, +15.0% puro15 / +20.1% bal)"),
    ]:
        ts = [pt["tokens"] / 1e6 for pt in obj["trajectory"]]
        ls_p15 = [pt["val"]["puro15_weighted"] for pt in obj["trajectory"]]
        ax.plot(ts, ls_p15, color=col, linestyle=ls, linewidth=2.2, marker="o", markersize=3.5, label=lbl)

    tgt = nat["val_loss"]["puro15_weighted"]
    ax.axhline(tgt, color="#dc2626", linestyle=":", linewidth=1.4, label=f"Natural 450M Target ({tgt:.4f} nats)")
    ax.annotate(
        "RegMix-Puro15 hits 450M target\nat 382.5M tok (+15.0% savings!)",
        xy=(382.5, tgt), xytext=(220, tgt + 0.14),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.5),
        fontsize=8.5, fontweight="bold", color="#1e40af",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd"),
    )
    ax.set_xlabel("Training Tokens (Millions, 450M Verification Budget)")
    ax.set_ylabel("Held-Out Puro-15 Weighted Val Loss (nats)")
    ax.set_title("450M-Token Head-to-Head Verification (Full 458.9B Corpus)", fontweight="bold", fontsize=10.8)
    ax.set_xlim(45, 465)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.7, loc="upper right")

    plt.tight_layout()
    out = RES / "sprint2_regmix_nemotron10.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fair_2b_and_router_tpp():
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=170)

    # Panel A: Fair Unconfounded True Puro-2B 3-Way H2H (ALL at MUON_LR_MULT=3.5)
    ax = axes[0]
    it_dn = [250, 500, 750, 1000, 1250, 1500, 1750, 2000]
    vl_dn = [3.2553, 2.9474, 2.8082, 2.5904, 2.5385, 2.4511, 2.3611, 2.3293]
    it_k2 = [250, 500, 750, 1000]
    vl_k2 = [3.7057, 3.0825, 2.8899, 2.6492]
    it_k3 = [250, 500, 750, 1000]
    vl_k3 = [3.5621, 3.0386, 2.8586, 2.6248]

    ax.plot([i * 2.097 / 1000 for i in it_dn], vl_dn, color="#1f2937", linestyle="--", marker="o", linewidth=2.3,
            label="2B Dense FP8 @ mult=3.5 (40405, 5.48 s/it, 1.00×)")
    ax.plot([i * 2.097 / 1000 for i in it_k2], vl_k2, color="#2563eb", linestyle="-", marker="s", linewidth=2.3,
            label="2B MoE 16×768 k=2 @ mult=3.5 (40586, 4.68 s/it, -14.5%)")
    ax.plot([i * 2.097 / 1000 for i in it_k3], vl_k3, color="#059669", linestyle="-", marker="^", linewidth=2.3,
            label="2B MoE 16×768 k=3 @ mult=3.5 (40407, 4.93 s/it, -10.0%)")

    ax.annotate("Router-warmup gap:\n+0.450 (k=2) / +0.307 (k=3)",
                xy=(0.524, 3.706), xytext=(1.15, 3.55),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
                fontsize=8.2, color="#991b1b", bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5"))
    ax.annotate("Gap collapsed 7.7×–8.9×!\n+0.059 (k=2) / +0.034 (k=3)\n(before 12:00 dataset swap)",
                xy=(2.097, 2.625), xytext=(2.25, 2.98),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
                fontsize=8.2, fontweight="bold", color="#065f46", bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#6ee7b7"))

    ax.set_xlabel("Training Tokens (Billions, GBS=512, Identical MUON_LR_MULT=3.5)")
    ax.set_ylabel("Held-Out Phase 1 Validation Loss (nats)")
    ax.set_title("Fair Unconfounded True Puro-2B 3-Way Head-to-Head", fontweight="bold", fontsize=10.8)
    ax.set_ylim(2.25, 3.85)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.9, loc="upper right")

    # Panel B: Universal Router-Warmup Gap Collapse vs TPP across 0.35B, 0.60B, 2.0B
    ax = axes[1]
    # TPP = tokens_B / N_non_emb_B  (0b35: 0.1982B, 0b6: 0.3524B, 2b: 1.4094B)
    # 0.35B (39880 vs 39881) train/val gaps (MoE - Dense)
    tpp_35 = np.array([50, 100, 150, 200, 250, 350, 500, 1000, 2000, 5000]) * 0.002097 / 0.19822
    gap_35 = np.array([+1.043, +0.259, +0.161, +0.060, +0.027, -0.002, -0.015, -0.012, -0.010, -0.012])
    # 0.60B (39915 vs 39916)
    tpp_60 = np.array([50, 100, 150, 200, 250, 350, 500, 1000, 1500]) * 0.002097 / 0.35237
    gap_60 = np.array([+1.133, +0.386, +0.204, +0.081, +0.053, +0.024, -0.007, -0.007, -0.005])
    # 2.0B k=2 (40405 vs 40586) & k=3 (40405 vs 40407)
    tpp_2b = np.array([50, 100, 150, 200, 250, 500, 750, 1000]) * 0.002097 / 1.40940
    gap_2k2 = np.array([+1.155, +1.143, +1.132, +0.699, +0.450, +0.135, +0.082, +0.059])
    gap_2k3 = np.array([+0.844, +0.834, +0.845, +0.470, +0.307, +0.091, +0.050, +0.034])

    ax.plot(tpp_35, gap_35, color="#d97706", marker="o", linewidth=2.1, label="0.35B MoE k=2 (crosses 0 at ~3.7 TPP)")
    ax.plot(tpp_60, gap_60, color="#059669", marker="s", linewidth=2.1, label="0.60B MoE k=2 (crosses 0 at ~2.8 TPP)")
    ax.plot(tpp_2b, gap_2k2, color="#2563eb", marker="D", linewidth=2.2, label="2.0B MoE k=2 @ 3.5 (heading to ~3.0 TPP)")
    ax.plot(tpp_2b, gap_2k3, color="#7c3aed", marker="^", linewidth=2.2, linestyle="--", label="2.0B MoE k=3 @ 3.5 (faster warmup!)")
    ax.axhline(0.0, color="#111827", linestyle=":", linewidth=1.3)
    ax.axvspan(2.5, 4.0, color="#dcfce7", alpha=0.45, label="Universal Crossover Band (TPP ≈ 2.8–3.7)")
    ax.set_xscale("log")
    ax.set_xlabel("Overtraining Depth: Tokens / Non-Emb Params (TPP, log scale)")
    ax.set_ylabel("Loss Gap: MoE − Dense (nats, < 0 = MoE wins!)")
    ax.set_title("Universal MoE Router-Warmup Collapse Across 0.35B → 0.60B → 2.0B", fontweight="bold", fontsize=10.6)
    ax.set_xlim(0.06, 65)
    ax.set_ylim(-0.08, 1.25)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.7, loc="upper right")

    plt.tight_layout()
    out = RES / "sprint2_fair_2b_and_router_tpp.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fast_moe_v3_sys():
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=170)

    # Panel A: Single-layer H100 MLP Latency (job 39754)
    ax = axes[0]
    cats = ["mbs=2\nBF16", "mbs=4\nBF16", "mbs=4\nTE FP8"]
    dense = [2.863, 5.693, 4.686]
    v2_k2 = [1.645, 2.663, 2.663]
    v3_k2 = [1.355, 2.446, 2.446]
    v3_k3 = [1.780, 3.299, 3.299]  # mbs=4 measured 3.299ms

    x = np.arange(len(cats))
    w = 0.25
    ax.bar(x - w, dense, width=w, color="#64748b", label="Dense MLP")
    ax.bar(x,     v2_k2, width=w, color="#93c5fd", label="FastMoE v2 (k=2)")
    ax.bar(x + w, v3_k2, width=w, color="#2563eb", label="FastMoE v3 Fused Triton (k=2)")
    for i in range(len(cats)):
        save = (1.0 - v3_k2[i] / dense[i]) * 100
        ax.text(x[i] + w, v3_k2[i] + 0.10, f"{v3_k2[i]:.2f}ms\n(-{save:.1f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e40af")
        ax.text(x[i] - w, dense[i] + 0.08, f"{dense[i]:.2f}ms", ha="center", va="bottom", fontsize=7.6, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("Single-Layer Fwd+Bwd Latency (ms, H100)")
    ax.set_title("FastGroupedMoE v3 Single-Layer Kernel Speedup (39754)", fontweight="bold", fontsize=10.5)
    ax.set_ylim(0, 6.7)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0)

    # Panel B: Full 28-Layer True 2B 8xH100 E2E Step Time (jobs 39755 & 39756)
    ax = axes[1]
    cfgs = ["PP=1 BF16\n(mbs=4)", "PP=1 FP8\n(mbs=4)", "PP=2 FP8\n(mbs=4)", "E2E Train FP8\n(GBS=512)"]
    dn_ms = [1576.1, 1419.5, 1640.0, 5480.0]
    m2_ms = [1249.6, 1272.0, 1428.2, 4680.0]
    # Normalize to Dense = 100%
    dn_pct = [100.0] * 4
    m2_pct = [m / d * 100 for m, d in zip(m2_ms, dn_ms)]

    x2 = np.arange(len(cfgs))
    w2 = 0.34
    ax.bar(x2 - w2/2, dn_pct, width=w2, color="#64748b", label="Puro-2B Dense Baseline (100%)")
    ax.bar(x2 + w2/2, m2_pct, width=w2, color="#059669", label="Puro-2B FastMoE v3 (16×768 k=2)")
    for i in range(len(cfgs)):
        diff = 100.0 - m2_pct[i]
        ax.text(x2[i] + w2/2, m2_pct[i] + 1.5, f"{m2_pct[i]:.1f}%\n(-{diff:.1f}%)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065f46")
    ax.axhline(100.0, color="#94a3b8", linestyle="--", linewidth=1.0)
    ax.set_xticks(x2)
    ax.set_xticklabels(cfgs, fontsize=8.6)
    ax.set_ylabel("Relative Full-Model Step Time (% of Dense)")
    ax.set_title("Full 28-Layer True Puro-2B Real Wall-Clock Savings (8×H100)", fontweight="bold", fontsize=10.5)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right")

    plt.tight_layout()
    out = RES / "sprint2_fast_moe_v3_sys.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_regmix_nemotron10()
    plot_fair_2b_and_router_tpp()
    plot_fast_moe_v3_sys()
