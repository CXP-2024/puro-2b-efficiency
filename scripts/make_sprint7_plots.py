#!/usr/bin/env python3
"""Generate publication-grade Sprint #7 figures (300 DPI, Cobalt + Stone + Alert Rust palette)."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(OUT_DIR, exist_ok=True)

PAPER = "#FAF9F5"
INK = "#18181B"
MUTED = "#6B6860"
SLATE = "#64748B"
SLATE_LT = "#94A3B8"
COBALT_DEEP = "#1E3A8A"
COBALT = "#1D4ED8"
COBALT_MID = "#3B82F6"
COBALT_LT = "#93C5FD"
ALERT = "#B91C1C"

plt.rcParams.update({
    "figure.facecolor": PAPER,
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CCC7BA",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#EFECE4",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelcolor": INK,
    "xtick.color": "#3F3F46",
    "ytick.color": "#3F3F46",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": PAPER,
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))
    fig.subplots_adjust(wspace=0.50)

    labels = [
        "Dense PP=4\n('9991' Base)",
        "k=2 5-in-1\nPP=4 ('8884')",
        "k=3 5-in-1\nPP=4 ('7885')",
        "k=3 5-in-1\nPP=2 ('14|14')",
        "GBS=256 / 4\nPP=4 ('7885')",
        "GBS=256 / 4\nPP=2 ('14|14')",
    ]
    xnode_ms = [2177.1, 1970.1, 2182.9, 2663.6, 7937.8 / 4.0, 8356.5 / 4.0]
    colors = [SLATE, COBALT, COBALT_MID, ALERT, COBALT, ALERT]

    y = np.arange(len(labels))
    bars = ax1.barh(y, xnode_ms, height=0.56, color=colors, edgecolor="none", alpha=0.92)
    ax1.axvline(2177.1, color=SLATE, linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("Normalized Step Time per 64 Seqs (ms, lower is faster)")
    ax1.set_title("A. Real Cross-Node 2N×2G: PP=4 Beats PP=2 Across Batch Sizes")
    ax1.set_xlim(0, 3850)
    style_ax(ax1)

    notes = [
        "2177 ms (Base)",
        "1970 ms (-9.5%)",
        "2183 ms (+0.3%)",
        "2664 ms (+22.4%!)",
        "1984 ms (7938/4)",
        "2089 ms (+5.3%)",
    ]
    for b, note, c in zip(bars, notes, colors):
        ax1.text(b.get_width() + 55, b.get_y() + b.get_height() / 2, note,
                 va="center", fontsize=8.8, fontweight="bold", color=c)

    v_labels = [
        "Official Dense PP=4\n('9991', 63866)",
        "k=3 MoE Naive PP=4\n('9991', 43494)",
        "Full-Attn k=3 4-in-1\nPP=4 ('7885', 43494)",
        "k=3 5-in-1 GBS=256\nPP=4 ('7885', 63866)",
        "Puro-Next 100% MTP\nPP=4 ('7885mL', 64577)",
        "Puro-Next 25% Mix-MTP\nPP=4 ('7885mL', 64577)",
    ]
    alloc = [30.49, 36.78, 29.82, 28.96, 29.36, 29.36]
    rsrv = [31.46, 36.78, 29.82, 30.32, 32.75, 31.15]
    y2 = np.arange(len(v_labels))
    h = 0.34

    ax2.barh(y2 - h / 2, alloc, height=h, color=COBALT_MID, alpha=0.88, label="Max Allocated (GB)")
    r_colors = [SLATE, ALERT, COBALT, COBALT, ALERT, COBALT_DEEP]
    for idx in range(len(v_labels)):
        lbl_r = "Max Reserved (GB)" if idx == 5 else None
        if idx in (1, 2):
            ax2.barh(y2[idx] + h / 2, alloc[idx], height=h, color=r_colors[idx], alpha=0.22, hatch="//")
            txt = f"{alloc[idx]:.2f}G alloc (OOM!)" if idx == 1 else f"{alloc[idx]:.2f}G alloc (~26G@DP24)"
            ax2.text(alloc[idx] + 0.6, y2[idx], txt, va="center", fontsize=8.3,
                     fontweight="bold", color=r_colors[idx])
        else:
            ax2.barh(y2[idx] + h / 2, rsrv[idx], height=h, color=r_colors[idx], alpha=0.92, label=lbl_r)
            tag = "OOM >32G!" if rsrv[idx] > 32.0 else "SAFE <32G"
            ax2.text(rsrv[idx] + 0.6, y2[idx] + h / 2, f"{rsrv[idx]:.2f}G ({tag})",
                     va="center", fontsize=8.3, fontweight="bold", color=r_colors[idx])

    ax2.axvline(32.0, color=ALERT, linestyle="--", linewidth=1.6)
    ax2.text(32.4, -0.62, "32.0 GB Limit", color=ALERT, fontsize=8.6, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(v_labels, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Worst-Case DP=1 Peak Per-GPU Memory (GB)")
    ax2.set_title("B. 32 GB RTX 5090 Memory Audit (Alloc & Reserved)", pad=22)
    ax2.set_xlim(0, 52.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, 1.07), ncol=2, fontsize=8.4, frameon=False)
    style_ax(ax2)

    fig.suptitle("Sprint #7 Track 1: Cross-Node Multi-Machine Reality & 32 GB RTX 5090 Verification",
                 fontsize=13, fontweight="bold", y=1.03, color=INK)
    out = os.path.join(OUT_DIR, "sprint7_crossnode_5090_truth.png")
    fig.savefig(out)
    plt.close(fig)


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    fig.subplots_adjust(wspace=0.28)

    cats = ["0.6B MTP\nStep Tax (%)", "True-2B PP=4\nMTP Tax (%)", "0.6B Max Rsrv\nVRAM (GB)", "True-2B PP=4\nMax Rsrv (GB)"]
    full_vals = [29.5, 53.2, 70.38, 32.75]
    sub_vals = [10.4, 27.3, 56.79, 31.15]
    cuts = ["-64.7%", "-48.7%", "-13.6G", "<32G!"]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2 - 0.02, full_vals, w, color=SLATE_LT, label="Full 100% MTP-1")
    b2 = ax1.bar(x + w / 2 + 0.02, sub_vals, w, color=COBALT, label="Our 25% Mix-MTP-1")

    for i, (r1, r2, cut) in enumerate(zip(b1, b2, cuts)):
        ax1.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 1.4, f"{r1.get_height():.1f}",
                 ha="center", va="bottom", fontsize=8.4, color=SLATE)
        y_off = 3.2 if i == 3 else 1.4
        ax1.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + y_off, f"{r2.get_height():.1f}\n({cut})",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=COBALT_DEEP)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.0)
    ax1.set_ylabel("Overhead (%) or Peak Reserved VRAM (GB)")
    ax1.set_ylim(0, 84)
    ax1.set_title("A. Systems Gain: Halving MTP Tax & Unlocking <32 GB")
    ax1.legend(loc="upper right", fontsize=8.8)
    style_ax(ax1)

    sub_m = ["MC-4 Avg", "GSM8K", "MATH-500", "HumanEval", "MBPP-San"]
    v_mix = [2.38, 2.73, 0.40, 3.66, 2.72]
    v_rnd = [1.52, 1.44, 0.20, 3.66, 0.78]
    v_sh8 = [1.72, 2.27, 0.00, 3.05, 1.56]

    xm = np.arange(len(sub_m))
    wm = 0.26
    ax2.bar(xm - wm, v_rnd, wm, color=SLATE_LT, label="25% Uniform Rand (@1004, Avg15=28.04%, P1=2.6019)")
    ax2.bar(xm,      v_sh8, wm, color=COBALT_LT, label="Coarse Shared+8×1536 k=1 (@956, Avg15=28.22%)")
    bm = ax2.bar(xm + wm, v_mix, wm, color=COBALT_DEEP, label="Our 25% Loss-Guided Mix (@1016, Avg15=28.35%, P1=2.5974)")

    for rect in bm:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.09, f"{rect.get_height():.2f}",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=COBALT_DEEP)

    ax2.annotate("+56.6% rel MC-4\n& +0.31 pp Avg15\nvs Random @ 25%!",
                 xy=(0 + wm, 2.46), xytext=(0.15, 3.38),
                 arrowprops=dict(arrowstyle="->", color=COBALT_DEEP, lw=1.3),
                 fontsize=8.6, fontweight="bold", color=COBALT_DEEP,
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#93C5FD"))

    ax2.set_xticks(xm)
    ax2.set_xticklabels(sub_m, fontsize=9.2)
    ax2.set_ylabel("Official Puro-15 Generative Score (%)")
    ax2.set_ylim(0, 5.25)
    ax2.set_title("B. Causal Proof (64,464 Qs): Loss-Guided Mix > Random @ 25%")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True)
    style_ax(ax2)

    fig.suptitle("Sprint #7 Track 2: Original 25% Loss-Guided Mix-MTP-1 (Systems & Causal Quality)",
                 fontsize=13, fontweight="bold", y=1.01, color=INK)
    out = os.path.join(OUT_DIR, "sprint7_subsampled_mtp_causal.png")
    fig.savefig(out)
    plt.close(fig)


def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2))
    fig.subplots_adjust(wspace=0.38)

    k_labels = [
        "Triton v1\n(9× Unrolled Spill)",
        "Eager PyTorch\n2-Pass Reference",
        "Triton v2.1\n(Zero-Spill Race-Free)",
    ]
    k_ms = [453.7, 102.73, 31.19]
    k_cols = [ALERT, SLATE, COBALT_DEEP]
    y = np.arange(len(k_labels))
    bars = ax1.barh(y, k_ms, height=0.50, color=k_cols, alpha=0.92)
    ax1.set_yticks(y)
    ax1.set_yticklabels(k_labels, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("28L True-2B Microbatch Time (ms, N=8192, D=2048, M=8)")
    ax1.set_title("A. Zero-Spill Race-Free Fused Triton Block AttnRes v2.1")
    ax1.set_xlim(0, 740)
    style_ax(ax1)

    k_notes = [
        "453.7 ms (4.4× slower: reg spill!)",
        "102.7 ms (+22.4% E2E tax)",
        "31.2 ms (3.29× faster, cos=0.999999)",
    ]
    for b, note, c in zip(bars, k_notes, k_cols):
        ax1.text(b.get_width() + 10, b.get_y() + b.get_height() / 2, note,
                 va="center", fontsize=8.5, fontweight="bold", color=c)

    ax1.text(0.41, 0.21,
             "Cross-Node PP=4 64577 (2N×2G, 0 NaN):\n"
             "• Full 100% MTP alone: 3,622 ms (32.75G OOM)\n"
             "• Puro-Next++ (Triton AttnRes + 25% Mix-MTP):\n"
             "  3,217 ms (-405 ms faster than 100% MTP!)",
             transform=ax1.transAxes, fontsize=8.1, color=COBALT_DEEP, zorder=6,
             bbox=dict(boxstyle="round,pad=0.38", facecolor="#EFF6FF", edgecolor="#93C5FD"))

    a_labels = [
        "Sprint #4\nbase_k3",
        "+ Block\nAttnRes",
        "+ GPU\nEngram",
        "+ Shared\n+ k=2",
        "+ Native\nMTP-1",
        "Puro-Next\n(3-Crown)",
    ]
    avg15 = [28.28, 28.50, 28.78, 28.98, 29.13, 29.07]
    val_p1 = [2.4633, 2.4607, 2.4589, 2.4569, 2.4562, 2.4469]

    x2 = np.arange(len(a_labels))
    bar_c = [SLATE, SLATE_LT, COBALT_MID, COBALT_MID, COBALT, COBALT_DEEP]
    b_p1 = ax2.bar(x2, [2.4633 - v for v in val_p1], width=0.55, color=bar_c, alpha=0.92)
    ax2.axhline(0.0179, color=ALERT, linestyle="--", linewidth=1.2)
    ax2.text(0.05, 0.0185, "Linear sum of 3 parts = -0.0179 nats (100%)", color=ALERT, fontsize=8.3, fontweight="bold")

    for i, (r, v, a15) in enumerate(zip(b_p1, val_p1, avg15)):
        delta = 2.4633 - v
        top_txt = f"-{delta:.4f}\n({a15:.2f}%)" if i > 0 else f"Base\n({a15:.2f}%)"
        ax2.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.00045, top_txt,
                 ha="center", va="bottom", fontsize=8.0,
                 fontweight="bold" if i == 5 else "normal",
                 color=COBALT_DEEP if i == 5 else INK)

    ax2.annotate("91.6% P1 & 104.2% P2\nAdditivity! MC-4=3.46% #1",
                 xy=(5, 0.0163), xytext=(1.65, 0.0138),
                 arrowprops=dict(arrowstyle="->", color=COBALT_DEEP, lw=1.3),
                 fontsize=8.5, fontweight="bold", color=COBALT_DEEP,
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#93C5FD"))

    ax2.set_xticks(x2)
    ax2.set_xticklabels(a_labels, fontsize=8.7)
    ax2.set_ylabel("Full 27-Shard Val P1 Improvement vs base_k3 (nats)")
    ax2.set_ylim(0, 0.0225)
    ax2.set_title("B. 0.6B Puro-Next Completed Official Puro-15 (62054)")
    style_ax(ax2)

    fig.suptitle("Sprint #7 Track 3: Fused Triton Block AttnRes v2.1 & Triple-Crown Additivity",
                 fontsize=13, fontweight="bold", y=1.01, color=INK)
    out = os.path.join(OUT_DIR, "sprint7_triton_attnres_and_puronext_additivity.png")
    fig.savefig(out)
    plt.close(fig)


def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.1))
    fig.subplots_adjust(wspace=0.30)

    steps_pn = [1000, 1500, 2000, 2648]
    p1_pn = [2.5692, 2.4583, 2.3793, 2.2989]
    steps_k2 = [1000, 2000]
    p1_k2 = [2.6041, 2.4162]

    ax1.plot(steps_pn, p1_pn, "-o", color=COBALT_DEEP, linewidth=2.6, markersize=7.5,
             label="Full-Attn Puro-Next True-2B (Unannealed, 404 TFLOP/s)")
    ax1.plot(steps_k2, p1_k2, "--s", color=SLATE, linewidth=1.8, markersize=6.5,
             label="Sprint #4 k=2 4-in-1 (Same 5k Schedule)")
    ax1.scatter([1000], [2.6025], marker="D", s=60, color=ALERT, zorder=5,
                label="Official 2B Dense @1k (2.6025)")
    ax1.scatter([1000], [2.5861], marker="^", s=60, color=COBALT_MID, zorder=5,
                label="Sprint #4 k=3 4-in-1 @1k (2.5861)")
    ax1.axhline(2.2832, color=SLATE_LT, linestyle=":", linewidth=1.4)
    ax1.text(920, 2.266, "Ref: Official 2B Dense @2k FULLY ANNEALED (LR→1e-5): 2.2832",
             fontsize=8.2, color=MUTED, style="italic")

    offsets = [-0.022, -0.022, -0.022, +0.015]
    for st, v, dy in zip(steps_pn, p1_pn, offsets):
        ax1.text(st, v + dy, f"{v:.4f}", ha="center", fontsize=8.5, fontweight="bold", color=COBALT_DEEP)

    ax1.annotate("-0.0369 nats vs k=2\n(-0.0478 in-run vs Dense @2.5k!)",
                 xy=(2000, 2.385), xytext=(1460, 2.515),
                 arrowprops=dict(arrowstyle="->", color=COBALT_DEEP, lw=1.2),
                 fontsize=8.4, fontweight="bold", color=COBALT_DEEP,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD"))

    ax1.set_xlabel("Training Steps (5,000-Step Linear Schedule, GBS=512 = 2.10M tok/step)")
    ax1.set_ylabel("Zero-Variance Full 27-Shard Val P1 Loss (nats, lower better)")
    ax1.set_xlim(850, 2850)
    ax1.set_ylim(2.24, 2.65)
    ax1.set_title("A. Full-Attn Puro-Next True-2B: Full 27-Shard Loss Scaling")
    ax1.legend(loc="upper right", fontsize=7.9, frameon=True)
    style_ax(ax1)

    avg15_pn = [28.49, 29.57, 30.02, 31.26]
    mc4_pn = [3.11, 3.89, 5.67, 7.33]

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    l1 = ax2.plot(steps_pn, avg15_pn, "-o", color=COBALT_DEEP, linewidth=2.5, markersize=7.5,
                  label="Puro-Next Official Avg15 (%) [Left]")
    l2 = ax2_r.plot(steps_pn, mc4_pn, "--s", color=COBALT_MID, linewidth=2.2, markersize=6.8,
                    label="Puro-Next Math+Code MC-4 (%) [Right]")

    ax2.axhline(30.82, color=ALERT, linestyle=":", linewidth=1.4)
    ax2.text(900, 30.92, "FULLY ANNEALED Dense @2k: 30.82% (MC-4 5.01%)",
             fontsize=8.1, fontweight="bold", color=ALERT)

    for st, a15, m4 in zip(steps_pn, avg15_pn, mc4_pn):
        ax2.text(st, a15 + 0.17, f"{a15:.2f}%", ha="center", fontsize=8.4, fontweight="bold", color=COBALT_DEEP)
        ax2_r.text(st, m4 - 0.56, f"MC4 {m4:.2f}%", ha="center", fontsize=8.1, fontweight="bold", color=COBALT_MID)

    ax2.annotate("Unannealed @2648 (LR=2.4e-3):\nAvg15=31.26% (+0.44 pp)\nMC-4=7.33% (+46% rel!)\nHE 11.59% | MBPP 13.62%",
                 xy=(2648, 31.20), xytext=(1560, 27.55), zorder=10,
                 arrowprops=dict(arrowstyle="->", color=COBALT_DEEP, lw=1.2),
                 fontsize=8.2, fontweight="bold", color=COBALT_DEEP,
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#93C5FD"))

    ax2.set_xlabel("Training Steps (5,000-Step Schedule, Still Unannealed)")
    ax2.set_ylabel("Official Puro-15 Avg15 (%)", color=COBALT_DEEP)
    ax2_r.set_ylabel("Math & Code MC-4 Average (%)", color=COBALT_MID)
    ax2.set_xlim(850, 2850)
    ax2.set_ylim(27.2, 32.15)
    ax2_r.set_ylim(1.5, 9.2)
    ax2.set_title("B. Official Puro-15 (64,464 Qs): Unannealed Beats Annealed Dense")
    style_ax(ax2)
    ax2_r.spines["top"].set_visible(False)

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle("Sprint #7 Track 4: Full-Attention Puro-Next True-2B Scaling (404 TFLOP/s/GPU)",
                 fontsize=13, fontweight="bold", y=1.01, color=INK)
    out = os.path.join(OUT_DIR, "sprint7_true2b_puronext_scaling.png")
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 POLISHED SPRINT #7 PLOTS SAVED!")
