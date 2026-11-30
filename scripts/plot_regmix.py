#!/usr/bin/env python3
"""Analyze E2 RegMix results (sweep + LOOCV + 450M head-to-head verification) and plot."""

import argparse
import json
from pathlib import Path
import numpy as np

DOMAINS = [
    "en_web_edu",
    "synthetic_edu",
    "zh_web_edu",
    "math",
    "code",
    "academic_arxiv",
]
DOM_LABELS = ["EN Web Edu", "Synthetic Edu", "ZH Web Edu", "Math", "Code", "ArXiv"]


def interp_tokens(traj: list[dict], metric: str, target_loss: float) -> float | None:
    for i in range(1, len(traj)):
        l0, l1 = traj[i - 1]["val"][metric], traj[i]["val"][metric]
        t0, t1 = traj[i - 1]["tokens"], traj[i]["tokens"]
        if l0 >= target_loss >= l1 and l0 > l1:
            return t0 + (l0 - target_loss) / (l0 - l1) * (t1 - t0)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regmix-dir", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, default=Path("results/e2_regmix_pareto.png"))
    args = ap.parse_args()

    analysis = json.loads((args.regmix_dir / "regmix_analysis.json").read_text())
    verifies = {}
    for key in ["verify_natural", "verify_regmix_balanced", "verify_regmix_puro15"]:
        p = args.regmix_dir / f"{key}.json"
        if p.exists():
            verifies[key] = json.loads(p.read_text())

    print("=== RegMix Verification Summary ===")
    if "verify_natural" in verifies:
        nat = verifies["verify_natural"]
        nat_tok = nat["tokens"]
        for metric in ["balanced_mean", "puro15_weighted"]:
            nat_loss = nat["val_loss"][metric]
            print(f"\nMetric: {metric} (Natural @ {nat_tok/1e6:.1f}M tok = {nat_loss:.4f})")
            for key, v in verifies.items():
                vl = v["val_loss"][metric]
                tm = interp_tokens(v["trajectory"], metric, nat_loss)
                if tm is not None:
                    save = (1.0 - tm / nat_tok) * 100.0
                    tm_s = f"{tm/1e6:.1f}M ({save:+.1f}% tok saved)"
                else:
                    tm_s = "not reached"
                ds = v["downstream"]
                print(
                    f"  {key:24s} | val={vl:.4f} ({vl-nat_loss:+.4f}) | match_nat={tm_s:28s} | "
                    f"ARC={ds['arc_easy_acc_norm']*100:.1f}% LAM_ppl={ds['lambada_ppl']:.1f}"
                )

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)

        # Panel 1: LOOCV Predicted vs Observed (Puro-15 weighted loss across 24 runs)
        runs = analysis["all_runs"]
        y_obs = np.array([r["val_loss"]["puro15_weighted"] for r in runs])
        y_pred = np.array(analysis["aggregate_loocv"]["puro15_weighted"]["loocv_preds"])
        r2 = analysis["aggregate_loocv"]["puro15_weighted"]["loocv_r2"]
        rho = analysis["aggregate_loocv"]["puro15_weighted"]["loocv_spearman"]
        ax = axes[0]
        ax.scatter(y_obs, y_pred, s=48, color="#2563eb", alpha=0.85, edgecolors="white", linewidth=0.6)
        lo, hi = min(y_obs.min(), y_pred.min()) - 0.02, max(y_obs.max(), y_pred.max()) + 0.02
        ax.plot([lo, hi], [lo, hi], "--", color="#6b7280", linewidth=1.2)
        ax.set_title(f"RegMix LOOCV Fit (N={len(runs)})\nR²={r2:.3f}, Spearman ρ={rho:.3f}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Observed Puro-15 Weighted Val Loss")
        ax.set_ylabel("LOOCV Predicted Val Loss")
        ax.grid(True, alpha=0.3)

        # Panel 2: Mixture Weight Comparison
        ax = axes[1]
        x = np.arange(len(DOMAINS))
        w_nat = [analysis["natural_weights"][d] * 100 for d in DOMAINS]
        w_bal = [analysis["optimal_mixtures"]["regmix_balanced"]["weights"][d] * 100 for d in DOMAINS]
        w_p15 = [analysis["optimal_mixtures"]["regmix_puro15"]["weights"][d] * 100 for d in DOMAINS]
        width = 0.27
        ax.bar(x - width, w_nat, width, label="Natural Phase 1", color="#64748b")
        ax.bar(x, w_bal, width, label="RegMix Balanced w*", color="#059669")
        ax.bar(x + width, w_p15, width, label="RegMix Puro-15 w*", color="#2563eb")
        ax.set_xticks(x)
        ax.set_xticklabels(DOM_LABELS, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylabel("Sampling Weight (%)")
        ax.set_title("Phase 1 Natural vs RegMix Optimal Weights", fontsize=10.5, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

        # Panel 3: 450M-Token Head-to-Head Verification Curves
        ax = axes[2]
        styles = {
            "verify_natural": ("Natural Phase 1", "#1f2937", "--"),
            "verify_regmix_balanced": ("RegMix Balanced w*", "#059669", "-"),
            "verify_regmix_puro15": ("RegMix Puro-15 w*", "#2563eb", "-"),
        }
        for key, (lbl, col, ls) in styles.items():
            if key not in verifies:
                continue
            traj = verifies[key]["trajectory"]
            xs = [t["tokens"] / 1e6 for t in traj]
            ys = [t["val"]["puro15_weighted"] for t in traj]
            ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, linewidth=2.2, marker="o", markersize=3.5)
        if "verify_natural" in verifies:
            nat_l = verifies["verify_natural"]["val_loss"]["puro15_weighted"]
            ax.axhline(nat_l, color="#9ca3af", linestyle=":", linewidth=1.2)
        ax.set_title("Head-to-Head Verification (450M Tokens)", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Training Tokens (M)")
        ax.set_ylabel("Puro-15 Weighted Val Loss")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

        plt.tight_layout()
        args.out_png.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.out_png)
        print(f"\nSaved RegMix plot to {args.out_png}")
    except Exception as e:
        print(f"Skipping matplotlib plot: {e}")


if __name__ == "__main__":
    main()
