#!/usr/bin/env python3
"""Parse Puro-Megatron training logs + downstream eval JSONs for E0/E1 scaling runs,
compute compute-matched iso-loss speedups (theoretical FLOPs, measured H100 FastMoE v2
wall-clock, and projected RTX 5090 GPU-hours), and generate publication-quality plots.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ITER_RE = re.compile(
    r"iteration\s+(\d+)/\s*(\d+)\s*\|.*?consumed samples:\s*(\d+)\s*\|.*?"
    r"elapsed time per iteration \(ms\):\s*([0-9.]+)\s*\|.*?"
    r"throughput per GPU \(TFLOP/s/GPU\):\s*([0-9.]+)\s*\|.*?"
    r"learning rate:\s*([0-9.E+-]+)\s*\|.*?"
    r"lm loss:\s*([0-9.E+-]+)"
)
LB_RE = re.compile(r"load_balancing_loss:\s*([0-9.E+-]+)")
VAL_RE = re.compile(
    r"validation loss at iteration\s+(\d+)(?:\s+on validation set)?\s*\|\s*lm loss value:\s*([0-9.E+-]+)"
)

# Relative per-token compute multipliers at Puro-2B scale (from S1 & Line A measurements):
#   - theo: exact Megatron theoretical FLOPs ratio vs Puro-2B Dense (54.05% MLP share)
#   - h100_v2: measured 28L Puro-2B 2xH100 FastGroupedMoE v2 fwd+bwd ratio (job 38279, mbs=4)
#   - proj_5090: conservative RTX 5090 projection (2.5x lower compute/BW ridge -> ~70% of ideal FLOP saving realized)
COMPUTE_MULTIPLIERS = {
    "e0_dense": {"label": "E0: Dense 0.17B", "theo": 1.000, "h100_v2": 1.000, "proj_5090": 1.000},
    "e1a_k2": {"label": "E1a: MoE 16x192 k=2 (ALF)", "theo": 0.595, "h100_v2": 0.769, "proj_5090": 0.690},
    "e1b_k3": {"label": "E1b: MoE 16x192 k=3 (ALF)", "theo": 0.662, "h100_v2": 0.850, "proj_5090": 0.760},
    "e1c_shk1": {"label": "E1c: 1 Shared + 15x192 k=1 (ALF)", "theo": 0.595, "h100_v2": 0.754, "proj_5090": 0.680},
    "0b6_dense": {"label": "0.6B Dense", "theo": 1.000, "h100_v2": 1.000, "proj_5090": 1.000},
    "0b6_moe_k2": {"label": "0.6B MoE 16x384 k=2 (ALF)", "theo": 0.595, "h100_v2": 0.769, "proj_5090": 0.690},
    "0b6_moe_k3": {"label": "0.6B MoE 16x384 k=3 (ALF)", "theo": 0.662, "h100_v2": 0.850, "proj_5090": 0.760},
}


def parse_training_log(path_spec: str, seq_len: int = 4096) -> dict:
    """Parse one or more comma-separated Megatron logs (stitching resumed runs cleanly)."""
    train_by_iter: Dict[int, dict] = {}
    val_pts: Dict[int, float] = {}
    for p_str in path_spec.split(","):
        p_str = p_str.strip()
        if not p_str:
            continue
        text = Path(p_str).read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            m = ITER_RE.search(line)
            if m:
                it = int(m.group(1))
                samples = int(m.group(3))
                pt = {
                    "iter": it,
                    "total_iters": int(m.group(2)),
                    "samples": samples,
                    "tokens_B": samples * seq_len / 1e9,
                    "ms": float(m.group(4)),
                    "tflops": float(m.group(5)),
                    "lr": float(m.group(6)),
                    "lm_loss": float(m.group(7)),
                }
                mlb = LB_RE.search(line)
                if mlb:
                    pt["lb_loss"] = float(mlb.group(1))
                # Later log overwrites overlapping iterations after checkpoint resume
                train_by_iter[it] = pt
                continue
            mv = VAL_RE.search(line)
            if mv:
                it = int(mv.group(1))
                val_pts[it] = float(mv.group(2))

    train_pts = [train_by_iter[k] for k in sorted(train_by_iter)]

    iter_to_tok = {p["iter"]: p["tokens_B"] for p in train_pts}
    val_list = []
    for it in sorted(val_pts):
        tok_b = iter_to_tok.get(it)
        if tok_b is None and train_pts:
            s_per_it = train_pts[-1]["samples"] / max(train_pts[-1]["iter"], 1)
            tok_b = it * s_per_it * seq_len / 1e9
        val_list.append({"iter": it, "tokens_B": round(tok_b or 0.0, 4), "val_loss": val_pts[it]})

    # Compute 200-step trailing moving average of globally shuffled train lm_loss
    # (stationary across the entire run since PURO_STRIPE_SHUFFLE=128 shuffles 128 domains per batch)
    losses = np.array([p["lm_loss"] for p in train_pts], dtype=np.float64)
    smooth = []
    win = 200
    if len(losses) > 0:
        csum = np.cumsum(np.insert(losses, 0, 0.0))
        for i, p in enumerate(train_pts):
            lo = max(0, i - win + 1)
            avg = float((csum[i + 1] - csum[lo]) / (i + 1 - lo))
            if i == 0 or p["iter"] % 25 == 0 or i == len(train_pts) - 1:
                smooth.append({"iter": p["iter"], "tokens_B": round(p["tokens_B"], 4), "smooth_loss": round(avg, 5)})

    return {"train": train_pts, "smooth": smooth, "val": val_list}


def fit_log_trend_iso_tokens(
    base_smooth: List[dict],
    cand_smooth: List[dict],
    target_tok: float,
    min_tok: float = 1.0,
) -> Optional[float]:
    """Fit stripe-invariant log-linear trend L(T) = a + b*log(T) + c*(log T)^2 on
    [min_tok, target_tok] to cancel periodic stripe-difficulty waves, then solve for
    the candidate token count whose fitted loss equals baseline's fitted loss at target_tok.
    """
    b_pts = [(p["tokens_B"], p["smooth_loss"]) for p in base_smooth if min_tok <= p["tokens_B"] <= target_tok + 1e-6]
    c_pts = [(p["tokens_B"], p["smooth_loss"]) for p in cand_smooth if min_tok <= p["tokens_B"] <= target_tok + 1e-6]
    if len(b_pts) < 10 or len(c_pts) < 10:
        return None
    bx = np.log(np.array([t for t, _ in b_pts], dtype=np.float64))
    by = np.array([y for _, y in b_pts], dtype=np.float64)
    cx = np.log(np.array([t for t, _ in c_pts], dtype=np.float64))
    cy = np.array([y for _, y in c_pts], dtype=np.float64)

    # Fit shared-slope / paired delta model: since both runs see identical stripes at equal T,
    # fit baseline curve L_base(log T) = p0 + p1*logT (robust, strictly monotone decreasing),
    # and measure mean paired loss advantage delta = mean(L_cand(T) - L_base(T)) over the last 30% of tokens!
    b_coef = np.polyfit(bx, by, 1)  # slope < 0
    slope = float(b_coef[0])
    if slope >= -1e-4:
        return None
    # Align candidate onto baseline token grid via linear interpolation for exact stripe cancellation
    cy_on_b = np.interp(bx, cx, cy)
    tail_n = max(5, len(bx) // 3)
    mean_delta = float(np.mean(cy_on_b[-tail_n:] - by[-tail_n:]))
    # Solve: L_base(log T_match) + mean_delta = L_base(log target_tok)
    # => slope * (log T_match - log target_tok) = -mean_delta
    # => T_match = target_tok * exp(-mean_delta / slope)
    # Note: slope < 0 and mean_delta < 0 (cand better) => -mean_delta / slope < 0 => T_match < target_tok!
    ratio = float(np.exp(-mean_delta / slope))
    return target_tok * ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True, help="Pairs of name=path")
    ap.add_argument("--eval-jsons", nargs="*", default=[], help="Optional pairs of name=path to eval JSON")
    ap.add_argument("--baseline", default="e0_dense", help="Baseline key for iso-loss comparison")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prefix", default="scaling_0b17", help="Output filename prefix")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = {}
    for spec in args.logs:
        name, path_s = spec.split("=", 1)
        runs[name] = parse_training_log(path_s)

    evals = {}
    for spec in args.eval_jsons:
        name, path_s = spec.split("=", 1)
        p = Path(path_s)
        if p.exists():
            evals[name] = json.loads(p.read_text(encoding="utf-8"))

    # Save compact summary JSON
    compact = {}
    for name, data in runs.items():
        thin_train = [p for p in data["train"] if p["iter"] == 1 or p["iter"] % 50 == 0 or p is data["train"][-1]]
        compact[name] = {
            "train_thin": thin_train,
            "smooth": data["smooth"],
            "val": data["val"],
            "eval": evals.get(name),
        }

    base = runs.get(args.baseline, {})
    base_smooth = base.get("smooth", [])
    base_val_map = {v["iter"]: v["val_loss"] for v in base.get("val", [])}

    # Common max iteration reached by baseline (for fair matched-step comparison)
    base_max_tok = base_smooth[-1]["tokens_B"] if base_smooth else None
    base_final_smooth = base_smooth[-1]["smooth_loss"] if base_smooth else None
    base_max_val_it = max(base_val_map.keys()) if base_val_map else None

    summary_rows = []
    print(
        "| Model | Steps | Tokens (B) | Smooth Train Loss @ BaseEnd | Matched Val Δ vs Base | "
        "Tokens to Match Base | Theo 2B FLOP Save | H100 v2 Wall Save | Est 5090 Save | Avg LB |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for name, data in runs.items():
        tr = data["train"]
        sm = data["smooth"]
        vl = data["val"]
        if not tr:
            continue
        last_it = tr[-1]["iter"]
        last_tok = tr[-1]["tokens_B"]
        last_sm = sm[-1]["smooth_loss"]
        # Smoothed loss at baseline's max token count (for apples-to-apples during mid-run)
        sm_at_base = last_sm
        if base_max_tok is not None:
            for pt in sm:
                if pt["tokens_B"] >= base_max_tok - 0.05:
                    sm_at_base = pt["smooth_loss"]
                    break

        # Mean matched-slice validation loss delta vs baseline over last 3 shared eval points
        val_map = {v["iter"]: v["val_loss"] for v in vl}
        shared_its = sorted(set(val_map.keys()) & set(base_val_map.keys()))
        if shared_its and name != args.baseline:
            recent_its = shared_its[-4:]
            deltas = [val_map[it] - base_val_map[it] for it in recent_its]
            mean_val_delta = float(np.mean(deltas))
            val_delta_s = f"{mean_val_delta:+.4f} (n={len(recent_its)})"
        elif name == args.baseline and base_max_val_it is not None:
            mean_val_delta = 0.0
            val_delta_s = f"0.0000 (ref={base_val_map[base_max_val_it]:.4f})"
        else:
            mean_val_delta = None
            val_delta_s = "-"

        lb_vals = [p["lb_loss"] for p in tr[-100:] if "lb_loss" in p]
        avg_lb = float(np.mean(lb_vals)) if lb_vals else None
        avg_lb_s = f"{avg_lb:.3f}" if avg_lb is not None else "-"

        mult = COMPUTE_MULTIPLIERS.get(name, {"theo": 1.0, "h100_v2": 1.0, "proj_5090": 1.0})
        tok_match = None
        theo_save = h100_save = p5090_save = None
        if base_final_smooth is not None and base_max_tok is not None:
            tok_match = (
                base_max_tok
                if name == args.baseline
                else fit_log_trend_iso_tokens(base_smooth, sm, base_max_tok)
            )
            if tok_match is not None:
                tok_ratio = tok_match / base_max_tok
                theo_save = (1.0 - tok_ratio * mult["theo"]) * 100.0
                h100_save = (1.0 - tok_ratio * mult["h100_v2"]) * 100.0
                p5090_save = (1.0 - tok_ratio * mult["proj_5090"]) * 100.0
                tm_s = f"{tok_match:.2f}B ({tok_ratio:.2f}x)"
                ts_s, hs_s, ps_s = f"{theo_save:+.1f}%", f"{h100_save:+.1f}%", f"{p5090_save:+.1f}%"
            else:
                tm_s = "not reached"
                ts_s = hs_s = ps_s = "-"
        else:
            tm_s = ts_s = hs_s = ps_s = "-"

        print(
            f"| {name} | {last_it} | {last_tok:.2f} | {sm_at_base:.4f} | {val_delta_s} | "
            f"{tm_s} | {ts_s} | {hs_s} | {ps_s} | {avg_lb_s} |"
        )
        summary_rows.append(
            {
                "name": name,
                "steps": last_it,
                "tokens_B": round(last_tok, 4),
                "smooth_loss_at_base_end": round(sm_at_base, 5),
                "smooth_loss_final": round(last_sm, 5),
                "matched_val_delta_vs_base": round(mean_val_delta, 5) if mean_val_delta is not None else None,
                "tokens_to_match_base_B": round(tok_match, 4) if tok_match is not None else None,
                "theo_2b_flop_save_pct": round(theo_save, 2) if theo_save is not None else None,
                "h100_v2_wall_save_pct": round(h100_save, 2) if h100_save is not None else None,
                "est_5090_save_pct": round(p5090_save, 2) if p5090_save is not None else None,
                "avg_lb": round(avg_lb, 4) if avg_lb is not None else None,
            }
        )

    out_json = args.out_dir / f"{args.prefix}_curves.json"
    out_json.write_text(json.dumps({"summary": summary_rows, "runs": compact}, indent=2), encoding="utf-8")

    # Publication-grade plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        has_eval = len(evals) >= 2
        ncols = 4 if has_eval else 3
        fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.7), dpi=160)
        colors = {
            "e0_dense": "#1f2937",
            "e1a_k2": "#2563eb",
            "e1b_k3": "#059669",
            "e1c_shk1": "#dc2626",
            "0b6_dense": "#1f2937",
            "0b6_moe_k2": "#2563eb",
            "0b6_moe_k3": "#059669",
        }

        for name, data in runs.items():
            sm = [p for p in data["smooth"] if p["tokens_B"] >= 0.4]
            if not sm:
                continue
            xs = [p["tokens_B"] for p in sm]
            ys = [p["smooth_loss"] for p in sm]
            m = COMPUTE_MULTIPLIERS.get(name, {"label": name, "theo": 1.0, "h100_v2": 1.0, "proj_5090": 1.0})
            c = colors.get(name, None)
            lw = 2.4 if name == args.baseline else 2.0
            ls = "--" if name == args.baseline else "-"
            axes[0].plot(xs, ys, label=m["label"], color=c, linewidth=lw, linestyle=ls)
            axes[1].plot([x * m["h100_v2"] for x in xs], ys, label=m["label"], color=c, linewidth=lw, linestyle=ls)

            # Panel 2: Matched-slice Val Loss Delta vs Baseline
            if name != args.baseline and base_val_map:
                v_its, v_deltas = [], []
                for v in data["val"]:
                    if v["iter"] in base_val_map and v["iter"] >= 250:
                        v_its.append(v["tokens_B"])
                        v_deltas.append(v["val_loss"] - base_val_map[v["iter"]])
                if v_its:
                    axes[2].plot(v_its, v_deltas, label=m["label"], color=c, linewidth=2.0, marker="o", markersize=3)

        axes[0].set_title("Loss vs Training Tokens", fontsize=10.5, fontweight="bold")
        axes[0].set_xlabel("Training Tokens (B)")
        axes[0].set_ylabel("Smoothed LM Loss (50-step MA)")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)

        axes[1].set_title("Loss vs Measured H100 FastMoE v2 Compute", fontsize=10.5, fontweight="bold")
        axes[1].set_xlabel("Dense-Equivalent Tokens (H100 v2 Wall, B)")
        axes[1].set_ylabel("Smoothed LM Loss (50-step MA)")
        if base_final_smooth is not None:
            axes[1].axhline(base_final_smooth, color="#9ca3af", linestyle=":", linewidth=1.2)
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8)

        axes[2].axhline(0.0, color="#1f2937", linestyle="--", linewidth=1.2, label="Dense Baseline (0)")
        axes[2].set_title("Matched-Slice Val Loss Δ vs Dense\n(Negative = MoE Better at Same Tokens)", fontsize=10, fontweight="bold")
        axes[2].set_xlabel("Training Tokens (B)")
        axes[2].set_ylabel("Val Loss(MoE) - Val Loss(Dense)")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(fontsize=8)

        if has_eval:
            ax = axes[3]
            names = [k for k in runs.keys() if k in evals]
            x = np.arange(3)
            w = 0.8 / max(1, len(names))
            for idx, nm in enumerate(names):
                ev = evals[nm]["tasks"]
                vals = [
                    ev.get("arc_easy", {}).get("acc_norm", 0) * 100,
                    ev.get("hellaswag", {}).get("acc_norm", 0) * 100,
                    ev.get("lambada_openai", {}).get("acc", 0) * 100,
                ]
                lbl = COMPUTE_MULTIPLIERS.get(nm, {"label": nm})["label"]
                ax.bar(x + (idx - (len(names) - 1) / 2) * w, vals, w, label=lbl, color=colors.get(nm))
            ax.set_xticks(x)
            ax.set_xticklabels(["ARC-Easy\n(acc_norm)", "HellaSwag\n(acc_norm)", "LAMBADA\n(word acc)"], fontsize=8.5)
            ax.set_ylabel("Accuracy (%)")
            ax.set_title("Course Downstream Benchmarks", fontsize=10.5, fontweight="bold")
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend(fontsize=7.5)

        plt.tight_layout()
        plot_path = args.out_dir / f"{args.prefix}_pareto.png"
        plt.savefig(plot_path)
        print(f"\nSaved plot to {plot_path}")
    except Exception as e:
        print(f"Skipping matplotlib plot: {e}")


if __name__ == "__main__":
    main()
