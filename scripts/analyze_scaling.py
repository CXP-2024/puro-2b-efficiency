#!/usr/bin/env python3
"""Parse Puro-Megatron training logs for E0/E1 scaling runs, compute compute-matched
iso-loss speedups (theoretical FLOPs, measured H100 FastMoE v2 wall-clock, and
projected RTX 5090 GPU-hours), and generate publication-quality comparison plots.
"""

import argparse
import json
import re
from pathlib import Path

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
#   - theo_flop_mult: exact Megatron theoretical FLOPs ratio vs Puro-2B Dense (54.05% MLP share)
#   - h100_bf16_mult: measured 28L Puro-2B 2xH100 FastGroupedMoE v2 fwd+bwd ratio (job 38279, mbs=4)
#   - proj_5090_mult: conservative RTX 5090 projection (2.5x lower compute/BW ridge -> ~70% of ideal FLOP saving realized)
COMPUTE_MULTIPLIERS = {
    "e0_dense": {"label": "E0: Dense 0.17B", "theo": 1.000, "h100_v2": 1.000, "proj_5090": 1.000},
    "e1a_k2": {"label": "E1a: MoE 16x192 k=2 (ALF)", "theo": 0.595, "h100_v2": 0.769, "proj_5090": 0.690},
    "e1b_k3": {"label": "E1b: MoE 16x192 k=3 (ALF)", "theo": 0.662, "h100_v2": 0.850, "proj_5090": 0.760},
    "e1c_shk1": {"label": "E1c: 1 Shared + 15x192 k=1 (ALF)", "theo": 0.595, "h100_v2": 0.754, "proj_5090": 0.680},
}


def parse_training_log(path: Path, seq_len: int = 4096) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    train_pts = []
    val_pts = {}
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
            train_pts.append(pt)
            continue
        mv = VAL_RE.search(line)
        if mv:
            it = int(mv.group(1))
            val_pts[it] = float(mv.group(2))

    # Map val_pts to token count via nearest train_pt
    iter_to_tok = {p["iter"]: p["tokens_B"] for p in train_pts}
    val_list = []
    for it in sorted(val_pts):
        tok_b = iter_to_tok.get(it)
        if tok_b is None and train_pts:
            # Estimate from last known samples/iter
            s_per_it = train_pts[-1]["samples"] / max(train_pts[-1]["iter"], 1)
            tok_b = it * s_per_it * seq_len / 1e9
        val_list.append({"iter": it, "tokens_B": round(tok_b or 0.0, 4), "val_loss": val_pts[it]})

    return {"train": train_pts, "val": val_list}


def interpolate_tokens_for_loss(val_list: list[dict], target_loss: float) -> float | None:
    """Linearly interpolate tokens_B at which val_loss first reaches target_loss."""
    for i in range(1, len(val_list)):
        l0, l1 = val_list[i - 1]["val_loss"], val_list[i]["val_loss"]
        t0, t1 = val_list[i - 1]["tokens_B"], val_list[i]["tokens_B"]
        if l0 >= target_loss >= l1 and l0 > l1:
            frac = (l0 - target_loss) / (l0 - l1)
            return t0 + frac * (t1 - t0)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True, help="Pairs of name=path")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = {}
    for spec in args.logs:
        name, path_s = spec.split("=", 1)
        runs[name] = parse_training_log(Path(path_s))

    # Save compact summary JSON (thin train points to every 25 iters for repo cleanliness)
    compact = {}
    for name, data in runs.items():
        thin_train = [p for p in data["train"] if p["iter"] == 1 or p["iter"] % 25 == 0 or p is data["train"][-1]]
        compact[name] = {"train": thin_train, "val": data["val"]}
    (args.out_dir / "scaling_0b17_curves.json").write_text(json.dumps(compact, indent=2), encoding="utf-8")

    # Summary table
    e0_val = runs.get("e0_dense", {}).get("val", [])
    e0_final_loss = e0_val[-1]["val_loss"] if e0_val else None
    e0_final_tok = e0_val[-1]["tokens_B"] if e0_val else None

    print("| Model | Steps | Tokens (B) | Final Val Loss | vs E0 Loss | Tokens to Match E0 | Theo FLOP Save | H100 v2 Wall Save | Est 5090 Save | Avg LB |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, data in runs.items():
        tr = data["train"]
        vl = data["val"]
        if not tr:
            print(f"| {name} | 0 | 0 | - | - | - | - | - | - | - |")
            continue
        last_it = tr[-1]["iter"]
        last_tok = tr[-1]["tokens_B"]
        last_vl = vl[-1]["val_loss"] if vl else None
        delta_vl = f"{last_vl - e0_final_loss:+.4f}" if (last_vl and e0_final_loss) else "-"
        lb_vals = [p["lb_loss"] for p in tr[-100:] if "lb_loss" in p]
        avg_lb = f"{sum(lb_vals)/len(lb_vals):.3f}" if lb_vals else "-"

        mult = COMPUTE_MULTIPLIERS.get(name, {"theo": 1.0, "h100_v2": 1.0, "proj_5090": 1.0})
        if e0_final_loss and e0_final_tok and vl:
            tok_match = interpolate_tokens_for_loss(vl, e0_final_loss)
            if tok_match is not None:
                tok_ratio = tok_match / e0_final_tok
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
            f"| {name} | {last_it} | {last_tok:.2f} | {last_vl:.4f} | {delta_vl} | "
            f"{tm_s} | {ts_s} | {hs_s} | {ps_s} | {avg_lb} |"
        )

    # Optional matplotlib plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
        colors = {"e0_dense": "#1f2937", "e1a_k2": "#2563eb", "e1b_k3": "#059669", "e1c_shk1": "#dc2626"}

        for name, data in runs.items():
            vl = [p for p in data["val"] if p["tokens_B"] > 0]
            if not vl:
                continue
            xs = [p["tokens_B"] for p in vl]
            ys = [p["val_loss"] for p in vl]
            m = COMPUTE_MULTIPLIERS.get(name, {"label": name, "theo": 1.0, "h100_v2": 1.0, "proj_5090": 1.0})
            c = colors.get(name, None)
            lw = 2.4 if name == "e0_dense" else 2.0
            axes[0].plot(xs, ys, label=m["label"], color=c, linewidth=lw)
            axes[1].plot([x * m["theo"] for x in xs], ys, label=m["label"], color=c, linewidth=lw)
            axes[2].plot([x * m["h100_v2"] for x in xs], ys, label=m["label"], color=c, linewidth=lw)

        titles = [
            "Val Loss vs Training Tokens",
            "Val Loss vs Iso-FLOPs (2B Scale)",
            "Val Loss vs Measured H100 FastMoE v2 Compute",
        ]
        xlabels = ["Tokens (B)", "Dense-Equivalent Tokens (Theo FLOPs, B)", "Dense-Equivalent Tokens (H100 v2 Wall, B)"]
        for ax, ti, xl in zip(axes, titles, xlabels):
            ax.set_title(ti, fontsize=11, fontweight="bold")
            ax.set_xlabel(xl)
            ax.set_ylabel("Validation LM Loss (13-shard Puro Phase1)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8.5)
        plt.tight_layout()
        plot_path = args.out_dir / "scaling_0b17_pareto.png"
        plt.savefig(plot_path)
        print(f"\nSaved plot to {plot_path}")
    except Exception as e:
        print(f"Skipping matplotlib plot: {e}")


if __name__ == "__main__":
    main()
