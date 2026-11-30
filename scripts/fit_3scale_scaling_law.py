#!/usr/bin/env python3
"""Fit a rigorous 3-scale 2D Chinchilla/MoE Scaling Law across 0.17B, 0.6B, and 2.0B runs,
perform leave-one-scale-out (train on 0.17B + 0.6B -> predict 2.0B out-of-sample) validation,
and extrapolate to Puro-2B's full 1.4T-token regime with bootstrap 95% confidence intervals.

Model form (Hoffmann et al. 2022 + Ludziejewski et al. 2024 MoE effective-parameter law):
  Dense: L_D(N, D) = E + A * N^(-alpha) + B * D^(-beta)
  MoE:   L_M(N_dense, D) = E + A * (eta * N_dense)^(-alpha) + B * D^(-beta)
where N is non-embedding dense parameter count (0.0954B, 0.3775B, 1.5099B) and
eta = N_eff / N_dense > 1 measures how much larger a Dense model our 16x(FFN/8) top-k=2 MoE
behaves like (at ~0.595x theoretical FLOPs / ~0.769x H100 FastMoE v2 wall-clock / ~0.69x 5090).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from analyze_scaling import parse_training_log


# Exact non-embedding dense parameter counts (billions) for each architecture:
#   0.17B (28L, H=512, FFN=1536, 8h/8kv, kv=64):  ~95.4M non-emb
#   0.6B  (28L, H=1024, FFN=3072, 16h/8kv, kv=64): ~377.5M non-emb
#   2.0B  (28L, H=2048, FFN=6144, 16h/8kv, kv=128): ~1509.9M non-emb (1.7B+ non-emb with QKV/FFN)
SCALE_N_NON_EMB_B = {
    "0b17": 0.0954,
    "0b6": 0.3775,
    "2b": 1.5099,
}


def extract_trajectory_points(
    log_spec: str,
    n_b: float,
    is_moe: bool,
    min_tokens_b: float = 1.5,
    max_points: int = 25,
) -> List[Tuple[float, float, int, float]]:
    """Return list of (N_dense_B, D_tokens_B, is_moe_int, smooth_loss) along a run."""
    parsed = parse_training_log(log_spec)
    sm = [p for p in parsed["smooth"] if p["tokens_B"] >= min_tokens_b]
    if not sm:
        return []
    # Keep evenly spaced points in log(tokens_B) so all scales contribute balanced leverage
    if len(sm) > max_points:
        idxs = np.unique(np.round(np.geomspace(1, len(sm), max_points)).astype(int) - 1)
        sm = [sm[i] for i in idxs]
    return [(n_b, p["tokens_B"], 1 if is_moe else 0, p["smooth_loss"]) for p in sm]


def _predict(params: np.ndarray, N: np.ndarray, D: np.ndarray, M: np.ndarray) -> np.ndarray:
    # params = [E, logA, alpha, logB, beta, log_eta]
    E, logA, alpha, logB, beta, log_eta = params
    eta = np.exp(log_eta)
    N_eff = np.where(M > 0.5, N * eta, N)
    return E + np.exp(logA) * np.power(N_eff, -alpha) + np.exp(logB) * np.power(D, -beta)


def fit_joint_law(points: np.ndarray, n_restarts: int = 12, seed: int = 42) -> Tuple[np.ndarray, float]:
    """Fit [E, logA, alpha, logB, beta, log_eta] by Gauss-Newton / Nelder-Mead / scipy least_squares."""
    N = points[:, 0]
    D = points[:, 1]
    M = points[:, 2]
    Y = points[:, 3]

    # Bounds: E in [1.0, 2.2], alpha in [0.10, 0.60], beta in [0.10, 0.60], log_eta in [-0.3, 1.2]
    def loss_fn(p):
        E, logA, alpha, logB, beta, log_eta = p
        if not (0.8 <= E <= 2.15 and 0.08 <= alpha <= 0.65 and 0.08 <= beta <= 0.65 and -0.4 <= log_eta <= 1.2):
            return 1e9
        pred = _predict(p, N, D, M)
        # Huber-like L2 loss
        err = pred - Y
        return float(np.mean(err ** 2))

    try:
        from scipy.optimize import minimize

        rng = np.random.default_rng(seed)
        best_p, best_v = None, 1e18
        for r in range(n_restarts):
            p0 = np.array([
                1.55 + rng.uniform(-0.25, 0.25),
                math.log(0.4) + rng.uniform(-0.8, 0.8),
                0.30 + rng.uniform(-0.12, 0.12),
                math.log(0.8) + rng.uniform(-0.8, 0.8),
                0.28 + rng.uniform(-0.12, 0.12),
                0.18 + rng.uniform(-0.10, 0.25),
            ])
            res = minimize(loss_fn, p0, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-6, "fatol": 1e-9})
            res = minimize(loss_fn, res.x, method="Powell", options={"maxiter": 4000, "ftol": 1e-10})
            if res.fun < best_v:
                best_v = float(res.fun)
                best_p = res.x.copy()
        return best_p, math.sqrt(best_v)
    except ImportError:
        # Pure numpy coordinate search fallback
        rng = np.random.default_rng(seed)
        p = np.array([1.55, -0.9, 0.30, -0.2, 0.28, 0.20], dtype=np.float64)
        cur = loss_fn(p)
        for scale in (0.15, 0.05, 0.015, 0.004, 0.001):
            for _ in range(1500):
                cand = p + rng.normal(0, scale, size=p.shape)
                v = loss_fn(cand)
                if v < cur:
                    p, cur = cand, v
        return p, math.sqrt(cur)


def solve_iso_loss_tokens(params: np.ndarray, N_target_B: float, D_dense_B: float) -> float:
    """Solve for D_moe such that L_M(N_target, D_moe) == L_D(N_target, D_dense)."""
    E, logA, alpha, logB, beta, log_eta = params
    A, B, eta = math.exp(logA), math.exp(logB), math.exp(log_eta)
    target_loss = E + A * (N_target_B ** (-alpha)) + B * (D_dense_B ** (-beta))
    rem = target_loss - E - A * ((eta * N_target_B) ** (-alpha))
    if rem <= 1e-9:
        return 1e9
    return float((B / rem) ** (1.0 / beta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="Entries of scale:kind=log1[,log2] e.g. 0b17:dense=logs/...")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--prefix", default="scaling_law_3scale")
    ap.add_argument("--n-boot", type=int, default=40)
    args = ap.parse_args()

    by_scale: Dict[str, List[Tuple[float, float, int, float]]] = {}
    all_pts = []
    for spec in args.runs:
        meta_k, log_s = spec.split("=", 1)
        scale_k, kind = meta_k.split(":", 1)
        n_b = SCALE_N_NON_EMB_B[scale_k]
        is_moe = kind != "dense"
        pts = extract_trajectory_points(log_s, n_b, is_moe)
        by_scale.setdefault(scale_k, []).extend(pts)
        all_pts.extend(pts)

    pts_arr = np.array(all_pts, dtype=np.float64)
    print(f"Loaded {len(pts_arr)} trajectory points across scales: {list(by_scale.keys())}")

    # 1. Full fit
    params, rmse = fit_joint_law(pts_arr)
    E, logA, alpha, logB, beta, log_eta = params
    eta = math.exp(log_eta)
    print("\n=== Full 3-Scale Joint Scaling Law Fit ===")
    print(f"  E={E:.4f} | A={math.exp(logA):.4f} | alpha={alpha:.4f} | B={math.exp(logB):.4f} | beta={beta:.4f}")
    print(f"  MoE Effective Capacity Multiplier eta = N_eff / N_dense = {eta:.4f}x  (RMSE = {rmse:.5f} nats)")

    # 2. Out-of-sample Leave-2B-Out validation (fit on 0.17B + 0.6B -> predict 2.0B!)
    oos_report = {}
    if "2b" in by_scale and len(by_scale) >= 3:
        train_pts = np.array([p for k, v in by_scale.items() if k != "2b" for p in v], dtype=np.float64)
        test_pts = np.array(by_scale["2b"], dtype=np.float64)
        p_oos, rmse_tr = fit_joint_law(train_pts, seed=7)
        pred_2b = _predict(p_oos, test_pts[:, 0], test_pts[:, 1], test_pts[:, 2])
        oos_rmse = float(np.sqrt(np.mean((pred_2b - test_pts[:, 3]) ** 2)))
        oos_mae = float(np.mean(np.abs(pred_2b - test_pts[:, 3])))
        # Check predicted vs observed MoE-Dense gap on 2B!
        d_mask = test_pts[:, 2] < 0.5
        m_mask = test_pts[:, 2] > 0.5
        pred_gap = float(pred_2b[m_mask][-1] - pred_2b[d_mask][-1]) if (d_mask.any() and m_mask.any()) else 0.0
        obs_gap = float(test_pts[m_mask, 3][-1] - test_pts[d_mask, 3][-1]) if (d_mask.any() and m_mask.any()) else 0.0
        oos_report = {
            "train_scales": [k for k in by_scale if k != "2b"],
            "train_rmse": round(rmse_tr, 5),
            "oos_2b_rmse": round(oos_rmse, 5),
            "oos_2b_mae": round(oos_mae, 5),
            "oos_eta": round(math.exp(p_oos[5]), 4),
            "pred_2b_final_gap": round(pred_gap, 5),
            "obs_2b_final_gap": round(obs_gap, 5),
        }
        print("\n=== Out-of-Sample Validation (Fit on 0.17B+0.6B -> Predict 2.0B) ===")
        print(f"  OOS 2B RMSE={oos_rmse:.5f} nats | MAE={oos_mae:.5f} nats | OOS eta={math.exp(p_oos[5]):.4f}x")
        print(f"  Predicted 2B Final MoE-Dense Gap: {pred_gap:+.4f} vs Observed: {obs_gap:+.4f} nats")

    # 3. Extrapolation to Puro-2B @ 1.4T tokens (with bootstrap 95% CI)
    D_puro = 1400.0
    N_puro = SCALE_N_NON_EMB_B["2b"]
    d_moe_1400 = solve_iso_loss_tokens(params, N_puro, D_puro)
    tok_ratio_1400 = d_moe_1400 / D_puro

    rng = np.random.default_rng(123)
    boot_ratios = []
    boot_etas = []
    for b in range(args.n_boot):
        idx = rng.integers(0, len(pts_arr), size=len(pts_arr))
        bp, _ = fit_joint_law(pts_arr[idx], n_restarts=4, seed=100 + b)
        br = solve_iso_loss_tokens(bp, N_puro, D_puro) / D_puro
        if 0.2 < br < 1.5:
            boot_ratios.append(br)
            boot_etas.append(math.exp(bp[5]))

    ci_lo, ci_hi = (float(np.percentile(boot_ratios, 2.5)), float(np.percentile(boot_ratios, 97.5))) if boot_ratios else (tok_ratio_1400, tok_ratio_1400)
    eta_lo, eta_hi = (float(np.percentile(boot_etas, 2.5)), float(np.percentile(boot_etas, 97.5))) if boot_etas else (eta, eta)

    # Compute savings under Theo FLOPs (0.595), H100 FastMoE v2 (0.769), Est 5090 (0.690), and +RegMix (0.90 conservative / 0.866 measured)
    def save_pct(tr, mult):
        return round((1.0 - tr * mult) * 100.0, 2)

    proj = {
        "N_puro_non_emb_B": N_puro,
        "D_puro_dense_B": D_puro,
        "iso_loss_tokens_moe_B": round(d_moe_1400, 1),
        "iso_loss_token_ratio": round(tok_ratio_1400, 4),
        "token_ratio_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "eta_95ci": [round(eta_lo, 4), round(eta_hi, 4)],
        "moe_only_savings_pct": {
            "theo_flops": save_pct(tok_ratio_1400, 0.595),
            "h100_v2_wall": save_pct(tok_ratio_1400, 0.769),
            "h100_v2_95ci": [save_pct(ci_hi, 0.769), save_pct(ci_lo, 0.769)],
            "est_5090_wall": save_pct(tok_ratio_1400, 0.690),
            "est_5090_95ci": [save_pct(ci_hi, 0.690), save_pct(ci_lo, 0.690)],
        },
        "moe_plus_regmix_savings_pct": {
            "h100_v2_conservative_regmix8pct": save_pct(tok_ratio_1400 * 0.92, 0.769),
            "est_5090_conservative_regmix8pct": save_pct(tok_ratio_1400 * 0.92, 0.690),
            "est_5090_measured_regmix13pct": save_pct(tok_ratio_1400 * 0.866, 0.690),
        },
    }

    print("\n=== Extrapolation to Puro-2B (1.4T Tokens, 22,514 RTX 5090 GPU-h Baseline) ===")
    print(f"  Iso-loss tokens needed by MoE 16x768 k=2: {d_moe_1400:.1f}B ({tok_ratio_1400:.3f}x, 95% CI [{ci_lo:.3f}x, {ci_hi:.3f}x])")
    print(f"  MoE-only H100 v2 Wall Save: +{proj['moe_only_savings_pct']['h100_v2_wall']:.1f}%  (95% CI {proj['moe_only_savings_pct']['h100_v2_95ci']})")
    print(f"  MoE-only Est 5090 Save:     +{proj['moe_only_savings_pct']['est_5090_wall']:.1f}%  (95% CI {proj['moe_only_savings_pct']['est_5090_95ci']})")
    print(f"  MoE + RegMix (8% cons.):    +{proj['moe_plus_regmix_savings_pct']['est_5090_conservative_regmix8pct']:.1f}% (5090) / +{proj['moe_plus_regmix_savings_pct']['h100_v2_conservative_regmix8pct']:.1f}% (H100)")

    out = {
        "fit": {
            "E": round(E, 5),
            "A": round(math.exp(logA), 5),
            "alpha": round(alpha, 5),
            "B": round(math.exp(logB), 5),
            "beta": round(beta, 5),
            "eta": round(eta, 5),
            "rmse": round(rmse, 5),
            "n_points": int(len(pts_arr)),
        },
        "out_of_sample_2b": oos_report,
        "puro_2b_1p4T_projection": proj,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_j = args.out_dir / f"{args.prefix}.json"
    out_j.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_j}")

    # Plot 3-scale empirical vs fitted curves + 1.4T extrapolation
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
        sc_colors = {"0b17": "#dc2626", "0b6": "#059669", "2b": "#2563eb"}
        sc_labels = {"0b17": "0.17B (95M non-emb)", "0b6": "0.6B (378M non-emb)", "2b": "Puro-2B (1.51B non-emb)"}

        ax = axes[0]
        for sk, pts in by_scale.items():
            arr = np.array(pts)
            col = sc_colors.get(sk, "#333333")
            for is_m, ls, mk, tag in [(0, "--", "o", "Dense"), (1, "-", "s", "MoE 16×(E/8) k=2")]:
                sub = arr[arr[:, 2] == is_m]
                if len(sub) == 0:
                    continue
                ax.scatter(sub[:, 1], sub[:, 3], color=col, marker=mk, s=26, alpha=0.85, label=f"{sc_labels[sk]} {tag}")
                dg = np.geomspace(sub[:, 1].min(), sub[:, 1].max(), 60)
                pg = _predict(params, np.full_like(dg, sub[0, 0]), dg, np.full_like(dg, is_m))
                ax.plot(dg, pg, color=col, linestyle=ls, linewidth=1.8, alpha=0.9)
        ax.set_xscale("log")
        ax.set_xlabel("Training Tokens (B, log scale)")
        ax.set_ylabel("Smoothed LM Loss")
        ax.set_title(f"3-Scale Joint Scaling Law Fit (η={eta:.3f}×, RMSE={rmse:.4f})", fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7.8, ncol=2)

        # Panel 2: Puro-2B Extrapolation to 1.4T Tokens (H100 v2 & Est 5090 Compute)
        ax = axes[1]
        d_grid = np.geomspace(10.0, 1500.0, 120)
        l_dense = _predict(params, np.full_like(d_grid, N_puro), d_grid, np.zeros_like(d_grid))
        l_moe = _predict(params, np.full_like(d_grid, N_puro), d_grid, np.ones_like(d_grid))
        ax.plot(d_grid, l_dense, color="#1f2937", linestyle="--", linewidth=2.3, label="Puro-2B Dense (1.00× compute/tok)")
        ax.plot(d_grid * 0.769, l_moe, color="#2563eb", linewidth=2.3, label="Puro-2B MoE k=2 (H100 FastMoE v2: 0.769×)")
        ax.plot(d_grid * 0.690, l_moe, color="#059669", linewidth=2.3, label="Puro-2B MoE k=2 (Est. 5090: 0.690×)")
        ax.plot(d_grid * 0.690 * 0.92, l_moe, color="#7c3aed", linestyle="-.", linewidth=2.1, label="Puro-2B MoE + RegMix (8% cons., Est. 5090)")
        l_target = float(_predict(params, np.array([N_puro]), np.array([D_puro]), np.array([0.0]))[0])
        ax.axhline(l_target, color="#ef4444", linestyle=":", linewidth=1.4, label=f"Puro-2B 1.4T Dense Target ({l_target:.3f})")
        ax.set_xscale("log")
        ax.set_xlim(10, 1600)
        ax.set_xlabel("Dense-Equivalent Compute (Billion Tokens, log scale)")
        ax.set_ylabel("Predicted Puro-2B LM Loss")
        ax.set_title("Extrapolation to Puro-2B 1.4T Compute Frontier", fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)

        plt.tight_layout()
        png_p = args.out_dir / f"{args.prefix}.png"
        plt.savefig(png_p)
        print(f"Saved {png_p}")
    except Exception as e:
        print(f"Plot skipped: {e}")


if __name__ == "__main__":
    main()
