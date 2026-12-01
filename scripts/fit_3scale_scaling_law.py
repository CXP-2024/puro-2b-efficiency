#!/usr/bin/env python3
"""Fit a rigorous 3-scale 2D Chinchilla/MoE Scaling Law across 0.17B, 0.6B, and 2.0B runs,
perform leave-2B-out out-of-sample validation (fit on 0.17B + 0.6B -> predict 2.0B),
and extrapolate to Puro-2B's full 1.4T-token regime with bootstrap 95% confidence intervals.

Supports TWO complementary, cross-checked fits:
  1. Trajectory fit across training logs with explicit dataset-distribution shift `delta_pub`
     (identified cleanly because 0.6B ran on BOTH Public 205B and Full 1.445T Nemotron!).
     Model form (Hoffmann et al. 2022 + Ludziejewski et al. 2024 MoE effective-parameter law):
       L(N, D, M, P) = E + delta_pub * P + A * (N * eta^M)^(-alpha) + B * D^(-beta)
     where N is non-embedding dense parameter count (0.0954B, 0.3775B, 1.5099B),
     M in {0, 1} indicates 16x(FFN/8) top-k=2 MoE, P in {0, 1} indicates Public-205B corpus,
     and eta = N_eff / N_dense > 1 is the MoE effective-capacity multiplier.
  2. Uniform-validation fit across identical-distribution 1.445T `valid/phase1` & `valid/phase2`
     checkpoint evaluations (zero dataset shift!) across 0.17B, 0.6B, and 2.0B.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from analyze_scaling import parse_training_log


SCALE_N_NON_EMB_B = {
    "0b17": 0.0954,
    "0b6": 0.3775,
    "2b": 1.5099,
}


def extract_trajectory_points(
    log_spec: str,
    n_b: float,
    is_moe: bool,
    is_public: bool,
    min_tokens_b: float = 1.5,
    max_points: int = 24,
) -> List[Tuple[float, float, int, int, float]]:
    """Return list of (N_dense_B, D_tokens_B, is_moe, is_public, smooth_loss) along a run."""
    parsed = parse_training_log(log_spec)
    sm = [p for p in parsed["smooth"] if p["tokens_B"] >= min_tokens_b]
    if not sm:
        return []
    if len(sm) > max_points:
        idxs = np.unique(np.round(np.geomspace(1, len(sm), max_points)).astype(int) - 1)
        sm = [sm[i] for i in idxs]
    return [
        (n_b, p["tokens_B"], 1 if is_moe else 0, 1 if is_public else 0, p["smooth_loss"])
        for p in sm
    ]


def _predict(params: np.ndarray, N: np.ndarray, D: np.ndarray, M: np.ndarray, P: np.ndarray) -> np.ndarray:
    # params = [E, logA, alpha, logB, beta, log_eta, delta_pub]
    E, logA, alpha, logB, beta, log_eta, delta_pub = params
    eta = np.exp(log_eta)
    N_eff = np.where(M > 0.5, N * eta, N)
    return E + delta_pub * P + np.exp(logA) * np.power(N_eff, -alpha) + np.exp(logB) * np.power(D, -beta)


def fit_joint_law(
    points: np.ndarray,
    fit_delta_pub: bool = True,
    n_restarts: int = 14,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Fit [E, logA, alpha, logB, beta, log_eta, delta_pub] by multi-start Nelder-Mead + Powell."""
    N = points[:, 0]
    D = points[:, 1]
    M = points[:, 2]
    P = points[:, 3]
    Y = points[:, 4]

    has_both_corpora = fit_delta_pub and (P.min() < 0.5 < P.max())

    def loss_fn(p):
        E, logA, alpha, logB, beta, log_eta, delta_pub = p
        if not has_both_corpora:
            delta_pub = 0.0
        if not (
            0.8 <= E <= 2.15
            and 0.08 <= alpha <= 0.65
            and 0.08 <= beta <= 0.65
            and -0.4 <= log_eta <= 1.2
            and -0.8 <= delta_pub <= 0.8
        ):
            return 1e9
        pred = _predict(np.array([E, logA, alpha, logB, beta, log_eta, delta_pub]), N, D, M, P)
        err = pred - Y
        return float(np.mean(err ** 2))

    rng = np.random.default_rng(seed)
    lo = np.array([0.80, -4.0, 0.08, -4.0, 0.08, -0.40, -0.80 if has_both_corpora else 0.0])
    hi = np.array([2.15,  3.0, 0.65,  3.0, 0.65,  1.20,  0.80 if has_both_corpora else 0.0])

    def eval_res(p):
        E, logA, alpha, logB, beta, log_eta, delta_pub = p
        if not has_both_corpora:
            delta_pub = 0.0
        eta = math.exp(log_eta)
        N_eff = np.where(M > 0.5, N * eta, N)
        tA = math.exp(logA) * np.power(N_eff, -alpha)
        tB = math.exp(logB) * np.power(D, -beta)
        pred = E + delta_pub * P + tA + tB
        r = pred - Y
        # Analytic Jacobian (n, 7)
        J = np.empty((len(Y), 7), dtype=np.float64)
        J[:, 0] = 1.0
        J[:, 1] = tA
        J[:, 2] = -tA * np.log(N_eff)
        J[:, 3] = tB
        J[:, 4] = -tB * np.log(D)
        J[:, 5] = np.where(M > 0.5, -alpha * tA, 0.0)
        J[:, 6] = P if has_both_corpora else 0.0
        return r, J

    best_p, best_v = None, 1e18
    for _ in range(n_restarts):
        p = np.array([
            1.55 + rng.uniform(-0.25, 0.25),
            math.log(0.45) + rng.uniform(-0.8, 0.8),
            0.30 + rng.uniform(-0.12, 0.12),
            math.log(0.85) + rng.uniform(-0.8, 0.8),
            0.28 + rng.uniform(-0.12, 0.12),
            0.22 + rng.uniform(-0.12, 0.28),
            (-0.20 + rng.uniform(-0.15, 0.15)) if has_both_corpora else 0.0,
        ], dtype=np.float64)
        p = np.clip(p, lo, hi)
        lam = 1e-2
        r, J = eval_res(p)
        cur = float(np.mean(r * r))
        for _it in range(120):
            JTJ = J.T @ J
            g = J.T @ r
            diag = np.maximum(np.diag(JTJ), 1e-8)
            try:
                step = -np.linalg.solve(JTJ + lam * np.diag(diag), g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            cand = np.clip(p + step, lo, hi)
            if not has_both_corpora:
                cand[6] = 0.0
            rc, Jc = eval_res(cand)
            vc = float(np.mean(rc * rc))
            if vc < cur:
                if abs(cur - vc) < 1e-12:
                    p, cur = cand, vc
                    break
                p, r, J, cur = cand, rc, Jc, vc
                lam = max(lam * 0.3, 1e-7)
            else:
                lam = min(lam * 5.0, 1e6)
        if cur < best_v:
            best_v = cur
            best_p = p.copy()
    return best_p, math.sqrt(best_v)


def solve_iso_loss_tokens(params: np.ndarray, N_target_B: float, D_dense_B: float) -> float:
    """Solve for D_moe such that L_M(N_target, D_moe) == L_D(N_target, D_dense)."""
    E, logA, alpha, logB, beta, log_eta, _ = params
    A, B, eta = math.exp(logA), math.exp(logB), math.exp(log_eta)
    target_loss = E + A * (N_target_B ** (-alpha)) + B * (D_dense_B ** (-beta))
    rem = target_loss - E - A * ((eta * N_target_B) ** (-alpha))
    if rem <= 1e-9:
        return 1e9
    return float((B / rem) ** (1.0 / beta))


def run_eval_json_fit(eval_dir: Path, loss_key: str = "valid_phase1", n_boot: int = 80) -> Optional[Dict]:
    """Fit 3-scale law directly on identical-validation-set checkpoint JSONs (0.17B, 0.6B, 2.0B)."""
    mapping = [
        # (filename, scale_key, is_moe, tokens_B)
        ("eval_v1_0b17_e0_dense_newval.json", "0b17", 0, 20.97),
        ("eval_v1_0b17_e1a_k2_newval.json", "0b17", 1, 20.97),
        ("eval_v2_0b6_dense_2k5.json", "0b6", 0, 5.24),
        ("eval_v2_0b6_dense_5k.json", "0b6", 0, 10.49),
        ("eval_v2_0b6_dense_7k5.json", "0b6", 0, 15.73),
        ("eval_v2_0b6_dense_10k.json", "0b6", 0, 20.97),
        ("eval_v2_0b6_moe_2k5.json", "0b6", 1, 5.24),
        ("eval_v2_0b6_moe_5k.json", "0b6", 1, 10.49),
        ("eval_v2_0b6_moe_7k5.json", "0b6", 1, 15.73),
        ("eval_v2_0b6_moe_10k.json", "0b6", 1, 20.97),
        ("eval_v2_0b6_moe_12k5.json", "0b6", 1, 26.21),
        ("eval_v2_0b6_moe_15k.json", "0b6", 1, 31.46),
        ("eval_v3_2b_dense_2k5.json", "2b", 0, 5.24),
        ("eval_v3_2b_dense_5k.json", "2b", 0, 10.49),
        ("eval_v3b_2b_moe_fixed_2k5.json", "2b", 1, 5.24),
        ("eval_v3b_2b_moe_fixed_5k.json", "2b", 1, 10.49),
    ]
    rows = []
    for fname, sk, is_m, tok_b in mapping:
        fp = eval_dir / fname
        if not fp.exists():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        val = (
            d.get("valid_phase2_loss")
            if loss_key == "valid_phase2"
            else d.get("valid_loss", {}).get("overall_valid")
        )
        if val is None:
            continue
        rows.append((SCALE_N_NON_EMB_B[sk], tok_b, is_m, 0, float(val)))
    if len(rows) < 6:
        return None

    arr = np.array(rows, dtype=np.float64)
    params, rmse = fit_joint_law(arr, fit_delta_pub=False, n_restarts=18, seed=99)
    E, logA, alpha, logB, beta, log_eta, _ = params
    eta = math.exp(log_eta)

    N_puro, D_puro = SCALE_N_NON_EMB_B["2b"], 1400.0
    d_moe_1400 = solve_iso_loss_tokens(params, N_puro, D_puro)
    tok_ratio = d_moe_1400 / D_puro

    rng = np.random.default_rng(777)
    boot_r, boot_e = [], []
    for b in range(n_boot):
        idx = rng.integers(0, len(arr), size=len(arr))
        if len(np.unique(arr[idx, 0])) < 2 or len(np.unique(arr[idx, 2])) < 2:
            continue
        bp, _ = fit_joint_law(arr[idx], fit_delta_pub=False, n_restarts=4, seed=200 + b)
        br = solve_iso_loss_tokens(bp, N_puro, D_puro) / D_puro
        if 0.25 < br < 1.35:
            boot_r.append(br)
            boot_e.append(math.exp(bp[5]))
    ci_lo, ci_hi = (float(np.percentile(boot_r, 2.5)), float(np.percentile(boot_r, 97.5))) if boot_r else (tok_ratio, tok_ratio)
    e_lo, e_hi = (float(np.percentile(boot_e, 2.5)), float(np.percentile(boot_e, 97.5))) if boot_e else (eta, eta)
    return {
        "loss_key": loss_key,
        "n_points": len(rows),
        "E": round(float(E), 5),
        "A": round(math.exp(logA), 5),
        "alpha": round(float(alpha), 5),
        "B": round(math.exp(logB), 5),
        "beta": round(float(beta), 5),
        "eta": round(eta, 4),
        "eta_95ci": [round(e_lo, 4), round(e_hi, 4)],
        "rmse": round(rmse, 5),
        "iso_loss_tokens_moe_B": round(d_moe_1400, 1),
        "iso_loss_token_ratio": round(tok_ratio, 4),
        "token_ratio_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "points": [
            {"N_B": r[0], "D_B": r[1], "is_moe": int(r[2]), "loss": r[4]} for r in rows
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Entries of scale:kind[@corpus]=log1[,log2] e.g. 0b17:dense@public=logs/...",
    )
    ap.add_argument("--eval-dir", type=Path, default=None, help="Optional dir with identical-val JSONs")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    ap.add_argument("--prefix", default="scaling_law_3scale")
    ap.add_argument("--n-boot", type=int, default=60)
    args = ap.parse_args()

    by_scale: Dict[str, List[Tuple[float, float, int, int, float]]] = {}
    all_pts = []
    for spec in args.runs:
        meta_k, log_s = spec.split("=", 1)
        corpus = "nemotron"
        if "@" in meta_k:
            meta_k, corpus = meta_k.split("@", 1)
        scale_k, kind = meta_k.split(":", 1)
        n_b = SCALE_N_NON_EMB_B[scale_k]
        is_moe = kind != "dense"
        is_pub = corpus == "public"
        pts = extract_trajectory_points(log_s, n_b, is_moe, is_pub)
        by_scale.setdefault(scale_k, []).extend(pts)
        all_pts.extend(pts)

    pts_arr = np.array(all_pts, dtype=np.float64)
    print(f"Loaded {len(pts_arr)} trajectory points across scales: {list(by_scale.keys())}")

    # 1. Full 3-scale fit
    params, rmse = fit_joint_law(pts_arr)
    E, logA, alpha, logB, beta, log_eta, delta_pub = params
    eta = math.exp(log_eta)
    print("\n=== Full 3-Scale Joint Trajectory Scaling Law Fit ===")
    print(f"  E={E:.4f} | delta_pub={delta_pub:+.4f} | A={math.exp(logA):.4f} | alpha={alpha:.4f} | B={math.exp(logB):.4f} | beta={beta:.4f}")
    print(f"  MoE Effective Capacity Multiplier eta = N_eff / N_dense = {eta:.4f}x  (RMSE = {rmse:.5f} nats)")

    # 2. Out-of-sample Leave-2B-Out validation (fit on 0.17B + 0.6B -> predict 2.0B!)
    oos_report = {}
    if "2b" in by_scale and len(by_scale) >= 3:
        train_pts = np.array([p for k, v in by_scale.items() if k != "2b" for p in v], dtype=np.float64)
        test_pts = np.array(by_scale["2b"], dtype=np.float64)
        p_oos, rmse_tr = fit_joint_law(train_pts, seed=7)
        pred_2b = _predict(p_oos, test_pts[:, 0], test_pts[:, 1], test_pts[:, 2], test_pts[:, 3])
        oos_rmse = float(np.sqrt(np.mean((pred_2b - test_pts[:, 4]) ** 2)))
        oos_mae = float(np.mean(np.abs(pred_2b - test_pts[:, 4])))
        d_mask = test_pts[:, 2] < 0.5
        m_mask = test_pts[:, 2] > 0.5
        pred_gap = float(pred_2b[m_mask][-1] - pred_2b[d_mask][-1]) if (d_mask.any() and m_mask.any()) else 0.0
        obs_gap = float(test_pts[m_mask, 4][-1] - test_pts[d_mask, 4][-1]) if (d_mask.any() and m_mask.any()) else 0.0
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
    boot_ratios, boot_etas = [], []
    for b in range(args.n_boot):
        idx = rng.integers(0, len(pts_arr), size=len(pts_arr))
        bp, _ = fit_joint_law(pts_arr[idx], n_restarts=4, seed=100 + b)
        br = solve_iso_loss_tokens(bp, N_puro, D_puro) / D_puro
        if 0.2 < br < 1.5:
            boot_ratios.append(br)
            boot_etas.append(math.exp(bp[5]))

    ci_lo, ci_hi = (float(np.percentile(boot_ratios, 2.5)), float(np.percentile(boot_ratios, 97.5))) if boot_ratios else (tok_ratio_1400, tok_ratio_1400)
    eta_lo, eta_hi = (float(np.percentile(boot_etas, 2.5)), float(np.percentile(boot_etas, 97.5))) if boot_etas else (eta, eta)

    # Exact measured 8xH100 2B step-time ratios:
    #   - BF16 PP=1 FastMoE v2 vs BF16 Dense (38576): 1291.6 / 1601.9 = 0.8063
    #   - FP8-Attn+BF16-MoE (38864) vs Full-FP8 Dense (38642): 4.81 / 5.545 = 0.8674
    #   - Theoretical FLOPs (incl. attn O(S^2)): 0.595
    #   - Estimated RTX 5090 (compute-bound, PP=4 DP=24): 0.690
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
            "theo_flops_0p595": save_pct(tok_ratio_1400, 0.595),
            "h100_2b_bf16_0p806": save_pct(tok_ratio_1400, 0.8063),
            "h100_2b_bf16_95ci": [save_pct(ci_hi, 0.8063), save_pct(ci_lo, 0.8063)],
            "h100_2b_fp8_0p867": save_pct(tok_ratio_1400, 0.8674),
            "h100_2b_fp8_95ci": [save_pct(ci_hi, 0.8674), save_pct(ci_lo, 0.8674)],
            "est_5090_0p690": save_pct(tok_ratio_1400, 0.690),
            "est_5090_95ci": [save_pct(ci_hi, 0.690), save_pct(ci_lo, 0.690)],
        },
        "moe_plus_regmix_savings_pct": {
            "h100_2b_fp8_conservative_regmix8pct": save_pct(tok_ratio_1400 * 0.92, 0.8674),
            "h100_2b_bf16_conservative_regmix8pct": save_pct(tok_ratio_1400 * 0.92, 0.8063),
            "est_5090_conservative_regmix8pct": save_pct(tok_ratio_1400 * 0.92, 0.690),
            "est_5090_measured_regmix13pct": save_pct(tok_ratio_1400 * 0.866, 0.690),
        },
    }

    eval_p1 = run_eval_json_fit(args.eval_dir, "valid_phase1", n_boot=args.n_boot) if args.eval_dir else None
    eval_p2 = run_eval_json_fit(args.eval_dir, "valid_phase2", n_boot=args.n_boot) if args.eval_dir else None

    print("\n=== Extrapolation to Puro-2B (1.4T Tokens, 22,514 RTX 5090 GPU-h Baseline) ===")
    print(f"  Iso-loss tokens needed by MoE 16x768 k=2: {d_moe_1400:.1f}B ({tok_ratio_1400:.3f}x, 95% CI [{ci_lo:.3f}x, {ci_hi:.3f}x])")
    print(f"  MoE-only H100 2B BF16 Save: +{proj['moe_only_savings_pct']['h100_2b_bf16_0p806']:.1f}%  (95% CI {proj['moe_only_savings_pct']['h100_2b_bf16_95ci']})")
    print(f"  MoE-only H100 2B FP8 Save:  +{proj['moe_only_savings_pct']['h100_2b_fp8_0p867']:.1f}%  (95% CI {proj['moe_only_savings_pct']['h100_2b_fp8_95ci']})")
    print(f"  MoE-only Est 5090 Save:     +{proj['moe_only_savings_pct']['est_5090_0p690']:.1f}%  (95% CI {proj['moe_only_savings_pct']['est_5090_95ci']})")
    print(f"  MoE + RegMix (8% cons.):    +{proj['moe_plus_regmix_savings_pct']['est_5090_conservative_regmix8pct']:.1f}% (5090) / +{proj['moe_plus_regmix_savings_pct']['h100_2b_fp8_conservative_regmix8pct']:.1f}% (H100 FP8)")
    if eval_p1:
        print(f"\n=== Independent Identical-Valid (1.445T Phase 1) 3-Scale Fit ({eval_p1['n_points']} ckpts) ===")
        print(f"  eta={eval_p1['eta']}x (95% CI {eval_p1['eta_95ci']}) | RMSE={eval_p1['rmse']} | 1.4T ratio={eval_p1['iso_loss_token_ratio']}x (95% CI {eval_p1['token_ratio_95ci']})")
    if eval_p2:
        print(f"=== Independent Identical-Valid (1.445T Phase 2) 3-Scale Fit ({eval_p2['n_points']} ckpts) ===")
        print(f"  eta={eval_p2['eta']}x (95% CI {eval_p2['eta_95ci']}) | RMSE={eval_p2['rmse']} | 1.4T ratio={eval_p2['iso_loss_token_ratio']}x (95% CI {eval_p2['token_ratio_95ci']})")

    out = {
        "fit": {
            "E": round(float(E), 5),
            "delta_pub": round(float(delta_pub), 5),
            "A": round(math.exp(logA), 5),
            "alpha": round(float(alpha), 5),
            "B": round(math.exp(logB), 5),
            "beta": round(float(beta), 5),
            "eta": round(eta, 5),
            "rmse": round(rmse, 5),
            "n_points": int(len(pts_arr)),
        },
        "out_of_sample_2b": oos_report,
        "puro_2b_1p4T_projection": proj,
        "eval_phase1_3scale_fit": eval_p1,
        "eval_phase2_3scale_fit": eval_p2,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_j = args.out_dir / f"{args.prefix}.json"
    out_j.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_j}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=160)
        sc_colors = {"0b17": "#dc2626", "0b6": "#059669", "2b": "#2563eb"}
        sc_labels = {"0b17": "0.17B (95M non-emb)", "0b6": "0.6B (378M non-emb)", "2b": "Puro-2B (1.51B non-emb)"}

        ax = axes[0]
        for sk, pts in by_scale.items():
            arr = np.array(pts)
            col = sc_colors.get(sk, "#333333")
            # Shift public points by -delta_pub onto the unified Nemotron 1.445T loss axis for visual clarity
            for is_m, ls, mk, tag in [(0, "--", "o", "Dense"), (1, "-", "s", "MoE 16×(E/8) k=2")]:
                sub = arr[arr[:, 2] == is_m]
                if len(sub) == 0:
                    continue
                y_norm = sub[:, 4] - delta_pub * sub[:, 3]
                ax.scatter(sub[:, 1], y_norm, color=col, marker=mk, s=26, alpha=0.82, label=f"{sc_labels[sk]} {tag}")
                dg = np.geomspace(sub[:, 1].min(), sub[:, 1].max(), 60)
                pg = _predict(params, np.full_like(dg, sub[0, 0]), dg, np.full_like(dg, is_m), np.zeros_like(dg))
                ax.plot(dg, pg, color=col, linestyle=ls, linewidth=1.9, alpha=0.92)
        ax.set_xscale("log")
        ax.set_xlabel("Training Tokens (B, log scale)")
        ax.set_ylabel("Nemotron-Aligned LM Loss (nats)")
        ax.set_title(f"3-Scale Joint Scaling Law (η={eta:.3f}×, RMSE={rmse:.4f})", fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7.6, ncol=2)

        ax = axes[1]
        d_grid = np.geomspace(10.0, 1500.0, 120)
        l_dense = _predict(params, np.full_like(d_grid, N_puro), d_grid, np.zeros_like(d_grid), np.zeros_like(d_grid))
        l_moe = _predict(params, np.full_like(d_grid, N_puro), d_grid, np.ones_like(d_grid), np.zeros_like(d_grid))
        ax.plot(d_grid, l_dense, color="#1f2937", linestyle="--", linewidth=2.3, label="Puro-2B Dense FP8 (1.00× compute/tok)")
        ax.plot(d_grid * 0.8674, l_moe, color="#2563eb", linewidth=2.2, label="Puro-2B MoE (H100 FP8-Attn+BF16-MoE: 0.867×)")
        ax.plot(d_grid * 0.8063, l_moe, color="#0284c7", linestyle=":", linewidth=2.1, label="Puro-2B MoE (H100 BF16 FastMoE v2: 0.806×)")
        ax.plot(d_grid * 0.690, l_moe, color="#059669", linewidth=2.3, label="Puro-2B MoE (Est. RTX 5090: 0.690×)")
        ax.plot(d_grid * 0.690 * 0.92, l_moe, color="#7c3aed", linestyle="-.", linewidth=2.1, label="Puro-2B MoE + RegMix (8% cons., Est. 5090)")
        l_target = float(_predict(params, np.array([N_puro]), np.array([D_puro]), np.array([0.0]), np.array([0.0]))[0])
        ax.axhline(l_target, color="#ef4444", linestyle=":", linewidth=1.4, label=f"Puro-2B 1.4T Dense Target ({l_target:.3f})")
        ax.set_xscale("log")
        ax.set_xlim(10, 1600)
        ax.set_xlabel("Dense-Equivalent Compute (Billion Tokens, log scale)")
        ax.set_ylabel("Predicted Puro-2B LM Loss (nats)")
        ax.set_title("Extrapolation to Puro-2B 1.4T Compute Frontier", fontweight="bold")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7.6)

        plt.tight_layout()
        out_p = args.out_dir / f"{args.prefix}.png"
        fig.savefig(out_p, dpi=160)
        plt.close(fig)
        print(f"Saved {out_p}")
    except Exception as e:
        print(f"Plotting skipped: {e}")


if __name__ == "__main__":
    main()
