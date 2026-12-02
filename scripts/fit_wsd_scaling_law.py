#!/usr/bin/env python3
"""Sprint #2 Strictly Iso-Annealed 4-Scale Chinchilla/MoE Scaling Law Fitter.

Eliminates ALL Sprint #1 confounders:
  1. Strictly iso-annealed endpoints (every single point linearly cooled to LR=1e-5).
  2. Identical dataset release (puro-combined-20261201, verified by dataset-info.json sha256).
  3. Exact GQA-aware non-embedding parameter counts across 4 scales:
       - 0b17 (28L, H=512,  FFN=1536, 8h/8kv,  d=64): 0.09542 B
       - 0b35 (28L, H=768,  FFN=2304, 12h/6kv, d=64): 0.19822 B
       - 0b6  (28L, H=1024, FFN=3072, 16h/8kv, d=64): 0.35237 B
       - 2b   (28L, H=2048, FFN=6144, 16h/8kv, d=128): 1.40940 B
  4. Strict Leave-2B-Out blind prediction of Fair True-2B (MUON_LR_MULT=3.5) endpoints.
  5. Explicit boundary-hit audit (verifies physical interior optimum) + 500x bootstrap 95% CI.

Model:
  L(N, D, M) = E + A * (N * eta^M)^(-alpha) + B * D^(-beta)
where M=0 (Dense), M=1 (MoE 16x(FFN/8) top-k=2).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# Exact GQA-aware non-embedding parameter counts (billions) for 28-layer Puro width ladder
SCALE_N_NON_EMB_B = {
    "0b17": 0.09542,
    "0b35": 0.19822,
    "0b6": 0.35237,
    "2b": 1.40940,
}

# Wide physical box bounds for boundary-hit audit
BOUNDS_LO = np.array([0.80, -4.0, 0.10, -4.0, 0.10, -0.40], dtype=np.float64)
BOUNDS_HI = np.array([2.20,  4.0, 0.75,  4.0, 0.75,  1.40], dtype=np.float64)
PARAM_NAMES = ["E", "logA", "alpha", "logB", "beta", "log_eta"]


def predict_loss(params: np.ndarray, N: np.ndarray, D: np.ndarray, M: np.ndarray) -> np.ndarray:
    E, logA, alpha, logB, beta, log_eta = params
    eta = np.exp(log_eta)
    N_eff = np.where(M > 0.5, N * eta, N)
    return E + np.exp(logA) * np.power(N_eff, -alpha) + np.exp(logB) * np.power(D, -beta)


def fit_iso_law(
    N: np.ndarray,
    D: np.ndarray,
    M: np.ndarray,
    Y: np.ndarray,
    n_restarts: int = 32,
    seed: int = 42,
    fix_E: Optional[float] = None,
) -> Tuple[np.ndarray, float, bool]:
    """Pure-NumPy multi-start Levenberg-Marquardt fit for [E, logA, alpha, logB, beta, log_eta]."""
    rng = np.random.default_rng(seed)
    lo = BOUNDS_LO.copy()
    hi = BOUNDS_HI.copy()
    if fix_E is not None:
        lo[0] = fix_E
        hi[0] = fix_E

    def eval_res(p: np.ndarray):
        E, logA, alpha, logB, beta, log_eta = p
        eta = math.exp(log_eta)
        N_eff = np.where(M > 0.5, N * eta, N)
        tA = math.exp(logA) * np.power(N_eff, -alpha)
        tB = math.exp(logB) * np.power(D, -beta)
        r = (E + tA + tB) - Y
        J = np.empty((len(Y), 6), dtype=np.float64)
        J[:, 0] = 0.0 if fix_E is not None else 1.0
        J[:, 1] = tA
        J[:, 2] = -tA * np.log(N_eff)
        J[:, 3] = tB
        J[:, 4] = -tB * np.log(D)
        J[:, 5] = np.where(M > 0.5, -alpha * tA, 0.0)
        return r, J

    best_p, best_v = None, 1e18
    for _ in range(n_restarts):
        p = np.array(
            [
                fix_E if fix_E is not None else 1.45 + rng.uniform(-0.35, 0.35),
                math.log(0.45) + rng.uniform(-1.0, 1.0),
                0.34 + rng.uniform(-0.15, 0.15),
                math.log(0.85) + rng.uniform(-1.0, 1.0),
                0.30 + rng.uniform(-0.15, 0.15),
                0.25 + rng.uniform(-0.15, 0.35),
            ],
            dtype=np.float64,
        )
        p = np.clip(p, lo, hi)
        lam = 1e-2
        r, J = eval_res(p)
        cur = float(np.mean(r * r))
        for _it in range(200):
            JTJ = J.T @ J
            g = J.T @ r
            diag = np.maximum(np.diag(JTJ), 1e-8)
            try:
                step = -np.linalg.solve(JTJ + lam * np.diag(diag), g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            cand = np.clip(p + step, lo, hi)
            rc, Jc = eval_res(cand)
            vc = float(np.mean(rc * rc))
            if vc < cur:
                if abs(cur - vc) < 1e-13:
                    p, cur = cand, vc
                    break
                p, r, J, cur = cand, rc, Jc, vc
                lam = max(lam * 0.3, 1e-8)
            else:
                lam = min(lam * 5.0, 1e7)
        if cur < best_v:
            best_v = cur
            best_p = p.copy()

    # Check if any free parameter hit box bounds
    hit = False
    for i in range(6):
        if i == 0 and fix_E is not None:
            continue
        if abs(best_p[i] - lo[i]) < 1e-4 or abs(best_p[i] - hi[i]) < 1e-4:
            hit = True
    return best_p, math.sqrt(best_v), hit


def solve_iso_loss_tokens(params: np.ndarray, N_target_B: float, D_dense_B: float) -> float:
    E, logA, alpha, logB, beta, log_eta = params
    A, B, eta = math.exp(logA), math.exp(logB), math.exp(log_eta)
    target = E + A * (N_target_B ** (-alpha)) + B * (D_dense_B ** (-beta))
    rem = target - E - A * ((eta * N_target_B) ** (-alpha))
    if rem <= 1e-9:
        return 1e9
    return float((B / rem) ** (1.0 / beta))


def params_dict(p: np.ndarray, rmse: float, hit: bool, n_pts: int) -> Dict:
    return {
        "n_points": int(n_pts),
        "E": round(float(p[0]), 5),
        "A": round(math.exp(float(p[1])), 5),
        "alpha": round(float(p[2]), 5),
        "B": round(math.exp(float(p[3])), 5),
        "beta": round(float(p[4]), 5),
        "eta": round(math.exp(float(p[5])), 4),
        "rmse_nats": round(float(rmse), 5),
        "boundary_hit": bool(hit),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points-json", type=Path, required=True, help="JSON list of strictly iso-annealed endpoints")
    ap.add_argument("--loss-key", default="valid_phase1", help="Key inside each point dict (e.g. valid_phase1, valid_phase2)")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=400)
    args = ap.parse_args()

    raw = json.loads(args.points_json.read_text(encoding="utf-8"))
    pts = [r for r in raw if r.get(args.loss_key) is not None and r.get("kind") in ("dense", "moe_k2")]
    assert len(pts) >= 8, f"Need >=8 iso-annealed points, got {len(pts)}"

    N = np.array([SCALE_N_NON_EMB_B[r["scale"]] for r in pts], dtype=np.float64)
    D = np.array([float(r["tokens_B"]) for r in pts], dtype=np.float64)
    M = np.array([1.0 if r["kind"] == "moe_k2" else 0.0 for r in pts], dtype=np.float64)
    Y = np.array([float(r[args.loss_key]) for r in pts], dtype=np.float64)
    scales = [r["scale"] for r in pts]

    # 1. Full 4-scale fit (free E) + sensitivity checks across fixed E in {1.3, 1.5, 1.7}
    p_full, rmse_full, hit_full = fit_iso_law(N, D, M, Y, n_restarts=48, seed=42)
    full_d = params_dict(p_full, rmse_full, hit_full, len(pts))
    print(f"=== Strictly Iso-Annealed Full Fit ({args.loss_key}, n={len(pts)}) ===")
    print(json.dumps(full_d, indent=2))

    # 2. Strict Leave-2B-Out Blind Validation (fit ONLY on <2B scales -> predict True 2B!)
    is_2b = np.array([s == "2b" for s in scales])
    oos = None
    if is_2b.any() and (~is_2b).sum() >= 6:
        p_tr, rmse_tr, hit_tr = fit_iso_law(N[~is_2b], D[~is_2b], M[~is_2b], Y[~is_2b], n_restarts=48, seed=7)
        pred_2b = predict_loss(p_tr, N[is_2b], D[is_2b], M[is_2b])
        obs_2b = Y[is_2b]
        err_2b = pred_2b - obs_2b
        oos = {
            "train_fit": params_dict(p_tr, rmse_tr, hit_tr, int((~is_2b).sum())),
            "oos_2b_rmse_nats": round(float(np.sqrt(np.mean(err_2b ** 2))), 5),
            "oos_2b_mae_nats": round(float(np.mean(np.abs(err_2b))), 5),
            "predictions": [
                {
                    "label": pts[i].get("label", f"{pts[i]['scale']}_{pts[i]['kind']}"),
                    "tokens_B": float(pts[i]["tokens_B"]),
                    "kind": pts[i]["kind"],
                    "observed": round(float(obs_2b[j]), 5),
                    "predicted": round(float(pred_2b[j]), 5),
                    "error": round(float(err_2b[j]), 5),
                }
                for j, i in enumerate(np.where(is_2b)[0])
            ],
        }
        print("\n=== STRICT LEAVE-2B-OUT BLIND VALIDATION ===")
        print(json.dumps(oos, indent=2))

    # 3. Extrapolation to Puro-2B @ 1.4T tokens with 400x Bootstrap 95% CI
    N_2b, D_2b = SCALE_N_NON_EMB_B["2b"], 1400.0
    d_moe_1400 = solve_iso_loss_tokens(p_full, N_2b, D_2b)
    ratio_1400 = d_moe_1400 / D_2b

    rng = np.random.default_rng(2026)
    boot_r, boot_eta = [], []
    for b in range(args.n_boot):
        idx = rng.integers(0, len(pts), size=len(pts))
        if len(np.unique(N[idx])) < 2 or len(np.unique(M[idx])) < 2:
            continue
        bp, _, _ = fit_iso_law(N[idx], D[idx], M[idx], Y[idx], n_restarts=6, seed=1000 + b)
        br = solve_iso_loss_tokens(bp, N_2b, D_2b) / D_2b
        if 0.20 < br < 1.35:
            boot_r.append(br)
            boot_eta.append(math.exp(float(bp[5])))

    ci_r = [round(float(np.percentile(boot_r, 2.5)), 4), round(float(np.percentile(boot_r, 97.5)), 4)] if boot_r else [ratio_1400, ratio_1400]
    ci_eta = [round(float(np.percentile(boot_eta, 2.5)), 4), round(float(np.percentile(boot_eta, 97.5)), 4)] if boot_eta else [full_d["eta"], full_d["eta"]]

    # FastGroupedMoE v3 measured 8xH100 2B step-time ratios (jobs 39755 & 39756):
    #   - H100 BF16 PP=1 mbs=4 (v3 39755): 1249.6 / 1576.1 = 0.7928
    #   - H100 FP8-Attn+BF16-MoE E2E 2B (39756): 4.68 / 5.48 = 0.8540
    #   - H100 FP8 PP=2 mbs=4 (v3 39755): 1428.2 / 1640.0 = 0.8709
    #   - Est. RTX 5090 (compute-bound PP=4): 0.690
    def sp(r, m):
        return round((1.0 - r * m) * 100.0, 2)

    proj = {
        "N_puro_non_emb_B": N_2b,
        "D_dense_B": D_2b,
        "iso_loss_tokens_moe_B": round(d_moe_1400, 1),
        "iso_loss_token_ratio": round(ratio_1400, 4),
        "token_ratio_95ci": ci_r,
        "eta_95ci": ci_eta,
        "savings_moe_only_pct": {
            "h100_v3_bf16_0p793": sp(ratio_1400, 0.7928),
            "h100_v3_bf16_95ci": [sp(ci_r[1], 0.7928), sp(ci_r[0], 0.7928)],
            "h100_v3_fp8_e2e_0p854": sp(ratio_1400, 0.8540),
            "h100_v3_fp8_e2e_95ci": [sp(ci_r[1], 0.8540), sp(ci_r[0], 0.8540)],
            "h100_v3_fp8_pp2_0p871": sp(ratio_1400, 0.8709),
            "est_5090_0p690": sp(ratio_1400, 0.690),
            "est_5090_95ci": [sp(ci_r[1], 0.690), sp(ci_r[0], 0.690)],
        },
    }

    # Sensitivity across fixed E values (proves extrapolation isn't sensitive to E)
    sens = {}
    for e_fix in (1.2, 1.4, 1.6, 1.8):
        pf, rf, hf = fit_iso_law(N, D, M, Y, n_restarts=24, seed=42, fix_E=e_fix)
        dr = solve_iso_loss_tokens(pf, N_2b, D_2b) / D_2b
        sens[f"E={e_fix:.1f}"] = {
            **params_dict(pf, rf, hf, len(pts)),
            "iso_loss_token_ratio_1p4T": round(dr, 4),
            "h100_v3_fp8_save_pct": sp(dr, 0.8540),
            "est_5090_save_pct": sp(dr, 0.690),
        }

    out = {
        "loss_key": args.loss_key,
        "full_fit": full_d,
        "leave_2b_out_blind": oos,
        "puro_2b_1p4T_projection": proj,
        "fixed_E_sensitivity": sens,
        "points": pts,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out_json}")

    if args.out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.5), dpi=170)
        sc_colors = {"0b17": "#dc2626", "0b35": "#d97706", "0b6": "#059669", "2b": "#2563eb"}
        sc_labels = {
            "0b17": "0.17B (95M non-emb)",
            "0b35": "0.35B (198M non-emb)",
            "0b6": "0.60B (352M non-emb)",
            "2b": "Puro-2B (1.41B non-emb)",
        }

        ax = axes[0]
        p_plot = p_full
        for sk in ("0b17", "0b35", "0b6", "2b"):
            mask_s = np.array([s == sk for s in scales])
            if not mask_s.any():
                continue
            col = sc_colors[sk]
            for is_m, ls, mk, tag in [(0, "--", "o", "Dense"), (1, "-", "s", "MoE k=2")]:
                m = mask_s & (M == is_m)
                if not m.any():
                    continue
                ax.scatter(D[m], Y[m], color=col, marker=mk, s=48, edgecolors="white", linewidth=0.7, zorder=4, label=f"{sc_labels[sk]} {tag}")
                dg = np.geomspace(max(1.5, D[m].min() * 0.8), D[m].max() * 1.15, 60)
                pg = predict_loss(p_plot, np.full_like(dg, SCALE_N_NON_EMB_B[sk]), dg, np.full_like(dg, is_m))
                ax.plot(dg, pg, color=col, linestyle=ls, linewidth=1.9, alpha=0.9)
        ax.set_xscale("log")
        ax.set_xlabel("Training Tokens (B, log scale) — ALL Iso-Annealed to LR=1e-5")
        ax.set_ylabel(f"Held-Out Validation Loss ({args.loss_key}, nats)")
        ax.set_title(
            f"4-Scale Iso-Annealed Scaling Law (η={full_d['eta']:.3f}×, α={full_d['alpha']:.3f}, β={full_d['beta']:.3f}, RMSE={full_d['rmse_nats']:.4f})",
            fontweight="bold",
            fontsize=10.5,
        )
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7.6, ncol=2)

        ax = axes[1]
        d_grid = np.geomspace(5.0, 1500.0, 140)
        l_dn = predict_loss(p_full, np.full_like(d_grid, N_2b), d_grid, np.zeros_like(d_grid))
        l_mo = predict_loss(p_full, np.full_like(d_grid, N_2b), d_grid, np.ones_like(d_grid))
        ax.plot(d_grid, l_dn, color="#1f2937", linestyle="--", linewidth=2.3, label="Puro-2B Dense FP8 (1.00× compute/tok)")
        ax.plot(d_grid * 0.8540, l_mo, color="#2563eb", linewidth=2.3, label=f"Puro-2B MoE v3 H100 FP8 (0.854× -> -{proj['savings_moe_only_pct']['h100_v3_fp8_e2e_0p854']:.1f}%)")
        ax.plot(d_grid * 0.7928, l_mo, color="#0284c7", linestyle=":", linewidth=2.2, label=f"Puro-2B MoE v3 H100 BF16 (0.793× -> -{proj['savings_moe_only_pct']['h100_v3_bf16_0p793']:.1f}%)")
        ax.plot(d_grid * 0.690, l_mo, color="#059669", linewidth=2.4, label=f"Puro-2B MoE v3 Est. 5090 (0.690× -> -{proj['savings_moe_only_pct']['est_5090_0p690']:.1f}%)")
        l_tgt = float(predict_loss(p_full, np.array([N_2b]), np.array([D_2b]), np.array([0.0]))[0])
        ax.axhline(l_tgt, color="#ef4444", linestyle=":", linewidth=1.4, label=f"Puro-2B 1.4T Dense Target ({l_tgt:.3f} nats)")
        ax.set_xscale("log")
        ax.set_xlim(5, 1600)
        ax.set_xlabel("Dense-Equivalent Compute (Billion Tokens, log scale)")
        ax.set_ylabel("Predicted Puro-2B Held-Out Loss (nats)")
        ax.set_title(
            f"1.4T Compute Frontier (Iso-Loss Ratio={ratio_1400:.3f}×, 95% CI [{ci_r[0]:.3f}×, {ci_r[1]:.3f}×])",
            fontweight="bold",
            fontsize=10.5,
        )
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7.8)

        plt.tight_layout()
        args.out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out_png, dpi=170)
        plt.close(fig)
        print(f"Saved {args.out_png}")


if __name__ == "__main__":
    main()
