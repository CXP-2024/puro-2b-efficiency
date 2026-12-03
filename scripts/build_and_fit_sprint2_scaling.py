#!/usr/bin/env python3
"""Assemble strictly iso-annealed (LR=1e-5) final-dataset (puro-historical-v1-20261202)
checkpoints across ALL 4 scales (0.17B, 0.35B, 0.60B, 2.0B) and run fit_wsd_scaling_law.py
on both valid_phase1 and valid_phase2, producing JSON + publication plots!
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "results" / "eval_v1_final"
OUT_PTS = ROOT / "results" / "wsd_v1_final_points.json"

# Strictly iso-annealed (LR=1e-5) AND 100% Nemotron-inclusive training checkpoints ONLY!
# Explicitly excludes:
#   - Public-205B-only 0.17B checkpoints (distribution shift on Nemotron-inclusive v1 valid)
#   - Un-annealed mid-schedule checkpoints (e.g. v2_0b6_31b_dense/moe @ iter 10k/15k where LR=1.67e-3 != 1e-5)
ISO_SPECS = [
    # (filename, scale, kind, tokens_B, source_tag)
    ("eval_v1f_0b17_dn_b1500.json",   "0b17", "dense",  3.7749, "wsd_b1500"),
    ("eval_v1f_0b17_dn_b3000.json",   "0b17", "dense",  7.5497, "wsd_b3000"),
    ("eval_v1f_0b17_dn_b4500.json",   "0b17", "dense", 11.3246, "wsd_b4500"),
    ("eval_v1f_0b17_m2_b1500.json",   "0b17", "moe_k2", 3.7749, "wsd_b1500"),
    ("eval_v1f_0b17_m2_b3000.json",   "0b17", "moe_k2", 7.5497, "wsd_b3000"),
    ("eval_v1f_0b35_dn_b1000.json",   "0b35", "dense",  2.5166, "wsd_b1000"),
    ("eval_v1f_0b35_dn_b3000.json",   "0b35", "dense",  7.5497, "wsd_b3000"),
    ("eval_v1f_0b35_dn_b5000.json",   "0b35", "dense", 12.5829, "wsd_b5000"),
    ("eval_v1f_0b35_m2_b1000.json",   "0b35", "moe_k2", 2.5166, "wsd_b1000"),
    ("eval_v1f_0b35_m2_b3000.json",   "0b35", "moe_k2", 7.5497, "wsd_b3000"),
    ("eval_v1f_0b35_m2_b5000.json",   "0b35", "moe_k2", 12.5829, "wsd_b5000"),
    ("eval_v1f_0b6_dn_b3000.json",    "0b6",  "dense",  7.5497, "wsd_b3000"),
    ("eval_v1f_0b6_m2_31b.json",      "0b6",  "moe_k2", 31.4573, "sprint1_31b_annealed"),
    ("eval_v1f_2b_fair_dn35_2k.json", "2b",   "dense",  4.1943, "fair_2b_dn35_annealed"),
    ("eval_v1f_2b_v3_dn_10b.json",    "2b",   "dense", 10.4858, "v3_2b_dn_10b_annealed"),
]


def avg8_score(d: dict) -> float:
    tasks = d.get("tasks", {})
    vals = []
    for v in tasks.values():
        s = v.get("acc_norm", v.get("acc"))
        if s is not None:
            vals.append(float(s))
    return round(sum(vals) / len(vals) * 100.0, 2) if vals else 0.0


def main():
    pts = []
    for fname, scale, kind, tok_b, src in ISO_SPECS:
        fp = EVAL_DIR / fname
        if not fp.exists():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        v1 = d.get("valid_loss", {}).get("overall_valid")
        v2 = d.get("valid_phase2_loss")
        if v1 is None:
            continue
        pts.append({
            "label": d.get("label", fname),
            "scale": scale,
            "kind": kind,
            "tokens_B": tok_b,
            "source": src,
            "iteration": d.get("iteration"),
            "valid_phase1": round(float(v1), 6),
            "valid_phase2": round(float(v2), 6) if v2 is not None else None,
            "avg8_pct": avg8_score(d),
        })

    OUT_PTS.write_text(json.dumps(pts, indent=2), encoding="utf-8")
    print(f"Assembled {len(pts)} strictly iso-annealed final-v1 points -> {OUT_PTS}")
    for p in pts:
        print(f"  {p['label']:24s} | {p['scale']:4s} {p['kind']:6s} | D={p['tokens_B']:6.2f}B | p1={p['valid_phase1']:.5f} | p2={p['valid_phase2']:.5f} | avg8={p['avg8_pct']:5.2f}%")

    # Also print ALL eval_v1_final JSONs (including mid-run Fair-2B comparisons)
    print("\n=== ALL eval_v1_final CHECKPOINTS (INCLUDING FAIR-2B MID-RUNS) ===")
    for fp in sorted(EVAL_DIR.glob("*.json")):
        d = json.loads(fp.read_text(encoding="utf-8"))
        v1 = d.get("valid_loss", {}).get("overall_valid", 0.0)
        v2 = d.get("valid_phase2_loss", 0.0)
        print(f"  {d.get('label', fp.name):26s} | it={str(d.get('iteration')):5s} | p1={v1:.5f} | p2={v2:.5f} | avg8={avg8_score(d):5.2f}%")

    # Run strict 4-scale iso-annealed fit on BOTH valid_phase1 and valid_phase2!
    for lkey, tag in [("valid_phase1", "p1"), ("valid_phase2", "p2")]:
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "fit_wsd_scaling_law.py"),
            "--points-json", str(OUT_PTS),
            "--loss-key", lkey,
            "--out-json", str(ROOT / "results" / f"sprint2_scaling_law_{tag}.json"),
            "--out-png", str(ROOT / "results" / f"sprint2_wsd_4scale_scaling_law_{tag}.png"),
            "--n-boot", "400",
        ]
        print(f"\n>>> Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
