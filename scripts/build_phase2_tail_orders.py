#!/usr/bin/env python3
"""Build zero-random-I/O whole-shard order arrays for Sprint #5 Phase-2 Tail-Kept Curriculum knockout.

Official Phase 2 (/cfs/datasets/puro/train/phase2) has 57,218 shards (~960B tokens) sorted strictly
in ascending quality order (D1 Math 19.9% -> D10 Math 27.9%, verified by job 43032).
By picking evenly spaced whole shards (4,096 rows each) in strictly ascending shard order,
each proxy run faithfully traverses the exact 10-decile quality curve with 100% mmap LRU hit rate
and zero random I/O overhead!
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PHASE2_DIR = Path("/cfs/datasets/puro/train/phase2")
OUT_DIR = Path.home() / "projects/puro/results/s5_phase2_orders"


def build_whole_shard_order(
    file_lens: list[int],
    shard_start: int,
    shard_end: int,
    target_steps: int,
    gbs: int = 512,
) -> tuple[np.ndarray, dict]:
    # Need target_steps * gbs rows plus a small buffer (+4 shards) for Megatron epoch safety
    need_rows = target_steps * gbs
    # Exclude any trailing tiny shard just in case; pick shards with >= 4096 rows
    cand = [i for i in range(shard_start, shard_end) if file_lens[i] >= 4096]
    n_shards_need = (need_rows + 4095) // 4096 + 4
    assert n_shards_need <= len(cand), f"Need {n_shards_need} shards but only {len(cand)} available"

    # Evenly spaced strictly ascending shard indices across [shard_start, shard_end)
    lin_idx = np.linspace(0, len(cand) - 1, n_shards_need)
    picked = [cand[int(round(x))] for x in lin_idx]
    # Deduplicate while preserving order just in case
    seen = set()
    picked_uniq = []
    for s in picked:
        if s not in seen:
            seen.add(s)
            picked_uniq.append(s)

    total_rows = sum(file_lens[s] for s in picked_uniq)
    order = np.empty((total_rows, 2), dtype=np.int32)
    pos = 0
    for s in picked_uniq:
        L = int(file_lens[s])
        order[pos : pos + L, 0] = s
        order[pos : pos + L, 1] = np.arange(L, dtype=np.int32)
        pos += L

    meta = {
        "shard_start": int(shard_start),
        "shard_end": int(shard_end),
        "shard_frac_range": [round(shard_start / len(file_lens), 4), round(shard_end / len(file_lens), 4)],
        "num_shards_picked": len(picked_uniq),
        "first_shard": int(picked_uniq[0]),
        "last_shard": int(picked_uniq[-1]),
        "total_rows": int(total_rows),
        "target_steps": int(target_steps),
        "target_tokens_B": round(target_steps * gbs * 4096 / 1e9, 3),
    }
    return order, meta


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_p2 = json.loads((PHASE2_DIR / "metadata.json").read_text())
    file_lens = meta_p2["file_len"]
    N = len(file_lens)
    print(f"Loaded Phase-2 metadata: {N:,} shards, total_rows={meta_p2['size']:,}")

    specs = {
        # 100% official full D1->D10 curriculum baseline (3,000 steps = 6.29B tok)
        "p2_full_100pct_3000": (0, N, 3000),
        # 65% compute: front-truncated D1->D6.5 (loses top-35% high-quality tail!)
        "p2_front_65pct_1950": (0, int(round(0.65 * N)), 1950),
        # 65% compute: uniform subsampling across D1->D10 (baseline uniform shortening)
        "p2_unif_65pct_1950": (0, N, 1950),
        # 65% compute: TAIL-KEPT curriculum — skip weakest 35% (D1-D3.5), keep 100% of Top-65% tail (D3.5->D10)!
        "p2_tail_65pct_1950": (int(round(0.35 * N)), N, 1950),
        # 55% compute: aggressive TAIL-KEPT — skip weakest 45% (D1-D4.5), keep Top-55% tail (D4.5->D10)!
        "p2_tail_55pct_1650": (int(round(0.45 * N)), N, 1650),
        # 45% compute: extreme TAIL-KEPT — skip weakest 55% (D1-D5.5), keep Top-45% tail (D5.5->D10)!
        "p2_tail_45pct_1350": (int(round(0.55 * N)), N, 1350),
    }

    summary = {}
    for name, (s0, s1, steps) in specs.items():
        arr, info = build_whole_shard_order(file_lens, s0, s1, steps)
        out_path = OUT_DIR / f"{name}.npy"
        np.save(out_path, arr)
        info["order_file"] = str(out_path)
        info["size_MB"] = round(out_path.stat().st_size / 1e6, 2)
        summary[name] = info
        print(
            f"  [OK] {name:22s}: shards [{s0:5d}..{s1:5d}) ({info['shard_frac_range'][0]:.2f}-{info['shard_frac_range'][1]:.2f}), "
            f"picked={info['num_shards_picked']:3d}, rows={info['total_rows']:,}, "
            f"target={steps} steps ({info['target_tokens_B']}B tok), {info['size_MB']} MB"
        )

    (OUT_DIR / "phase2_orders_meta.json").write_text(json.dumps(summary, indent=2))
    print("Saved meta:", OUT_DIR / "phase2_orders_meta.json")


if __name__ == "__main__":
    main()
