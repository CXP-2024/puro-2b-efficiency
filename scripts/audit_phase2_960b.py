#!/usr/bin/env python3
"""Audit official puro-historical-v1-20261202 Phase 2 (960B, 57,218 shards) domain trajectory in 10 deciles."""
import json, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.build_v1_regmix_index import DOMAIN_NAMES, build_token_class_lut

_LUT = None
_DIR = "/cfs/datasets/puro/train/phase2"

def _scan(args):
    idx, rel = args
    arr = np.load(os.path.join(_DIR, rel), mmap_mode="r")
    bits = _LUT[np.minimum(arr[:, :2048], len(_LUT) - 1)]
    zh = np.count_nonzero(bits & 1, axis=1)
    ck = np.count_nonzero(bits & 2, axis=1)
    cs = np.count_nonzero(bits & 32, axis=1)
    pbs = (bits[:, :-1] & 16) != 0
    mb = np.count_nonzero(pbs & ((bits[:, 1:] & 4) != 0), axis=1)
    ab = np.count_nonzero(pbs & ((bits[:, 1:] & 8) != 0), axis=1)
    is_zh = zh >= 327
    is_arx = (~is_zh) & (ab >= 4)
    is_mth = (~is_zh) & (~is_arx) & (mb >= 6)
    is_cod = (~is_zh) & (~is_arx) & (~is_mth) & (cs >= 28) & ((cs + ck) >= 48)
    lbl = np.zeros(len(arr), dtype=np.uint8)
    lbl[is_zh] = 1; lbl[is_cod] = 2; lbl[is_mth] = 3; lbl[is_arx] = 4
    return idx, np.bincount(lbl, minlength=5)

def main():
    global _LUT
    t0 = time.time()
    _LUT = build_token_class_lut("/cfs/datasets/puro/tokenizer/tokenizer.json")
    meta = json.load(open(os.path.join(_DIR, "metadata.json")))
    flist = meta["file_list"]
    n = len(flist)
    # Sample every 10th shard across all 57,218 shards -> 5,722 shards (~96B tok, uniform timeline!)
    sample_idx = list(range(0, n, 10))
    tasks = [(i, flist[i]) for i in sample_idx]
    decile_counts = np.zeros((10, 5), dtype=np.int64)
    with ProcessPoolExecutor(max_workers=64) as ex:
        for i, cnt in ex.map(_scan, tasks, chunksize=16):
            dec = min(9, int(i * 10 // n))
            decile_counts[dec] += cnt
    tot = decile_counts.sum(axis=0)
    out = {
        "total_shards": n,
        "sampled_shards": len(sample_idx),
        "elapsed_s": round(time.time() - t0, 1),
        "overall_frac": {DOMAIN_NAMES[j]: round(float(tot[j] / tot.sum()), 5) for j in range(5)},
        "deciles": [],
    }
    print(f"Scanned {len(sample_idx)}/{n} Phase-2 shards in {out['elapsed_s']}s!")
    print("Overall Phase-2:", out["overall_frac"])
    print("\nDecile | EN_Web | ZH_Edu | Code | Math | ArXiv")
    for d in range(10):
        s = decile_counts[d].sum()
        fr = {DOMAIN_NAMES[j]: round(float(decile_counts[d, j] / s), 5) for j in range(5)}
        out["deciles"].append({"decile": d + 1, "frac": fr})
        print(f"D{d+1:02d} ({d*96:3d}-{(d+1)*96:3d}B) | {fr['en_web_synth']*100:5.2f}% | {fr['zh_web_edu']*100:5.2f}% | {fr['code']*100:5.2f}% | {fr['math']*100:5.2f}% | {fr['academic_arxiv']*100:5.2f}%")
    os.makedirs("results/v1_regmix_full439b", exist_ok=True)
    open("results/v1_regmix_full439b/v1_phase2_960b_curriculum_audit.json", "w").write(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
