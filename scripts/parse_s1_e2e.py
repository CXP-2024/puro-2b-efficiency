#!/usr/bin/env python3
"""Parse puro-s1-e2e-*.out Slurm logs into structured JSON and Markdown summary."""

import argparse
import json
import re
import statistics
from pathlib import Path


CASE_RE = re.compile(r"^=== CASE: (\S+) \(prec=(\S+)\)")
EXIT_RE = re.compile(r"^=== CASE (\S+) exit_code=(\d+)")
ITER_RE = re.compile(
    r"iteration\s+(\d+)/\s*(\d+).*?elapsed time per iteration \(ms\):\s*([0-9.]+).*?"
    r"throughput per GPU \(TFLOP/s/GPU\):\s*([0-9.]+).*?"
    r"lm loss:\s*([0-9.E+-]+).*?grad norm:\s*([0-9.E+-]+)"
)
TIMER_RE = re.compile(
    r"^\s+(forward-compute|backward-compute|optimizer|forward-backward-send-forward-backward-recv|layernorm-grads-all-reduce|embedding-grads-all-reduce|batch-generator)\s+\.+:\s*\(([0-9.]+),\s*([0-9.]+)\)"
)
MEM_RE = re.compile(
    r"max allocated:\s*([0-9.]+)\s*\|.*?max reserved:\s*([0-9.]+)"
)
FLOP_TOTAL_RE = re.compile(r"total:\s*([0-9.]+)\s*TFLOPs|pp=0 \|.*?:\s*([0-9.]+)\s*\(100\.00%\)")
PARAMS_RE = re.compile(r"Number of parameters in transformer block in billions:\s*([0-9.]+)")


def parse_log(text: str) -> list[dict]:
    cases = []
    cur = None
    for line in text.splitlines():
        m = CASE_RE.match(line)
        if m:
            cur = {
                "case": m.group(1),
                "precision": m.group(2),
                "iters": [],
                "timers": {},
                "max_alloc_mb": None,
                "max_reserved_mb": None,
                "block_params_B": None,
                "exit_code": None,
            }
            cases.append(cur)
            continue
        if cur is None:
            continue
        m = EXIT_RE.match(line)
        if m and m.group(1) == cur["case"]:
            cur["exit_code"] = int(m.group(2))
            continue
        m = ITER_RE.search(line)
        if m:
            cur["iters"].append(
                {
                    "iter": int(m.group(1)),
                    "ms": float(m.group(3)),
                    "tflops": float(m.group(4)),
                    "loss": float(m.group(5)),
                    "grad_norm": float(m.group(6)),
                }
            )
        m = PARAMS_RE.search(line)
        if m and cur["block_params_B"] is None:
            cur["block_params_B"] = float(m.group(1))
        m = TIMER_RE.match(line)
        if m:
            cur["timers"].setdefault(m.group(1), []).append(float(m.group(3)))
        m = MEM_RE.search(line)
        if m:
            alloc = float(m.group(1))
            resv = float(m.group(2))
            if cur["max_alloc_mb"] is None or alloc > cur["max_alloc_mb"]:
                cur["max_alloc_mb"] = alloc
            if cur["max_reserved_mb"] is None or resv > cur["max_reserved_mb"]:
                cur["max_reserved_mb"] = resv

    summary = []
    for c in cases:
        # Drop first 3 warmup iterations when computing steady-state median
        steady = [it for it in c["iters"] if it["iter"] >= 4] or c["iters"]
        row = {
            "case": c["case"],
            "precision": c["precision"],
            "exit_code": c["exit_code"],
            "n_iters": len(c["iters"]),
            "block_params_B": c["block_params_B"],
            "med_iter_ms": round(statistics.median([x["ms"] for x in steady]), 1) if steady else None,
            "med_tflops_gpu": round(statistics.median([x["tflops"] for x in steady]), 1) if steady else None,
            "last_loss": round(c["iters"][-1]["loss"], 4) if c["iters"] else None,
            "max_alloc_gb": round(c["max_alloc_mb"] / 1024.0, 2) if c["max_alloc_mb"] else None,
            "timers_ms": {
                k: round(statistics.median(v[2:] or v), 1) for k, v in c["timers"].items()
            },
        }
        summary.append(row)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_path", type=Path)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    summary = parse_log(args.log_path.read_text(encoding="utf-8", errors="replace"))

    def base_key(r):
        mbs = "mbs4" if "mbs4" in r["case"] else "mbs2"
        return (r["precision"], mbs)

    dense_ms = {}
    for r in summary:
        if r["case"].startswith("dense_") and r["med_iter_ms"]:
            dense_ms[base_key(r)] = r["med_iter_ms"]
            dense_ms.setdefault((r["precision"], "any"), r["med_iter_ms"])

    print("| Case | Prec | Params(blk) | Iter (ms) | Rel vs Dense | TFLOP/s/GPU | Fwd (ms) | Bwd (ms) | Opt (ms) | Peak Mem (GB) | Last Loss | RC |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary:
        base = dense_ms.get(base_key(r)) or dense_ms.get((r["precision"], "any"))
        rel = f"{r['med_iter_ms'] / base:.2f}x" if (r["med_iter_ms"] and base) else "-"
        t = r["timers_ms"]
        print(
            f"| {r['case']} | {r['precision']} | {r['block_params_B'] or '-'}B | "
            f"{r['med_iter_ms'] or '-'} | {rel} | {r['med_tflops_gpu'] or '-'} | "
            f"{t.get('forward-compute', '-')} | {t.get('backward-compute', '-')} | "
            f"{t.get('optimizer', '-')} | {r['max_alloc_gb'] or '-'} | "
            f"{r['last_loss'] or '-'} | {r['exit_code']} |"
        )

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
