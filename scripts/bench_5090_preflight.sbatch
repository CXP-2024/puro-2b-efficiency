#!/usr/bin/env bash
#SBATCH --job-name=s4-pp4-5090
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=00:25:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #4 Track C: Turn-Key 10-Minute RTX 5090 Pre-Flight & PP=4 Pipeline Layout Optimizer!
# Runs on 4 GPUs (PP=4 DP=1, exact 1 pipeline group of Puro-2B's 96-GPU Phase 2 topology:
# 73.3% of total GPU-hours!). Benchmarks:
#   1. Official PP=4 layout 'Et*9|t*9|t*9|tL': Dense FP8 vs v3/v4.1 k=2, k=3, and 8x1536 k=1
#   2. Rebalanced PP=4 layouts ('Et*8|t*8|t*8|t*4L', 'Et*7|t*8|t*8|t*5L', 'Et*7|t*7|t*7|t*7L')
#      measuring BOTH median step time AND exact per-stage peak VRAM vs 32.0 GB RTX 5090 ceiling!
#
# Run this SAME script on RTX 5090 cluster on Day 1 to lock final (engine, topk, PP=4 layout)!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

LOG_DIR="results/sys_pp4_5090_preflight_${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')
echo "=== Sprint 4 PP=4 RTX 5090 Pre-Flight & Layout Sweep on $(hostname) (${GPU_NAME}), job=${SLURM_JOB_ID} ==="
date

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 LR=0.005 MIN_LR=0.0005 LR_DECAY_STYLE=power MUON_LR_MULT=3.5
export EVAL_INTERVAL=1000 EVAL_ITERS=1 NO_SAVE=1 NGPU=4 PP_SIZE=4

K2_ARGS=(
  --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)
K3_ARGS=(
  --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)
E8K1_ARGS=(
  --num-experts 8 --moe-ffn-hidden-size 1536 --moe-router-topk 1
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)

run_pp4_case() {
  local name="$1" fmoe="$2" fmoe_fp8="$3" mbs="$4" gbs="$5" layout="$6"
  shift 6
  echo ">>> CASE: ${name} | fmoe=${fmoe} fp8_exp=${fmoe_fp8} mbs=${mbs} gbs=${gbs} layout=${layout}"
  export PRECISION=fp8 FAST_MOE="$fmoe" PURO_FAST_MOE_FP8="$fmoe_fp8" PURO_FAST_MOE_FP8_CACHE=1
  export PURO_MOE_TOPK_SCALE=2.5
  export MICRO_BATCH="$mbs" GLOBAL_BATCH="$gbs"
  export TRAIN_SAMPLES=$((gbs * 8)) WARMUP_SAMPLES=$((gbs * 2))
  export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
  export RUN_DIR="$HOME/projects/puro/runs/pp4_preflight_${SLURM_JOB_ID}/${name}"
  local out="${LOG_DIR}/${name}.log"
  if bash scripts/run_proxy.sh \
      --pipeline-model-parallel-layout "$layout" \
      --use-tp-pp-dp-mapping \
      --log-memory-to-tensorboard \
      --timing-log-level 1 \
      --seed 42 "$@" >"$out" 2>&1; then
    echo "  STATUS=OK"
  else
    echo "  STATUS=FAILED (tail)"
    tail -n 12 "$out"
  fi
  grep -E "elapsed time per iteration|max allocated" "$out" | tail -n 8 || true
}

# Realistic PP=4 DP=1 batch: gbs=64 @ mbs=2 -> 32 microbatches per step (mirrors 96-GPU DP=24 GBS=1536 -> 32 mbs/rank!)
# 1. Official Puro-2B Phase-2 layout 'Et*9|t*9|t*9|tL'
run_pp4_case "01_dense_official_9991"    0 0 2 64 'Et*9|t*9|t*9|tL'
run_pp4_case "02_v3_k2_official_9991"    1 0 2 64 'Et*9|t*9|t*9|tL' "${K2_ARGS[@]}"
run_pp4_case "03_v4_k2_official_9991"    1 1 2 64 'Et*9|t*9|t*9|tL' "${K2_ARGS[@]}"
run_pp4_case "04_v3_k3_official_9991"    1 0 2 64 'Et*9|t*9|t*9|tL' "${K3_ARGS[@]}"
run_pp4_case "05_v4_k3_official_9991"    1 1 2 64 'Et*9|t*9|t*9|tL' "${K3_ARGS[@]}"
run_pp4_case "06_v3_8x1536k1_9991"       1 0 2 64 'Et*9|t*9|t*9|tL' "${E8K1_ARGS[@]}"
run_pp4_case "07_v4_8x1536k1_9991"       1 1 2 64 'Et*9|t*9|t*9|tL' "${E8K1_ARGS[@]}"

# 2. Rebalanced PP=4 layouts (slashing 9-layer bottleneck stage down to 7-8 layers while checking <32 GB!)
run_pp4_case "08_dense_bal_8884"         0 0 2 64 'Et*8|t*8|t*8|t*4L'
run_pp4_case "09_v3_k2_bal_8884"         1 0 2 64 'Et*8|t*8|t*8|t*4L' "${K2_ARGS[@]}"
run_pp4_case "10_v3_k2_bal_7885"         1 0 2 64 'Et*7|t*8|t*8|t*5L' "${K2_ARGS[@]}"
run_pp4_case "11_v3_k2_bal_7777"         1 0 2 64 'Et*7|t*7|t*7|t*7L' "${K2_ARGS[@]}"
run_pp4_case "12_v4_k2_bal_7885"         1 1 2 64 'Et*7|t*8|t*8|t*5L' "${K2_ARGS[@]}"
run_pp4_case "13_v3_k3_bal_7885"         1 0 2 64 'Et*7|t*8|t*8|t*5L' "${K3_ARGS[@]}"
run_pp4_case "14_v3_k2_bal_7885_mbs4"    1 0 4 64 'Et*7|t*8|t*8|t*5L' "${K2_ARGS[@]}"
run_pp4_case "15_v4_k2_bal_7885_mbs4"    1 1 4 64 'Et*7|t*8|t*8|t*5L' "${K2_ARGS[@]}"

python3 - "$LOG_DIR" << 'PY'
import json, os, re, statistics, sys
d = sys.argv[1]
it_re = re.compile(r"iteration\s+(\d+)/.*?elapsed time per iteration \(ms\):\s*([0-9.]+)")
mem_re = re.compile(r"\[Rank\s+(\d+)\].*?max allocated:\s*([0-9.]+)")
mem_any = re.compile(r"max allocated:\s*([0-9.]+)")
rows = {}
base_ms = None
print("\n| Case | Status | Median Iter (ms) | vs Official Dense | Max VRAM (GB) | 32GB Safe? | Per-Rank VRAM (GB) |")
print("|---|---|---:|---:|---:|:---:|---|")
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".log"): continue
    name = fn[:-4]
    txt = open(os.path.join(d, fn), errors="replace").read()
    its = [(int(m.group(1)), float(m.group(2))) for m in it_re.finditer(txt)]
    steady = [x[1] for x in its if x[0] >= 4]
    rank_mems = {}
    for m in mem_re.finditer(txt):
        r, mb = int(m.group(1)), float(m.group(2))
        rank_mems[r] = max(rank_mems.get(r, 0.0), mb / 1024.0)
    if not rank_mems:
        all_m = [float(m.group(1)) / 1024.0 for m in mem_any.finditer(txt)]
        pk = max(all_m) if all_m else 0.0
    else:
        pk = max(rank_mems.values())
    if steady:
        med = statistics.median(steady)
        if name.startswith("01_dense_official"):
            base_ms = med
        rel = f"{(med / base_ms - 1.0) * 100:+.1f}%" if base_ms else "base"
        safe = "YES" if pk < 31.5 else "NO (>32G)"
        rm_str = ", ".join(f"R{r}:{v:.1f}" for r, v in sorted(rank_mems.items())) if rank_mems else f"{pk:.2f}"
        rows[name] = {
            "iter_ms": round(med, 1),
            "vs_official_dense_pct": round((med / base_ms - 1.0) * 100, 2) if base_ms else 0.0,
            "peak_gb": round(pk, 2),
            "per_rank_gb": {str(r): round(v, 2) for r, v in sorted(rank_mems.items())},
            "rtx5090_32gb_safe": pk < 31.5,
        }
        print(f"| {name} | OK | {med:.1f} | {rel} | {pk:.2f} | {safe} | {rm_str} |")
    else:
        rows[name] = {"status": "FAILED", "peak_gb": round(pk, 2)}
        print(f"| {name} | FAILED | - | - | {pk:.2f} | - | - |")
open(os.path.join(d, "summary.json"), "w").write(json.dumps(rows, indent=2))
print(f"\nSaved {os.path.join(d, 'summary.json')}")
PY
rm -rf "$HOME/projects/puro/runs/pp4_preflight_${SLURM_JOB_ID}"
date
