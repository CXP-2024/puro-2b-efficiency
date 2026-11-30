#!/usr/bin/env bash
#SBATCH --job-name=puro-2b-sys
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=00:45:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# V3-Sys: Full 28-Layer Puro-2B (H=2048, FFN=6144, untied, kv=128) 8xH100 Systems Matrix.
# Verifies:
#   1. Real 8-GPU DP=8 PP=1 speedup & AllReduce overhead (Dense FP8 vs FastGroupedMoE v2 k=2)
#   2. Official Puro-2B Phase 1 PP=2 ('Et*18|t*10L') & Phase 2 PP=4 ('Et*9|t*9|t*9|tL')
#      compatibility and EXACT per-GPU peak VRAM vs RTX 5090 32 GB limit!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

LOG_DIR="results/sys_2b_8gpu_${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"
echo "=== V3-Sys 8xH100 28L Puro-2B PP/DP Matrix on $(hostname), job=${SLURM_JOB_ID} ==="

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export NUM_LAYERS=28
export HIDDEN=2048
export FFN=6144
export HEADS=16
export QUERY_GROUPS=8
export KV_CHANNELS=128
export UNTIE_EMBED=1
export SEQ_LEN=4096
export LR=0.005
export MIN_LR=0.0005
export LR_DECAY_STYLE=power
export MUON_LR_MULT=10.0
export EVAL_INTERVAL=1000
export EVAL_ITERS=1
export NO_SAVE=1
export NGPU=8

ALF_2B=(
  --num-experts 16
  --moe-ffn-hidden-size 768
  --moe-router-topk 2
  --moe-grouped-gemm
  --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss
  --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid
  --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.001
  --moe-router-dtype fp32
)

run_case() {
  local name="$1"
  local prec="$2"
  local fmoe="$3"
  local pp="$4"
  local mbs="$5"
  local gbs="$6"
  shift 6
  echo ""
  echo ">>> CASE: ${name} (prec=${prec} fast_moe=${fmoe} PP=${pp} mbs=${mbs} gbs=${gbs}) <<<"
  export PRECISION="$prec"
  export FAST_MOE="$fmoe"
  export PP_SIZE="$pp"
  export MICRO_BATCH="$mbs"
  export GLOBAL_BATCH="$gbs"
  export TRAIN_SAMPLES=$((gbs * 12))
  export WARMUP_SAMPLES=$((gbs * 2))
  export MASTER_PORT=$((29810 + (RANDOM % 150)))
  export RUN_DIR="$HOME/projects/puro/runs/sys2b_${SLURM_JOB_ID}/${name}"
  local out="${LOG_DIR}/${name}.log"
  if bash scripts/run_proxy.sh --timing-log-level 2 --seed 42 "$@" >"$out" 2>&1; then
    echo "  STATUS=OK"
  else
    echo "  STATUS=FAILED (tail follows)"
    tail -n 15 "$out"
  fi
  grep -E "elapsed time per iteration|max allocated|max reserved" "$out" | tail -n 8 || true
}

# 1. PP=1 DP=8 (gbs=128 -> 4 microbatches/rank @ mbs=4)
run_case "dense_bf16_pp1_mbs4"       bf16 0 1 4 128
run_case "dense_fp8_pp1_mbs4"        fp8  0 1 4 128
run_case "fastmoe_k2_bf16_pp1_mbs4"  bf16 1 1 4 128 "${ALF_2B[@]}"
run_case "fastmoe_k2_fp8a_pp1_mbs4"  fp8  1 1 4 128 "${ALF_2B[@]}"

# 2. PP=2 DP=4 (official Puro-2B Phase 1 layout, gbs=128 -> 8 mbs/rank @ mbs=4, or 16 @ mbs=2)
run_case "dense_fp8_pp2_mbs2"        fp8  0 2 2 128 --pipeline-model-parallel-layout 'Et*18|t*10L' --use-tp-pp-dp-mapping
run_case "fastmoe_k2_fp8a_pp2_mbs2"  fp8  1 2 2 128 --pipeline-model-parallel-layout 'Et*18|t*10L' --use-tp-pp-dp-mapping "${ALF_2B[@]}"
run_case "dense_fp8_pp2_mbs4"        fp8  0 2 4 128 --pipeline-model-parallel-layout 'Et*18|t*10L' --use-tp-pp-dp-mapping
run_case "fastmoe_k2_fp8a_pp2_mbs4"  fp8  1 2 4 128 --pipeline-model-parallel-layout 'Et*18|t*10L' --use-tp-pp-dp-mapping "${ALF_2B[@]}"

# 3. PP=4 DP=2 (official Puro-2B Phase 2 layout, gbs=128 -> 32 mbs/rank @ mbs=2)
run_case "dense_fp8_pp4_mbs2"        fp8  0 4 2 128 --pipeline-model-parallel-layout 'Et*9|t*9|t*9|tL' --use-tp-pp-dp-mapping
run_case "fastmoe_k2_fp8a_pp4_mbs2"  fp8  1 4 2 128 --pipeline-model-parallel-layout 'Et*9|t*9|t*9|tL' --use-tp-pp-dp-mapping "${ALF_2B[@]}"

echo ""
echo "=== PARSING SUMMARY ==="
python3 - "$LOG_DIR" << 'PY'
import json, os, re, statistics, sys
d = sys.argv[1]
it_re = re.compile(r"iteration\s+(\d+)/.*?elapsed time per iteration \(ms\):\s*([0-9.]+).*?throughput per GPU \(TFLOP/s/GPU\):\s*([0-9.]+)")
mem_re = re.compile(r"max allocated:\s*([0-9.]+)")
fwd_re = re.compile(r"forward-compute:\s*([0-9.]+)")
bwd_re = re.compile(r"backward-compute:\s*([0-9.]+)")
opt_re = re.compile(r"optimizer:\s*([0-9.]+)")

rows = {}
print("| Case | Status | Median Iter (ms) | TFLOP/s/GPU | Peak Alloc (GB) | Fwd (ms) | Bwd (ms) | Opt (ms) |")
print("|---|---|---:|---:|---:|---:|---:|---:|")
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".log"):
        continue
    name = fn[:-4]
    txt = open(os.path.join(d, fn), errors="replace").read()
    its = [(int(m.group(1)), float(m.group(2)), float(m.group(3))) for m in it_re.finditer(txt)]
    steady = [x for x in its if x[0] >= 4]
    mems = [float(m.group(1)) for m in mem_re.finditer(txt)]
    fwds = [float(m.group(1)) for m in fwd_re.finditer(txt)]
    bwds = [float(m.group(1)) for m in bwd_re.finditer(txt)]
    opts = [float(m.group(1)) for m in opt_re.finditer(txt)]
    if steady:
        med_ms = statistics.median([x[1] for x in steady])
        med_tf = statistics.median([x[2] for x in steady])
        pk_gb = max(mems) / 1024.0 if mems else 0.0
        f_ms = statistics.median(fwds[-4:]) if fwds else 0.0
        b_ms = statistics.median(bwds[-4:]) if bwds else 0.0
        o_ms = statistics.median(opts[-4:]) if opts else 0.0
        rows[name] = {"iter_ms": round(med_ms, 1), "tflops": round(med_tf, 1), "peak_gb": round(pk_gb, 2), "fwd_ms": round(f_ms, 1), "bwd_ms": round(b_ms, 1), "opt_ms": round(o_ms, 1)}
        print(f"| {name} | OK | {med_ms:.1f} | {med_tf:.1f} | {pk_gb:.2f} | {f_ms:.1f} | {b_ms:.1f} | {o_ms:.1f} |")
    else:
        rows[name] = {"status": "FAILED"}
        print(f"| {name} | FAILED | - | - | - | - | - | - |")

out_j = os.path.join(d, "summary.json")
open(out_j, "w").write(json.dumps(rows, indent=2))
print(f"Saved {out_j}")
PY
