#!/usr/bin/env bash
#SBATCH --job-name=puro-2b-v4-sys
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=00:25:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Track 1: Full 28-Layer Puro-2B (H=2048, FFN=6144, untied, kv=128) 8xH100 Systems Matrix
# comparing Dense FP8 vs FastGroupedMoE v3 (BF16 Experts) vs FastGroupedMoE v4.1 (Fused Triton FP8 Experts)!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

LOG_DIR="results/sys_2b_v4_fp8_${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"
echo "=== FastGroupedMoE v4.1 Fused FP8 8xH100 28L Puro-2B Matrix on $(hostname), job=${SLURM_JOB_ID} ==="
date

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 LR=0.005 MIN_LR=0.0005 LR_DECAY_STYLE=power MUON_LR_MULT=3.5
export EVAL_INTERVAL=1000 EVAL_ITERS=1 NO_SAVE=1 NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"

ALF_K2=(
  --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)
ALF_K3=(
  --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)

run_case() {
  local name="$1" prec="$2" fmoe="$3" fmoe_fp8="$4" pp="$5" mbs="$6" gbs="$7"
  shift 7
  echo ">>> CASE: ${name} (prec=${prec} fast_moe=${fmoe} fp8_exp=${fmoe_fp8} PP=${pp} mbs=${mbs} gbs=${gbs}) <<<"
  export PRECISION="$prec" FAST_MOE="$fmoe" PURO_FAST_MOE_FP8="$fmoe_fp8" PURO_FAST_MOE_FP8_CACHE=1
  export PP_SIZE="$pp" MICRO_BATCH="$mbs" GLOBAL_BATCH="$gbs"
  export TRAIN_SAMPLES=$((gbs * 10)) WARMUP_SAMPLES=$((gbs * 2))
  export MASTER_PORT=$((29100 + (SLURM_JOB_ID % 500) + (RANDOM % 200)))
  export RUN_DIR="$HOME/projects/puro/runs/sys2b_v4_${SLURM_JOB_ID}/${name}"
  local out="${LOG_DIR}/${name}.log"
  if bash scripts/run_proxy.sh --timing-log-level 2 --seed 42 "$@" >"$out" 2>&1; then
    echo "  STATUS=OK"
  else
    echo "  STATUS=FAILED (tail follows)"
    tail -n 18 "$out"
  fi
  grep -E "elapsed time per iteration|max allocated" "$out" | tail -n 6 || true
}

# Realistic GBS=512 (16 microbatches/GPU @ mbs=4, 8 GPUs) -> tests true step-scoped weight cache amortization!
run_case "dense_fp8_pp1_mbs4_g512"         fp8 0 0 1 4 512
run_case "v3_k2_bf16exp_pp1_mbs4_g512"     fp8 1 0 1 4 512 "${ALF_K2[@]}"
run_case "v4_k2_fp8exp_pp1_mbs4_g512"      fp8 1 1 1 4 512 "${ALF_K2[@]}"
run_case "v3_k3_bf16exp_pp1_mbs4_g512"     fp8 1 0 1 4 512 "${ALF_K3[@]}"
run_case "v4_k3_fp8exp_pp1_mbs4_g512"      fp8 1 1 1 4 512 "${ALF_K3[@]}"

# Official Puro-2B Phase 1 PP=2 layout (gbs=256 -> 16 mbs/rank @ mbs=4)
run_case "dense_fp8_pp2_mbs4_g256"         fp8 0 0 2 4 256 --pipeline-model-parallel-layout 'Et*18|t*10L' --use-tp-pp-dp-mapping
run_case "v4_k2_fp8exp_pp2_mbs4_g256"      fp8 1 1 2 4 256 --pipeline-model-parallel-layout 'Et*18|t*10L' --use-tp-pp-dp-mapping "${ALF_K2[@]}"

# Official Puro-2B Phase 2 PP=4 layout (gbs=256 -> 64 mbs/rank @ mbs=2, verifies 32GB RTX 5090 VRAM!)
run_case "v4_k2_fp8exp_pp4_mbs2_g256"      fp8 1 1 4 2 256 --pipeline-model-parallel-layout 'Et*9|t*9|t*9|tL' --use-tp-pp-dp-mapping "${ALF_K2[@]}"

python3 - "$LOG_DIR" << 'PY'
import json, os, re, statistics, sys
d = sys.argv[1]
it_re = re.compile(r"iteration\s+(\d+)/.*?elapsed time per iteration \(ms\):\s*([0-9.]+).*?throughput per GPU \(TFLOP/s/GPU\):\s*([0-9.]+)")
mem_re = re.compile(r"max allocated:\s*([0-9.]+)")
rows = {}
print("\n| Case | Status | Median Iter (ms) | Peak Alloc (GB) |")
print("|---|---|---:|---:|")
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".log"): continue
    name = fn[:-4]
    txt = open(os.path.join(d, fn), errors="replace").read()
    its = [(int(m.group(1)), float(m.group(2))) for m in it_re.finditer(txt)]
    steady = [x[1] for x in its if x[0] >= 4]
    mems = [float(m.group(1)) for m in mem_re.finditer(txt)]
    if steady:
        med = statistics.median(steady)
        pk = max(mems) / 1024.0 if mems else 0.0
        rows[name] = {"iter_ms": round(med, 1), "peak_gb": round(pk, 2)}
        print(f"| {name} | OK | {med:.1f} | {pk:.2f} |")
    else:
        rows[name] = {"status": "FAILED"}
        print(f"| {name} | FAILED | - | - |")
open(os.path.join(d, "summary.json"), "w").write(json.dumps(rows, indent=2))
PY
date
