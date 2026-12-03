#!/usr/bin/env bash
#SBATCH --job-name=puro-rscale-abl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=01:30:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Track 2 Step 1: DeepSeek-V3 Routed Scaling Factor Ablation on 0.35B MoE (16x288 k=2)
# Tests whether PURO_MOE_TOPK_SCALE in {1.0, 2.0, 2.5} eliminates the +1.15 nat
# iter-50 router-warmup dip and lowers final loss on locked puro-historical-v1-20261202!
# Runs in <45 min on 4xH100 (preemption-immune <2h!).
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

echo "=== 0.35B Router Top-K Scaling Ablation node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export PURO_STRIPE_SEED=42
export NUM_LAYERS=28 HIDDEN=768 FFN=2304 HEADS=12 QUERY_GROUPS=6 KV_CHANNELS=64 UNTIE_EMBED=0
export SEQ_LEN=4096 MICRO_BATCH=8 GLOBAL_BATCH=512
TRAIN_STEPS="${TRAIN_STEPS:-300}"
export TRAIN_SAMPLES=$((TRAIN_STEPS * 512))    # 300 steps = 629M tok (3.17 TPP on 0.35B, past 3 TPP crossover!)
export WARMUP_SAMPLES=25600                    # 50 steps
export LR=0.006 MIN_LR=1e-5 LR_DECAY_STYLE=linear
export MUON_LR_MULT=3.0 PURO_EXPERT_LR_MULT=1.0 PRECISION=bf16
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}" PP_SIZE=1
export EVAL_INTERVAL=50 EVAL_ITERS=16 NO_SAVE=1

BASE_PORT=$((24000 + (SLURM_JOB_ID % 4000) * 5))
LOG_DIR="results/router_scale_ablation_${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"

MOE_ARGS=(
  --num-experts 16
  --moe-ffn-hidden-size 288
  --moe-router-topk 2
  --moe-grouped-gemm
  --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss
  --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid
  --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002
  --moe-router-dtype fp32
)

# 1-3. MoE k=2 with topk scaling factor = 1.0, 2.0, 2.5 (all 3 finish in ~85 min on 2xH100 < 2h!)
idx=1
for SCALE_F in 1.0 2.0 2.5; do
  tag="moe_k2_s${SCALE_F//./p}"
  echo ">>> Running ${tag} (PURO_MOE_TOPK_SCALE=${SCALE_F}, ${TRAIN_STEPS} steps)..."
  FAST_MOE=1 PURO_MOE_TOPK_SCALE="$SCALE_F" MASTER_PORT=$((BASE_PORT + idx)) \
  RUN_DIR="$HOME/projects/puro/runs/rscale_${SLURM_JOB_ID}/${tag}" \
  bash scripts/run_proxy.sh --timing-log-level 0 --seed 42 "${MOE_ARGS[@]}" >"${LOG_DIR}/${tag}.log" 2>&1
  grep -E "validation loss at iteration|lm loss:" "${LOG_DIR}/${tag}.log" | tail -n 12 || true
  idx=$((idx + 1))
done

echo ""
echo "=== SUMMARY TABLE (Val Loss at Iter 50, 100, 150, 200, 250, 300) ==="
python3 - "$LOG_DIR" << 'PY'
import json, os, re, sys
d = sys.argv[1]
val_re = re.compile(r"validation loss at iteration\s+(\d+)\s+\|\s+lm loss value:\s*([0-9.eE+-]+)")
out = {}
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".log"): continue
    name = fn[:-4]
    txt = open(os.path.join(d, fn), errors="replace").read()
    pts = {int(m.group(1)): float(m.group(2)) for m in val_re.finditer(txt)}
    out[name] = pts
    row = " | ".join(f"{it}:{pts.get(it, float('nan')):.4f}" for it in [50, 100, 150, 200, 250, 300])
    print(f"  {name:14s} -> {row}")
open(os.path.join(d, "summary.json"), "w").write(json.dumps(out, indent=2))
PY
echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date
