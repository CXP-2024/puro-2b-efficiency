#!/usr/bin/env bash
#SBATCH --job-name=dev-fair2b-3way
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=10:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Fair Unconfounded True Puro-2B 3-Way Head-to-Head (Dense FP8 vs MoE k=2 vs MoE k=3)
# ALL THREE models run at IDENTICAL optimal MUON_LR_MULT=3.5, PURO_EXPERT_LR_MULT=1.0,
# GBS=512, MICRO_BATCH=4, FP8 blockwise, 2,000 steps (4.19B tokens) with linear decay
# strictly to LR=1e-5 on identical puro-combined-20261201 Phase 1 dataset!
#
# Auto-resumable: saves every 500 steps and skips any arm already completed at 2000 steps!
# Total runtime on 8xH100: ~3h00m (Dense) + ~2h36m (k=2) + ~2h44m (k=3) = ~8h20m (<10h).
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
STEPS="${STEPS:-2000}"
GLOBAL_BATCH=512
TRAIN_SAMPLES=$((STEPS * GLOBAL_BATCH))
SAVE_EVERY="${SAVE_EVERY:-500}"

echo "=== FAIR UNCONFOUNDED TRUE PURO-2B 3-WAY H2H (MUON_LR_MULT=3.5, STEPS=${STEPS}, NGPU=${NGPU}) ==="
echo "Node=$(hostname) Job=${SLURM_JOB_ID}"
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
echo "Dataset release: $(cat /cfs/datasets/puro/dataset-info.json | head -c 120)"
date

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export PURO_STRIPE_SEED=42

# Exact Puro-2B target architecture (examples/puro/run_puro_2b.sh)
export NUM_LAYERS=28
export HIDDEN=2048
export FFN=6144
export HEADS=16
export QUERY_GROUPS=8
export KV_CHANNELS=128
export UNTIE_EMBED=1
export SEQ_LEN=4096

export MICRO_BATCH=4
export GLOBAL_BATCH=512
export TRAIN_SAMPLES
export WARMUP_SAMPLES=40960
export LR=0.005
export MIN_LR=1e-5
export LR_DECAY_STYLE=linear
export MUON_LR_MULT=3.5
export PURO_EXPERT_LR_MULT=1.0
export PRECISION=fp8
export EVAL_INTERVAL=250
export EVAL_ITERS=16
export SAVE_INTERVAL="$SAVE_EVERY"
export NO_SAVE=0
export PP_SIZE=1

BASE_PORT=$((24000 + (SLURM_JOB_ID % 5000) * 4))

run_arm() {
  local NAME="$1"
  local PORT_OFF="$2"
  local FAST_FLAG="$3"
  shift 3
  local RDIR="$HOME/projects/puro/runs/v4_2b_fair_${NAME}"

  if [[ -f "$RDIR/ckpt/latest_checkpointed_iteration.txt" ]]; then
    local CUR_IT
    CUR_IT=$(cat "$RDIR/ckpt/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
    if [[ "$CUR_IT" == "$STEPS" ]]; then
      echo ">>> [SKIP ARM ${NAME}] Already completed at iter ${CUR_IT}/${STEPS}!"
      return 0
    fi
  fi

  echo ""
  echo "=================================================================="
  echo ">>> [ARM ${NAME}] steps=${STEPS} MUON_LR_MULT=3.5 FAST_MOE=${FAST_FLAG} RUN_DIR=${RDIR}"
  date
  echo "=================================================================="
  FAST_MOE="$FAST_FLAG" \
  PURO_MOE_BIAS_FREEZE_FRAC="$([[ "$FAST_FLAG" == "1" ]] && echo 0.90 || echo "")" \
  MASTER_PORT=$((BASE_PORT + PORT_OFF)) \
  RUN_DIR="$RDIR" \
  bash scripts/run_proxy.sh --timing-log-level 0 --seed 42 "$@"
}

MOE_COMMON=(
  --num-experts 16
  --moe-ffn-hidden-size 768
  --moe-grouped-gemm
  --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss
  --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid
  --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002
  --moe-router-dtype fp32
)

# Arm 1: 2B Dense FP8 @ MUON_LR_MULT=3.5
run_arm "dn35" 0 0

# Arm 2: 2B MoE 16x768 k=2 FIXED @ MUON_LR_MULT=3.5 (FastGroupedMoE v3)
run_arm "k2_35" 1 1 --moe-router-topk 2 "${MOE_COMMON[@]}"

# Arm 3: 2B MoE 16x768 k=3 FIXED @ MUON_LR_MULT=3.5 (FastGroupedMoE v3)
run_arm "k3_35" 2 1 --moe-router-topk 3 "${MOE_COMMON[@]}"

echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
echo "=== FAIR TRUE PURO-2B 3-WAY H2H COMPLETE ==="
date
