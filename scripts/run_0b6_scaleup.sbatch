#!/usr/bin/env bash
#SBATCH --job-name=puro-0b6
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=96
#SBATCH --mem=512G
#SBATCH --time=06:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Scale-Up Verification at ~0.55B-0.6B (exact 1/2-width Puro-2B: 28L, H=1024, FFN=3072,
# 16 heads, 8 kv_groups, kv_dim=64, tied embeddings -> 377M non-emb / 533M total dense;
# MoE 16x384 matches Puro-2B's exact 16x768 granularity ratio!).
#
# Schedule: 6.29B tokens = 1,536,000 samples = 3,000 steps @ gbs=512 (~1.8h on 8xH100).
# Submit paired comparison:
#   sbatch --job-name=puro-0b6-dense --export=ALL,EXP=dense   scripts/run_0b6_scaleup.sbatch
#   sbatch --job-name=puro-0b6-k2    --export=ALL,EXP=moe_k2  scripts/run_0b6_scaleup.sbatch
#   sbatch --job-name=puro-0b6-k3    --export=ALL,EXP=moe_k3  scripts/run_0b6_scaleup.sbatch
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=dense|moe_k2|moe_k3|moe_shk1}"
echo "=== 0.6B Scale-Up EXP=${EXP}  node=$(hostname)  GPUs=$(nvidia-smi -L | wc -l)  job=${SLURM_JOB_ID} ==="

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export PURO_STRIPE_SEED=42

# Exact 1/2-width Puro-2B architecture
export NUM_LAYERS=28
export HIDDEN=1024
export FFN=3072
export HEADS=16
export QUERY_GROUPS=8
export KV_CHANNELS=64
export UNTIE_EMBED=0
export SEQ_LEN=4096

export MICRO_BATCH="${MICRO_BATCH:-8}"
export GLOBAL_BATCH=512
export TRAIN_SAMPLES="${TRAIN_SAMPLES:-1536000}"  # 3,000 steps = 6.29B tokens
export WARMUP_SAMPLES=40960
export LR="${LR:-0.005}"
export MIN_LR=1e-5
export LR_DECAY_STYLE=linear
export MUON_LR_MULT=3.0
export PRECISION=bf16

export EVAL_INTERVAL=250
export EVAL_ITERS=16
export SAVE_INTERVAL=3000
export NO_SAVE=0
export NGPU="${NGPU:-8}"
export MASTER_PORT=$((29720 + (SLURM_JOB_ID % 200)))

export RUN_DIR="$HOME/projects/puro/runs/scale_0b6_${EXP}"

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
)

ALF_COMMON=(
  --moe-grouped-gemm
  --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss
  --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid
  --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.001
  --moe-router-dtype fp32
)

case "$EXP" in
  dense)
    export FAST_MOE=0
    ;;
  moe_k2)
    export FAST_MOE=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 "${ALF_COMMON[@]}")
    ;;
  moe_k3)
    export FAST_MOE=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 "${ALF_COMMON[@]}")
    ;;
  moe_shk1)
    export FAST_MOE=1
    EXTRA_ARGS+=(--num-experts 15 --moe-ffn-hidden-size 384 --moe-router-topk 1 --moe-shared-expert-intermediate-size 384 "${ALF_COMMON[@]}")
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2
    exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
