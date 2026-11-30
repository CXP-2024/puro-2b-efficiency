#!/usr/bin/env bash
#SBATCH --job-name=puro-0b17
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=128
#SBATCH --mem=512G
#SBATCH --time=08:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# E0 / E1 Overtrained Proxy Scaling Experiment on qwen3_0b17 (28L/512H/FFN 1536, tied).
# Aligned with author references/resolved_0b17_author.yaml:
#   - 20.97B tokens = 5,120,000 samples = 10,000 steps @ gbs=512 (220 tok/non-emb-param)
#   - Global zero-copy domain-balanced stripe shuffle (STRIPE_SHUFFLE=128, seed=42)
#   - MuonHyperball (lr=0.007 -> 1e-5 linear, warmup=40,960 samples, lr_mult=3.0)
#   - DeepSeek-V3 Aux-Loss-Free balancing (sigmoid + expert_bias rate=0.001 + aux_loss=1e-4)
#
# Submit with:
#   sbatch --job-name=puro-e0-dense --export=ALL,EXP=e0_dense scripts/run_0b17_scaling.sbatch
#   sbatch --job-name=puro-e1a-k2   --export=ALL,EXP=e1a_k2   scripts/run_0b17_scaling.sbatch
#   sbatch --job-name=puro-e1b-k3   --export=ALL,EXP=e1b_k3   scripts/run_0b17_scaling.sbatch
#   sbatch --job-name=puro-e1c-shk1 --export=ALL,EXP=e1c_shk1 scripts/run_0b17_scaling.sbatch
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=e0_dense|e1a_k2|e1b_k3|e1c_shk1}"
echo "=== EXP=${EXP}  node=$(hostname)  GPUs=$(nvidia-smi -L | wc -l)  job=${SLURM_JOB_ID} ==="

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export PURO_STRIPE_SEED=42

# Author qwen3_0b17 architecture (95.4M non-emb / 173.2M total dense params)
export NUM_LAYERS=28
export HIDDEN=512
export FFN=1536
export HEADS=8
export QUERY_GROUPS=8
export KV_CHANNELS=64
export UNTIE_EMBED=0
export SEQ_LEN=4096

# Schedule: 20.97B tokens = 10,000 steps @ gbs=512 (220 tok / non-emb param)
export MICRO_BATCH="${MICRO_BATCH:-16}"
export GLOBAL_BATCH=512
export TRAIN_SAMPLES="${TRAIN_SAMPLES:-5120000}"
export WARMUP_SAMPLES=40960
export LR=0.007
export MIN_LR=1e-5
export LR_DECAY_STYLE=linear
export MUON_LR_MULT=3.0
export PRECISION=bf16

# 40 eval points along the curve (each 16 iters * 512 = 8,192 interleaved samples = 33.5M tok)
export EVAL_INTERVAL=250
export EVAL_ITERS=16
export SAVE_INTERVAL=5000
export NO_SAVE=0
export NGPU="${NGPU:-8}"
export MASTER_PORT=$((29620 + (SLURM_JOB_ID % 200)))

export RUN_DIR="$HOME/projects/puro/runs/scale_0b17_${EXP}"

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
  e0_dense)
    export FAST_MOE=0
    ;;
  e1a_k2)
    export FAST_MOE=1
    EXTRA_ARGS+=(
      --num-experts 16
      --moe-ffn-hidden-size 192
      --moe-router-topk 2
      "${ALF_COMMON[@]}"
    )
    ;;
  e1b_k3)
    export FAST_MOE=1
    EXTRA_ARGS+=(
      --num-experts 16
      --moe-ffn-hidden-size 192
      --moe-router-topk 3
      "${ALF_COMMON[@]}"
    )
    ;;
  e1c_shk1)
    export FAST_MOE=1
    EXTRA_ARGS+=(
      --num-experts 15
      --moe-ffn-hidden-size 192
      --moe-router-topk 1
      --moe-shared-expert-intermediate-size 192
      "${ALF_COMMON[@]}"
    )
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2
    exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
