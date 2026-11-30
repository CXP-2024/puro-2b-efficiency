#!/usr/bin/env bash
#SBATCH --job-name=puro-v2-0b6
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=16:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Wave 2 (V2): True Overtrained 0.6B Half-Width Puro-2B Scaling Study (31.46B tokens = 15,000 steps)
#   - 28L, H=1024, FFN=3072, 16 heads / 8 kv_groups, kv_dim=64, tied -> 377M non-emb / 533M total
#   - 31.46B tokens = 83.5 tok/non-emb-param (true overtrained regime for 3-scale 2D scaling law!)
#   - Saves intermediate checkpoints (iter 7500 = 15.7B, iter 12500 = 26.2B, iter 15000 = 31.5B)
#   - EXP=dense | moe_k2 | moe_k2_regmix
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=dense|moe_k2|moe_k2_regmix}"
echo "=== V2 Overtrained 0.6B (31.5B tok) EXP=${EXP}  node=$(hostname)  job=${SLURM_JOB_ID} ==="

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export PURO_STRIPE_SEED=42

export NUM_LAYERS=28
export HIDDEN=1024
export FFN=3072
export HEADS=16
export QUERY_GROUPS=8
export KV_CHANNELS=64
export UNTIE_EMBED=0
export SEQ_LEN=4096

export MICRO_BATCH=8
export GLOBAL_BATCH=512
export TRAIN_SAMPLES=7680000    # 15,000 steps * 512 = 31.46B tokens (83.5 tok/non-emb-param)
export WARMUP_SAMPLES=40960
export LR=0.005
export MIN_LR=1e-5
export LR_DECAY_STYLE=linear
export MUON_LR_MULT=3.0
export PRECISION=bf16

export EVAL_INTERVAL=500
export EVAL_ITERS=16
export SAVE_INTERVAL=2500       # Saves 7500, 10000, 12500, 15000 (enables trajectory + checkpoint soup!)
export NO_SAVE=0
export NGPU=8
export MASTER_PORT=$((29680 + (SLURM_JOB_ID % 180)))
export RUN_DIR="$HOME/projects/puro/runs/v2_0b6_31b_${EXP}"

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
)

ALF_0B6=(
  --num-experts 16
  --moe-ffn-hidden-size 384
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

case "$EXP" in
  dense)
    export FAST_MOE=0
    ;;
  moe_k2)
    export FAST_MOE=1
    export PURO_MOE_BIAS_FREEZE_FRAC=0.90
    EXTRA_ARGS+=("${ALF_0B6[@]}")
    ;;
  moe_k2_regmix)
    export FAST_MOE=1
    export PURO_MOE_BIAS_FREEZE_FRAC=0.90
    export PURO_DOMAIN_MAP="$HOME/projects/puro/results/phase1_domain_map.json"
    export PURO_DOMAIN_WEIGHTS="en_web_edu:0.2743,synthetic_edu:0.1676,zh_web_edu:0.1606,math:0.1428,code:0.2046,academic_arxiv:0.0501"
    EXTRA_ARGS+=("${ALF_0B6[@]}")
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2
    exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
