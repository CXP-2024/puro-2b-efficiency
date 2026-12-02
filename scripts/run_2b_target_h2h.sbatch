#!/usr/bin/env bash
#SBATCH --job-name=puro-v3-2b
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=12:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Wave 3 (V3): Direct Full-Scale Target Puro-2B Head-to-Head Validation!
#   - EXACT Puro-2B architecture: 28L, H=2048, FFN=6144, 16 heads / 8 kv_groups, kv_dim=128, untied
#   - EXACT Puro-2B optimizer: MuonHyperball lr=0.005, lr_mult=10.0, linear anneal to 1e-5
#   - Precision: FP8 blockwise (Dense full FP8 vs FastGroupedMoE v2 FP8-Attn + BF16-MoE)
#   - Schedule: 5,000 steps @ gbs=512 = 10.49B tokens (~7.8h Dense / ~6.8h MoE on 8xH100!)
#
# Submit with:
#   sbatch --job-name=puro-v3-2b-dense --export=ALL,EXP=dense  scripts/run_2b_target_h2h.sbatch
#   sbatch --job-name=puro-v3-2b-moe   --export=ALL,EXP=moe_k2 scripts/run_2b_target_h2h.sbatch
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=dense|moe_k2|moe_k3}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
echo "=== True Puro-2B Target Validation EXP=${EXP} NGPU=${NGPU} MUON_LR_MULT=${MUON_LR_MULT:-10.0} node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
echo "Dataset release: $(cat /cfs/datasets/puro/dataset-info.json | head -c 120)"
date

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export PURO_STRIPE_SEED=42

# Exact Puro-2B target architecture (run_puro_2b.sh)
export NUM_LAYERS=28
export HIDDEN=2048
export FFN=6144
export HEADS=16
export QUERY_GROUPS=8
export KV_CHANNELS=128
export UNTIE_EMBED=1
export SEQ_LEN=4096

export MICRO_BATCH="${MICRO_BATCH:-4}"
export GLOBAL_BATCH=512
export TRAIN_SAMPLES="${TRAIN_SAMPLES:-2560000}"   # 5,000 steps = 10.49B tokens
export WARMUP_SAMPLES=40960
export LR="${LR:-0.005}"
export MIN_LR="${MIN_LR:-1e-5}"
export LR_DECAY_STYLE="${LR_DECAY_STYLE:-linear}"
export MUON_LR_MULT="${MUON_LR_MULT:-10.0}"
export PURO_EXPERT_LR_MULT="${PURO_EXPERT_LR_MULT:-1.0}"
export PRECISION="${PRECISION:-fp8}"

export EVAL_INTERVAL="${EVAL_INTERVAL:-250}"
export EVAL_ITERS=16
export SAVE_INTERVAL="${SAVE_INTERVAL:-2500}"
export NO_SAVE=0
export PP_SIZE=1
export MASTER_PORT=$((21000 + (SLURM_JOB_ID % 6000) * 4))
export RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/v3_2b_10b_${EXP}}"

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
)

case "$EXP" in
  dense)
    export FAST_MOE=0
    ;;
  moe_k2|moe_k2_fixed)
    export FAST_MOE=1
    export PURO_MOE_BIAS_FREEZE_FRAC=0.90
    EXTRA_ARGS+=(
      --num-experts 16
      --moe-ffn-hidden-size 768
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
    ;;
  moe_k3|moe_k3_fixed)
    export FAST_MOE=1
    export PURO_MOE_BIAS_FREEZE_FRAC=0.90
    EXTRA_ARGS+=(
      --num-experts 16
      --moe-ffn-hidden-size 768
      --moe-router-topk 3
      --moe-grouped-gemm
      --moe-token-dispatcher-type alltoall
      --moe-router-load-balancing-type aux_loss
      --moe-aux-loss-coeff 1e-4
      --moe-router-score-function sigmoid
      --moe-router-enable-expert-bias
      --moe-router-bias-update-rate 0.002
      --moe-router-dtype fp32
    )
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2
    exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date
