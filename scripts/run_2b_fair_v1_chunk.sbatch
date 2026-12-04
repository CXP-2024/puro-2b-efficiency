#!/usr/bin/env bash
#SBATCH --job-name=puro-2b-v5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=01:55:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Track 2 Step 2: Fair True Puro-2B 3-Way Head-to-Head Past 3 TPP Crossover (Locked Final v1!)
#   EXP=dense | moe_k2 | moe_k3
#   ALL THREE at identical MUON_LR_MULT=3.5, PURO_EXPERT_LR_MULT=1.0, GBS=512, FP8,
#   3,000 steps (6.29B tok = 4.46 TPP > 3.0 TPP crossover, fully annealed LR -> 1e-5)!
#   Preemption-immune <2h 4-GPU chunking via --exit-duration-in-mins 100 + auto-resume!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=dense|moe_k2|moe_k3}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
TRAIN_STEPS="${TRAIN_STEPS:-3000}"
RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/v5_2b_3k_${EXP}}"
export RUN_DIR

echo "=== Fair True-2B V5 EXP=${EXP} STEPS=${TRAIN_STEPS} NGPU=${NGPU} TOPK_SCALE=${PURO_MOE_TOPK_SCALE:-1.0} node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

if [ -f "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" ]; then
  CUR_IT=$(cat "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
  echo "Found existing checkpoint at iteration ${CUR_IT}"
  if [ "${CUR_IT:-0}" -ge "$TRAIN_STEPS" ] 2>/dev/null; then
    echo "Already finished >= ${TRAIN_STEPS} steps! Exiting cleanly."
    exit 0
  fi
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export PURO_STRIPE_SEED=42

# Exact Puro-2B target architecture
export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 MICRO_BATCH="${MICRO_BATCH:-4}" GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TRAIN_STEPS * 512))
export WARMUP_SAMPLES=40960
export LR="${LR:-0.005}" MIN_LR="${MIN_LR:-1e-5}" LR_DECAY_STYLE=linear
export MUON_LR_MULT="${MUON_LR_MULT:-3.5}"
export PURO_EXPERT_LR_MULT=1.0
export PRECISION=fp8
export PP_SIZE=1
export EVAL_INTERVAL=250 EVAL_ITERS=16 SAVE_INTERVAL=500 NO_SAVE=0
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
EXIT_MINS="${EXIT_MINS:-100}"

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --exit-duration-in-mins "$EXIT_MINS"
)

case "$EXP" in
  dense)
    export FAST_MOE=0
    ;;
  moe_k2)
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
  moe_k3)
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
    echo "Unknown EXP=$EXP" >&2; exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date
