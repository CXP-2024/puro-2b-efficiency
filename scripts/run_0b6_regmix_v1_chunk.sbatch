#!/usr/bin/env bash
#SBATCH --job-name=puro-0b6-regmix
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=01:55:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Track 3: Real Puro-Megatron 0.6B MoE (16x384 k=2) Head-to-Head on Locked puro-historical-v1-20261202!
#   ARM=natural : Standard global-shuffled official Phase 1 (PURO_STRIPE_SHUFFLE=128)
#   ARM=regmix  : Zero-duplication row-level RegMix-Puro15 (PURO_REGMIX_ORDER_NPY)
# Both train 5,000 steps (10.49B tok, LR 0.005 -> 1e-5 linear) in preemption-immune <2h 4-GPU chunks
# using native Megatron --exit-duration-in-mins 102 + automatic checkpoint resume!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

ARM="${ARM:?set ARM=natural|regmix}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/v5_0b6_10b_${ARM}}"
export RUN_DIR

echo "=== 0.6B MoE RegMix H2H ARM=${ARM} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

# Skip cleanly if already completed 5,000 steps!
if [ -f "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" ]; then
  CUR_IT=$(cat "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
  echo "Found existing checkpoint at iteration ${CUR_IT}"
  if [ "$CUR_IT" = "5000" ] || [ "${CUR_IT:-0}" -ge 5000 ] 2>/dev/null; then
    echo "Already finished >= 5000 steps! Exiting cleanly."
    exit 0
  fi
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export PURO_STRIPE_SEED=42

if [[ "$ARM" == "regmix" ]]; then
  export PURO_REGMIX_ORDER_NPY="${PURO_REGMIX_ORDER_NPY:-$HOME/projects/puro/results/v1_regmix_index/v1_phase1_regmix_puro15_order.npy}"
  export PURO_REGMIX_LRU=96
  test -f "$PURO_REGMIX_ORDER_NPY" || { echo "Missing $PURO_REGMIX_ORDER_NPY!" >&2; exit 2; }
  echo "Using PURO_REGMIX_ORDER_NPY=$PURO_REGMIX_ORDER_NPY"
else
  unset PURO_REGMIX_ORDER_NPY || true
fi

export NUM_LAYERS=28 HIDDEN=1024 FFN=3072 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=64 UNTIE_EMBED=0
export SEQ_LEN=4096 MICRO_BATCH=8 GLOBAL_BATCH=512
export TRAIN_SAMPLES=2560000    # 5,000 steps = 10.49B tokens
export WARMUP_SAMPLES=40960     # 80 steps
export LR=0.005 MIN_LR=1e-5 LR_DECAY_STYLE=linear
export MUON_LR_MULT=3.0 PURO_EXPERT_LR_MULT=1.0
export PRECISION="${PRECISION:-bf16}"
export FAST_MOE=1
export PURO_MOE_BIAS_FREEZE_FRAC=0.90
export PURO_MOE_TOPK_SCALE="${PURO_MOE_TOPK_SCALE:-}"
export PP_SIZE=1
export EVAL_INTERVAL=500 EVAL_ITERS=16 SAVE_INTERVAL=500 NO_SAVE=0
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
EXIT_MINS="${EXIT_MINS:-98}"

MOE_ARGS=(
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

bash scripts/run_proxy.sh \
  --timing-log-level 0 \
  --seed 42 \
  --exit-duration-in-mins "$EXIT_MINS" \
  "${MOE_ARGS[@]}"

echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date
