#!/usr/bin/env bash
#SBATCH --job-name=s6-2b-pnext
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #6 Grand Finale: Puro-Next True-2B Phase 1 (5,000 steps = 10.49B tok, RegMix-Puro15)
# Exact apples-to-apples comparison vs Official 2B Dense (34.53%) & Sprint #4 k=3 4-in-1 (35.10%).
#   EXP=shk2_engr_mtp1 : 1 Shared Dense (768) + 16 Routed (768, k=2, s=2.0) + Compact GPU Engram (L2,L14) + Native MTP-1
#   EXP=shk2_engr      : 1 Shared Dense (768) + 16 Routed (768, k=2, s=2.0) + Compact GPU Engram (L2,L14)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:-shk2_engr_mtp1}"
TRAIN_STEPS="${TRAIN_STEPS:-5000}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
export RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/s6_2b_${TRAIN_STEPS}_${EXP}}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

# Atomic lock so dual-partition (dev vs gpu) race jobs never concurrently write to RUN_DIR
exec 9>"$RUN_DIR/.train.lock"
if ! flock -n 9; then
  echo "Another job already holds $RUN_DIR/.train.lock — exiting cleanly!"
  exit 0
fi

echo "=== Sprint6 Puro-Next True-2B P1 EXP=${EXP} STEPS=${TRAIN_STEPS} NGPU=${NGPU} MBS=${MICRO_BATCH:-4} node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

if [ -f "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" ]; then
  CUR_IT=$(cat "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
  echo "Found existing checkpoint at iteration ${CUR_IT}"
  if [ "${CUR_IT:-0}" -ge "$TRAIN_STEPS" ] 2>/dev/null; then
    echo "Already finished >= ${TRAIN_STEPS} steps! Exiting cleanly."
    exit 0
  fi
  for d in "$RUN_DIR/ckpt"/iter_*; do
    [ -d "$d" ] || continue
    st=$((10#$(basename "$d" | sed 's/iter_//')))
    if [ "$st" -ne "$CUR_IT" ] && [ "$st" -ne "$TRAIN_STEPS" ]; then
      echo "Auto-pruning superseded intermediate ckpt: $d"
      rm -rf "$d"
    fi
  done
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
export PURO_REGMIX_ORDER_NPY="$HOME/projects/puro/results/v1_regmix_index/v1_phase1_regmix_puro15_order.npy"
export PURO_REGMIX_LRU=96
test -f "$PURO_REGMIX_ORDER_NPY" || { echo "Missing $PURO_REGMIX_ORDER_NPY!" >&2; exit 2; }

export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 MICRO_BATCH="${MICRO_BATCH:-4}" GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TRAIN_STEPS * 512))
export WARMUP_SAMPLES="${WARMUP_SAMPLES:-40960}"
export LR="${LR:-0.005}" MIN_LR="${MIN_LR:-1e-5}" LR_DECAY_STYLE="linear"
export MUON_LR_MULT="3.5" PURO_EXPERT_LR_MULT="1.0"
export PRECISION=fp8 PP_SIZE=1 FAST_MOE=1
export PURO_TE_FP8_LM_HEAD=0
export PURO_MOE_TOPK_SCALE="2.0"
export PURO_MOE_BIAS_FREEZE_FRAC="0.90"
export EVAL_INTERVAL="${EVAL_INTERVAL:-500}" EVAL_ITERS=16 SAVE_INTERVAL="${SAVE_INTERVAL:-5000}" NO_SAVE=0
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

export PURO_BLOCK_ATTNRES=0 PURO_NVFP4_SIM=0
export PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14" PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --num-workers 2
  --num-experts 16
  --moe-ffn-hidden-size 768
  --moe-router-topk 2
  --moe-shared-expert-intermediate-size 768
  --moe-grouped-gemm
  --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss
  --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid
  --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002
  --moe-router-dtype fp32
)

if [ -n "${EXIT_MINS:-}" ]; then
  EXTRA_ARGS+=(--exit-duration-in-mins "$EXIT_MINS")
fi

case "$EXP" in
  shk2_engr)
    ;;
  shk2_engr_mtp1)
    EXTRA_ARGS+=(--mtp-num-layers 1 --mtp-loss-scaling-factor 0.1)
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2; exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date
