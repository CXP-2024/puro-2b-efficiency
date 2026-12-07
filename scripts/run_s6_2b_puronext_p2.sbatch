#!/usr/bin/env bash
#SBATCH --job-name=s6-2b-pn-p2
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #6 Grand Finale: Puro-Next True-2B Phase-2 Tail-Kept 55% (1,650 steps = 3.46B tok, D4.5->D10)
# Starts from Puro-Next True-2B Phase-1 iter_0005000 and runs exact Sprint #5 tail_55 curriculum!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:-shk2_engr_mtp1}"
P1_CKPT="${P1_CKPT:-$HOME/projects/puro/runs/s6_2b_5000_${EXP}/ckpt}"
P1_STEP="${P1_STEP:-5000}"
P2_STEPS="${P2_STEPS:-1650}"
ORDER_NPY="${ORDER_NPY:-$HOME/projects/puro/results/s5_phase2_orders/p2_tail_55pct_1650.npy}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"

TARGET_ITER=$((P1_STEP + P2_STEPS))
export RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/s6_2b_p2_tail55_${EXP}}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

echo "=== Sprint6 Puro-Next True-2B P2 Tail-Kept 55% EXP=${EXP} TARGET=${TARGET_ITER} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

test -f "$ORDER_NPY" || { echo "Missing $ORDER_NPY!" >&2; exit 2; }
test -d "$P1_CKPT/iter_$(printf '%07d' "$P1_STEP")" || { echo "Missing $P1_CKPT/iter_$(printf '%07d' "$P1_STEP")!" >&2; exit 2; }

CUR_IT=0
if [ -f "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" ]; then
  CUR_IT=$(cat "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
  echo "Found existing Phase-2 checkpoint at iteration ${CUR_IT}"
  if [ "${CUR_IT:-0}" -ge "$TARGET_ITER" ] 2>/dev/null; then
    echo "Already finished >= ${TARGET_ITER}! Exiting cleanly."
    exit 0
  fi
  for d in "$RUN_DIR/ckpt"/iter_*; do
    [ -d "$d" ] || continue
    st=$((10#$(basename "$d" | sed 's/iter_//')))
    if [ "$st" -ne "$CUR_IT" ] && [ "$st" -ne "$TARGET_ITER" ]; then
      rm -rf "$d"
    fi
  done
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase2
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase2
export STRIPE_SHUFFLE=0
export PURO_REGMIX_ORDER_NPY="$ORDER_NPY"
export PURO_REGMIX_LRU=32

export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 MICRO_BATCH="${MICRO_BATCH:-4}" GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TARGET_ITER * 512))
export WARMUP_SAMPLES=25600
export LR="${LR:-0.002}" MIN_LR="1e-5" LR_DECAY_STYLE="linear"
export MUON_LR_MULT="3.5" PURO_EXPERT_LR_MULT="1.0"
export PRECISION=fp8 PP_SIZE=1 FAST_MOE=1
export PURO_TE_FP8_LM_HEAD=0
export PURO_MOE_TOPK_SCALE="2.0"
export PURO_MOE_BIAS_FREEZE_FRAC=$(python3 -c "print(f'{($P1_STEP + 0.90 * $P2_STEPS) / $TARGET_ITER:.4f}')")
export EVAL_INTERVAL=330 EVAL_ITERS=16 NO_SAVE=1
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

export PURO_BLOCK_ATTNRES=0 PURO_NVFP4_SIM=0
export PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14" PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --num-workers 2
  --save "$RUN_DIR/ckpt"
  --save-interval 2000
  --lr-decay-samples $((P2_STEPS * 512))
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

if [ "${CUR_IT:-0}" -le 0 ]; then
  echo ">>> Fresh Phase-2 start from $P1_CKPT (step $P1_STEP) -> target $TARGET_ITER"
  EXTRA_ARGS+=(
    --load "$P1_CKPT"
    --ckpt-step "$P1_STEP"
    --override-opt-param-scheduler
    --reset-opt-param-scheduler-progress
    --reset-train-dataloader-progress
    --no-load-rng
  )
else
  echo ">>> Resuming Phase-2 from $RUN_DIR/ckpt (iter $CUR_IT -> $TARGET_ITER)"
  EXTRA_ARGS+=(--load "$RUN_DIR/ckpt")
fi

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"

if [ -d "$RUN_DIR/ckpt/iter_$(printf '%07d' "$TARGET_ITER")" ]; then
  for d in "$RUN_DIR/ckpt"/iter_*; do
    [ -d "$d" ] || continue
    st=$((10#$(basename "$d" | sed 's/iter_//')))
    if [ "$st" -ne "$TARGET_ITER" ]; then
      rm -rf "$d"
    fi
  done
fi

echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date
