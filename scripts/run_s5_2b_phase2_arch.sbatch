#!/usr/bin/env bash
#SBATCH --job-name=s5-p2-arch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=06:30:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #5 Generalized True-2B Phase-2 Runner (supports dense, k2_6in1, k3_6in1; gpu or dev chunked!)
# Required env:
#   ARCH=dense|k2_6in1|k3_6in1
#   MODE=full_100|tail_55|tailbias_55
#   P1_CKPT=/path/to/phase1/ckpt
#   RUN_DIR=/path/to/phase2/run_dir
# Optional env: P1_STEP=5000, EXIT_MINS="" (set 23 for dev 28m chunks)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

ARCH="${ARCH:?set ARCH=dense|k2_6in1|k3_6in1}"
MODE="${MODE:?set MODE=full_100|tail_55|tailbias_55}"
P1_CKPT="${P1_CKPT:?set P1_CKPT}"
P1_STEP="${P1_STEP:-5000}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"

case "$MODE" in
  full_100)    P2_STEPS=3000; ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_full_100pct_3000.npy" ;;
  tail_55)     P2_STEPS=1650; ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_tail_55pct_1650.npy" ;;
  tailbias_55) P2_STEPS=1650; ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_tailbias_55pct_1650.npy" ;;
  *) echo "Unknown MODE=$MODE" >&2; exit 2 ;;
esac

test -f "$ORDER_NPY" || { echo "Missing $ORDER_NPY!" >&2; exit 2; }
test -d "$P1_CKPT/iter_$(printf '%07d' "$P1_STEP")" || { echo "Missing $P1_CKPT/iter_$(printf '%07d' "$P1_STEP")!" >&2; exit 2; }

TARGET_ITER=$((P1_STEP + P2_STEPS))
export RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/s5_2b_p2_${ARCH}_${MODE}}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

echo "=== Sprint5 P2 ARCH=${ARCH} MODE=${MODE} P2_STEPS=${P2_STEPS} TARGET=${TARGET_ITER} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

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
      echo "Pruning superseded ckpt: $d"
      rm -rf "$d"
    fi
  done
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase2
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase2
export STRIPE_SHUFFLE=0
export PURO_REGMIX_ORDER_NPY="$ORDER_NPY"
export PURO_REGMIX_LRU=32

export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 MICRO_BATCH=4 GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TARGET_ITER * 512))
export WARMUP_SAMPLES=25600
export LR="${LR:-0.002}" MIN_LR="1e-5" LR_DECAY_STYLE="linear"
export MUON_LR_MULT="3.5"
export PURO_EXPERT_LR_MULT="1.0"
export PRECISION=fp8
export PP_SIZE=1
export EVAL_INTERVAL=250 EVAL_ITERS=16 NO_SAVE=1
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --num-workers 2
  --save "$RUN_DIR/ckpt"
  --save-interval 1000
  --lr-decay-samples $((P2_STEPS * 512))
)

case "$ARCH" in
  dense)
    export QUERY_GROUPS=8 FAST_MOE=0 PURO_TE_FP8_LM_HEAD=0
    unset PURO_MOE_TOPK_SCALE PURO_MOE_BIAS_FREEZE_FRAC || true
    ;;
  k2_6in1)
    export QUERY_GROUPS=4 FAST_MOE=1 PURO_TE_FP8_LM_HEAD=1
    export PURO_MOE_TOPK_SCALE="2.5"
    export PURO_MOE_BIAS_FREEZE_FRAC=$(python3 -c "print(f'{($P1_STEP + 0.90 * $P2_STEPS) / $TARGET_ITER:.4f}')")
    EXTRA_ARGS+=(
      --window-size 1024,0 --window-attn-skip-freq 4
      --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2
      --moe-grouped-gemm --moe-token-dispatcher-type alltoall
      --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
      --moe-router-score-function sigmoid --moe-router-enable-expert-bias
      --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
    )
    ;;
  k3_6in1)
    export QUERY_GROUPS=4 FAST_MOE=1 PURO_TE_FP8_LM_HEAD=1
    export PURO_MOE_TOPK_SCALE="2.5"
    export PURO_MOE_BIAS_FREEZE_FRAC=$(python3 -c "print(f'{($P1_STEP + 0.90 * $P2_STEPS) / $TARGET_ITER:.4f}')")
    EXTRA_ARGS+=(
      --window-size 1024,0 --window-attn-skip-freq 4
      --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3
      --moe-grouped-gemm --moe-token-dispatcher-type alltoall
      --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
      --moe-router-score-function sigmoid --moe-router-enable-expert-bias
      --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
    )
    ;;
  *) echo "Unknown ARCH=$ARCH" >&2; exit 2 ;;
esac

if [ -n "${EXIT_MINS:-}" ]; then
  EXTRA_ARGS+=(--exit-duration-in-mins "$EXIT_MINS")
fi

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
      echo "Pruning superseded checkpoint: $d"
      rm -rf "$d"
    fi
  done
fi

echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date
