#!/usr/bin/env bash
#SBATCH --job-name=s7-2b-5in1-p2
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=00:55:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #7 Track 5: Two-Stage Closure for Tier-1 5-in-1 (3:1 SWA-1024 + GQA 16:4 + k=3, PP=2 < 32GB!)
# AND Novel Phase-2 Warm-Tail 45% Curriculum Test!
# Starts from Sprint #5's saved Phase-1 checkpoint s5_2b_5000_k3_5in1/ckpt/iter_0005000 (34.66% P1):
#   CURRIC=warmtail_45 : 1,350 steps (-55% P2 compute!) = 10% monotonic prefix (D0..D6) + 90% high-quality tail (D6..D10)
#   CURRIC=tail_55     : 1,650 steps (-45% P2 compute!) = exact Sprint #5 tail_55 (closes 2-stage Tier-1 5-in-1 proof!)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

CURRIC="${CURRIC:-warmtail_45}"
P1_CKPT="$HOME/projects/puro/runs/s5_2b_5000_k3_5in1/ckpt"
P1_STEP=5000
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"

case "$CURRIC" in
  warmtail_45)
    P2_STEPS=1350
    ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_warmtail_45pct_1350.npy"
    ;;
  tail_55)
    P2_STEPS=1650
    ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_tail_55pct_1650.npy"
    ;;
  *)
    echo "Unknown CURRIC=$CURRIC" >&2; exit 2
    ;;
esac

TARGET_ITER=$((P1_STEP + P2_STEPS))
export RUN_DIR="$HOME/projects/puro/runs/s7_2b_5in1_p2_${CURRIC}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

exec 9>"$RUN_DIR/.train.lock"
if ! flock -n 9; then
  echo "Another job already holds $RUN_DIR/.train.lock — exiting cleanly!"
  exit 0
fi

echo "=== Sprint7 True-2B 5-in-1 Phase-2 CURRIC=${CURRIC} TARGET=${TARGET_ITER} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
date
test -f "$ORDER_NPY" || { echo "Missing $ORDER_NPY!" >&2; exit 2; }
test -d "$P1_CKPT/iter_$(printf '%07d' "$P1_STEP")" || { echo "Missing $P1_CKPT/iter_0005000!" >&2; exit 2; }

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

export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=4 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 MICRO_BATCH="${MICRO_BATCH:-4}" GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TARGET_ITER * 512))
export WARMUP_SAMPLES=25600
export LR=0.002 MIN_LR=1e-5 LR_DECAY_STYLE="linear"
export MUON_LR_MULT=3.5 PURO_EXPERT_LR_MULT=1.0
export PRECISION=fp8 PP_SIZE=1 FAST_MOE=1 PURO_TE_FP8_LM_HEAD=0
export PURO_MOE_TOPK_SCALE="2.5"
export PURO_MOE_BIAS_FREEZE_FRAC=$(python3 -c "print(f'{($P1_STEP + 0.90 * $P2_STEPS) / $TARGET_ITER:.4f}')")
export EVAL_INTERVAL=300 EVAL_ITERS=16 NO_SAVE=1
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
export PURO_BLOCK_ATTNRES=0 PURO_ENGRAM=0 PURO_NVFP4_SIM=0

EXTRA_ARGS=(
  --timing-log-level 0 --seed 42 --num-workers 2
  --save "$RUN_DIR/ckpt" --save-interval 2000
  --lr-decay-samples $((P2_STEPS * 512))
  --window-size 1024,0 --window-attn-skip-freq 4
  --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)

if [ -n "${EXIT_MINS:-}" ]; then
  EXTRA_ARGS+=(--exit-duration-in-mins "$EXIT_MINS")
fi

if [ "${CUR_IT:-0}" -le 0 ]; then
  EXTRA_ARGS+=(
    --load "$P1_CKPT" --ckpt-step "$P1_STEP"
    --override-opt-param-scheduler --reset-opt-param-scheduler-progress
    --reset-train-dataloader-progress --no-load-rng
  )
else
  EXTRA_ARGS+=(--load "$RUN_DIR/ckpt")
fi

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
date
