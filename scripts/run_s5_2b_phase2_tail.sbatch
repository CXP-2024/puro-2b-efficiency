#!/usr/bin/env bash
#SBATCH --job-name=s5-p2-tail
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=18:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #5 Track 1: True Puro-2B Phase-2 Tail-Kept Curriculum Knockout!
# Starts from identical golden Phase-1 checkpoint: s4_2b_10b_moe_k3_4in1/ckpt/iter_0005000 (Official Avg15 = 35.10%).
# Strictly traverses the full 960B (57,218 shards) Phase-2 ascending quality curve via zero-random-I/O whole-shard maps:
#   MODE=full_100  : 100% budget (3,000 steps = 6.29B tok), D1 -> D10 full curve baseline
#   MODE=front_65  :  65% budget (1,950 steps = 4.09B tok), D1 -> D6.5 (naive front truncation)
#   MODE=unif_65   :  65% budget (1,950 steps = 4.09B tok), D1 -> D10 uniform subsampling
#   MODE=tail_65   :  65% budget (1,950 steps = 4.09B tok), D3.5 -> D10 TAIL-KEPT (skip weakest 35%, keep 100% top-65% tail!)
#   MODE=tail_55   :  55% budget (1,650 steps = 3.46B tok), D4.5 -> D10 aggressive TAIL-KEPT!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

MODE="${MODE:?set MODE=full_100|front_65|unif_65|tail_65|tail_55}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
P1_CKPT="${P1_CKPT:-$HOME/projects/puro/runs/s4_2b_10b_moe_k3_4in1/ckpt}"
P1_STEP="${P1_STEP:-5000}"

case "$MODE" in
  full_100)
    P2_STEPS=3000
    ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_full_100pct_3000.npy"
    ;;
  front_65)
    P2_STEPS=1950
    ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_front_65pct_1950.npy"
    ;;
  unif_65)
    P2_STEPS=1950
    ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_unif_65pct_1950.npy"
    ;;
  tail_65)
    P2_STEPS=1950
    ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_tail_65pct_1950.npy"
    ;;
  tail_55)
    P2_STEPS=1650
    ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_tail_55pct_1650.npy"
    ;;
  tail_45)
    P2_STEPS=1350
    ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_tail_45pct_1350.npy"
    ;;
  tailbias_55)
    P2_STEPS=1650
    ORDER_NPY="$HOME/projects/puro/results/s5_phase2_orders/p2_tailbias_55pct_1650.npy"
    ;;
  *)
    echo "Unknown MODE=$MODE" >&2; exit 2
    ;;
esac

test -f "$ORDER_NPY" || { echo "Missing $ORDER_NPY!" >&2; exit 2; }
test -d "$P1_CKPT/iter_$(printf '%07d' "$P1_STEP")" || { echo "Missing $P1_CKPT/iter_$(printf '%07d' "$P1_STEP")!" >&2; exit 2; }

TARGET_ITER=$((P1_STEP + P2_STEPS))
export RUN_DIR="$HOME/projects/puro/runs/s5_2b_p2_${MODE}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

echo "=== Sprint5 Phase-2 Tail-Kept MODE=${MODE} P2_STEPS=${P2_STEPS} TARGET_ITER=${TARGET_ITER} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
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
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase2
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase2
export STRIPE_SHUFFLE=0
export PURO_REGMIX_ORDER_NPY="$ORDER_NPY"
export PURO_REGMIX_LRU=32

# Exact Puro-2B MoE k=3 architecture matching s4_2b_10b_moe_k3_4in1
export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 MICRO_BATCH=4 GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TARGET_ITER * 512))
export WARMUP_SAMPLES=25600
export LR="${LR:-0.002}" MIN_LR="1e-5" LR_DECAY_STYLE="linear"
export MUON_LR_MULT="3.5"
export PURO_EXPERT_LR_MULT="1.0"
export PRECISION=fp8
export PP_SIZE=1
export FAST_MOE=1
export PURO_MOE_TOPK_SCALE="2.5"
# Freeze expert bias at exact 90% of Phase-2 progression (fair across 3000/1950/1650 steps)
export PURO_MOE_BIAS_FREEZE_FRAC=$(python3 -c "print(f'{($P1_STEP + 0.90 * $P2_STEPS) / $TARGET_ITER:.4f}')")
export EVAL_INTERVAL=250 EVAL_ITERS=16 NO_SAVE=1
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --num-workers 2
  --save "$RUN_DIR/ckpt"
  --save-interval 1000
  --lr-decay-samples $((P2_STEPS * 512))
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
  EXTRA_ARGS+=(
    --load "$RUN_DIR/ckpt"
  )
fi

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"

# Auto-prune any intermediate exit checkpoint if final target checkpoint exists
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
