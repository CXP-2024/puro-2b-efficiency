#!/usr/bin/env bash
#SBATCH --job-name=puro-wsd
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=10:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# WSD (Warmup-Stable-Decay) Multi-Branch Iso-Annealed Scaling Law Runner!
#   1. Trains ONE constant-LR trunk saving checkpoints at BRANCH_STEPS (e.g. "1500,3000,6000").
#   2. Forks a short 20% linear-decay branch (LR -> 1e-5) from EACH trunk checkpoint using
#      native Megatron --lr-decay-style WSD --override-opt-param-scheduler (zero ckpt copying,
#      exact optimizer momentum & dataloader continuation!).
#   3. Every recorded endpoint is 100% fully annealed to LR=1e-5 on the exact same dataset,
#      eliminating mid-schedule LR confounding from our 2D Chinchilla/MoE Scaling Law!
#
# Usage:
#   sbatch --job-name=wsd-0b17-dn  --export=ALL,SCALE=0b17,KIND=dense  scripts/run_wsd_scale.sbatch
#   sbatch --job-name=wsd-0b17-m2  --export=ALL,SCALE=0b17,KIND=moe_k2 scripts/run_wsd_scale.sbatch
#   sbatch --job-name=wsd-0b35-dn  --export=ALL,SCALE=0b35,KIND=dense  scripts/run_wsd_scale.sbatch
#   sbatch --job-name=wsd-0b35-m2  --export=ALL,SCALE=0b35,KIND=moe_k2 scripts/run_wsd_scale.sbatch
#   sbatch --job-name=wsd-0b6-dn   --export=ALL,SCALE=0b6,KIND=dense   scripts/run_wsd_scale.sbatch
#   sbatch --job-name=wsd-0b6-m2   --export=ALL,SCALE=0b6,KIND=moe_k2  scripts/run_wsd_scale.sbatch
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

SCALE="${SCALE:?set SCALE=0b17|0b35|0b6|1b2}"
KIND="${KIND:?set KIND=dense|moe_k2|moe_k3}"
RUN_TAG="${RUN_TAG:-wsd_v2}"

echo "=== WSD Multi-Branch Iso-Annealed Run: SCALE=${SCALE} KIND=${KIND} TAG=${RUN_TAG} node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
echo "Dataset release: $(cat /cfs/datasets/puro/dataset-info.json | head -c 120)"
date

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export PURO_STRIPE_SEED=42
export SEQ_LEN=4096
export GLOBAL_BATCH=512
export WARMUP_SAMPLES=40960   # 80 steps
export MIN_LR=1e-5
export PRECISION=bf16
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
export PP_SIZE=1
echo "Using NGPU=${NGPU}"

case "$SCALE" in
  0b17)
    export NUM_LAYERS=28 HIDDEN=512 FFN=1536 HEADS=8 QUERY_GROUPS=8 KV_CHANNELS=64 UNTIE_EMBED=0
    export MICRO_BATCH=8 LR=0.007 MUON_LR_MULT=3.0
    MOE_FFN=192
    TRUNK_STEPS="${TRUNK_STEPS:-6000}"
    SAVE_EVERY="${SAVE_EVERY:-1500}"
    BRANCH_LIST="${BRANCH_LIST:-1500,3000,6000}"
    ;;
  0b35)
    export NUM_LAYERS=28 HIDDEN=768 FFN=2304 HEADS=12 QUERY_GROUPS=6 KV_CHANNELS=64 UNTIE_EMBED=0
    export MICRO_BATCH=8 LR=0.006 MUON_LR_MULT=3.0
    MOE_FFN=288
    TRUNK_STEPS="${TRUNK_STEPS:-5000}"
    SAVE_EVERY="${SAVE_EVERY:-1000}"
    BRANCH_LIST="${BRANCH_LIST:-1000,3000,5000}"
    ;;
  0b6)
    export NUM_LAYERS=28 HIDDEN=1024 FFN=3072 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=64 UNTIE_EMBED=0
    export MICRO_BATCH=8 LR=0.005 MUON_LR_MULT=3.0
    MOE_FFN=384
    TRUNK_STEPS="${TRUNK_STEPS:-6000}"
    SAVE_EVERY="${SAVE_EVERY:-2000}"
    BRANCH_LIST="${BRANCH_LIST:-2000,4000,6000}"
    ;;
  1b2)
    export NUM_LAYERS=28 HIDDEN=1536 FFN=4608 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=96 UNTIE_EMBED=1
    export MICRO_BATCH=4 LR=0.005 MUON_LR_MULT=3.5
    MOE_FFN=576
    TRUNK_STEPS="${TRUNK_STEPS:-4000}"
    SAVE_EVERY="${SAVE_EVERY:-2000}"
    BRANCH_LIST="${BRANCH_LIST:-2000,4000}"
    ;;
  *)
    echo "Unknown SCALE=$SCALE" >&2; exit 2
    ;;
esac

MOE_ARGS=()
case "$KIND" in
  dense)
    export FAST_MOE=0
    export PURO_EXPERT_LR_MULT=1.0
    ;;
  moe_k2)
    export FAST_MOE=1
    export PURO_EXPERT_LR_MULT="${PURO_EXPERT_LR_MULT:-1.0}"
    MOE_ARGS=(
      --num-experts 16
      --moe-ffn-hidden-size "$MOE_FFN"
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
    export PURO_EXPERT_LR_MULT="${PURO_EXPERT_LR_MULT:-1.0}"
    MOE_ARGS=(
      --num-experts 16
      --moe-ffn-hidden-size "$MOE_FFN"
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
    echo "Unknown KIND=$KIND" >&2; exit 2
    ;;
esac

BASE_PORT=$((20000 + (SLURM_JOB_ID % 6000) * 5))
TRUNK_DIR="$HOME/projects/puro/runs/${RUN_TAG}_${SCALE}_${KIND}_trunk"

TRUNK_DONE=0
if [[ -f "$TRUNK_DIR/ckpt/latest_checkpointed_iteration.txt" ]]; then
  CUR_IT=$(cat "$TRUNK_DIR/ckpt/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
  if [[ "$CUR_IT" == "$TRUNK_STEPS" ]]; then
    TRUNK_DONE=1
    echo ">>> [STAGE 1: SKIPPED — TRUNK ALREADY AT iter ${CUR_IT}/${TRUNK_STEPS}]"
  fi
fi

if [[ "$TRUNK_DONE" == "0" ]]; then
  echo ""
  echo "=================================================================="
  echo ">>> [STAGE 1: WSD CONSTANT TRUNK] steps=${TRUNK_STEPS} save_every=${SAVE_EVERY} ngpu=${NGPU}"
  date
  echo "=================================================================="
  TRAIN_SAMPLES=$((TRUNK_STEPS * GLOBAL_BATCH)) \
  LR_DECAY_STYLE=constant \
  MIN_LR="$LR" \
  EVAL_INTERVAL=500 \
  EVAL_ITERS=16 \
  SAVE_INTERVAL="$SAVE_EVERY" \
  NO_SAVE=0 \
  PURO_MOE_BIAS_FREEZE_FRAC="" \
  MASTER_PORT="$BASE_PORT" \
  RUN_DIR="$TRUNK_DIR" \
  bash scripts/run_proxy.sh --timing-log-level 0 --seed 42 "${MOE_ARGS[@]}"
fi

if [[ "$BRANCH_LIST" == "none" || -z "$BRANCH_LIST" ]]; then
  echo ">>> [STAGE 2: SKIPPED — BRANCH_LIST=${BRANCH_LIST}]"
  echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
  echo "=== WSD TRUNK-ONLY COMPLETE: SCALE=${SCALE} KIND=${KIND} ==="
  date
  exit 0
fi

IFS=',' read -ra BSTEPS <<< "$BRANCH_LIST"
BIDX=1
for BSTEP in "${BSTEPS[@]}"; do
  DECAY_STEPS=$((BSTEP / 5))   # 20% linear cooldown branch
  if (( DECAY_STEPS < 200 )); then DECAY_STEPS=200; fi
  TOTAL_STEPS=$((BSTEP + DECAY_STEPS))
  TOTAL_SAMPLES=$((TOTAL_STEPS * GLOBAL_BATCH))
  DECAY_SAMPLES=$((DECAY_STEPS * GLOBAL_BATCH))
  BRANCH_DIR="$HOME/projects/puro/runs/${RUN_TAG}_${SCALE}_${KIND}_b${BSTEP}"
  rm -rf "$BRANCH_DIR"

  # Save ONLY the final branch checkpoint (for 8-bench eval + Phase 2 valid eval!)
  SAVE_FLAG=1
  EXTRA_SAVE=()
  if [[ "$BSTEP" == "${BSTEPS[-1]}" || "${SAVE_ALL_BRANCHES:-1}" == "1" ]]; then
    SAVE_FLAG=0
    EXTRA_SAVE=(--save "$BRANCH_DIR/ckpt" --save-interval "$TOTAL_STEPS")
  fi

  echo ""
  echo "=================================================================="
  echo ">>> [STAGE 2.${BIDX}: WSD DECAY BRANCH] trunk_step=${BSTEP} -> total=${TOTAL_STEPS} (decay=${DECAY_STEPS} steps = 20%)"
  date
  echo "=================================================================="
  TRAIN_SAMPLES="$TOTAL_SAMPLES" \
  LR_DECAY_STYLE=WSD \
  MIN_LR=1e-5 \
  EVAL_INTERVAL="$DECAY_STEPS" \
  EVAL_ITERS=32 \
  NO_SAVE=1 \
  PURO_MOE_BIAS_FREEZE_FRAC=0.95 \
  MASTER_PORT=$((BASE_PORT + BIDX)) \
  RUN_DIR="$BRANCH_DIR" \
  bash scripts/run_proxy.sh \
    --timing-log-level 0 \
    --seed 42 \
    --load "$TRUNK_DIR/ckpt" \
    --ckpt-step "$BSTEP" \
    --lr-wsd-decay-samples "$DECAY_SAMPLES" \
    --lr-wsd-decay-style linear \
    --override-opt-param-scheduler \
    "${EXTRA_SAVE[@]}" \
    "${MOE_ARGS[@]}"

  BIDX=$((BIDX + 1))
done

echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
echo "=== WSD COMPLETE: SCALE=${SCALE} KIND=${KIND} ==="
date
