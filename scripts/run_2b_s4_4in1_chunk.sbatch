#!/usr/bin/env bash
#SBATCH --job-name=s4-2b-4in1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=01:55:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #4 Grand 4-in-1 True Puro-2B Knockout on Locked Final puro-historical-v1-20261202!
#   EXP=dense_nat    : Official Puro-2B Dense + Natural Phase 1 (MUON_LR_MULT=3.5, FP8)
#   EXP=moe_k2_4in1  : FastGroupedMoE 16x768 k=2 + scale=2.5 + RegMix-Puro15 + Bias-Freeze@90%
#   EXP=moe_k3_4in1  : FastGroupedMoE 16x768 k=3 + scale=2.5 + RegMix-Puro15 + Bias-Freeze@90%
#   EXP=moe_k2_nat   : FastGroupedMoE 16x768 k=2 + scale=2.5 + Natural Phase 1 (for 2k finisher)
#   EXP=moe_k3_nat   : FastGroupedMoE 16x768 k=3 + scale=2.5 + Natural Phase 1 (for 2k finisher)
#
# Auto-resumes seamlessly across 4-GPU (gpu backfill) and 8-GPU (dev burst) chunks!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=dense_nat|moe_k2_4in1|moe_k3_4in1|moe_k2_nat|moe_k3_nat}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
TRAIN_STEPS="${TRAIN_STEPS:-5000}"
RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/s4_2b_${TRAIN_STEPS}_${EXP}}"
export RUN_DIR

echo "=== Sprint4 True-2B EXP=${EXP} STEPS=${TRAIN_STEPS} NGPU=${NGPU} TOPK_SCALE=${PURO_MOE_TOPK_SCALE:-default} node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

if [ -f "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" ]; then
  CUR_IT=$(cat "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
  echo "Found existing checkpoint at iteration ${CUR_IT}"
  if [ "${CUR_IT:-0}" -ge "$TRAIN_STEPS" ] 2>/dev/null; then
    echo "Already finished >= ${TRAIN_STEPS} steps! Exiting cleanly."
    exit 0
  fi
  # Auto-prune superseded intermediate checkpoints to stay well under CephFS disk quota
  # Keep: latest checkpoint + key milestone steps (1000, 2000, 3000, 3500, 4000, 5000)
  for d in "$RUN_DIR/ckpt"/iter_*; do
    [ -d "$d" ] || continue
    st=$((10#$(basename "$d" | sed 's/iter_//')))
    if [ "$st" -ne "$CUR_IT" ] && [ "$st" -ne 1000 ] && [ "$st" -ne 2000 ] && [ "$st" -ne 3000 ] && [ "$st" -ne 3500 ] && [ "$st" -ne 4000 ] && [ "$st" -ne 5000 ]; then
      echo "Auto-pruning superseded intermediate ckpt: $d"
      rm -rf "$d"
    fi
  done
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export PURO_STRIPE_SEED=42

# Exact Puro-2B target architecture (28L, H=2048, FFN=6144 untied, GQA 16:8)
export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 MICRO_BATCH="${MICRO_BATCH:-4}" GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TRAIN_STEPS * 512))
export WARMUP_SAMPLES="${WARMUP_SAMPLES:-40960}"
export LR="${LR:-0.005}" MIN_LR="${MIN_LR:-1e-5}" LR_DECAY_STYLE="${LR_DECAY_STYLE:-linear}"
export MUON_LR_MULT="${MUON_LR_MULT:-3.5}"
export PURO_EXPERT_LR_MULT="${PURO_EXPERT_LR_MULT:-1.0}"
export PRECISION=fp8
export PP_SIZE=1
export EVAL_INTERVAL="${EVAL_INTERVAL:-250}" EVAL_ITERS=16 SAVE_INTERVAL="${SAVE_INTERVAL:-500}" NO_SAVE=0
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
EXIT_MINS="${EXIT_MINS:-98}"

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --exit-duration-in-mins "$EXIT_MINS"
)

if [[ -n "${EXTRA_MEGATRON_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS+=(${EXTRA_MEGATRON_ARGS})
fi

case "$EXP" in
  dense_nat)
    export FAST_MOE=0
    unset PURO_REGMIX_ORDER_NPY || true
    ;;
  moe_k2_4in1|moe_k2_nat)
    export FAST_MOE=1
    export PURO_MOE_TOPK_SCALE="${PURO_MOE_TOPK_SCALE:-2.5}"
    export PURO_MOE_BIAS_FREEZE_FRAC="${PURO_MOE_BIAS_FREEZE_FRAC:-0.90}"
    if [[ "$EXP" == "moe_k2_4in1" ]]; then
      export PURO_REGMIX_ORDER_NPY="${PURO_REGMIX_ORDER_NPY:-$HOME/projects/puro/results/v1_regmix_index/v1_phase1_regmix_puro15_order.npy}"
      export PURO_REGMIX_LRU=96
      test -f "$PURO_REGMIX_ORDER_NPY" || { echo "Missing $PURO_REGMIX_ORDER_NPY!" >&2; exit 2; }
      echo "4-in-1 RegMix enabled (async prefetch num-workers=2): $PURO_REGMIX_ORDER_NPY"
      EXTRA_ARGS+=(--num-workers 2)
    else
      unset PURO_REGMIX_ORDER_NPY || true
    fi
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
  moe_k3_4in1|moe_k3_nat)
    export FAST_MOE=1
    export PURO_MOE_TOPK_SCALE="${PURO_MOE_TOPK_SCALE:-2.5}"
    export PURO_MOE_BIAS_FREEZE_FRAC="${PURO_MOE_BIAS_FREEZE_FRAC:-0.90}"
    if [[ "$EXP" == "moe_k3_4in1" ]]; then
      export PURO_REGMIX_ORDER_NPY="${PURO_REGMIX_ORDER_NPY:-$HOME/projects/puro/results/v1_regmix_index/v1_phase1_regmix_puro15_order.npy}"
      export PURO_REGMIX_LRU=96
      test -f "$PURO_REGMIX_ORDER_NPY" || { echo "Missing $PURO_REGMIX_ORDER_NPY!" >&2; exit 2; }
      echo "4-in-1 RegMix enabled (async prefetch num-workers=2): $PURO_REGMIX_ORDER_NPY"
      EXTRA_ARGS+=(--num-workers 2)
    else
      unset PURO_REGMIX_ORDER_NPY || true
    fi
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
