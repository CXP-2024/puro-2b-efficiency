#!/usr/bin/env bash
#SBATCH --job-name=s6-0b17-nvfp4
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #6 Track C: Blackwell NVFP4 Quality Gate (0.17B 28L/512H 16x192 k=3, 800 steps = 1.68B tok)
# Head-to-head controlled comparison on RegMix-Puro15:
#   EXP=fp8         : Hopper FP8 BlockScaling control (baseline)
#   EXP=nvfp4_full  : 100% Quartet-II Blackwell NVFP4 (Block-16 E2M1 + E4M3 micro-scales + Hadamard-16 + Backward SR)
#   EXP=nvfp4_hyb80 : Hybrid 80% NVFP4 -> 20% FP8 precision recovery during final anneal!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=fp8|nvfp4_full|nvfp4_hyb80}"
TRAIN_STEPS="${TRAIN_STEPS:-800}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
export RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/s6_0b17_${TRAIN_STEPS}_${EXP}}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

echo "=== Sprint6 0.17B NVFP4 Gate EXP=${EXP} STEPS=${TRAIN_STEPS} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
date

if [ -f "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" ]; then
  CUR_IT=$(cat "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
  echo "Found existing checkpoint at iter ${CUR_IT}"
  if [ "${CUR_IT:-0}" -ge "$TRAIN_STEPS" ] 2>/dev/null; then
    echo "Already reached ${TRAIN_STEPS}! Exiting cleanly."
    exit 0
  fi
  for d in "$RUN_DIR/ckpt"/iter_*; do
    [ -d "$d" ] || continue
    st=$((10#$(basename "$d" | sed 's/iter_//')))
    if [ "$st" -ne "$CUR_IT" ] && [ "$st" -ne "$TRAIN_STEPS" ] && [ "$st" -ne "${KEEP_STEP:-0}" ]; then
      rm -rf "$d"
    fi
  done
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
export PURO_REGMIX_ORDER_NPY="$HOME/projects/puro/results/v1_regmix_index/v1_phase1_regmix_puro15_order.npy"
export PURO_REGMIX_LRU=96

export NUM_LAYERS=28 HIDDEN=512 FFN=1536 HEADS=8 QUERY_GROUPS=8 KV_CHANNELS=64 UNTIE_EMBED=0
export SEQ_LEN=4096 MICRO_BATCH="${MICRO_BATCH:-8}" GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TRAIN_STEPS * 512))
export WARMUP_SAMPLES="${WARMUP_SAMPLES:-15360}"
export LR="0.008" MIN_LR="1e-5" LR_DECAY_STYLE="linear"
export MUON_LR_MULT="3.5" PURO_EXPERT_LR_MULT="1.0"
export PRECISION=fp8 PP_SIZE=1 FAST_MOE=1
export PURO_TE_FP8_LM_HEAD=0
export PURO_MOE_TOPK_SCALE="2.5"
export PURO_MOE_BIAS_FREEZE_FRAC="0.90"
export EVAL_INTERVAL="${EVAL_INTERVAL:-200}" EVAL_ITERS=16 SAVE_INTERVAL="${SAVE_INTERVAL:-800}" NO_SAVE=0
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

export PURO_BLOCK_ATTNRES=0 PURO_ENGRAM=0 PURO_NVFP4_SIM=0
unset PURO_NVFP4_STOP_FRAC || true

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --num-workers 2
  --num-experts 16
  --moe-ffn-hidden-size 192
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

case "$EXP" in
  fp8)
    ;;
  nvfp4_full)
    export PURO_NVFP4_SIM=1 PURO_NVFP4_HADAMARD=1
    ;;
  nvfp4_hyb80)
    export PURO_NVFP4_SIM=1 PURO_NVFP4_HADAMARD=1 PURO_NVFP4_STOP_FRAC="0.80"
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2; exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
date
