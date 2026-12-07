#!/usr/bin/env bash
#SBATCH --job-name=s6-0b6-front
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #6 Track A + C: 0.6B FP8 (28L/1024H, 1,500 steps = 3.15B tok, RegMix-Puro15)
# Clean, zero-confound 7-way frontier ablation covering ALL of Prof. Kaifeng Lyu's Topic 1 axes:
#   EXP=base_k3       : 16x384 k=3 (37.5% MLP, Sprint #4 champion topology baseline)
#   EXP=shared_k2     : 1 Shared Dense (384) + 16 Routed (384, k=2) (exact same 37.5% MLP, faster!)
#   EXP=attnres       : 16x384 k=3 + Block Attention Residuals (8 blocks, Kimi 2026)
#   EXP=engram        : 16x384 k=3 + Compact GPU Engram (L2, L14, 64K x 4 x 64)
#   EXP=mtp1          : 16x384 k=3 + Native Megatron MTP-1 (D=1, loss_scale=0.1)
#   EXP=nvfp4_full    : 16x384 k=3 + Exact Quartet-II NVFP4 Sim (Block-16 E2M1 + Hadamard + Backward SR)
#   EXP=nvfp4_hyb80   : 16x384 k=3 + Hybrid NVFP4 (first 80%) -> FP8 precision recovery (final 20%)
#   EXP=puronext      : Combined winning combo (Shared+Routed k=2 + Block AttnRes + Compact Engram)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=base_k3|shared_k2|attnres|engram|mtp1|nvfp4_full|nvfp4_hyb80|puronext}"
TRAIN_STEPS="${TRAIN_STEPS:-1500}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
export RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/s6_0b6_${TRAIN_STEPS}_${EXP}}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

echo "=== Sprint6 0.6B Frontier EXP=${EXP} STEPS=${TRAIN_STEPS} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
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
    if [ "$st" -ne "$CUR_IT" ] && [ "$st" -ne "$TRAIN_STEPS" ]; then
      rm -rf "$d"
    fi
  done
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
export PURO_REGMIX_ORDER_NPY="$HOME/projects/puro/results/v1_regmix_index/v1_phase1_regmix_puro15_order.npy"
export PURO_REGMIX_LRU=96

export NUM_LAYERS=28 HIDDEN=1024 FFN=3072 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=64 UNTIE_EMBED=0
export SEQ_LEN=4096 MICRO_BATCH="${MICRO_BATCH:-4}" GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TRAIN_STEPS * 512))
export WARMUP_SAMPLES="${WARMUP_SAMPLES:-25600}"
export LR="0.005" MIN_LR="1e-5" LR_DECAY_STYLE="linear"
export MUON_LR_MULT="3.5" PURO_EXPERT_LR_MULT="1.0"
export PRECISION=fp8 PP_SIZE=1 FAST_MOE=1
export PURO_TE_FP8_LM_HEAD=0
export PURO_MOE_TOPK_SCALE="2.5"
export PURO_MOE_BIAS_FREEZE_FRAC="0.90"
export EVAL_INTERVAL="${EVAL_INTERVAL:-250}" EVAL_ITERS=16 SAVE_INTERVAL="${SAVE_INTERVAL:-1500}" NO_SAVE=0
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

# Reset all Sprint #6 feature flags cleanly before selecting EXP
export PURO_BLOCK_ATTNRES=0 PURO_ENGRAM=0 PURO_NVFP4_SIM=0
unset PURO_NVFP4_STOP_FRAC || true

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --num-workers 2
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
  base_k3)
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3)
    ;;
  shared_k2)
    # Exact same 37.5% active MLP (1x384 shared dense + 2x384 routed = 1152 = 3x384)
    # Scale routed experts by 2.0 (since shared expert already provides 1/3 at unit scale!)
    export PURO_MOE_TOPK_SCALE="2.0"
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384)
    ;;
  attnres)
    export PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3)
    ;;
  engram)
    export PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14" PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3)
    ;;
  mtp1)
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1)
    ;;
  nvfp4_full)
    export PURO_NVFP4_SIM=1 PURO_NVFP4_HADAMARD=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3)
    ;;
  nvfp4_hyb80)
    export PURO_NVFP4_SIM=1 PURO_NVFP4_HADAMARD=1 PURO_NVFP4_STOP_FRAC="0.80"
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3)
    ;;
  puronext)
    export PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8
    export PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14" PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64
    export PURO_MOE_TOPK_SCALE="2.0"
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384)
    ;;
  puronext_mtp1)
    export PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14" PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64
    export PURO_MOE_TOPK_SCALE="2.0"
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1)
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2; exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
date
