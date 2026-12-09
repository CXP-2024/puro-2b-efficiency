#!/usr/bin/env bash
#SBATCH --job-name=s7-0b6-innov
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #7 Controlled 0.6B (28L/1024H, 1,500 steps = 3.15B tok, RegMix-Puro15, FP8) Innovation Knockout!
# Exact apples-to-apples against Sprint #6 base_k3 (28.28%), shared_k2 (28.98%), mtp1 (29.13%):
#   EXP=sub_mtp25_mix  : base_k3 + 25% Loss-Guided Mix-MTP-1 (12.5% Hard + 12.5% Rand)
#   EXP=sub_mtp25_rand : base_k3 + 25% Uniform Random MTP-1 (causal ablation vs mix!)
#   EXP=coarse_sh8k1   : 1 Shared(384) + 8 Routed(768) k=1 (5090-friendly coarse routing, exact same 37.5% active MLP!)
#   EXP=puronext_pp    : Ultimate Puro-Next++ = Shared+k2 + Engram + Fused Triton 1/sqrt(D) Block AttnRes + 25% Mix-MTP-1!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?Must set EXP=sub_mtp25_mix|sub_mtp25_rand|coarse_sh8k1|puronext_pp}"
TRAIN_STEPS="${TRAIN_STEPS:-1500}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
export RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/s7_0b6_${TRAIN_STEPS}_${EXP}}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

exec 9>"$RUN_DIR/.train.lock"
if ! flock -n 9; then
  echo "Another job already holds $RUN_DIR/.train.lock — exiting cleanly!"
  exit 0
fi

echo "=== Sprint7 0.6B Innovation EXP=${EXP} STEPS=${TRAIN_STEPS} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
date

if [ -f "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" ]; then
  CUR_IT=$(cat "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
  echo "Found existing ckpt at iteration ${CUR_IT}"
  if [ "${CUR_IT:-0}" -ge "$TRAIN_STEPS" ] 2>/dev/null; then
    echo "Already finished >= ${TRAIN_STEPS} steps! Exiting cleanly."
    exit 0
  fi
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
export PURO_REGMIX_ORDER_NPY="$HOME/projects/puro/results/v1_regmix_index/v1_phase1_regmix_puro15_order.npy"
export PURO_REGMIX_LRU=96

export NUM_LAYERS=28 HIDDEN=1024 FFN=3072 HEADS=16 QUERY_GROUPS=4 KV_CHANNELS=64 UNTIE_EMBED=1
export SEQ_LEN=4096 MICRO_BATCH="${MICRO_BATCH:-8}" GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TRAIN_STEPS * 512))
export WARMUP_SAMPLES="${WARMUP_SAMPLES:-25600}"
export LR=0.005 MIN_LR=1e-5 LR_DECAY_STYLE="linear"
export MUON_LR_MULT=3.5 PURO_EXPERT_LR_MULT=1.0
export PRECISION=fp8 PP_SIZE=1 FAST_MOE=1 PURO_TE_FP8_LM_HEAD=0
export PURO_MOE_BIAS_FREEZE_FRAC="0.90"
export EVAL_INTERVAL=250 EVAL_ITERS=16 SAVE_INTERVAL="${SAVE_INTERVAL:-1500}" NO_SAVE=0
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

export PURO_BLOCK_ATTNRES=0 PURO_ATTNRES_SQRT_SCALE=1 PURO_ATTNRES_TRITON=1 PURO_ATTNRES_BLOCKS=8
export PURO_ENGRAM=0 PURO_ENGRAM_LAYERS="2,14" PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64
export PURO_NVFP4_SIM=0
export PURO_MTP_SUBSAMPLE="1.0" PURO_MTP_SUBSAMPLE_MODE="mix"

BASE_MOE_ARGS=(
  --timing-log-level 0 --seed 42 --num-workers 2
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)

EXTRA_ARGS=("${BASE_MOE_ARGS[@]}")
if [ -n "${EXIT_MINS:-}" ]; then
  EXTRA_ARGS+=(--exit-duration-in-mins "$EXIT_MINS")
fi

case "$EXP" in
  sub_mtp25_mix)
    export PURO_MOE_TOPK_SCALE="2.5"
    export PURO_MTP_SUBSAMPLE="0.25" PURO_MTP_SUBSAMPLE_MODE="mix"
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1)
    ;;
  sub_mtp25_rand)
    export PURO_MOE_TOPK_SCALE="2.5"
    export PURO_MTP_SUBSAMPLE="0.25" PURO_MTP_SUBSAMPLE_MODE="random"
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1)
    ;;
  coarse_sh8k1)
    export PURO_MOE_TOPK_SCALE="2.0"
    EXTRA_ARGS+=(--num-experts 8 --moe-ffn-hidden-size 768 --moe-router-topk 1 --moe-shared-expert-intermediate-size 384)
    ;;
  puronext_pp)
    export PURO_MOE_TOPK_SCALE="2.0"
    export PURO_ENGRAM=1 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_TRITON=1
    export PURO_MTP_SUBSAMPLE="0.25" PURO_MTP_SUBSAMPLE_MODE="mix"
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1)
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2; exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
date
