#!/usr/bin/env bash
#SBATCH --job-name=s5-0b17-55tpp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #5 Track 2b: 0.17B @ 5.24B tokens (55 TPP Deep Overtraining, LR->1e-5) on 1xH100 backfill!
# Tests high-TPP quality of fine-grained 32x128 k=3 (25% MLP) and 3:1 SWA-1024 + GQA 8:4 + Chunked CE.
#   EXP=base_16k2     : 16x192 k=2 + scale=2.5 + RegMix-Puro15 (Full Attn, GQA 8:8, standard CE)
#   EXP=fg_32x128_k3  : 32x128 k=3 (same 25% active MLP, 4960 combos!) + scale=2.5 + RegMix-Puro15
#   EXP=swa_gqa4_ce   : 16x192 k=2 + 3:1 SWA-1024 + GQA 8:4 + Chunked BF16 CE + scale=2.5 + RegMix-Puro15
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=base_16k2|fg_32x128_k3|swa_gqa4_ce}"
export NGPU=1
TRAIN_STEPS="${TRAIN_STEPS:-2500}"
export RUN_DIR="$HOME/projects/puro/runs/s5_0b17_55tpp_${EXP}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

echo "=== Sprint5 0.17B 55-TPP EXP=${EXP} STEPS=${TRAIN_STEPS} node=$(hostname) job=${SLURM_JOB_ID} ==="
date

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
export PURO_REGMIX_ORDER_NPY="$HOME/projects/puro/results/v1_regmix_index/v1_phase1_regmix_puro15_order.npy"
export PURO_REGMIX_LRU=96

export NUM_LAYERS=28 HIDDEN=512 FFN=1536 HEADS=8 QUERY_GROUPS=8 KV_CHANNELS=64 UNTIE_EMBED=0
export SEQ_LEN=4096 MICRO_BATCH=16 GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TRAIN_STEPS * 512))
export WARMUP_SAMPLES=$((100 * 512))
export LR=0.007 MIN_LR=1e-5 LR_DECAY_STYLE=linear MUON_LR_MULT=3.0
export PRECISION=bf16 PP_SIZE=1
export FAST_MOE=1
export PURO_MOE_TOPK_SCALE=2.5
export PURO_MOE_BIAS_FREEZE_FRAC=0.90
export EVAL_INTERVAL=250 EVAL_ITERS=16 SAVE_INTERVAL=2500 NO_SAVE=0
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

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

case "$EXP" in
  base_16k2)
    unset PURO_CHUNKED_LM_CE || true
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 192 --moe-router-topk 2)
    ;;
  fg_32x128_k3)
    unset PURO_CHUNKED_LM_CE || true
    EXTRA_ARGS+=(--num-experts 32 --moe-ffn-hidden-size 128 --moe-router-topk 3)
    ;;
  swa_gqa4_ce)
    export QUERY_GROUPS=4
    unset PURO_FP8_LM_HEAD PURO_TE_FP8_LM_HEAD PURO_CHUNKED_LM_CE || true
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 192 --moe-router-topk 2 --window-size 1024,0 --window-attn-skip-freq 4)
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2; exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
date
