#!/usr/bin/env bash
#SBATCH --job-name=s5-0b6-abl
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #5 Track 2: 0.6B Half-Width Puro-2B (28L/1024H/3072FFN, 3,000 steps = 6.29B tok, LR->1e-5)
# Clean Architectural Quality Ablation on Locked v1 + RegMix-Puro15!
#   EXP=base_16k2    : 16x384 k=2 + scale=2.5 + RegMix-Puro15 (Full Attn, GQA 16:8, BF16 LM Head)
#   EXP=fg_32x256_k3 : Fine-grained 32x256 k=3 (SAME 25% active MLP, 4960 combos vs 120!)
#   EXP=nonmlp_cut   : 16x384 k=2 + 3:1 SWA-1024 + GQA 16:4 + Chunked FP8 LM Head
#   EXP=full_6in1    : 32x256 k=3 + 3:1 SWA-1024 + GQA 16:4 + Chunked FP8 LM Head (ALL levers!)
#   EXP=seq2048      : 16x384 k=2 trained at seq=2048 (mbs=16, gbs=1024 -> same 2.097M tok/step!)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=base_16k2|fg_32x256_k3|nonmlp_cut|full_6in1|seq2048}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
TRAIN_STEPS="${TRAIN_STEPS:-1500}"
export RUN_DIR="$HOME/projects/puro/runs/s5_0b6_${TRAIN_STEPS}_${EXP}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

echo "=== Sprint5 0.6B Ablation EXP=${EXP} STEPS=${TRAIN_STEPS} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
date

if [ -f "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" ]; then
  CUR_IT=$(cat "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
  echo "Found checkpoint at iter ${CUR_IT}"
  if [ "${CUR_IT:-0}" -ge "$TRAIN_STEPS" ] 2>/dev/null; then
    echo "Already finished >= ${TRAIN_STEPS}! Exiting cleanly."
    exit 0
  fi
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
export PURO_REGMIX_ORDER_NPY="$HOME/projects/puro/results/v1_regmix_index/v1_phase1_regmix_puro15_order.npy"
export PURO_REGMIX_LRU=96

export NUM_LAYERS=28 HIDDEN=1024 FFN=3072 HEADS=16 KV_CHANNELS=64 UNTIE_EMBED=0
export SEQ_LEN=4096 MICRO_BATCH=8 GLOBAL_BATCH=512
export QUERY_GROUPS=8
export LR=0.005 MIN_LR=1e-5 LR_DECAY_STYLE=linear MUON_LR_MULT=3.0
export PRECISION=fp8 PP_SIZE=1
export FAST_MOE=1
export PURO_MOE_TOPK_SCALE=2.5
export PURO_MOE_BIAS_FREEZE_FRAC=0.90
export EVAL_INTERVAL=250 EVAL_ITERS=16 SAVE_INTERVAL=1500 NO_SAVE=0
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
EXIT_MINS="${EXIT_MINS:-23}"

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --num-workers 2
  --exit-duration-in-mins "$EXIT_MINS"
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
    unset PURO_TE_FP8_LM_HEAD PURO_FP8_LM_HEAD PURO_CHUNKED_LM_CE || true
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2)
    ;;
  fg_32x256_k3)
    unset PURO_TE_FP8_LM_HEAD PURO_FP8_LM_HEAD PURO_CHUNKED_LM_CE || true
    EXTRA_ARGS+=(--num-experts 32 --moe-ffn-hidden-size 256 --moe-router-topk 3)
    ;;
  nonmlp_cut)
    export QUERY_GROUPS=4
    export PURO_TE_FP8_LM_HEAD=1
    unset PURO_FP8_LM_HEAD PURO_CHUNKED_LM_CE || true
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --window-size 1024,0 --window-attn-skip-freq 4)
    ;;
  full_6in1)
    export QUERY_GROUPS=4
    export PURO_TE_FP8_LM_HEAD=1
    unset PURO_FP8_LM_HEAD PURO_CHUNKED_LM_CE || true
    EXTRA_ARGS+=(--num-experts 32 --moe-ffn-hidden-size 256 --moe-router-topk 3 --window-size 1024,0 --window-attn-skip-freq 4)
    ;;
  seq2048)
    unset PURO_TE_FP8_LM_HEAD PURO_FP8_LM_HEAD PURO_CHUNKED_LM_CE || true
    export SEQ_LEN=2048 MICRO_BATCH=16 GLOBAL_BATCH=1024
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2)
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2; exit 2
    ;;
esac

export TRAIN_SAMPLES=$((TRAIN_STEPS * GLOBAL_BATCH))
export WARMUP_SAMPLES=$((80 * GLOBAL_BATCH))

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
date
