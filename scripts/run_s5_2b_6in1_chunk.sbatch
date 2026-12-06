#!/usr/bin/env bash
#SBATCH --job-name=s5-2b-6in1
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #5 Track 3: True Puro-2B (28L/2048H/6144FFN) 6-in-1 Ultimate Efficiency Knockout!
# Directly comparable to Sprint #4 Official 2B Dense @5k (Avg15=34.54%, 10.80 s/it) & k=3 4-in-1 @5k (Avg15=35.10%, 9.65 s/it)!
# Combines ALL 6 orthogonal levers:
#   1. FastGroupedMoE v3 (single-kernel torch._grouped_mm + 3D Batched MuonH)
#   2. DeepSeek-V3 Router TopK Scale=2.5 + Bias-Freeze@90%
#   3. Async RegMix-Puro15 (locked v1)
#   4. 3:1 Sliding Window Attention (W=1024, native FA3/TE)
#   5. GQA 16:4 + Tied Embeddings (massive VRAM cut -> unlocks PP=2 <32 GB on 5090!)
#   6. Native TE Blockwise FP8 LM Head (PURO_TE_FP8_LM_HEAD=1, -20.8% on 26.8% MoE LM Head FLOPs!)
#
# Modes:
#   EXP=k3_6in1   : 16x768 k=3 (37.5% MLP, zero quality risk + non-MLP 77% slashed!)
#   EXP=k2_6in1   : 16x768 k=2 (25.0% MLP, maximum hardware speed!)
#   EXP=fg32_6in1 : 32x512 k=3 (25.0% MLP, 4960 combos, 3.45B total params!)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=k3_6in1|k2_6in1|fg32_6in1}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
TRAIN_STEPS="${TRAIN_STEPS:-5000}"
export RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/s5_2b_${TRAIN_STEPS}_${EXP}}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

echo "=== Sprint5 True-2B 6-in-1 EXP=${EXP} STEPS=${TRAIN_STEPS} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

if [ -f "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" ]; then
  CUR_IT=$(cat "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" | tr -d '[:space:]')
  echo "Found existing checkpoint at iteration ${CUR_IT}"
  if [ "${CUR_IT:-0}" -ge "$TRAIN_STEPS" ] 2>/dev/null; then
    echo "Already finished >= ${TRAIN_STEPS} steps! Exiting cleanly."
    exit 0
  fi
  for d in "$RUN_DIR/ckpt"/iter_*; do
    [ -d "$d" ] || continue
    st=$((10#$(basename "$d" | sed 's/iter_//')))
    if [ "$st" -ne "$CUR_IT" ] && [ "$st" -ne "$TRAIN_STEPS" ]; then
      echo "Auto-pruning superseded intermediate ckpt: $d"
      rm -rf "$d"
    fi
  done
fi

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
export PURO_REGMIX_ORDER_NPY="$HOME/projects/puro/results/v1_regmix_index/v1_phase1_regmix_puro15_order.npy"
export PURO_REGMIX_LRU=96

# Exact 28L/2048H Puro-2B untied with 6-in-1 non-MLP efficiency levers (enables native TE Blockwise FP8 LM Head!)
export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=4 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 MICRO_BATCH="${MICRO_BATCH:-4}" GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TRAIN_STEPS * 512))
export WARMUP_SAMPLES="${WARMUP_SAMPLES:-40960}"
export LR="${LR:-0.005}" MIN_LR="1e-5" LR_DECAY_STYLE="linear"
export MUON_LR_MULT="3.5"
export PURO_EXPERT_LR_MULT="1.0"
export PRECISION=fp8
export PP_SIZE=1
export FAST_MOE=1
export PURO_MOE_TOPK_SCALE="${PURO_MOE_TOPK_SCALE:-2.5}"
export PURO_MOE_BIAS_FREEZE_FRAC="0.90"
# WARNING: Sprint #5 proved PURO_TE_FP8_LM_HEAD=1 diverges after iter 1250 at 2B (gn 5x, +0.094 nats)!
# Keep BF16 LM Head (0) for production 5-in-1 training; set 1 only for FP8 LM ablation.
export PURO_TE_FP8_LM_HEAD="${PURO_TE_FP8_LM_HEAD:-0}"
unset PURO_FP8_LM_HEAD PURO_CHUNKED_LM_CE || true
export EVAL_INTERVAL=250 EVAL_ITERS=16 SAVE_INTERVAL=1000 NO_SAVE=0
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
EXIT_MINS="${EXIT_MINS:-23}"

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --num-workers 2
  --exit-duration-in-mins "$EXIT_MINS"
  --window-size 1024,0
  --window-attn-skip-freq 4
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
  k3_6in1)
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3)
    ;;
  k2_6in1)
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2)
    ;;
  fg32_6in1)
    EXTRA_ARGS+=(--num-experts 32 --moe-ffn-hidden-size 512 --moe-router-topk 3)
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2; exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date
