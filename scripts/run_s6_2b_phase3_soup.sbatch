#!/usr/bin/env bash
#SBATCH --job-name=s6-2b-p3-soup
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #6 Track B1: True Puro-2B Phase-3 Constant-LR (210 steps @ 2e-5) + 6-Ckpt Frozen-Router MoE Soup!
# Starts from Sprint #5 champion s5_2b_p2_tail_55/ckpt/iter_0006650 (Official Avg15 = 35.64%, +0.36 pp vs Dense 100%).
# Runs 210 steps (~17 min on 8xH100) on top-15% Phase-2 tail (D8.5->D10), saving 6 checkpoints (6685..6860).
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

P2_CKPT="${P2_CKPT:-$HOME/projects/puro/runs/s5_2b_p2_tail_55/ckpt}"
P2_STEP="${P2_STEP:-6650}"
P3_STEPS="${P3_STEPS:-210}"
SAVE_INT="${SAVE_INT:-35}"
P3_LR="${P3_LR:-2e-5}"
ORDER_NPY="${ORDER_NPY:-$HOME/projects/puro/results/s6_phase2_domain/p3_top15_210.npy}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"

TARGET_ITER=$((P2_STEP + P3_STEPS))
export RUN_DIR="${RUN_DIR:-$HOME/projects/puro/runs/s6_2b_p3_tail55_cma}"
mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

echo "=== Sprint6 True-2B Phase-3 CMA P2_STEP=${P2_STEP} -> TARGET=${TARGET_ITER} LR=${P3_LR} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
date

test -f "$ORDER_NPY" || { echo "Missing $ORDER_NPY!" >&2; exit 2; }
test -d "$P2_CKPT/iter_$(printf '%07d' "$P2_STEP")" || { echo "Missing $P2_CKPT/iter_$(printf '%07d' "$P2_STEP")!" >&2; exit 2; }

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase2
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase2
export STRIPE_SHUFFLE=0
export PURO_REGMIX_ORDER_NPY="$ORDER_NPY"
export PURO_REGMIX_LRU=32

export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 MICRO_BATCH=4 GLOBAL_BATCH=512
export TRAIN_SAMPLES=$((TARGET_ITER * 512))
export WARMUP_SAMPLES=0
export LR="$P3_LR" MIN_LR="$P3_LR" LR_DECAY_STYLE="constant"
export MUON_LR_MULT="3.5"
export PURO_EXPERT_LR_MULT="1.0"
export PRECISION=fp8
export PP_SIZE=1
export FAST_MOE=1
export PURO_TE_FP8_LM_HEAD=0
export PURO_MOE_TOPK_SCALE="2.5"
# Freeze router expert bias throughout Phase-3 CMA for zero routing drift across the 6 soup checkpoints!
export PURO_MOE_BIAS_FREEZE_FRAC="0.0"
export EVAL_INTERVAL=70 EVAL_ITERS=16 NO_SAVE=1
export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --num-workers 2
  --save "$RUN_DIR/ckpt"
  --save-interval "$SAVE_INT"
  --lr-decay-samples $((P3_STEPS * 512))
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
  --load "$P2_CKPT"
  --ckpt-step "$P2_STEP"
  --override-opt-param-scheduler
  --reset-opt-param-scheduler-progress
  --reset-train-dataloader-progress
  --no-load-rng
)

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
echo "=== Phase-3 CMA Complete! Saved checkpoints: ==="
ls -d "$RUN_DIR/ckpt"/iter_*
date
