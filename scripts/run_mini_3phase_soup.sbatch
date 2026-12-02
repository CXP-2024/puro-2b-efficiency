#!/usr/bin/env bash
#SBATCH --job-name=puro-3phase-soup
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=05:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Mini End-to-End Official Puro-2B 3-Phase Curriculum + True Phase-3 Constant-LR 6-Ckpt Soup Verification!
# Mirrors examples/puro/run_puro_2b.sh on 0.6B (28L/1024H/3072FFN, 16x384 k=2 ALF):
#   Phase 1 (power-0.5):       2,500 steps (5.24B tok) on /cfs/datasets/puro/train/phase1
#                              LR: 0.005 -> power(-0.5) -> ~0.00140 at iter 2,500
#   Phase 2 (phase2-linear):   2,500 steps (5.24B tok) on /cfs/datasets/puro/train/phase2
#                              LR: 0.00140 -> linear -> 1e-5 (with Bias-Freeze at 90%), saves iter 4,800 & 5,000
#   Phase 3 (const-tail soup): Resumes iter 4,800 (LR~1.2e-4) for 600 steps @ constant LR=5e-5
#                              saving 6 checkpoints (4900, 5000, 5100, 5200, 5300, 5400) for true 6-ckpt soup!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

KIND="${KIND:-moe_k2}"
echo "=== Mini 3-Phase Official Puro Curriculum + Phase-3 6-Ckpt Soup (${KIND})  node=$(hostname)  job=${SLURM_JOB_ID} ==="
echo "Dataset release: $(cat /cfs/datasets/puro/dataset-info.json | head -c 120)"
date

export NUM_LAYERS=28 HIDDEN=1024 FFN=3072 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=64 UNTIE_EMBED=0
export SEQ_LEN=4096 MICRO_BATCH=8 GLOBAL_BATCH=512
export PRECISION=bf16 MUON_LR_MULT=3.0 NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}" PP_SIZE=1
echo "Using NGPU=${NGPU}"
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42

MOE_ARGS=()
if [[ "$KIND" == "moe_k2" ]]; then
  export FAST_MOE=1
  MOE_ARGS=(
    --num-experts 16
    --moe-ffn-hidden-size 384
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
else
  export FAST_MOE=0
fi

BASE_PORT=$((22000 + (SLURM_JOB_ID % 6000) * 4))
P1_DIR="$HOME/projects/puro/runs/mini3p_${KIND}_p1"
P2_DIR="$HOME/projects/puro/runs/mini3p_${KIND}_p2"
P3_DIR="$HOME/projects/puro/runs/mini3p_${KIND}_p3"

echo ""
echo "=================================================================="
echo ">>> [PHASE 1: POWER-0.5 DECAY ON phase1] 2,500 steps (5.24B tok)"
date
echo "=================================================================="
TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1 \
VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1 \
TRAIN_SAMPLES=1280000 \
WARMUP_SAMPLES=51200 \
LR=0.005 MIN_LR=0.0005 LR_DECAY_STYLE=power \
EVAL_INTERVAL=500 EVAL_ITERS=16 SAVE_INTERVAL=2500 NO_SAVE=0 \
PURO_MOE_BIAS_FREEZE_FRAC="" \
MASTER_PORT=$((BASE_PORT + 0)) \
RUN_DIR="$P1_DIR" \
bash scripts/run_proxy.sh --timing-log-level 0 --seed 42 "${MOE_ARGS[@]}"

echo ""
echo "=================================================================="
echo ">>> [PHASE 2: TRANSITION TO phase2 + LINEAR DECAY] 2,500 -> 5,000 steps (5.24B tok)"
date
echo "=================================================================="
rm -rf "$P2_DIR"
mkdir -p "$P2_DIR/ckpt" "$P2_DIR/tb" "$P2_DIR/data_cache"
TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase2 \
VALID_DATA_PATH=/cfs/datasets/puro/valid/phase2 \
TRAIN_SAMPLES=2560000 \
WARMUP_SAMPLES=0 \
LR=0.00140 MIN_LR=1e-5 LR_DECAY_STYLE=linear \
EVAL_INTERVAL=250 EVAL_ITERS=16 NO_SAVE=1 \
PURO_MOE_BIAS_FREEZE_FRAC=0.90 \
MASTER_PORT=$((BASE_PORT + 1)) \
RUN_DIR="$P2_DIR" \
bash scripts/run_proxy.sh \
  --timing-log-level 0 \
  --seed 42 \
  --load "$P1_DIR/ckpt" \
  --ckpt-step 2500 \
  --save "$P2_DIR/ckpt" \
  --save-interval 600 \
  --lr-decay-samples 1280000 \
  --override-opt-param-scheduler \
  --reset-opt-param-scheduler-progress \
  --reset-train-dataloader-progress \
  --no-load-rng \
  "${MOE_ARGS[@]}"

echo ""
echo "=================================================================="
echo ">>> [PHASE 3: CONSTANT LOW-LR TAIL (5e-5) FOR 6-CKPT SOUP] 4,800 -> 5,400 steps"
date
echo "=================================================================="
rm -rf "$P3_DIR"
mkdir -p "$P3_DIR/ckpt" "$P3_DIR/tb" "$P3_DIR/data_cache"
TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase2 \
VALID_DATA_PATH=/cfs/datasets/puro/valid/phase2 \
TRAIN_SAMPLES=2764800 \
WARMUP_SAMPLES=0 \
LR=5e-5 MIN_LR=5e-5 LR_DECAY_STYLE=constant \
EVAL_INTERVAL=100 EVAL_ITERS=16 NO_SAVE=1 \
PURO_MOE_BIAS_FREEZE_FRAC=0.50 \
MASTER_PORT=$((BASE_PORT + 2)) \
RUN_DIR="$P3_DIR" \
bash scripts/run_proxy.sh \
  --timing-log-level 0 \
  --seed 42 \
  --load "$P2_DIR/ckpt" \
  --ckpt-step 4800 \
  --save "$P3_DIR/ckpt" \
  --save-interval 100 \
  --override-opt-param-scheduler \
  --no-load-rng \
  "${MOE_ARGS[@]}"

echo "=== MINI 3-PHASE + PHASE-3 6-CKPT SOUP TRAINING COMPLETE ==="
date
