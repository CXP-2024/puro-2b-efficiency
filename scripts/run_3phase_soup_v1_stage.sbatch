#!/usr/bin/env bash
#SBATCH --job-name=puro-3p-stage
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=01:55:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Track 4: Official 3-Phase Curriculum + True Phase-3 6-Ckpt Soup on Locked Final v1!
# Split into 3 preemption-immune <2h 4-GPU stages (each 44-92 min < 1:55:00 at 4.39 s/iter!):
#   STAGE=1 : Phase 1 (power-0.5, 0 -> 1,250 steps = 2.62B tok on train/phase1, ~92 min)
#   STAGE=2 : Phase 2 (linear 0.00141 -> 1e-5 + Bias-Freeze@90%, 1,250 -> 2,500 steps on train/phase2, saves 2300 & 2500, ~92 min)
#   STAGE=3 : Phase 3 (constant LR=5e-5, 2,300 -> 2,900 steps on train/phase2, saves 2400..2900 for 6-ckpt soup, ~44 min!)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

STAGE="${STAGE:?set STAGE=1|2|3}"
KIND="${KIND:-moe_k2}"
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
echo "=== Official 3-Phase + Soup STAGE=${STAGE} KIND=${KIND} NGPU=${NGPU} node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

export NUM_LAYERS=28 HIDDEN=1024 FFN=3072 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=64 UNTIE_EMBED=0
export SEQ_LEN=4096 MICRO_BATCH=8 GLOBAL_BATCH=512
export PRECISION=bf16 MUON_LR_MULT=3.0 PP_SIZE=1
export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
export PURO_MOE_TOPK_SCALE="${PURO_MOE_TOPK_SCALE:-}"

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

BASE_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
P1_DIR="$HOME/projects/puro/runs/v5_3phase_${KIND}_p1"
P2_DIR="$HOME/projects/puro/runs/v5_3phase_${KIND}_p2"
P3_DIR="$HOME/projects/puro/runs/v5_3phase_${KIND}_p3"

case "$STAGE" in
  1)
    echo ">>> STAGE 1: Phase 1 (power-0.5, 0 -> 1,250 steps = 2.62B tok on train/phase1)"
    TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1 \
    VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1 \
    TRAIN_SAMPLES=640000 WARMUP_SAMPLES=51200 \
    LR=0.005 MIN_LR=0.0005 LR_DECAY_STYLE=power \
    EVAL_INTERVAL=250 EVAL_ITERS=16 SAVE_INTERVAL=1250 NO_SAVE=0 \
    PURO_MOE_BIAS_FREEZE_FRAC="" \
    MASTER_PORT=$((BASE_PORT + 0)) RUN_DIR="$P1_DIR" \
    bash scripts/run_proxy.sh --timing-log-level 0 --seed 42 "${MOE_ARGS[@]}"
    ;;
  2)
    echo ">>> STAGE 2: Phase 2 (linear 0.00141 -> 1e-5 + Bias-Freeze@90%, 1,250 -> 2,500 steps on train/phase2)"
    rm -rf "$P2_DIR"
    mkdir -p "$P2_DIR/ckpt" "$P2_DIR/tb" "$P2_DIR/data_cache"
    TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase2 \
    VALID_DATA_PATH=/cfs/datasets/puro/valid/phase2 \
    TRAIN_SAMPLES=1280000 WARMUP_SAMPLES=0 \
    LR=0.00141 MIN_LR=1e-5 LR_DECAY_STYLE=linear \
    EVAL_INTERVAL=250 EVAL_ITERS=16 NO_SAVE=1 \
    PURO_MOE_BIAS_FREEZE_FRAC=0.90 \
    MASTER_PORT=$((BASE_PORT + 1)) RUN_DIR="$P2_DIR" \
    bash scripts/run_proxy.sh \
      --timing-log-level 0 --seed 42 \
      --load "$P1_DIR/ckpt" --ckpt-step 1250 \
      --save "$P2_DIR/ckpt" --save-interval 2300 \
      --lr-decay-samples 640000 \
      --override-opt-param-scheduler \
      --reset-opt-param-scheduler-progress \
      --reset-train-dataloader-progress \
      --no-load-rng \
      "${MOE_ARGS[@]}"
    ;;
  3)
    echo ">>> STAGE 3: Phase 3 (constant LR=5e-5, 2,300 -> 2,900 steps on train/phase2, saving 2400..2900)"
    rm -rf "$P3_DIR"
    mkdir -p "$P3_DIR/ckpt" "$P3_DIR/tb" "$P3_DIR/data_cache"
    TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase2 \
    VALID_DATA_PATH=/cfs/datasets/puro/valid/phase2 \
    TRAIN_SAMPLES=1484800 WARMUP_SAMPLES=0 \
    LR=5e-5 MIN_LR=5e-5 LR_DECAY_STYLE=constant \
    EVAL_INTERVAL=100 EVAL_ITERS=16 NO_SAVE=1 \
    PURO_MOE_BIAS_FREEZE_FRAC=0.50 \
    MASTER_PORT=$((BASE_PORT + 2)) RUN_DIR="$P3_DIR" \
    bash scripts/run_proxy.sh \
      --timing-log-level 0 --seed 42 \
      --load "$P2_DIR/ckpt" --ckpt-step 2300 \
      --save "$P3_DIR/ckpt" --save-interval 100 \
      --override-opt-param-scheduler \
      --no-load-rng \
      "${MOE_ARGS[@]}"
    ;;
  *)
    echo "Unknown STAGE=$STAGE" >&2; exit 2
    ;;
esac

echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date
