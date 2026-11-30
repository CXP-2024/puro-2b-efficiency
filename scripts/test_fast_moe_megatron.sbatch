#!/usr/bin/env bash
#SBATCH --job-name=puro-fmoe-verify
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# 1xH100 Verification: compare PURO_FAST_MOE=1 (single-kernel grouped_mm + batched 3D MuonH)
# against stock PURO_FAST_MOE=0 (TEGroupedMLP) on identical 8L/512H MoE (16x192, k=2),
# verifying loss convergence, load_balancing_loss, checkpoint save, and per-expert MuonH routing.
set -uo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

DATA=~/storage/puro/packed/fwedu_smoke
export TRAIN_DATA_PATH=$DATA/train
export VALID_DATA_PATH=$DATA/valid

export NUM_LAYERS=8
export HIDDEN=512
export FFN=1536
export HEADS=8
export QUERY_GROUPS=4
export SEQ_LEN=4096
export MICRO_BATCH=2
export GLOBAL_BATCH=8
export TRAIN_SAMPLES=240    # 30 steps
export WARMUP_SAMPLES=80
export EVAL_INTERVAL=15
export SAVE_INTERVAL=30
export NGPU=1

MOE_ARGS=(
  --num-experts 16
  --moe-ffn-hidden-size 192
  --moe-router-topk 2
  --moe-grouped-gemm
  --moe-token-dispatcher-type alltoall
  --moe-permute-fusion
  --moe-router-load-balancing-type aux_loss
  --moe-aux-loss-coeff 0.01
  --moe-router-dtype fp32
  --timing-log-level 2
)

echo "=== VERIFY 1: Stock TEGroupedMLP (FAST_MOE=0) ==="
FAST_MOE=0 NO_SAVE=1 MASTER_PORT=29561 \
  RUN_DIR=~/projects/puro/runs/fmoe-verify-${SLURM_JOB_ID}/stock \
  bash scripts/run_proxy.sh "${MOE_ARGS[@]}"
echo "=== stock exit_code=$? ==="

echo ""
echo "=== VERIFY 2: FastGroupedMoE + Batched 3D MuonH (FAST_MOE=1, with ckpt save!) ==="
FAST_MOE=1 NO_SAVE=0 MASTER_PORT=29562 \
  RUN_DIR=~/projects/puro/runs/fmoe-verify-${SLURM_JOB_ID}/fast \
  bash scripts/run_proxy.sh "${MOE_ARGS[@]}"
RC_FAST=$?
echo "=== fast exit_code=${RC_FAST} ==="

echo ""
echo "=== VERIFY 3: FastGroupedMoE + FP8 Attention (FAST_MOE=1, PRECISION=fp8) ==="
FAST_MOE=1 PRECISION=fp8 NO_SAVE=1 MASTER_PORT=29563 \
  RUN_DIR=~/projects/puro/runs/fmoe-verify-${SLURM_JOB_ID}/fast_fp8 \
  bash scripts/run_proxy.sh "${MOE_ARGS[@]}"
echo "=== fast_fp8 exit_code=$? ==="

# Clean up test checkpoint after verifying it saved cleanly
ls -la ~/projects/puro/runs/fmoe-verify-${SLURM_JOB_ID}/fast/ckpt/ || true
rm -rf ~/projects/puro/runs/fmoe-verify-${SLURM_JOB_ID}/fast/ckpt
echo "=== VERIFY DONE ==="
