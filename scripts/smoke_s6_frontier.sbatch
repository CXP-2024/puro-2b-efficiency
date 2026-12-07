#!/usr/bin/env bash
#SBATCH --job-name=s6-smoke-all
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:25:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Fast 2-GPU Megatron-Core End-to-End Smoke Test for Sprint #6 Frontier Features:
#   base_k3, shared_k2, attnres, engram, mtp1, nvfp4_full
# Verifies: forward + backward + MuonH step + 0 NaN + step-time + torch_dist checkpoint save!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

CASES="${CASES:-base_k3 shared_k2 attnres engram mtp1 nvfp4_full}"
for EXP in $CASES; do
  echo "=================================================================="
  echo ">>> SMOKE TEST: $EXP (6 steps, 0.6B FP8, 2xH100)"
  echo "=================================================================="
  export EXP="$EXP" TRAIN_STEPS=6 WARMUP_SAMPLES=1024 SAVE_INTERVAL="${SAVE_INTERVAL:-6}" EVAL_INTERVAL=100 NGPU=2 MICRO_BATCH="${MICRO_BATCH:-4}"
  export RUN_DIR="$HOME/projects/puro/runs/s6_smoke_${SLURM_JOB_ID}/${EXP}"
  if bash scripts/run_s6_0b6_frontier.sbatch; then
    echo "  [PASS] $EXP"
  else
    echo "  [FAIL] $EXP"
  fi
done
rm -rf "$HOME/projects/puro/runs/s6_smoke_${SLURM_JOB_ID}"
echo "=== ALL SPRINT #6 SMOKE TESTS FINISHED ==="
date
