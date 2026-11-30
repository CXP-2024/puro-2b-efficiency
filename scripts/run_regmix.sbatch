#!/usr/bin/env bash
#SBATCH --job-name=puro-e2-regmix
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=03:30:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Full E2 RegMix pipeline on 2xH100:
#   Stage 1: 24 proxy runs x 150M tokens (12 per GPU in parallel)
#   Stage 2: RegMix scaling-law ridge regression + LOOCV + simplex optimization
#   Stage 3: 3x 450M-token head-to-head verification (Natural vs RegMix-Bal vs RegMix-Puro15)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

OUT_DIR="${OUT_DIR:-results/regmix_phase1}"
TOKENS_SWEEP="${TOKENS_SWEEP:-150000000}"
TOKENS_VERIFY="${TOKENS_VERIFY:-450000000}"

echo "=== E2 RegMix Pipeline on $(hostname), job=${SLURM_JOB_ID}, out=${OUT_DIR} ==="
echo "=== Stage 1: 24-Mixture Sweep (${TOKENS_SWEEP} tok/run, 2 parallel H100 workers) ==="
CUDA_VISIBLE_DEVICES=0 python3 scripts/regmix_phase1.py \
  --mode sweep --out-dir "$OUT_DIR" --tokens-per-run "$TOKENS_SWEEP" \
  --worker-id 0 --num-workers 2 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 python3 scripts/regmix_phase1.py \
  --mode sweep --out-dir "$OUT_DIR" --tokens-per-run "$TOKENS_SWEEP" \
  --worker-id 1 --num-workers 2 &
PID1=$!
wait "$PID0" "$PID1"

echo "=== Stage 2: RegMix Regression Fit & Simplex Optimization ==="
python3 scripts/regmix_phase1.py --mode analyze --out-dir "$OUT_DIR"

echo "=== Stage 3: Head-to-Head Verification (${TOKENS_VERIFY} tok/run, 2 parallel H100 workers) ==="
CUDA_VISIBLE_DEVICES=0 python3 scripts/regmix_phase1.py \
  --mode verify --out-dir "$OUT_DIR" --verify-tokens "$TOKENS_VERIFY" \
  --worker-id 0 --num-workers 2 &
PID2=$!
CUDA_VISIBLE_DEVICES=1 python3 scripts/regmix_phase1.py \
  --mode verify --out-dir "$OUT_DIR" --verify-tokens "$TOKENS_VERIFY" \
  --worker-id 1 --num-workers 2 &
PID3=$!
wait "$PID2" "$PID3"

echo "=== E2 REGMIX PIPELINE COMPLETE ==="
