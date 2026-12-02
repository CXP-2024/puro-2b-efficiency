#!/usr/bin/env bash
#SBATCH --job-name=regmix-nem10
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #2 Track E2-Nemotron: 10-Domain RegMix on FULL puro-combined-20261201 Phase 1 (458.9B tok)
#   Stage 1: 32 proxy runs x 150M tokens (16 per H100 in parallel, ~2h40m)
#   Stage 2: 10-domain log-linear Ridge RegMix + LOOCV + simplex optimization
#   Stage 3: 3x 450M-token head-to-head verification (Natural Combined vs RegMix-Bal vs RegMix-Puro15)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

OUT_DIR="${OUT_DIR:-results/regmix_nemotron10}"
TOKENS_SWEEP="${TOKENS_SWEEP:-150000000}"
TOKENS_VERIFY="${TOKENS_VERIFY:-450000000}"

echo "=== 10-Domain Nemotron-Inclusive RegMix on $(hostname), job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

CUDA_VISIBLE_DEVICES=0 python3 scripts/regmix_nemotron_phase1.py \
  --mode sweep --out-dir "$OUT_DIR" --num-mixtures 32 --tokens-per-run "$TOKENS_SWEEP" \
  --worker-id 0 --num-workers 2 &
PID0=$!
CUDA_VISIBLE_DEVICES=1 python3 scripts/regmix_nemotron_phase1.py \
  --mode sweep --out-dir "$OUT_DIR" --num-mixtures 32 --tokens-per-run "$TOKENS_SWEEP" \
  --worker-id 1 --num-workers 2 &
PID1=$!
wait "$PID0" "$PID1"

echo "=== Stage 2: 10-Domain RegMix Regression Fit & Simplex Optimization ==="
python3 scripts/regmix_nemotron_phase1.py --mode analyze --out-dir "$OUT_DIR"

echo "=== Stage 3: 3x 450M-Token Head-to-Head Verification ==="
CUDA_VISIBLE_DEVICES=0 python3 scripts/regmix_nemotron_phase1.py \
  --mode verify --out-dir "$OUT_DIR" --verify-tokens "$TOKENS_VERIFY" \
  --worker-id 0 --num-workers 2 &
PID2=$!
CUDA_VISIBLE_DEVICES=1 python3 scripts/regmix_nemotron_phase1.py \
  --mode verify --out-dir "$OUT_DIR" --verify-tokens "$TOKENS_VERIFY" \
  --worker-id 1 --num-workers 2 &
PID3=$!
wait "$PID2" "$PID3"

echo "Dataset sha256 AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
echo "=== 10-DOMAIN NEMOTRON REGMIX COMPLETE ==="
date
