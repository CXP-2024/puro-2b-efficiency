#!/usr/bin/env bash
#SBATCH --job-name=puro-v3c-2b-abl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=03:30:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# True Puro-2B Causal Disentanglement Ablation (1,000 steps each, identical 5,000-step LR schedule):
#   A1: 2B Dense FP8 with MUON_LR_MULT=3.5  (checks whether 38864 beats even LR-tuned 2B Dense at GBS=512!)
#   A2: 2B MoE k=2 Bugfix-Only (MUON_LR_MULT=10.0, PURO_EXPERT_LR_MULT=1.0)
#       (isolates Bug #1 [per-expert Hyperball + separate SwiGLU] from Fix #2 [1/sqrt(E/k) expert LR])
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

echo "=== V3c True Puro-2B Causal Ablation  node=$(hostname)  job=${SLURM_JOB_ID} ==="
date

BASE_PORT=$((29850 + (SLURM_JOB_ID % 100)))

echo ""
echo "=================================================================="
echo ">>> ABLATION A1: 2B Dense FP8 @ MUON_LR_MULT=3.5 (1,000 iters)"
date
echo "=================================================================="
rm -rf "$HOME/projects/puro/runs/v3c_2b_dense_m35"
TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1 \
VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1 \
STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42 \
NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1 SEQ_LEN=4096 \
MICRO_BATCH=4 GLOBAL_BATCH=512 TRAIN_SAMPLES=2560000 WARMUP_SAMPLES=40960 \
LR=0.005 MIN_LR=1e-5 LR_DECAY_STYLE=linear \
MUON_LR_MULT=3.5 PURO_EXPERT_LR_MULT=1.0 \
PRECISION=fp8 FAST_MOE=0 \
EVAL_INTERVAL=250 EVAL_ITERS=16 NO_SAVE=1 NGPU=8 PP_SIZE=1 \
MASTER_PORT=$((BASE_PORT + 0)) \
RUN_DIR="$HOME/projects/puro/runs/v3c_2b_dense_m35" \
bash scripts/run_proxy.sh \
  --timing-log-level 0 \
  --seed 42 \
  --exit-interval 1000

echo ""
echo "=================================================================="
echo ">>> ABLATION A2: 2B MoE k=2 Bugfix-Only (MUON_LR_MULT=10.0, EXPT=1.0, 1,000 iters)"
date
echo "=================================================================="
rm -rf "$HOME/projects/puro/runs/v3c_2b_moe_bugfix_only"
TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1 \
VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1 \
STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42 \
NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1 SEQ_LEN=4096 \
MICRO_BATCH=4 GLOBAL_BATCH=512 TRAIN_SAMPLES=2560000 WARMUP_SAMPLES=40960 \
LR=0.005 MIN_LR=1e-5 LR_DECAY_STYLE=linear \
MUON_LR_MULT=10.0 PURO_EXPERT_LR_MULT=1.0 \
PRECISION=fp8 FAST_MOE=1 PURO_MOE_BIAS_FREEZE_FRAC=0.90 \
EVAL_INTERVAL=250 EVAL_ITERS=16 NO_SAVE=1 NGPU=8 PP_SIZE=1 \
MASTER_PORT=$((BASE_PORT + 1)) \
RUN_DIR="$HOME/projects/puro/runs/v3c_2b_moe_bugfix_only" \
bash scripts/run_proxy.sh \
  --timing-log-level 0 \
  --seed 42 \
  --exit-interval 1000 \
  --num-experts 16 \
  --moe-ffn-hidden-size 768 \
  --moe-router-topk 2 \
  --moe-grouped-gemm \
  --moe-token-dispatcher-type alltoall \
  --moe-router-load-balancing-type aux_loss \
  --moe-aux-loss-coeff 1e-4 \
  --moe-router-score-function sigmoid \
  --moe-router-enable-expert-bias \
  --moe-router-bias-update-rate 0.002 \
  --moe-router-dtype fp32

echo "=== V3c CAUSAL ABLATION COMPLETE ==="
date
