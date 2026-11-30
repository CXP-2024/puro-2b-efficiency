#!/usr/bin/env bash
#SBATCH --job-name=puro-v3-2b-probe
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=02:45:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Fast 2B-scale diagnostic probe isolating the exact root cause of 38643's early lag
# against 38642 (2B Dense FP8 @ MUON_LR_MULT=10.0, val@250=3.5940, val@500=3.3336):
#   P1: Bugfix only (per-expert Hyperball + separate SwiGLU gate/up on main_param), k=2, mult=10, expt_lr=1.0 (250 iters)
#   P2: Bugfix + batch-variance-matched expert LR (1/sqrt(E/k)=0.35), k=2, mult=10 (500 iters)
#   P3: Bugfix + k=3 (53% active non-emb params, 1/sqrt(16/3)=0.43), mult=10 (500 iters)
#   P4: Bugfix + global MUON_LR_MULT=3.0 (exact 0.6B recipe for GBS=512), k=2 (250 iters)
#
# All probes use TRAIN_SAMPLES=2560000 with --exit-interval so the LR schedule at
# steps 1..500 is bit-for-bit identical to 38642 & 38643!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

echo "=== V3 True Puro-2B Diagnostic Probe  node=$(hostname)  job=${SLURM_JOB_ID} ==="
date

run_probe() {
  local tag="$1"
  local topk="$2"
  local lr_mult="$3"
  local expt_mult="$4"
  local exit_iter="$5"
  local port="$6"

  echo ""
  echo "=================================================================="
  echo ">>> PROBE ${tag}: k=${topk}, MUON_LR_MULT=${lr_mult}, PURO_EXPERT_LR_MULT=${expt_mult}, exit=${exit_iter}"
  date
  echo "=================================================================="

  rm -rf "$HOME/projects/puro/runs/v3_probe_${tag}"

  TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1 \
  VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1 \
  STRIPE_SHUFFLE=128 \
  PURO_STRIPE_SEED=42 \
  NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1 SEQ_LEN=4096 \
  MICRO_BATCH=4 GLOBAL_BATCH=512 TRAIN_SAMPLES=2560000 WARMUP_SAMPLES=40960 \
  LR=0.005 MIN_LR=1e-5 LR_DECAY_STYLE=linear \
  MUON_LR_MULT="$lr_mult" PURO_EXPERT_LR_MULT="$expt_mult" \
  PRECISION=fp8 FAST_MOE=1 PURO_MOE_BIAS_FREEZE_FRAC=0.90 \
  EVAL_INTERVAL=250 EVAL_ITERS=16 NO_SAVE=1 NGPU=8 PP_SIZE=1 \
  MASTER_PORT="$port" \
  RUN_DIR="$HOME/projects/puro/runs/v3_probe_${tag}" \
  bash scripts/run_proxy.sh \
    --timing-log-level 0 \
    --seed 42 \
    --exit-interval "$exit_iter" \
    --num-experts 16 \
    --moe-ffn-hidden-size 768 \
    --moe-router-topk "$topk" \
    --moe-grouped-gemm \
    --moe-token-dispatcher-type alltoall \
    --moe-router-load-balancing-type aux_loss \
    --moe-aux-loss-coeff 1e-4 \
    --moe-router-score-function sigmoid \
    --moe-router-enable-expert-bias \
    --moe-router-bias-update-rate 0.002 \
    --moe-router-dtype fp32
}

BASE_PORT=$((29800 + (SLURM_JOB_ID % 100)))
run_probe "p1_bugfix_k2_m10_e100" 2 10.0 1.00 250 $((BASE_PORT + 0))
run_probe "p2_bugfix_k2_m10_e035" 2 10.0 0.35 500 $((BASE_PORT + 1))
run_probe "p3_bugfix_k3_m10_e043" 3 10.0 0.43 500 $((BASE_PORT + 2))
run_probe "p4_bugfix_k2_m03_e100" 2  3.0 1.00 250 $((BASE_PORT + 3))

echo "=== ALL 4 PROBES COMPLETE ==="
date
