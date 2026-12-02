#!/usr/bin/env bash
#SBATCH --job-name=puro-v3c-2b-abl
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=02:30:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# True Puro-2B 3-Way Causal Disentanglement & k=3 Probe (500 steps each, identical 5,000-step LR schedule):
#   A1: 2B Dense FP8 @ MUON_LR_MULT=3.5              (fair GBS=512 Dense LR control vs 38864!)
#   A2: 2B MoE k=2 Bugfix-Only (mult=10, expt=1.0)   (isolates Bug #1 from 1/sqrt(E/k) expert LR!)
#   A3: 2B MoE k=3 FIXED (mult=10, expt=0.43)        (first True-2B k=3 vs k=2 comparison!)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

echo "=== V3c True Puro-2B 3-Way Causal Ablation  node=$(hostname)  job=${SLURM_JOB_ID} ==="
echo "Dataset snapshot BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json) ($(cat /cfs/datasets/puro/dataset-info.json | head -c 80))"
date

BASE_PORT=$((29850 + (SLURM_JOB_ID % 100)))

run_case() {
  local tag="$1"
  local fast_moe="$2"
  local topk="$3"
  local lr_mult="$4"
  local expt_mult="$5"
  local port="$6"

  echo ""
  echo "=================================================================="
  echo ">>> ABLATION ${tag}: fast_moe=${fast_moe} k=${topk} mult=${lr_mult} expt=${expt_mult}"
  echo "Dataset check: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
  date
  echo "=================================================================="

  rm -rf "$HOME/projects/puro/runs/v3c_${tag}"
  local EXTRA=(--timing-log-level 0 --seed 42 --exit-interval 500)
  if [[ "$fast_moe" == "1" ]]; then
    EXTRA+=(
      --num-experts 16
      --moe-ffn-hidden-size 768
      --moe-router-topk "$topk"
      --moe-grouped-gemm
      --moe-token-dispatcher-type alltoall
      --moe-router-load-balancing-type aux_loss
      --moe-aux-loss-coeff 1e-4
      --moe-router-score-function sigmoid
      --moe-router-enable-expert-bias
      --moe-router-bias-update-rate 0.002
      --moe-router-dtype fp32
    )
  fi

  TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1 \
  VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1 \
  STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42 \
  NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1 SEQ_LEN=4096 \
  MICRO_BATCH=4 GLOBAL_BATCH=512 TRAIN_SAMPLES=2560000 WARMUP_SAMPLES=40960 \
  LR=0.005 MIN_LR=1e-5 LR_DECAY_STYLE=linear \
  MUON_LR_MULT="$lr_mult" PURO_EXPERT_LR_MULT="$expt_mult" \
  PRECISION=fp8 FAST_MOE="$fast_moe" PURO_MOE_BIAS_FREEZE_FRAC=0.90 \
  EVAL_INTERVAL=250 EVAL_ITERS=16 NO_SAVE=1 NGPU=8 PP_SIZE=1 \
  MASTER_PORT="$port" \
  RUN_DIR="$HOME/projects/puro/runs/v3c_${tag}" \
  bash scripts/run_proxy.sh "${EXTRA[@]}"
}

run_case "A1_dense_m35"      0 0  3.5 1.00 $((BASE_PORT + 0))
run_case "A2_moe_k2_bugonly" 1 2 10.0 1.00 $((BASE_PORT + 1))
run_case "A3_moe_k3_fixed"   1 3 10.0 0.43 $((BASE_PORT + 2))

echo "Dataset snapshot AFTER: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
echo "=== V3c 3-WAY CAUSAL ABLATION COMPLETE ==="
date
