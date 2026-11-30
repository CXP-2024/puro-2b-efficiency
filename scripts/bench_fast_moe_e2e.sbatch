#!/usr/bin/env bash
#SBATCH --job-name=puro-fmoe-e2e
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=01:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Full 28-layer Puro-2B (H=2048, FFN=6144, seq=4096) End-to-End Speedup Benchmark on 2xH100:
# Apples-to-apples comparison against S1b (job 37413):
#   Dense BF16 / FP8  vs  FastGroupedMoE (PURO_FAST_MOE=1 + Batched 3D MuonH)
#   across k=2, 3, 4 (16x768), 8x1536 k=1, and mbs=2 vs mbs=4.
set -uo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

echo "=== node $(hostname)  $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"

DATA=~/storage/puro/packed/fwedu_smoke
export TRAIN_DATA_PATH=$DATA/train
export VALID_DATA_PATH=$DATA/valid

export NUM_LAYERS=28
export HIDDEN=2048
export FFN=6144
export HEADS=16
export QUERY_GROUPS=8
export SEQ_LEN=4096
export MICRO_BATCH=2
export GLOBAL_BATCH=32
export TRAIN_SAMPLES=384    # 12 steps
export WARMUP_SAMPLES=64
export EVAL_INTERVAL=1000
export SAVE_INTERVAL=1000000
export NO_SAVE=1
export NGPU=2
export MASTER_PORT=29570

COMMON_EXTRA=(
  --timing-log-level 2
  --timing-log-option minmax
  --log-memory-to-tensorboard
)

MOE_BASE=(
  --moe-grouped-gemm
  --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss
  --moe-aux-loss-coeff 0.01
  --moe-router-dtype fp32
)

run_case() {
  local label="$1"
  local prec="$2"
  local fast_moe="$3"
  local mbs="$4"
  shift 4
  local run_dir=~/projects/puro/runs/fmoe-e2e-${SLURM_JOB_ID}/${label}
  echo ""
  echo "================================================================"
  echo "=== CASE: ${label} (prec=${prec})"
  echo "================================================================"
  PRECISION="$prec" FAST_MOE="$fast_moe" MICRO_BATCH="$mbs" RUN_DIR="$run_dir" \
    bash scripts/run_proxy.sh "${COMMON_EXTRA[@]}" "$@"
  local rc=$?
  echo "=== CASE ${label} exit_code=${rc}"
  rm -rf "$run_dir/ckpt" "$run_dir/data_cache"
}

# 1. Dense BF16 baseline (mbs=2 and mbs=4)
run_case "dense_bf16_mbs2" bf16 0 2
run_case "dense_bf16_mbs4" bf16 0 4

# 2. FastGroupedMoE BF16 (16x768 k=2,3,4 natural routing, mbs=2)
for k in 2 3 4; do
  run_case "fast_moe_16x768_k${k}_bf16_mbs2" bf16 1 2 \
    "${MOE_BASE[@]}" --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk "$k"
done

# 3. FastGroupedMoE BF16 (16x768 k=2,3 natural routing, mbs=4)
for k in 2 3; do
  run_case "fast_moe_16x768_k${k}_bf16_mbs4" bf16 1 4 \
    "${MOE_BASE[@]}" --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk "$k"
done

# 4. Alternative granularity: 8x1536 k=1 (same active FLOPs as 16x768 k=2)
run_case "fast_moe_8x1536_k1_bf16_mbs2" bf16 1 2 \
  "${MOE_BASE[@]}" --num-experts 8 --moe-ffn-hidden-size 1536 --moe-router-topk 1 --moe-router-pre-softmax
run_case "fast_moe_8x1536_k1_bf16_mbs4" bf16 1 4 \
  "${MOE_BASE[@]}" --num-experts 8 --moe-ffn-hidden-size 1536 --moe-router-topk 1 --moe-router-pre-softmax

# 5. Dense FP8 vs FastGroupedMoE with FP8 Attention (mbs=2 and mbs=4)
run_case "dense_fp8_mbs2" fp8 0 2
run_case "fast_moe_16x768_k2_fp8attn_mbs2" fp8 1 2 \
  "${MOE_BASE[@]}" --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2
run_case "dense_fp8_mbs4" fp8 0 4
run_case "fast_moe_16x768_k2_fp8attn_mbs4" fp8 1 4 \
  "${MOE_BASE[@]}" --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2

echo "=== ALL FAST MOE E2E CASES FINISHED ==="
