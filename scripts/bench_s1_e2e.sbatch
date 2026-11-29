#!/usr/bin/env bash
#SBATCH --job-name=puro-s1-e2e
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=01:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# S1b: Full Puro-2B (28L, H=2048, seq=4096) end-to-end training step benchmark
# on 2x H100 (DP=2, distributed optimizer + layerwise balance) with MuonH.
# Compares Dense (FFN=6144) vs MoE (16x768, k=2/3/4, TEGroupedMLP + permute fusion)
# in both BF16 and blockwise FP8, plus an AdamW comparison on MoE k=2 to isolate
# MuonH optimizer overhead on 16x more expert matrices.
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
export GLOBAL_BATCH=32      # 2 GPUs * mbs=2 -> 8 grad-accum microbatches/step
export TRAIN_SAMPLES=384    # 12 steps (warmup + clean steady-state steps)
export WARMUP_SAMPLES=64
export EVAL_INTERVAL=1000
export SAVE_INTERVAL=1000000
export NO_SAVE=1
export NGPU=2
export MASTER_PORT=29540

COMMON_EXTRA=(
  --timing-log-level 2
  --timing-log-option minmax
  --log-memory-to-tensorboard
)

MOE_COMMON=(
  --num-experts 16
  --moe-ffn-hidden-size 768
  --moe-grouped-gemm
  --moe-token-dispatcher-type alltoall
  --moe-permute-fusion
  --moe-router-load-balancing-type aux_loss
  --moe-aux-loss-coeff 0.01
  --moe-router-dtype fp32
  --moe-router-force-load-balancing
)

run_case() {
  local label="$1"
  local prec="$2"
  shift 2
  local run_dir=~/projects/puro/runs/s1-e2e-${SLURM_JOB_ID}/${label}
  echo ""
  echo "================================================================"
  echo "=== CASE: ${label} (prec=${prec})"
  echo "================================================================"
  PRECISION="$prec" RUN_DIR="$run_dir" \
    bash scripts/run_proxy.sh "${COMMON_EXTRA[@]}" "$@"
  local rc=$?
  echo "=== CASE ${label} exit_code=${rc}"
  rm -rf "$run_dir/ckpt" "$run_dir/data_cache"
}

for prec in bf16 fp8; do
  run_case "dense_${prec}" "$prec"
  FP8_MOE_EXTRA=()
  if [[ "$prec" == "fp8" ]]; then
    FP8_MOE_EXTRA=(--moe-router-padding-for-quantization)
  fi
  for k in 2 3 4; do
    run_case "moe_16x768_k${k}_${prec}" "$prec" \
      "${MOE_COMMON[@]}" \
      --moe-router-topk "$k" \
      "${FP8_MOE_EXTRA[@]}"
  done
done

# Isolate MuonH optimizer step cost vs AdamW on MoE k=2 (BF16)
OPTIMIZER=adam run_case "moe_16x768_k2_bf16_adamw" bf16 \
  "${MOE_COMMON[@]}" \
  --moe-router-topk 2

# Also test natural routing (without force-load-balancing) on MoE k=2 BF16 to verify
# loss convergence & stability with MuonH + aux_loss
run_case "moe_16x768_k2_bf16_natural" bf16 \
  --num-experts 16 \
  --moe-ffn-hidden-size 768 \
  --moe-router-topk 2 \
  --moe-grouped-gemm \
  --moe-token-dispatcher-type alltoall \
  --moe-permute-fusion \
  --moe-router-load-balancing-type aux_loss \
  --moe-aux-loss-coeff 0.01 \
  --moe-router-dtype fp32

echo "=== ALL S1b E2E CASES FINISHED ==="
