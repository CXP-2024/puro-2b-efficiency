#!/usr/bin/env bash
#SBATCH --job-name=s6-2b-pref
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=00:15:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

for MODE in k3_base shk2_engr shk2_engr_mtp1 shk2_engr_mtp1_atnr; do
  echo "=================================================================="
  echo ">>> TRUE-2B PREFLIGHT: $MODE (6 steps, GBS=64, mbs=4, 2xH100 FP8)"
  echo "=================================================================="
  export RUN_DIR="$HOME/projects/puro/runs/s6_2b_pref_${SLURM_JOB_ID}/${MODE}"
  mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"
  export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1 VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
  export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
  export PURO_REGMIX_ORDER_NPY="$HOME/projects/puro/results/v1_regmix_index/v1_phase1_regmix_puro15_order.npy"
  export PURO_REGMIX_LRU=96
  export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1
  export SEQ_LEN=4096 MICRO_BATCH=4 GLOBAL_BATCH=64 NGPU=2
  export TRAIN_SAMPLES=$((6 * 64)) WARMUP_SAMPLES=128
  export LR=0.005 MIN_LR=1e-5 LR_DECAY_STYLE=linear MUON_LR_MULT=3.5 PURO_EXPERT_LR_MULT=1.0
  export PRECISION=fp8 PP_SIZE=1 FAST_MOE=1 PURO_TE_FP8_LM_HEAD=0 PURO_MOE_BIAS_FREEZE_FRAC=0.90
  export EVAL_INTERVAL=100 EVAL_ITERS=2 SAVE_INTERVAL=100 NO_SAVE=1
  export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
  export PURO_BLOCK_ATTNRES=0 PURO_ENGRAM=0 PURO_NVFP4_SIM=0 PURO_ATTNRES_SQRT_SCALE=1

  EXTRA=(--timing-log-level 0 --seed 42 --num-workers 2 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
  case "$MODE" in
    k3_base)
      export PURO_MOE_TOPK_SCALE=2.5
      EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3)
      ;;
    shk2_engr)
      export PURO_MOE_TOPK_SCALE=2.0 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14" PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64
      EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768)
      ;;
    shk2_engr_mtp1)
      export PURO_MOE_TOPK_SCALE=2.0 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14" PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64
      EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1)
      ;;
    shk2_engr_mtp1_atnr)
      export PURO_MOE_TOPK_SCALE=2.0 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14" PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8
      EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1)
      ;;
  esac
  if bash scripts/run_proxy.sh "${EXTRA[@]}"; then
    echo "  [PASS] $MODE"
  else
    echo "  [FAIL] $MODE"
  fi
done
rm -rf "$HOME/projects/puro/runs/s6_2b_pref_${SLURM_JOB_ID}"
echo "=== TRUE-2B PREFLIGHT COMPLETE ==="
date
