#!/usr/bin/env bash
#SBATCH --job-name=puro-v1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=05:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Wave 1 (V1) Scientific Verification Ablations on qwen3_0b17 (20.97B tokens = 10,000 steps):
#   EXP=v1a_regmix : E1a (16x192 k=2 ALF) + RegMix-Puro15 domain weights (proves MoE+RegMix stacking!)
#   EXP=v1b_fp8    : E1a (16x192 k=2 ALF) + FP8 blockwise Attn + DeepSeek-V3 bias-freeze (final 10%)
#
# Submit with:
#   sbatch --job-name=puro-v1a-regmix --export=ALL,EXP=v1a_regmix scripts/run_v1_0b17_ablations.sbatch
#   sbatch --job-name=puro-v1b-fp8    --export=ALL,EXP=v1b_fp8    scripts/run_v1_0b17_ablations.sbatch
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=v1a_regmix|v1b_fp8}"
echo "=== V1 Ablation EXP=${EXP}  node=$(hostname)  GPUs=$(nvidia-smi -L | wc -l)  job=${SLURM_JOB_ID} ==="

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export PURO_STRIPE_SEED=42

export NUM_LAYERS=28
export HIDDEN=512
export FFN=1536
export HEADS=8
export QUERY_GROUPS=8
export KV_CHANNELS=64
export UNTIE_EMBED=0
export SEQ_LEN=4096

export MICRO_BATCH=16
export GLOBAL_BATCH=512
export TRAIN_SAMPLES=5120000
export WARMUP_SAMPLES=40960
export LR=0.007
export MIN_LR=1e-5
export LR_DECAY_STYLE=linear
export MUON_LR_MULT=3.0

export EVAL_INTERVAL=250
export EVAL_ITERS=16
export SAVE_INTERVAL=5000
export NO_SAVE=0
export NGPU=8
export FAST_MOE=1
export MASTER_PORT=$((29640 + (SLURM_JOB_ID % 180)))
export RUN_DIR="$HOME/projects/puro/runs/scale_0b17_${EXP}"

EXTRA_ARGS=(
  --timing-log-level 0
  --seed 42
  --num-experts 16
  --moe-ffn-hidden-size 192
  --moe-router-topk 2
  --moe-grouped-gemm
  --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss
  --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid
  --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.001
  --moe-router-dtype fp32
)

case "$EXP" in
  v1a_regmix)
    export PRECISION=bf16
    export PURO_DOMAIN_MAP="$HOME/projects/puro/results/phase1_domain_map.json"
    export PURO_DOMAIN_WEIGHTS="en_web_edu:0.2743,synthetic_edu:0.1676,zh_web_edu:0.1606,math:0.1428,code:0.2046,academic_arxiv:0.0501"
    export PURO_MOE_BIAS_FREEZE_FRAC=0.90
    ;;
  v1b_fp8)
    export PRECISION=fp8
    export PURO_MOE_BIAS_FREEZE_FRAC=0.90
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2
    exit 2
    ;;
esac

bash scripts/run_proxy.sh "${EXTRA_ARGS[@]}"
