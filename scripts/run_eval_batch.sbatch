#!/usr/bin/env bash
#SBATCH --job-name=puro-eval-v2v3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Evaluate one or more checkpoints on all 8 Mini-Puro benchmarks + Official 1.445T
# valid/phase1 & valid/phase2 (no old domain_map since 2026-12-01 shards are SHA256-shuffled).
#
# Usage:
#   sbatch --export=ALL,TARGETS="2b_dense:v3_2b_10b_dense:5000;2b_moe_k2:v3_2b_10b_moe_k2:5000" scripts/run_eval_batch.sbatch
# Format per target (semicolon-separated to avoid Slurm --export comma split): EXP:RUN_SUBDIR:STEP[:SOUP_STEPS[:LABEL]]
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

TASKS="arc_easy,arc_challenge,hellaswag,lambada_openai,piqa,winogrande,mmlu,ceval"
OUT_DIR="${OUT_DIR:-$HOME/projects/puro/results/eval_v2v3}"
mkdir -p "$OUT_DIR"

IFS=';' read -ra LIST <<< "${TARGETS:?set TARGETS}"
BASE_PORT=$((29600 + (SLURM_JOB_ID % 200)))
IDX=0

for item in "${LIST[@]}"; do
  IFS=':' read -r exp subdir step soup label <<< "$item"
  if [[ -z "${label:-}" ]]; then
    if [[ -n "${soup:-}" ]]; then
      label="${subdir}_soup_${soup//,/_}"
    else
      label="${subdir}_it${step}"
    fi
  fi
  ckpt_dir="$HOME/projects/puro/runs/${subdir}/ckpt"
  out_json="${OUT_DIR}/eval_${label}.json"
  echo ""
  echo "=================================================================="
  echo ">>> EVAL ${label} (EXP=${exp}, step=${step}, soup=${soup:-none})"
  date
  echo "=================================================================="

  EXTRA=(--eval-tasks "$TASKS")
  if [[ -n "${soup:-}" ]]; then
    # soup passed with '+' separator in TARGETS to avoid comma split
    soup_csv="${soup//+/,}"
    EXTRA+=(--eval-soup-steps "$soup_csv")
  fi

  EXP="$exp" \
  CKPT_DIR="$ckpt_dir" \
  CKPT_STEP="$step" \
  LABEL="$label" \
  OUT_JSON="$out_json" \
  DOMAIN_MAP="none" \
  EVAL_VALID=1 \
  EVAL_PHASE2=1 \
  PACK_ROWS="${PACK_ROWS:-2}" \
  MASTER_PORT=$((BASE_PORT + IDX)) \
  bash scripts/run_eval_0b17.sh "${EXTRA[@]}"

  IDX=$((IDX + 1))
done

echo "=== ALL EVALUATIONS COMPLETE ==="
date
