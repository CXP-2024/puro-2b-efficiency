#!/usr/bin/env bash
#SBATCH --job-name=puro-eval-v5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #3 Unified Evaluator (Locked Final puro-historical-v1-20261202)
# Supports PURO_MOE_TOPK_SCALE per target and --eval-soup-freeze-router!
# Format per target (semicolon-separated):
#   EXP:RUN_SUBDIR:STEP[:SOUP_STEPS[:LABEL[:TOPK_SCALE[:FREEZE_ROUTER]]]]
# Example:
#   TARGETS="0b6_moe_k2:v5_0b6_10b_natural:5000::v5_0b6_nat_it5000:2.5:0"
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

echo "=== Sprint 3 Unified Eval node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

TASKS="arc_easy,arc_challenge,hellaswag,lambada_openai,piqa,winogrande,mmlu,ceval"
OUT_DIR="${OUT_DIR:-$HOME/projects/puro/results/eval_v5_final}"
mkdir -p "$OUT_DIR"

IFS=';' read -ra LIST <<< "${TARGETS:?set TARGETS}"

for item in "${LIST[@]}"; do
  IFS=':' read -r exp subdir step soup label topk_scale freeze_router <<< "$item"
  if [[ -z "${label:-}" ]]; then
    if [[ -n "${soup:-}" ]]; then
      label="${subdir}_soup_${soup//+/\_}"
    else
      label="${subdir}_it${step}"
    fi
  fi
  ckpt_dir="$HOME/projects/puro/runs/${subdir}/ckpt"
  out_json="${OUT_DIR}/eval_${label}.json"
  echo ""
  echo "=================================================================="
  echo ">>> EVAL ${label} (EXP=${exp}, step=${step}, soup=${soup:-none}, topk_scale=${topk_scale:-1.0}, freeze_router=${freeze_router:-0})"
  date
  echo "=================================================================="

  EXTRA=(--eval-tasks "$TASKS")
  if [[ -n "${soup:-}" ]]; then
    soup_csv="${soup//+/,}"
    EXTRA+=(--eval-soup-steps "$soup_csv")
  fi
  if [[ "${freeze_router:-0}" == "1" ]]; then
    EXTRA+=(--eval-soup-freeze-router)
  fi

  FREE_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')

  PURO_MOE_TOPK_SCALE="${topk_scale:-}" \
  EXP="$exp" \
  CKPT_DIR="$ckpt_dir" \
  CKPT_STEP="$step" \
  LABEL="$label" \
  OUT_JSON="$out_json" \
  DOMAIN_MAP="none" \
  EVAL_VALID=1 \
  EVAL_PHASE2=1 \
  PACK_ROWS="${PACK_ROWS:-2}" \
  MASTER_PORT="$FREE_PORT" \
  bash scripts/run_eval_0b17.sh "${EXTRA[@]}"
done

echo "=== ALL V5 EVALUATIONS COMPLETE ==="
date
