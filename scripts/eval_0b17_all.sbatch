#!/usr/bin/env bash
#SBATCH --job-name=puro-eval-0b17
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Evaluate all 4 0.17B models (E0 Dense, E1a k=2, E1b k=3, E1c Shared+k=1) at CKPT_STEP
# on ARC-Easy (2,376), HellaSwag (10,042), LAMBADA OpenAI (5,153), and 6-domain Phase 1 valid loss.
# Usage:
#   sbatch --job-name=puro-eval-5k  --export=ALL,CKPT_STEP=5000  scripts/eval_0b17_all.sbatch
#   sbatch --job-name=puro-eval-10k --export=ALL,CKPT_STEP=10000 scripts/eval_0b17_all.sbatch
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

CKPT_STEP="${CKPT_STEP:?set CKPT_STEP=5000 or 10000}"
STEP_TAG=$(printf "iter_%07d" "$CKPT_STEP")
OUT_DIR="results/eval_0b17_${STEP_TAG}"
mkdir -p "$OUT_DIR"

echo "=== Evaluating all 0.17B models at ${STEP_TAG} on $(hostname) ==="

for EXP in e0_dense e1a_k2 e1b_k3 e1c_shk1; do
  CKPT_DIR="$HOME/projects/puro/runs/scale_0b17_${EXP}/ckpt"
  if [[ ! -d "${CKPT_DIR}/${STEP_TAG}" ]]; then
    echo "[WARN] Missing ${CKPT_DIR}/${STEP_TAG}, skipping ${EXP}"
    continue
  fi
  echo ""
  echo ">>> Evaluating ${EXP} @ ${STEP_TAG} <<<"
  EXP="$EXP" \
    CKPT_DIR="$CKPT_DIR" \
    CKPT_STEP="$CKPT_STEP" \
    LABEL="${EXP}_${STEP_TAG}" \
    OUT_JSON="${OUT_DIR}/${EXP}.json" \
    EVAL_VALID=1 \
    SELF_TEST=0 \
    bash scripts/run_eval_0b17.sh
done

echo ""
echo "=== Summary Table (${STEP_TAG}) ==="
python3 - "$OUT_DIR" << 'PY'
import json, os, sys
out_dir = sys.argv[1]
print("| Model | ARC-Easy acc_norm | HellaSwag acc_norm | LAMBADA acc | LAMBADA ppl | Avg 3-Bench | Overall Valid | EN | Synth | ZH | Math | Code | ArXiv |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for exp in ["e0_dense", "e1a_k2", "e1b_k3", "e1c_shk1"]:
    p = os.path.join(out_dir, f"{exp}.json")
    if not os.path.exists(p):
        continue
    d = json.loads(open(p).read())
    t = d["tasks"]
    v = d.get("valid_loss", {})
    print(
        f"| {exp} | {t['arc_easy']['acc_norm']*100:.2f}% | {t['hellaswag']['acc_norm']*100:.2f}% | "
        f"{t['lambada_openai']['acc']*100:.2f}% | {t['lambada_openai']['ppl']:.2f} | "
        f"**{d['avg_3bench']*100:.2f}%** | {v.get('overall_valid',0):.4f} | "
        f"{v.get('en_web_edu',0):.4f} | {v.get('synthetic_edu',0):.4f} | {v.get('zh_web_edu',0):.4f} | "
        f"{v.get('math',0):.4f} | {v.get('code',0):.4f} | {v.get('academic_arxiv',0):.4f} |"
    )
PY
echo "=== DONE ${STEP_TAG} ==="
