#!/usr/bin/env bash
#SBATCH --job-name=s6-0b6-pnfin
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro
EXP=puronext_mtp1 TRAIN_STEPS=1500 MICRO_BATCH=4 NGPU=1 SAVE_INTERVAL=1500 EVAL_INTERVAL=250 \
  bash scripts/run_s6_0b6_frontier.sbatch
TARGETS="0b6_puronext_mtp1:s6_0b6_1500_puronext_mtp1:1500::s6_0b6_puronext_mtp1:2.0:0" \
  OUT_DIR=/home/pcx/projects/puro/results/eval_s6_puro15 \
  bash scripts/run_eval_puro15.sbatch
