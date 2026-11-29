#!/usr/bin/env bash
#SBATCH --job-name=puro-s1-diag
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro
mkdir -p ~/projects/puro/results
python -m torch.distributed.run --nproc-per-node 1 --master-port 29531 \
  scripts/bench_s1_breakdown.py \
  --out-json "results/s1_breakdown_h100_${SLURM_JOB_ID}.json"
