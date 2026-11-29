#!/usr/bin/env bash
#SBATCH --job-name=puro-s1-gmm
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
python scripts/bench_s1_compiled_moe.py --out-json "results/s1_gmm_ceiling_h100_${SLURM_JOB_ID}.json"
