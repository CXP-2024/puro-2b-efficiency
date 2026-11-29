#!/usr/bin/env bash
#SBATCH --job-name=puro-s1-layer
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# S1a: Isolated Dense MLP vs MoE layer throughput at Puro-2B dimensions (H=2048, FFN=6144).
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

echo "=== node $(hostname)  $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)"
mkdir -p ~/projects/puro/results

for mbs in 2 4; do
  echo ""
  echo "================ MBS=${mbs} (tokens=$((4096 * mbs))) ================"
  python -m torch.distributed.run --nproc-per-node 1 --master-port $((29520 + mbs)) \
    scripts/bench_s1_layer.py \
    --hidden-size 2048 --dense-ffn 6144 --seq-len 4096 --mbs "$mbs" \
    --warmup 10 --iters 30 \
    --out-json "results/s1_layer_h100_mbs${mbs}_${SLURM_JOB_ID}.json"
done
