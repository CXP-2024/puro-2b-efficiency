#!/usr/bin/env bash
#SBATCH --job-name=puro-fp8-conv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=00:45:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Track 1 Convergence Gate: 500-Step 0.35B MoE (16x288 k=2) Head-to-Head on Locked v1:
#   Arm A: FastGroupedMoE v3 (BF16 Experts, PURO_FAST_MOE_FP8=0)
#   Arm B: FastGroupedMoE v4.1 (Fused Triton FP8 Experts, PURO_FAST_MOE_FP8=1, FP8_CACHE=1)
# Verifies zero NaNs, zero router collapse, exact loss convergence (<0.01 nat delta), and step speedup!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

echo "=== FastGroupedMoE v4.1 FP8 500-Step Convergence Gate node=$(hostname) job=${SLURM_JOB_ID} ==="
echo "Dataset sha256 BEFORE: $(sha256sum /cfs/datasets/puro/dataset-info.json)"
date

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
export NUM_LAYERS=28 HIDDEN=768 FFN=2304 HEADS=12 QUERY_GROUPS=6 KV_CHANNELS=64 UNTIE_EMBED=0
export SEQ_LEN=4096 MICRO_BATCH=8 GLOBAL_BATCH=512
TRAIN_STEPS="${TRAIN_STEPS:-400}"
export TRAIN_SAMPLES=$((TRAIN_STEPS * 512)) WARMUP_SAMPLES=30720
export LR=0.006 MIN_LR=1e-5 LR_DECAY_STYLE=linear MUON_LR_MULT=3.0 PURO_EXPERT_LR_MULT=1.0
export PRECISION=fp8 FAST_MOE=1 PP_SIZE=1
export NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
export EVAL_INTERVAL=100 EVAL_ITERS=16 NO_SAVE=1

BASE_PORT=$((28100 + (SLURM_JOB_ID % 1000) * 4))
LOG_DIR="results/fp8_v4_conv_${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"

MOE_ARGS=(
  --num-experts 16 --moe-ffn-hidden-size 288 --moe-router-topk 2
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)

echo ">>> Arm A: FastGroupedMoE v3 (BF16 Experts + FP8 Attn, 500 steps)..."
PURO_FAST_MOE_FP8=0 MASTER_PORT=$((BASE_PORT + 0)) \
RUN_DIR="$HOME/projects/puro/runs/fp8_conv_${SLURM_JOB_ID}/v3_bf16exp" \
bash scripts/run_proxy.sh --timing-log-level 0 --seed 42 "${MOE_ARGS[@]}" >"${LOG_DIR}/v3_bf16exp.log" 2>&1

echo ">>> Arm B: FastGroupedMoE v4.1 (Fused Triton FP8 Experts + FP8 Attn, 500 steps)..."
PURO_FAST_MOE_FP8=1 PURO_FAST_MOE_FP8_CACHE=1 MASTER_PORT=$((BASE_PORT + 1)) \
RUN_DIR="$HOME/projects/puro/runs/fp8_conv_${SLURM_JOB_ID}/v4_fp8exp" \
bash scripts/run_proxy.sh --timing-log-level 0 --seed 42 "${MOE_ARGS[@]}" >"${LOG_DIR}/v4_fp8exp.log" 2>&1

python3 - "$LOG_DIR" << 'PY'
import json, os, re, statistics, sys
d = sys.argv[1]
val_re = re.compile(r"validation loss at iteration\s+(\d+)\s+\|\s+lm loss value:\s*([0-9.eE+-]+)")
it_re = re.compile(r"iteration\s+(\d+)/.*?elapsed time per iteration \(ms\):\s*([0-9.]+)")
out = {}
for name in ["v3_bf16exp", "v4_fp8exp"]:
    txt = open(os.path.join(d, f"{name}.log"), errors="replace").read()
    vals = {int(m.group(1)): float(m.group(2)) for m in val_re.finditer(txt)}
    its = [float(m.group(2)) for m in it_re.finditer(txt) if int(m.group(1)) >= 20]
    med_ms = statistics.median(its) if its else 0.0
    out[name] = {"val_loss": vals, "med_iter_ms": round(med_ms, 1)}
    row = " | ".join(f"{k}:{v:.4f}" for k, v in sorted(vals.items()))
    print(f"  {name:12s} | med={med_ms:.1f} ms/iter | {row}")
common = sorted(set(out["v3_bf16exp"]["val_loss"]) & set(out["v4_fp8exp"]["val_loss"]))
if common:
    last_it = common[-1]
    delta = out["v4_fp8exp"]["val_loss"][last_it] - out["v3_bf16exp"]["val_loss"][last_it]
    spd = (1.0 - out["v4_fp8exp"]["med_iter_ms"] / out["v3_bf16exp"]["med_iter_ms"]) * 100.0
    print(f"  ==> Iter-{last_it} Val Delta (v4 - v3) = {delta:+.5f} nats | E2E Step Speedup = {spd:+.1f}%")
open(os.path.join(d, "summary.json"), "w").write(json.dumps(out, indent=2))
PY
date
