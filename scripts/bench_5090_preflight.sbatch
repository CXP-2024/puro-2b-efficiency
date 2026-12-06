#!/usr/bin/env bash
#SBATCH --job-name=s5-5090-preflight
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=00:35:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #4 + Sprint #5 Turn-Key 15-Minute RTX 5090 Pre-Flight & PP=2 / PP=4 Layout Optimizer!
# Runs on 4 GPUs (exact 1× PP=4 DP=1 group OR 2× PP=2 DP=2 groups of Puro-2B's 96-GPU Phase 2
# topology, which burns 73.3% of total GPU-hours!). Benchmarks:
#   1. Official PP=4 layout 'Et*9|t*9|t*9|tL': Dense FP8 vs Sprint #4 (4-in-1) vs Sprint #5 (6-in-1)
#   2. Rebalanced PP=4 layouts ('Et*8|t*8|t*8|t*4L', 'Et*7|t*8|t*8|t*5L') for k=2, k=3, 32x512 k=3
#   3. Sprint #5 Bubble-Halving PP=2 layout 'Et*14|t*14L' (halves 96-GPU PP bubble & P2P traffic!)
#      measuring BOTH median step time AND exact per-stage peak VRAM vs 32.0 GB RTX 5090 ceiling!
#
# Run this SAME script on the RTX 5090 cluster on Day 1 to lock final (PP, engine, topk, layout)!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

LOG_DIR="results/sys_5090_preflight_${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')
echo "=== Sprint 5 RTX 5090 Pre-Flight (PP=4 & PP=2 6-in-1 Sweep) on $(hostname) (${GPU_NAME}), job=${SLURM_JOB_ID} ==="
date

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 LR=0.005 MIN_LR=0.0005 LR_DECAY_STYLE=power MUON_LR_MULT=3.5
export EVAL_INTERVAL=1000 EVAL_ITERS=1 NO_SAVE=1 NGPU=4

K2_ARGS=(
  --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)
K3_ARGS=(
  --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)
FG32_ARGS=(
  --num-experts 32 --moe-ffn-hidden-size 512 --moe-router-topk 3
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)
# Sprint #5 Non-MLP Cut: 3:1 Sliding Window Attention (W=1024, 21/28 SWA + 7/28 Full)
SWA_ARGS=(
  --window-size 1024,0 --window-attn-skip-freq 4
)

run_case() {
  local name="$1" pp="$2" qg="$3" te_lm="$4" fmoe="$5" fmoe_fp8="$6" scale="$7" mbs="$8" gbs="$9" layout="${10}"
  shift 10
  echo ">>> CASE: ${name} | pp=${pp} qg=${qg} te_lm=${te_lm} fmoe=${fmoe} fp8_exp=${fmoe_fp8} mbs=${mbs} gbs=${gbs} layout=${layout}"
  export PP_SIZE="$pp" QUERY_GROUPS="$qg" PURO_TE_FP8_LM_HEAD="$te_lm"
  export PRECISION=fp8 FAST_MOE="$fmoe" PURO_FAST_MOE_FP8="$fmoe_fp8" PURO_FAST_MOE_FP8_CACHE=1
  export PURO_MOE_TOPK_SCALE="$scale"
  export MICRO_BATCH="$mbs" GLOBAL_BATCH="$gbs"
  export TRAIN_SAMPLES=$((gbs * 8)) WARMUP_SAMPLES=$((gbs * 2))
  export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
  export RUN_DIR="$HOME/projects/puro/runs/s5_5090_preflight_${SLURM_JOB_ID}/${name}"
  local out="${LOG_DIR}/${name}.log"
  if bash scripts/run_proxy.sh \
      --pipeline-model-parallel-layout "$layout" \
      --use-tp-pp-dp-mapping \
      --log-memory-to-tensorboard \
      --timing-log-level 1 \
      --seed 42 "$@" >"$out" 2>&1; then
    echo "  STATUS=OK"
  else
    echo "  STATUS=FAILED (tail)"
    tail -n 12 "$out"
  fi
  grep -E "elapsed time per iteration|max allocated" "$out" | tail -n 8 || true
}

# Realistic 96-GPU Phase-2 mirror on 4 GPUs (GBS=64 -> 32 mbs/rank for PP=4 DP=1, 16 mbs/rank for PP=2 DP=2)
# --- Section A: Official PP=4 Reference & Sprint #4 4-in-1 ---
run_case "01_pp4_dense_official_9991"    4 8 0 0 0 2.5 2 64 'Et*9|t*9|t*9|tL'
run_case "02_pp4_s4_v3_k2_8884"          4 8 0 1 0 2.5 2 64 'Et*8|t*8|t*8|t*4L' "${K2_ARGS[@]}"
run_case "03_pp4_s4_v3_k3_7885"          4 8 0 1 0 2.5 2 64 'Et*7|t*8|t*8|t*5L' "${K3_ARGS[@]}"

# --- Section B: Sprint #5 Clean 5-in-1 (3:1 SWA-1024 + GQA 16:4 + SAFE BF16 LM Head!) on PP=4 ---
# NOTE: Sprint #5 proved TE Blockwise E4M3 FP8 LM Head causes late-stage grad norm divergence (>iter 1250 @ 2B);
#       ALWAYS use SAFE BF16 LM Head (te_lm=0) for production!
run_case "04_pp4_s5_v3_k2_5in1_8884"     4 4 0 1 0 2.5 2 64 'Et*8|t*8|t*8|t*4L' "${K2_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "05_pp4_s5_v4_k2_5in1_8884"     4 4 0 1 1 2.5 2 64 'Et*8|t*8|t*8|t*4L' "${K2_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "06_pp4_s5_v3_k3_5in1_7885"     4 4 0 1 0 2.5 2 64 'Et*7|t*8|t*8|t*5L' "${K3_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "07_pp4_s5_v4_k3_5in1_7885"     4 4 0 1 1 2.5 2 64 'Et*7|t*8|t*8|t*5L' "${K3_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "08_pp4_s5_v3_fg32_5in1_8884"   4 4 0 1 0 3.5 2 64 'Et*8|t*8|t*8|t*4L' "${FG32_ARGS[@]}" "${SWA_ARGS[@]}"

# --- Section C: Sprint #5 Bubble-Halving PP=2 ('Et*14|t*14L') <32 GB RTX 5090 Unlock (SAFE BF16 LM Head)! ---
# Note: DP=2 here is WORST-CASE optimizer VRAM; at production 96-GPU DP=48 VRAM drops another ~5 GB!
run_case "09_pp2_dense_14_14"            2 8 0 0 0 2.5 2 64 'Et*14|t*14L'
run_case "10_pp2_s5_v3_k2_5in1_14_14"    2 4 0 1 0 2.5 2 64 'Et*14|t*14L' "${K2_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "11_pp2_s5_v4_k2_5in1_14_14"    2 4 0 1 1 2.5 2 64 'Et*14|t*14L' "${K2_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "12_pp2_s5_v3_k3_5in1_14_14"    2 4 0 1 0 2.5 2 64 'Et*14|t*14L' "${K3_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "13_pp2_s5_v4_k3_5in1_14_14"    2 4 0 1 1 2.5 2 64 'Et*14|t*14L' "${K3_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "14_pp2_s5_v3_fg32_5in1_14_14"  2 4 0 1 0 3.5 2 64 'Et*14|t*14L' "${FG32_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "15_pp2_s5_v3_k2_5in1_mbs4"     2 4 0 1 0 2.5 4 64 'Et*14|t*14L' "${K2_ARGS[@]}" "${SWA_ARGS[@]}"

python3 - "$LOG_DIR" << 'PY'
import json, os, re, statistics, sys
d = sys.argv[1]
it_re = re.compile(r"iteration\s+(\d+)/.*?elapsed time per iteration \(ms\):\s*([0-9.]+)")
mem_re = re.compile(r"\[Rank\s+(\d+)\].*?max allocated:\s*([0-9.]+)")
mem_any = re.compile(r"max allocated:\s*([0-9.]+)")
rows = {}
base_ms = None
print("\n| Case | Status | Median Iter (ms) | vs Official Dense | Max VRAM (GB) | 32GB Safe? | Per-Rank VRAM (GB) |")
print("|---|---|---:|---:|---:|:---:|---|")
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".log"): continue
    name = fn[:-4]
    txt = open(os.path.join(d, fn), errors="replace").read()
    its = [(int(m.group(1)), float(m.group(2))) for m in it_re.finditer(txt)]
    steady = [x[1] for x in its if x[0] >= 4]
    rank_mems = {}
    for m in mem_re.finditer(txt):
        r, mb = int(m.group(1)), float(m.group(2))
        rank_mems[r] = max(rank_mems.get(r, 0.0), mb / 1024.0)
    if not rank_mems:
        all_m = [float(m.group(1)) / 1024.0 for m in mem_any.finditer(txt)]
        pk = max(all_m) if all_m else 0.0
    else:
        pk = max(rank_mems.values())
    if steady:
        med = statistics.median(steady)
        if name.startswith("01_pp4_dense_official"):
            base_ms = med
        rel = f"{(med / base_ms - 1.0) * 100:+.1f}%" if base_ms else "base"
        safe = "YES" if pk < 31.5 else "NO (>32G)"
        rm_str = ", ".join(f"R{r}:{v:.1f}" for r, v in sorted(rank_mems.items())) if rank_mems else f"{pk:.2f}"
        rows[name] = {
            "iter_ms": round(med, 1),
            "vs_official_dense_pct": round((med / base_ms - 1.0) * 100, 2) if base_ms else 0.0,
            "peak_gb": round(pk, 2),
            "per_rank_gb": {str(r): round(v, 2) for r, v in sorted(rank_mems.items())},
            "rtx5090_32gb_safe": pk < 31.5,
        }
        print(f"| {name} | OK | {med:.1f} | {rel} | {pk:.2f} | {safe} | {rm_str} |")
    else:
        rows[name] = {"status": "FAILED", "peak_gb": round(pk, 2)}
        print(f"| {name} | FAILED | - | - | {pk:.2f} | - | - |")
open(os.path.join(d, "summary.json"), "w").write(json.dumps(rows, indent=2))
print(f"\nSaved {os.path.join(d, 'summary.json')}")
PY
rm -rf "$HOME/projects/puro/runs/s5_5090_preflight_${SLURM_JOB_ID}"
date
