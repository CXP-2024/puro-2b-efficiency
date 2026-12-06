#!/usr/bin/env bash
#SBATCH --job-name=s5-speed-clean
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #5 Clean Real-GBS=512 Frontier Speed & RTX 5090 PP=2/PP=4 (<32 GB) Matrix!
# Zero slow chunking — tests ONLY high-throughput levers with native TE fused cross-entropy:
#   - Fused Triton FP8 LM Head (26.8% of MoE FLOPs!)
#   - 3:1 Sliding Window Attention (W=1024 & W=512)
#   - Fine-grained 32x512 k=3 (25% MLP, 3.45B, 4960 combos) & 16x768 k=2 / k=3
#   - GQA 16:4 + Tied Embeddings + Phase-1 seq=2048 (mbs=8)
#   - PP=2 (<32 GB bubble-halving!) & PP=4 (8884/7885 32 GB!)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

OUT_DIR="$HOME/projects/puro/results/s5_speed_clean_${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"
echo "=== Sprint #5 Clean Frontier Speed Matrix node=$(hostname) job=${SLURM_JOB_ID} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed -n '1p'
date

echo ">>> [0] Single-Pass Fused Triton FP8 LM Head Micro-Benchmark (1 GPU) <<<"
python3 fast_moe/fp8_lm_head.py | tee "$OUT_DIR/fp8_lm_head_unit.log"

IDX=0
run_case() {
  local tag="$1"
  local pp="$2"
  local mbs="$3"
  local gbs="$4"
  local seq="$5"
  local kvg="$6"
  local untie="$7"
  local fmoe="$8"
  local fmoe_fp8="$9"
  local fp8_lm="${10}"
  shift 10
  IDX=$((IDX + 1))
  local logf="$OUT_DIR/${tag}.log"
  local port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
  echo ">>> [$IDX] $tag (PP=$pp mbs=$mbs gbs=$gbs seq=$seq kvg=$kvg untie=$untie fmoe=$fmoe fp8=$fmoe_fp8 fp8_lm=$fp8_lm) <<<"
  if (
    export NGPU=4 PP_SIZE="$pp" MICRO_BATCH="$mbs" GLOBAL_BATCH="$gbs" SEQ_LEN="$seq"
    export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS="$kvg" KV_CHANNELS=128 UNTIE_EMBED="$untie"
    export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
    export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
    export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
    export TRAIN_SAMPLES=$((10 * gbs)) WARMUP_SAMPLES=$((2 * gbs))
    export LR=0.005 MIN_LR=1e-5 LR_DECAY_STYLE=linear MUON_LR_MULT=3.5
    export PRECISION=fp8 EVAL_INTERVAL=1000 EVAL_ITERS=1 NO_SAVE=1
    export FAST_MOE="$fmoe"
    export PURO_FAST_MOE_FP8="$fmoe_fp8"
    export PURO_MOE_TOPK_SCALE=2.5
    export PURO_FP8_LM_HEAD="$fp8_lm"
    unset PURO_CHUNKED_LM_CE || true
    export MASTER_PORT="$port"
    export RUN_DIR="/tmp/s5_clean_${SLURM_JOB_ID}_${tag}"
    mkdir -p "$RUN_DIR"
    bash scripts/run_proxy.sh --timing-log-level 0 --seed 42 "$@"
    rm -rf "$RUN_DIR"
  ) >"$logf" 2>&1; then
    python3 - "$tag" "$logf" <<'PY'
import re, sys
tag, logf = sys.argv[1], sys.argv[2]
txt = open(logf, errors="ignore").read()
times = [float(x) for x in re.findall(r"elapsed time per iteration \(ms\):\s*([0-9.]+)", txt)]
per_rank = {}
for m in re.finditer(r"\[Rank\s+(\d+)\].*?max allocated:\s*([0-9.]+)", txt):
    r, gb = int(m.group(1)), float(m.group(2)) / 1024.0
    per_rank[r] = max(per_rank.get(r, 0.0), gb)
mems = [float(x)/1024.0 for x in re.findall(r"max allocated:\s*([0-9.]+)", txt)]
ss = times[3:] if len(times) > 4 else times
med = sorted(ss)[len(ss)//2] if ss else -1.0
peak = max(mems) if mems else -1.0
nan = ("nan" in txt.lower() and "loss: nan" in txt.lower())
print(f"  [PASS] {tag:34s} | iter={med:7.1f} ms | peak={peak:5.2f} GB | ranks={ {k: round(v,2) for k,v in sorted(per_rank.items())} } | nan={nan}")
PY
  else
    echo "  [FAIL] $tag (tail below):"
    tail -n 10 "$logf"
  fi
}

MOE16_K2=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
MOE16_K3=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
MOE32_512_K3=(--num-experts 32 --moe-ffn-hidden-size 512 --moe-router-topk 3 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
SWA1024=(--window-size 1024,0 --window-attn-skip-freq 4)
SWA512=(--window-size 512,0 --window-attn-skip-freq 4)

# === PART A: Real GBS=256 (16 microbatches/rank -> realistic optimizer amortization!) ===
run_case "01_g256_dense_base"           1 4 256 4096 8 1 0 0 0
run_case "02_g256_16x768_k3"            1 4 256 4096 8 1 1 0 0 "${MOE16_K3[@]}"
run_case "03_g256_16x768_k2"            1 4 256 4096 8 1 1 0 0 "${MOE16_K2[@]}"
run_case "04_g256_32x512_k3"            1 4 256 4096 8 1 1 0 0 "${MOE32_512_K3[@]}"
run_case "05_g256_k2_fp8lm"             1 4 256 4096 8 1 1 0 1 "${MOE16_K2[@]}"
run_case "06_g256_k2_swa1024_gqa4_fp8lm" 1 4 256 4096 4 0 1 0 1 "${MOE16_K2[@]}" "${SWA1024[@]}"
run_case "07_g256_k3_swa1024_gqa4_fp8lm" 1 4 256 4096 4 0 1 0 1 "${MOE16_K3[@]}" "${SWA1024[@]}"
run_case "08_g256_32x512k3_6in1"        1 4 256 4096 4 0 1 0 1 "${MOE32_512_K3[@]}" "${SWA1024[@]}"
run_case "09_g256_k2_6in1_swa512"       1 4 256 4096 4 0 1 0 1 "${MOE16_K2[@]}" "${SWA512[@]}"
run_case "10_g512_k2_6in1_seq2048_m8"   1 8 512 2048 4 0 1 0 1 "${MOE16_K2[@]}" "${SWA1024[@]}"

# === PART B: PP=2 (<32 GB Bubble-Halving!) & PP=4 (32 GB RTX 5090 Check!) ===
run_case "11_pp2_dense_15_13"           2 2 64 4096 8 1 0 0 0 --pipeline-model-parallel-layout 'Et*15|t*13L'
run_case "12_pp2_k2_6in1_14_14"         2 2 64 4096 4 0 1 0 1 "${MOE16_K2[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*14|t*14L'
run_case "13_pp2_k3_6in1_14_14"         2 2 64 4096 4 0 1 0 1 "${MOE16_K3[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*14|t*14L'
run_case "14_pp2_32x512k3_6in1_14_14"   2 2 64 4096 4 0 1 0 1 "${MOE32_512_K3[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*14|t*14L'
run_case "15_pp4_dense_9991"            4 2 64 4096 8 1 0 0 0 --pipeline-model-parallel-layout 'Et*9|t*9|t*9|tL'
run_case "16_pp4_k2_6in1_8884"          4 2 64 4096 4 0 1 0 1 "${MOE16_K2[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*8|t*8|t*8|t*4L'
run_case "17_pp4_k3_6in1_7885"          4 2 64 4096 4 0 1 0 1 "${MOE16_K3[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*7|t*8|t*8|t*5L'
run_case "18_pp4_32x512k3_6in1_7885"    4 2 64 4096 4 0 1 0 1 "${MOE32_512_K3[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*7|t*8|t*8|t*5L'

python3 - "$OUT_DIR" <<'PY'
import json, re, sys
from pathlib import Path
out = Path(sys.argv[1])
res = {}
for p in sorted(out.glob("*.log")):
    if p.name.endswith("_unit.log"):
        continue
    tag = p.stem
    txt = p.read_text(errors="ignore")
    times = [float(x) for x in re.findall(r"elapsed time per iteration \(ms\):\s*([0-9.]+)", txt)]
    per_rank = {}
    for m in re.finditer(r"\[Rank\s+(\d+)\].*?max allocated:\s*([0-9.]+)", txt):
        r, gb = int(m.group(1)), float(m.group(2)) / 1024.0
        per_rank[str(r)] = round(max(per_rank.get(str(r), 0.0), gb), 2)
    mems = [float(x)/1024.0 for x in re.findall(r"max allocated:\s*([0-9.]+)", txt)]
    ss = times[3:] if len(times) > 4 else times
    med = round(sorted(ss)[len(ss)//2], 1) if ss else None
    peak = round(max(mems), 2) if mems else None
    res[tag] = {"iter_ms": med, "peak_gb": peak, "per_rank_gb": per_rank}
(out / "summary.json").write_text(json.dumps(res, indent=2))
print("=== CLEAN FRONTIER SUMMARY ===", out / "summary.json")
print(json.dumps(res, indent=2))
PY
date
