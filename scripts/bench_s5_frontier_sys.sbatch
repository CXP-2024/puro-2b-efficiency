#!/usr/bin/env bash
#SBATCH --job-name=s5-frontier-sys
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #5 Frontier Systems & Architecture Matrix (4xH100, 28 min preemption-safe burst):
# Tests EVERY untapped compute lever beyond Sprint #4:
#   - 3:1 Sliding Window Attention (W=1024 & W=512 via native --window-size & --window-attn-skip-freq 4)
#   - Zero-Materialization Chunked LM Head + CE (BF16 & Rowwise FP8) -> massive VRAM cut & PP=2 unlock!
#   - Fine-grained / 4x-capacity 32-expert MoE: 32x512 k=3 (25% MLP, 3.45B) & 32x768 k=2 (25% MLP, 5.20B)
#   - GQA 16:4 (halved KV heads), Tied Embeddings, Phase-1 seq=2048 (mbs=4)
#   - PP=1 (4xH100 speed), PP=2 (<32GB 5090 bubble-halving check!), PP=4 (8884/7885 5090 VRAM check!)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

OUT_DIR="$HOME/projects/puro/results/s5_frontier_sys_${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"
echo "=== Sprint #5 Frontier Systems Matrix node=$(hostname) job=${SLURM_JOB_ID} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed -n '1p'
date

echo ">>> [0/1] Chunked LM Head + CE Unit Verification & Speed Micro-Test (1 GPU) <<<"
python3 fast_moe/chunked_ce.py | tee "$OUT_DIR/chunked_ce_unit.log"

BASE_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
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
  local chunk_ce="${10}"
  shift 10
  IDX=$((IDX + 1))
  local logf="$OUT_DIR/${tag}.log"
  echo ">>> [$IDX] $tag (PP=$pp mbs=$mbs gbs=$gbs seq=$seq kvg=$kvg untie=$untie fmoe=$fmoe fp8=$fmoe_fp8 ce=$chunk_ce) <<<"
  if (
    export NGPU=4 PP_SIZE="$pp" MICRO_BATCH="$mbs" GLOBAL_BATCH="$gbs" SEQ_LEN="$seq"
    export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS="$kvg" KV_CHANNELS=128 UNTIE_EMBED="$untie"
    export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
    export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
    export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
    export TRAIN_SAMPLES=$((14 * gbs)) WARMUP_SAMPLES=$((2 * gbs))
    export LR=0.005 MIN_LR=1e-5 LR_DECAY_STYLE=linear MUON_LR_MULT=3.5
    export PRECISION=fp8 EVAL_INTERVAL=1000 EVAL_ITERS=1 NO_SAVE=1
    export FAST_MOE="$fmoe"
    export PURO_FAST_MOE_FP8="$fmoe_fp8"
    export PURO_MOE_TOPK_SCALE=2.5
    if [ "$chunk_ce" != "0" ]; then
      export PURO_CHUNKED_LM_CE="$chunk_ce"
    else
      unset PURO_CHUNKED_LM_CE || true
    fi
    export MASTER_PORT=$((BASE_PORT + IDX))
    export RUN_DIR="/tmp/s5_sys_${SLURM_JOB_ID}_${tag}"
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
ss = times[4:] if len(times) > 5 else times
med = sorted(ss)[len(ss)//2] if ss else -1.0
peak = max(mems) if mems else -1.0
nan = ("nan" in txt.lower() and "loss: nan" in txt.lower())
print(f"  [PASS] {tag:34s} | iter={med:7.1f} ms | peak={peak:5.2f} GB | ranks={ {k: round(v,2) for k,v in sorted(per_rank.items())} } | nan={nan}")
PY
  else
    echo "  [FAIL] $tag (tail below):"
    tail -n 12 "$logf"
  fi
}

MOE16_K2=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
MOE16_K3=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
MOE32_512_K3=(--num-experts 32 --moe-ffn-hidden-size 512 --moe-router-topk 3 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
MOE32_768_K2=(--num-experts 32 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
SWA1024=(--window-size 1024,0 --window-attn-skip-freq 4)
SWA512=(--window-size 512,0 --window-attn-skip-freq 4)

# === PART A: PP=1 (4xH100 DP=4, GBS=64 -> 4 mbs/rank) True Compute Speedup Matrix ===
run_case "01_pp1_dense_base"           1 4 64 4096 8 1 0 0 0
run_case "02_pp1_16x768_k3_base"       1 4 64 4096 8 1 1 0 0   "${MOE16_K3[@]}"
run_case "03_pp1_16x768_k2_base"       1 4 64 4096 8 1 1 0 0   "${MOE16_K2[@]}"
run_case "04_pp1_32x512_k3_v3"         1 4 64 4096 8 1 1 0 0   "${MOE32_512_K3[@]}"
run_case "05_pp1_32x768_k2_v3"         1 4 64 4096 8 1 1 0 0   "${MOE32_768_K2[@]}"
run_case "06_pp1_k2_swa1024"           1 4 64 4096 8 1 1 0 0   "${MOE16_K2[@]}" "${SWA1024[@]}"
run_case "07_pp1_k2_swa512"            1 4 64 4096 8 1 1 0 0   "${MOE16_K2[@]}" "${SWA512[@]}"
run_case "08_pp1_k2_ce_bf16"           1 4 64 4096 8 1 1 0 bf16 "${MOE16_K2[@]}"
run_case "09_pp1_k2_ce_fp8"            1 4 64 4096 8 1 1 0 fp8  "${MOE16_K2[@]}"
run_case "10_pp1_k2_swa1024_gqa4_fp8ce" 1 4 64 4096 4 0 1 0 fp8 "${MOE16_K2[@]}" "${SWA1024[@]}"
run_case "11_pp1_32x512k3_6in1_fp8ce"  1 4 64 4096 4 0 1 0 fp8 "${MOE32_512_K3[@]}" "${SWA1024[@]}"
run_case "12_pp1_k2_seq2048_m8_fp8ce"  1 8 128 2048 4 0 1 0 fp8 "${MOE16_K2[@]}" "${SWA1024[@]}"

# === PART B: PP=2 (<32 GB RTX 5090 Bubble-Halving Check!) & PP=4 32 GB Check ===
run_case "13_pp2_dense_base"           2 2 64 4096 8 1 0 0 0   --pipeline-model-parallel-layout 'Et*15|t*13L'
run_case "14_pp2_k2_6in1_fp8ce_tied"   2 2 64 4096 4 0 1 0 fp8 "${MOE16_K2[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*14|t*14L'
run_case "15_pp2_32x512k3_6in1_fp8ce"  2 2 64 4096 4 0 1 0 fp8 "${MOE32_512_K3[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*14|t*14L'
run_case "16_pp4_dense_9991"           4 2 64 4096 8 1 0 0 0   --pipeline-model-parallel-layout 'Et*9|t*9|t*9|tL'
run_case "17_pp4_k2_6in1_8884_fp8ce"   4 2 64 4096 4 0 1 0 fp8 "${MOE16_K2[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*8|t*8|t*8|t*4L'
run_case "18_pp4_32x512k3_6in1_7885"   4 2 64 4096 4 0 1 0 fp8 "${MOE32_512_K3[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*7|t*8|t*8|t*5L'

python3 - "$OUT_DIR" <<'PY'
import json, re, sys
from pathlib import Path
out = Path(sys.argv[1])
res = {}
for p in sorted(out.glob("*.log")):
    if p.name == "chunked_ce_unit.log":
        continue
    tag = p.stem
    txt = p.read_text(errors="ignore")
    times = [float(x) for x in re.findall(r"elapsed time per iteration \(ms\):\s*([0-9.]+)", txt)]
    per_rank = {}
    for m in re.finditer(r"\[Rank\s+(\d+)\].*?max allocated:\s*([0-9.]+)", txt):
        r, gb = int(m.group(1)), float(m.group(2)) / 1024.0
        per_rank[str(r)] = round(max(per_rank.get(str(r), 0.0), gb), 2)
    mems = [float(x)/1024.0 for x in re.findall(r"max allocated:\s*([0-9.]+)", txt)]
    ss = times[4:] if len(times) > 5 else times
    med = round(sorted(ss)[len(ss)//2], 1) if ss else None
    peak = round(max(mems), 2) if mems else None
    res[tag] = {"iter_ms": med, "peak_gb": peak, "per_rank_gb": per_rank}
(out / "summary.json").write_text(json.dumps(res, indent=2))
print("=== SUMMARY JSON WRITTEN ===", out / "summary.json")
print(json.dumps(res, indent=2))
PY
date
