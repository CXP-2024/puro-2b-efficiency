#!/usr/bin/env bash
#SBATCH --job-name=s5-te-fp8lm
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=00:15:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Quick 8-min verification of native TEColumnParallelLinear FP8 LM Head (PURO_TE_FP8_LM_HEAD=1)
# across PP=1 GBS=256, PP=2 (<32 GB!), and PP=4 (<32 GB!) on 4xH100!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

OUT_DIR="$HOME/projects/puro/results/s5_te_fp8lm_${SLURM_JOB_ID}"
mkdir -p "$OUT_DIR"
echo "=== Sprint #5 Native TE FP8 LM Head Verification node=$(hostname) job=${SLURM_JOB_ID} ==="
date

IDX=0
run_case() {
  local tag="$1" pp="$2" mbs="$3" gbs="$4" seq="$5" kvg="$6" untie="$7" fmoe="$8" te_lm="$9"
  shift 9
  IDX=$((IDX + 1))
  local logf="$OUT_DIR/${tag}.log"
  local port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
  echo ">>> [$IDX] $tag (PP=$pp mbs=$mbs gbs=$gbs seq=$seq kvg=$kvg untie=$untie fmoe=$fmoe te_lm=$te_lm) <<<"
  if (
    export NGPU=4 PP_SIZE="$pp" MICRO_BATCH="$mbs" GLOBAL_BATCH="$gbs" SEQ_LEN="$seq"
    export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS="$kvg" KV_CHANNELS=128 UNTIE_EMBED="$untie"
    export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
    export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
    export STRIPE_SHUFFLE=128 PURO_STRIPE_SEED=42
    export TRAIN_SAMPLES=$((10 * gbs)) WARMUP_SAMPLES=$((2 * gbs))
    export LR=0.005 MIN_LR=1e-5 LR_DECAY_STYLE=linear MUON_LR_MULT=3.5
    export PRECISION=fp8 EVAL_INTERVAL=1000 EVAL_ITERS=1 NO_SAVE=1
    export FAST_MOE="$fmoe" PURO_FAST_MOE_FP8=0 PURO_MOE_TOPK_SCALE=2.5
    export PURO_TE_FP8_LM_HEAD="$te_lm"
    unset PURO_FP8_LM_HEAD PURO_CHUNKED_LM_CE || true
    export MASTER_PORT="$port"
    export RUN_DIR="/tmp/s5_te_${SLURM_JOB_ID}_${tag}"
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
    tail -n 12 "$logf"
  fi
}

MOE16_K2=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
MOE16_K3=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
MOE32_512_K3=(--num-experts 32 --moe-ffn-hidden-size 512 --moe-router-topk 3 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
SWA1024=(--window-size 1024,0 --window-attn-skip-freq 4)
SWA512=(--window-size 512,0 --window-attn-skip-freq 4)

run_case "01_g256_dense_base"           1 4 256 4096 8 1 0 0
run_case "02_g256_k2_te_fp8lm_only"     1 4 256 4096 8 1 1 1 "${MOE16_K2[@]}"
run_case "03_g256_k2_6in1_te_swa1024"   1 4 256 4096 4 0 1 1 "${MOE16_K2[@]}" "${SWA1024[@]}"
run_case "04_g256_k2_6in1_te_swa512"    1 4 256 4096 4 0 1 1 "${MOE16_K2[@]}" "${SWA512[@]}"
run_case "05_g256_k3_6in1_te_swa1024"   1 4 256 4096 4 0 1 1 "${MOE16_K3[@]}" "${SWA1024[@]}"
run_case "06_g256_32x512k3_6in1_te"     1 4 256 4096 4 0 1 1 "${MOE32_512_K3[@]}" "${SWA1024[@]}"
run_case "07_g256_k2_6in1_te_seq2048"   1 4 512 2048 4 0 1 1 "${MOE16_K2[@]}" "${SWA1024[@]}"
run_case "08_pp2_k2_6in1_te_14_14"      2 2 64  4096 4 0 1 1 "${MOE16_K2[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*14|t*14L'
run_case "09_pp2_k3_6in1_te_14_14"      2 2 64  4096 4 0 1 1 "${MOE16_K3[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*14|t*14L'
run_case "10_pp4_k2_6in1_te_8884"       4 2 64  4096 4 0 1 1 "${MOE16_K2[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*8|t*8|t*8|t*4L'
run_case "11_pp4_k3_6in1_te_7885"       4 2 64  4096 4 0 1 1 "${MOE16_K3[@]}" "${SWA1024[@]}" --pipeline-model-parallel-layout 'Et*7|t*8|t*8|t*5L'

python3 - "$OUT_DIR" <<'PY'
import json, re, sys
from pathlib import Path
out = Path(sys.argv[1])
res = {}
for p in sorted(out.glob("*.log")):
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
print("=== TE FP8 LM HEAD SUMMARY ===")
print(json.dumps(res, indent=2))
PY
date
