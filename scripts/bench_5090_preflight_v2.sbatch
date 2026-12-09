#!/usr/bin/env bash
#SBATCH --job-name=s7-5090-prefv2
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=00:28:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #7 Turn-Key 20-Minute RTX 5090 Pre-Flight v2 (Tier-1 + Tier-2 + Ultimate Puro-Next++)!
# Runs on 4 GPUs (exact 1x PP=4 DP=1 OR 2x PP=2 DP=2 mirror of Puro-2B's 96-GPU Phase-2 topology).
# Reports BOTH max allocated AND max reserved VRAM against 32.0 GB RTX 5090 ceiling!
# Verifies:
#   - Engram PP=2 AND PP=4 (middle-stage input_ids fix, zero silent skip!)
#   - Fused Triton 1/sqrt(D) Block AttnRes real 28L step-time overhead (<2% target vs +22.4% eager!)
#   - Subsampled 25% Mix-MTP-1 vs 100% Full MTP-1 real step-time & VRAM savings on PP=2/PP=4
#   - 5090-Friendly Coarse Shared(768) + 8x1536 k=1 (BF16 v3 & FP8 v4.1)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

LOG_DIR="results/sys_5090_prefv2_${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')
echo "=== Sprint 7 RTX 5090 Pre-Flight v2 on $(hostname) (${GPU_NAME}), job=${SLURM_JOB_ID} ==="
date

export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
export STRIPE_SHUFFLE=128
export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 LR=0.005 MIN_LR=0.0005 LR_DECAY_STYLE=power MUON_LR_MULT=3.5
export EVAL_INTERVAL=1000 EVAL_ITERS=1 NO_SAVE=1 NGPU=4
export PURO_TE_FP8_LM_HEAD=0 PURO_NVFP4_SIM=0

K3_ARGS=(
  --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)
SHK2_ARGS=(
  --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2
  --moe-shared-expert-intermediate-size 768
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)
SH8K1_ARGS=(
  --num-experts 8 --moe-ffn-hidden-size 1536 --moe-router-topk 1
  --moe-shared-expert-intermediate-size 768
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)
SWA_ARGS=(--window-size 1024,0 --window-attn-skip-freq 4)
MTP1_ARGS=(--mtp-num-layers 1 --mtp-loss-scaling-factor 0.1)

run_case() {
  local name="$1" pp="$2" qg="$3" fmoe="$4" fmoe_fp8="$5" scale="$6"
  local engram="$7" attnres="$8" mtp_sub="$9" layout="${10}"
  shift 10
  echo ">>> CASE: ${name} | pp=${pp} qg=${qg} fmoe=${fmoe} fp8e=${fmoe_fp8} engr=${engram} atnr=${attnres} mtp_sub=${mtp_sub} layout=${layout}"
  export PP_SIZE="$pp" QUERY_GROUPS="$qg"
  export PRECISION=fp8 FAST_MOE="$fmoe" PURO_FAST_MOE_FP8="$fmoe_fp8" PURO_FAST_MOE_FP8_CACHE=1
  export PURO_MOE_TOPK_SCALE="$scale"
  export PURO_ENGRAM="$engram" PURO_ENGRAM_LAYERS="2,14" PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64
  export PURO_BLOCK_ATTNRES="$attnres" PURO_ATTNRES_SQRT_SCALE=1 PURO_ATTNRES_TRITON=1 PURO_ATTNRES_BLOCKS=8
  export PURO_MTP_SUBSAMPLE="$mtp_sub" PURO_MTP_SUBSAMPLE_MODE="mix"
  export MICRO_BATCH=2 GLOBAL_BATCH=64
  export TRAIN_SAMPLES=$((64 * 7)) WARMUP_SAMPLES=$((64 * 2))
  export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
  export RUN_DIR="$HOME/projects/puro/runs/s7_5090_prefv2_${SLURM_JOB_ID}/${name}"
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
  grep -E "elapsed time per iteration|max allocated" "$out" | tail -n 6 || true
}

# 1-2: Reference Baselines (Official Dense PP=4 & Sprint #5 Tier-1 Champ PP=2)
run_case "01_pp4_dense_9991"          4 8 0 0 2.5 0 0 1.0 'Et*9|t*9|t*9|tL'
run_case "02_pp2_s5_k3_5in1"          2 4 1 0 2.5 0 0 1.0 'Et*14|t*14L'        "${K3_ARGS[@]}"   "${SWA_ARGS[@]}"

# 3-5: Lean Puro-Next (Shared+k2 + Engram + 5-in-1) on PP=2 & PP=4 (Engram middle-stage verify!) + Fused Triton AttnRes!
run_case "03_pp2_lean_puronext"       2 4 1 0 2.0 1 0 1.0 'Et*14|t*14L'        "${SHK2_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "04_pp4_lean_puronext"       4 4 1 0 2.0 1 0 1.0 'Et*7|t*8|t*8|t*5L'  "${SHK2_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "05_pp2_lean_pn_trit_atnr"   2 4 1 0 2.0 1 1 1.0 'Et*14|t*14L'        "${SHK2_ARGS[@]}" "${SWA_ARGS[@]}"

# 6-8: Full 100% MTP-1 vs Subsampled 25% Mix-MTP-1 on Asymmetric PP=2 ('Et*16|t*12mL') & PP=4 ('Et*8|t*8|t*8|t*4mL')!
run_case "06_pp2_pn_mtp100_16_12"     2 4 1 0 2.0 1 0 1.0  'Et*16|t*12mL'       "${SHK2_ARGS[@]}" "${SWA_ARGS[@]}" "${MTP1_ARGS[@]}"
run_case "07_pp2_pn_submtp25_16_12"   2 4 1 0 2.0 1 0 0.25 'Et*16|t*12mL'       "${SHK2_ARGS[@]}" "${SWA_ARGS[@]}" "${MTP1_ARGS[@]}"
run_case "08_pp4_pn_submtp25_8884"    4 4 1 0 2.0 1 0 0.25 'Et*8|t*8|t*8|t*4mL' "${SHK2_ARGS[@]}" "${SWA_ARGS[@]}" "${MTP1_ARGS[@]}"

# 9-10: 5090-Friendly Coarse MoE Shared(768) + 8x1536 k=1 (BF16 v3 & FP8 v4.1)
run_case "09_pp2_coarse_sh8k1_v3"     2 4 1 0 2.0 1 0 1.0 'Et*14|t*14L'        "${SH8K1_ARGS[@]}" "${SWA_ARGS[@]}"
run_case "10_pp2_coarse_sh8k1_v4fp8"  2 4 1 1 2.0 1 0 1.0 'Et*14|t*14L'        "${SH8K1_ARGS[@]}" "${SWA_ARGS[@]}"

# 11: Ultimate Puro-Next++ (Shared+k2 + Engram + Fused Triton AttnRes + 25% Mix-MTP-1 + 5-in-1) on PP=2!
run_case "11_pp2_puronext_pp_16_12"   2 4 1 0 2.0 1 1 0.25 'Et*16|t*12mL'       "${SHK2_ARGS[@]}" "${SWA_ARGS[@]}" "${MTP1_ARGS[@]}"

python3 - "$LOG_DIR" << 'PY'
import json, os, re, statistics, sys
d = sys.argv[1]
it_re = re.compile(r"iteration\s+(\d+)/.*?elapsed time per iteration \(ms\):\s*([0-9.]+)")
mem_re = re.compile(r"\[Rank\s+(\d+)\].*?max allocated:\s*([0-9.]+).*?max reserved:\s*([0-9.]+)")
rows = {}
base_ms = None
print("\n| Case | Status | Median (ms) | vs Dense | Max Alloc (GB) | Max Rsrv (GB) | 32G Safe? | Per-Rank Alloc |")
print("|---|---|---:|---:|---:|---:|:---:|---|")
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".log"): continue
    name = fn[:-4]
    txt = open(os.path.join(d, fn), errors="replace").read()
    its = [(int(m.group(1)), float(m.group(2))) for m in it_re.finditer(txt)]
    steady = [x[1] for x in its if x[0] >= 4]
    allocs, rsrvs = {}, {}
    for m in mem_re.finditer(txt):
        r, a, rv = int(m.group(1)), float(m.group(2))/1024.0, float(m.group(3))/1024.0
        allocs[r] = max(allocs.get(r, 0.0), a)
        rsrvs[r] = max(rsrvs.get(r, 0.0), rv)
    pk_a = max(allocs.values()) if allocs else 0.0
    pk_r = max(rsrvs.values()) if rsrvs else 0.0
    if steady:
        med = statistics.median(steady)
        if name.startswith("01_pp4_dense"): base_ms = med
        rel = f"{(med / base_ms - 1.0) * 100:+.1f}%" if base_ms else "base"
        safe = "YES" if pk_r < 32.0 else ("ALLOC-OK" if pk_a < 31.0 else "NO (>32G)")
        rm_str = ", ".join(f"R{r}:{v:.1f}" for r, v in sorted(allocs.items()))
        rows[name] = {
            "iter_ms": round(med, 1),
            "vs_dense_pct": round((med / base_ms - 1.0) * 100, 2) if base_ms else 0.0,
            "max_alloc_gb": round(pk_a, 2),
            "max_reserved_gb": round(pk_r, 2),
            "per_rank_alloc_gb": {str(r): round(v, 2) for r, v in sorted(allocs.items())},
            "per_rank_rsrv_gb": {str(r): round(v, 2) for r, v in sorted(rsrvs.items())},
        }
        print(f"| {name} | OK | {med:.1f} | {rel} | {pk_a:.2f} | {pk_r:.2f} | {safe} | {rm_str} |")
    else:
        rows[name] = {"status": "FAILED", "max_alloc_gb": round(pk_a, 2), "max_reserved_gb": round(pk_r, 2)}
        print(f"| {name} | FAILED | - | - | {pk_a:.2f} | {pk_r:.2f} | FAIL | - |")
open(os.path.join(d, "summary.json"), "w").write(json.dumps(rows, indent=2))
print(f"\nSaved {os.path.join(d, 'summary.json')}")
PY
rm -rf "$HOME/projects/puro/runs/s7_5090_prefv2_${SLURM_JOB_ID}"
date
