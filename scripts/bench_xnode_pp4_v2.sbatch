#!/usr/bin/env bash
#SBATCH --job-name=s7-xnode-pp4
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:25:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #7 Cross-Node PP=4 + High-GBS Overlap Audit (2 Nodes x 2 GPUs = 4 GPUs)!
# Closes ALL remaining RTX 5090 systems questions across 2 real machines:
#   1. Official Dense PP=4 vs k=2 5-in-1 PP=4 (real multi-node wall-clock speedup!)
#   2. Engram PP=4 middle-stage verification (L14 on stage 1/2, strict assert!)
#   3. Fused Triton 1/sqrt(D) Block AttnRes real 28L wall-clock tax on True-2B!
#   4. Subsampled 25% Mix-MTP-1 vs Full 100% MTP-1 real PP=4 VRAM (alloc & reserved) & speed!
#   5. Ultimate Puro-Next++ (all 5 frontier levers combined) < 32 GB check!
#   6. High-GBS (GBS=256) PP=2 vs PP=4 DP-AllReduce overlap check!
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

LOG_DIR="results/sys_xnode_pp4_${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
NODES_LIST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')
echo "=== Sprint 7 Cross-Node PP=4 & High-GBS Audit | nodes=${NODES_LIST} master=${MASTER_ADDR} job=${SLURM_JOB_ID} ==="
date

K2_ARGS="--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32"
K3_ARGS="--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32"
SHK2_ARGS="--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32"
SWA_ARGS="--window-size 1024,0 --window-attn-skip-freq 4"
MTP1_ARGS="--mtp-num-layers 1 --mtp-loss-scaling-factor 0.1"

run_xnode() {
  local name="$1" pp="$2" qg="$3" fmoe="$4" scale="$5" engram="$6" attnres="$7" mtp_sub="$8" gbs="$9" layout="${10}" extra="${11}"
  local port=$((29500 + (RANDOM % 2000)))
  local out="${LOG_DIR}/${name}.log"
  local ts=$((gbs * 6))
  local ws=$((gbs * 2))
  echo ">>> XNODE CASE: ${name} | pp=${pp} qg=${qg} engr=${engram} atnr=${attnres} mtp_sub=${mtp_sub} gbs=${gbs} layout=${layout}"
  srun --nodes=2 --ntasks=2 --ntasks-per-node=1 bash -c "
    set -euo pipefail
    source ~/venvs/puro/env.sh
    cd ~/projects/puro
    export NNODES=2 NODE_RANK=\$SLURM_NODEID NGPU=2
    export MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${port}
    export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
    export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
    export RUN_DIR=\$HOME/projects/puro/runs/s7_xnode_pp4_${SLURM_JOB_ID}/${name}
    export STRIPE_SHUFFLE=128
    export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=${qg} KV_CHANNELS=128 UNTIE_EMBED=1
    export SEQ_LEN=4096 MICRO_BATCH=2 GLOBAL_BATCH=${gbs}
    export TRAIN_SAMPLES=${ts} WARMUP_SAMPLES=${ws}
    export LR=0.005 MIN_LR=0.0005 LR_DECAY_STYLE=power MUON_LR_MULT=3.5
    export PRECISION=fp8 PP_SIZE=${pp} FAST_MOE=${fmoe} NO_SAVE=1 EVAL_INTERVAL=1000 EVAL_ITERS=1
    export PURO_MOE_TOPK_SCALE=${scale} PURO_TE_FP8_LM_HEAD=0 PURO_NVFP4_SIM=0
    export PURO_ENGRAM=${engram} PURO_ENGRAM_LAYERS=2,14 PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64
    export PURO_BLOCK_ATTNRES=${attnres} PURO_ATTNRES_SQRT_SCALE=1 PURO_ATTNRES_TRITON=1 PURO_ATTNRES_BLOCKS=8
    export PURO_MTP_SUBSAMPLE=${mtp_sub} PURO_MTP_SUBSAMPLE_MODE=mix
    bash scripts/run_proxy.sh \
      --pipeline-model-parallel-layout '${layout}' \
      --use-tp-pp-dp-mapping --log-memory-to-tensorboard --timing-log-level 1 --seed 42 --num-workers 2 ${extra}
  " >"$out" 2>&1 && echo "  STATUS=OK" || { echo "  STATUS=FAILED"; tail -n 12 "$out"; }
  grep -E "elapsed time per iteration|max allocated" "$out" | tail -n 6 || true
}

run_xnode "01_pp4_dense_9991"          4 8 0 2.5 0 0 1.0  64  'Et*9|t*9|t*9|tL'   ""
run_xnode "02_pp4_k2_5in1_8884"        4 4 1 2.5 0 0 1.0  64  'Et*8|t*8|t*8|t*4L' "${K2_ARGS} ${SWA_ARGS}"
run_xnode "03_pp4_lean_pn_7885"        4 4 1 2.0 1 0 1.0  64  'Et*7|t*8|t*8|t*5L' "${SHK2_ARGS} ${SWA_ARGS}"
run_xnode "04_pp4_lean_pn_trit_atnr"   4 4 1 2.0 1 1 1.0  64  'Et*7|t*8|t*8|t*5L' "${SHK2_ARGS} ${SWA_ARGS}"
run_xnode "05_pp4_pn_mtp100_8884"      4 4 1 2.0 1 0 1.0  64  'Et*8|t*8|t*8|t*4L' "${SHK2_ARGS} ${SWA_ARGS} ${MTP1_ARGS}"
run_xnode "06_pp4_pn_submtp25_8884"    4 4 1 2.0 1 0 0.25 64  'Et*8|t*8|t*8|t*4L' "${SHK2_ARGS} ${SWA_ARGS} ${MTP1_ARGS}"
run_xnode "07_pp4_puronext_pp_8884"    4 4 1 2.0 1 1 0.25 64  'Et*8|t*8|t*8|t*4L' "${SHK2_ARGS} ${SWA_ARGS} ${MTP1_ARGS}"
run_xnode "08_pp4_k3_5in1_gbs256"      4 4 1 2.5 0 0 1.0  256 'Et*7|t*8|t*8|t*5L' "${K3_ARGS} ${SWA_ARGS}"
run_xnode "09_pp2_k3_5in1_gbs256"      2 4 1 2.5 0 0 1.0  256 'Et*14|t*14L'       "${K3_ARGS} ${SWA_ARGS}"

python3 - "$LOG_DIR" << 'PY'
import json, os, re, statistics, sys
d = sys.argv[1]
it_re = re.compile(r"iteration\s+(\d+)/.*?elapsed time per iteration \(ms\):\s*([0-9.]+)")
mem_re = re.compile(r"\[Rank\s+(\d+)\].*?max allocated:\s*([0-9.]+).*?max reserved:\s*([0-9.]+)")
rows, base_ms = {}, None
print("\n| Cross-Node PP=4/High-GBS Case | Status | Median (ms) | vs Dense | Max Alloc (GB) | Max Rsrv (GB) | Per-Rank Alloc |")
print("|---|---|---:|---:|---:|---:|---|")
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".log"): continue
    name = fn[:-4]
    txt = open(os.path.join(d, fn), errors="replace").read()
    steady = [float(m.group(2)) for m in it_re.finditer(txt) if int(m.group(1)) >= 4]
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
        rel = f"{(med / base_ms - 1.0) * 100:+.1f}%" if (base_ms and "gbs256" not in name) else ("gbs256" if "gbs256" in name else "base")
        rm_str = ", ".join(f"R{r}:{v:.1f}" for r, v in sorted(allocs.items()))
        rows[name] = {
            "iter_ms": round(med, 1),
            "max_alloc_gb": round(pk_a, 2),
            "max_reserved_gb": round(pk_r, 2),
            "per_rank_alloc_gb": {str(r): round(v, 2) for r, v in sorted(allocs.items())},
        }
        print(f"| {name} | OK | {med:.1f} | {rel} | {pk_a:.2f} | {pk_r:.2f} | {rm_str} |")
    else:
        rows[name] = {"status": "FAILED", "max_alloc_gb": round(pk_a, 2), "max_reserved_gb": round(pk_r, 2)}
        print(f"| {name} | FAILED | - | - | {pk_a:.2f} | {pk_r:.2f} | - |")
open(os.path.join(d, "summary.json"), "w").write(json.dumps(rows, indent=2))
print(f"\nSaved {os.path.join(d, 'summary.json')}")
PY
rm -rf "$HOME/projects/puro/runs/s7_xnode_pp4_${SLURM_JOB_ID}"
date
