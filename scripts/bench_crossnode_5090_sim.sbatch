#!/usr/bin/env bash
#SBATCH --job-name=s7-xnode-5090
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
# Sprint #7 Cross-Node Multi-Machine Communication Audit (2 Nodes x 2 GPUs = 4 GPUs)!
# Uses the exact same run_proxy.sh recipe as bench_5090_preflight_v2.sbatch so we can
# directly compare Single-Node NVLink (4g) vs Cross-Node Network (2x2g) for:
#   - 2.0B Dense vs 3.1B MoE (how much does 1.55x larger DP AllReduce cost across nodes?)
#   - PP=4 (cross-node P2P!) vs PP=2 (cross-node DP AllReduce, intra-node PP P2P!)
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

LOG_DIR="results/sys_xnode_5090_${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
NODES_LIST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')
echo "=== Sprint 7 Cross-Node 2x2G Communication Audit | nodes=${NODES_LIST} master=${MASTER_ADDR} job=${SLURM_JOB_ID} ==="
date

K3_ARGS="--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32"
SHK2_ARGS="--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32"
SH8K1_ARGS="--num-experts 8 --moe-ffn-hidden-size 1536 --moe-router-topk 1 --moe-shared-expert-intermediate-size 768 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32"
SWA_ARGS="--window-size 1024,0 --window-attn-skip-freq 4"

run_xnode() {
  local name="$1" pp="$2" qg="$3" fmoe="$4" scale="$5" engram="$6" layout="$7" extra="$8"
  local port=$((29500 + (RANDOM % 2000)))
  local out="${LOG_DIR}/${name}.log"
  echo ">>> XNODE CASE: ${name} | pp=${pp} qg=${qg} fmoe=${fmoe} engr=${engram} layout=${layout} port=${port}"
  srun --nodes=2 --ntasks=2 --ntasks-per-node=1 bash -c "
    set -euo pipefail
    source ~/venvs/puro/env.sh
    cd ~/projects/puro
    export NNODES=2 NODE_RANK=\$SLURM_NODEID NGPU=2
    export MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${port}
    export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1
    export VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1
    export RUN_DIR=\$HOME/projects/puro/runs/s7_xnode_${SLURM_JOB_ID}/${name}
    export STRIPE_SHUFFLE=128
    export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=${qg} KV_CHANNELS=128 UNTIE_EMBED=1
    export SEQ_LEN=4096 MICRO_BATCH=2 GLOBAL_BATCH=64
    export TRAIN_SAMPLES=448 WARMUP_SAMPLES=128
    export LR=0.005 MIN_LR=0.0005 LR_DECAY_STYLE=power MUON_LR_MULT=3.5
    export PRECISION=fp8 PP_SIZE=${pp} FAST_MOE=${fmoe} NO_SAVE=1 EVAL_INTERVAL=1000 EVAL_ITERS=1
    export PURO_MOE_TOPK_SCALE=${scale} PURO_TE_FP8_LM_HEAD=0 PURO_NVFP4_SIM=0 PURO_BLOCK_ATTNRES=0
    export PURO_ENGRAM=${engram} PURO_ENGRAM_LAYERS=2,14 PURO_ENGRAM_TABLE_SIZE=65536 PURO_ENGRAM_HEAD_DIM=64
    bash scripts/run_proxy.sh \
      --pipeline-model-parallel-layout '${layout}' \
      --use-tp-pp-dp-mapping --log-memory-to-tensorboard --timing-log-level 1 --seed 42 --num-workers 2 ${extra}
  " >"$out" 2>&1 && echo "  STATUS=OK" || { echo "  STATUS=FAILED"; tail -n 12 "$out"; }
  grep -E "elapsed time per iteration|max allocated" "$out" | tail -n 6 || true
}

run_xnode "01_xnode_pp4_dense_9991"    4 8 0 2.5 0 'Et*9|t*9|t*9|tL'   ""
run_xnode "02_xnode_pp2_dense_1414"    2 8 0 2.5 0 'Et*14|t*14L'       ""
run_xnode "03_xnode_pp4_k3_5in1_7885"  4 4 1 2.5 0 'Et*7|t*8|t*8|t*5L' "${K3_ARGS} ${SWA_ARGS}"
run_xnode "04_xnode_pp2_k3_5in1_1414"  2 4 1 2.5 0 'Et*14|t*14L'       "${K3_ARGS} ${SWA_ARGS}"
run_xnode "05_xnode_pp2_lean_pn_1414"  2 4 1 2.0 1 'Et*14|t*14L'       "${SHK2_ARGS} ${SWA_ARGS}"
run_xnode "06_xnode_pp2_sh8k1_1414"    2 4 1 2.0 1 'Et*14|t*14L'       "${SH8K1_ARGS} ${SWA_ARGS}"

python3 - "$LOG_DIR" << 'PY'
import json, os, re, statistics, sys
d = sys.argv[1]
it_re = re.compile(r"iteration\s+(\d+)/.*?elapsed time per iteration \(ms\):\s*([0-9.]+)")
rows, base_ms = {}, None
print("\n| Cross-Node Case (2N x 2G) | Status | Median (ms) | vs XNode Dense PP=4 |")
print("|---|---|---:|---:|")
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".log"): continue
    name = fn[:-4]
    txt = open(os.path.join(d, fn), errors="replace").read()
    steady = [float(m.group(2)) for m in it_re.finditer(txt) if int(m.group(1)) >= 4]
    if steady:
        med = statistics.median(steady)
        if name.startswith("01_xnode_pp4_dense"): base_ms = med
        rel = f"{(med / base_ms - 1.0) * 100:+.1f}%" if base_ms else "base"
        rows[name] = {"iter_ms": round(med, 1), "vs_xnode_dense_pp4_pct": round((med / base_ms - 1.0) * 100, 2) if base_ms else 0.0}
        print(f"| {name} | OK | {med:.1f} | {rel} |")
    else:
        rows[name] = {"status": "FAILED"}
        print(f"| {name} | FAILED | - | - |")
open(os.path.join(d, "summary.json"), "w").write(json.dumps(rows, indent=2))
print(f"\nSaved {os.path.join(d, 'summary.json')}")
PY
rm -rf "$HOME/projects/puro/runs/s7_xnode_${SLURM_JOB_ID}"
date
