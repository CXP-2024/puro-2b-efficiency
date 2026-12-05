#!/usr/bin/env bash
#SBATCH --job-name=s4-pp4-selrec
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=00:18:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro
LOG_DIR="results/sys_pp4_selrec_${SLURM_JOB_ID}"
mkdir -p "$LOG_DIR"
export TRAIN_DATA_PATH=/cfs/datasets/puro/train/phase1 VALID_DATA_PATH=/cfs/datasets/puro/valid/phase1 STRIPE_SHUFFLE=128
export NUM_LAYERS=28 HIDDEN=2048 FFN=6144 HEADS=16 QUERY_GROUPS=8 KV_CHANNELS=128 UNTIE_EMBED=1
export SEQ_LEN=4096 LR=0.005 MIN_LR=0.0005 LR_DECAY_STYLE=power MUON_LR_MULT=3.5
export EVAL_INTERVAL=1000 EVAL_ITERS=1 NO_SAVE=1 NGPU=4 PP_SIZE=4 PRECISION=fp8 PURO_MOE_TOPK_SCALE=2.5

K2=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
K3=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 --moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32)
SEL=(--recompute-granularity selective --recompute-modules core_attn)
SELM=(--recompute-granularity selective --recompute-modules core_attn mlp)

run_c() {
  local name="$1" fmoe="$2" fp8e="$3" mbs="$4" layout="$5"; shift 5
  echo ">>> $name (fmoe=$fmoe fp8e=$fp8e mbs=$mbs layout=$layout)"
  export FAST_MOE="$fmoe" PURO_FAST_MOE_FP8="$fp8e" PURO_FAST_MOE_FP8_CACHE=1 MICRO_BATCH="$mbs" GLOBAL_BATCH=64
  export TRAIN_SAMPLES=512 WARMUP_SAMPLES=128
  export MASTER_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
  export RUN_DIR="$HOME/projects/puro/runs/selrec_${SLURM_JOB_ID}/${name}"
  local out="${LOG_DIR}/${name}.log"
  bash scripts/run_proxy.sh --pipeline-model-parallel-layout "$layout" --use-tp-pp-dp-mapping --log-memory-to-tensorboard --seed 42 "$@" >"$out" 2>&1 || true
  grep -E "elapsed time per iteration|max allocated" "$out" | tail -n 6 || true
}

run_c "01_dense_9991_mbs2"            0 0 2 'Et*9|t*9|t*9|tL'
run_c "02_v3_k2_8884_mbs2"            1 0 2 'Et*8|t*8|t*8|t*4L' "${K2[@]}"
run_c "03_v3_k2_7885_mbs4_sel_attn"   1 0 4 'Et*7|t*8|t*8|t*5L' "${K2[@]}" "${SEL[@]}"
run_c "04_v4_k2_7885_mbs4_sel_attn"   1 1 4 'Et*7|t*8|t*8|t*5L' "${K2[@]}" "${SEL[@]}"
run_c "05_v3_k2_8884_mbs4_sel_attn"   1 0 4 'Et*8|t*8|t*8|t*4L' "${K2[@]}" "${SEL[@]}"
run_c "06_v4_k2_8884_mbs4_sel_attn"   1 1 4 'Et*8|t*8|t*8|t*4L' "${K2[@]}" "${SEL[@]}"
run_c "07_v3_k3_7885_mbs4_sel_attn"   1 0 4 'Et*7|t*8|t*8|t*5L' "${K3[@]}" "${SEL[@]}"

python3 - "$LOG_DIR" << 'PY'
import json, os, re, statistics, sys
d = sys.argv[1]
it_re = re.compile(r"iteration\s+(\d+)/.*?elapsed time per iteration \(ms\):\s*([0-9.]+)")
mem_re = re.compile(r"\[Rank\s+(\d+)\].*?max allocated:\s*([0-9.]+)")
base = None; rows = {}
print("\n| Case | Iter (ms) | vs Dense | Max VRAM (GB) | 32GB Safe? | Ranks |")
print("|---|---:|---:|---:|:---:|---|")
for fn in sorted(os.listdir(d)):
    if not fn.endswith(".log"): continue
    n = fn[:-4]; txt = open(os.path.join(d, fn), errors="replace").read()
    st = [float(m.group(2)) for m in it_re.finditer(txt) if int(m.group(1)) >= 4]
    rm = {}
    for m in mem_re.finditer(txt): rm[int(m.group(1))] = max(rm.get(int(m.group(1)), 0.0), float(m.group(2))/1024.0)
    pk = max(rm.values()) if rm else 0.0
    if st:
        med = statistics.median(st)
        if base is None: base = med
        rel = (med/base - 1)*100
        rows[n] = {"iter_ms": round(med,1), "vs_dense_pct": round(rel,2), "peak_gb": round(pk,2), "per_rank_gb": {str(k): round(v,2) for k,v in sorted(rm.items())}}
        print(f"| {n} | {med:.1f} | {rel:+.1f}% | {pk:.2f} | {'YES' if pk<31.5 else 'NO'} | {', '.join(f'R{k}:{v:.1f}' for k,v in sorted(rm.items()))} |")
    else:
        rows[n] = {"status": "FAILED", "peak_gb": round(pk,2)}
        print(f"| {n} | FAILED | - | {pk:.2f} | - | - |")
open(os.path.join(d, "summary.json"), "w").write(json.dumps(rows, indent=2))
PY
rm -rf "$HOME/projects/puro/runs/selrec_${SLURM_JOB_ID}"
