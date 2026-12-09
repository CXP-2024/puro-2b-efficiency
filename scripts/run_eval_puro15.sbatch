#!/usr/bin/env bash
#SBATCH --job-name=s4-puro15-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
#
# Sprint #4 Full Official 15-Benchmark Puro-2B Evaluator!
# Runs:
#   Part 1: All 11 Reasoning & Knowledge benchmarks (MMLU, MMLU-Pro, ARC-C, ARC-E,
#           BoolQ, CommonsenseQA, HellaSwag, PIQA, SocialIQA, WinoGrande, BBH)
#           + LAMBADA + C-Eval + Valid Phase 1 & Phase 2 NPY Loss!
#   Part 2: All 4 Math & Code generative benchmarks (GSM8K, MATH-500, HumanEval, MBPP-Sanitized)
#           using Megatron-Core StaticInferenceContext KV-cache!
#   Part 3: Merges Part 1 + Part 2 into a single JSON with exact Official Avg15 = mean(11 RK + 4 MC)!
#
# TARGETS format (semicolon-separated):
#   EXP:RUN_SUBDIR:STEP[:SOUP_STEPS[:LABEL[:TOPK_SCALE[:FREEZE_ROUTER]]]]
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

echo "=== Sprint 4 Full Puro-15 Eval on $(hostname) job=${SLURM_JOB_ID} ==="
date

RK_TASKS="arc_easy,arc_challenge,hellaswag,lambada_openai,piqa,winogrande,mmlu,ceval,boolq,commonsense_qa,social_iqa,mmlu_pro,bbh"
MC_TASKS="${MC_TASKS:-gsm8k,math500,humaneval,mbpp}"
OUT_DIR="${OUT_DIR:-$HOME/projects/puro/results/eval_s4_puro15}"
mkdir -p "$OUT_DIR"

IFS=';' read -ra LIST <<< "${TARGETS:?set TARGETS}"

for item in "${LIST[@]}"; do
  IFS=':' read -r exp subdir step soup label topk_scale freeze_router <<< "$item"
  if [[ -z "${label:-}" ]]; then
    label="${subdir}_it${step}"
  fi
  ckpt_dir="$HOME/projects/puro/runs/${subdir}/ckpt"
  rk_json="${OUT_DIR}/rk_${label}.json"
  mc_json="${OUT_DIR}/mc_${label}.json"
  merged_json="${OUT_DIR}/puro15_${label}.json"

  echo "=================================================================="
  echo ">>> PURO-15 EVAL: ${label} (EXP=${exp}, step=${step}, topk_scale=${topk_scale:-1.0})"
  date
  echo "=================================================================="

  EXTRA=(--eval-tasks "$RK_TASKS")
  if [[ -n "${soup:-}" ]]; then
    EXTRA+=(--eval-soup-steps "${soup//+/,}")
  fi
  if [[ "${freeze_router:-0}" == "1" ]]; then
    EXTRA+=(--eval-soup-freeze-router)
  fi

  if [[ "${RUN_RK:-1}" == "1" || ! -f "$rk_json" ]]; then
    FREE_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
    PURO_MOE_TOPK_SCALE="${topk_scale:-}" \
    EXP="$exp" CKPT_DIR="$ckpt_dir" CKPT_STEP="$step" LABEL="$label" OUT_JSON="$rk_json" \
    DOMAIN_MAP="none" EVAL_VALID=1 EVAL_PHASE2=1 PACK_ROWS="${PACK_ROWS:-2}" MASTER_PORT="$FREE_PORT" \
    bash scripts/run_eval_0b17.sh "${EXTRA[@]}"
  else
    echo ">>> Reusing existing RK11 JSON: $rk_json"
  fi

  # Part 2: 4 Math & Code generative tasks (use --attention-type sbhd for KV-cache!)
  if [[ "${RUN_GEN:-1}" == "1" ]]; then
    FREE_PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1]); s.close()')
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=128; UNTIE_EMBED=1
    GEN_EXTRA=()
    ALF_COMMON=(--moe-grouped-gemm --moe-token-dispatcher-type alltoall --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4 --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-bias-update-rate 0.001 --moe-router-dtype fp32)
    export PURO_BLOCK_ATTNRES=0 PURO_ENGRAM=0 PURO_NVFP4_SIM=0
    case "$exp" in
      2b_dense) export PURO_FAST_MOE=0 ;;
      2b_moe_k2) export PURO_FAST_MOE=1; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 "${ALF_COMMON[@]}") ;;
      2b_moe_k3) export PURO_FAST_MOE=1; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 "${ALF_COMMON[@]}") ;;
      2b_k3_6in1) export PURO_FAST_MOE=1; QUERY_GROUPS=4; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}") ;;
      2b_k2_6in1) export PURO_FAST_MOE=1; QUERY_GROUPS=4; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}") ;;
      2b_fg32_6in1) export PURO_FAST_MOE=1; QUERY_GROUPS=4; GEN_EXTRA+=(--num-experts 32 --moe-ffn-hidden-size 512 --moe-router-topk 3 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}") ;;
      0b6_dense) export PURO_FAST_MOE=0; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0 ;;
      0b6_moe_k2) export PURO_FAST_MOE=1; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 "${ALF_COMMON[@]}") ;;
      0b6_32k3) export PURO_FAST_MOE=1; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 32 --moe-ffn-hidden-size 256 --moe-router-topk 3 "${ALF_COMMON[@]}") ;;
      0b6_nmlp) export PURO_FAST_MOE=1; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}") ;;
      0b6_6in1) export PURO_FAST_MOE=1; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 32 --moe-ffn-hidden-size 256 --moe-router-topk 3 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}") ;;
      0b6_moe_k3) export PURO_FAST_MOE=1; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 "${ALF_COMMON[@]}") ;;
      0b6_shk2) export PURO_FAST_MOE=1; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384 "${ALF_COMMON[@]}") ;;
      0b6_k3_attnres) export PURO_FAST_MOE=1 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 "${ALF_COMMON[@]}") ;;
      0b6_k3_engram) export PURO_FAST_MOE=1 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 "${ALF_COMMON[@]}") ;;
      0b6_k3_mtp1) export PURO_FAST_MOE=1; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 "${ALF_COMMON[@]}") ;;
      0b6_puronext) export PURO_FAST_MOE=1 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384 "${ALF_COMMON[@]}") ;;
      0b6_puronext_mtp1) export PURO_FAST_MOE=1 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 "${ALF_COMMON[@]}") ;;
      0b6_s7_k3_mtp1) export PURO_FAST_MOE=1; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=1; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 "${ALF_COMMON[@]}") ;;
      0b6_s7_sh8k1) export PURO_FAST_MOE=1; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=1; GEN_EXTRA+=(--num-experts 8 --moe-ffn-hidden-size 768 --moe-router-topk 1 --moe-shared-expert-intermediate-size 384 "${ALF_COMMON[@]}") ;;
      0b6_s7_pnpp) export PURO_FAST_MOE=1 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14" PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8 PURO_ATTNRES_SQRT_SCALE=1 PURO_ATTNRES_TRITON=1; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=1; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 "${ALF_COMMON[@]}") ;;
      2b_shk2_attnres) export PURO_FAST_MOE=1 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 "${ALF_COMMON[@]}") ;;
      2b_k3_attnres) export PURO_FAST_MOE=1 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 "${ALF_COMMON[@]}") ;;
      2b_puronext) export PURO_FAST_MOE=1 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 "${ALF_COMMON[@]}") ;;
      2b_shk2_engr) export PURO_FAST_MOE=1 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 "${ALF_COMMON[@]}") ;;
      2b_shk2_engr_mtp1) export PURO_FAST_MOE=1 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 "${ALF_COMMON[@]}") ;;
      e1a_k2) export PURO_FAST_MOE=1; HIDDEN=512; FFN=1536; HEADS=8; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 192 --moe-router-topk 2 "${ALF_COMMON[@]}") ;;
      e1b_k3) export PURO_FAST_MOE=1; HIDDEN=512; FFN=1536; HEADS=8; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 192 --moe-router-topk 3 "${ALF_COMMON[@]}") ;;
      0b17_32k3) export PURO_FAST_MOE=1; HIDDEN=512; FFN=1536; HEADS=8; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 32 --moe-ffn-hidden-size 128 --moe-router-topk 3 "${ALF_COMMON[@]}") ;;
      0b17_swagqa) export PURO_FAST_MOE=1; HIDDEN=512; FFN=1536; HEADS=8; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 16 --moe-ffn-hidden-size 192 --moe-router-topk 2 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}") ;;
      0b17_6in1) export PURO_FAST_MOE=1; HIDDEN=512; FFN=1536; HEADS=8; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=0; GEN_EXTRA+=(--num-experts 32 --moe-ffn-hidden-size 128 --moe-router-topk 3 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}") ;;
      *) echo "Unsupported gen EXP=$exp"; exit 2 ;;
    esac
    UNTIE_FLAG=()
    [[ "$UNTIE_EMBED" == "1" ]] && UNTIE_FLAG=(--untie-embeddings-and-output-weights)
    if [[ -n "${soup:-}" ]]; then
      GEN_EXTRA+=(--eval-soup-steps "${soup//+/,}")
    fi
    if [[ "${freeze_router:-0}" == "1" ]]; then
      GEN_EXTRA+=(--eval-soup-freeze-router)
    fi

    PURO_MOE_TOPK_SCALE="${topk_scale:-}" \
    python -m torch.distributed.run --nproc-per-node 1 --master-port "$FREE_PORT" \
      scripts/eval_puro15_gen.py \
      --use-mcore-models --num-layers "$NUM_LAYERS" --hidden-size "$HIDDEN" --ffn-hidden-size "$FFN" \
      --num-attention-heads "$HEADS" --group-query-attention --num-query-groups "$QUERY_GROUPS" --kv-channels "$KV_CHANNELS" \
      --seq-length 4096 --max-position-embeddings 4096 --position-embedding-type rope --rotary-base 10000 --rotary-percent 1.0 \
      --attention-dropout 0.0 --hidden-dropout 0.0 --swiglu --init-method-std 0.018 --normalization RMSNorm --qk-layernorm \
      --disable-bias-linear --attention-softmax-in-fp32 --micro-batch-size 1 --global-batch-size 1 --bf16 \
      --no-gradient-accumulation-fusion --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
      --tokenizer-type NullTokenizer --vocab-size 151936 --eos-token-id 151645 --ckpt-format torch_dist \
      --no-load-optim --no-load-rng --load "$ckpt_dir" --ckpt-step "$step" \
      --eval-label "$label" --eval-output-json "$mc_json" --eval-tasks "$MC_TASKS" \
      --eval-gen-batch-size "${GEN_BS:-128}" --eval-max-new-tokens "${GEN_MAX_NEW:-256}" --eval-max-items "${GEN_MAX_ITEMS:-0}" \
      "${UNTIE_FLAG[@]}" "${GEN_EXTRA[@]}" || echo "WARN: gen eval failed for $label (RK results preserved)"
  fi

  # Part 3: Merge into unified official Avg15 JSON!
  python3 - "$rk_json" "$mc_json" "$merged_json" << 'PY'
import json, os, sys
rk = json.load(open(sys.argv[1]))
mc = json.load(open(sys.argv[2])) if os.path.exists(sys.argv[2]) else {"tasks": {}}
merged = dict(rk)
merged["tasks"] = dict(rk["tasks"])
merged["tasks"].update(mc.get("tasks", {}))
p11_keys = [
    ("mmlu", "acc"), ("mmlu_pro", "acc"), ("arc_challenge", "acc_norm"), ("arc_easy", "acc_norm"),
    ("boolq", "acc"), ("commonsense_qa", "acc"), ("hellaswag", "acc_norm"), ("piqa", "acc_norm"),
    ("social_iqa", "acc_norm"), ("winogrande", "acc"), ("bbh", "acc"),
]
p4_keys = [("gsm8k", "acc"), ("math500", "acc"), ("humaneval", "acc"), ("mbpp", "acc")]
rk_vals = [merged["tasks"][k][m] for k, m in p11_keys if k in merged["tasks"]]
mc_vals = [merged["tasks"][k][m] for k, m in p4_keys if k in merged["tasks"]]
if rk_vals:
    merged["avg_puro11_rk"] = round(sum(rk_vals) / len(rk_vals), 6)
if mc_vals:
    merged["avg_puro4_mc"] = round(sum(mc_vals) / len(mc_vals), 6)
if len(rk_vals) == 11 and len(mc_vals) == 4:
    merged["avg_puro15"] = round((sum(rk_vals) + sum(mc_vals)) / 15.0, 6)
    print(f"[OFFICIAL PURO-15 AVG] {merged['label']}: RK11={merged['avg_puro11_rk']*100:.2f}% | MC4={merged['avg_puro4_mc']*100:.2f}% | AVG15={merged['avg_puro15']*100:.2f}%")
open(sys.argv[3], "w").write(json.dumps(merged, indent=2))
PY
done
echo "=== ALL SPRINT 4 PURO-15 EVALS COMPLETE ==="
date
