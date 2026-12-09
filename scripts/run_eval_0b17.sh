#!/usr/bin/env bash
# Evaluate a 0.17B Megatron checkpoint (Dense or MoE) on course-llm-eval + Phase 1 valid domains.
# Usage:
#   EXP=e1a_k2 CKPT_DIR=~/projects/puro/runs/scale_0b17_e1a_k2/ckpt OUT_JSON=results/eval_e1a_k2.json bash scripts/run_eval_0b17.sh
# Optional: CKPT_STEP=5000  SELF_TEST=1  DOMAIN_MAP=results/phase1_domain_map.json
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro

EXP="${EXP:?set EXP=e0_dense|e1a_k2|e1b_k3|e1c_shk1|smoke_8l}"
CKPT_DIR="${CKPT_DIR:-}"
OUT_JSON="${OUT_JSON:-results/eval_${EXP}.json}"
LABEL="${LABEL:-${EXP}}"
DOMAIN_MAP="${DOMAIN_MAP:-results/phase1_domain_map.json}"
PACK_ROWS="${PACK_ROWS:-4}"
MASTER_PORT="${MASTER_PORT:-$((29800 + ($$ % 150)))}"

NUM_LAYERS=28
HIDDEN=512
FFN=1536
HEADS=8
QUERY_GROUPS=8
KV_CHANNELS=64
UNTIE_EMBED=0
EXTRA_ARGS=()

ALF_COMMON=(
  --moe-grouped-gemm
  --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss
  --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid
  --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.001
  --moe-router-dtype fp32
)

export PURO_BLOCK_ATTNRES=0 PURO_ENGRAM=0 PURO_NVFP4_SIM=0
case "$EXP" in
  e0_dense)
    export PURO_FAST_MOE=0
    ;;
  e1a_k2)
    export PURO_FAST_MOE=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 192 --moe-router-topk 2 "${ALF_COMMON[@]}")
    ;;
  e1b_k3)
    export PURO_FAST_MOE=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 192 --moe-router-topk 3 "${ALF_COMMON[@]}")
    ;;
  e1c_shk1)
    export PURO_FAST_MOE=1
    EXTRA_ARGS+=(--num-experts 15 --moe-ffn-hidden-size 192 --moe-router-topk 1 --moe-shared-expert-intermediate-size 192 "${ALF_COMMON[@]}")
    ;;
  0b17_32k3)
    export PURO_FAST_MOE=1
    EXTRA_ARGS+=(--num-experts 32 --moe-ffn-hidden-size 128 --moe-router-topk 3 "${ALF_COMMON[@]}")
    ;;
  0b17_swagqa)
    export PURO_FAST_MOE=1
    QUERY_GROUPS=4
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 192 --moe-router-topk 2 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}")
    ;;
  0b17_6in1)
    export PURO_FAST_MOE=1
    QUERY_GROUPS=4
    EXTRA_ARGS+=(--num-experts 32 --moe-ffn-hidden-size 128 --moe-router-topk 3 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}")
    ;;
  smoke_8l)
    export PURO_FAST_MOE=0
    NUM_LAYERS=8; HIDDEN=512; FFN=1536; HEADS=4; QUERY_GROUPS=2; KV_CHANNELS=128; UNTIE_EMBED=1
    ;;
  0b35_dense)
    export PURO_FAST_MOE=0
    NUM_LAYERS=28; HIDDEN=768; FFN=2304; HEADS=12; QUERY_GROUPS=6; KV_CHANNELS=64; UNTIE_EMBED=0
    ;;
  0b35_moe_k2)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=768; FFN=2304; HEADS=12; QUERY_GROUPS=6; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 288 --moe-router-topk 2 "${ALF_COMMON[@]}")
    ;;
  0b35_moe_k3)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=768; FFN=2304; HEADS=12; QUERY_GROUPS=6; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 288 --moe-router-topk 3 "${ALF_COMMON[@]}")
    ;;
  0b6_dense)
    export PURO_FAST_MOE=0
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0
    ;;
  0b6_moe_k2)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 "${ALF_COMMON[@]}")
    ;;
  0b6_moe_k3)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 "${ALF_COMMON[@]}")
    ;;
  0b6_moe_shk1)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 15 --moe-ffn-hidden-size 384 --moe-router-topk 1 --moe-shared-expert-intermediate-size 384 "${ALF_COMMON[@]}")
    ;;
  0b6_32k3)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 32 --moe-ffn-hidden-size 256 --moe-router-topk 3 "${ALF_COMMON[@]}")
    ;;
  0b6_nmlp)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}")
    ;;
  0b6_6in1)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 32 --moe-ffn-hidden-size 256 --moe-router-topk 3 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}")
    ;;
  0b6_shk2)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384 "${ALF_COMMON[@]}")
    ;;
  0b6_k3_attnres)
    export PURO_FAST_MOE=1 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 "${ALF_COMMON[@]}")
    ;;
  0b6_k3_engram)
    export PURO_FAST_MOE=1 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 "${ALF_COMMON[@]}")
    ;;
  0b6_k3_mtp1)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 "${ALF_COMMON[@]}")
    ;;
  0b6_puronext)
    export PURO_FAST_MOE=1 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384 "${ALF_COMMON[@]}")
    ;;
  0b6_puronext_mtp1)
    export PURO_FAST_MOE=1 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=64; UNTIE_EMBED=0
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 "${ALF_COMMON[@]}")
    ;;
  0b6_s7_k3_mtp1)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 3 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 "${ALF_COMMON[@]}")
    ;;
  0b6_s7_sh8k1)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 8 --moe-ffn-hidden-size 768 --moe-router-topk 1 --moe-shared-expert-intermediate-size 384 "${ALF_COMMON[@]}")
    ;;
  0b6_s7_pnpp)
    export PURO_FAST_MOE=1 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14" PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8 PURO_ATTNRES_SQRT_SCALE=1 PURO_ATTNRES_TRITON=1
    NUM_LAYERS=28; HIDDEN=1024; FFN=3072; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=64; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 384 --moe-router-topk 2 --moe-shared-expert-intermediate-size 384 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 "${ALF_COMMON[@]}")
    ;;
  2b_shk2_attnres)
    export PURO_FAST_MOE=1 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=128; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 "${ALF_COMMON[@]}")
    ;;
  2b_k3_attnres)
    export PURO_FAST_MOE=1 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=128; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 "${ALF_COMMON[@]}")
    ;;
  2b_puronext)
    export PURO_FAST_MOE=1 PURO_BLOCK_ATTNRES=1 PURO_ATTNRES_BLOCKS=8 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=128; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 "${ALF_COMMON[@]}")
    ;;
  2b_shk2_engr)
    export PURO_FAST_MOE=1 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=128; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 "${ALF_COMMON[@]}")
    ;;
  2b_shk2_engr_mtp1)
    export PURO_FAST_MOE=1 PURO_ENGRAM=1 PURO_ENGRAM_LAYERS="2,14"
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=128; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --moe-shared-expert-intermediate-size 768 --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1 "${ALF_COMMON[@]}")
    ;;
  2b_dense)
    export PURO_FAST_MOE=0
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=128; UNTIE_EMBED=1
    ;;
  2b_moe_k2)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=128; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 "${ALF_COMMON[@]}")
    ;;
  2b_moe_k3)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=8; KV_CHANNELS=128; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 "${ALF_COMMON[@]}")
    ;;
  2b_k3_6in1)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=128; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}")
    ;;
  2b_k2_6in1)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=128; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}")
    ;;
  2b_fg32_6in1)
    export PURO_FAST_MOE=1
    NUM_LAYERS=28; HIDDEN=2048; FFN=6144; HEADS=16; QUERY_GROUPS=4; KV_CHANNELS=128; UNTIE_EMBED=1
    EXTRA_ARGS+=(--num-experts 32 --moe-ffn-hidden-size 512 --moe-router-topk 3 --window-size 1024,0 --window-attn-skip-freq 4 "${ALF_COMMON[@]}")
    ;;
  *)
    echo "Unknown EXP=$EXP" >&2
    exit 2
    ;;
esac

MODEL_ARGS=(
  --use-mcore-models
  --num-layers "$NUM_LAYERS"
  --hidden-size "$HIDDEN"
  --ffn-hidden-size "$FFN"
  --num-attention-heads "$HEADS"
  --group-query-attention
  --num-query-groups "$QUERY_GROUPS"
  --kv-channels "$KV_CHANNELS"
  --seq-length 4096
  --max-position-embeddings 4096
  --position-embedding-type rope
  --rotary-base 10000
  --rotary-percent 1.0
  --attention-dropout 0.0
  --attention-type thd
  --hidden-dropout 0.0
  --swiglu
  --init-method-std 0.018
  --normalization RMSNorm
  --qk-layernorm
  --disable-bias-linear
  --attention-softmax-in-fp32
  --micro-batch-size 1
  --global-batch-size 1
  --bf16
  --no-gradient-accumulation-fusion
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --tokenizer-type NullTokenizer
  --vocab-size 151936
  --eos-token-id 151645
  --ckpt-format torch_dist
  --no-load-optim
  --no-load-rng
  --eval-label "$LABEL"
  --eval-output-json "$OUT_JSON"
  --eval-pack-rows "$PACK_ROWS"
)

if [[ "$UNTIE_EMBED" == "1" ]]; then
  MODEL_ARGS+=(--untie-embeddings-and-output-weights)
fi
if [[ -n "$CKPT_DIR" ]]; then
  MODEL_ARGS+=(--load "$CKPT_DIR")
fi
if [[ -n "${CKPT_STEP:-}" ]]; then
  MODEL_ARGS+=(--ckpt-step "$CKPT_STEP")
fi
if [[ "${SELF_TEST:-0}" == "1" ]]; then
  MODEL_ARGS+=(--eval-self-test)
fi
if [[ "${EVAL_VALID:-1}" == "1" ]]; then
  MODEL_ARGS+=(--eval-valid-npy /cfs/datasets/puro/valid/phase1)
  if [[ "$DOMAIN_MAP" != "none" && -f "$DOMAIN_MAP" ]]; then
    MODEL_ARGS+=(--eval-domain-map "$DOMAIN_MAP")
  fi
  if [[ "${EVAL_PHASE2:-1}" == "1" && -d /cfs/datasets/puro/valid/phase2 ]]; then
    MODEL_ARGS+=(--eval-valid-phase2 /cfs/datasets/puro/valid/phase2)
  fi
fi

exec python -m torch.distributed.run --nproc-per-node 1 --master-port "$MASTER_PORT" \
  scripts/eval_course_benchmarks.py \
  "${MODEL_ARGS[@]}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
