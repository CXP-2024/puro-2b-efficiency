#!/usr/bin/env bash
# Launch a scaled-down Puro model with Puro-Megatron.
#
# The arguments mirror examples/puro/run_puro_2b.sh (phase1-power recipe) in
# the Puro-Megatron repo. What changes for proxy runs is exposed as
# environment variables: model size, batch size, schedule length, precision,
# and the number of GPUs (data parallel only, no pipeline parallelism).
#
# Required: TRAIN_DATA_PATH VALID_DATA_PATH RUN_DIR
# Extra command-line arguments are appended last.
set -euo pipefail

: "${TRAIN_DATA_PATH:?}" "${VALID_DATA_PATH:?}" "${RUN_DIR:?}"
repo_root=${PURO_MEGATRON_ROOT:?source the environment script first}

NUM_LAYERS=${NUM_LAYERS:-12}
HIDDEN=${HIDDEN:-768}
FFN=${FFN:-$((HIDDEN * 3))}          # Puro-2B uses FFN = 3 x hidden
HEADS=${HEADS:-$((HIDDEN / 128))}    # Puro-2B uses head dim 128
QUERY_GROUPS=${QUERY_GROUPS:-$((HEADS / 2))}
KV_CHANNELS=${KV_CHANNELS:-128}
UNTIE_EMBED=${UNTIE_EMBED:-1}        # 1 = untied (2B), 0 = tied (author 0.17B)
SEQ_LEN=${SEQ_LEN:-4096}
MICRO_BATCH=${MICRO_BATCH:-2}
GLOBAL_BATCH=${GLOBAL_BATCH:-64}
TRAIN_SAMPLES=${TRAIN_SAMPLES:?number of sequences to train on}
WARMUP_SAMPLES=${WARMUP_SAMPLES:-$((GLOBAL_BATCH * 100))}
LR=${LR:-0.005}
MIN_LR=${MIN_LR:-0.0005}
LR_DECAY_STYLE=${LR_DECAY_STYLE:-power}  # power | linear | cosine
PRECISION=${PRECISION:-bf16}         # bf16 | fp8
OPTIMIZER=${OPTIMIZER:-muon_hyperball}  # muon_hyperball | adam
FAST_MOE=${FAST_MOE:-0}              # 1 enables single-kernel torch._grouped_mm + batched 3D MuonH
STRIPE_SHUFFLE=${STRIPE_SHUFFLE:-0}  # e.g. 128 enables zero-copy domain-mixed stripe shuffling
export PURO_FAST_MOE="$FAST_MOE"
export PURO_STRIPE_SHUFFLE="$STRIPE_SHUFFLE"
export PYTHONPATH="${PURO_PROJECT_ROOT:-$HOME/projects/puro}:${PYTHONPATH:-}"
NGPU=${NGPU:-1}
MASTER_PORT=${MASTER_PORT:-29500}
EVAL_INTERVAL=${EVAL_INTERVAL:-200}
EVAL_ITERS=${EVAL_ITERS:-5}
SAVE_INTERVAL=${SAVE_INTERVAL:-1000000}
NO_SAVE=${NO_SAVE:-0}

mkdir -p "$RUN_DIR/ckpt" "$RUN_DIR/tb" "$RUN_DIR/data_cache"

model_args=(
  --use-mcore-models
  --num-layers "$NUM_LAYERS"
  --hidden-size "$HIDDEN"
  --ffn-hidden-size "$FFN"
  --num-attention-heads "$HEADS"
  --group-query-attention
  --num-query-groups "$QUERY_GROUPS"
  --kv-channels "$KV_CHANNELS"
  --seq-length "$SEQ_LEN"
  --max-position-embeddings "$SEQ_LEN"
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
  --accumulate-allreduce-grads-in-fp32
)

if [[ $UNTIE_EMBED == 1 ]]; then
  model_args+=(--untie-embeddings-and-output-weights)
fi

optimizer_args=(
  --micro-batch-size "$MICRO_BATCH"
  --global-batch-size "$GLOBAL_BATCH"
  --clip-grad 1.0
  --weight-decay 0.1
  --optimizer "$OPTIMIZER"
  --adam-beta1 0.9
  --adam-beta2 0.95
  --bf16
  --cross-entropy-loss-fusion
  --cross-entropy-fusion-impl te
  --calculate-per-token-loss
  --manual-gc
  --rerun-mode skip
  --use-distributed-optimizer
  --layerwise-optimizer-memory-balance
  --overlap-grad-reduce
  --overlap-param-gather
  --tensor-model-parallel-size "${TP_SIZE:-1}"
  --pipeline-model-parallel-size "${PP_SIZE:-1}"
  --context-parallel-size 1
)

if [[ $OPTIMIZER == muon_hyperball ]]; then
  optimizer_args+=(
    --muon-hyperball-scalar-optimizer adam
    --muon-hyperball-eps 1e-12
    --muon-hyperball-lr-mult "${MUON_LR_MULT:-10.0}"
    --muon-qkv-norm-mode separate
    --muon-swiglu-norm-mode separate
    --muon-qkv-ns-mode separate
    --muon-swiglu-ns-mode separate
  )
fi

if [[ $PRECISION == fp8 ]]; then
  optimizer_args+=(--fp8-format e4m3 --fp8-recipe blockwise)
fi

# The fused gradient accumulation for the output layer needs NVIDIA Apex's CUDA
# extension, which is not built in our environment yet. Set APEX=1 once it is.
if [[ ${APEX:-0} != 1 ]]; then
  optimizer_args+=(--no-gradient-accumulation-fusion)
fi

data_args=(
  --train-data-path "$TRAIN_DATA_PATH"
  --valid-data-path "$VALID_DATA_PATH"
  --tokenizer-type NullTokenizer
  --vocab-size 151936
  --data-cache-path "$RUN_DIR/data_cache"
  --tiktoken-pattern v2
  --eos-token-id 151645
  --no-mmap-bin-files
  --num-workers 0
)

schedule_args=(
  --train-samples "$TRAIN_SAMPLES"
  --lr-warmup-samples "$WARMUP_SAMPLES"
  --lr "$LR"
  --min-lr "$MIN_LR"
  --lr-decay-style "$LR_DECAY_STYLE"
)
if [[ $LR_DECAY_STYLE == power ]]; then
  schedule_args+=(
    --lr-power-decay-samples "$WARMUP_SAMPLES"
    --lr-power-exponent 0.5
  )
fi

runtime_args=(
  --log-interval 1
  --tensorboard-log-interval 1
  --eval-iters "$EVAL_ITERS"
  --eval-interval "$EVAL_INTERVAL"
  --log-throughput
  --timing-log-level 0
  --ckpt-format torch_dist
  --distributed-timeout-minutes 60
  --tensorboard-dir "$RUN_DIR/tb"
  --diag-interval 100
)

if [[ $NO_SAVE != 1 ]]; then
  runtime_args+=(
    --load "$RUN_DIR/ckpt"
    --save "$RUN_DIR/ckpt"
    --save-interval "$SAVE_INTERVAL"
  )
fi

exec python -m torch.distributed.run \
  --nnodes "${NNODES:-1}" \
  --node-rank "${NODE_RANK:-0}" \
  --nproc-per-node "$NGPU" \
  --master-addr "${MASTER_ADDR:-127.0.0.1}" \
  --master-port "$MASTER_PORT" \
  "$repo_root/pretrain_gpt.py" \
  "${model_args[@]}" \
  "${optimizer_args[@]}" \
  "${data_args[@]}" \
  "${schedule_args[@]}" \
  "${runtime_args[@]}" \
  "$@"
