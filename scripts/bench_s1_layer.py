#!/usr/bin/env python3
"""S1 Microbenchmark: Dense MLP vs MoE Layer throughput at Puro-2B dimensions.

Measures forward + backward latency, achieved TFLOP/s, relative MoE throughput,
and peak activation+weight memory using Megatron-Core + Transformer Engine
modules (the exact kernels used by Puro-Megatron).

Run via torchrun (1 GPU):
    python -m torch.distributed.run --nproc-per-node 1 scripts/bench_s1_layer.py
"""

import argparse
import gc
import json
import os
import statistics
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Float8BlockScaling, Format

from megatron.core import parallel_state
from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_mlp_module_spec_for_backend
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import TransformerConfig


def swiglu(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return F.silu(x1) * x2


def init_dist():
    if not dist.is_initialized():
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29517")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
    )
    model_parallel_cuda_manual_seed(42)


def make_config(
    hidden_size: int,
    ffn_hidden_size: int,
    num_experts: int | None,
    moe_ffn_hidden_size: int | None,
    topk: int | None,
    moe_grouped_gemm: bool,
    moe_permute_fusion: bool,
    moe_router_padding_for_quantization: bool,
    moe_force_balance: bool,
    dispatcher: str,
    precision: str,
) -> TransformerConfig:
    kwargs = dict(
        num_layers=1,
        hidden_size=hidden_size,
        ffn_hidden_size=ffn_hidden_size,
        num_attention_heads=16,
        num_query_groups=8,
        kv_channels=128,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        normalization="RMSNorm",
        bf16=True,
        params_dtype=torch.bfloat16,
        init_method_std=0.018,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        bias_activation_fusion=False,
        bias_dropout_fusion=False,
        masked_softmax_fusion=False,
        persist_layer_norm=False,
        gradient_accumulation_fusion=False,
        sequence_parallel=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        use_cpu_initialization=False,
        perform_initialization=True,
    )
    if precision == "fp8":
        kwargs["fp8"] = "e4m3"
        kwargs["fp8_recipe"] = "blockwise"
    if num_experts is not None:
        kwargs.update(
            num_moe_experts=num_experts,
            moe_ffn_hidden_size=moe_ffn_hidden_size,
            moe_router_topk=topk,
            moe_router_pre_softmax=(topk == 1),
            moe_grouped_gemm=moe_grouped_gemm,
            moe_use_legacy_grouped_gemm=False,
            moe_token_dispatcher_type=dispatcher,
            moe_router_load_balancing_type="aux_loss",
            moe_aux_loss_coeff=0.01,
            moe_router_dtype="fp32",
            moe_permute_fusion=moe_permute_fusion,
            moe_router_padding_for_quantization=moe_router_padding_for_quantization,
            moe_router_force_load_balancing=moe_force_balance,
        )
    return TransformerConfig(**kwargs)


def build_block(cfg: TransformerConfig, is_moe: bool):
    backend = TESpecProvider()
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    spec = get_mlp_module_spec_for_backend(
        backend=backend,
        num_experts=cfg.num_moe_experts if is_moe else None,
        moe_grouped_gemm=cfg.moe_grouped_gemm if is_moe else False,
        moe_use_legacy_grouped_gemm=False,
    )
    if is_moe:
        norm = TENorm(cfg, cfg.hidden_size, eps=cfg.layernorm_epsilon).cuda()
        mlp = build_module(
            spec, config=cfg, layer_number=1, pg_collection=pg_collection
        ).cuda()
    else:
        # TESpecProvider fuses pre-MLP layernorm into TELayerNormColumnParallelLinear
        norm = None
        mlp = build_module(spec, config=cfg, tp_group=pg_collection.tp).cuda()
    return norm, mlp


def bench_case(
    name: str,
    seq_len: int,
    mbs: int,
    hidden_size: int,
    dense_ffn: int,
    num_experts: int | None,
    moe_ffn: int | None,
    topk: int | None,
    moe_grouped_gemm: bool,
    moe_permute_fusion: bool,
    moe_router_padding_for_fp8: bool,
    moe_force_balance: bool,
    dispatcher: str,
    precision: str,
    warmup: int,
    iters: int,
) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    is_moe = num_experts is not None
    cfg = make_config(
        hidden_size=hidden_size,
        ffn_hidden_size=dense_ffn,
        num_experts=num_experts,
        moe_ffn_hidden_size=moe_ffn,
        topk=topk,
        moe_grouped_gemm=moe_grouped_gemm,
        moe_permute_fusion=moe_permute_fusion,
        moe_router_padding_for_quantization=moe_router_padding_for_fp8,
        moe_force_balance=moe_force_balance,
        dispatcher=dispatcher,
        precision=precision,
    )
    norm, mlp = build_block(cfg, is_moe=is_moe)
    n_params = sum(p.numel() for p in mlp.parameters()) + (
        sum(p.numel() for p in norm.parameters()) if norm is not None else 0
    )

    # Megatron uses [S, B, H] layout
    x = torch.randn(seq_len, mbs, hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad_out = torch.randn_like(x)

    if precision == "fp8":
        fp8_recipe = Float8BlockScaling(fp8_format=Format.E4M3)
        ctx_factory = lambda: te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe)
    else:
        ctx_factory = nullcontext

    def run_fwd():
        h = norm(x) if norm is not None else x
        out, _ = mlp(h)
        return out

    # Warmup
    for _ in range(warmup):
        if x.grad is not None:
            x.grad = None
        mlp.zero_grad(set_to_none=True)
        if norm is not None:
            norm.zero_grad(set_to_none=True)
        with ctx_factory():
            out = run_fwd()
        out.backward(grad_out)
    torch.cuda.synchronize()

    fwd_times = []
    bwd_times = []
    tot_times = []
    for _ in range(iters):
        if x.grad is not None:
            x.grad = None
        mlp.zero_grad(set_to_none=True)
        if norm is not None:
            norm.zero_grad(set_to_none=True)

        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)

        e0.record()
        with ctx_factory():
            out = run_fwd()
        e1.record()
        out.backward(grad_out)
        e2.record()
        torch.cuda.synchronize()

        fwd_ms = e0.elapsed_time(e1)
        bwd_ms = e1.elapsed_time(e2)
        fwd_times.append(fwd_ms)
        bwd_times.append(bwd_ms)
        tot_times.append(fwd_ms + bwd_ms)

    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # SwiGLU active GEMM FLOPs (fwd + bwd = 3 * fwd):
    # fwd: gate+up (2 * T * H * 2*F_act) + down (2 * T * F_act * H) = 6 * T * H * F_act
    # fwd + bwd = 18 * T * H * F_act
    tokens = seq_len * mbs
    active_ffn = (moe_ffn * topk) if is_moe else dense_ffn
    active_ratio = active_ffn / dense_ffn
    flops = 18.0 * tokens * hidden_size * active_ffn
    med_tot = statistics.median(tot_times)
    med_fwd = statistics.median(fwd_times)
    med_bwd = statistics.median(bwd_times)
    tflops = flops / (med_tot * 1e-3) / 1e12

    del norm, mlp, x, grad_out, out
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "name": name,
        "precision": precision,
        "seq_len": seq_len,
        "mbs": mbs,
        "tokens": tokens,
        "hidden_size": hidden_size,
        "dense_ffn": dense_ffn,
        "num_experts": num_experts or 0,
        "moe_ffn": moe_ffn or 0,
        "topk": topk or 0,
        "active_ffn": active_ffn,
        "active_ratio": active_ratio,
        "grouped_gemm": moe_grouped_gemm,
        "permute_fusion": moe_permute_fusion,
        "fp8_pad": moe_router_padding_for_fp8,
        "force_balance": moe_force_balance,
        "dispatcher": dispatcher if is_moe else "none",
        "params_M": round(n_params / 1e6, 3),
        "fwd_ms": round(med_fwd, 3),
        "bwd_ms": round(med_bwd, 3),
        "total_ms": round(med_tot, 3),
        "tflops": round(tflops, 2),
        "peak_mem_mb": round(peak_mem_mb, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden-size", type=int, default=2048)
    ap.add_argument("--dense-ffn", type=int, default=6144)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--mbs", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    init_dist()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | H={args.hidden_size} dense_FFN={args.dense_ffn} seq={args.seq_len} mbs={args.mbs} (T={args.seq_len * args.mbs})")

    # Cases per precision
    case_specs = [
        # (label, E, E_ffn, topk, grouped, permute_fuse, fp8_pad, force_bal, dispatcher)
        ("dense_6144", None, None, None, False, False, False, False, "alltoall"),
        # Main PLAN.md design: 16 experts x 768 (2x total capacity), k=2,3,4
        ("moe_16x768_k2_te_fused", 16, 768, 2, True, True, True, True, "alltoall"),
        ("moe_16x768_k3_te_fused", 16, 768, 3, True, True, True, True, "alltoall"),
        ("moe_16x768_k4_te_fused", 16, 768, 4, True, True, True, True, "alltoall"),
        # Natural (unforced) router balance check for k=2,3
        ("moe_16x768_k2_te_natural", 16, 768, 2, True, True, True, False, "alltoall"),
        ("moe_16x768_k3_te_natural", 16, 768, 3, True, True, True, False, "alltoall"),
        # Ablate permute_fusion and SequentialMLP on k=2
        ("moe_16x768_k2_te_nofuse", 16, 768, 2, True, False, True, True, "alltoall"),
        ("moe_16x768_k2_seqmlp", 16, 768, 2, False, True, False, True, "alltoall"),
        # Alternative granularity: 8 experts x 1536 (same 2x capacity, 2x wider experts)
        ("moe_8x1536_k1_te_fused", 8, 1536, 1, True, True, True, True, "alltoall"),
        ("moe_8x1536_k2_te_fused", 8, 1536, 2, True, True, True, True, "alltoall"),
        # Finer granularity: 32 experts x 384 (same 2x capacity, half-width experts)
        ("moe_32x384_k4_te_fused", 32, 384, 4, True, True, True, True, "alltoall"),
    ]

    results = []
    for prec in ["bf16", "fp8"]:
        print(f"\n================ PRECISION: {prec.upper()} ================")
        dense_res = None
        for spec in case_specs:
            label, E, E_ffn, topk, grouped, pfuse, fp8_pad, fbal, disp = spec
            use_fp8_pad = fp8_pad if (prec == "fp8" and E is not None and grouped) else False
            try:
                r = bench_case(
                    name=label,
                    seq_len=args.seq_len,
                    mbs=args.mbs,
                    hidden_size=args.hidden_size,
                    dense_ffn=args.dense_ffn,
                    num_experts=E,
                    moe_ffn=E_ffn,
                    topk=topk,
                    moe_grouped_gemm=grouped,
                    moe_permute_fusion=pfuse,
                    moe_router_padding_for_fp8=use_fp8_pad,
                    moe_force_balance=fbal,
                    dispatcher=disp,
                    precision=prec,
                    warmup=args.warmup,
                    iters=args.iters,
                )
                if label == "dense_6144":
                    dense_res = r
                if dense_res is not None:
                    r["speedup_vs_dense"] = round(dense_res["total_ms"] / r["total_ms"], 3)
                    r["rel_layer_time"] = round(r["total_ms"] / dense_res["total_ms"], 3)
                    r["moe_rel_tflops"] = round(r["tflops"] / dense_res["tflops"], 3)
                    # PLAN.md formula: 0.4 + 0.6 * (moe_time / dense_time)
                    r["est_model_rel_time"] = round(0.4 + 0.6 * (r["total_ms"] / dense_res["total_ms"]), 3)
                    r["est_model_saving_pct"] = round((1.0 - r["est_model_rel_time"]) * 100.0, 1)
                results.append(r)
                print(
                    f"{label:28s} | fwd={r['fwd_ms']:6.2f} bwd={r['bwd_ms']:6.2f} "
                    f"tot={r['total_ms']:6.2f} ms | {r['tflops']:6.1f} TF/s | "
                    f"rel_TF={r.get('moe_rel_tflops', 1.0):5.2f} | "
                    f"layer_t={r.get('rel_layer_time', 1.0):5.2f}x | "
                    f"est_save={r.get('est_model_saving_pct', 0.0):+5.1f}% | "
                    f"mem={r['peak_mem_mb']:6.0f} MB"
                )
            except Exception as exc:
                err_rec = {"name": label, "precision": prec, "error": f"{type(exc).__name__}: {exc}"}
                results.append(err_rec)
                print(f"{label:28s} | FAILED: {type(exc).__name__}: {exc}")

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(
                {
                    "gpu": gpu_name,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "args": vars(args),
                    "results": results,
                },
                f,
                indent=2,
            )
        print(f"\nSaved JSON to {args.out_json}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
