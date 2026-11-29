#!/usr/bin/env python3
"""Diagnostic breakdown for S1: separate Megatron MoELayer stage timings and
measure the true single-kernel GPU ceiling with PyTorch native torch._grouped_mm.

Run via torchrun (1 GPU):
    python -m torch.distributed.run --nproc-per-node 1 scripts/bench_s1_breakdown.py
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
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_mlp_module_spec_for_backend
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import TransformerConfig


def init_dist():
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29531")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        dist.init_process_group(
            backend="nccl",
            rank=int(os.environ.get("RANK", "0")),
            world_size=int(os.environ.get("WORLD_SIZE", "1")),
        )
    parallel_state.initialize_model_parallel(1, 1, expert_model_parallel_size=1)
    model_parallel_cuda_manual_seed(42)


def time_fn(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    wall_ms = []
    gpu_ms = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gpu_ms.append(e0.elapsed_time(e1))
        wall_ms.append((t1 - t0) * 1e3)
    return statistics.median(gpu_ms), statistics.median(wall_ms)


def breakdown_megatron_moe(seq_len=4096, mbs=2, hidden=2048, num_experts=16, moe_ffn=768, topk=2, precision="bf16"):
    kwargs = dict(
        num_layers=1,
        hidden_size=hidden,
        ffn_hidden_size=6144,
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
        num_moe_experts=num_experts,
        moe_ffn_hidden_size=moe_ffn,
        moe_router_topk=topk,
        moe_grouped_gemm=True,
        moe_use_legacy_grouped_gemm=False,
        moe_token_dispatcher_type="alltoall",
        moe_router_load_balancing_type="aux_loss",
        moe_aux_loss_coeff=0.01,
        moe_router_dtype="fp32",
        moe_permute_fusion=True,
        moe_router_padding_for_quantization=(precision == "fp8"),
        moe_router_force_load_balancing=False,
    )
    if precision == "fp8":
        kwargs["fp8"] = "e4m3"
        kwargs["fp8_recipe"] = "blockwise"
    cfg = TransformerConfig(**kwargs)
    pg = ProcessGroupCollection.use_mpu_process_groups()
    spec = get_mlp_module_spec_for_backend(TESpecProvider(), num_experts=num_experts, moe_grouped_gemm=True)
    moe = build_module(spec, config=cfg, layer_number=1, pg_collection=pg).cuda()

    x = torch.randn(seq_len, mbs, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad_out = torch.randn_like(x)
    fp8_recipe = Float8BlockScaling(fp8_format=Format.E4M3)
    ctx = (lambda: te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe)) if precision == "fp8" else nullcontext

    # Warmup full forward + backward
    for _ in range(10):
        x.grad = None
        moe.zero_grad(set_to_none=True)
        with ctx():
            out, _ = moe(x)
        out.backward(grad_out)
    torch.cuda.synchronize()

    # Stage breakdown inside forward + backward
    stages = {k: [] for k in ["router", "dispatch_perm", "experts_fwd", "unperm", "total_fwd", "total_bwd"]}
    for _ in range(30):
        x.grad = None
        moe.zero_grad(set_to_none=True)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
        ev[0].record()
        with ctx():
            probs, routing_map = moe.route(x)
            ev[1].record()
            h_pre, probs_pre = moe.preprocess(x, probs, routing_map)
            h_disp, probs_disp = moe.dispatch(h_pre, probs_pre)
            dispatched, tokens_per_expert, permuted_probs = (
                moe.token_dispatcher.dispatch_postprocess(h_disp, probs_disp)
            )
            ev[2].record()
            expert_out, mlp_bias = moe.experts(dispatched, tokens_per_expert, permuted_probs)
            ev[3].record()
            out_pre = moe.token_dispatcher.combine_preprocess(expert_out)
            out_comb = moe.combine(out_pre)
            out = moe.token_dispatcher.combine_postprocess(out_comb)
            ev[4].record()
        out.backward(grad_out)
        ev[5].record()
        torch.cuda.synchronize()

        stages["router"].append(ev[0].elapsed_time(ev[1]))
        stages["dispatch_perm"].append(ev[1].elapsed_time(ev[2]))
        stages["experts_fwd"].append(ev[2].elapsed_time(ev[3]))
        stages["unperm"].append(ev[3].elapsed_time(ev[4]))
        stages["total_fwd"].append(ev[0].elapsed_time(ev[4]))
        stages["total_bwd"].append(ev[4].elapsed_time(ev[5]))

    res = {k: round(statistics.median(v), 3) for k, v in stages.items()}
    res["total"] = round(res["total_fwd"] + res["total_bwd"], 3)
    del moe, x, grad_out, out
    gc.collect()
    torch.cuda.empty_cache()
    return res


def bench_grouped_mm_ceiling(seq_len=4096, mbs=2, hidden=2048, dense_ffn=6144, num_experts=16, moe_ffn=768, topk=2):
    """Benchmark pure GPU Dense MLP (torch.mm + SwiGLU) vs MoE using PyTorch native
    torch._grouped_mm (single-kernel CUTLASS/cuBLAS grouped GEMM) including token permute + unpermute!"""
    T = seq_len * mbs
    results = {}

    # 1. Pure PyTorch Dense BF16 SwiGLU MLP
    x = torch.randn(T, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(hidden, 2 * dense_ffn, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(dense_ffn, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    go = torch.randn(T, hidden, device="cuda", dtype=torch.bfloat16)

    def dense_step():
        x.grad = w1.grad = w2.grad = None
        h = x @ w1
        a, b = h.chunk(2, dim=-1)
        out = (F.silu(a) * b) @ w2
        out.backward(go)

    g_ms, w_ms = time_fn(dense_step)
    flops_dense = 18.0 * T * hidden * dense_ffn
    results["torch_dense_bf16"] = {
        "gpu_ms": round(g_ms, 3),
        "wall_ms": round(w_ms, 3),
        "tflops": round(flops_dense / (g_ms * 1e-3) / 1e12, 1),
    }

    # Check if torch._grouped_mm is available
    has_gmm = hasattr(torch, "_grouped_mm")
    results["has_torch_grouped_mm"] = has_gmm
    if not has_gmm:
        return results

    # 2. Pure PyTorch _grouped_mm MoE (BF16) for k=2,3,4
    #    Includes: router matmul + topk + argsort permute + grouped_mm fc1 + SwiGLU + grouped_mm fc2 + weighted scatter-add unpermute
    for k in [2, 3, 4]:
        router_w = torch.randn(hidden, num_experts, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        # Weight shape for _grouped_mm: (E, K, N)
        e_w1 = torch.randn(num_experts, hidden, 2 * moe_ffn, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        e_w2 = torch.randn(num_experts, moe_ffn, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        # (a) GEMM + SwiGLU ONLY (balanced tokens, already permuted, no router/permute)
        M_tot = T * k
        # Ensure offsets are multiples of 16 for tensor core grouped_mm
        per_e = M_tot // num_experts
        offs = torch.arange(1, num_experts + 1, device="cuda", dtype=torch.int32) * per_e
        xp = torch.randn(M_tot, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        gop = torch.randn(M_tot, hidden, device="cuda", dtype=torch.bfloat16)

        def gmm_only_step():
            xp.grad = e_w1.grad = e_w2.grad = None
            h = torch._grouped_mm(xp, e_w1, offs=offs)
            a, b = h.chunk(2, dim=-1)
            out = torch._grouped_mm(F.silu(a) * b, e_w2, offs=offs)
            out.backward(gop)

        try:
            g_only, w_only = time_fn(gmm_only_step)
            flops_moe = 18.0 * T * hidden * (moe_ffn * k)
            results[f"gmm_only_16x768_k{k}_bf16"] = {
                "gpu_ms": round(g_only, 3),
                "wall_ms": round(w_only, 3),
                "tflops": round(flops_moe / (g_only * 1e-3) / 1e12, 1),
                "rel_time_vs_dense": round(g_only / g_ms, 3),
                "rel_tflops_vs_dense": round((flops_moe / g_only) / (flops_dense / g_ms), 3),
            }
        except Exception as e:
            results[f"gmm_only_16x768_k{k}_bf16"] = {"error": f"{type(e).__name__}: {e}"}

        # (b) Full MoE layer with router + permute + _grouped_mm + SwiGLU + unpermute (ZERO host sync!)
        def full_gmm_step():
            x.grad = router_w.grad = e_w1.grad = e_w2.grad = None
            logits = (x @ router_w).float()
            topk_vals, topk_idx = torch.topk(logits, k, dim=-1)
            weights = torch.softmax(topk_vals, dim=-1).to(torch.bfloat16)
            flat_e = topk_idx.reshape(-1)
            order = torch.argsort(flat_e, stable=False)
            tok_ids = order // k
            counts = torch.bincount(flat_e, minlength=num_experts).to(torch.int32)
            dyn_offs = torch.cumsum(counts, dim=0, dtype=torch.int32)

            x_perm = x.index_select(0, tok_ids)
            h = torch._grouped_mm(x_perm, e_w1, offs=dyn_offs)
            a, b = h.chunk(2, dim=-1)
            y_perm = torch._grouped_mm(F.silu(a) * b, e_w2, offs=dyn_offs)
            y_weighted = y_perm * weights.reshape(-1)[order].unsqueeze(-1)
            out = torch.zeros_like(x)
            out.index_add_(0, tok_ids, y_weighted)
            out.backward(go)

        try:
            g_full, w_full = time_fn(full_gmm_step)
            flops_moe = 18.0 * T * hidden * (moe_ffn * k)
            rel_t = g_full / g_ms
            rel_tf = (flops_moe / g_full) / (flops_dense / g_ms)
            est_save = (1.0 - (0.4 + 0.6 * rel_t)) * 100.0
            results[f"gmm_full_16x768_k{k}_bf16"] = {
                "gpu_ms": round(g_full, 3),
                "wall_ms": round(w_full, 3),
                "tflops": round(flops_moe / (g_full * 1e-3) / 1e12, 1),
                "rel_time_vs_dense": round(rel_t, 3),
                "rel_tflops_vs_dense": round(rel_tf, 3),
                "est_model_saving_pct": round(est_save, 1),
            }
        except Exception as e:
            results[f"gmm_full_16x768_k{k}_bf16"] = {"error": f"{type(e).__name__}: {e}"}

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()
    init_dist()
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    for mbs in [2, 4]:
        print(f"\n================ MBS={mbs} (T={4096 * mbs}) ================")
        out[f"mbs{mbs}"] = {}
        for prec in ["bf16", "fp8"]:
            bd = breakdown_megatron_moe(mbs=mbs, topk=2, precision=prec)
            out[f"mbs{mbs}"][f"megatron_te_16x768_k2_{prec}"] = bd
            print(
                f"Megatron TEGroupedMLP 16x768 k=2 [{prec:4s}]: "
                f"router={bd['router']:.2f} perm={bd['dispatch_perm']:.2f} "
                f"experts_fwd={bd['experts_fwd']:.2f} unperm={bd['unperm']:.2f} | "
                f"fwd={bd['total_fwd']:.2f} bwd={bd['total_bwd']:.2f} tot={bd['total']:.2f} ms"
            )
        gmm = bench_grouped_mm_ceiling(mbs=mbs)
        out[f"mbs{mbs}"]["torch_grouped_mm_bf16"] = gmm
        print("--- PyTorch native torch._grouped_mm ceiling (BF16) ---")
        for k, v in gmm.items():
            print(f"  {k:28s}: {v}")

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved JSON to {args.out_json}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
