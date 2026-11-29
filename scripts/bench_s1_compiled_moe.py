#!/usr/bin/env python3
"""Test how fast an MoE layer at Puro-2B size (H=2048, dense FFN=6144) can run
when replacing Megatron's CPU-launch-bound TEGroupedMLP with:
  1. Single-kernel torch._grouped_mm (eager & torch.compile) in BF16
  2. Native FP8 torch._scaled_grouped_mm (if supported for H100 shapes)
  3. Megatron/TE fused permute (moe_permute / moe_unpermute) + torch._grouped_mm
"""

import argparse
import json
import os
import statistics

import torch
import torch.nn.functional as F
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Float8BlockScaling, Format


def time_gpu(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    return statistics.median(times)


def bench_bf16_dense(T, H, FFN):
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(H, 2 * FFN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(FFN, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    go = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

    def step():
        x.grad = w1.grad = w2.grad = None
        h = x @ w1
        a, b = h.chunk(2, dim=-1)
        out = (F.silu(a) * b) @ w2
        out.backward(go)

    ms = time_gpu(step)
    flops = 18.0 * T * H * FFN
    return ms, flops / (ms * 1e-3) / 1e12


def bench_fp8_dense_te(T, H, FFN):
    fc1 = te.Linear(H, 2 * FFN, bias=False, params_dtype=torch.bfloat16).cuda()
    fc2 = te.Linear(FFN, H, bias=False, params_dtype=torch.bfloat16).cuda()
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    go = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
    recipe = Float8BlockScaling(fp8_format=Format.E4M3)

    def step():
        x.grad = None
        fc1.zero_grad(set_to_none=True)
        fc2.zero_grad(set_to_none=True)
        with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
            h = fc1(x)
            a, b = h.chunk(2, dim=-1)
            out = fc2(F.silu(a) * b)
        out.backward(go)

    ms = time_gpu(step)
    flops = 18.0 * T * H * FFN
    return ms, flops / (ms * 1e-3) / 1e12


def bench_te_permute_plus_gmm(T, H, E, E_ffn, k):
    """Combine TE's fused CUDA permute/unpermute kernels with single-kernel torch._grouped_mm."""
    from transformer_engine.pytorch.permutation import moe_permute, moe_unpermute

    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    rw = torch.randn(H, E, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(E, H, 2 * E_ffn, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(E, E_ffn, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    go = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

    def step():
        x.grad = rw.grad = w1.grad = w2.grad = None
        logits = (x @ rw).float()
        topk_vals, topk_idx = torch.topk(logits, k, dim=-1)
        probs = torch.softmax(topk_vals, dim=-1).to(torch.bfloat16)
        routing_map = torch.zeros(T, E, device="cuda", dtype=torch.int32)
        routing_map.scatter_(1, topk_idx, 1)
        counts = routing_map.sum(dim=0, dtype=torch.int32)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        x_perm, row_id_map = moe_permute(x, routing_map, num_out_tokens=T * k, map_type="mask")
        h = torch._grouped_mm(x_perm, w1, offs=offs)
        a, b = h.chunk(2, dim=-1)
        y_perm = torch._grouped_mm(F.silu(a) * b, w2, offs=offs)
        full_probs = torch.zeros(T, E, device="cuda", dtype=torch.bfloat16)
        full_probs.scatter_(1, topk_idx, probs)
        out = moe_unpermute(y_perm, row_id_map, merging_probs=full_probs, map_type="mask")
        out.backward(go)

    ms = time_gpu(step)
    flops = 18.0 * T * H * (E_ffn * k)
    return ms, flops / (ms * 1e-3) / 1e12


def bench_compiled_gmm(T, H, E, E_ffn, k):
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    rw = torch.randn(H, E, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(E, H, 2 * E_ffn, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(E, E_ffn, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    go = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

    @torch.compile
    def swiglu_fn(h):
        a, b = h.chunk(2, dim=-1)
        return F.silu(a) * b

    def step():
        x.grad = rw.grad = w1.grad = w2.grad = None
        logits = (x @ rw).float()
        topk_vals, topk_idx = torch.topk(logits, k, dim=-1)
        weights = torch.softmax(topk_vals, dim=-1).to(torch.bfloat16)
        flat_e = topk_idx.reshape(-1)
        order = torch.argsort(flat_e, stable=False)
        tok_ids = order // k
        counts = torch.bincount(flat_e, minlength=E).to(torch.int32)
        offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
        x_perm = x.index_select(0, tok_ids)
        h = torch._grouped_mm(x_perm, w1, offs=offs)
        y_perm = torch._grouped_mm(swiglu_fn(h), w2, offs=offs)
        y_w = y_perm * weights.reshape(-1)[order].unsqueeze(-1)
        out = torch.zeros_like(x)
        out.index_add_(0, tok_ids, y_w)
        out.backward(go)

    ms = time_gpu(step, warmup=15, iters=30)
    flops = 18.0 * T * H * (E_ffn * k)
    return ms, flops / (ms * 1e-3) / 1e12


def bench_fp8_scaled_gmm_fwd(T, H, E, E_ffn, k):
    """Test native FP8 torch._scaled_grouped_mm forward GEMM speed (rowwise scaling)."""
    M_tot = T * k
    per_e = (M_tot // E // 16) * 16
    M_tot = per_e * E
    offs = torch.arange(1, E + 1, device="cuda", dtype=torch.int32) * per_e

    a_fp8 = torch.randn(M_tot, H, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    b1_fp8 = torch.randn(E, 2 * E_ffn, H, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).transpose(1, 2)
    b2_fp8 = torch.randn(E, H, E_ffn, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).transpose(1, 2)
    h_fp8 = torch.randn(M_tot, E_ffn, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)

    sa = torch.ones(M_tot, device="cuda", dtype=torch.float32)
    sb1 = torch.ones(E, 2 * E_ffn, device="cuda", dtype=torch.float32)
    sh = torch.ones(M_tot, device="cuda", dtype=torch.float32)
    sb2 = torch.ones(E, H, device="cuda", dtype=torch.float32)

    def fwd_gemms():
        y1 = torch._scaled_grouped_mm(a_fp8, b1_fp8, sa, sb1, offs=offs, out_dtype=torch.bfloat16)
        y2 = torch._scaled_grouped_mm(h_fp8, b2_fp8, sh, sb2, offs=offs, out_dtype=torch.bfloat16)
        return y1, y2

    fwd_ms = time_gpu(fwd_gemms)
    # Approximate fwd+bwd GEMM time = 3x fwd GEMMs
    est_tot_ms = fwd_ms * 3.0
    flops_fwd = 6.0 * M_tot * H * E_ffn
    return fwd_ms, est_tot_ms, flops_fwd / (fwd_ms * 1e-3) / 1e12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    all_res = {}
    for mbs in [2, 4]:
        T = 4096 * mbs
        H, FFN = 2048, 6144
        print(f"\n================ MBS={mbs} (T={T}) ================")
        d_bf16_ms, d_bf16_tf = bench_bf16_dense(T, H, FFN)
        d_fp8_ms, d_fp8_tf = bench_fp8_dense_te(T, H, FFN)
        print(f"Dense BF16 (torch)     : {d_bf16_ms:6.3f} ms | {d_bf16_tf:6.1f} TF/s")
        print(f"Dense FP8  (TE blkwise): {d_fp8_ms:6.3f} ms | {d_fp8_tf:6.1f} TF/s")
        res = {
            "dense_bf16": {"ms": round(d_bf16_ms, 3), "tflops": round(d_bf16_tf, 1)},
            "dense_fp8_te": {"ms": round(d_fp8_ms, 3), "tflops": round(d_fp8_tf, 1)},
            "moe": {},
        }
        for k in [2, 3, 4]:
            entry = {}
            try:
                ms, tf = bench_compiled_gmm(T, H, 16, 768, k)
                rel = ms / d_bf16_ms
                save_54 = (1.0 - (0.4595 + 0.5405 * rel)) * 100.0
                entry["compiled_swiglu_gmm_bf16"] = {"ms": round(ms, 3), "tflops": round(tf, 1), "rel_vs_dense": round(rel, 3), "est_save_54pct_mlp": round(save_54, 1)}
                print(f"MoE 16x768 k={k} compiled-swiglu + gmm (BF16): {ms:6.3f} ms | {tf:6.1f} TF/s | {rel:.3f}x dense | est_save={save_54:+5.1f}%")
            except Exception as e:
                entry["compiled_swiglu_gmm_bf16"] = {"error": f"{type(e).__name__}: {e}"}
                print(f"MoE 16x768 k={k} compiled FAILED: {type(e).__name__}: {e}")

            try:
                fms, ems, tf = bench_fp8_scaled_gmm_fwd(T, H, 16, 768, k)
                rel = ems / d_fp8_ms
                save_54_gemm_only = (1.0 - (0.4595 + 0.5405 * rel)) * 100.0
                entry["fp8_scaled_gmm_only_est"] = {"fwd_ms": round(fms, 3), "est_3x_ms": round(ems, 3), "fwd_tflops": round(tf, 1), "est_rel_vs_fp8_dense": round(rel, 3), "est_save_gemm_only_54pct_mlp": round(save_54_gemm_only, 1)}
                print(f"MoE 16x768 k={k} FP8 _scaled_grouped_mm ONLY : fwd={fms:6.3f} ms (3x={ems:6.3f} ms) | {tf:6.1f} TF/s | {rel:.3f}x fp8_dense | ceiling_save={save_54_gemm_only:+5.1f}%")
            except Exception as e:
                entry["fp8_scaled_gmm_only_est"] = {"error": f"{type(e).__name__}: {e}"}
                print(f"MoE 16x768 k={k} FP8 _scaled_grouped_mm FAILED: {type(e).__name__}: {e}")

            res["moe"][f"k{k}"] = entry
        all_res[f"mbs{mbs}"] = res

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(all_res, f, indent=2)
        print(f"\nSaved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
