#!/usr/bin/env python3
"""Unit test + H100 benchmark for Fused Triton FP8 (_scaled_grouped_mm) MoE vs
BF16 FastGroupedMoE v2 and TE blockwise FP8 Dense at Puro-2B scale (H=2048, dense FFN=6144).
"""

import json
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Float8BlockScaling, Format

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fast_moe.fp8_triton_ops import (
    _FP8GroupedMLPOnlyFn,
    compute_padded_routing_indices,
    fused_permute_pad_fp8,
)
from fast_moe.triton_ops import (
    FastGroupedMoEBlock,
    fast_moe_permute,
    fast_moe_unpermute_weighted,
    triton_swiglu,
)


def time_gpu(fn, w=10, it=30):
    for _ in range(w):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(it):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


class FastFP8GroupedMoEBlock(torch.nn.Module):
    """Full zero-sync FP8 MoE block: fused permute+pad+FP8 -> _scaled_grouped_mm -> fused SwiGLU+FP8 -> _scaled_grouped_mm -> Triton unpermute."""

    def __init__(self, hidden_size, num_experts, moe_ffn, topk, init_std=0.018):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.moe_ffn = moe_ffn
        self.topk = topk
        self.router_weight = torch.nn.Parameter(torch.empty(num_experts, hidden_size, dtype=torch.bfloat16))
        self.weight_fc1 = torch.nn.Parameter(torch.empty(num_experts, 2 * moe_ffn, hidden_size, dtype=torch.bfloat16))
        self.weight_fc2 = torch.nn.Parameter(torch.empty(num_experts, hidden_size, moe_ffn, dtype=torch.bfloat16))
        torch.nn.init.normal_(self.router_weight, 0.0, init_std)
        torch.nn.init.normal_(self.weight_fc1, 0.0, init_std)
        torch.nn.init.normal_(self.weight_fc2, 0.0, init_std)

    def forward(self, x: torch.Tensor):
        T, H = x.shape
        logits = F.linear(x, self.router_weight).float()
        topk_vals, topk_idx = torch.topk(logits, self.topk, dim=-1)
        probs = torch.softmax(topk_vals, dim=-1).to(x.dtype)

        tok_ids, dst_row, inv_dst, counts, pad_starts, pad_counts, pad_offs, m_pad_max = (
            compute_padded_routing_indices(topk_idx, self.num_experts, align=16)
        )
        # Padded BF16 buffer (only needed for BF16 wgrad) + FP8 buffer
        x_pad_bf16 = torch.zeros((m_pad_max, H), device=x.device, dtype=x.dtype)
        # Scatter/gather into x_pad_bf16 via our zero-atomic permute? For clean autograd to x,
        # use fast_moe_permute into unpadded or padded autograd function!
        x_pad_fp8, sx = fused_permute_pad_fp8(
            x, tok_ids, dst_row, counts, pad_starts, pad_counts, m_pad_max
        )
        # Use custom padded permute autograd to get x_pad_bf16 connected to x
        x_pad_bf16 = _PaddedPermuteFn.apply(x, tok_ids, dst_row, inv_dst, m_pad_max, self.topk)
        fc2_pad = _FP8GroupedMLPOnlyFn.apply(
            x_pad_bf16, x_pad_fp8, sx, self.weight_fc1, self.weight_fc2,
            counts, pad_starts, pad_counts, pad_offs,
        )
        out = fast_moe_unpermute_weighted(fc2_pad, probs, inv_dst, self.topk)
        return out


import triton
import triton.language as tl


@triton.jit
def _pad_permute_fwd_kernel(X_ptr, Y_ptr, TokIds_ptr, DstRow_ptr, M, H, sx, sy, BLOCK_H: tl.constexpr):
    s = tl.program_id(0)
    bh = tl.program_id(1)
    if s >= M:
        return
    tok = tl.load(TokIds_ptr + s)
    dst = tl.load(DstRow_ptr + s)
    offs = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    val = tl.load(X_ptr + tok * sx + offs, mask=mask)
    tl.store(Y_ptr + dst * sy + offs, val, mask=mask)


class _PaddedPermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, tok_ids, dst_row, inv_dst, m_pad_max, topk):
        x = x.contiguous()
        T, H = x.shape
        M = tok_ids.numel()
        y = torch.zeros((m_pad_max, H), device=x.device, dtype=x.dtype)
        BLOCK_H = 512 if H >= 512 else triton.next_power_of_2(H)
        _pad_permute_fwd_kernel[(M, triton.cdiv(H, BLOCK_H))](
            x, y, tok_ids, dst_row, M, H, x.stride(0), y.stride(0), BLOCK_H=BLOCK_H, num_warps=4
        )
        ctx.save_for_backward(inv_dst)
        ctx.T, ctx.H, ctx.topk = T, H, topk
        return y

    @staticmethod
    def backward(ctx, grad_y):
        from fast_moe.triton_ops import _moe_permute_bwd_kernel

        (inv_dst,) = ctx.saved_tensors
        grad_y = grad_y.contiguous()
        T, H, topk = ctx.T, ctx.H, ctx.topk
        grad_x = torch.empty((T, H), device=grad_y.device, dtype=grad_y.dtype)
        BLOCK_H = 512 if H >= 512 else triton.next_power_of_2(H)
        _moe_permute_bwd_kernel[(T, triton.cdiv(H, BLOCK_H))](
            grad_y, grad_x, inv_dst, T, H, grad_y.stride(0), grad_x.stride(0),
            K=topk, BLOCK_H=BLOCK_H, num_warps=4,
        )
        return grad_x, None, None, None, None, None


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    # 1. Numerical parity check: FastFP8GroupedMoEBlock vs BF16 FastGroupedMoEBlock
    torch.manual_seed(0)
    T_t, H_t, E_t, F_t, k_t = 512, 512, 8, 256, 2
    ref = FastGroupedMoEBlock(H_t, E_t, F_t, k_t, aux_loss_coeff=0.0).cuda()
    fp8 = FastFP8GroupedMoEBlock(H_t, E_t, F_t, k_t).cuda()
    with torch.no_grad():
        fp8.router_weight.copy_(ref.router_weight)
        fp8.weight_fc1.copy_(ref.weight_fc1)
        fp8.weight_fc2.copy_(ref.weight_fc2)
    xr = torch.randn(T_t, H_t, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    xf = xr.detach().clone().requires_grad_(True)
    go = torch.randn(T_t, H_t, device="cuda", dtype=torch.bfloat16)

    yr, _ = ref(xr)
    yr.backward(go)
    yf = fp8(xf)
    yf.backward(go)

    def rel(a, b):
        return (a.float() - b.float()).norm().item() / (b.float().norm().item() + 1e-8)

    print(
        f"[PARITY FP8 vs BF16] out={rel(yf, yr):.3f} gx={rel(xf.grad, xr.grad):.3f} "
        f"gw1={rel(fp8.weight_fc1.grad, ref.weight_fc1.grad):.3f} gw2={rel(fp8.weight_fc2.grad, ref.weight_fc2.grad):.3f}"
    )
    assert rel(yf, yr) < 0.12 and rel(fp8.weight_fc1.grad, ref.weight_fc1.grad) < 0.15 and rel(fp8.weight_fc2.grad, ref.weight_fc2.grad) < 0.15

    # 2. Zero-sync check
    torch.cuda.set_sync_debug_mode("error")
    try:
        xf.grad = None
        fp8.zero_grad(set_to_none=True)
        y_chk = fp8(xf)
        y_chk.backward(go)
        print("[SYNC CHECK] FastFP8GroupedMoEBlock: ZERO CUDA SYNCS!")
    except RuntimeError as e:
        print(f"[SYNC CHECK] CAUGHT SYNC: {e}")
    finally:
        torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()

    # 3. Benchmark at Puro-2B scale (H=2048, dense FFN=6144)
    H, DENSE_FFN = 2048, 6144
    recipe = Float8BlockScaling(fp8_format=Format.E4M3)
    out_json = {}
    for mbs in [2, 4]:
        T = 4096 * mbs
        x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

        # TE FP8 Dense
        fc1 = te.Linear(H, 2 * DENSE_FFN, bias=False, params_dtype=torch.bfloat16).cuda()
        fc2 = te.Linear(DENSE_FFN, H, bias=False, params_dtype=torch.bfloat16).cuda()

        def dense_fp8_step():
            x.grad = None
            fc1.zero_grad(set_to_none=True)
            fc2.zero_grad(set_to_none=True)
            with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                y = fc2(triton_swiglu(fc1(x)))
            y.backward(g)

        d_fp8 = time_gpu(dense_fp8_step)
        print(f"\n=== MBS={mbs} (T={T}) | TE FP8 Dense (triton_swiglu): {d_fp8:.3f} ms ===")
        mres = {"dense_fp8_ms": round(d_fp8, 3), "cases": {}}
        for label, E, Ef, k in [("16x768_k2", 16, 768, 2), ("16x768_k3", 16, 768, 3), ("8x1536_k1", 8, 1536, 1)]:
            b_bf16 = FastGroupedMoEBlock(H, E, Ef, k, aux_loss_coeff=0.0).cuda()
            b_fp8 = FastFP8GroupedMoEBlock(H, E, Ef, k).cuda()

            def s_bf16():
                x.grad = None
                b_bf16.zero_grad(set_to_none=True)
                o, _ = b_bf16(x)
                o.backward(g)

            def s_fp8():
                x.grad = None
                b_fp8.zero_grad(set_to_none=True)
                o = b_fp8(x)
                o.backward(g)

            t_bf = time_gpu(s_bf16)
            t_fp = time_gpu(s_fp8)
            rel_fp = t_fp / d_fp8
            save_fp = (1.0 - (0.4595 + 0.5405 * rel_fp)) * 100.0
            mres["cases"][label] = {
                "bf16_ms": round(t_bf, 3),
                "fp8_ms": round(t_fp, 3),
                "fp8_rel_vs_dense_fp8": round(rel_fp, 3),
                "est_2B_save_pct": round(save_fp, 1),
            }
            print(
                f"  {label:12s} | BF16={t_bf:.3f} ms | FusedFP8={t_fp:.3f} ms "
                f"({t_bf/t_fp:.2f}x vs BF16, {rel_fp:.3f}x vs FP8 Dense, est_2B_save={save_fp:+5.1f}%)"
            )
            del b_bf16, b_fp8
        out_json[f"mbs{mbs}"] = mres

    out_p = os.environ.get("OUT_JSON", "")
    if out_p:
        os.makedirs(os.path.dirname(out_p) or ".", exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(out_json, f, indent=2)
        print(f"\nSaved JSON to {out_p}")


if __name__ == "__main__":
    main()
