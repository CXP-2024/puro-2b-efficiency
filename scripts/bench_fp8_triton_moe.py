#!/usr/bin/env python3
"""Unit test + H100 benchmark for FastGroupedMoE v4 Fused Triton FP8 (_scaled_grouped_mm)
vs FastGroupedMoE v3 BF16 and TE blockwise FP8 Dense at exact Puro-2B scale (H=2048, FFN=6144).
"""

import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Float8BlockScaling, Format

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fast_moe.fp8_triton_ops import (
    compute_padded_routing_indices,
    fast_fp8_grouped_experts_forward,
)
from fast_moe.triton_ops import (
    FastGroupedMoEBlock,
    fast_moe_unpermute_weighted,
    triton_sigmoid_bias_topk,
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


class FastFP8GroupedMoEBlockV4(torch.nn.Module):
    """FastGroupedMoE v4: fused sigmoid-topk + single-pass dual permute + FP8 fwd/dgrad + BF16 wgrad."""

    def __init__(self, hidden_size, num_experts, moe_ffn, topk, init_std=0.018):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.moe_ffn = moe_ffn
        self.topk = topk
        self.router_weight = torch.nn.Parameter(torch.empty(num_experts, hidden_size, dtype=torch.bfloat16))
        self.register_buffer("expert_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.weight_fc1 = torch.nn.Parameter(torch.empty(num_experts, 2 * moe_ffn, hidden_size, dtype=torch.bfloat16))
        self.weight_fc2 = torch.nn.Parameter(torch.empty(num_experts, hidden_size, moe_ffn, dtype=torch.bfloat16))
        torch.nn.init.normal_(self.router_weight, 0.0, init_std)
        torch.nn.init.normal_(self.weight_fc1, 0.0, init_std)
        torch.nn.init.normal_(self.weight_fc2, 0.0, init_std)

    def forward(self, x: torch.Tensor):
        logits = F.linear(x, self.router_weight)
        probs, topk_idx, _ = triton_sigmoid_bias_topk(
            logits, self.expert_bias, self.topk, x.dtype, compute_pi=False
        )
        tok_ids, dst_row, inv_dst, counts, pad_starts, pad_counts, pad_offs, m_pad_max = (
            compute_padded_routing_indices(topk_idx, self.num_experts, align=16)
        )
        return fast_fp8_grouped_experts_forward(
            x, probs, self.weight_fc1, self.weight_fc2,
            tok_ids, dst_row, inv_dst, counts, pad_starts, pad_counts, pad_offs, m_pad_max, self.topk,
        )


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")

    # 1. Numerical parity check: FastFP8GroupedMoEBlockV4 vs BF16 reference (exact sigmoid+bias routing!)
    torch.manual_seed(0)
    T_t, H_t, E_t, F_t, k_t = 512, 512, 16, 256, 2
    ref = FastGroupedMoEBlock(H_t, E_t, F_t, k_t, aux_loss_coeff=0.0).cuda()
    fp8 = FastFP8GroupedMoEBlockV4(H_t, E_t, F_t, k_t).cuda()
    with torch.no_grad():
        fp8.router_weight.copy_(ref.router_weight)
        fp8.weight_fc1.copy_(ref.weight_fc1)
        fp8.weight_fc2.copy_(ref.weight_fc2)
    xr = torch.randn(T_t, H_t, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    xf = xr.detach().clone().requires_grad_(True)
    go = torch.randn(T_t, H_t, device="cuda", dtype=torch.bfloat16)

    # Exact sigmoid-bias BF16 reference
    logits_r = F.linear(xr, ref.router_weight)
    probs_r, topk_r, _ = triton_sigmoid_bias_topk(logits_r, torch.zeros(E_t, device="cuda"), k_t, xr.dtype, compute_pi=False)
    from fast_moe.triton_ops import compute_routing_indices, fast_moe_permute
    tok_r, inv_r, _, offs_r = compute_routing_indices(topk_r, E_t)
    xp_r = fast_moe_permute(xr, tok_r, inv_r, k_t)
    fc1_r = torch._grouped_mm(xp_r, ref.weight_fc1.transpose(1, 2), offs=offs_r)
    fc2_r = torch._grouped_mm(triton_swiglu(fc1_r), ref.weight_fc2.transpose(1, 2), offs=offs_r)
    yr = fast_moe_unpermute_weighted(fc2_r, probs_r, inv_r, k_t)
    yr.backward(go)

    yf = fp8(xf)
    yf.backward(go)

    def rel(a, b):
        return (a.float() - b.float()).norm().item() / (b.float().norm().item() + 1e-8)

    print(
        f"[PARITY FP8 v4 vs BF16 v3] out={rel(yf, yr):.4f} gx={rel(xf.grad, xr.grad):.4f} "
        f"gw1={rel(fp8.weight_fc1.grad, ref.weight_fc1.grad):.4f} gw2={rel(fp8.weight_fc2.grad, ref.weight_fc2.grad):.4f} "
        f"gr={rel(fp8.router_weight.grad, ref.router_weight.grad):.4f}"
    )
    assert rel(yf, yr) < 0.08 and rel(fp8.weight_fc1.grad, ref.weight_fc1.grad) < 0.10 and rel(fp8.weight_fc2.grad, ref.weight_fc2.grad) < 0.10

    # 2. Empty-expert stress test + Zero-sync verification
    with torch.no_grad():
        fp8.expert_bias[:10] = -100.0  # force 10 experts completely empty!
    torch.cuda.set_sync_debug_mode("error")
    try:
        xf.grad = None
        fp8.zero_grad(set_to_none=True)
        y_chk = fp8(xf)
        y_chk.backward(go)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert not torch.isnan(y_chk).any() and not torch.isnan(xf.grad).any()
    assert not torch.isnan(fp8.weight_fc1.grad).any() and not torch.isnan(fp8.weight_fc2.grad).any()
    print("[SYNC + EMPTY-EXPERT CHECK] FastFP8GroupedMoEBlockV4: PASS, ZERO CUDA SYNCS!")

    # 3. Single-layer H100 Benchmark at exact Puro-2B scale (H=2048, dense FFN=6144)
    H, DENSE_FFN = 2048, 6144
    recipe = Float8BlockScaling(fp8_format=Format.E4M3)
    out = {}
    for mbs in [2, 4]:
        T = 4096 * mbs
        x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

        # Dense BF16
        w1_d = torch.nn.Parameter(torch.randn(2 * DENSE_FFN, H, device="cuda", dtype=torch.bfloat16) * 0.018)
        w2_d = torch.nn.Parameter(torch.randn(H, DENSE_FFN, device="cuda", dtype=torch.bfloat16) * 0.018)
        def step_dense_bf16():
            x.grad = w1_d.grad = w2_d.grad = None
            y = F.linear(triton_swiglu(F.linear(x, w1_d)), w2_d)
            y.backward(g)
        t_dn_bf16 = time_gpu(step_dense_bf16)

        # TE Blockwise FP8 Dense
        fc1 = te.Linear(H, 2 * DENSE_FFN, bias=False, params_dtype=torch.bfloat16).cuda()
        fc2 = te.Linear(DENSE_FFN, H, bias=False, params_dtype=torch.bfloat16).cuda()
        def step_dense_fp8():
            x.grad = None
            fc1.zero_grad(set_to_none=True)
            fc2.zero_grad(set_to_none=True)
            with te.fp8_autocast(enabled=True, fp8_recipe=recipe):
                y = fc2(triton_swiglu(fc1(x)))
            y.backward(g)
        t_dn_fp8 = time_gpu(step_dense_fp8)

        out[f"mbs{mbs}_dense_bf16"] = round(t_dn_bf16, 4)
        out[f"mbs{mbs}_dense_te_fp8"] = round(t_dn_fp8, 4)
        print(f"\n=== mbs={mbs} (T={T}) | Dense BF16={t_dn_bf16:.3f} ms | TE FP8 Dense={t_dn_fp8:.3f} ms ===")

        for tag, E, F_e, k in [("16x768_k2", 16, 768, 2), ("16x768_k3", 16, 768, 3), ("8x1536_k1", 8, 1536, 1)]:
            m_bf16 = FastGroupedMoEBlock(H, E, F_e, k, aux_loss_coeff=0.0).cuda()
            def step_v3_bf16():
                x.grad = None
                m_bf16.zero_grad(set_to_none=True)
                y, _ = m_bf16(x)
                y.backward(g)
            t_v3 = time_gpu(step_v3_bf16)

            m_fp8 = FastFP8GroupedMoEBlockV4(H, E, F_e, k).cuda()
            def step_v4_fp8():
                x.grad = None
                m_fp8.zero_grad(set_to_none=True)
                y = m_fp8(x)
                y.backward(g)

            import os
            from fast_moe.fp8_triton_ops import clear_fp8_weight_cache
            os.environ["PURO_FAST_MOE_FP8_CACHE"] = "0"
            clear_fp8_weight_cache()
            t_v4_cold = time_gpu(step_v4_fp8)

            os.environ["PURO_FAST_MOE_FP8_CACHE"] = "1"
            clear_fp8_weight_cache()
            t_v4_cached = time_gpu(step_v4_fp8)

            # Effective amortized time over 16 microbatches/step (GBS=512, MBS=4, NGPU=8)
            t_v4_eff16 = (t_v4_cold + 15.0 * t_v4_cached) / 16.0

            out[f"mbs{mbs}_{tag}_v3_bf16"] = round(t_v3, 4)
            out[f"mbs{mbs}_{tag}_v4_cold"] = round(t_v4_cold, 4)
            out[f"mbs{mbs}_{tag}_v4_cached"] = round(t_v4_cached, 4)
            out[f"mbs{mbs}_{tag}_v4_eff16"] = round(t_v4_eff16, 4)
            print(
                f"  {tag:10s} | v3 BF16={t_v3:.3f}ms ({(1-t_v3/t_dn_fp8)*100:+.1f}% vs FP8D) | "
                f"v4.1 cold={t_v4_cold:.3f}ms | cached={t_v4_cached:.3f}ms | eff16={t_v4_eff16:.3f}ms "
                f"({(1-t_v4_eff16/t_v3)*100:+.1f}% vs v3, {(1-t_v4_eff16/t_dn_fp8)*100:+.1f}% vs FP8D)"
            )

    out_path = Path("results/fast_moe_v4_fp8_layer_h100.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
