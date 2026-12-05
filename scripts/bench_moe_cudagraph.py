#!/usr/bin/env python3
"""Sprint #4 Track C: Single-Layer CUDA Graph & Coarser-Grain Cushion Benchmark on FastGroupedMoE v3 & v4.1!

Measures exact fwd+bwd latency on Puro-2B hidden dim (H=2048, F_dense=6144) for:
  - mbs=2 (T=8192, RTX 5090 PP=4 microbatch) and mbs=4 (T=16384, PP=1/PP=2 microbatch)
  - Dense BF16 vs FastGroupedMoE v3 BF16 (eager vs CUDA-Graph captured!) vs v4.1 FP8 (eager vs CUDA-Graph!)
  - Geometries: 16x768 k=2, 16x768 k=3, 8x1536 k=1, 8x1536 k=2
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.expanduser("~/projects/puro"))
from fast_moe.fp8_triton_ops import (
    compute_padded_routing_indices,
    fast_fp8_grouped_experts_forward,
)
from fast_moe.triton_ops import (
    FastGroupedMoEBlock,
    triton_sigmoid_bias_topk,
)


class FastFP8GroupedMoEBlockV4(nn.Module):
    def __init__(self, hidden_size, num_experts, moe_ffn, topk, init_std=0.018):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.moe_ffn = moe_ffn
        self.topk = topk
        self.router_weight = nn.Parameter(torch.empty(num_experts, hidden_size, dtype=torch.bfloat16))
        self.register_buffer("expert_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.weight_fc1 = nn.Parameter(torch.empty(num_experts, 2 * moe_ffn, hidden_size, dtype=torch.bfloat16))
        self.weight_fc2 = nn.Parameter(torch.empty(num_experts, hidden_size, moe_ffn, dtype=torch.bfloat16))
        nn.init.normal_(self.router_weight, 0.0, init_std)
        nn.init.normal_(self.weight_fc1, 0.0, init_std)
        nn.init.normal_(self.weight_fc2, 0.0, init_std)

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


class DenseSwiGLU(nn.Module):
    def __init__(self, h: int, f: int):
        super().__init__()
        self.fc1 = nn.Linear(h, 2 * f, bias=False, dtype=torch.bfloat16)
        self.fc2 = nn.Linear(f, h, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.fc1(x).chunk(2, dim=-1)
        return self.fc2(F.silu(g) * u)


def bench_eager(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    ed = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    ed.record()
    torch.cuda.synchronize()
    return st.elapsed_time(ed) / iters


def bench_cudagraph(fn, warmup: int = 5, iters: int = 40) -> float:
    # Warmup on a side stream (PyTorch requirement for CUDA Graph capture)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True)
    ed = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        g.replay()
    ed.record()
    torch.cuda.synchronize()
    return st.elapsed_time(ed) / iters


def main():
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== FastGroupedMoE CUDA-Graph & Geometry Cushion Benchmark on {gpu_name} ===")
    H, F_dense = 2048, 6144
    results = {"gpu": gpu_name, "cases": {}}

    for mbs in (2, 4):
        T = mbs * 4096
        print(f"\n--- mbs={mbs} (T={T}, H={H}) ---")
        x = torch.randn(T, H, device=device, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(T, H, device=device, dtype=torch.bfloat16)

        # Dense BF16 baseline
        dense = DenseSwiGLU(H, F_dense).to(device)
        def step_dense():
            dense.zero_grad(set_to_none=False)
            x.grad = None
            y = dense(x)
            y.backward(dy)
        t_dense_e = bench_eager(step_dense)
        t_dense_g = bench_cudagraph(step_dense)
        results["cases"][f"mbs{mbs}_dense_bf16"] = {"eager_ms": round(t_dense_e, 4), "graph_ms": round(t_dense_g, 4)}
        print(f"  Dense BF16           | eager={t_dense_e:.3f} ms | graph={t_dense_g:.3f} ms ({(t_dense_g/t_dense_e-1)*100:+.1f}%)")

        geoms = [
            ("16x768_k2", 16, 768, 2),
            ("16x768_k3", 16, 768, 3),
            ("8x1536_k1", 8, 1536, 1),
            ("8x1536_k2", 8, 1536, 2),
        ]
        for gname, E, Fe, K in geoms:
            for mode_name, fp8_flag in [("v3_bf16", "0"), ("v4_fp8", "1")]:
                os.environ["PURO_FAST_MOE_FP8"] = fp8_flag
                os.environ["PURO_FAST_MOE_FP8_CACHE"] = "1"
                os.environ["PURO_MOE_TOPK_SCALE"] = "2.5"
                if fp8_flag == "0":
                    layer = FastGroupedMoEBlock(H, E, Fe, K, aux_loss_coeff=0.0).to(device)
                else:
                    layer = FastFP8GroupedMoEBlockV4(H, E, Fe, K).to(device)

                def step_moe():
                    layer.zero_grad(set_to_none=False)
                    if x.grad is not None:
                        x.grad.zero_()
                    out = layer(x)
                    y = out[0] if isinstance(out, tuple) else out
                    y.backward(dy)

                t_e = bench_eager(step_moe)
                try:
                    t_g = bench_cudagraph(step_moe)
                    g_ok = True
                except Exception as exc:
                    t_g = -1.0
                    g_ok = False
                    g_err = str(exc)[:100]
                key = f"mbs{mbs}_{gname}_{mode_name}"
                results["cases"][key] = {
                    "eager_ms": round(t_e, 4),
                    "graph_ms": round(t_g, 4) if g_ok else None,
                    "graph_gain_pct": round((t_g / t_e - 1.0) * 100, 2) if g_ok else None,
                    "vs_dense_bf16_pct": round(((t_g if g_ok else t_e) / t_dense_e - 1.0) * 100, 2),
                }
                if g_ok:
                    print(
                        f"  {gname:10s} {mode_name:8s} | eager={t_e:.3f} ms | graph={t_g:.3f} ms "
                        f"({(t_g/t_e-1)*100:+.1f}% graph, {(t_g/t_dense_e-1)*100:+.1f}% vs Dense)"
                    )
                else:
                    print(f"  {gname:10s} {mode_name:8s} | eager={t_e:.3f} ms | graph=FAILED ({g_err})")

    out_p = Path("results/s4_moe_cudagraph_cushion.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
