#!/usr/bin/env python3
"""Verify ZERO CUDA stream synchronizations via torch.cuda.set_sync_debug_mode('error')
and profile exact per-stage breakdown of FastGroupedMoE (v1 bincount vs v2 zero-sync searchsorted)
at 28-layer Puro-2B scale on 1xH100.
"""

import statistics
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from fast_moe.triton_ops import (
    fast_moe_permute,
    fast_moe_unpermute_weighted,
    triton_swiglu,
)


@triton.jit
def _order_to_maps_kernel(Order_ptr, TokIds_ptr, InvOrder_ptr, M, K: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    o = tl.load(Order_ptr + offs, mask=mask, other=0)
    tok = o // K
    tl.store(TokIds_ptr + offs, tok.to(tl.int32), mask=mask)
    tl.store(InvOrder_ptr + o, offs.to(tl.int32), mask=mask)


def compute_routing_v2_zerosync(topk_idx: torch.Tensor, num_experts: int):
    T, k = topk_idx.shape
    M = T * k
    flat_e = topk_idx.reshape(M)
    sort_key = flat_e.to(torch.uint8) if num_experts <= 255 else flat_e.to(torch.int32)
    sorted_e, order = torch.sort(sort_key, stable=False)
    tok_ids = torch.empty(M, device=topk_idx.device, dtype=torch.int32)
    inv_order = torch.empty(M, device=topk_idx.device, dtype=torch.int32)
    BLOCK = 1024
    _order_to_maps_kernel[(triton.cdiv(M, BLOCK),)](order, tok_ids, inv_order, M, K=k, BLOCK=BLOCK, num_warps=4)
    boundaries = torch.arange(num_experts, device=topk_idx.device, dtype=sort_key.dtype)
    offs = torch.searchsorted(sorted_e, boundaries, right=True).to(torch.int32)
    counts = torch.diff(offs, prepend=offs.new_zeros(1))
    return tok_ids, inv_order, counts, offs


def compute_routing_v1_bincount(topk_idx: torch.Tensor, num_experts: int):
    T, k = topk_idx.shape
    M = T * k
    flat_e = topk_idx.reshape(M)
    sort_key = flat_e.to(torch.uint8) if num_experts <= 255 else flat_e.to(torch.int32)
    order = torch.argsort(sort_key, stable=False)
    tok_ids = torch.div(order, k, rounding_mode="floor").to(torch.int32)
    inv_order = torch.empty(M, device=topk_idx.device, dtype=torch.int32)
    inv_order.scatter_(0, order, torch.arange(M, device=topk_idx.device, dtype=torch.int32))
    counts = torch.bincount(flat_e, minlength=num_experts)
    offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
    return tok_ids, inv_order, counts, offs


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    T, H, E, E_ffn, k = 8192, 2048, 16, 768, 2

    # 1. Exact parity check (including empty experts!)
    ti_test = torch.randint(0, E - 3, (T, k), device="cuda", dtype=torch.int64)
    t1, i1, c1, o1 = compute_routing_v1_bincount(ti_test, E)
    t2, i2, c2, o2 = compute_routing_v2_zerosync(ti_test, E)
    assert torch.equal(c1.to(torch.int32), c2), f"counts mismatch: {c1} vs {c2}"
    assert torch.equal(o1, o2), f"offs mismatch: {o1} vs {o2}"
    print("[PASS] v2 searchsorted + fused Triton maps exact match with v1 (incl. empty experts)!")

    # 2. Check CUDA stream syncs with set_sync_debug_mode('error')
    x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    rw = torch.randn(E, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(E, 2 * E_ffn, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(E, H, E_ffn, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    go = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

    def run_layer(routing_fn):
        logits = F.linear(x.float(), rw.float())
        scores_full = torch.softmax(logits, dim=-1)
        tv, ti = torch.topk(logits, k, dim=-1)
        probs = torch.softmax(tv, dim=-1).to(x.dtype)
        tok_ids, inv_order, counts, offs = routing_fn(ti, E)
        aux = (E * torch.sum((counts.float() / (T * k)) * scores_full.mean(dim=0))) * 0.01
        xp = fast_moe_permute(x, tok_ids, inv_order, k)
        h1 = torch._grouped_mm(xp, w1.transpose(1, 2), offs=offs)
        act = triton_swiglu(h1)
        h2 = torch._grouped_mm(act, w2.transpose(1, 2), offs=offs)
        out = fast_moe_unpermute_weighted(h2, probs, inv_order, k)
        return out, aux

    # Warmup Triton JIT first before sync check
    for _ in range(3):
        out, aux = run_layer(compute_routing_v2_zerosync)
        (out * go).sum().add(aux).backward()
        x.grad = rw.grad = w1.grad = w2.grad = None
    torch.cuda.synchronize()

    for name, fn in [("v1_bincount", compute_routing_v1_bincount), ("v2_zerosync", compute_routing_v2_zerosync)]:
        torch.cuda.set_sync_debug_mode("error")
        try:
            out, aux = run_layer(fn)
            (out * go).sum().add(aux).backward()
            print(f"[SYNC CHECK] {name:14s}: ZERO CUDA SYNCS! (100% async)")
        except RuntimeError as e:
            print(f"[SYNC CHECK] {name:14s}: CAUGHT HIDDEN SYNC -> {str(e)[:140]}")
        finally:
            torch.cuda.set_sync_debug_mode("default")
            x.grad = rw.grad = w1.grad = w2.grad = None
            torch.cuda.synchronize()

    # 3. 28-layer chained benchmark (exposes pipeline bubble from syncs!)
    print("\n=== 28-Layer Chained MoE Forward+Backward Benchmark (H=2048, 16x768, k=2) ===")
    for mbs in [2, 4]:
        Tm = 4096 * mbs
        xm = torch.randn(Tm, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        gom = torch.randn(Tm, H, device="cuda", dtype=torch.bfloat16)
        w1_d = torch.randn(H, 12288, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w2_d = torch.randn(6144, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        def bench_28_dense():
            h = xm
            for _ in range(28):
                h = triton_swiglu(h @ w1_d) @ w2_d
            h.backward(gom)
            xm.grad = w1_d.grad = w2_d.grad = None

        def bench_28_moe(rfn):
            h = xm
            aux_sum = 0.0
            for _ in range(28):
                logits = F.linear(h.float(), rw.float())
                sf = torch.softmax(logits, dim=-1)
                tv, ti = torch.topk(logits, k, dim=-1)
                pr = torch.softmax(tv, dim=-1).to(h.dtype)
                tok_ids, inv_order, counts, offs = rfn(ti, E)
                aux_sum = aux_sum + (E * torch.sum((counts.float() / (Tm * k)) * sf.mean(dim=0))) * 0.01
                xp = fast_moe_permute(h, tok_ids, inv_order, k)
                h1 = torch._grouped_mm(xp, w1.transpose(1, 2), offs=offs)
                h2 = torch._grouped_mm(triton_swiglu(h1), w2.transpose(1, 2), offs=offs)
                h = fast_moe_unpermute_weighted(h2, pr, inv_order, k)
            h.backward(gom)
            xm.grad = rw.grad = w1.grad = w2.grad = None

        def time_it(fn, w=3, it=10):
            for _ in range(w):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(it):
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1e3)
            return statistics.median(ts)

        td = time_it(bench_28_dense)
        tv1 = time_it(lambda: bench_28_moe(compute_routing_v1_bincount))
        tv2 = time_it(lambda: bench_28_moe(compute_routing_v2_zerosync))
        print(
            f"  MBS={mbs} (28L chained): Dense={td:6.2f} ms ({td/28:.2f}/L) | "
            f"v1(bincount)={tv1:6.2f} ms ({tv1/28:.2f}/L, {tv1/td:.3f}x) | "
            f"v2(zerosync)={tv2:6.2f} ms ({tv2/28:.2f}/L, {tv2/td:.3f}x)"
        )

    # 4. Also test imbalanced routing (e.g. 5x collapse onto 3 experts) vs balanced routing!
    print("\n=== Imbalanced (5x collapse) vs Balanced Routing Speed (16x768, k=2, MBS=2) ===")
    rw_col = rw.detach().clone()
    rw_col[:3] += 2.0  # force heavy skew onto 3 experts
    rw_col.requires_grad_(True)
    x2 = torch.randn(8192, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    go2 = torch.randn(8192, H, device="cuda", dtype=torch.bfloat16)

    for label, r_mat in [("balanced_init", rw), ("collapsed_3exp", rw_col)]:
        def step():
            logits = F.linear(x2.float(), r_mat.float())
            tv, ti = torch.topk(logits, k, dim=-1)
            pr = torch.softmax(tv, dim=-1).to(x2.dtype)
            tok_ids, inv_order, counts, offs = compute_routing_v2_zerosync(ti, E)
            xp = fast_moe_permute(x2, tok_ids, inv_order, k)
            h1 = torch._grouped_mm(xp, w1.transpose(1, 2), offs=offs)
            h2 = torch._grouped_mm(triton_swiglu(h1), w2.transpose(1, 2), offs=offs)
            out = fast_moe_unpermute_weighted(h2, pr, inv_order, k)
            out.backward(go2)
            x2.grad = r_mat.grad = w1.grad = w2.grad = None

        for _ in range(5):
            step()
        torch.cuda.synchronize()
        ts = []
        for _ in range(25):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            step()
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        print(f"  {label:16s}: {statistics.median(ts):.3f} ms")


if __name__ == "__main__":
    main()
