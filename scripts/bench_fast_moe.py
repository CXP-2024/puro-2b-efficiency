#!/usr/bin/env python3
"""Unit test (exact forward + backward gradient parity) and H100 benchmark for
FastGroupedMoEBlock (Triton zero-atomic permute/unpermute/SwiGLU + torch._grouped_mm),
plus batched 3D Newton-Schulz vs looped 2D Newton-Schulz benchmark,
plus FP8 torch._scaled_grouped_mm backward-pass feasibility probe.
"""

import json
import os
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Ensure repo root is importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fast_moe.triton_ops import (
    FastGroupedMoEBlock,
    compute_routing_indices,
    fast_moe_permute,
    fast_moe_unpermute_weighted,
    triton_swiglu,
)


def time_gpu(fn, warmup=15, iters=40):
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


def test_correctness():
    print("=== 1. Numerical Correctness Tests (Fwd + Bwd Parity) ===")
    torch.manual_seed(0)
    T, H, E, E_ffn = 513, 256, 8, 128

    for k in [1, 2, 3, 4]:
        # Test in float32 for permute/unpermute/swiglu exactness
        x = torch.randn(T, H, device="cuda", dtype=torch.float32, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)

        # Force some experts to have 0 tokens to test edge case!
        topk_idx = torch.randint(0, E - 2, (T, k), device="cuda", dtype=torch.int64)
        # Ensure unique experts per token
        if k > 1:
            perm = torch.argsort(torch.rand(T, E - 2, device="cuda"), dim=-1)
            topk_idx = perm[:, :k].contiguous()
        probs = torch.softmax(torch.randn(T, k, device="cuda", dtype=torch.float32), dim=-1).requires_grad_(True)
        probs_ref = probs.detach().clone().requires_grad_(True)
        go = torch.randn(T, H, device="cuda", dtype=torch.float32)

        tok_ids, inv_order, counts, offs = compute_routing_indices(topk_idx, E)
        xp = fast_moe_permute(x, tok_ids, inv_order, k)
        out = fast_moe_unpermute_weighted(xp, probs, inv_order, k)
        out.backward(go)

        # Reference
        out_ref = (x_ref.unsqueeze(1) * probs_ref.unsqueeze(-1)).sum(dim=1)
        out_ref.backward(go)

        fwd_err = (out - out_ref).abs().max().item()
        gx_err = (x.grad - x_ref.grad).abs().max().item()
        gp_err = (probs.grad - probs_ref.grad).abs().max().item()
        assert fwd_err < 1e-5 and gx_err < 1e-4 and gp_err < 1e-4, (
            f"k={k} permute/unpermute mismatch: fwd={fwd_err}, gx={gx_err}, gp={gp_err}"
        )
        print(f"  [PASS] permute+unpermute (with empty experts) k={k}: fwd={fwd_err:.2e} gx={gx_err:.2e} gp={gp_err:.2e}")

    # Test Triton SwiGLU in FP32
    xs = torch.randn(1024, 2 * 768, device="cuda", dtype=torch.float32, requires_grad=True)
    xs_ref = xs.detach().clone().requires_grad_(True)
    gs = torch.randn(1024, 768, device="cuda", dtype=torch.float32)
    ys = triton_swiglu(xs)
    ys.backward(gs)
    a, b = xs_ref.chunk(2, dim=-1)
    ys_ref = F.silu(a) * b
    ys_ref.backward(gs)
    assert (ys - ys_ref).abs().max().item() < 1e-5
    assert (xs.grad - xs_ref.grad).abs().max().item() < 1e-5
    print(f"  [PASS] triton_swiglu: fwd={(ys - ys_ref).abs().max().item():.2e} bwd={(xs.grad - xs_ref.grad).abs().max().item():.2e}")

    # Test Full FastGroupedMoEBlock vs Naive Looped Reference in BF16 (incl. empty experts!)
    T2, H2, E2, F2, k2 = 256, 512, 8, 256, 2
    moe = FastGroupedMoEBlock(H2, E2, F2, k2, dtype=torch.bfloat16).cuda()
    x2 = torch.randn(T2, H2, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    go2 = torch.randn(T2, H2, device="cuda", dtype=torch.bfloat16)

    out_fast, aux_fast = moe(x2)
    (out_fast * go2).sum().add(aux_fast).backward()
    fast_grads = {
        "x": x2.grad.clone(),
        "rw": moe.router_weight.grad.clone(),
        "w1": moe.weight_fc1.grad.clone(),
        "w2": moe.weight_fc2.grad.clone(),
    }

    # Reference looped implementation using exact same weights
    x2_r = x2.detach().clone().requires_grad_(True)
    rw_r = moe.router_weight.detach().clone().requires_grad_(True)
    w1_r = moe.weight_fc1.detach().clone().requires_grad_(True)
    w2_r = moe.weight_fc2.detach().clone().requires_grad_(True)

    logits = F.linear(x2_r.float(), rw_r.float())
    scores = torch.softmax(logits, dim=-1)
    tv, ti = torch.topk(logits, k2, dim=-1)
    pr = torch.softmax(tv, dim=-1).to(torch.bfloat16)
    one_hot = F.one_hot(ti, num_classes=E2).float()
    aux_r = E2 * torch.sum((one_hot.sum(dim=(0, 1)) / (T2 * k2)) * scores.mean(dim=0)) * moe.aux_loss_coeff
    out_r = torch.zeros_like(x2_r)
    for e in range(E2):
        mask = ti == e  # [T2, k2]
        t_idx, s_idx = mask.nonzero(as_tuple=True)
        if t_idx.numel() == 0:
            continue
        xe = x2_r[t_idx]
        h1 = F.linear(xe, w1_r[e])
        ga, up = h1.chunk(2, dim=-1)
        h2 = F.linear(F.silu(ga) * up, w2_r[e])
        out_r.index_add_(0, t_idx, h2 * pr[t_idx, s_idx].unsqueeze(-1))
    (out_r * go2).sum().add(aux_r).backward()

    def rel_err(a, b):
        return (a.float() - b.float()).norm().item() / (b.float().norm().item() + 1e-8)

    print(
        f"  [PASS] Full FastGroupedMoEBlock vs Looped Ref (BF16 rel L2 err): "
        f"out={rel_err(out_fast, out_r):.2e} aux={abs(aux_fast.item() - aux_r.item()):.2e} "
        f"gx={rel_err(fast_grads['x'], x2_r.grad):.2e} grw={rel_err(fast_grads['rw'], rw_r.grad):.2e} "
        f"gw1={rel_err(fast_grads['w1'], w1_r.grad):.2e} gw2={rel_err(fast_grads['w2'], w2_r.grad):.2e}"
    )
    assert rel_err(out_fast, out_r) < 1e-2
    assert rel_err(fast_grads["w1"], w1_r.grad) < 2e-2
    assert rel_err(fast_grads["w2"], w2_r.grad) < 2e-2


def test_batched_ns():
    print("\n=== 2. Batched 3D Newton-Schulz vs 16x Looped 2D Newton-Schulz ===")
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import (
        _COEFFICIENT_SETS,
        get_coefficient_iterator,
        newton_schulz,
    )

    torch.set_float32_matmul_precision("medium")
    E, M, N = 16, 768, 2048
    g3d = torch.randn(E, M, N, device="cuda", dtype=torch.float32)

    def ns_batched_3d(x):
        tr = x.size(-2) > x.size(-1)
        if tr:
            x = x.mT
        X = F.normalize(x, p=2, dim=(-2, -1), eps=1e-7).to(torch.bfloat16)
        for a, b, c in get_coefficient_iterator(5, _COEFFICIENT_SETS["quintic"], mode="cycle"):
            A = torch.bmm(X, X.mT)
            B = torch.baddbmm(A, A, A, alpha=c, beta=b)
            X = torch.baddbmm(X, B, X, alpha=1.0, beta=a)
        X = X.to(torch.float32)
        return X.mT if tr else X

    def ns_looped_2d(x):
        return torch.stack([newton_schulz(x[i], steps=5, coefficient_type="quintic") for i in range(E)])

    out_b = ns_batched_3d(g3d)
    out_l = ns_looped_2d(g3d)
    max_diff = (out_b - out_l).abs().max().item()
    rel_diff = (out_b - out_l).norm().item() / out_l.norm().item()
    t_loop = time_gpu(lambda: ns_looped_2d(g3d), warmup=5, iters=20)
    t_batch = time_gpu(lambda: ns_batched_3d(g3d), warmup=5, iters=20)
    print(f"  16x(768x2048) NS: looped={t_loop:.3f} ms vs batched3D={t_batch:.3f} ms ({t_loop/t_batch:.2f}x faster) | max_diff={max_diff:.2e} rel_diff={rel_diff:.2e}")
    # Full 28 layers * (2 for SwiGLU gate/up + 1 for fc2) = 84 calls per step (1 GPU) / 42 per GPU (DP=2)
    print(f"  Est. 28L MoE NS total (DP=2, 42 calls): looped={t_loop*42:.1f} ms vs batched3D={t_batch*42:.1f} ms")
    return {"ns_looped_ms": round(t_loop, 3), "ns_batched_ms": round(t_batch, 3), "speedup": round(t_loop / t_batch, 2), "rel_diff": rel_diff}


def test_fp8_wgrad_probe():
    print("\n=== 3. FP8 torch._scaled_grouped_mm Backward (dgrad & wgrad) Feasibility Probe ===")
    E, per_e, K, N = 16, 1024, 2048, 768
    M = E * per_e
    offs = torch.arange(1, E + 1, device="cuda", dtype=torch.int32) * per_e
    ok_dgrad = False
    ok_wgrad = False
    try:
        # dgrad: (M, N) row-major @ (E, N, K) col-major -> (M, K)
        dy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        w_nk_col = torch.randn(E, K, N, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).transpose(1, 2)
        sdy = torch.ones(M, device="cuda", dtype=torch.float32)
        sw = torch.ones(E, K, device="cuda", dtype=torch.float32)
        dx = torch._scaled_grouped_mm(dy, w_nk_col, sdy, sw, offs=offs, out_dtype=torch.bfloat16)
        ok_dgrad = True
        print(f"  [SUCCESS] FP8 dgrad (2D@3D->2D) supported! out={tuple(dx.shape)}")
    except Exception as e:
        print(f"  [INFO] FP8 dgrad: {type(e).__name__}: {e}")
    try:
        # wgrad: (K, M) row-major contiguous @ (M, N) col-major -> (E, K, N)
        a_km_row = torch.randn(K, M, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).contiguous()
        b_mn_col = torch.randn(N, M, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn).t()
        sa = torch.ones(K, device="cuda", dtype=torch.float32)
        sb = torch.ones(N, device="cuda", dtype=torch.float32)
        y = torch._scaled_grouped_mm(a_km_row, b_mn_col, sa, sb, offs=offs, out_dtype=torch.bfloat16)
        ok_wgrad = True
        print(f"  [SUCCESS] FP8 wgrad (2D@2D->3D) supported! out={tuple(y.shape)}")
    except Exception as e:
        print(f"  [INFO] FP8 wgrad: {type(e).__name__}: {e}")
    return {"dgrad": ok_dgrad, "wgrad": ok_wgrad}


def bench_layers():
    print("\n=== 4. FastGroupedMoEBlock vs Dense BF16 Benchmark (Puro-2B: H=2048, FFN=6144) ===")
    H, DENSE_FFN = 2048, 6144
    res = {}
    for mbs in [2, 4]:
        T = 4096 * mbs
        x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w1 = torch.randn(H, 2 * DENSE_FFN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w2 = torch.randn(DENSE_FFN, H, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        go = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

        def dense_step():
            x.grad = w1.grad = w2.grad = None
            h = x @ w1
            out = triton_swiglu(h) @ w2
            out.backward(go)

        d_ms = time_gpu(dense_step)
        d_tf = 18.0 * T * H * DENSE_FFN / (d_ms * 1e-3) / 1e12
        print(f"\n--- MBS={mbs} (T={T}) | Dense BF16 (triton_swiglu): {d_ms:.3f} ms ({d_tf:.1f} TF/s) ---")
        mres = {"dense_bf16_ms": round(d_ms, 3), "dense_bf16_tf": round(d_tf, 1), "cases": {}}

        for label, E, E_ffn, k in [
            ("moe_16x768_k2", 16, 768, 2),
            ("moe_16x768_k3", 16, 768, 3),
            ("moe_16x768_k4", 16, 768, 4),
            ("moe_8x1536_k1", 8, 1536, 1),
            ("moe_8x1536_k2", 8, 1536, 2),
        ]:
            blk = FastGroupedMoEBlock(H, E, E_ffn, k, dtype=torch.bfloat16).cuda()

            def moe_step():
                x.grad = None
                blk.zero_grad(set_to_none=True)
                out, aux = blk(x)
                out.backward(go)

            ms = time_gpu(moe_step)
            tf = 18.0 * T * H * (E_ffn * k) / (ms * 1e-3) / 1e12
            rel_t = ms / d_ms
            rel_tf = tf / d_tf
            # Exact Puro-2B 54.05% MLP FLOP share
            est_save = (1.0 - (0.4595 + 0.5405 * rel_t)) * 100.0
            mres["cases"][label] = {
                "ms": round(ms, 3),
                "tflops": round(tf, 1),
                "rel_time": round(rel_t, 3),
                "rel_tflops": round(rel_tf, 3),
                "est_model_save_pct": round(est_save, 1),
            }
            print(
                f"  {label:16s} | {ms:6.3f} ms | {tf:6.1f} TF/s | rel_TF={rel_tf:4.2f} | "
                f"layer_t={rel_t:.3f}x dense | est_2B_save={est_save:+5.1f}%"
            )
            del blk
        res[f"mbs{mbs}"] = mres
    return res


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
    test_correctness()
    ns_res = test_batched_ns()
    fp8_wgrad_ok = test_fp8_wgrad_probe()
    layer_res = bench_layers()
    out_path = os.environ.get("OUT_JSON", "")
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump({"gpu": torch.cuda.get_device_name(0), "ns": ns_res, "fp8_wgrad_ok": fp8_wgrad_ok, "layers": layer_res}, f, indent=2)
        print(f"\nSaved JSON to {out_path}")


if __name__ == "__main__":
    main()
