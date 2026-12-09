#!/usr/bin/env bash
#SBATCH --job-name=s7-kern-test
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:08:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro
export PYTHONPATH="$HOME/projects/puro:$HOME/projects/puro/Puro-Megatron:${PYTHONPATH:-}"

python3 - << 'PY'
import time, torch, torch.nn.functional as F
from fast_moe.block_attnres import _BlockAttnResAggFn
from fast_moe.triton_attnres import _TritonBlockAttnResAggFn
from fast_moe.subsampled_mtp import select_mtp_token_indices, gather_mtp_subbatch

torch.manual_seed(42)
device = "cuda"

print("=== 1. Triton BlockAttnRes Numerical Parity (FP32 exact & BF16 vs FP32 ground truth) ===")
for D in (512, 1024, 2048):
    for M in (2, 5, 8):
        S, B = 64, 2
        scale = D ** -0.5
        w_f32 = torch.randn(D, device=device, dtype=torch.float32, requires_grad=True)
        srcs_f32 = [torch.randn(S, B, D, device=device, dtype=torch.float32, requires_grad=True) for _ in range(M)]
        g_f32 = torch.randn(S, B, D, device=device, dtype=torch.float32)

        y_ref = _BlockAttnResAggFn.apply(w_f32, 1e-6, scale, *srcs_f32)
        y_ref.backward(g_f32)

        # FP32 Triton vs FP32 Eager
        w_t32 = w_f32.detach().clone().requires_grad_(True)
        s_t32 = [s.detach().clone().requires_grad_(True) for s in srcs_f32]
        y_t32 = _TritonBlockAttnResAggFn.apply(w_t32, 1e-6, scale, *s_t32)
        y_t32.backward(g_f32)
        ef = (y_ref - y_t32).abs().max().item()
        ew = (w_f32.grad - w_t32.grad).abs().max().item()
        es = max((sr.grad - st.grad).abs().max().item() for sr, st in zip(srcs_f32, s_t32))
        assert ef < 2e-5 and ew < 2e-4 and es < 2e-5

        # BF16 Triton vs FP32 ground truth (cosine sim & mean abs err!)
        w_b16 = w_f32.detach().bfloat16().clone().requires_grad_(True)
        s_b16 = [s.detach().bfloat16().clone().requires_grad_(True) for s in srcs_f32]
        y_b16 = _TritonBlockAttnResAggFn.apply(w_b16, 1e-6, scale, *s_b16)
        y_b16.backward(g_f32.bfloat16())
        cos_f = F.cosine_similarity(y_ref.flatten(), y_b16.float().flatten(), dim=0).item()
        cos_w = F.cosine_similarity(w_f32.grad.flatten(), w_b16.grad.float().flatten(), dim=0).item()
        cos_s = min(F.cosine_similarity(sr.grad.flatten(), st.grad.float().flatten(), dim=0).item() for sr, st in zip(srcs_f32, s_b16))
        assert cos_f > 0.9999 and cos_w > 0.9995 and cos_s > 0.9999
        print(f"  D={D:4d} M={M}: FP32(fwd={ef:.1e},gw={ew:.1e},gs={es:.1e}) | BF16 cos(f={cos_f:.6f},w={cos_w:.6f},s={cos_s:.6f}) -> PASS")

print("\n=== 2. Triton BlockAttnRes Speedup on True-2B 28L (S=4096, B=4, D=2048, BF16) ===")
S, B, D = 4096, 4, 2048
scale = D ** -0.5
w = torch.randn(D, device=device, dtype=torch.bfloat16, requires_grad=True)
g = torch.randn(S, B, D, device=device, dtype=torch.bfloat16)
layer_Ms = []
completed = 1
for l in range(1, 29):
    layer_Ms.append(min(8, completed + 1))
    if (l % 4 == 0) and (l < 28):
        completed += 1
srcs_pool = [torch.randn(S, B, D, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(8)]

def bench(fn, label):
    for _ in range(3):
        for M in (2, 5, 8):
            y = fn.apply(w, 1e-6, scale, *srcs_pool[:M])
            y.backward(g)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 5
    for _ in range(iters):
        for M in layer_Ms:
            y = fn.apply(w, 1e-6, scale, *srcs_pool[:M])
            y.backward(g)
    torch.cuda.synchronize()
    ms_per_mb = (time.perf_counter() - t0) / iters * 1000.0
    print(f"  {label:26s}: {ms_per_mb:7.2f} ms/microbatch (28L fwd+bwd) | 8-mb step = {ms_per_mb*8:7.1f} ms")
    return ms_per_mb

t_eager = bench(_BlockAttnResAggFn, "Eager PyTorch (Sprint #6)")
t_triton = bench(_TritonBlockAttnResAggFn, "Fused Triton (Sprint #7)")
print(f"  >>> SPEEDUP: {t_eager / t_triton:.2f}x faster! Saved {(t_eager - t_triton)*8:.1f} ms per 8-mb step! <<<")

print("\n=== 3. Subsampled / Hard-Token MTP Unit Check ===")
B, S, H = 4, 4096, 2048
h_mtp = torch.randn(S, B, H, device=device, dtype=torch.bfloat16, requires_grad=True)
labels = torch.randint(0, 151936, (B, S), device=device)
lmask = torch.ones((B, S), device=device, dtype=torch.float32)
lmask[:, -1] = 0.0
main_loss = torch.rand((B, S), device=device) * 5.0
for mode in ("random", "hard", "mix"):
    sel = select_mtp_token_indices(main_loss, lmask, frac=0.25, mode=mode)
    h_sub, lbl_sub, msk_sub, ntok = gather_mtp_subbatch(h_mtp, labels, lmask, sel)
    assert sel.shape == (B, 1024) and h_sub.shape == (1024, B, H)
    assert (msk_sub > 0.5).all().item()
    for b in range(B):
        assert sel[b].unique().numel() == 1024
    mean_ml = torch.gather(main_loss, 1, sel).mean().item()
    print(f"  mode={mode:6s}: shape={tuple(h_sub.shape)}, mean_selected_main_loss={mean_ml:.3f} (full={main_loss[:,:-1].mean().item():.3f}) -> PASS")
print("ALL SPRINT #7 KERNEL TESTS PASSED!")
PY
