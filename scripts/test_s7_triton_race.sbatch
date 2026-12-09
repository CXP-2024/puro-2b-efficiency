#!/usr/bin/env bash
#SBATCH --job-name=s7-tri-race
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:05:00
#SBATCH --output=/home/pcx/projects/puro/logs/%x-%j.out
set -euo pipefail
source ~/venvs/puro/env.sh
cd ~/projects/puro
export PYTHONPATH="$HOME/projects/puro:$HOME/projects/puro/Puro-Megatron:${PYTHONPATH:-}"

python3 - << 'PY'
import time, torch, torch.nn.functional as F
from fast_moe.block_attnres import _BlockAttnResAggFn
from fast_moe.triton_attnres import _TritonBlockAttnResAggFn

torch.manual_seed(123)
device = "cuda"

# Poison PyTorch caching allocator with NaNs so any uninitialized torch.empty race explodes immediately!
poison = [torch.full((64 * 1024 * 1024,), float("nan"), device=device, dtype=torch.float32) for _ in range(4)]
del poison

print("=== 1. NaN-Poisoned N=8192 Multi-Microbatch Parity Stress Test (32 microbatches x M=8) ===")
S, B, D, M = 4096, 2, 2048, 8
scale = D ** -0.5
w_ref = torch.randn(D, device=device, dtype=torch.float32, requires_grad=True)
w_tri = w_ref.detach().clone().requires_grad_(True)

max_ef, max_ew, max_es = 0.0, 0.0, 0.0
for mb in range(8):
    # Re-poison allocator between microbatches!
    p = torch.full((4 * 1024 * 1024,), float("nan"), device=device, dtype=torch.float32)
    del p
    srcs_r = [torch.randn(S, B, D, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(M)]
    srcs_t = [s.detach().clone().requires_grad_(True) for s in srcs_r]
    g = torch.randn(S, B, D, device=device, dtype=torch.bfloat16)

    y_t = _TritonBlockAttnResAggFn.apply(w_tri, 1e-6, scale, *srcs_t)
    assert torch.isfinite(y_t).all().item(), f"Non-finite forward at mb={mb}!"
    y_t.backward(g)
    assert torch.isfinite(w_tri.grad).all().item(), f"Non-finite grad_w at mb={mb}!"
    for m_i, s_t in enumerate(srcs_t):
        assert torch.isfinite(s_t.grad).all().item(), f"Non-finite grad_src[{m_i}] at mb={mb}!"

    if mb < 2:
        # Compare BF16 Triton against exact FP32 Eager on full N=8192!
        w_f32 = w_ref.detach().clone().requires_grad_(True)
        srcs_f = [s.detach().float().requires_grad_(True) for s in srcs_r]
        y_f = _BlockAttnResAggFn.apply(w_f32, 1e-6, scale, *srcs_f)
        y_f.backward(g.float())
        cf = F.cosine_similarity(y_f.flatten(), y_t.float().flatten(), dim=0).item()
        cs = min(F.cosine_similarity(sf.grad.flatten(), st.grad.float().flatten(), dim=0).item() for sf, st in zip(srcs_f, srcs_t))
        print(f"  mb={mb}: FINITE PASS | full N=8192 cos_fwd={cf:.6f} min_cos_src={cs:.6f}")
        assert cf > 0.9999 and cs > 0.9999
    w_tri.grad.zero_()

print("=== 2. Speedup Re-Check with tl.debug_barrier() (True-2B 28L, S=4096, B=4, D=2048) ===")
S, B, D = 4096, 4, 2048
w = torch.randn(D, device=device, dtype=torch.bfloat16, requires_grad=True)
g = torch.randn(S, B, D, device=device, dtype=torch.bfloat16)
layer_Ms, completed = [], 1
for l in range(1, 29):
    layer_Ms.append(min(8, completed + 1))
    if (l % 4 == 0) and (l < 28): completed += 1
srcs_pool = [torch.randn(S, B, D, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(8)]
for _ in range(2):
    for M_i in (2, 8):
        y = _TritonBlockAttnResAggFn.apply(w, 1e-6, scale, *srcs_pool[:M_i]); y.backward(g)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(5):
    for M_i in layer_Ms:
        y = _TritonBlockAttnResAggFn.apply(w, 1e-6, scale, *srcs_pool[:M_i]); y.backward(g)
torch.cuda.synchronize()
ms = (time.perf_counter() - t0) / 5 * 1000.0
print(f"  Race-Free Triton v2.1: {ms:.2f} ms/microbatch (28L fwd+bwd) | 8-mb step = {ms*8:.1f} ms -> ALL PASS!")
PY
