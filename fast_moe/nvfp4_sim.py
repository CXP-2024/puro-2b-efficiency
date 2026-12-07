"""Exact Blackwell NVFP4 / Quartet-II Simulation (Block-16 E2M1 + Hadamard-16 + Backward SR).

Allows measuring the exact downstream Official Puro-15 quality impact of RTX 5090 Blackwell's
native NVFP4 precision (E2M1 with block-16 E4M3 micro-scales) on Hopper H100 GPUs before
deploying native TransformerEngine ``NVFP4BlockScaling`` on the RTX 5090 cluster.

Activated only when ``PURO_NVFP4_SIM=1`` is set in the environment.
Supports hybrid precision recovery via ``PURO_NVFP4_STOP_FRAC`` (e.g., 0.80 switches cleanly
back to FP8/BF16 in the final 20% anneal!).
"""

from __future__ import annotations

import os
import torch
import torch.nn as nn


# Exact 16-level E2M1 positive magnitudes: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_MAX = 6.0

_H16_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_CODEBOOK_CACHE: dict[torch.device, torch.Tensor] = {}
_MIDPOINT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_h16(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    h = _H16_CACHE.get(key)
    if h is None:
        # Normalized 16x16 Sylvester Hadamard matrix (H @ H.T == I)
        H = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(4):
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        H = (H * 0.25).to(device=device, dtype=dtype)
        _H16_CACHE[key] = H
        h = H
    return h


def _get_codebook(device: torch.device) -> torch.Tensor:
    cb = _CODEBOOK_CACHE.get(device)
    if cb is None:
        cb = torch.tensor(_E2M1_POS, device=device, dtype=torch.float32)
        _CODEBOOK_CACHE[device] = cb
    return cb


def _get_midpoints(device: torch.device) -> torch.Tensor:
    mp = _MIDPOINT_CACHE.get(device)
    if mp is None:
        mp = torch.tensor(_E2M1_MIDPOINTS, device=device, dtype=torch.float32)
        _MIDPOINT_CACHE[device] = mp
    return mp


def quantize_nvfp4_block16(
    x: torch.Tensor,
    stochastic: bool = False,
    hadamard: bool = True,
) -> torch.Tensor:
    """Fake-quantize tensor ``x`` along its last dimension using Blackwell NVFP4 (block-16 E2M1).

    Args:
        x: Tensor whose last dimension is divisible by 16.
        stochastic: If True, use unbiased stochastic rounding (Quartet II backward rule).
        hadamard: If True, apply orthogonal 16x16 Hadamard rotation before quantization
            and inverse rotation after dequantization to crush block outliers.
    """
    orig_dtype = x.dtype
    orig_shape = x.shape
    D = orig_shape[-1]
    if D % 16 != 0:
        return x

    xf = x.reshape(-1, 16).float()
    if hadamard:
        H = _get_h16(x.device, torch.float32)
        xf = xf @ H

    # Block-16 local scale quantized to E4M3 FP8 (matching Blackwell NVFP4 two-level scaling)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / _E2M1_MAX
    # Global FP32 tensor scale so local block scales fit cleanly in E4M3 dynamic range
    g_scale = scale.amax().clamp(min=1e-12) / 240.0
    local_e4m3 = (scale / g_scale).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    eff_scale = (local_e4m3 * g_scale).clamp(min=1e-12)

    y = (xf / eff_scale).clamp(-_E2M1_MAX, _E2M1_MAX)
    sgn = torch.sign(y)
    ay = y.abs()

    cb = _get_codebook(x.device)  # [8]: 0, 0.5, 1, 1.5, 2, 3, 4, 6
    if stochastic:
        # Find lower bracket idx in [0..6]
        idx_hi = torch.searchsorted(cb, ay, right=True).clamp(1, 7)
        idx_lo = idx_hi - 1
        lo = cb[idx_lo]
        hi = cb[idx_hi]
        p_hi = (ay - lo) / (hi - lo).clamp(min=1e-12)
        u = torch.rand_like(ay)
        q_abs = torch.where(u < p_hi, hi, lo)
    else:
        # Exact nearest E2M1 codebook level via O(1)-memory bucketize (8x less memory than broadcasting!)
        q_abs = cb[torch.bucketize(ay, _get_midpoints(x.device))]

    q = sgn * q_abs * eff_scale
    if hadamard:
        q = q @ H  # H is symmetric orthogonal (H^T == H)
    return q.reshape(orig_shape).to(orig_dtype)


class _NVFP4LinearFn(torch.autograd.Function):
    """STE linear with RTN NVFP4 forward and unbiased Stochastic-Rounding NVFP4 backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, hadamard: bool):
        ctx.save_for_backward(x, weight, bias)
        ctx.hadamard = hadamard
        xq = quantize_nvfp4_block16(x, stochastic=False, hadamard=hadamard)
        wq = quantize_nvfp4_block16(weight, stochastic=False, hadamard=hadamard)
        return torch.nn.functional.linear(xq, wq, bias)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, bias = ctx.saved_tensors
        hadamard = ctx.hadamard
        # Quartet II: unbiased stochastic rounding on backward dgrad & wgrad
        gq = quantize_nvfp4_block16(grad_out, stochastic=True, hadamard=hadamard)
        wq_t = quantize_nvfp4_block16(weight.t().contiguous(), stochastic=True, hadamard=hadamard)
        dx = gq @ wq_t.t()

        # wgrad: contract along token dimension -> quantize along token dim (block-16)
        g2 = grad_out.reshape(-1, grad_out.shape[-1])
        x2 = x.reshape(-1, x.shape[-1])
        if g2.shape[0] % 16 == 0:
            gt_q = quantize_nvfp4_block16(g2.t().contiguous(), stochastic=True, hadamard=hadamard)
            xt_q = quantize_nvfp4_block16(x2.t().contiguous(), stochastic=True, hadamard=hadamard)
            dw = gt_q @ xt_q.t()
        else:
            dw = g2.t() @ x2
        db = g2.sum(dim=0) if bias is not None else None
        return dx, dw, db, None


def nvfp4_sim_active() -> bool:
    if os.environ.get("PURO_NVFP4_SIM", "0") != "1":
        return False
    stop_frac = os.environ.get("PURO_NVFP4_STOP_FRAC", "").strip()
    if stop_frac:
        try:
            from megatron.training import get_args as _get_args

            _a = _get_args()
            if getattr(_a, "train_samples", None) and _a.consumed_train_samples >= int(
                float(stop_frac) * _a.train_samples
            ):
                return False
        except Exception:
            pass
    return True


def nvfp4_grouped_mm_sim(
    x_in: torch.Tensor,
    w_fc1: torch.Tensor,
    w_fc2: torch.Tensor,
    offs: torch.Tensor,
    swiglu_fn,
) -> torch.Tensor:
    """NVFP4 Quartet-II simulated forward/backward for FastGroupedExperts."""
    had = os.environ.get("PURO_NVFP4_HADAMARD", "1") == "1"
    return _NVFP4GroupedExpertsFn.apply(x_in, w_fc1, w_fc2, offs, swiglu_fn, had)


class _NVFP4GroupedExpertsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_in, w_fc1, w_fc2, offs, swiglu_fn, hadamard):
        xq = quantize_nvfp4_block16(x_in, stochastic=False, hadamard=hadamard)
        w1q = quantize_nvfp4_block16(w_fc1, stochastic=False, hadamard=hadamard)
        fc1 = torch._grouped_mm(xq, w1q.transpose(1, 2), offs=offs)
        act = swiglu_fn(fc1)
        actq = quantize_nvfp4_block16(act, stochastic=False, hadamard=hadamard)
        w2q = quantize_nvfp4_block16(w_fc2, stochastic=False, hadamard=hadamard)
        out = torch._grouped_mm(actq, w2q.transpose(1, 2), offs=offs)
        ctx.save_for_backward(x_in, w_fc1, w_fc2, fc1, offs)
        ctx.swiglu_fn = swiglu_fn
        ctx.hadamard = hadamard
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x_in, w_fc1, w_fc2, fc1, offs = ctx.saved_tensors
        had = ctx.hadamard
        # Recompute SwiGLU forward/backward cleanly via autograd on saved fc1, with NVFP4 SR on GEMM inputs
        with torch.enable_grad():
            x_det = x_in.detach().requires_grad_(True)
            w1_det = w_fc1.detach().requires_grad_(True)
            w2_det = w_fc2.detach().requires_grad_(True)
            fc1_r = torch._grouped_mm(
                quantize_nvfp4_block16(x_det, stochastic=True, hadamard=had) + (x_det - x_det.detach()),
                quantize_nvfp4_block16(w1_det, stochastic=True, hadamard=had).transpose(1, 2)
                + (w1_det - w1_det.detach()).transpose(1, 2),
                offs=offs,
            )
            act_r = ctx.swiglu_fn(fc1_r)
            out_r = torch._grouped_mm(
                quantize_nvfp4_block16(act_r, stochastic=True, hadamard=had) + (act_r - act_r.detach()),
                quantize_nvfp4_block16(w2_det, stochastic=True, hadamard=had).transpose(1, 2)
                + (w2_det - w2_det.detach()).transpose(1, 2),
                offs=offs,
            )
            gq = quantize_nvfp4_block16(grad_out, stochastic=True, hadamard=had)
            dx, dw1, dw2 = torch.autograd.grad(out_r, (x_det, w1_det, w2_det), gq)
        return dx, dw1, dw2, None, None, None


def install_nvfp4_sim_hooks(decoder: nn.Module) -> int:
    """Wrap core Transformer linear projections (QKV, Proj, Dense/Shared FFN) with NVFP4 sim.

    Leaves Embeddings, RMSNorms, MoE Routers, and the 152k LM Head untouched (BF16).
    Preserves exact parameter names, DDP pre-hooks, MuonH updates, and checkpoints.
    """
    target_leaf_names = {"linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"}
    had = os.environ.get("PURO_NVFP4_HADAMARD", "1") == "1"
    wrapped = 0
    for name, mod in decoder.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in target_leaf_names:
            continue
        if not hasattr(mod, "weight") or mod.weight is None or mod.weight.ndim != 2:
            continue
        if getattr(mod, "_puro_nvfp4_wrapped", False):
            continue
        orig_fwd = mod.forward

        def _make_fwd(m, orig):
            def _nvfp4_fwd(x, *args, **kwargs):
                if m.training and nvfp4_sim_active():
                    # Preserve fused RMSNorm on TELayerNormColumnParallelLinear (linear_qkv / linear_fc1)!
                    if hasattr(m, "layer_norm_weight") and m.layer_norm_weight is not None:
                        xf = x.float()
                        eps = getattr(m, "eps", 1e-6)
                        x_norm = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
                        x_in = x_norm * m.layer_norm_weight
                    else:
                        x_in = x
                    w = m.weight
                    b_raw = getattr(m, "bias", None)
                    b = b_raw if (isinstance(b_raw, torch.Tensor) and b_raw.numel() > 0) else None
                    skip_bias = getattr(m, "skip_bias_add", False)
                    out = _NVFP4LinearFn.apply(x_in, w, None if skip_bias else b, had)
                    if getattr(m, "return_layernorm_output", False):
                        return (out, x_in), (b if skip_bias else None)
                    return out, (b if skip_bias else None)
                return orig(x, *args, **kwargs)

            return _nvfp4_fwd

        mod.forward = _make_fwd(mod, orig_fwd)
        mod._puro_nvfp4_wrapped = True
        wrapped += 1
    return wrapped
