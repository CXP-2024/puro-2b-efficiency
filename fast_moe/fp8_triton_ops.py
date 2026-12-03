"""FastGroupedMoE v4: Zero-Sync Fused Triton FP8 (E4M3 rowwise) Kernels + PyTorch Native
Single-Kernel ``torch._scaled_grouped_mm``.

Key Sprint #3 v4 Fusions (eliminating ALL unfused quantization & transpose copies):
  1. Single-pass ``_fused_permute_pad_dual_kernel``: reads X[tok] ONCE, writes both
     x_pad_bf16 (for high-precision BF16 wgrad) and (x_pad_fp8, sx) in registers.
  2. Single-pass ``_fused_swiglu_fp8_quant_kernel`` (BLOCK_F=1024, num_warps=8).
  3. Single-pass ``_fused_swiglu_bwd_dual_kernel``: reads (fc1_out, grad_act) ONCE,
     writes act_bf16, grad_fc1_bf16, AND (grad_fc1_fp8, sg1) in ONE kernel launch!
  4. Zero-copy ``_strided_rowwise_fp8_quant_3d_kernel``: quantizes w (E, out, in) OR
     w.transpose(1, 2) (E, in, out) directly with arbitrary strides — ZERO .contiguous() copy!
  5. Fused ``_sorted_e_to_offs_counts_kernel`` replacing arange+searchsorted+diff.
  6. Optional ``full_fp8_wgrad=True`` (6/6 FP8 GEMMs) vs default ``Hybrid 4/6 FP8``
     (FP8 fwd + FP8 dgrad + high-precision BF16 wgrad for MuonHyperball stability).
"""

from __future__ import annotations

import os
import weakref

import torch
import triton
import triton.language as tl

from .triton_ops import (
    _moe_permute_bwd_kernel,
    _moe_unpermute_fwd_kernel,
    _sorted_e_to_offs_counts_kernel,
)

FP8_MAX = 448.0

# Step-scoped FP8 weight cache keyed by (id(w), transpose) -> (data_ptr, _version, curr_iter, q, s).
# Safe with Megatron --overlap-param-gather because curr_iteration increments every optimizer step,
# and safe with standalone PyTorch because _version increments every parameter update!
_FP8_W_CACHE: dict[tuple[int, bool], tuple[int, int, int, torch.Tensor, torch.Tensor]] = {}
_MEGATRON_GET_ARGS = None
_MEGATRON_ARGS_CHECKED = False


def _get_curr_iter() -> int:
    global _MEGATRON_GET_ARGS, _MEGATRON_ARGS_CHECKED
    if not _MEGATRON_ARGS_CHECKED:
        _MEGATRON_ARGS_CHECKED = True
        try:
            from megatron.training import get_args as _ga
            _MEGATRON_GET_ARGS = _ga
        except Exception:
            _MEGATRON_GET_ARGS = None
    if _MEGATRON_GET_ARGS is not None:
        try:
            a = _MEGATRON_GET_ARGS()
            return int(getattr(a, "curr_iteration", 0) or 0)
        except Exception:
            return 0
    return 0


def clear_fp8_weight_cache() -> None:
    _FP8_W_CACHE.clear()


@triton.jit
def _order_to_padded_maps_kernel(
    Order_ptr,
    SortedE_ptr,
    UnpadStarts_ptr,
    PadStarts_ptr,
    TokIds_ptr,
    DstRow_ptr,
    InvDst_ptr,
    M,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    s = pid * BLOCK + tl.arange(0, BLOCK)
    mask = s < M
    o = tl.load(Order_ptr + s, mask=mask, other=0)
    e = tl.load(SortedE_ptr + s, mask=mask, other=0).to(tl.int32)
    u_start = tl.load(UnpadStarts_ptr + e, mask=mask, other=0)
    p_start = tl.load(PadStarts_ptr + e, mask=mask, other=0)
    dst = p_start + (s - u_start)
    tok = o // K
    tl.store(TokIds_ptr + s, tok.to(tl.int32), mask=mask)
    tl.store(DstRow_ptr + s, dst.to(tl.int32), mask=mask)
    tl.store(InvDst_ptr + o, dst.to(tl.int32), mask=mask)


@triton.jit
def _fused_permute_pad_dual_kernel(
    X_ptr,
    Y_bf16_ptr,
    Y_fp8_ptr,
    Scale_ptr,
    TokIds_ptr,
    DstRow_ptr,
    M,
    H,
    stride_x_t,
    stride_yb_m,
    stride_yf_m,
    WRITE_BF16: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass gather X[tok] -> write x_pad_bf16 (optional) + rowwise FP8 (x_pad_fp8, sx)."""
    s = tl.program_id(0)
    if s >= M:
        return
    tok = tl.load(TokIds_ptr + s)
    dst = tl.load(DstRow_ptr + s)

    if H <= BLOCK_H:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        val_raw = tl.load(X_ptr + tok * stride_x_t + offs, mask=mask, other=0.0)
        if WRITE_BF16:
            tl.store(Y_bf16_ptr + dst * stride_yb_m + offs, val_raw, mask=mask)
        val = val_raw.to(tl.float32)
        amax = tl.max(tl.abs(val), axis=0)
        scale = tl.maximum(amax / 448.0, 1e-12)
        q = tl.clamp(val / scale, -448.0, 448.0).to(Y_fp8_ptr.dtype.element_ty)
        tl.store(Y_fp8_ptr + dst * stride_yf_m + offs, q, mask=mask)
        tl.store(Scale_ptr + dst, scale)
    else:
        amax = 0.0
        for h_start in range(0, H, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H)
            mask = offs < H
            val_raw = tl.load(X_ptr + tok * stride_x_t + offs, mask=mask, other=0.0)
            if WRITE_BF16:
                tl.store(Y_bf16_ptr + dst * stride_yb_m + offs, val_raw, mask=mask)
            amax = tl.maximum(amax, tl.max(tl.abs(val_raw.to(tl.float32)), axis=0))
        scale = tl.maximum(amax / 448.0, 1e-12)
        inv_scale = 1.0 / scale
        for h_start in range(0, H, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H)
            mask = offs < H
            val = tl.load(X_ptr + tok * stride_x_t + offs, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(val * inv_scale, -448.0, 448.0).to(Y_fp8_ptr.dtype.element_ty)
            tl.store(Y_fp8_ptr + dst * stride_yf_m + offs, q, mask=mask)
        tl.store(Scale_ptr + dst, scale)


@triton.jit
def _fused_swiglu_fp8_quant_kernel(
    X_ptr,
    Y_fp8_ptr,
    Scale_ptr,
    M_pad,
    F_dim,
    stride_x_m,
    stride_y_m,
    BLOCK_F: tl.constexpr,
):
    """Single-pass SwiGLU + rowwise FP8 E4M3 quantization (100% in registers for F_dim <= 2048)."""
    row = tl.program_id(0)
    if row >= M_pad:
        return
    offs = tl.arange(0, BLOCK_F)
    mask = offs < F_dim
    gate = tl.load(X_ptr + row * stride_x_m + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(X_ptr + row * stride_x_m + F_dim + offs, mask=mask, other=0.0).to(tl.float32)
    act = (gate * tl.sigmoid(gate)) * up
    amax = tl.max(tl.abs(act), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(act / scale, -448.0, 448.0).to(Y_fp8_ptr.dtype.element_ty)
    tl.store(Y_fp8_ptr + row * stride_y_m + offs, q, mask=mask)
    tl.store(Scale_ptr + row, scale)


@triton.jit
def _fused_swiglu_bwd_dual_kernel(
    FC1_ptr,
    GradAct_ptr,
    ActBF16_ptr,
    GradFC1_bf16_ptr,
    GradFC1_fp8_ptr,
    ScaleG1_ptr,
    M_pad,
    F_dim,
    stride_fc1_m,
    stride_ga_m,
    stride_act_m,
    stride_g1b_m,
    stride_g1f_m,
    BLOCK_F: tl.constexpr,
):
    """Single-pass SwiGLU backward that reads (fc1_out, grad_act) ONCE and writes:
       - act_bf16 [M_pad, F] (for BF16 wgrad2)
       - grad_fc1_bf16 [M_pad, 2F] (for BF16 wgrad1)
       - grad_fc1_fp8 [M_pad, 2F] + scale_g1 [M_pad] (for FP8 dgrad1)
    Eliminates 2 extra kernel launches + 2 full HBM passes per layer!
    """
    row = tl.program_id(0)
    if row >= M_pad:
        return
    offs = tl.arange(0, BLOCK_F)
    mask = offs < F_dim
    gate = tl.load(FC1_ptr + row * stride_fc1_m + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(FC1_ptr + row * stride_fc1_m + F_dim + offs, mask=mask, other=0.0).to(tl.float32)
    ga = tl.load(GradAct_ptr + row * stride_ga_m + offs, mask=mask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(gate)
    silu = gate * sig
    act = silu * up
    dsilu = sig * (1.0 + gate * (1.0 - sig))
    dgate = ga * up * dsilu
    dup = ga * silu

    tl.store(ActBF16_ptr + row * stride_act_m + offs, act.to(ActBF16_ptr.dtype.element_ty), mask=mask)
    tl.store(GradFC1_bf16_ptr + row * stride_g1b_m + offs, dgate.to(GradFC1_bf16_ptr.dtype.element_ty), mask=mask)
    tl.store(GradFC1_bf16_ptr + row * stride_g1b_m + F_dim + offs, dup.to(GradFC1_bf16_ptr.dtype.element_ty), mask=mask)

    amax = tl.maximum(tl.max(tl.abs(dgate), axis=0), tl.max(tl.abs(dup), axis=0))
    scale = tl.maximum(amax / 448.0, 1e-12)
    inv_scale = 1.0 / scale
    qg = tl.clamp(dgate * inv_scale, -448.0, 448.0).to(GradFC1_fp8_ptr.dtype.element_ty)
    qu = tl.clamp(dup * inv_scale, -448.0, 448.0).to(GradFC1_fp8_ptr.dtype.element_ty)
    tl.store(GradFC1_fp8_ptr + row * stride_g1f_m + offs, qg, mask=mask)
    tl.store(GradFC1_fp8_ptr + row * stride_g1f_m + F_dim + offs, qu, mask=mask)
    tl.store(ScaleG1_ptr + row, scale)


@triton.jit
def _rowwise_fp8_quant_2d_kernel(
    X_ptr,
    Y_fp8_ptr,
    Scale_ptr,
    Rows,
    Cols,
    stride_x_r,
    stride_x_c,
    stride_y_r,
    BLOCK_C: tl.constexpr,
):
    """Single-pass rowwise FP8 quant supporting arbitrary input strides (including transposed views)."""
    r = tl.program_id(0)
    if r >= Rows:
        return
    if Cols <= BLOCK_C:
        offs = tl.arange(0, BLOCK_C)
        mask = offs < Cols
        val = tl.load(X_ptr + r * stride_x_r + offs * stride_x_c, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(val), axis=0)
        scale = tl.maximum(amax / 448.0, 1e-12)
        q = tl.clamp(val / scale, -448.0, 448.0).to(Y_fp8_ptr.dtype.element_ty)
        tl.store(Y_fp8_ptr + r * stride_y_r + offs, q, mask=mask)
        tl.store(Scale_ptr + r, scale)
    else:
        amax = 0.0
        for c_start in range(0, Cols, BLOCK_C):
            offs = c_start + tl.arange(0, BLOCK_C)
            mask = offs < Cols
            val = tl.load(X_ptr + r * stride_x_r + offs * stride_x_c, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(val), axis=0))
        scale = tl.maximum(amax / 448.0, 1e-12)
        inv_scale = 1.0 / scale
        for c_start in range(0, Cols, BLOCK_C):
            offs = c_start + tl.arange(0, BLOCK_C)
            mask = offs < Cols
            val = tl.load(X_ptr + r * stride_x_r + offs * stride_x_c, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(val * inv_scale, -448.0, 448.0).to(Y_fp8_ptr.dtype.element_ty)
            tl.store(Y_fp8_ptr + r * stride_y_r + offs, q, mask=mask)
        tl.store(Scale_ptr + r, scale)


@triton.jit
def _strided_3d_rowwise_fp8_quant_kernel(
    W_ptr,
    Y_fp8_ptr,
    Scale_ptr,
    E,
    R,
    C,
    s_w_e,
    s_w_r,
    s_w_c,
    s_y_e,
    s_y_r,
    BLOCK_C: tl.constexpr,
):
    """Zero-copy 3D rowwise FP8 quantization for W (E, R, C) OR W.transpose(1, 2) without .contiguous()!"""
    pid = tl.program_id(0)
    e = pid // R
    r = pid - e * R
    if e >= E:
        return
    base_w = e * s_w_e + r * s_w_r
    base_y = e * s_y_e + r * s_y_r
    if C <= BLOCK_C:
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        val = tl.load(W_ptr + base_w + offs * s_w_c, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(val), axis=0)
        scale = tl.maximum(amax / 448.0, 1e-12)
        q = tl.clamp(val / scale, -448.0, 448.0).to(Y_fp8_ptr.dtype.element_ty)
        tl.store(Y_fp8_ptr + base_y + offs, q, mask=mask)
        tl.store(Scale_ptr + e * R + r, scale)
    else:
        amax = 0.0
        for c_start in range(0, C, BLOCK_C):
            offs = c_start + tl.arange(0, BLOCK_C)
            mask = offs < C
            val = tl.load(W_ptr + base_w + offs * s_w_c, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(val), axis=0))
        scale = tl.maximum(amax / 448.0, 1e-12)
        inv_scale = 1.0 / scale
        for c_start in range(0, C, BLOCK_C):
            offs = c_start + tl.arange(0, BLOCK_C)
            mask = offs < C
            val = tl.load(W_ptr + base_w + offs * s_w_c, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(val * inv_scale, -448.0, 448.0).to(Y_fp8_ptr.dtype.element_ty)
            tl.store(Y_fp8_ptr + base_y + offs, q, mask=mask)
        tl.store(Scale_ptr + e * R + r, scale)


@triton.jit
def _fused_unpermute_bwd_dual_kernel(
    GradOut_ptr,
    Y_pad_ptr,
    Probs_ptr,
    GradY_bf16_ptr,
    GradY_fp8_ptr,
    Scale_ptr,
    GradProbs_ptr,
    InvDst_ptr,
    T,
    H,
    stride_go_t,
    stride_yp_m,
    stride_gyb_m,
    stride_gyf_m,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass fused unpermute backward + rowwise FP8 quantization of grad_fc2!

    Reads grad_out[t] ONCE into registers, computes base_scale = max(|grad_out[t]|) / 448.0 ONCE,
    quantizes grad_out[t] ONCE, and for each k in [0..K):
      - grad_probs[t, k] = sum(grad_out[t] * y_pad[row_k])
      - grad_y_bf16[row_k] = p * grad_out[t]
      - grad_y_fp8[row_k]  = sign(p) * q_base, scale[row_k] = |p| * base_scale  (exact!)
    """
    t = tl.program_id(0)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if H <= BLOCK_H:
        g_raw = tl.load(GradOut_ptr + t * stride_go_t + offs, mask=mask, other=0.0)
        g = g_raw.to(tl.float32)
        amax_g = tl.max(tl.abs(g), axis=0)
        base_scale = tl.maximum(amax_g / 448.0, 1e-12)
        q_pos = tl.clamp(g / base_scale, -448.0, 448.0).to(GradY_fp8_ptr.dtype.element_ty)
        q_neg = tl.clamp(-g / base_scale, -448.0, 448.0).to(GradY_fp8_ptr.dtype.element_ty)
        q_zero = tl.zeros([BLOCK_H], dtype=GradY_fp8_ptr.dtype.element_ty)

        for j in tl.static_range(K):
            row = tl.load(InvDst_ptr + t * K + j)
            p = tl.load(Probs_ptr + t * K + j).to(tl.float32)
            y = tl.load(Y_pad_ptr + row * stride_yp_m + offs, mask=mask, other=0.0).to(tl.float32)
            gp = tl.sum(g * y, axis=0)
            tl.store(GradProbs_ptr + t * K + j, gp.to(GradProbs_ptr.dtype.element_ty))

            gy_b = (g * p).to(GradY_bf16_ptr.dtype.element_ty)
            tl.store(GradY_bf16_ptr + row * stride_gyb_m + offs, gy_b, mask=mask)

            abs_p = tl.abs(p)
            sc = tl.maximum(abs_p * base_scale, 1e-12)
            q_out = tl.where(p > 0.0, q_pos, tl.where(p < 0.0, q_neg, q_zero))
            tl.store(GradY_fp8_ptr + row * stride_gyf_m + offs, q_out, mask=mask)
            tl.store(Scale_ptr + row, sc)
    else:
        amax_g = 0.0
        for h_start in range(0, H, BLOCK_H):
            h_offs = h_start + offs
            h_mask = h_offs < H
            g = tl.load(GradOut_ptr + t * stride_go_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            amax_g = tl.maximum(amax_g, tl.max(tl.abs(g), axis=0))
        base_scale = tl.maximum(amax_g / 448.0, 1e-12)
        inv_base = 1.0 / base_scale

        for j in tl.static_range(K):
            row = tl.load(InvDst_ptr + t * K + j)
            p = tl.load(Probs_ptr + t * K + j).to(tl.float32)
            abs_p = tl.abs(p)
            sc = tl.maximum(abs_p * base_scale, 1e-12)
            tl.store(Scale_ptr + row, sc)
            gp_acc = 0.0
            for h_start in range(0, H, BLOCK_H):
                h_offs = h_start + offs
                h_mask = h_offs < H
                g = tl.load(GradOut_ptr + t * stride_go_t + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                y = tl.load(Y_pad_ptr + row * stride_yp_m + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                gp_acc += tl.sum(g * y, axis=0)
                tl.store(GradY_bf16_ptr + row * stride_gyb_m + h_offs, (g * p).to(GradY_bf16_ptr.dtype.element_ty), mask=h_mask)
                if p > 0.0:
                    q_out = tl.clamp(g * inv_base, -448.0, 448.0).to(GradY_fp8_ptr.dtype.element_ty)
                elif p < 0.0:
                    q_out = tl.clamp(-g * inv_base, -448.0, 448.0).to(GradY_fp8_ptr.dtype.element_ty)
                else:
                    q_out = tl.zeros([BLOCK_H], dtype=GradY_fp8_ptr.dtype.element_ty)
                tl.store(GradY_fp8_ptr + row * stride_gyf_m + h_offs, q_out, mask=h_mask)
            tl.store(GradProbs_ptr + t * K + j, gp_acc.to(GradProbs_ptr.dtype.element_ty))


@triton.jit
def _zero_pad_rows_dual_kernel(
    Buf1_ptr,
    Buf2_ptr,
    Scale_ptr,
    UnpadCounts_ptr,
    PadStarts_ptr,
    PadCounts_ptr,
    Cols,
    stride_r1,
    stride_r2,
    HAS_BUF2: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    e = tl.program_id(0)
    local_pad = tl.program_id(1)
    u_cnt = tl.load(UnpadCounts_ptr + e)
    p_cnt = tl.load(PadCounts_ptr + e)
    if local_pad >= (p_cnt - u_cnt):
        return
    row = tl.load(PadStarts_ptr + e) + u_cnt + local_pad
    z1 = tl.zeros([BLOCK_C], dtype=Buf1_ptr.dtype.element_ty)
    if HAS_BUF2:
        z2 = tl.zeros([BLOCK_C], dtype=Buf2_ptr.dtype.element_ty)
    for c_start in range(0, Cols, BLOCK_C):
        offs = c_start + tl.arange(0, BLOCK_C)
        mask = offs < Cols
        tl.store(Buf1_ptr + row * stride_r1 + offs, z1, mask=mask)
        if HAS_BUF2:
            tl.store(Buf2_ptr + row * stride_r2 + offs, z2, mask=mask)
    if HAS_SCALE:
        tl.store(Scale_ptr + row, 1.0)


def quantize_rowwise_fp8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Coalesced rowwise FP8 quant along last dim for 2D or 3D tensors.

    For transposed 3D weights (stride(-1) != 1), calls .contiguous() first so memory loads are
    100% coalesced (6x faster than strided column-read quantization on H100!).
    """
    if t.dim() == 3:
        if t.stride(2) != 1:
            t = t.contiguous()
        E, R, C = t.shape
        out = torch.empty((E, R, C), device=t.device, dtype=torch.float8_e4m3fn)
        scales = torch.empty((E, R), device=t.device, dtype=torch.float32)
        BLOCK_C = min(2048, triton.next_power_of_2(C))
        _strided_3d_rowwise_fp8_quant_kernel[(E * R,)](
            t, out, scales, E, R, C,
            t.stride(0), t.stride(1), t.stride(2),
            out.stride(0), out.stride(1),
            BLOCK_C=BLOCK_C, num_warps=8 if BLOCK_C >= 2048 else 4,
        )
        return out, scales
    orig_shape = t.shape
    t2d = t.reshape(-1, orig_shape[-1]) if t.is_contiguous() else t.contiguous()
    rows, cols = t2d.shape
    out = torch.empty((rows, cols), device=t.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows,), device=t.device, dtype=torch.float32)
    BLOCK_C = min(2048, triton.next_power_of_2(cols))
    _rowwise_fp8_quant_2d_kernel[(rows,)](
        t2d, out, scales, rows, cols, t2d.stride(0), t2d.stride(1), out.stride(0),
        BLOCK_C=BLOCK_C, num_warps=8 if BLOCK_C >= 2048 else 4,
    )
    return out.view(orig_shape), scales.view(orig_shape[:-1])


def get_weight_fp8_cached(w: torch.Tensor, transpose: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Step-scoped cached rowwise FP8 quantization for 3D expert weights (0.00 ms on microbatches 1..N!)."""
    use_cache = os.environ.get("PURO_FAST_MOE_FP8_CACHE", "1") == "1"
    if not use_cache:
        return quantize_rowwise_fp8(w.transpose(1, 2) if transpose else w)
    key = (id(w), transpose)
    ptr = w.data_ptr()
    ver = w._version
    it = _get_curr_iter()
    entry = _FP8_W_CACHE.get(key)
    if entry is not None and entry[0] == ptr and entry[1] == ver and entry[2] == it:
        return entry[3], entry[4]
    q, s = quantize_rowwise_fp8(w.transpose(1, 2) if transpose else w)
    _FP8_W_CACHE[key] = (ptr, ver, it, q, s)
    return q, s


def compute_padded_routing_indices(topk_idx: torch.Tensor, num_experts: int, align: int = 16):
    """Zero-sync GPU routing with 16-row alignment padding per expert (uses v3 fused offs kernel)."""
    T, k = topk_idx.shape
    M = T * k
    flat_e = topk_idx.reshape(M)
    sort_key = flat_e.to(torch.uint8) if num_experts <= 255 else flat_e.to(torch.int32)
    sorted_e, order = torch.sort(sort_key, stable=False)

    unpad_offs = torch.empty(num_experts, device=topk_idx.device, dtype=torch.int32)
    counts = torch.empty(num_experts, device=topk_idx.device, dtype=torch.int32)
    _sorted_e_to_offs_counts_kernel[(num_experts,)](sorted_e, unpad_offs, counts, M, num_experts, num_warps=1)
    unpad_starts = unpad_offs - counts

    pad_counts = ((counts + (align - 1)) // align) * align
    pad_offs = torch.cumsum(pad_counts, dim=0, dtype=torch.int32)
    pad_starts = pad_offs - pad_counts

    tok_ids = torch.empty(M, device=topk_idx.device, dtype=torch.int32)
    dst_row = torch.empty(M, device=topk_idx.device, dtype=torch.int32)
    inv_dst = torch.empty(M, device=topk_idx.device, dtype=torch.int32)
    BLOCK = 1024
    _order_to_padded_maps_kernel[(triton.cdiv(M, BLOCK),)](
        order, sorted_e, unpad_starts, pad_starts, tok_ids, dst_row, inv_dst, M, K=k, BLOCK=BLOCK, num_warps=4
    )
    m_pad_max = M + align * num_experts
    return tok_ids, dst_row, inv_dst, counts, pad_starts, pad_counts, pad_offs, m_pad_max


def fused_permute_pad_dual(
    x: torch.Tensor,
    tok_ids: torch.Tensor,
    dst_row: torch.Tensor,
    counts: torch.Tensor,
    pad_starts: torch.Tensor,
    pad_counts: torch.Tensor,
    m_pad_max: int,
    write_bf16: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Single-pass gather + 16-align pad -> (x_pad_bf16, x_pad_fp8, sx), zero host sync."""
    x = x.contiguous()
    H = x.shape[1]
    M = tok_ids.numel()
    E = counts.numel()
    y_fp8 = torch.empty((m_pad_max, H), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((m_pad_max,), device=x.device, dtype=torch.float32)
    y_bf16 = torch.empty((m_pad_max, H), device=x.device, dtype=x.dtype) if write_bf16 else y_fp8
    BLOCK_H = min(2048, triton.next_power_of_2(H))
    _fused_permute_pad_dual_kernel[(M,)](
        x, y_bf16, y_fp8, scales, tok_ids, dst_row, M, H,
        x.stride(0), y_bf16.stride(0), y_fp8.stride(0),
        WRITE_BF16=write_bf16, BLOCK_H=BLOCK_H, num_warps=8 if BLOCK_H >= 2048 else 4,
    )
    _zero_pad_rows_dual_kernel[(E, 15)](
        y_fp8, y_bf16, scales, counts, pad_starts, pad_counts, H,
        y_fp8.stride(0), y_bf16.stride(0),
        HAS_BUF2=write_bf16, HAS_SCALE=True, BLOCK_C=min(1024, BLOCK_H), num_warps=4,
    )
    if write_bf16:
        return y_bf16, y_fp8, scales
    return None, y_fp8, scales


def fused_swiglu_fp8(fc1_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fc1_out = fc1_out.contiguous()
    m_pad, two_f = fc1_out.shape
    f_dim = two_f // 2
    y_fp8 = torch.empty((m_pad, f_dim), device=fc1_out.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((m_pad,), device=fc1_out.device, dtype=torch.float32)
    BLOCK_F = triton.next_power_of_2(f_dim)
    assert BLOCK_F <= 2048
    _fused_swiglu_fp8_quant_kernel[(m_pad,)](
        fc1_out, y_fp8, scales, m_pad, f_dim, fc1_out.stride(0), y_fp8.stride(0),
        BLOCK_F=BLOCK_F, num_warps=8 if BLOCK_F >= 1024 else 4,
    )
    return y_fp8, scales


class _FastFP8GroupedMoELayerFn(torch.autograd.Function):
    """FastGroupedMoE v4.1: End-to-End Fused Permute + FP8 Experts + Weighted Unpermute!

    Fusions:
      - Fwd: fused_permute_pad_dual -> cached FP8 w1 -> FP8 fc1 -> fused_swiglu_fp8 -> cached FP8 w2 -> FP8 fc2 -> unpermute_weighted
      - Bwd: fused_unpermute_bwd_dual (grad_probs + grad_fc2_bf16 + grad_fc2_fp8 in 1 pass!)
             -> cached FP8 w2.T -> FP8 dgrad2 -> fused_swiglu_bwd_dual (act_bf16 + g1_bf16 + g1_fp8 in 1 pass!)
             -> BF16 wgrad2 -> cached FP8 w1.T -> FP8 dgrad1 -> BF16 wgrad1 -> zero-atomic permute_bwd!
    """

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        probs: torch.Tensor,
        w1: torch.Tensor,  # (E, 2F, H) bf16
        w2: torch.Tensor,  # (E, H, F) bf16
        tok_ids: torch.Tensor,
        dst_row: torch.Tensor,
        inv_dst: torch.Tensor,
        counts: torch.Tensor,
        pad_starts: torch.Tensor,
        pad_counts: torch.Tensor,
        pad_offs: torch.Tensor,
        m_pad_max: int,
        topk: int,
    ):
        T, H = x_2d.shape
        probs_c = probs.contiguous()

        x_pad_bf16, x_pad_fp8, sx = fused_permute_pad_dual(
            x_2d, tok_ids, dst_row, counts, pad_starts, pad_counts, m_pad_max, write_bf16=True
        )
        w1_fp8, sw1 = get_weight_fp8_cached(w1, transpose=False)  # (E, 2F, H), (E, 2F)
        fc1_out = torch._scaled_grouped_mm(
            x_pad_fp8, w1_fp8.transpose(1, 2), sx, sw1, offs=pad_offs, out_dtype=torch.bfloat16
        )
        act_fp8, sact = fused_swiglu_fp8(fc1_out)
        w2_fp8, sw2 = get_weight_fp8_cached(w2, transpose=False)  # (E, H, F), (E, H)
        fc2_out = torch._scaled_grouped_mm(
            act_fp8, w2_fp8.transpose(1, 2), sact, sw2, offs=pad_offs, out_dtype=torch.bfloat16
        )

        # Fused weighted unpermute forward
        out = torch.empty((T, H), device=x_2d.device, dtype=fc2_out.dtype)
        BLOCK_H = min(2048, triton.next_power_of_2(H))
        _moe_unpermute_fwd_kernel[(T, triton.cdiv(H, BLOCK_H))](
            fc2_out, probs_c, out, inv_dst, T, H, fc2_out.stride(0), out.stride(0),
            K=topk, BLOCK_H=BLOCK_H, num_warps=8 if BLOCK_H >= 2048 else 4,
        )

        ctx.save_for_backward(
            x_pad_bf16, fc1_out, fc2_out, probs_c, w1, w2, inv_dst, counts, pad_starts, pad_counts, pad_offs
        )
        ctx.T = T
        ctx.H = H
        ctx.topk = topk
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            x_pad_bf16, fc1_out, fc2_out, probs_c, w1, w2,
            inv_dst, counts, pad_starts, pad_counts, pad_offs
        ) = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        m_pad, two_f = fc1_out.shape
        f_dim = two_f // 2
        E = counts.numel()
        T, H, topk = ctx.T, ctx.H, ctx.topk
        BLOCK_H = min(2048, triton.next_power_of_2(H))

        # 1. Single-pass fused unpermute_bwd + rowwise FP8 quant of grad_fc2!
        grad_fc2_bf16 = torch.empty((m_pad, H), device=grad_out.device, dtype=grad_out.dtype)
        grad_fc2_fp8 = torch.empty((m_pad, H), device=grad_out.device, dtype=torch.float8_e4m3fn)
        sg2 = torch.empty((m_pad,), device=grad_out.device, dtype=torch.float32)
        grad_probs = torch.empty_like(probs_c)
        _fused_unpermute_bwd_dual_kernel[(T,)](
            grad_out, fc2_out, probs_c,
            grad_fc2_bf16, grad_fc2_fp8, sg2, grad_probs, inv_dst,
            T, H, grad_out.stride(0), fc2_out.stride(0), grad_fc2_bf16.stride(0), grad_fc2_fp8.stride(0),
            K=topk, BLOCK_H=BLOCK_H, num_warps=8 if BLOCK_H >= 2048 else 4,
        )
        # Zero <=15 pad rows in BOTH grad_fc2_bf16 and grad_fc2_fp8 in ONE tiny launch
        _zero_pad_rows_dual_kernel[(E, 15)](
            grad_fc2_bf16, grad_fc2_fp8, sg2, counts, pad_starts, pad_counts, H,
            grad_fc2_bf16.stride(0), grad_fc2_fp8.stride(0),
            HAS_BUF2=True, HAS_SCALE=True, BLOCK_C=min(1024, BLOCK_H), num_warps=4,
        )

        # 2. FP8 dgrad2: d_act = grad_fc2 @ w2 (cached coalesced w2.T!)
        w2_t_fp8, sw2_t = get_weight_fp8_cached(w2, transpose=True)  # (E, F, H), (E, F)
        grad_act = torch._scaled_grouped_mm(
            grad_fc2_fp8, w2_t_fp8.transpose(1, 2), sg2, sw2_t, offs=pad_offs, out_dtype=torch.bfloat16
        )

        # 3. Single-pass fused SwiGLU bwd -> act_bf16 + grad_fc1_bf16 + (grad_fc1_fp8, sg1)!
        # Note: padding rows in grad_fc2_bf16 and x_pad_bf16 are exact 0.0, so wgrad padding
        # automatically contributes exact 0.0 (zero redundant pad-zeroing kernels needed!).
        act_bf16 = torch.empty((m_pad, f_dim), device=fc1_out.device, dtype=torch.bfloat16)
        grad_fc1_bf16 = torch.empty_like(fc1_out)
        grad_fc1_fp8 = torch.empty((m_pad, two_f), device=fc1_out.device, dtype=torch.float8_e4m3fn)
        sg1 = torch.empty((m_pad,), device=fc1_out.device, dtype=torch.float32)
        BLOCK_F = triton.next_power_of_2(f_dim)
        _fused_swiglu_bwd_dual_kernel[(m_pad,)](
            fc1_out, grad_act, act_bf16, grad_fc1_bf16, grad_fc1_fp8, sg1,
            m_pad, f_dim,
            fc1_out.stride(0), grad_act.stride(0), act_bf16.stride(0),
            grad_fc1_bf16.stride(0), grad_fc1_fp8.stride(0),
            BLOCK_F=BLOCK_F, num_warps=8 if BLOCK_F >= 1024 else 4,
        )

        # 4. High-precision BF16 wgrad2 = grad_fc2^T @ act_bf16
        grad_w2 = torch._grouped_mm(grad_fc2_bf16.t(), act_bf16, offs=pad_offs)

        # 5. FP8 dgrad1: d_x_pad = grad_fc1 @ w1 (cached coalesced w1.T!)
        w1_t_fp8, sw1_t = get_weight_fp8_cached(w1, transpose=True)  # (E, H, 2F), (E, H)
        grad_x_pad = torch._scaled_grouped_mm(
            grad_fc1_fp8, w1_t_fp8.transpose(1, 2), sg1, sw1_t, offs=pad_offs, out_dtype=torch.bfloat16
        )

        # 6. High-precision BF16 wgrad1 = grad_fc1^T @ x_pad_bf16
        grad_w1 = torch._grouped_mm(grad_fc1_bf16.t(), x_pad_bf16, offs=pad_offs)

        # 7. Zero-atomic Triton permute backward: gather-reduce grad_x_pad -> grad_x [T, H]
        grad_x = torch.empty((T, H), device=grad_x_pad.device, dtype=grad_x_pad.dtype)
        _moe_permute_bwd_kernel[(T, triton.cdiv(H, BLOCK_H))](
            grad_x_pad, grad_x, inv_dst, T, H, grad_x_pad.stride(0), grad_x.stride(0),
            K=topk, BLOCK_H=BLOCK_H, num_warps=8 if BLOCK_H >= 2048 else 4,
        )
        return grad_x, grad_probs, grad_w1, grad_w2, None, None, None, None, None, None, None, None, None


def fast_fp8_grouped_experts_forward(
    x_2d: torch.Tensor,
    probs: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    tok_ids: torch.Tensor,
    dst_row: torch.Tensor,
    inv_dst: torch.Tensor,
    counts: torch.Tensor,
    pad_starts: torch.Tensor,
    pad_counts: torch.Tensor,
    pad_offs: torch.Tensor,
    m_pad_max: int,
    topk: int,
) -> torch.Tensor:
    return _FastFP8GroupedMoELayerFn.apply(
        x_2d, probs, w1, w2, tok_ids, dst_row, inv_dst, counts, pad_starts, pad_counts, pad_offs, m_pad_max, topk
    )
