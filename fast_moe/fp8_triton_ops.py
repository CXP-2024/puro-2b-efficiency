"""Fused Triton FP8 (E4M3 rowwise) quantization kernels paired with PyTorch native
single-kernel ``torch._scaled_grouped_mm`` for FastGroupedMoE.

Eliminates the 2.2 ms unfused quantization bottleneck found in job 38280 by fusing:
  1. Permute + 16-row alignment padding + FP8 E4M3 rowwise quantization (1 pass).
  2. SwiGLU activation + FP8 E4M3 rowwise quantization (1 pass).
  3. 3D expert weight rowwise FP8 E4M3 quantization (1 pass).
  4. Zero-sync padded offset computation via fixed upper-bound buffer ``M + 16 * E``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from .triton_ops import fast_moe_unpermute_weighted

FP8_MAX = 448.0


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
    """Map sorted position s -> (orig token tok_ids[s], padded dst row dst_row[s], inv_dst[orig_flat] = dst_row)."""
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
def _fused_permute_pad_fp8_quant_kernel(
    X_ptr,
    Y_fp8_ptr,
    Scale_ptr,
    TokIds_ptr,
    DstRow_ptr,
    M,
    H,
    stride_x_t,
    stride_y_m,
    BLOCK_H: tl.constexpr,
):
    """1D grid over M active routed tokens: gather X[tok] -> rowwise amax -> store FP8 + scale at DstRow."""
    s = tl.program_id(0)
    if s >= M:
        return
    tok = tl.load(TokIds_ptr + s)
    dst = tl.load(DstRow_ptr + s)

    if H <= BLOCK_H:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        val = tl.load(X_ptr + tok * stride_x_t + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(val), axis=0)
        scale = tl.maximum(amax / 448.0, 1e-12)
        q = tl.clamp(val / scale, -448.0, 448.0).to(Y_fp8_ptr.dtype.element_ty)
        tl.store(Y_fp8_ptr + dst * stride_y_m + offs, q, mask=mask)
        tl.store(Scale_ptr + dst, scale)
    else:
        amax = 0.0
        for h_start in range(0, H, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H)
            mask = offs < H
            val = tl.load(X_ptr + tok * stride_x_t + offs, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(val), axis=0))
        scale = tl.maximum(amax / 448.0, 1e-12)
        inv_scale = 1.0 / scale
        for h_start in range(0, H, BLOCK_H):
            offs = h_start + tl.arange(0, BLOCK_H)
            mask = offs < H
            val = tl.load(X_ptr + tok * stride_x_t + offs, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(val * inv_scale, -448.0, 448.0).to(Y_fp8_ptr.dtype.element_ty)
            tl.store(Y_fp8_ptr + dst * stride_y_m + offs, q, mask=mask)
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
    """Single-pass SwiGLU + rowwise FP8 E4M3 quantization (for F_dim <= 2048, 100% in registers)."""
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
def _rowwise_fp8_quant_2d_kernel(
    X_ptr,
    Y_fp8_ptr,
    Scale_ptr,
    Rows,
    Cols,
    stride_x_r,
    stride_y_r,
    BLOCK_C: tl.constexpr,
):
    """Single-pass rowwise FP8 E4M3 quantization for 2D or flattened-3D weights/activations."""
    r = tl.program_id(0)
    if r >= Rows:
        return
    if Cols <= BLOCK_C:
        offs = tl.arange(0, BLOCK_C)
        mask = offs < Cols
        val = tl.load(X_ptr + r * stride_x_r + offs, mask=mask, other=0.0).to(tl.float32)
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
            val = tl.load(X_ptr + r * stride_x_r + offs, mask=mask, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(val), axis=0))
        scale = tl.maximum(amax / 448.0, 1e-12)
        inv_scale = 1.0 / scale
        for c_start in range(0, Cols, BLOCK_C):
            offs = c_start + tl.arange(0, BLOCK_C)
            mask = offs < Cols
            val = tl.load(X_ptr + r * stride_x_r + offs, mask=mask, other=0.0).to(tl.float32)
            q = tl.clamp(val * inv_scale, -448.0, 448.0).to(Y_fp8_ptr.dtype.element_ty)
            tl.store(Y_fp8_ptr + r * stride_y_r + offs, q, mask=mask)
        tl.store(Scale_ptr + r, scale)


@triton.jit
def _zero_pad_rows_kernel(
    Buf_ptr,
    Scale_ptr,
    UnpadCounts_ptr,
    PadStarts_ptr,
    PadCounts_ptr,
    Cols,
    stride_r,
    BLOCK_C: tl.constexpr,
):
    """Zero only the tiny padding rows [PadStarts[e]+UnpadCounts[e], PadStarts[e]+PadCounts[e]) for each expert e."""
    e = tl.program_id(0)
    local_pad = tl.program_id(1)
    u_cnt = tl.load(UnpadCounts_ptr + e)
    p_cnt = tl.load(PadCounts_ptr + e)
    n_pad = p_cnt - u_cnt
    if local_pad >= n_pad:
        return
    row = tl.load(PadStarts_ptr + e) + u_cnt + local_pad
    zeros = tl.zeros([BLOCK_C], dtype=Buf_ptr.dtype.element_ty)
    for c_start in range(0, Cols, BLOCK_C):
        offs = c_start + tl.arange(0, BLOCK_C)
        mask = offs < Cols
        tl.store(Buf_ptr + row * stride_r + offs, zeros, mask=mask)
    if Scale_ptr is not None:
        tl.store(Scale_ptr + row, 1.0)


def quantize_rowwise_fp8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize last dim of t ([..., Cols]) into (float8_e4m3fn, float32 scales [...])."""
    orig_shape = t.shape
    t2d = t.contiguous().view(-1, orig_shape[-1])
    rows, cols = t2d.shape
    out = torch.empty((rows, cols), device=t.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows,), device=t.device, dtype=torch.float32)
    BLOCK_C = min(2048, triton.next_power_of_2(cols))
    _rowwise_fp8_quant_2d_kernel[(rows,)](
        t2d, out, scales, rows, cols, t2d.stride(0), out.stride(0), BLOCK_C=BLOCK_C, num_warps=8 if BLOCK_C >= 2048 else 4
    )
    return out.view(orig_shape), scales.view(orig_shape[:-1])


def compute_padded_routing_indices(topk_idx: torch.Tensor, num_experts: int, align: int = 16):
    """Zero-sync GPU routing with 16-row alignment padding per expert for FP8 _scaled_grouped_mm."""
    T, k = topk_idx.shape
    M = T * k
    flat_e = topk_idx.reshape(M)
    sort_key = flat_e.to(torch.uint8) if num_experts <= 255 else flat_e.to(torch.int32)
    sorted_e, order = torch.sort(sort_key, stable=False)
    boundaries = torch.arange(num_experts, device=topk_idx.device, dtype=sort_key.dtype)
    unpad_offs = torch.searchsorted(sorted_e, boundaries, right=True).to(torch.int32)
    counts = torch.diff(unpad_offs, prepend=unpad_offs.new_zeros(1))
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


def fused_permute_pad_fp8(
    x: torch.Tensor,
    tok_ids: torch.Tensor,
    dst_row: torch.Tensor,
    counts: torch.Tensor,
    pad_starts: torch.Tensor,
    pad_counts: torch.Tensor,
    m_pad_max: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass gather + 16-align pad + FP8 E4M3 quantization (zero host sync)."""
    x = x.contiguous()
    H = x.shape[1]
    M = tok_ids.numel()
    E = counts.numel()
    y_fp8 = torch.empty((m_pad_max, H), device=x.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((m_pad_max,), device=x.device, dtype=torch.float32)
    BLOCK_H = min(2048, triton.next_power_of_2(H))
    _fused_permute_pad_fp8_quant_kernel[(M,)](
        x, y_fp8, scales, tok_ids, dst_row, M, H, x.stride(0), y_fp8.stride(0),
        BLOCK_H=BLOCK_H, num_warps=8 if BLOCK_H >= 2048 else 4,
    )
    # Zero only the <=15 pad rows per expert (grid = (E, 15))
    _zero_pad_rows_kernel[(E, 15)](
        y_fp8, scales, counts, pad_starts, pad_counts, H, y_fp8.stride(0),
        BLOCK_C=min(1024, BLOCK_H), num_warps=4,
    )
    return y_fp8, scales


def fused_swiglu_fp8(fc1_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SwiGLU + FP8 E4M3 rowwise quantization."""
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


class _FP8GroupedMLPOnlyFn(torch.autograd.Function):
    """Hybrid FP8 Forward + FP8 Dgrad + BF16 Wgrad for 2-layer SwiGLU MoE experts."""

    @staticmethod
    def forward(
        ctx,
        x_pad_bf16: torch.Tensor,
        x_pad_fp8: torch.Tensor,
        sx: torch.Tensor,
        w1: torch.Tensor,  # (E, 2F, H) bf16
        w2: torch.Tensor,  # (E, H, F) bf16
        counts: torch.Tensor,
        pad_starts: torch.Tensor,
        pad_counts: torch.Tensor,
        pad_offs: torch.Tensor,
    ):
        w1_fp8, sw1 = quantize_rowwise_fp8(w1)  # (E, 2F, H), (E, 2F)
        fc1_out = torch._scaled_grouped_mm(
            x_pad_fp8, w1_fp8.transpose(1, 2), sx, sw1, offs=pad_offs, out_dtype=torch.bfloat16
        )
        act_fp8, sact = fused_swiglu_fp8(fc1_out)
        w2_fp8, sw2 = quantize_rowwise_fp8(w2)  # (E, H, F), (E, H)
        fc2_out = torch._scaled_grouped_mm(
            act_fp8, w2_fp8.transpose(1, 2), sact, sw2, offs=pad_offs, out_dtype=torch.bfloat16
        )
        ctx.save_for_backward(x_pad_bf16, fc1_out, w1, w2, counts, pad_starts, pad_counts, pad_offs)
        return fc2_out

    @staticmethod
    def backward(ctx, grad_fc2: torch.Tensor):
        from .triton_ops import _swiglu_bwd_kernel, _swiglu_fwd_kernel

        x_pad_bf16, fc1_out, w1, w2, counts, pad_starts, pad_counts, pad_offs = ctx.saved_tensors
        grad_fc2 = grad_fc2.contiguous()
        m_pad, two_f = fc1_out.shape
        f_dim = two_f // 2
        E = counts.numel()
        H = grad_fc2.shape[1]

        # Zero the <=15 uninitialized pad rows per expert inside grad_fc2 (2 us, prevents NaN/garbage)
        _zero_pad_rows_kernel[(E, 15)](
            grad_fc2, None, counts, pad_starts, pad_counts, H, grad_fc2.stride(0),
            BLOCK_C=min(1024, triton.next_power_of_2(H)), num_warps=4,
        )

        # 1. d_act = grad_fc2 @ w2 (FP8 dgrad)
        g2_fp8, sg2 = quantize_rowwise_fp8(grad_fc2)
        w2_t_fp8, sw2_t = quantize_rowwise_fp8(w2.transpose(1, 2))  # (E, F, H), (E, F)
        grad_act = torch._scaled_grouped_mm(
            g2_fp8, w2_t_fp8.transpose(1, 2), sg2, sw2_t, offs=pad_offs, out_dtype=torch.bfloat16
        )

        # Recompute act (BF16) for wgrad2 + SwiGLU backward in Triton
        act_bf16 = torch.empty((m_pad, f_dim), device=fc1_out.device, dtype=torch.bfloat16)
        BLOCK_F = min(512, triton.next_power_of_2(f_dim))
        _swiglu_fwd_kernel[(m_pad, triton.cdiv(f_dim, BLOCK_F))](
            fc1_out, act_bf16, m_pad, f_dim, fc1_out.stride(0), act_bf16.stride(0), BLOCK_F=BLOCK_F, num_warps=4
        )
        _zero_pad_rows_kernel[(E, 15)](
            act_bf16, None, counts, pad_starts, pad_counts, f_dim, act_bf16.stride(0),
            BLOCK_C=min(1024, triton.next_power_of_2(f_dim)), num_warps=4,
        )

        # 2. grad_w2 = grad_fc2^T @ act (BF16 single-kernel _grouped_mm)
        grad_w2 = torch._grouped_mm(grad_fc2.t(), act_bf16, offs=pad_offs)

        # 3. SwiGLU backward
        grad_fc1 = torch.empty_like(fc1_out)
        _swiglu_bwd_kernel[(m_pad, triton.cdiv(f_dim, BLOCK_F))](
            fc1_out, grad_act, grad_fc1, m_pad, f_dim,
            fc1_out.stride(0), grad_act.stride(0), grad_fc1.stride(0), BLOCK_F=BLOCK_F, num_warps=4,
        )
        _zero_pad_rows_kernel[(E, 15)](
            grad_fc1, None, counts, pad_starts, pad_counts, two_f, grad_fc1.stride(0),
            BLOCK_C=min(1024, triton.next_power_of_2(two_f)), num_warps=4,
        )

        # 4. d_x = grad_fc1 @ w1 (FP8 dgrad)
        g1_fp8, sg1 = quantize_rowwise_fp8(grad_fc1)
        w1_t_fp8, sw1_t = quantize_rowwise_fp8(w1.transpose(1, 2))  # (E, H, 2F), (E, H)
        grad_x_pad = torch._scaled_grouped_mm(
            g1_fp8, w1_t_fp8.transpose(1, 2), sg1, sw1_t, offs=pad_offs, out_dtype=torch.bfloat16
        )

        # 5. grad_w1 = grad_fc1^T @ x_pad (BF16 single-kernel _grouped_mm)
        grad_w1 = torch._grouped_mm(grad_fc1.t(), x_pad_bf16, offs=pad_offs)

        return grad_x_pad, None, None, grad_w1, grad_w2, None, None, None, None
