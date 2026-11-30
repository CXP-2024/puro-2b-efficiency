"""Zero-atomic Triton kernels for MoE token permutation, weighted unpermutation,
and fused SwiGLU, combined with PyTorch native single-kernel torch._grouped_mm.

Design goals:
  1. Zero CPU-GPU synchronization (no .item() / .tolist() / .cpu() in forward/backward).
  2. Zero atomic operations in both forward and backward passes (gather + gather-reduce
     using exact bijection (tok_ids, inv_order)).
  3. Batched 3D expert weights stored in standard (E, out_features, in_features) layout
     so weight.transpose(1, 2) is zero-copy col-major B for torch._grouped_mm and
     matches Megatron/MuonHyperball conventions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels: Permute (Fwd: gather, Bwd: gather-reduce over top-k slots)
# ---------------------------------------------------------------------------


@triton.jit
def _moe_permute_fwd_kernel(
    X_ptr,
    Y_ptr,
    TokIds_ptr,
    M,
    H,
    stride_x_t,
    stride_y_m,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    bh = tl.program_id(1)
    if row >= M:
        return
    tok = tl.load(TokIds_ptr + row)
    offs = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    val = tl.load(X_ptr + tok * stride_x_t + offs, mask=mask)
    tl.store(Y_ptr + row * stride_y_m + offs, val, mask=mask)


@triton.jit
def _moe_permute_bwd_kernel(
    GradY_ptr,
    GradX_ptr,
    InvOrder_ptr,
    T,
    H,
    stride_gy_m,
    stride_gx_t,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    bh = tl.program_id(1)
    if tok >= T:
        return
    offs = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    base_inv = tok * K
    for j in tl.static_range(K):
        slot = tl.load(InvOrder_ptr + base_inv + j)
        val = tl.load(GradY_ptr + slot * stride_gy_m + offs, mask=mask, other=0.0)
        acc += val.to(tl.float32)
    tl.store(GradX_ptr + tok * stride_gx_t + offs, acc.to(GradX_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Triton kernels: Weighted Unpermute (Fwd: weighted gather-reduce,
#                                     Bwd: fused grad_y_perm + grad_probs)
# ---------------------------------------------------------------------------


@triton.jit
def _moe_unpermute_fwd_kernel(
    Y_perm_ptr,
    Probs_ptr,
    Out_ptr,
    InvOrder_ptr,
    T,
    H,
    stride_yp_m,
    stride_out_t,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    tok = tl.program_id(0)
    bh = tl.program_id(1)
    if tok >= T:
        return
    offs = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    base = tok * K
    for j in tl.static_range(K):
        slot = tl.load(InvOrder_ptr + base + j)
        w = tl.load(Probs_ptr + base + j).to(tl.float32)
        val = tl.load(Y_perm_ptr + slot * stride_yp_m + offs, mask=mask, other=0.0)
        acc += w * val.to(tl.float32)
    tl.store(Out_ptr + tok * stride_out_t + offs, acc.to(Out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _moe_unpermute_bwd_kernel(
    GradOut_ptr,
    Y_perm_ptr,
    Probs_ptr,
    GradY_perm_ptr,
    GradProbs_ptr,
    InvOrder_ptr,
    T,
    H,
    stride_go_t,
    stride_yp_m,
    stride_gyp_m,
    K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # 1D grid over tokens T; single-pass over H when BLOCK_H >= H, loading GradOut ONCE per tile.
    tok = tl.program_id(0)
    if tok >= T:
        return
    base = tok * K

    if H <= BLOCK_H:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        go = tl.load(GradOut_ptr + tok * stride_go_t + offs, mask=mask, other=0.0).to(tl.float32)
        for j in tl.static_range(K):
            slot = tl.load(InvOrder_ptr + base + j)
            w = tl.load(Probs_ptr + base + j).to(tl.float32)
            yp = tl.load(Y_perm_ptr + slot * stride_yp_m + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                GradY_perm_ptr + slot * stride_gyp_m + offs,
                (go * w).to(GradY_perm_ptr.dtype.element_ty),
                mask=mask,
            )
            gp = tl.sum(go * yp, axis=0)
            tl.store(GradProbs_ptr + base + j, gp.to(GradProbs_ptr.dtype.element_ty))
    else:
        for j in tl.static_range(K):
            slot = tl.load(InvOrder_ptr + base + j)
            w = tl.load(Probs_ptr + base + j).to(tl.float32)
            gp_acc = 0.0
            for h_start in range(0, H, BLOCK_H):
                offs = h_start + tl.arange(0, BLOCK_H)
                mask = offs < H
                go = tl.load(GradOut_ptr + tok * stride_go_t + offs, mask=mask, other=0.0).to(tl.float32)
                yp = tl.load(Y_perm_ptr + slot * stride_yp_m + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(
                    GradY_perm_ptr + slot * stride_gyp_m + offs,
                    (go * w).to(GradY_perm_ptr.dtype.element_ty),
                    mask=mask,
                )
                gp_acc += tl.sum(go * yp, axis=0)
            tl.store(GradProbs_ptr + base + j, gp_acc.to(GradProbs_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# Triton kernels: Fused SwiGLU (input [M, 2*F] -> output [M, F])
# ---------------------------------------------------------------------------


@triton.jit
def _swiglu_fwd_kernel(
    X_ptr,
    Y_ptr,
    M,
    F_dim,
    stride_x_m,
    stride_y_m,
    BLOCK_F: tl.constexpr,
):
    row = tl.program_id(0)
    bf = tl.program_id(1)
    if row >= M:
        return
    offs = bf * BLOCK_F + tl.arange(0, BLOCK_F)
    mask = offs < F_dim
    gate = tl.load(X_ptr + row * stride_x_m + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(X_ptr + row * stride_x_m + F_dim + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate)
    out = (gate * sig) * up
    tl.store(Y_ptr + row * stride_y_m + offs, out.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(
    X_ptr,
    GradY_ptr,
    GradX_ptr,
    M,
    F_dim,
    stride_x_m,
    stride_gy_m,
    stride_gx_m,
    BLOCK_F: tl.constexpr,
):
    row = tl.program_id(0)
    bf = tl.program_id(1)
    if row >= M:
        return
    offs = bf * BLOCK_F + tl.arange(0, BLOCK_F)
    mask = offs < F_dim
    gate = tl.load(X_ptr + row * stride_x_m + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(X_ptr + row * stride_x_m + F_dim + offs, mask=mask, other=0.0).to(tl.float32)
    gy = tl.load(GradY_ptr + row * stride_gy_m + offs, mask=mask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(gate)
    silu = gate * sig
    dsilu = sig * (1.0 + gate * (1.0 - sig))
    dgate = gy * up * dsilu
    dup = gy * silu

    tl.store(GradX_ptr + row * stride_gx_m + offs, dgate.to(GradX_ptr.dtype.element_ty), mask=mask)
    tl.store(GradX_ptr + row * stride_gx_m + F_dim + offs, dup.to(GradX_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Autograd Functions
# ---------------------------------------------------------------------------


class _FastMoEPermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, tok_ids: torch.Tensor, inv_order: torch.Tensor, topk: int):
        x = x.contiguous()
        T, H = x.shape
        M = tok_ids.numel()
        y = torch.empty((M, H), device=x.device, dtype=x.dtype)
        BLOCK_H = 512 if H >= 512 else triton.next_power_of_2(H)
        grid = (M, triton.cdiv(H, BLOCK_H))
        _moe_permute_fwd_kernel[grid](
            x, y, tok_ids, M, H, x.stride(0), y.stride(0), BLOCK_H=BLOCK_H, num_warps=4
        )
        ctx.save_for_backward(inv_order)
        ctx.T = T
        ctx.H = H
        ctx.topk = topk
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        (inv_order,) = ctx.saved_tensors
        grad_y = grad_y.contiguous()
        T, H, topk = ctx.T, ctx.H, ctx.topk
        grad_x = torch.empty((T, H), device=grad_y.device, dtype=grad_y.dtype)
        BLOCK_H = 512 if H >= 512 else triton.next_power_of_2(H)
        grid = (T, triton.cdiv(H, BLOCK_H))
        _moe_permute_bwd_kernel[grid](
            grad_y,
            grad_x,
            inv_order,
            T,
            H,
            grad_y.stride(0),
            grad_x.stride(0),
            K=topk,
            BLOCK_H=BLOCK_H,
            num_warps=4,
        )
        return grad_x, None, None, None


class _FastMoEUnpermuteWeightedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_perm: torch.Tensor, probs: torch.Tensor, inv_order: torch.Tensor, topk: int):
        y_perm = y_perm.contiguous()
        probs_c = probs.contiguous()
        T, k = probs_c.shape
        assert k == topk
        H = y_perm.shape[1]
        out = torch.empty((T, H), device=y_perm.device, dtype=y_perm.dtype)
        BLOCK_H = 512 if H >= 512 else triton.next_power_of_2(H)
        grid = (T, triton.cdiv(H, BLOCK_H))
        _moe_unpermute_fwd_kernel[grid](
            y_perm,
            probs_c,
            out,
            inv_order,
            T,
            H,
            y_perm.stride(0),
            out.stride(0),
            K=topk,
            BLOCK_H=BLOCK_H,
            num_warps=4,
        )
        ctx.save_for_backward(y_perm, probs_c, inv_order)
        ctx.topk = topk
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        y_perm, probs_c, inv_order = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        T, H = grad_out.shape
        topk = ctx.topk
        grad_y_perm = torch.empty_like(y_perm)
        grad_probs = torch.empty_like(probs_c)
        BLOCK_H = min(2048, triton.next_power_of_2(H))
        grid = (T,)
        _moe_unpermute_bwd_kernel[grid](
            grad_out,
            y_perm,
            probs_c,
            grad_y_perm,
            grad_probs,
            inv_order,
            T,
            H,
            grad_out.stride(0),
            y_perm.stride(0),
            grad_y_perm.stride(0),
            K=topk,
            BLOCK_H=BLOCK_H,
            num_warps=8 if BLOCK_H >= 2048 else 4,
        )
        return grad_y_perm, grad_probs, None, None


class _TritonSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        x = x.contiguous()
        M, two_f = x.shape
        F_dim = two_f // 2
        y = torch.empty((M, F_dim), device=x.device, dtype=x.dtype)
        BLOCK_F = 512 if F_dim >= 512 else triton.next_power_of_2(F_dim)
        grid = (M, triton.cdiv(F_dim, BLOCK_F))
        _swiglu_fwd_kernel[grid](
            x, y, M, F_dim, x.stride(0), y.stride(0), BLOCK_F=BLOCK_F, num_warps=4
        )
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        (x,) = ctx.saved_tensors
        grad_y = grad_y.contiguous()
        M, two_f = x.shape
        F_dim = two_f // 2
        grad_x = torch.empty_like(x)
        BLOCK_F = 512 if F_dim >= 512 else triton.next_power_of_2(F_dim)
        grid = (M, triton.cdiv(F_dim, BLOCK_F))
        _swiglu_bwd_kernel[grid](
            x,
            grad_y,
            grad_x,
            M,
            F_dim,
            x.stride(0),
            grad_y.stride(0),
            grad_x.stride(0),
            BLOCK_F=BLOCK_F,
            num_warps=4,
        )
        return grad_x


def fast_moe_permute(x: torch.Tensor, tok_ids: torch.Tensor, inv_order: torch.Tensor, topk: int) -> torch.Tensor:
    return _FastMoEPermuteFn.apply(x, tok_ids, inv_order, topk)


def fast_moe_unpermute_weighted(
    y_perm: torch.Tensor, probs: torch.Tensor, inv_order: torch.Tensor, topk: int
) -> torch.Tensor:
    return _FastMoEUnpermuteWeightedFn.apply(y_perm, probs, inv_order, topk)


def triton_swiglu(x: torch.Tensor) -> torch.Tensor:
    return _TritonSwiGLUFn.apply(x)


@triton.jit
def _order_to_maps_kernel(
    Order_ptr,
    TokIds_ptr,
    InvOrder_ptr,
    M,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    o = tl.load(Order_ptr + offs, mask=mask, other=0)
    tok = o // K
    tl.store(TokIds_ptr + offs, tok.to(tl.int32), mask=mask)
    tl.store(InvOrder_ptr + o, offs.to(tl.int32), mask=mask)


def compute_routing_indices(
    topk_idx: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute GPU-only (tok_ids, inv_order, counts, offs) with ZERO host synchronization.

    Avoids torch.bincount (which forces a synchronous cudaStreamSynchronize on CUDA to
    determine output length) by using 8-bit CUB radix sort + torch.searchsorted +
    a single fused Triton kernel for (tok_ids, inv_order). Verified zero-sync under
    ``torch.cuda.set_sync_debug_mode('error')``.

    Args:
        topk_idx: [T, k] int64/int32 expert indices in [0, num_experts)
        num_experts: E

    Returns:
        tok_ids:   [T * k] int32 original token index for each permuted row
        inv_order: [T * k] int32 inverse permutation mapping (tok * k + j) -> permuted row
        counts:    [E] int32 token counts per expert (reusable for aux_loss without F.one_hot)
        offs:      [E] int32 inclusive cumulative end offsets for torch._grouped_mm
    """
    T, k = topk_idx.shape
    M = T * k
    flat_e = topk_idx.reshape(M)
    sort_key = flat_e.to(torch.uint8) if num_experts <= 255 else flat_e.to(torch.int32)
    sorted_e, order = torch.sort(sort_key, stable=False)
    tok_ids = torch.empty(M, device=topk_idx.device, dtype=torch.int32)
    inv_order = torch.empty(M, device=topk_idx.device, dtype=torch.int32)
    BLOCK = 1024
    _order_to_maps_kernel[(triton.cdiv(M, BLOCK),)](
        order, tok_ids, inv_order, M, K=k, BLOCK=BLOCK, num_warps=4
    )
    boundaries = torch.arange(num_experts, device=topk_idx.device, dtype=sort_key.dtype)
    offs = torch.searchsorted(sorted_e, boundaries, right=True).to(torch.int32)
    counts = torch.diff(offs, prepend=offs.new_zeros(1))
    return tok_ids, inv_order, counts, offs


class FastGroupedMoEBlock(nn.Module):
    """Standalone fast single-kernel MoE layer (for benchmarking and drop-in reference).

    Stores weights as 3D tensors in standard (E, out, in) layout:
      - weight_fc1: (E, 2 * moe_ffn_hidden_size, hidden_size)
      - weight_fc2: (E, hidden_size, moe_ffn_hidden_size)
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        moe_ffn_hidden_size: int,
        topk: int,
        init_std: float = 0.018,
        aux_loss_coeff: float = 0.01,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.moe_ffn_hidden_size = moe_ffn_hidden_size
        self.topk = topk
        self.aux_loss_coeff = aux_loss_coeff

        self.router_weight = nn.Parameter(torch.empty(num_experts, hidden_size, dtype=dtype))
        self.weight_fc1 = nn.Parameter(torch.empty(num_experts, 2 * moe_ffn_hidden_size, hidden_size, dtype=dtype))
        self.weight_fc2 = nn.Parameter(torch.empty(num_experts, hidden_size, moe_ffn_hidden_size, dtype=dtype))
        nn.init.normal_(self.router_weight, mean=0.0, std=init_std)
        nn.init.normal_(self.weight_fc1, mean=0.0, std=init_std)
        nn.init.normal_(self.weight_fc2, mean=0.0, std=init_std)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [T, H] or [S, B, H]
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.hidden_size)
        T = x_2d.shape[0]

        # Router in FP32 for numerical stability
        logits = F.linear(x_2d.float(), self.router_weight.float())
        scores_full = torch.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(logits, self.topk, dim=-1)
        probs = torch.softmax(topk_vals, dim=-1).to(x_2d.dtype)

        tok_ids, inv_order, counts, offs = compute_routing_indices(topk_idx, self.num_experts)

        # GShard-style switch aux loss reusing bincount (all on GPU, no one_hot alloc, no sync)
        if self.training and self.aux_loss_coeff > 0.0:
            f_i = counts.float() / (T * self.topk)
            p_i = scores_full.mean(dim=0)
            aux_loss = self.num_experts * torch.sum(f_i * p_i) * self.aux_loss_coeff
        else:
            aux_loss = x_2d.new_zeros((), dtype=torch.float32)

        x_perm = fast_moe_permute(x_2d, tok_ids, inv_order, self.topk)
        # Zero-copy col-major B: (E, 2*F, H).transpose(1, 2) -> (E, H, 2*F)
        fc1_out = torch._grouped_mm(x_perm, self.weight_fc1.transpose(1, 2), offs=offs)
        act_out = triton_swiglu(fc1_out)
        fc2_out = torch._grouped_mm(act_out, self.weight_fc2.transpose(1, 2), offs=offs)
        out = fast_moe_unpermute_weighted(fc2_out, probs, inv_order, self.topk)
        return out.reshape(orig_shape), aux_loss
