"""Block Attention Residuals (Block AttnRes, Kimi 2026) for Puro-Megatron.

Replaces fixed unit-weight PreNorm residual accumulation with learned depth-wise
softmax attention over block-summarized hidden deltas.

Uses a zero-copy exact analytical autograd.Function so activation VRAM overhead is
< 50 MB across 28 layers (instead of ~27 GB from naive FP32 tensor stacking) and
step-time overhead is < 3% on H100 / RTX 5090.

Activated only when ``PURO_BLOCK_ATTNRES=1`` is set in the environment.
Works cleanly with PP=1/PP=2, MuonHyperball (1D query vectors auto-route to AdamW),
torch_dist checkpoints, and KV-cache inference with zero extra KV memory.
"""

from __future__ import annotations

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class _BlockAttnResAggFn(torch.autograd.Function):
    """Zero-copy exact analytical forward/backward for BlockAttnRes aggregation."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, eps: float, scale: float, *sources: torch.Tensor) -> torch.Tensor:
        M = len(sources)
        v0 = sources[0]
        dt = v0.dtype
        D = v0.shape[-1]
        lead_shape = v0.shape[:-1]
        w_dt = w.to(dt)

        logits = torch.empty((M, *lead_shape), device=v0.device, dtype=torch.float32)
        inv_rms = torch.empty_like(logits)

        inv_D = 1.0 / float(D)
        for m, v_m in enumerate(sources):
            # Exact FP32 L2 norm without allocating an FP32 copy of v_m
            norm_m = torch.linalg.vector_norm(v_m, dim=-1, dtype=torch.float32)
            r_m = torch.rsqrt((norm_m * norm_m) * inv_D + eps)
            dot_m = torch.matmul(v_m, w_dt).float()
            inv_rms[m] = r_m
            logits[m] = (r_m * dot_m) * scale

        alpha = F.softmax(logits, dim=0)  # [M, *lead_shape] FP32

        # Convex combination accumulated directly in activation dtype (no [M, S, B, D] copy)
        out = v0 * alpha[0].unsqueeze(-1).to(dt)
        for m in range(1, M):
            out.addcmul_(sources[m], alpha[m].unsqueeze(-1).to(dt))

        # Clone small 1D query vector [D] (2-4 KB) so DDP overlap_param_gather / optimizer
        # in-place updates on w never trigger autograd version-counter errors across microbatches.
        ctx.scale = scale
        ctx.save_for_backward(w.detach().clone(), alpha, inv_rms, logits, *sources)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        w, alpha, inv_rms, logits = saved[0], saved[1], saved[2], saved[3]
        sources = saved[4:]
        scale = ctx.scale
        M = len(sources)
        g = grad_out
        dt = g.dtype
        D = g.shape[-1]
        w_dt = w.to(dt)

        d_alpha = torch.empty_like(alpha)
        for m, v_m in enumerate(sources):
            d_alpha[m] = (g * v_m).sum(dim=-1, dtype=torch.float32)

        d_logit = alpha * (d_alpha - (alpha * d_alpha).sum(dim=0, keepdim=True))

        need_w = ctx.needs_input_grad[0]
        grad_w = torch.zeros(D, device=w.device, dtype=torch.float32) if need_w else None
        grad_sources: list[torch.Tensor | None] = []

        neg_inv_D = -1.0 / float(D)
        for m, v_m in enumerate(sources):
            dl_r = d_logit[m] * inv_rms[m]       # [*lead_shape] FP32 (unscaled, since scale is in logits[m])
            dl_rs_dt = (dl_r * scale).to(dt)     # scaled factor for w and grad_w
            if need_w:
                grad_w.add_(
                    torch.matmul(dl_rs_dt.reshape(1, -1), v_m.reshape(-1, D)).squeeze(0).float()
                )
            if ctx.needs_input_grad[3 + m]:
                coeff_v = (dl_r * inv_rms[m] * logits[m] * neg_inv_D).unsqueeze(-1).to(dt)
                dv_m = g * alpha[m].unsqueeze(-1).to(dt)
                dv_m.addcmul_(v_m, coeff_v)
                dv_m.addcmul_(dl_rs_dt.unsqueeze(-1), w_dt)
                grad_sources.append(dv_m)
            else:
                grad_sources.append(None)

        return (grad_w.to(w.dtype) if need_w else None, None, None, *grad_sources)


class BlockAttnRes(nn.Module):
    """Learned depth-wise Block Attention Residuals across local Transformer layers.

    Partitions ``num_layers`` local layers into ``num_blocks`` residual blocks
    (default 8 blocks for 28 layers -> block_size = 4). Before each layer ``l >= 1``
    (and once before ``final_layernorm``), computes:

        K = RMSNorm(V)                               # [M, S, B, D]
        alpha = softmax(einsum('d,msbd->msb', w, K), dim=0)
        h_in = sum_m alpha_m * V_m

    where ``V`` contains the completed block delta sums ``[b_0, b_1, ..., b_{n-1}]``
    plus the current intra-block partial delta sum ``partial``. Queries ``w`` are
    zero-initialized so training starts from exact uniform block aggregation with
    bounded O(1) variance across depth.
    """

    def __init__(self, hidden_size: int, num_layers: int, num_blocks: int = 8):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_blocks = max(2, min(num_blocks, num_layers))
        self.block_size = max(int(os.environ.get('PURO_ATTNRES_MIN_BLK', '4')), math.ceil(num_layers / self.num_blocks))
        # Queries for layers 1..L-1 (indices 0..L-2) plus final readout (index L-1):
        # 100% of parameters participate in every forward pass (zero unused params for DDP)!
        # 1D parameters -> automatically routed to AdamW by TensorParallelMuon!
        self.queries = nn.ParameterList(
            [nn.Parameter(torch.zeros(hidden_size)) for _ in range(num_layers)]
        )
        for p in self.queries:
            setattr(p, "is_embedding_or_output_parameter", False)

        # Scaled dot-product (1/sqrt(D)) keeps |w . RMSNorm(V)| = O(1) under MuonH's
        # large AdamW LR (5e-3), preventing the |w.K|~55 softmax collapse found in Sprint #6!
        self.use_sqrt_scale = os.environ.get("PURO_ATTNRES_SQRT_SCALE", "1") == "1"
        self.logit_scale = (hidden_size ** -0.5) if self.use_sqrt_scale else 1.0
        self.use_triton = os.environ.get("PURO_ATTNRES_TRITON", "1") == "1"

    def aggregate(self, sources: list[torch.Tensor], query_idx: int) -> torch.Tensor:
        if len(sources) == 1:
            return sources[0]
        # query_idx is 1..L -> map cleanly to 0..L-1
        w = self.queries[query_idx - 1]
        if (
            self.use_triton
            and sources[0].is_cuda
            and 2 <= len(sources) <= 9
            and self.hidden_size <= 4096
        ):
            from fast_moe.triton_attnres import _TritonBlockAttnResAggFn
            return _TritonBlockAttnResAggFn.apply(w, 1e-6, self.logit_scale, *sources)
        return _BlockAttnResAggFn.apply(w, 1e-6, self.logit_scale, *sources)

    def should_close_block(self, l_no: int) -> bool:
        return ((l_no + 1) % self.block_size == 0) and (l_no < self.num_layers - 1)


def is_block_attnres_enabled() -> bool:
    return os.environ.get("PURO_BLOCK_ATTNRES", "0") == "1"


def get_block_attnres_num_blocks() -> int:
    return int(os.environ.get("PURO_ATTNRES_BLOCKS", "8"))
