"""Megatron-Core drop-in integration for FastGroupedMoE (EP=1, TP=1) and
batched 3D Newton-Schulz for MuonHyperball.

Activated inside Puro-Megatron only when ``PURO_FAST_MOE=1`` is set in the
environment; when unset or 0, upstream Puro-Megatron behavior is unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_ops import (
    compute_routing_indices,
    fast_moe_permute,
    fast_moe_unpermute_weighted,
    triton_swiglu,
)


def newton_schulz_batched_3d(
    x: torch.Tensor,
    steps: int,
    coefficient_type: str = "quintic",
    eps: float = 1e-7,
) -> torch.Tensor:
    """Exact batched 3D equivalent of emerging_optimizers.muon_utils.newton_schulz.

    Args:
        x: Float32 tensor of shape ``(E, M, N)``.
        steps: Number of Newton-Schulz iterations (e.g. 5).
        coefficient_type: Coefficient set name (``"quintic"``, ``"polar_express"``, etc.).
        eps: Normalization epsilon.

    Returns:
        Float32 tensor of shape ``(E, M, N)`` orthogonalized per expert slice.
    """
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import (
        _COEFFICIENT_SETS,
        get_coefficient_iterator,
    )

    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor (E, M, N), got shape {tuple(x.shape)}")
    if x.dtype != torch.float32:
        raise ValueError(f"Expected float32 tensor, got {x.dtype}")

    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT

    X = F.normalize(x, p=2, dim=(-2, -1), eps=eps)

    if coefficient_type not in _COEFFICIENT_SETS:
        raise ValueError(f"Invalid coefficient type for batched 3D NS: {coefficient_type}")
    iter_mode = "cycle" if coefficient_type != "polar_express" else "repeat_last"
    coeff_iter = get_coefficient_iterator(steps, _COEFFICIENT_SETS[coefficient_type], mode=iter_mode)

    if torch.get_float32_matmul_precision() == "medium":
        X = X.to(torch.bfloat16)

    for a, b, c in coeff_iter:
        A = torch.bmm(X, X.mT)
        B = torch.baddbmm(A, A, A, alpha=c, beta=b)
        X = torch.baddbmm(X, B, X, alpha=1.0, beta=a)

    X = X.to(torch.float32)
    if transpose:
        X = X.mT
    return X


def build_fast_grouped_experts(num_local_experts: int, config):
    """Build a MegatronModule holding batched 3D expert weights for torch._grouped_mm."""
    from megatron.core.transformer.module import MegatronModule

    class FastGroupedExperts(MegatronModule):
        """Batched 3D expert weights in (E, out, in) layout for zero-copy torch._grouped_mm."""

        def __init__(self, num_experts: int, cfg):
            super().__init__(config=cfg)
            self.num_local_experts = num_experts
            self.hidden_size = cfg.hidden_size
            self.moe_ffn_hidden_size = (
                cfg.moe_ffn_hidden_size if cfg.moe_ffn_hidden_size is not None else cfg.ffn_hidden_size
            )
            assert cfg.gated_linear_unit, "FastGroupedExperts requires SwiGLU (--swiglu)."
            assert not cfg.add_bias_linear, "FastGroupedExperts requires --disable-bias-linear."

            device = torch.device("cpu") if cfg.use_cpu_initialization else torch.cuda.current_device()
            dtype = cfg.params_dtype

            # Stored in standard Megatron (E, out, in) layout so .transpose(1, 2) is zero-copy col-major B
            self.weight_fc1 = nn.Parameter(
                torch.empty(
                    (num_experts, 2 * self.moe_ffn_hidden_size, self.hidden_size),
                    device=device,
                    dtype=dtype,
                )
            )
            self.weight_fc2 = nn.Parameter(
                torch.empty(
                    (num_experts, self.hidden_size, self.moe_ffn_hidden_size),
                    device=device,
                    dtype=dtype,
                )
            )

            if cfg.perform_initialization:
                with torch.no_grad():
                    for e in range(num_experts):
                        cfg.init_method(self.weight_fc1[e])
                        cfg.output_layer_init_method(self.weight_fc2[e])

            # Attributes for Megatron DDP and batched 3D MuonHyperball
            for p in (self.weight_fc1, self.weight_fc2):
                setattr(p, "allreduce", True)
                setattr(p, "is_expert_batched_matrix", True)
                setattr(p, "expert_tp", False)
            setattr(self.weight_fc1, "is_swiglu_fc1_batched", True)

        def forward(self, x_perm: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
            fc1_out = torch._grouped_mm(x_perm, self.weight_fc1.transpose(1, 2), offs=offs)
            act_out = triton_swiglu(fc1_out)
            return torch._grouped_mm(act_out, self.weight_fc2.transpose(1, 2), offs=offs)

    return FastGroupedExperts(num_local_experts, config)


def fast_moe_layer_forward(moe_layer, hidden_states: torch.Tensor, padding_mask=None):
    """Zero-host-sync, zero-atomic GPU forward pass for EP=1, TP=1 MoELayer.

    Reuses ``moe_layer.router.weight`` directly so parameter names, optimizer routing
    (AdamW for router), and aux_loss logging stay fully compatible with Puro-Megatron.
    Invokes ``moe_layer.experts(...)`` via nn.Module.__call__ (and fires router pre-hooks)
    so Megatron DDP ``--overlap-param-gather`` finishes async parameter all-gathers before
    any parameter is read.
    """
    from megatron.core.transformer.moe.moe_utils import (
        MoEAuxLossAutoScaler,
        save_to_aux_losses_tracker,
    )

    cfg = moe_layer.config
    orig_shape = hidden_states.shape
    H = cfg.hidden_size
    E = cfg.num_moe_experts
    k = cfg.moe_router_topk

    x_2d = hidden_states.reshape(-1, H)
    T = x_2d.shape[0]

    # Fire router forward pre-hooks so DDP overlap-param-gather syncs router.weight before use
    for hook in moe_layer.router._forward_pre_hooks.values():
        hook(moe_layer.router, (x_2d,))

    # 1. Router gating (reusing moe_layer.router.weight; compute matmul in input dtype, softmax in FP32)
    router_w = moe_layer.router.weight
    logits = F.linear(x_2d, router_w.to(x_2d.dtype)).float()

    if cfg.moe_router_force_load_balancing:
        # Deterministic perfectly-balanced top-k assignment on GPU (for controlled throughput tests)
        scores_full = torch.softmax(logits, dim=-1)
        base = torch.arange(T, device=x_2d.device, dtype=torch.int64).unsqueeze(1)
        offsets = torch.arange(k, device=x_2d.device, dtype=torch.int64).unsqueeze(0)
        topk_idx = (base * k + offsets) % E
        topk_vals = torch.gather(logits, 1, topk_idx)
        probs = torch.softmax(topk_vals, dim=-1).to(x_2d.dtype)
    elif cfg.moe_router_pre_softmax:
        scores_full = torch.softmax(logits, dim=-1)
        probs_f, topk_idx = torch.topk(scores_full, k, dim=-1)
        probs = probs_f.to(x_2d.dtype)
    else:
        scores_full = torch.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(logits, k, dim=-1)
        probs = torch.softmax(topk_vals, dim=-1).to(x_2d.dtype)

    # 2. GPU-only routing indices (8-bit radix sort + bincount + cumsum, zero host sync)
    tok_ids, inv_order, counts, offs = compute_routing_indices(topk_idx, E)

    # 3. Switch/GShard load balancing aux loss (reusing counts, exact Megatron tracker + autoscaler)
    aux_coeff = cfg.moe_aux_loss_coeff
    if isinstance(aux_coeff, (list, tuple)):
        aux_coeff = aux_coeff[0] if aux_coeff else 0.0
    lb_type = cfg.moe_router_load_balancing_type
    if isinstance(lb_type, (list, tuple)):
        lb_type = lb_type[0] if lb_type else "none"

    if moe_layer.training and torch.is_grad_enabled() and aux_coeff and aux_coeff > 0.0 and lb_type != "none":
        f_i = counts.float() / (T * k)
        p_i = scores_full.mean(dim=0)
        aux_loss = (E * torch.sum(f_i * p_i)) * float(aux_coeff)

        num_layers = cfg.num_layers + (cfg.mtp_num_layers or 0)
        save_to_aux_losses_tracker(
            "load_balancing_loss",
            aux_loss / float(aux_coeff),
            moe_layer.layer_number,
            num_layers,
            reduce_group=None,
            reduce_group_has_dp=False,
        )
        if cfg.calculate_per_token_loss:
            probs = MoEAuxLossAutoScaler.apply(probs, aux_loss * T)
        else:
            probs = MoEAuxLossAutoScaler.apply(probs, aux_loss)

    # 4. Zero-atomic Triton permute -> experts.__call__ (triggers DDP pre-hook!) -> weighted unpermute
    x_perm = fast_moe_permute(x_2d, tok_ids, inv_order, k)
    fc2_out = moe_layer.experts(x_perm, offs)
    out = fast_moe_unpermute_weighted(fc2_out, probs, inv_order, k)

    return out.reshape(orig_shape), None
