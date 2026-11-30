"""Fast single-kernel MoE primitives (Triton zero-atomic permute/unpermute + torch._grouped_mm)."""

from .megatron_moe import (
    build_fast_grouped_experts,
    fast_moe_layer_forward,
    newton_schulz_batched_3d,
)
from .triton_ops import (
    FastGroupedMoEBlock,
    fast_moe_permute,
    fast_moe_unpermute_weighted,
    triton_swiglu,
)

__all__ = [
    "FastGroupedMoEBlock",
    "build_fast_grouped_experts",
    "fast_moe_layer_forward",
    "fast_moe_permute",
    "fast_moe_unpermute_weighted",
    "newton_schulz_batched_3d",
    "triton_swiglu",
]
