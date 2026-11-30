# `fast_moe`: Single-Kernel Grouped-GEMM MoE & Batched 3D MuonHyperball for Puro-Megatron

Drop-in acceleration module for `thu-pacman/Puro-Megatron` (Line A of `puro-2b-efficiency`).

## Why this exists

Our S1 benchmark (`results/S1_THROUGHPUT_REPORT.md`) revealed that stock `Puro-Megatron` (`TEGroupedMLP` on Transformer Engine 2.12) runs **1.50×–1.82× slower** than Dense Puro-2B on H100 because:
1. `TEGroupedLinear` executes 20+ Python `for i in range(num_experts)` loops per forward/backward.
2. `MuonHyperball` runs Newton-Schulz sequentially over 16× more expert matrices (`896` vs `56` in 28 layers).

## What `fast_moe` does (enabled via `PURO_FAST_MOE=1` / `FAST_MOE=1`)

- **Zero-sync GPU routing** (`fast_moe/triton_ops.py:compute_routing_indices`): 8-bit CUB radix sort (`torch.sort(uint8)`) + fused Triton `_order_to_maps_kernel` + `torch.searchsorted` + `torch.diff`. Avoids `torch.bincount`, which triggers a hidden `cudaStreamSynchronize` on every layer; verified zero-sync under `torch.cuda.set_sync_debug_mode("error")`.
- **Zero-atomic Triton permute / weighted unpermute / SwiGLU** (`fast_moe/triton_ops.py`): Uses the exact bijection `(tok_ids, inv_order)` so both forward and backward passes perform pure gather / gather-reduce with zero atomic contention and exact FP32 reduction.
- **Single-kernel `torch._grouped_mm`** (`fast_moe/megatron_moe.py:FastGroupedExperts`): Stores expert weights as 3D tensors `(E, 2*F, H)` and `(E, H, F)` so `.transpose(1, 2)` is zero-copy col-major `B`. Invoked via `nn.Module.__call__` (and router forward pre-hooks) to stay 100% compatible with Megatron DDP `--overlap-param-gather` and `torch_dist` checkpointing.
- **Batched 3D `MuonHyperball`** (`patches/fast_moe_puro_megatron.patch` + `newton_schulz_batched_3d`): Replaces 16 looped 2D `addmm` Newton-Schulz calls with a single batched 3D `torch.bmm`/`torch.baddbmm` call and per-expert `(E, 1, 1)` Hyperball radius projection (mathematically identical to 16 independent 2D `MuonHyperball` expert matrices, 2.9×–6.3× faster).

## How to apply to upstream `Puro-Megatron`

```bash
cd /path/to/Puro-Megatron
git apply /path/to/puro-2b-efficiency/patches/fast_moe_puro_megatron.patch
export PYTHONPATH=/path/to/puro-2b-efficiency:$PYTHONPATH
export PURO_FAST_MOE=1
```

When `PURO_FAST_MOE=0` (or unset), upstream `Puro-Megatron` behavior is completely unchanged.
