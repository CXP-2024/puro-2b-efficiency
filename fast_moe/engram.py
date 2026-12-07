"""Compact GPU-Resident Engram Conditional Memory (DeepSeek 2026 style) for Puro-Megatron.

Injects O(1) multi-head hashed 2-gram and 3-gram embedding tables gated by context
hidden states at early/mid Transformer layers (default: layers 2 and 14 on 28L).

Activated only when ``PURO_ENGRAM=1`` is set in the environment.
Supports both full-sequence training ([B, S]) and single-step KV-cache decode ([B, 1])
via lightweight 2-token rolling history on ``inference_context``.
"""

from __future__ import annotations

import os
import torch
import torch.nn as nn
import torch.nn.functional as F


# Large odd 64-bit primes for fast deterministic multiplicative XOR n-gram hashing
_P1 = (11400714819323198485 & 0x7FFFFFFFFFFFFFFF)
_P2 = (14029467366897019727 & 0x7FFFFFFFFFFFFFFF)
_P3 = (1609587929392839161 & 0x7FFFFFFFFFFFFFFF)
_P4 = (9650029242287828579 & 0x7FFFFFFFFFFFFFFF)
_P5 = (2870177450012600261 & 0x7FFFFFFFFFFFFFFF)


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class CompactEngramLayer(nn.Module):
    """Single-layer GPU-resident 4-head hashed 2-gram/3-gram conditional memory."""

    def __init__(
        self,
        hidden_size: int,
        table_size: int = 65536,
        head_dim: int = 64,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.table_size = table_size
        self.head_dim = head_dim
        self.num_heads = 4  # 2x 2-gram + 2x 3-gram
        self.mem_dim = self.num_heads * head_dim

        # Single flat embedding table [4 * table_size, head_dim] for fast coalesced gather
        self.table = nn.Embedding(self.num_heads * table_size, head_dim)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)
        # Mark embedding parameter so TensorParallelMuon routes it to AdamW
        setattr(self.table.weight, "is_embedding_or_output_parameter", True)

        # Compact projection W_K, W_V: mem_dim -> hidden_size
        self.proj_k = nn.Linear(self.mem_dim, hidden_size, bias=False)
        self.proj_v = nn.Linear(self.mem_dim, hidden_size, bias=False)
        nn.init.normal_(self.proj_k.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.proj_v.weight, mean=0.0, std=0.02)
        # Route small Engram projections to AdamW (keeps MuonH focused on core blocks)
        setattr(self.proj_k.weight, "is_embedding_or_output_parameter", True)
        setattr(self.proj_v.weight, "is_embedding_or_output_parameter", True)

        # Zero-initialized per-channel residual gate so step 0 is an exact identity!
        self.gamma = nn.Parameter(torch.zeros(hidden_size))
        self.to(dtype=dtype)

    def _compute_hash_indices(self, tok_m2: torch.Tensor, tok_m1: torch.Tensor, tok_0: torch.Tensor) -> torch.Tensor:
        """Compute 4 head indices [B, S, 4] in int64 with zero host sync."""
        M = self.table_size
        # 2-gram heads (head 0, 1)
        h0 = ((tok_0 * _P1) ^ (tok_m1 * _P2)) % M
        h1 = ((tok_0 * _P3) ^ (tok_m1 * _P4)) % M + M
        # 3-gram heads (head 2, 3)
        h2 = ((tok_0 * _P2) ^ (tok_m1 * _P3) ^ (tok_m2 * _P5)) % M + 2 * M
        h3 = ((tok_0 * _P4) ^ (tok_m1 * _P5) ^ (tok_m2 * _P1)) % M + 3 * M
        return torch.stack((h0, h1, h2, h3), dim=-1)

    def forward(self, hidden_states: torch.Tensor, tok_triples: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Apply context-gated Engram memory to hidden_states [S, B, H]."""
        tok_m2, tok_m1, tok_0 = tok_triples  # each [B, S] int64
        idx = self._compute_hash_indices(tok_m2, tok_m1, tok_0)  # [B, S, 4]
        emb = self.table(idx)  # [B, S, 4, head_dim]
        B, S = tok_0.shape
        mem = emb.reshape(B, S, self.mem_dim).transpose(0, 1).contiguous()  # [S, B, mem_dim]
        mem = mem.to(hidden_states.dtype)

        k = _rms_norm(self.proj_k(mem))
        q = _rms_norm(hidden_states)
        v = self.proj_v(mem)

        # Scalar context gate per token: sigmoid(<q, k> / sqrt(H))
        gate = torch.sigmoid((q.float() * k.float()).sum(dim=-1, keepdim=True) * (self.hidden_size ** -0.5))
        delta = (gate * v.float() * self.gamma.float()).to(hidden_states.dtype)
        return hidden_states + delta


class CompactEngramBank(nn.Module):
    """Holds CompactEngramLayer modules keyed by 0-based global layer index."""

    def __init__(
        self,
        hidden_size: int,
        layer_indices: list[int],
        table_size: int = 65536,
        head_dim: int = 64,
        dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__()
        self.layer_indices = sorted(set(layer_indices))
        self.layers = nn.ModuleDict(
            {
                str(idx): CompactEngramLayer(hidden_size, table_size=table_size, head_dim=head_dim, dtype=dtype)
                for idx in self.layer_indices
            }
        )

    @staticmethod
    def build_tok_triples(
        input_ids: torch.Tensor,
        inference_context=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build (tok[t-2], tok[t-1], tok[t]) of shape [B, S] int64.

        Handles both full-sequence training/prefill (S > 1) and single-token
        KV-cache decode (S == 1) by maintaining a 2-token history on inference_context.
        """
        ids = input_ids.to(torch.int64)
        B, S = ids.shape
        if inference_context is not None and S == 1:
            prev = getattr(inference_context, "_puro_engram_prev2", None)
            if prev is None or prev.shape[0] != B:
                prev = torch.zeros((B, 2), device=ids.device, dtype=torch.int64)
            tok_m2 = prev[:, 0:1]
            tok_m1 = prev[:, 1:2]
            tok_0 = ids
            inference_context._puro_engram_prev2 = torch.cat([prev[:, 1:2], ids], dim=1)
            return tok_m2, tok_m1, tok_0

        zeros1 = torch.zeros((B, 1), device=ids.device, dtype=torch.int64)
        zeros2 = torch.zeros((B, 2), device=ids.device, dtype=torch.int64)
        tok_0 = ids
        tok_m1 = torch.cat([zeros1, ids[:, :-1]], dim=1) if S > 1 else zeros1
        tok_m2 = torch.cat([zeros2, ids[:, :-2]], dim=1) if S > 2 else torch.zeros_like(ids)
        if inference_context is not None:
            if S >= 2:
                inference_context._puro_engram_prev2 = ids[:, -2:].clone()
            elif S == 1:
                inference_context._puro_engram_prev2 = torch.cat([zeros1, ids], dim=1)
        return tok_m2, tok_m1, tok_0

    def maybe_apply(
        self,
        global_layer_idx: int,
        hidden_states: torch.Tensor,
        tok_triples: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        key = str(global_layer_idx)
        if tok_triples is None or key not in self.layers:
            return hidden_states
        return self.layers[key](hidden_states, tok_triples)


def is_engram_enabled() -> bool:
    return os.environ.get("PURO_ENGRAM", "0") == "1"


def get_engram_config() -> tuple[list[int], int, int]:
    raw = os.environ.get("PURO_ENGRAM_LAYERS", "2,14")
    layers = [int(x.strip()) for x in raw.split(",") if x.strip()]
    table_size = int(os.environ.get("PURO_ENGRAM_TABLE_SIZE", "65536"))
    head_dim = int(os.environ.get("PURO_ENGRAM_HEAD_DIM", "64"))
    return layers, table_size, head_dim
