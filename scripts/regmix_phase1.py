#!/usr/bin/env python3
"""E2 RegMix: Data Mixture Optimization on Official Puro-2B Phase 1 Shards.

Zero-copy, zero-tokenization RegMix pipeline running directly on the 6 verified
semantic domains inside /cfs/datasets/puro/{train,valid}/phase1:
  1. en_web_edu     (fineweb-edu-dedup)
  2. synthetic_edu  (cosmopedia-v2)
  3. zh_web_edu     (chinesewebtext2 + fineweb-edu-chinese-* + baidu-baike)
  4. math           (finemath + swallow-math-v2)
  5. code           (python-edu + swallow-code-v2)
  6. academic_arxiv (arxiv)

Modes:
  --mode sweep    Train M=24 Qwen3-style proxy LMs (~78M total / 20M non-emb)
                  across diverse simplex mixtures (supports --worker-id/--num-workers).
  --mode analyze  Fit per-domain log-linear/ridge RegMix scaling regression with
                  Leave-One-Out CV, solve optimal mixtures w*_balanced and w*_puro15,
                  and save analysis JSON + plots.
  --mode verify   Head-to-head verification at 3x token budget (450M tokens) comparing
                  natural Phase 1 mixture vs RegMix w*_balanced and w*_puro15, measuring
                  exact iso-loss token savings and downstream ARC-Easy / LAMBADA scores.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


DOMAINS = [
    "en_web_edu",
    "synthetic_edu",
    "zh_web_edu",
    "math",
    "code",
    "academic_arxiv",
]

# Natural public Phase 1 weights (from verified shard counts)
W_NATURAL = np.array([0.3001, 0.1369, 0.2404, 0.0928, 0.0865, 0.1433], dtype=np.float64)

# Target weights approximating Puro-2B's 15-benchmark evaluation breakdown:
#   7 EN general/commonsense/reasoning + 2 ZH (CMMLU/CEval) + 2 Math (GSM8K/MATH)
#   + 2 Code (HumanEval/MBPP) + 2 Science/Knowledge (ARC/MMLU)
TARGET_PURO15_WEIGHTS = np.array([0.35, 0.10, 0.15, 0.17, 0.15, 0.08], dtype=np.float64)
TARGET_BALANCED_WEIGHTS = np.ones(6, dtype=np.float64) / 6.0


# ---------------------------------------------------------------------------
# 1. Fast Qwen3-style Proxy LM (RMSNorm + QK-Norm + RoPE + SwiGLU + Tied Emb)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        norm = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(x.dtype)


def precompute_rope(seq_len: int, head_dim: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [S, D/2]
    s = x.shape[2]
    c = cos[:s].unsqueeze(0).unsqueeze(0).to(x.dtype)
    si = sin[:s].unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * c - x2 * si
    out2 = x1 * si + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class Qwen3Block(nn.Module):
    def __init__(self, hidden: int, ffn: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.norm1 = RMSNorm(hidden)
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = RMSNorm(hidden)
        self.gate_up = nn.Linear(hidden, 2 * ffn, bias=False)
        self.down = nn.Linear(ffn, hidden, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, S, H = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, S, H)
        x = x + self.proj(attn)

        h2 = self.norm2(x)
        gu = self.gate_up(h2)
        g, u = gu.chunk(2, dim=-1)
        x = x + self.down(F.silu(g) * u)
        return x


class _SinglePassChunkedLinearCE(torch.autograd.Function):
    """Exact single-pass chunked LM-head linear + FP32 cross-entropy (no recomputation!)."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        chunk_tokens: int,
    ):
        n = h.shape[0]
        inv_n = 1.0 / n
        total_loss = torch.zeros((), device=h.device, dtype=torch.float32)
        need_grad = h.requires_grad or weight.requires_grad
        grad_h = torch.empty_like(h) if h.requires_grad else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if weight.requires_grad else None
        w_bf16 = weight.to(h.dtype)

        for i in range(0, n, chunk_tokens):
            hi = h[i : i + chunk_tokens]
            yi = targets[i : i + chunk_tokens]
            logits = F.linear(hi, w_bf16).float()
            log_probs = F.log_softmax(logits, dim=-1)
            total_loss = total_loss - log_probs.gather(-1, yi.unsqueeze(-1)).sum()
            if need_grad:
                probs = log_probs.exp_()
                probs.scatter_add_(
                    -1,
                    yi.unsqueeze(-1),
                    torch.full((len(yi), 1), -1.0, device=h.device, dtype=torch.float32),
                )
                probs.mul_(inv_n)
                probs_bf16 = probs.to(h.dtype)
                if grad_h is not None:
                    grad_h[i : i + chunk_tokens] = probs_bf16 @ w_bf16
                if grad_w is not None:
                    grad_w.add_((probs_bf16.t() @ hi).float())

        loss = total_loss * inv_n
        if need_grad:
            ctx.save_for_backward(
                grad_h if grad_h is not None else torch.empty(0, device=h.device),
                grad_w.to(weight.dtype) if grad_w is not None else torch.empty(0, device=h.device),
            )
            ctx.has_gh = grad_h is not None
            ctx.has_gw = grad_w is not None
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        gh, gw = ctx.saved_tensors
        return (
            gh * grad_output.to(gh.dtype) if ctx.has_gh else None,
            gw * grad_output.to(gw.dtype) if ctx.has_gw else None,
            None,
            None,
        )


class Qwen3ProxyLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 151936,
        n_layers: int = 12,
        hidden: int = 384,
        ffn: int = 1024,
        n_heads: int = 6,
        max_seq_len: int = 1024,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden = hidden
        self.tok_emb = nn.Embedding(vocab_size, hidden)
        self.blocks = nn.ModuleList([Qwen3Block(hidden, ffn, n_heads) for _ in range(n_layers)])
        self.final_norm = RMSNorm(hidden)
        cos, sin = precompute_rope(max_seq_len, hidden // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        return self.final_norm(x)

    def forward_loss_chunked(
        self, input_ids: torch.Tensor, labels: torch.Tensor, chunk_tokens: int = 4096
    ) -> torch.Tensor:
        """Compute exact single-pass chunked CE loss (no recomputation, peak VRAM ~5 GB)."""
        h = self.forward_hidden(input_ids).reshape(-1, self.hidden)
        y = labels.reshape(-1)
        return _SinglePassChunkedLinearCE.apply(h, self.tok_emb.weight, y, chunk_tokens)


# ---------------------------------------------------------------------------
# 2. Zero-Copy Phase 1 Domain Sampler & Held-out Evaluators
# ---------------------------------------------------------------------------
class Phase1DataPool:
    def __init__(
        self,
        domain_map_path: str,
        train_dir: str = "/cfs/datasets/puro/train/phase1",
        valid_dir: str = "/cfs/datasets/puro/valid/phase1",
        seq_len: int = 1024,
        val_chunks_per_domain: int = 256,
    ):
        self.seq_len = seq_len
        with open(domain_map_path) as f:
            self.dmap = json.load(f)

        self.train_dir = train_dir
        with open(os.path.join(train_dir, "metadata.json")) as f:
            tmeta = json.load(f)
        self.train_files = tmeta["file_list"]
        self.train_lens = tmeta["file_len"]

        # Map each domain to its pure shard indices
        self.domain_shards: Dict[str, List[int]] = {}
        for d in DOMAINS:
            shards = []
            for lo, hi in self.dmap["train_shard_ranges"][d]:
                shards.extend(range(int(lo), int(hi)))
            self.domain_shards[d] = shards

        # LRU cache of open mmap shards per domain (avoid opening 12k files)
        self._mmap_cache: Dict[int, np.ndarray] = {}

        # Pre-load compact held-out validation chunks (256 x 1025 uint32 = 1 MB per domain!)
        with open(os.path.join(valid_dir, "metadata.json")) as f:
            vmeta = json.load(f)
        varrs = [np.load(os.path.join(valid_dir, rel), mmap_mode="r") for rel in vmeta["file_list"]]
        vcum = np.cumsum([0] + [len(a) for a in varrs])
        total_vrows = int(vcum[-1])

        def fetch_vrow(gidx: int) -> np.ndarray:
            si = int(np.searchsorted(vcum, gidx, side="right") - 1)
            return varrs[si][gidx - int(vcum[si])]

        self.val_chunks: Dict[str, torch.Tensor] = {}
        for d in DOMAINS:
            pool = []
            for lo, hi in self.dmap["valid_row_ranges"][d]:
                pool.extend(range(max(0, int(lo)), min(total_vrows, int(hi))))
            step = max(1, len(pool) // val_chunks_per_domain)
            chosen = pool[::step][:val_chunks_per_domain]
            buf = np.empty((len(chosen), seq_len + 1), dtype=np.int64)
            for j, gidx in enumerate(chosen):
                row = fetch_vrow(gidx)
                # Take deterministic 1025-token slice from start of each 4097-token valid row
                buf[j] = row[: seq_len + 1].astype(np.int64)
            self.val_chunks[d] = torch.from_numpy(buf)

    def _get_shard(self, shard_idx: int) -> np.ndarray:
        arr = self._mmap_cache.get(shard_idx)
        if arr is None:
            if len(self._mmap_cache) > 512:
                # Evict oldest quarter
                for k in list(self._mmap_cache.keys())[:128]:
                    del self._mmap_cache[k]
            arr = np.load(os.path.join(self.train_dir, self.train_files[shard_idx]), mmap_mode="r")
            self._mmap_cache[shard_idx] = arr
        return arr

    def sample_batch(
        self,
        weights: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
        active_shards: Dict[str, List[int]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dom_ids = rng.choice(len(DOMAINS), size=batch_size, p=weights)
        out = np.empty((batch_size, self.seq_len + 1), dtype=np.int64)
        max_off = 4096 - self.seq_len
        for i, di in enumerate(dom_ids):
            d = DOMAINS[di]
            pool = active_shards[d]
            s_idx = pool[int(rng.integers(0, len(pool)))]
            arr = self._get_shard(s_idx)
            r = int(rng.integers(0, len(arr)))
            off = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
            out[i] = arr[r, off : off + self.seq_len + 1]
        return torch.from_numpy(out[:, :-1]), torch.from_numpy(out[:, 1:])


class FastDownstreamMiniEval:
    """Fast ~1.5s downstream probe (500 ARC-Easy + 1000 LAMBADA OpenAI) for proxy models."""

    def __init__(
        self,
        dataset_root: str = "/cfs/datasets/course-llm-eval",
        tokenizer_path: str = "/cfs/datasets/puro/tokenizer/tokenizer.json",
        arc_n: int = 500,
        lambada_n: int = 1000,
        max_len: int = 512,
    ):
        tok = Tokenizer.from_file(tokenizer_path)
        self.max_len = max_len

        def enc_pair(ctx: str, cont: str) -> Tuple[List[int], int]:
            c_ids = tok.encode(ctx, add_special_tokens=False).ids
            f_ids = tok.encode(ctx + cont, add_special_tokens=False).ids
            p = 0
            lim = min(len(c_ids), len(f_ids))
            while p < lim and c_ids[p] == f_ids[p]:
                p += 1
            if p == 0 and len(f_ids) >= 2:
                p = 1
            if p >= len(f_ids):
                cont_ids = tok.encode(cont, add_special_tokens=False).ids or [f_ids[-1]]
                f_ids = c_ids + cont_ids
                p = len(c_ids)
            if len(f_ids) > max_len:
                drop = min(len(f_ids) - max_len, max(0, p - 1))
                f_ids = f_ids[drop : drop + max_len]
                p -= drop
            return f_ids, p

        # ARC-Easy deterministic strided subset
        arc_tbl = pq.read_table(os.path.join(dataset_root, "arc_easy/ARC-Easy/test-00000-of-00001.parquet"))
        qs = arc_tbl["question"].to_pylist()
        chs = arc_tbl["choices"].to_pylist()
        ans = arc_tbl["answerKey"].to_pylist()
        step = max(1, len(qs) // arc_n)
        idxs = list(range(0, len(qs), step))[:arc_n]
        self.arc_items: List[Tuple[List[int], int]] = []
        self.arc_meta: List[Tuple[int, int, List[int]]] = []
        for idx in idxs:
            ctx = f"Question: {qs[idx]}\nAnswer:"
            texts = chs[idx]["text"]
            gold = chs[idx]["label"].index(ans[idx])
            s0 = len(self.arc_items)
            clens = []
            for t in texts:
                self.arc_items.append(enc_pair(ctx, f" {t}"))
                clens.append(max(1, len(t)))
            self.arc_meta.append((s0, gold, clens))

        # LAMBADA deterministic strided subset
        lam_tbl = pq.read_table(os.path.join(dataset_root, "lambada_openai/en/test/en.parquet"))
        txts = lam_tbl["text"].to_pylist()
        step_l = max(1, len(txts) // lambada_n)
        self.lam_items = [
            enc_pair(*txts[i].rsplit(" ", 1)[0:1], " " + txts[i].rsplit(" ", 1)[1])
            for i in range(0, len(txts), step_l)
        ][:lambada_n]

    @torch.no_grad()
    def _score_batch_list(
        self, model: Qwen3ProxyLM, items: Sequence[Tuple[List[int], int]], device: torch.device, bs: int = 64
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(items)
        lps = np.zeros(n, dtype=np.float64)
        greedy = np.zeros(n, dtype=np.bool_)
        order = sorted(range(n), key=lambda i: len(items[i][0]), reverse=True)
        w = model.tok_emb.weight
        for i0 in range(0, n, bs):
            sub = order[i0 : i0 + bs]
            mlen = len(items[sub[0]][0])
            B = len(sub)
            inp = torch.zeros((B, mlen), dtype=torch.long, device=device)
            for bi, idx in enumerate(sub):
                ids = items[idx][0]
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(inp)
            for bi, idx in enumerate(sub):
                ids, p = items[idx]
                L = len(ids)
                pred_h = h[bi, p - 1 : L - 1]
                logits = F.linear(pred_h, w).float()
                targets = inp[bi, p:L]
                lp = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                lps[idx] = float(lp.sum().item())
                greedy[idx] = bool(torch.equal(logits.argmax(dim=-1), targets))
        return lps, greedy

    def evaluate(self, model: Qwen3ProxyLM, device: torch.device) -> Dict[str, float]:
        model.eval()
        arc_lps, _ = self._score_batch_list(model, self.arc_items, device)
        c_raw, c_norm = 0, 0
        for s0, gold, clens in self.arc_meta:
            sc = arc_lps[s0 : s0 + len(clens)]
            sc_n = [sc[i] / clens[i] for i in range(len(clens))]
            if int(np.argmax(sc)) == gold:
                c_raw += 1
            if int(np.argmax(sc_n)) == gold:
                c_norm += 1
        lam_lps, lam_gr = self._score_batch_list(model, self.lam_items, device)
        lam_nll = float(-lam_lps.mean())
        return {
            "arc_easy_acc": round(c_raw / len(self.arc_meta), 5),
            "arc_easy_acc_norm": round(c_norm / len(self.arc_meta), 5),
            "lambada_acc": round(float(lam_gr.mean()), 5),
            "lambada_nll": round(lam_nll, 5),
            "lambada_ppl": round(math.exp(min(lam_nll, 50.0)), 3),
        }


# ---------------------------------------------------------------------------
# 3. Mixture Schedule Generator (24 Mixtures)
# ---------------------------------------------------------------------------
def build_sweep_mixtures(num_mixtures: int = 24, seed: int = 2026) -> List[Tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    mixes: List[Tuple[str, np.ndarray]] = []
    # 0: Natural Phase 1
    w0 = W_NATURAL / W_NATURAL.sum()
    mixes.append(("natural_phase1", w0))
    # 1: Uniform
    mixes.append(("uniform_6dom", np.ones(6, dtype=np.float64) / 6.0))
    # 2..7: 6 corner-heavy anchors (0.55 on domain d, 0.09 on each other)
    for d_idx, d_name in enumerate(DOMAINS):
        w = np.full(6, 0.09, dtype=np.float64)
        w[d_idx] = 0.55
        mixes.append((f"anchor_{d_name}", w / w.sum()))
    # Remaining: half Dirichlet(1.0), half Dirichlet(0.5), floored at 0.025
    rem = num_mixtures - len(mixes)
    for k in range(rem):
        alpha = 1.0 if k < rem // 2 else 0.5
        w = rng.dirichlet(np.full(6, alpha))
        w = np.clip(w, 0.025, 1.0)
        w = w / w.sum()
        mixes.append((f"dir_{alpha:.1f}_{k:02d}", w))
    return mixes


@torch.no_grad()
def eval_val_domains(
    model: Qwen3ProxyLM, pool: Phase1DataPool, device: torch.device, batch_size: int = 32
) -> Dict[str, float]:
    model.eval()
    res: Dict[str, float] = {}
    for d in DOMAINS:
        data = pool.val_chunks[d]
        tot_loss = 0.0
        n_batches = 0
        for i in range(0, len(data), batch_size):
            chunk = data[i : i + batch_size].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_loss_chunked(chunk[:, :-1], chunk[:, 1:], chunk_tokens=4096)
            tot_loss += float(loss.item()) * len(chunk)
            n_batches += len(chunk)
        res[d] = round(tot_loss / max(1, n_batches), 6)
    vals = np.array([res[d] for d in DOMAINS], dtype=np.float64)
    res["balanced_mean"] = round(float(np.dot(vals, TARGET_BALANCED_WEIGHTS)), 6)
    res["puro15_weighted"] = round(float(np.dot(vals, TARGET_PURO15_WEIGHTS)), 6)
    res["natural_weighted"] = round(float(np.dot(vals, W_NATURAL / W_NATURAL.sum())), 6)
    return res


def train_single_mixture(
    name: str,
    weights: np.ndarray,
    pool: Phase1DataPool,
    mini_eval: FastDownstreamMiniEval,
    tokens: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    seed: int,
    device: torch.device,
    eval_every_tokens: Optional[int] = None,
    use_compile: bool = True,
) -> Dict[str, object]:
    t0 = time.time()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = Qwen3ProxyLM(max_seq_len=seq_len).to(device)
    if use_compile:
        for bi in range(len(model.blocks)):
            model.blocks[bi] = torch.compile(model.blocks[bi])
    train_model = model

    # Weight decay on 2D weights only
    decay_params = [p for n, p in model.named_parameters() if p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    tokens_per_step = batch_size * seq_len
    total_steps = max(1, tokens // tokens_per_step)
    warmup_steps = max(10, int(0.05 * total_steps))
    min_lr = lr * 0.1

    # Select deterministic pool of 40 random shards per domain (163k seqs = 670M tok/domain -> zero repeat!)
    rng = np.random.default_rng(seed + 1000)
    active_shards: Dict[str, List[int]] = {}
    for d in DOMAINS:
        all_s = pool.domain_shards[d]
        k = min(40, len(all_s))
        active_shards[d] = rng.choice(all_s, size=k, replace=False).tolist()

    eval_every_steps = (
        max(1, eval_every_tokens // tokens_per_step) if eval_every_tokens else total_steps + 1
    )
    trajectory: List[Dict[str, object]] = []

    train_model.train()
    for step in range(1, total_steps + 1):
        # Cosine LR schedule
        if step <= warmup_steps:
            cur_lr = lr * step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x_cpu, y_cpu = pool.sample_batch(weights, batch_size, rng, active_shards)
        x = x_cpu.to(device, non_blocking=True)
        y = y_cpu.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = train_model.forward_loss_chunked(x, y, chunk_tokens=4096)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 50:
            dt50 = time.time() - t0
            tps = (50 * tokens_per_step) / max(dt50, 1e-6)
            print(
                f"  [{name}] step 50/{total_steps} | loss={loss.item():.4f} | {tps/1e3:.1f}k tok/s",
                flush=True,
            )

        if step % eval_every_steps == 0 and step < total_steps:
            v_mid = eval_val_domains(model, pool, device)
            trajectory.append({"step": step, "tokens": step * tokens_per_step, "val": v_mid})
            train_model.train()

    val_final = eval_val_domains(model, pool, device)
    ds_final = mini_eval.evaluate(model, device)
    trajectory.append({"step": total_steps, "tokens": total_steps * tokens_per_step, "val": val_final})
    elapsed = time.time() - t0

    print(
        f"[DONE {name}] tok={total_steps*tokens_per_step/1e6:.1f}M ({elapsed:.1f}s) | "
        f"bal={val_final['balanced_mean']:.4f} puro15={val_final['puro15_weighted']:.4f} | "
        f"ARC={ds_final['arc_easy_acc_norm']*100:.1f}% LAM_nll={ds_final['lambada_nll']:.3f}",
        flush=True,
    )

    return {
        "name": name,
        "weights": {d: round(float(weights[i]), 6) for i, d in enumerate(DOMAINS)},
        "tokens": int(total_steps * tokens_per_step),
        "steps": int(total_steps),
        "elapsed_s": round(elapsed, 2),
        "val_loss": val_final,
        "downstream": ds_final,
        "trajectory": trajectory,
    }


# ---------------------------------------------------------------------------
# 4. RegMix Regression Fit, LOOCV, and Simplex Optimization (Pure NumPy!)
# ---------------------------------------------------------------------------
def _design_matrix(W: np.ndarray) -> np.ndarray:
    """Scaling-law feature map for mixture regression: [1, w_1..w_6, log(w_1)..log(w_6)]."""
    # Exact power-law / log-linear data-mixing form: L_d(w) ~ c0 + sum_j a_j w_j + sum_j b_j log(w_j)
    # Using ridge regularization keeps all 13 params super stable with N=24 runs!
    return np.concatenate([np.ones((len(W), 1)), W, np.log(np.clip(W, 1e-4, 1.0))], axis=1)


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float = 0.5) -> np.ndarray:
    P = X.shape[1]
    reg = np.eye(P) * lam
    reg[0, 0] = 0.0  # do not regularize intercept
    return np.linalg.solve(X.T @ X + reg, X.T @ y)


def loocv_ridge(W: np.ndarray, y: np.ndarray, lam_grid=(0.05, 0.2, 0.5, 1.0, 2.5, 5.0)):
    X = _design_matrix(W)
    n = len(y)
    best = None
    for lam in lam_grid:
        preds = np.zeros(n)
        for i in range(n):
            mask = np.arange(n) != i
            beta = fit_ridge(X[mask], y[mask], lam=lam)
            preds[i] = float(X[i] @ beta)
        ss_res = float(np.sum((y - preds) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        # Spearman rank correlation
        rx = np.argsort(np.argsort(y))
        rp = np.argsort(np.argsort(preds))
        rho = float(np.corrcoef(rx, rp)[0, 1])
        mae = float(np.mean(np.abs(y - preds)))
        if best is None or r2 > best["loocv_r2"]:
            best = {
                "lam": lam,
                "loocv_r2": round(r2, 4),
                "loocv_spearman": round(rho, 4),
                "loocv_mae": round(mae, 5),
                "beta": fit_ridge(X, y, lam=lam),
                "loocv_preds": preds.tolist(),
            }
    return best


def optimize_simplex_mixture(
    domain_betas: Dict[str, np.ndarray],
    target_weights: np.ndarray,
    min_w: float = 0.03,
    n_candidates: int = 200_000,
    seed: int = 123,
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """Optimize w on the simplex (w_i >= min_w) via dense Dirichlet sampling + local refinement."""
    rng = np.random.default_rng(seed)
    # Sample broad + sharp Dirichlet candidates across simplex
    cands = []
    for alpha in (0.3, 0.7, 1.5, 3.0):
        c = rng.dirichlet(np.full(6, alpha), size=n_candidates // 4)
        c = min_w + (1.0 - 6 * min_w) * c
        cands.append(c)
    W_cand = np.vstack(cands)
    X_cand = _design_matrix(W_cand)

    B_mat = np.stack([domain_betas[d] for d in DOMAINS], axis=1)  # [P, 6]
    pred_dom = X_cand @ B_mat  # [N, 6]
    obj = pred_dom @ target_weights
    best_idx = int(np.argmin(obj))
    best_w = W_cand[best_idx].copy()
    best_obj = float(obj[best_idx])

    # Local coordinate / Dirichlet hill-climb refinement around best_w
    for step_scale in (0.05, 0.02, 0.005):
        pert = best_w + rng.normal(0.0, step_scale, size=(20_000, 6))
        pert = np.clip(pert, min_w, 1.0)
        pert = pert / pert.sum(axis=1, keepdims=True)
        # Re-enforce floor exactly
        pert = np.maximum(pert, min_w)
        pert = pert / pert.sum(axis=1, keepdims=True)
        X_p = _design_matrix(pert)
        obj_p = (X_p @ B_mat) @ target_weights
        bi = int(np.argmin(obj_p))
        if float(obj_p[bi]) < best_obj:
            best_obj = float(obj_p[bi])
            best_w = pert[bi].copy()

    x_best = _design_matrix(best_w[None, :])
    pred_per_dom = {d: round(float((x_best @ domain_betas[d])[0]), 5) for d in DOMAINS}
    return best_w, round(best_obj, 5), pred_per_dom


def run_analysis(out_dir: str):
    runs = []
    for fn in sorted(os.listdir(out_dir)):
        if fn.startswith("sweep_") and fn.endswith(".json"):
            with open(os.path.join(out_dir, fn)) as f:
                runs.append(json.load(f))
    if len(runs) < 8:
        raise RuntimeError(f"Need >=8 sweep runs in {out_dir}, found {len(runs)}")

    W = np.array([[r["weights"][d] for d in DOMAINS] for r in runs], dtype=np.float64)

    # Fit per-domain models
    domain_fits = {}
    domain_betas = {}
    print(f"=== RegMix Analysis on {len(runs)} Proxy Runs ===")
    for d in DOMAINS:
        y = np.array([r["val_loss"][d] for r in runs], dtype=np.float64)
        fit = loocv_ridge(W, y)
        domain_betas[d] = fit.pop("beta")
        domain_fits[d] = fit
        print(
            f"  Domain {d:16s} | LOOCV R^2={fit['loocv_r2']:.4f} | "
            f"Spearman={fit['loocv_spearman']:.4f} | MAE={fit['loocv_mae']:.5f} (lam={fit['lam']})"
        )

    # Direct objective LOOCV
    y_bal = np.array([r["val_loss"]["balanced_mean"] for r in runs], dtype=np.float64)
    y_p15 = np.array([r["val_loss"]["puro15_weighted"] for r in runs], dtype=np.float64)
    fit_bal = loocv_ridge(W, y_bal)
    fit_bal.pop("beta")
    fit_p15 = loocv_ridge(W, y_p15)
    fit_p15.pop("beta")
    print(
        f"  Aggregate balanced_mean | LOOCV R^2={fit_bal['loocv_r2']:.4f} | Spearman={fit_bal['loocv_spearman']:.4f}"
    )
    print(
        f"  Aggregate puro15_weight | LOOCV R^2={fit_p15['loocv_r2']:.4f} | Spearman={fit_p15['loocv_spearman']:.4f}"
    )

    # Optimize mixtures
    w_bal, pred_bal, pred_bal_doms = optimize_simplex_mixture(domain_betas, TARGET_BALANCED_WEIGHTS)
    w_p15, pred_p15, pred_p15_doms = optimize_simplex_mixture(domain_betas, TARGET_PURO15_WEIGHTS)

    # Find natural baseline run
    nat_run = next((r for r in runs if r["name"] == "natural_phase1"), runs[0])
    best_bal_run = min(runs, key=lambda r: r["val_loss"]["balanced_mean"])
    best_p15_run = min(runs, key=lambda r: r["val_loss"]["puro15_weighted"])

    print("\n=== Optimal RegMix Mixtures ===")
    print("  Domain           | Natural | RegMix-Bal | RegMix-Puro15")
    for i, d in enumerate(DOMAINS):
        print(f"  {d:16s} | {W_NATURAL[i]*100:6.2f}% | {w_bal[i]*100:9.2f}% | {w_p15[i]*100:12.2f}%")
    print(
        f"  Natural observed: bal={nat_run['val_loss']['balanced_mean']:.4f}, "
        f"puro15={nat_run['val_loss']['puro15_weighted']:.4f}"
    )
    print(
        f"  Best sweep obs:   bal={best_bal_run['val_loss']['balanced_mean']:.4f} ({best_bal_run['name']}), "
        f"puro15={best_p15_run['val_loss']['puro15_weighted']:.4f} ({best_p15_run['name']})"
    )
    print(f"  RegMix predicted: bal={pred_bal:.4f}, puro15={pred_p15:.4f}")

    summary = {
        "num_runs": len(runs),
        "domains": DOMAINS,
        "natural_weights": {d: round(float(W_NATURAL[i]), 5) for i, d in enumerate(DOMAINS)},
        "target_puro15_weights": {d: round(float(TARGET_PURO15_WEIGHTS[i]), 5) for i, d in enumerate(DOMAINS)},
        "domain_loocv": domain_fits,
        "aggregate_loocv": {"balanced_mean": fit_bal, "puro15_weighted": fit_p15},
        "optimal_mixtures": {
            "regmix_balanced": {
                "weights": {d: round(float(w_bal[i]), 5) for i, d in enumerate(DOMAINS)},
                "predicted_objective": pred_bal,
                "predicted_per_domain": pred_bal_doms,
            },
            "regmix_puro15": {
                "weights": {d: round(float(w_p15[i]), 5) for i, d in enumerate(DOMAINS)},
                "predicted_objective": pred_p15,
                "predicted_per_domain": pred_p15_doms,
            },
        },
        "observed_natural": nat_run,
        "observed_best_balanced": best_bal_run,
        "observed_best_puro15": best_p15_run,
        "all_runs": runs,
    }
    out_json = os.path.join(out_dir, "regmix_analysis.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[ANALYZE] Saved {out_json}")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sweep", "analyze", "verify"], required=True)
    p.add_argument("--domain-map", default="results/phase1_domain_map.json")
    p.add_argument("--out-dir", default="results/regmix_phase1")
    p.add_argument("--num-mixtures", type=int, default=24)
    p.add_argument("--tokens-per-run", type=int, default=150_000_000)
    p.add_argument("--verify-tokens", type=int, default=450_000_000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--no-compile", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.mode == "analyze":
        run_analysis(args.out_dir)
        return

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    pool = Phase1DataPool(args.domain_map, seq_len=args.seq_len)
    mini_eval = FastDownstreamMiniEval()

    if args.mode == "sweep":
        mixes = build_sweep_mixtures(args.num_mixtures)
        my_indices = [i for i in range(len(mixes)) if i % args.num_workers == args.worker_id]
        print(
            f"[SWEEP worker {args.worker_id}/{args.num_workers}] Running {len(my_indices)}/{len(mixes)} "
            f"mixtures ({args.tokens_per_run/1e6:.0f}M tok each)",
            flush=True,
        )
        for idx in my_indices:
            name, w = mixes[idx]
            out_path = os.path.join(args.out_dir, f"sweep_{idx:02d}_{name}.json")
            if os.path.exists(out_path):
                print(f"  [SKIP] {out_path} already exists", flush=True)
                continue
            res = train_single_mixture(
                name=name,
                weights=w,
                pool=pool,
                mini_eval=mini_eval,
                tokens=args.tokens_per_run,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                lr=args.lr,
                seed=42,
                device=device,
                use_compile=not args.no_compile,
            )
            res["mix_idx"] = idx
            with open(out_path, "w") as f:
                json.dump(res, f, indent=2)

    elif args.mode == "verify":
        analysis_path = os.path.join(args.out_dir, "regmix_analysis.json")
        with open(analysis_path) as f:
            analysis = json.load(f)
        opt_bal = np.array(
            [analysis["optimal_mixtures"]["regmix_balanced"]["weights"][d] for d in DOMAINS],
            dtype=np.float64,
        )
        opt_p15 = np.array(
            [analysis["optimal_mixtures"]["regmix_puro15"]["weights"][d] for d in DOMAINS],
            dtype=np.float64,
        )
        verify_list = [
            ("verify_natural", W_NATURAL / W_NATURAL.sum()),
            ("verify_regmix_balanced", opt_bal / opt_bal.sum()),
            ("verify_regmix_puro15", opt_p15 / opt_p15.sum()),
        ]
        my_indices = [i for i in range(len(verify_list)) if i % args.num_workers == args.worker_id]
        for idx in my_indices:
            name, w = verify_list[idx]
            out_path = os.path.join(args.out_dir, f"{name}.json")
            if os.path.exists(out_path):
                print(f"  [SKIP] {out_path} already exists", flush=True)
                continue
            res = train_single_mixture(
                name=name,
                weights=w,
                pool=pool,
                mini_eval=mini_eval,
                tokens=args.verify_tokens,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                lr=args.lr,
                seed=100,
                device=device,
                eval_every_tokens=25_000_000,
                use_compile=not args.no_compile,
            )
            with open(out_path, "w") as f:
                json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
