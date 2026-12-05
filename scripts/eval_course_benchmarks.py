#!/usr/bin/env python3
"""Fast Megatron-native downstream evaluator for course benchmarks + per-domain val loss.

Evaluates any Puro-Megatron torch_dist checkpoint (Dense or PURO_FAST_MOE=1 MoE) on:
  1. ARC-Easy (test, 2,376 rows): acc & acc_norm (lm-eval standard prompt)
  2. HellaSwag (validation, 10,042 rows): acc & acc_norm (lm-eval standard preprocess)
  3. LAMBADA OpenAI (test, 5,153 rows): exact multi-token word acc & word ppl
  4. Optional NPY validation loss (overall & per-domain on /cfs/datasets/puro/valid/phase1)

Uses Megatron packed `thd` FlashAttention bins of shape (B, seq_len) with exact
per-example position_ids and cu_seqlens — zero cross-example leakage, zero wasted
padding compute, and identical tensor shapes to training.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from functools import partial
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

# Ensure Puro-Megatron & project root are on sys.path
for _p in [
    os.environ.get("PURO_PROJECT_ROOT", os.path.expanduser("~/projects/puro")),
    os.environ.get("PURO_MEGATRON_ROOT", os.path.expanduser("~/projects/puro/Puro-Megatron")),
]:
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

from gpt_builders import gpt_builder
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.training import get_args, get_model, print_rank_0
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from model_provider import model_provider


def add_eval_args(parser):
    group = parser.add_argument_group(title="course_benchmark_eval")
    group.add_argument("--eval-output-json", type=str, default=None)
    group.add_argument("--eval-label", type=str, default="model")
    group.add_argument(
        "--eval-tasks",
        type=str,
        default="arc_easy,hellaswag,lambada_openai",
        help="Comma-separated subset of arc_easy,hellaswag,lambada_openai",
    )
    group.add_argument(
        "--eval-dataset-root",
        type=str,
        default="/cfs/datasets/course-llm-eval",
    )
    group.add_argument(
        "--eval-extra-root",
        type=str,
        default=os.path.expanduser("~/projects/puro/eval_data"),
        help="Dir containing arc_challenge/piqa/winogrande/mmlu/ceval JSONL files",
    )
    group.add_argument(
        "--eval-soup-steps",
        type=str,
        default=None,
        help="Optional comma-separated checkpoint steps to weight-average in memory (Puro-2B soup)",
    )
    group.add_argument(
        "--eval-soup-freeze-router",
        action="store_true",
        default=False,
        help="When souping MoE checkpoints, keep router weights & expert_bias from the final step instead of averaging them",
    )
    group.add_argument(
        "--eval-tokenizer-path",
        type=str,
        default="/cfs/datasets/puro/tokenizer/tokenizer.json",
    )
    group.add_argument(
        "--eval-pack-rows",
        type=int,
        default=4,
        help="Number of seq_len rows packed per forward pass (total tokens = rows * seq_len)",
    )
    group.add_argument(
        "--eval-self-test",
        action="store_true",
        default=False,
        help="Verify packed thd logprobs match single-sequence forward pass before eval",
    )
    group.add_argument(
        "--eval-valid-npy",
        type=str,
        default=None,
        help="Optional path to valid NPY dir (e.g. /cfs/datasets/puro/valid/phase1) for per-domain loss",
    )
    group.add_argument(
        "--eval-valid-phase2",
        type=str,
        default=None,
        help="Optional path to Phase 2 valid NPY dir (e.g. /cfs/datasets/puro/valid/phase2)",
    )
    group.add_argument(
        "--eval-domain-map",
        type=str,
        default=None,
        help="Optional JSON mapping domain names to valid shard/row ranges",
    )
    group.add_argument(
        "--eval-valid-max-per-domain",
        type=int,
        default=256,
        help="Max 4096-token samples per domain for per-domain valid loss",
    )
    return parser


def preprocess_hellaswag(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def encode_pair(
    tok: Tokenizer,
    context: str,
    continuation: str,
    max_seq_len: int,
) -> Tuple[List[int], int]:
    """Encode (context, continuation) cleanly respecting BPE boundaries.

    Returns (full_ids, cont_start_idx) where full_ids[cont_start_idx:] are the
    continuation tokens to score. Truncates from the left if len > max_seq_len.
    """
    ctx_ids = tok.encode(context, add_special_tokens=False).ids
    full_ids = tok.encode(context + continuation, add_special_tokens=False).ids

    # Longest common prefix between ctx_ids and full_ids
    p = 0
    lim = min(len(ctx_ids), len(full_ids))
    while p < lim and ctx_ids[p] == full_ids[p]:
        p += 1

    # Ensure at least 1 context token and at least 1 continuation token
    if p == 0 and len(full_ids) >= 2:
        p = 1
    if p >= len(full_ids):
        # Rare fallback: encode continuation separately
        cont_ids = tok.encode(continuation, add_special_tokens=False).ids
        if not cont_ids:
            cont_ids = [full_ids[-1]]
        full_ids = ctx_ids + cont_ids
        p = len(ctx_ids)

    if len(full_ids) > max_seq_len:
        drop = len(full_ids) - max_seq_len
        # Keep at least 1 context token before continuation
        drop = min(drop, max(0, p - 1))
        full_ids = full_ids[drop:]
        p -= drop
        if len(full_ids) > max_seq_len:
            full_ids = full_ids[:max_seq_len]

    return full_ids, p


@torch.no_grad()
def score_sequences_packed(
    model: torch.nn.Module,
    items: Sequence[Tuple[List[int], int]],
    seq_len: int,
    eos_id: int,
    pack_rows: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (sum_logprob, is_greedy_exact) for each (full_ids, cont_start) item.

    Packs variable-length sequences into (B, seq_len) bins with exact per-sequence
    position_ids and cu_seqlens (FlashAttention varlen 'thd'), matching Megatron's
    training tensor layout while strictly isolating every sequence.
    """
    n = len(items)
    sum_logprobs = np.zeros(n, dtype=np.float64)
    is_greedy = np.zeros(n, dtype=np.bool_)

    device = torch.cuda.current_device()

    # Bin-pack items into rows of length seq_len
    # Sort indices by length descending for tighter packing (still deterministic)
    order = sorted(range(n), key=lambda idx: len(items[idx][0]), reverse=True)

    # First-fit packing into seq_len rows
    rows_tokens: List[List[int]] = []
    rows_pos: List[List[int]] = []
    rows_seg_lens: List[List[int]] = []
    # For each placed item: (row_idx, offset_in_row, item_idx, full_len, cont_start)
    rows_meta: List[List[Tuple[int, int, int, int]]] = []

    cur_tok: List[int] = []
    cur_pos: List[int] = []
    cur_segs: List[int] = []
    cur_meta: List[Tuple[int, int, int, int]] = []

    def flush_row():
        nonlocal cur_tok, cur_pos, cur_segs, cur_meta
        if not cur_tok:
            return
        rem = seq_len - len(cur_tok)
        if rem > 0:
            cur_tok.extend([eos_id] * rem)
            cur_pos.extend(range(rem))
            cur_segs.append(rem)
        rows_tokens.append(cur_tok)
        rows_pos.append(cur_pos)
        rows_seg_lens.append(cur_segs)
        rows_meta.append(cur_meta)
        cur_tok, cur_pos, cur_segs, cur_meta = [], [], [], []

    for idx in order:
        ids, cont_start = items[idx]
        L = len(ids)
        if L > seq_len:
            raise ValueError(f"Sequence len {L} > seq_len {seq_len}")
        if len(cur_tok) + L > seq_len:
            flush_row()
        off = len(cur_tok)
        cur_tok.extend(ids)
        cur_pos.extend(range(L))
        cur_segs.append(L)
        cur_meta.append((off, idx, L, cont_start))
    flush_row()

    num_rows = len(rows_tokens)
    for r0 in range(0, num_rows, pack_rows):
        r1 = min(r0 + pack_rows, num_rows)
        B = r1 - r0

        tok_t = torch.tensor(rows_tokens[r0:r1], dtype=torch.long, device=device)
        pos_t = torch.tensor(rows_pos[r0:r1], dtype=torch.long, device=device)

        cu_list = [0]
        max_seg = 1
        for r in range(r0, r1):
            for seg_l in rows_seg_lens[r]:
                cu_list.append(cu_list[-1] + seg_l)
                if seg_l > max_seg:
                    max_seg = seg_l

        cu_t = torch.tensor(cu_list, dtype=torch.int32, device=device)
        packed = PackedSeqParams(
            cu_seqlens_q=cu_t,
            cu_seqlens_kv=cu_t,
            max_seqlen_q=max_seg,
            max_seqlen_kv=max_seg,
            qkv_format="thd",
        )

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(
                input_ids=tok_t,
                position_ids=pos_t,
                attention_mask=None,
                packed_seq_params=packed,
            )

        # GPTModel.forward returns [B, S, V] when labels is None
        if logits.dim() == 3 and logits.shape[0] != B and logits.shape[1] == B:
            logits = logits.transpose(0, 1).contiguous()
        elif logits.dim() == 3 and logits.shape[0] == 1 and logits.shape[1] == B * seq_len:
            logits = logits.view(B, seq_len, -1)
        elif logits.dim() == 2 and logits.shape[0] == B * seq_len:
            logits = logits.view(B, seq_len, -1)

        # Score only continuation positions (in FP32 for exactness)
        for bi, r in enumerate(range(r0, r1)):
            row_logits = logits[bi]  # [seq_len, V]
            row_ids = tok_t[bi]  # [seq_len]
            for off, item_idx, L, cont_start in rows_meta[r]:
                # Tokens at [off + cont_start .. off + L - 1] predicted from logits [off + cont_start - 1 .. off + L - 2]
                pred_logits = row_logits[off + cont_start - 1 : off + L - 1].float()
                target_ids = row_ids[off + cont_start : off + L]
                log_probs = F.log_softmax(pred_logits, dim=-1)
                tok_lps = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                sum_logprobs[item_idx] = float(tok_lps.sum().item())
                greedy_ids = pred_logits.argmax(dim=-1)
                is_greedy[item_idx] = bool(torch.equal(greedy_ids, target_ids))

    return sum_logprobs, is_greedy


@torch.no_grad()
def self_test_packing(model: torch.nn.Module, tok: Tokenizer, seq_len: int, eos_id: int):
    samples = [
        ("Question: What is the capital of France?\nAnswer:", " Paris"),
        ("A man is sitting on a roof. He", " starts pulling up roofing on a roof."),
        ("The quick brown fox jumps over the lazy", " dog"),
    ]
    items = [encode_pair(tok, c, t, seq_len) for c, t in samples]
    # Packed together in 1 row
    lp_packed, gr_packed = score_sequences_packed(model, items, seq_len, eos_id, pack_rows=1)
    # Scored individually (1 item per call)
    lp_single = []
    gr_single = []
    for it in items:
        lp_i, gr_i = score_sequences_packed(model, [it], seq_len, eos_id, pack_rows=1)
        lp_single.append(lp_i[0])
        gr_single.append(gr_i[0])
    max_diff = max(abs(a - b) for a, b in zip(lp_packed, lp_single))
    print_rank_0(
        f"[SELF-TEST] packed={np.round(lp_packed, 4).tolist()} "
        f"single={np.round(lp_single, 4).tolist()} max_diff={max_diff:.6f}"
    )
    assert max_diff < 0.05, f"Packed vs single mismatch: {max_diff}"


def eval_arc_easy(
    model: torch.nn.Module,
    tok: Tokenizer,
    dataset_root: str,
    seq_len: int,
    eos_id: int,
    pack_rows: int,
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(dataset_root, "arc_easy/ARC-Easy/test-00000-of-00001.parquet")
    tbl = pq.read_table(path)
    questions = tbl["question"].to_pylist()
    choices_list = tbl["choices"].to_pylist()
    answer_keys = tbl["answerKey"].to_pylist()

    items: List[Tuple[List[int], int]] = []
    meta: List[Tuple[int, int, List[int]]] = []  # (start_idx, gold_idx, choice_char_lens)

    for q, ch, ans in zip(questions, choices_list, answer_keys):
        ctx = f"Question: {q}\nAnswer:"
        texts = ch["text"]
        labels = ch["label"]
        gold_idx = labels.index(ans)
        start_idx = len(items)
        char_lens = []
        for c_text in texts:
            items.append(encode_pair(tok, ctx, f" {c_text}", seq_len))
            char_lens.append(max(1, len(c_text)))
        meta.append((start_idx, gold_idx, char_lens))

    lps, _ = score_sequences_packed(model, items, seq_len, eos_id, pack_rows=pack_rows)

    correct = 0
    correct_norm = 0
    for start_idx, gold_idx, char_lens in meta:
        k = len(char_lens)
        scores = lps[start_idx : start_idx + k]
        scores_norm = [scores[i] / char_lens[i] for i in range(k)]
        if int(np.argmax(scores)) == gold_idx:
            correct += 1
        if int(np.argmax(scores_norm)) == gold_idx:
            correct_norm += 1

    n = len(meta)
    dt = time.time() - t0
    res = {
        "n": n,
        "acc": round(correct / n, 6),
        "acc_norm": round(correct_norm / n, 6),
        "elapsed_s": round(dt, 2),
    }
    print_rank_0(
        f"[ARC-Easy] n={n}  acc={res['acc']*100:.2f}%  acc_norm={res['acc_norm']*100:.2f}%  ({dt:.1f}s)"
    )
    return res


def eval_hellaswag(
    model: torch.nn.Module,
    tok: Tokenizer,
    dataset_root: str,
    seq_len: int,
    eos_id: int,
    pack_rows: int,
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(dataset_root, "hellaswag/data/validation-00000-of-00001.parquet")
    tbl = pq.read_table(path)
    acts = tbl["activity_label"].to_pylist()
    ctx_as = tbl["ctx_a"].to_pylist()
    ctx_bs = tbl["ctx_b"].to_pylist()
    endings_list = tbl["endings"].to_pylist()
    labels = tbl["label"].to_pylist()

    items: List[Tuple[List[int], int]] = []
    meta: List[Tuple[int, int, List[int]]] = []

    for act, ca, cb, ends, lab in zip(acts, ctx_as, ctx_bs, endings_list, labels):
        cb_cap = (cb[0].upper() + cb[1:]) if cb else ""
        ctx = preprocess_hellaswag(f"{act}: {ca} {cb_cap}".strip())
        gold_idx = int(lab)
        start_idx = len(items)
        char_lens = []
        for e in ends:
            e_clean = preprocess_hellaswag(e)
            items.append(encode_pair(tok, ctx, f" {e_clean}", seq_len))
            char_lens.append(max(1, len(e_clean)))
        meta.append((start_idx, gold_idx, char_lens))

    lps, _ = score_sequences_packed(model, items, seq_len, eos_id, pack_rows=pack_rows)

    correct = 0
    correct_norm = 0
    for start_idx, gold_idx, char_lens in meta:
        k = len(char_lens)
        scores = lps[start_idx : start_idx + k]
        scores_norm = [scores[i] / char_lens[i] for i in range(k)]
        if int(np.argmax(scores)) == gold_idx:
            correct += 1
        if int(np.argmax(scores_norm)) == gold_idx:
            correct_norm += 1

    n = len(meta)
    dt = time.time() - t0
    res = {
        "n": n,
        "acc": round(correct / n, 6),
        "acc_norm": round(correct_norm / n, 6),
        "elapsed_s": round(dt, 2),
    }
    print_rank_0(
        f"[HellaSwag] n={n}  acc={res['acc']*100:.2f}%  acc_norm={res['acc_norm']*100:.2f}%  ({dt:.1f}s)"
    )
    return res


def eval_lambada_openai(
    model: torch.nn.Module,
    tok: Tokenizer,
    dataset_root: str,
    seq_len: int,
    eos_id: int,
    pack_rows: int,
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(dataset_root, "lambada_openai/en/test/en.parquet")
    tbl = pq.read_table(path)
    texts = tbl["text"].to_pylist()

    items: List[Tuple[List[int], int]] = []
    for txt in texts:
        ctx, word = txt.rsplit(" ", 1)
        items.append(encode_pair(tok, ctx, " " + word, seq_len))

    lps, greedy = score_sequences_packed(model, items, seq_len, eos_id, pack_rows=pack_rows)

    n = len(items)
    acc = float(greedy.mean())
    mean_nll = float(-lps.mean())
    ppl = float(math.exp(min(mean_nll, 50.0)))
    dt = time.time() - t0
    res = {
        "n": n,
        "acc": round(acc, 6),
        "ppl": round(ppl, 4),
        "mean_nll": round(mean_nll, 6),
        "elapsed_s": round(dt, 2),
    }
    print_rank_0(
        f"[LAMBADA OpenAI] n={n}  acc={res['acc']*100:.2f}%  ppl={res['ppl']:.2f}  ({dt:.1f}s)"
    )
    return res


@torch.no_grad()
def eval_npy_rows_loss(
    model: torch.nn.Module,
    rows: np.ndarray,
    seq_len: int,
    eos_id: int,
    batch_size: int = 8,
) -> float:
    """Evaluate exact cross-entropy loss on pre-tokenized [N, seq_len+1] NPY rows (thd mode)."""
    device = torch.cuda.current_device()
    total_loss = 0.0
    total_toks = 0

    for i0 in range(0, len(rows), batch_size):
        chunk = rows[i0 : i0 + batch_size]
        B = len(chunk)
        toks_np = chunk[:, :seq_len].astype(np.int64, copy=True)
        labs_np = chunk[:, 1 : seq_len + 1].astype(np.int64, copy=True)

        tok_t = torch.from_numpy(toks_np).to(device)
        lab_t = torch.from_numpy(labs_np).to(device)
        pos_t = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)

        # Build EOS-based packed_seq_params matching pretrain_gpt.py get_batch
        tokens_eos = tok_t.clone()
        tokens_eos[:, -1] = eos_id
        boundaries = (tokens_eos.reshape(-1) == eos_id).nonzero().flatten() + 1
        cu = torch.cat([torch.zeros(1, dtype=torch.int32, device=device), boundaries.to(torch.int32)])
        max_seg = int((cu[1:] - cu[:-1]).max().item())
        packed = PackedSeqParams(
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            max_seqlen_q=max_seg,
            max_seqlen_kv=max_seg,
            qkv_format="thd",
        )

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            losses = model(
                input_ids=tok_t,
                position_ids=pos_t,
                attention_mask=None,
                labels=lab_t,
                packed_seq_params=packed,
            )
        total_loss += float(losses.float().sum().item())
        total_toks += int(losses.numel())

    return total_loss / max(1, total_toks)


def eval_valid_per_domain(
    model: torch.nn.Module,
    valid_dir: str,
    domain_map_path: Optional[str],
    seq_len: int,
    eos_id: int,
    max_per_domain: int = 256,
    batch_size: int = 8,
) -> Dict[str, float]:
    t0 = time.time()
    with open(os.path.join(valid_dir, "metadata.json")) as f:
        meta = json.load(f)
    arrays = [np.load(os.path.join(valid_dir, rel), mmap_mode="r") for rel in meta["file_list"]]
    lens = [len(a) for a in arrays]
    cum = np.cumsum([0] + lens)
    total_rows = int(cum[-1])

    def fetch_global_rows(indices: Sequence[int]) -> np.ndarray:
        out = np.empty((len(indices), seq_len + 1), dtype=np.uint32)
        for j, gidx in enumerate(indices):
            si = int(np.searchsorted(cum, gidx, side="right") - 1)
            out[j] = arrays[si][gidx - int(cum[si])]
        return out

    results: Dict[str, float] = {}
    # Always compute overall uniform-strided val loss across all 13 valid shards
    stride = max(1, total_rows // max(512, max_per_domain * 2))
    overall_idx = list(range(0, total_rows, stride))[: max(512, max_per_domain * 2)]
    results["overall_valid"] = round(
        eval_npy_rows_loss(model, fetch_global_rows(overall_idx), seq_len, eos_id, batch_size),
        6,
    )

    if domain_map_path and os.path.exists(domain_map_path):
        with open(domain_map_path) as f:
            dmap = json.load(f)
        valid_ranges = dmap.get("valid_row_ranges", dmap)
        for dom, ranges in valid_ranges.items():
            # ranges is list of [start_row, end_row) in global valid row space
            pool: List[int] = []
            for lo, hi in ranges:
                lo_c = max(0, int(lo))
                hi_c = min(total_rows, int(hi))
                if hi_c > lo_c:
                    pool.extend(range(lo_c, hi_c))
            if not pool:
                continue
            step = max(1, len(pool) // max_per_domain)
            chosen = pool[::step][:max_per_domain]
            loss_val = eval_npy_rows_loss(model, fetch_global_rows(chosen), seq_len, eos_id, batch_size)
            results[dom] = round(loss_val, 6)

    dt = time.time() - t0
    print_rank_0(f"[Valid NPY Loss] ({dt:.1f}s) " + " | ".join(f"{k}={v:.4f}" for k, v in results.items()))
    return results


@torch.no_grad()
def score_single_token_choices_packed(
    model: torch.nn.Module,
    prompt_ids_list: Sequence[List[int]],
    choice_token_ids: Sequence[int],
    seq_len: int,
    eos_id: int,
    pack_rows: int = 4,
) -> np.ndarray:
    """Fast 1-pass scoring for MMLU/C-Eval: returns [N, num_choices] log-probs at last prompt token."""
    n = len(prompt_ids_list)
    k = len(choice_token_ids)
    out_scores = np.zeros((n, k), dtype=np.float64)
    device = torch.cuda.current_device()
    choice_t = torch.tensor(choice_token_ids, dtype=torch.long, device=device)

    order = sorted(range(n), key=lambda idx: len(prompt_ids_list[idx]), reverse=True)
    rows_tokens: List[List[int]] = []
    rows_pos: List[List[int]] = []
    rows_seg_lens: List[List[int]] = []
    rows_meta: List[List[Tuple[int, int, int]]] = []  # (off, item_idx, L)

    cur_tok: List[int] = []
    cur_pos: List[int] = []
    cur_segs: List[int] = []
    cur_meta: List[Tuple[int, int, int]] = []

    def flush_row():
        nonlocal cur_tok, cur_pos, cur_segs, cur_meta
        if not cur_tok:
            return
        rem = seq_len - len(cur_tok)
        if rem > 0:
            cur_tok.extend([eos_id] * rem)
            cur_pos.extend(range(rem))
            cur_segs.append(rem)
        rows_tokens.append(cur_tok)
        rows_pos.append(cur_pos)
        rows_seg_lens.append(cur_segs)
        rows_meta.append(cur_meta)
        cur_tok, cur_pos, cur_segs, cur_meta = [], [], [], []

    for idx in order:
        ids = prompt_ids_list[idx]
        if len(ids) > seq_len:
            ids = ids[-seq_len:]
        L = len(ids)
        if len(cur_tok) + L > seq_len:
            flush_row()
        off = len(cur_tok)
        cur_tok.extend(ids)
        cur_pos.extend(range(L))
        cur_segs.append(L)
        cur_meta.append((off, idx, L))
    flush_row()

    for r0 in range(0, len(rows_tokens), pack_rows):
        r1 = min(r0 + pack_rows, len(rows_tokens))
        B = r1 - r0
        tok_t = torch.tensor(rows_tokens[r0:r1], dtype=torch.long, device=device)
        pos_t = torch.tensor(rows_pos[r0:r1], dtype=torch.long, device=device)
        cu_list = [0]
        max_seg = 1
        for r in range(r0, r1):
            for seg_l in rows_seg_lens[r]:
                cu_list.append(cu_list[-1] + seg_l)
                if seg_l > max_seg:
                    max_seg = seg_l
        cu_t = torch.tensor(cu_list, dtype=torch.int32, device=device)
        packed = PackedSeqParams(
            cu_seqlens_q=cu_t,
            cu_seqlens_kv=cu_t,
            max_seqlen_q=max_seg,
            max_seqlen_kv=max_seg,
            qkv_format="thd",
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(
                input_ids=tok_t,
                position_ids=pos_t,
                attention_mask=None,
                packed_seq_params=packed,
            )
        if logits.dim() == 3 and logits.shape[0] != B and logits.shape[1] == B:
            logits = logits.transpose(0, 1).contiguous()
        elif logits.dim() == 3 and logits.shape[0] == 1 and logits.shape[1] == B * seq_len:
            logits = logits.view(B, seq_len, -1)
        elif logits.dim() == 2 and logits.shape[0] == B * seq_len:
            logits = logits.view(B, seq_len, -1)

        for bi, r in enumerate(range(r0, r1)):
            row_logits = logits[bi]
            for off, item_idx, L in rows_meta[r]:
                last_log = row_logits[off + L - 1].float()
                lp = F.log_softmax(last_log, dim=-1).index_select(0, choice_t)
                out_scores[item_idx] = lp.cpu().numpy()

    return out_scores


def eval_arc_challenge(
    model: torch.nn.Module, tok: Tokenizer, extra_root: str, seq_len: int, eos_id: int, pack_rows: int
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(extra_root, "arc_challenge.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    items, meta = [], []
    for r in rows:
        ctx = f"Question: {r['question']}\nAnswer:"
        texts = r["choices"]["text"]
        gold = r["choices"]["label"].index(r["answerKey"])
        s0 = len(items)
        clens = []
        for c_text in texts:
            items.append(encode_pair(tok, ctx, f" {c_text}", seq_len))
            clens.append(max(1, len(c_text)))
        meta.append((s0, gold, clens))
    lps, _ = score_sequences_packed(model, items, seq_len, eos_id, pack_rows=pack_rows)
    c_raw = c_norm = 0
    for s0, gold, clens in meta:
        sc = lps[s0 : s0 + len(clens)]
        sc_n = [sc[i] / clens[i] for i in range(len(clens))]
        c_raw += int(int(np.argmax(sc)) == gold)
        c_norm += int(int(np.argmax(sc_n)) == gold)
    n = len(meta)
    dt = time.time() - t0
    res = {"n": n, "acc": round(c_raw / n, 6), "acc_norm": round(c_norm / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[ARC-Challenge] n={n}  acc={res['acc']*100:.2f}%  acc_norm={res['acc_norm']*100:.2f}%  ({dt:.1f}s)")
    return res


def eval_piqa(
    model: torch.nn.Module, tok: Tokenizer, extra_root: str, seq_len: int, eos_id: int, pack_rows: int
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(extra_root, "piqa.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    items, meta = [], []
    for r in rows:
        ctx = f"Question: {r['goal']}\nAnswer:"
        sols = [r["sol1"], r["sol2"]]
        gold = int(r["label"])
        s0 = len(items)
        clens = []
        for s in sols:
            items.append(encode_pair(tok, ctx, f" {s}", seq_len))
            clens.append(max(1, len(s)))
        meta.append((s0, gold, clens))
    lps, _ = score_sequences_packed(model, items, seq_len, eos_id, pack_rows=pack_rows)
    c_raw = c_norm = 0
    for s0, gold, clens in meta:
        sc = lps[s0 : s0 + 2]
        sc_n = [sc[0] / clens[0], sc[1] / clens[1]]
        c_raw += int(int(np.argmax(sc)) == gold)
        c_norm += int(int(np.argmax(sc_n)) == gold)
    n = len(meta)
    dt = time.time() - t0
    res = {"n": n, "acc": round(c_raw / n, 6), "acc_norm": round(c_norm / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[PIQA] n={n}  acc={res['acc']*100:.2f}%  acc_norm={res['acc_norm']*100:.2f}%  ({dt:.1f}s)")
    return res


def eval_winogrande(
    model: torch.nn.Module, tok: Tokenizer, extra_root: str, seq_len: int, eos_id: int, pack_rows: int
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(extra_root, "winogrande.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    items, golds = [], []
    for r in rows:
        idx_u = r["sentence"].index("_")
        pre = r["sentence"][:idx_u]
        post = r["sentence"][idx_u + 1 :]
        for opt in (r["option1"], r["option2"]):
            items.append(encode_pair(tok, (pre + opt).strip(), post, seq_len))
        golds.append(int(r["answer"]) - 1)
    lps, _ = score_sequences_packed(model, items, seq_len, eos_id, pack_rows=pack_rows)
    correct = sum(int(int(np.argmax(lps[2 * i : 2 * i + 2])) == g) for i, g in enumerate(golds))
    n = len(golds)
    dt = time.time() - t0
    res = {"n": n, "acc": round(correct / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[WinoGrande] n={n}  acc={res['acc']*100:.2f}%  ({dt:.1f}s)")
    return res


def eval_mmlu(
    model: torch.nn.Module, tok: Tokenizer, extra_root: str, seq_len: int, eos_id: int, pack_rows: int
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(extra_root, "mmlu.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    choice_ids = [tok.encode(f" {ch}", add_special_tokens=False).ids[0] for ch in ("A", "B", "C", "D")]
    prompts, golds = [], []
    for r in rows:
        c = r["choices"]
        p_txt = f"{r['question'].strip()}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:"
        prompts.append(tok.encode(p_txt, add_special_tokens=False).ids)
        golds.append(int(r["answer"]))
    scores = score_single_token_choices_packed(model, prompts, choice_ids, seq_len, eos_id, pack_rows=pack_rows)
    preds = np.argmax(scores, axis=1)
    correct = int(np.sum(preds == np.array(golds)))
    n = len(golds)
    dt = time.time() - t0
    res = {"n": n, "acc": round(correct / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[MMLU 0-shot] n={n}  acc={res['acc']*100:.2f}%  ({dt:.1f}s)")
    return res


def eval_ceval(
    model: torch.nn.Module, tok: Tokenizer, extra_root: str, seq_len: int, eos_id: int, pack_rows: int
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(extra_root, "ceval.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    choice_ids = [tok.encode(ch, add_special_tokens=False).ids[0] for ch in ("A", "B", "C", "D")]
    prompts, golds = [], []
    for r in rows:
        c = r["choices"]
        p_txt = (
            f"以下是单项选择题，请直接给出正确答案的选项。\n"
            f"题目：{r['question'].strip()}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\n答案："
        )
        prompts.append(tok.encode(p_txt, add_special_tokens=False).ids)
        golds.append(int(r["answer"]))
    scores = score_single_token_choices_packed(model, prompts, choice_ids, seq_len, eos_id, pack_rows=pack_rows)
    preds = np.argmax(scores, axis=1)
    correct = int(np.sum(preds == np.array(golds)))
    n = len(golds)
    dt = time.time() - t0
    res = {"n": n, "acc": round(correct / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[C-Eval 0-shot ZH] n={n}  acc={res['acc']*100:.2f}%  ({dt:.1f}s)")
    return res


def eval_boolq(
    model: torch.nn.Module, tok: Tokenizer, extra_root: str, seq_len: int, eos_id: int, pack_rows: int
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(extra_root, "boolq.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    choice_ids = [
        tok.encode(" no", add_special_tokens=False).ids[0],
        tok.encode(" yes", add_special_tokens=False).ids[0],
    ]
    prompts, golds = [], []
    for r in rows:
        q = r["question"].strip()
        if not q.endswith("?"):
            q = q + "?"
        p_txt = f"{r['passage'].strip()}\nQuestion: {q}\nAnswer:"
        prompts.append(tok.encode(p_txt, add_special_tokens=False).ids)
        golds.append(1 if r["answer"] else 0)
    scores = score_single_token_choices_packed(model, prompts, choice_ids, seq_len, eos_id, pack_rows=pack_rows)
    preds = np.argmax(scores, axis=1)
    correct = int(np.sum(preds == np.array(golds)))
    n = len(golds)
    dt = time.time() - t0
    res = {"n": n, "acc": round(correct / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[BoolQ] n={n}  acc={res['acc']*100:.2f}%  ({dt:.1f}s)")
    return res


def eval_commonsense_qa(
    model: torch.nn.Module, tok: Tokenizer, extra_root: str, seq_len: int, eos_id: int, pack_rows: int
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(extra_root, "commonsense_qa.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    letters = ("A", "B", "C", "D", "E")
    choice_ids = [tok.encode(f" {ch}", add_special_tokens=False).ids[0] for ch in letters]
    prompts, golds = [], []
    for r in rows:
        lbls = r["choices"]["label"]
        txts = r["choices"]["text"]
        opts = "\n".join(f"{l}. {t}" for l, t in zip(lbls, txts))
        p_txt = f"Question: {r['question'].strip()}\n{opts}\nAnswer:"
        prompts.append(tok.encode(p_txt, add_special_tokens=False).ids)
        golds.append(letters.index(r["answerKey"].strip().upper()))
    scores = score_single_token_choices_packed(model, prompts, choice_ids, seq_len, eos_id, pack_rows=pack_rows)
    preds = np.argmax(scores, axis=1)
    correct = int(np.sum(preds == np.array(golds)))
    n = len(golds)
    dt = time.time() - t0
    res = {"n": n, "acc": round(correct / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[CommonsenseQA] n={n}  acc={res['acc']*100:.2f}%  ({dt:.1f}s)")
    return res


def eval_social_iqa(
    model: torch.nn.Module, tok: Tokenizer, extra_root: str, seq_len: int, eos_id: int, pack_rows: int
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(extra_root, "social_iqa.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    items, meta = [], []
    for r in rows:
        ctx = f"{r['context'].strip()}\nQuestion: {r['question'].strip()}\nAnswer:"
        s0 = len(items)
        clens = []
        for c_text in r["choices"]:
            items.append(encode_pair(tok, ctx, f" {c_text}", seq_len))
            clens.append(max(1, len(c_text)))
        meta.append((s0, int(r["label"]), clens))
    lps, _ = score_sequences_packed(model, items, seq_len, eos_id, pack_rows=pack_rows)
    c_raw = c_norm = 0
    for s0, gold, clens in meta:
        sc = lps[s0 : s0 + len(clens)]
        sc_n = [sc[i] / clens[i] for i in range(len(clens))]
        c_raw += int(int(np.argmax(sc)) == gold)
        c_norm += int(int(np.argmax(sc_n)) == gold)
    n = len(meta)
    dt = time.time() - t0
    res = {"n": n, "acc": round(c_raw / n, 6), "acc_norm": round(c_norm / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[SocialIQA] n={n}  acc={res['acc']*100:.2f}%  acc_norm={res['acc_norm']*100:.2f}%  ({dt:.1f}s)")
    return res


def eval_mmlu_pro(
    model: torch.nn.Module, tok: Tokenizer, extra_root: str, seq_len: int, eos_id: int, pack_rows: int
) -> Dict[str, float]:
    t0 = time.time()
    path = os.path.join(extra_root, "mmlu_pro.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    letters = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")
    choice_ids = [tok.encode(f" {ch}", add_special_tokens=False).ids[0] for ch in letters]
    prompts, golds, n_opts = [], [], []
    for r in rows:
        opts = r["options"][:10]
        opt_lines = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts))
        p_txt = f"Question: {r['question'].strip()}\n{opt_lines}\nAnswer:"
        prompts.append(tok.encode(p_txt, add_special_tokens=False).ids)
        golds.append(int(r["answer_index"]))
        n_opts.append(len(opts))
    scores = score_single_token_choices_packed(model, prompts, choice_ids, seq_len, eos_id, pack_rows=pack_rows)
    correct = 0
    for i, (g, k) in enumerate(zip(golds, n_opts)):
        pred = int(np.argmax(scores[i, :k]))
        correct += int(pred == g)
    n = len(golds)
    dt = time.time() - t0
    res = {"n": n, "acc": round(correct / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[MMLU-Pro 0-shot] n={n}  acc={res['acc']*100:.2f}%  ({dt:.1f}s)")
    return res


def eval_bbh(
    model: torch.nn.Module, tok: Tokenizer, extra_root: str, seq_len: int, eos_id: int, pack_rows: int
) -> Dict[str, object]:
    """Evaluate all 23 closed-set BBH subtasks via exact packed log-likelihood (macro-averaged)."""
    t0 = time.time()
    path = os.path.join(extra_root, "bbh.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    by_sub: Dict[str, List[dict]] = {}
    for r in rows:
        by_sub.setdefault(r["subtask"], []).append(r)

    items, meta = [], []  # meta: (subtask, s0, gold_idx, n_cand)
    sub_cands: Dict[str, List[str]] = {}
    for sub, srows in sorted(by_sub.items()):
        # Skip the 4 open-ended generation subtasks (dyck, multistep_arithmetic, object_counting, word_sorting)
        uniq = sorted({r["target"].strip() for r in srows})
        if len(uniq) > 18 or sub in {"dyck_languages", "multistep_arithmetic_two", "object_counting", "word_sorting"}:
            continue
        # Clean stray non-option targets if a subtask is primarily (A)..(F)
        mc_opts = [u for u in uniq if re.fullmatch(r"\([A-R]\)", u)]
        if len(mc_opts) >= 2:
            cands = mc_opts
        else:
            cands = uniq
        sub_cands[sub] = cands
        for r in srows:
            tgt = r["target"].strip()
            if tgt not in cands:
                continue
            ctx = f"{r['input'].strip()}\nAnswer:"
            s0 = len(items)
            for c in cands:
                items.append(encode_pair(tok, ctx, f" {c}", seq_len))
            meta.append((sub, s0, cands.index(tgt), len(cands)))

    lps, _ = score_sequences_packed(model, items, seq_len, eos_id, pack_rows=pack_rows)
    sub_corr: Dict[str, int] = {}
    sub_tot: Dict[str, int] = {}
    for sub, s0, gold, nc in meta:
        pred = int(np.argmax(lps[s0 : s0 + nc]))
        sub_corr[sub] = sub_corr.get(sub, 0) + int(pred == gold)
        sub_tot[sub] = sub_tot.get(sub, 0) + 1
    sub_accs = {s: round(sub_corr[s] / max(1, sub_tot[s]), 6) for s in sorted(sub_tot)}
    macro_acc = sum(sub_accs.values()) / max(1, len(sub_accs))
    n = sum(sub_tot.values())
    dt = time.time() - t0
    res = {
        "n": n,
        "num_subtasks": len(sub_accs),
        "acc": round(macro_acc, 6),
        "elapsed_s": round(dt, 2),
        "subtasks": sub_accs,
    }
    print_rank_0(f"[BBH ({len(sub_accs)} closed-set subtasks)] n={n}  macro_acc={res['acc']*100:.2f}%  ({dt:.1f}s)")
    return res


def main():
    initialize_megatron(
        extra_args_provider=add_eval_args,
        args_defaults={"tokenizer_type": "NullTokenizer", "no_load_optim": True, "no_load_rng": True},
    )
    args = get_args()

    model_list = get_model(partial(model_provider, gpt_builder), wrap_with_ddp=False)
    iteration = 0
    if args.load is not None and args.eval_soup_steps:
        steps = [int(s.strip()) for s in args.eval_soup_steps.split(",") if s.strip()]
        print_rank_0(f"[EVAL SOUP] Averaging {len(steps)} checkpoints: {steps} from {args.load}")
        avg_sd = None
        orig_dtypes = {}
        for idx, st in enumerate(steps):
            args.ckpt_step = st
            it_loaded, _ = load_checkpoint(model_list, None, None)
            iteration = it_loaded
            sd = model_list[0].state_dict()
            if avg_sd is None:
                avg_sd = {}
                for k, v in sd.items():
                    if torch.is_tensor(v) and v.is_floating_point():
                        avg_sd[k] = v.detach().float().clone()
                        orig_dtypes[k] = v.dtype
                    else:
                        avg_sd[k] = v.detach().clone() if torch.is_tensor(v) else v
            else:
                for k, v in sd.items():
                    if k in orig_dtypes:
                        avg_sd[k].add_(v.detach().float())
        for k, dt in orig_dtypes.items():
            avg_sd[k] = (avg_sd[k] / float(len(steps))).to(dt)
        if args.eval_soup_freeze_router:
            last_sd = model_list[0].state_dict()
            kept = 0
            for k, v in last_sd.items():
                if "router" in k or "expert_bias" in k:
                    avg_sd[k] = v.detach().clone() if torch.is_tensor(v) else v
                    kept += 1
            print_rank_0(f"[EVAL SOUP] Kept {kept} router/bias tensors from final step {steps[-1]} (freeze-router mode)!")
        model_list[0].load_state_dict(avg_sd, strict=False)
        print_rank_0(f"[EVAL SOUP] Loaded {len(steps)}-checkpoint weight average cleanly!")
    elif args.load is not None:
        iteration, _ = load_checkpoint(model_list, None, None)
        print_rank_0(f"[EVAL] Loaded checkpoint from {args.load} (iteration={iteration})")
    else:
        print_rank_0("[EVAL] WARNING: --load not set, evaluating freshly initialized weights!")

    model = model_list[0]
    model.eval()

    tok = Tokenizer.from_file(args.eval_tokenizer_path)
    seq_len = args.seq_length
    eos_id = args.eos_token_id if args.eos_token_id is not None else 151645

    if args.eval_self_test:
        self_test_packing(model, tok, seq_len, eos_id)

    tasks = [t.strip() for t in args.eval_tasks.split(",") if t.strip()]
    out: Dict[str, object] = {
        "label": args.eval_label,
        "checkpoint": args.load,
        "iteration": int(iteration),
        "soup_steps": args.eval_soup_steps,
        "fast_moe": os.environ.get("PURO_FAST_MOE", "0"),
        "tasks": {},
    }

    if "arc_easy" in tasks:
        out["tasks"]["arc_easy"] = eval_arc_easy(
            model, tok, args.eval_dataset_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "arc_challenge" in tasks:
        out["tasks"]["arc_challenge"] = eval_arc_challenge(
            model, tok, args.eval_extra_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "hellaswag" in tasks:
        out["tasks"]["hellaswag"] = eval_hellaswag(
            model, tok, args.eval_dataset_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "lambada_openai" in tasks:
        out["tasks"]["lambada_openai"] = eval_lambada_openai(
            model, tok, args.eval_dataset_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "piqa" in tasks:
        out["tasks"]["piqa"] = eval_piqa(
            model, tok, args.eval_extra_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "winogrande" in tasks:
        out["tasks"]["winogrande"] = eval_winogrande(
            model, tok, args.eval_extra_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "mmlu" in tasks:
        out["tasks"]["mmlu"] = eval_mmlu(
            model, tok, args.eval_extra_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "ceval" in tasks:
        out["tasks"]["ceval"] = eval_ceval(
            model, tok, args.eval_extra_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "boolq" in tasks:
        out["tasks"]["boolq"] = eval_boolq(
            model, tok, args.eval_extra_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "commonsense_qa" in tasks:
        out["tasks"]["commonsense_qa"] = eval_commonsense_qa(
            model, tok, args.eval_extra_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "social_iqa" in tasks:
        out["tasks"]["social_iqa"] = eval_social_iqa(
            model, tok, args.eval_extra_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "mmlu_pro" in tasks:
        out["tasks"]["mmlu_pro"] = eval_mmlu_pro(
            model, tok, args.eval_extra_root, seq_len, eos_id, args.eval_pack_rows
        )
    if "bbh" in tasks:
        out["tasks"]["bbh"] = eval_bbh(
            model, tok, args.eval_extra_root, seq_len, eos_id, args.eval_pack_rows
        )

    # Headline 3-benchmark average (course benchmarks), Mini-Puro 8-bench, and Official Puro-11 Reasoning/Knowledge!
    tdict = out["tasks"]
    h3 = []
    for k, m in [("arc_easy", "acc_norm"), ("hellaswag", "acc_norm"), ("lambada_openai", "acc")]:
        if k in tdict:
            h3.append(tdict[k][m])
    if h3:
        out["avg_3bench"] = round(sum(h3) / len(h3), 6)
        print_rank_0(f"[AVG 3-BENCH] {out['avg_3bench']*100:.2f}%")

    hall = []
    for k, m in [
        ("arc_easy", "acc_norm"),
        ("arc_challenge", "acc_norm"),
        ("hellaswag", "acc_norm"),
        ("lambada_openai", "acc"),
        ("piqa", "acc_norm"),
        ("winogrande", "acc"),
        ("mmlu", "acc"),
        ("ceval", "acc"),
    ]:
        if k in tdict:
            hall.append(tdict[k][m])
    if hall:
        out["avg_all"] = round(sum(hall) / len(hall), 6)
        print_rank_0(f"[AVG {len(hall)}-BENCH (Mini-Puro)] {out['avg_all']*100:.2f}%")

    hp11 = []
    for k, m in [
        ("mmlu", "acc"),
        ("mmlu_pro", "acc"),
        ("arc_challenge", "acc_norm"),
        ("arc_easy", "acc_norm"),
        ("boolq", "acc"),
        ("commonsense_qa", "acc"),
        ("hellaswag", "acc_norm"),
        ("piqa", "acc_norm"),
        ("social_iqa", "acc_norm"),
        ("winogrande", "acc"),
        ("bbh", "acc"),
    ]:
        if k in tdict:
            hp11.append(tdict[k][m])
    if len(hp11) >= 8:
        out["avg_puro11_rk"] = round(sum(hp11) / len(hp11), 6)
        print_rank_0(f"[AVG PURO-{len(hp11)} REASONING & KNOWLEDGE] {out['avg_puro11_rk']*100:.2f}%")

    if args.eval_valid_npy:
        out["valid_loss"] = eval_valid_per_domain(
            model,
            args.eval_valid_npy,
            args.eval_domain_map,
            seq_len,
            eos_id,
            max_per_domain=args.eval_valid_max_per_domain,
            batch_size=max(1, args.eval_pack_rows * 2),
        )
    if args.eval_valid_phase2 and os.path.exists(args.eval_valid_phase2):
        p2_res = eval_valid_per_domain(
            model,
            args.eval_valid_phase2,
            None,
            seq_len,
            eos_id,
            max_per_domain=args.eval_valid_max_per_domain,
            batch_size=max(1, args.eval_pack_rows * 2),
        )
        out["valid_phase2_loss"] = p2_res["overall_valid"]
        print_rank_0(f"[Valid Phase 2 overall] loss={out['valid_phase2_loss']:.6f}")

    if args.eval_output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.eval_output_json)), exist_ok=True)
        with open(args.eval_output_json, "w") as f:
            json.dump(out, f, indent=2)
        print_rank_0(f"[EVAL] Saved results to {args.eval_output_json}")


if __name__ == "__main__":
    main()
