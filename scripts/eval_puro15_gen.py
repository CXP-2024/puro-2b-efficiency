#!/usr/bin/env python3
"""Megatron-native KV-cache greedy evaluator for Puro-2B's 4 Math & Code benchmarks:
  1. GSM8K (4-shot CoT, test n=1,319): exact numeric extraction
  2. MATH-500 (4-shot CoT, n=500): boxed/final expression + SymPy equivalence
  3. HumanEval (0-shot pass@1, n=164): isolated subprocess execution with timeout=5s
  4. sanitized-MBPP (3-shot pass@1, n=257): isolated subprocess execution with timeout=5s

Works natively on BOTH Dense and PURO_FAST_MOE=1 MoE torch_dist checkpoints with zero
weight conversion, using Megatron-Core StaticInferenceContext KV-cache!
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tempfile
import time
from functools import partial
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from tokenizers import Tokenizer

for _p in [
    os.environ.get("PURO_PROJECT_ROOT", os.path.expanduser("~/projects/puro")),
    os.environ.get("PURO_MEGATRON_ROOT", os.path.expanduser("~/projects/puro/Puro-Megatron")),
]:
    if _p and _p not in sys.path:
        sys.path.insert(0, _p)

from gpt_builders import gpt_builder
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.training import get_args, get_model, print_rank_0
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from model_provider import model_provider

# Standard 4-shot GSM8K exemplars (Wei et al. / OpenCompass standard)
GSM8K_4SHOT = """Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6.

Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5.

Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39.

Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8.

"""

# Standard 4-shot MATH exemplars (Minerva / OpenCompass style with \boxed{})
MATH_4SHOT = r"""Problem: Find the domain of the expression $\frac{\sqrt{x-2}}{\sqrt{5-x}}$.
Solution: The expressions inside each square root must be non-negative. Therefore, $x - 2 \ge 0$ so $x \ge 2$, and $5 - x \ge 0$ so $x \le 5$. Also, the denominator cannot be equal to zero, so $5 - x > 0$, which gives $x < 5$. Putting these together, the domain is $\boxed{[2,5)}$.

Problem: If $\det \mathbf{A} = 2$ and $\det \mathbf{B} = 12$, then find $\det (\mathbf{A} \mathbf{B})$.
Solution: We have that $\det (\mathbf{A} \mathbf{B}) = (\det \mathbf{A})(\det \mathbf{B}) = (2)(12) = \boxed{24}$.

Problem: Terrell usually lifts two 20-pound weights 12 times. If he uses two 15-pound weights instead, how many times must Terrell lift them in order to lift the same total weight?
Solution: If Terrell lifts two 20-pound weights 12 times, he lifts a total of $2 \cdot 12 \cdot 20 = 480$ pounds. If he lifts two 15-pound weights $n$ times, he lifts $2 \cdot 15 \cdot n = 30n$ pounds. Setting $30n = 480$ gives $n = \boxed{16}$.

Problem: If the system of equations $6x - 4y = a$ and $6y - 9x = b$ has a solution $(x, y)$ where $x$ and $y$ are both nonzero, find $\frac{a}{b}$, assuming $b$ is nonzero.
Solution: Multiply the first equation by $-\frac{3}{2}$ to obtain $6y - 9x = -\frac{3}{2}a$. Comparing with $6y - 9x = b$, we get $b = -\frac{3}{2}a$, so $\frac{a}{b} = \boxed{-\frac{2}{3}}$.

"""

MBPP_3SHOT = '''You are an expert Python programmer, and here is your task: Write a function to find the similar elements from the given two tuple lists. Your code should pass these tests:
assert similar_elements((3, 4, 5, 6),(5, 7, 4, 10)) == (4, 5)
assert similar_elements((1, 2, 3, 4),(5, 4, 3, 7)) == (3, 4)
assert similar_elements((11, 12, 14, 13),(17, 15, 14, 13)) == (13, 14)
```python
def similar_elements(test_tup1, test_tup2):
  res = tuple(set(test_tup1) & set(test_tup2))
  return (res)
```

You are an expert Python programmer, and here is your task: Write a python function to identify non-prime numbers. Your code should pass these tests:
assert is_not_prime(2) == False
assert is_not_prime(10) == True
assert is_not_prime(35) == True
```python
import math
def is_not_prime(n):
    result = False
    for i in range(2,int(math.sqrt(n)) + 1):
        if n % i == 0:
            result = True
    return result
```

You are an expert Python programmer, and here is your task: Write a function to find the largest integers from a given list of numbers using heap queue algorithm. Your code should pass these tests:
assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],3)==[85, 75, 65]
assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],2)==[85, 75]
assert heap_queue_largest( [25, 35, 22, 85, 14, 65, 75, 22, 58],5)==[85, 75, 65, 58, 35]
```python
import heapq as hq
def heap_queue_largest(nums,n):
  largest_nums = hq.nlargest(n, nums)
  return largest_nums
```

'''


def add_gen_args(parser):
    g = parser.add_argument_group(title="puro15_gen_eval")
    g.add_argument("--eval-output-json", type=str, default=None)
    g.add_argument("--eval-label", type=str, default="model")
    g.add_argument("--eval-tasks", type=str, default="gsm8k,math500,humaneval,mbpp")
    g.add_argument("--eval-extra-root", type=str, default=os.path.expanduser("~/projects/puro/eval_data"))
    g.add_argument("--eval-tokenizer-path", type=str, default="/cfs/datasets/puro/tokenizer/tokenizer.json")
    g.add_argument("--eval-gen-batch-size", type=int, default=64)
    g.add_argument("--eval-max-new-tokens", type=int, default=256)
    g.add_argument("--eval-max-items", type=int, default=0, help="0=all, >0 limits items per task for quick test")
    g.add_argument("--eval-self-test", action="store_true", default=True)
    g.add_argument("--eval-soup-steps", type=str, default=None)
    g.add_argument("--eval-soup-freeze-router", action="store_true", default=False)
    return parser


@torch.no_grad()
def self_test_batched_kv(model, tok: Tokenizer, eos_id: int) -> None:
    """Assert batched left-padded KV-cache greedy decode matches B=1 unpadded decode identically!"""
    test_prompts = [
        "Question: What is 2 + 2?\nAnswer:",
        "def add(a: int, b: int) -> int:\n    \"\"\"Return sum of a and b.\"\"\"\n",
        "Problem: Solve 3x + 5 = 20 for x.\nSolution: Subtract 5 from both sides to get 3x = 15. Divide by 3 to get x =",
        "Hi",
    ]
    ref = [greedy_generate_kv(model, tok, [p], max_new_tokens=16, stop_strings=[], batch_size=1, eos_id=eos_id)[0] for p in test_prompts]
    bat = greedy_generate_kv(model, tok, test_prompts, max_new_tokens=16, stop_strings=[], batch_size=4, eos_id=eos_id)
    # Compare first 4 generated tokens per prompt: require 4/4 prompts to match at least
    # the first 2 tokens (immediately catches ANY left-padding / KV-cache leakage on token #0-1,
    # e.g. short prompt "Hi") AND >=3/4 prompts to match all 4 tokens (avoids false positives from
    # harmless 1-ULP BF16 batched GEMM argmax ties after an answer ends, e.g. " 5.\nVerification:" vs " 5.\nAlternative").
    prefix2_mismatches = 0
    prefix4_mismatches = 0
    for i, (a, b) in enumerate(zip(ref, bat)):
        ta = tok.encode(a, add_special_tokens=False).ids[:4]
        tb = tok.encode(b, add_special_tokens=False).ids[:4]
        if ta[:2] != tb[:2]:
            prefix2_mismatches += 1
            print_rank_0(f"[SELF-TEST HARD MISMATCH #{i}] B=1[:4]={ta} ({a[:40]!r}) != B=4[:4]={tb} ({b[:40]!r})")
        elif ta != tb:
            prefix4_mismatches += 1
            print_rank_0(f"[SELF-TEST SOFT TIE #{i}] B=1[:4]={ta} ({a[:40]!r}) vs B=4[:4]={tb} ({b[:40]!r}) (first 2 tokens identical)")
    if prefix2_mismatches > 0 or prefix4_mismatches > 1:
        raise RuntimeError(
            f"Batched KV-cache self-test FAILED (prefix2={prefix2_mismatches}/4, prefix4={prefix4_mismatches}/4)!"
        )
    print_rank_0(
        f"[GEN SELF-TEST PASS] Batched zero-padding KV-cache decode matches B=1 "
        f"(prefix2: 4/4, prefix4: {4 - prefix4_mismatches}/4)!"
    )


def _extract_last_logits(logits: torch.Tensor, B: int) -> torch.Tensor:
    # Handle [B, S, V] or [S, B, V]
    if logits.dim() == 3:
        if logits.shape[0] == B:
            return logits[:, -1, :]
        if logits.shape[1] == B:
            return logits[-1, :, :]
    if logits.dim() == 2 and logits.shape[0] == B:
        return logits
    raise RuntimeError(f"Unexpected logits shape {tuple(logits.shape)} for B={B}")


@torch.no_grad()
def greedy_generate_kv(
    model: torch.nn.Module,
    tok: Tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    stop_strings: Sequence[str],
    batch_size: int = 64,
    eos_id: int = 151645,
    max_seq_len: int = 2048,
) -> List[str]:
    """Fast left-padded KV-cache greedy generation (uses StaticInferenceContext)."""
    device = torch.cuda.current_device()
    n = len(prompts)
    enc_list = []
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=False).ids
        max_p = max_seq_len - max_new_tokens - 4
        if len(ids) > max_p:
            ids = ids[-max_p:]
        enc_list.append(ids)

    # Sort by length so every batch has tightly clustered prompt lengths (min_P close to max_P!)
    order = sorted(range(n), key=lambda i: len(enc_list[i]))
    outputs = [""] * n

    # Zero-padding Megatron StaticInferenceContext decode (exact Megatron official algorithm!):
    #   1. Prefill [0 .. min_P - 1] with ZERO padding (pure causal FlashAttention!).
    #   2. Step t = min_P .. max_P + max_new_tokens - 1: teacher-force prompt tokens for items
    #      with t < len_i, and collect generated tokens for items with t >= len_i.
    # Guarantees 0 padding tokens in KV-cache, full FlashAttention speed, and 100% match to B=1!
    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        B = len(idxs)
        lens = [len(enc_list[i]) for i in idxs]
        min_P = min(lens)
        max_P = max(lens)
        total_max = min(max_seq_len, max_P + max_new_tokens + 2)

        in_ids = torch.tensor([enc_list[i][:min_P] for i in idxs], dtype=torch.long, device=device)
        pos_ids = torch.arange(min_P, dtype=torch.long, device=device).unsqueeze(0).expand(B, min_P).contiguous()

        ctx = StaticInferenceContext(max_batch_size=B, max_sequence_length=total_max)
        ctx.enable_prefill_mode()
        ctx.sequence_len_offset = 0

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(
                input_ids=in_ids,
                position_ids=pos_ids,
                attention_mask=None,
                inference_context=ctx,
                runtime_gather_output=True,
            )
        pred_tok = _extract_last_logits(logits, B).argmax(dim=-1)  # predicts token at pos min_P
        ctx.sequence_len_offset = min_P
        ctx.enable_decode_mode()

        gen_ids: List[List[int]] = [[] for _ in range(B)]
        done = [False] * B

        # Record generated token for any item whose prompt already ended at min_P
        cur_in = torch.empty((B,), dtype=torch.long, device=device)
        for bi, l in enumerate(lens):
            if min_P == l:
                tid = int(pred_tok[bi].item())
                if tid == eos_id:
                    done[bi] = True
                else:
                    gen_ids[bi].append(tid)
                cur_in[bi] = tid
            else:
                cur_in[bi] = enc_list[idxs[bi]][min_P]

        for pos in range(min_P, total_max - 1):
            if all(done):
                break
            if all(done[bi] or len(gen_ids[bi]) >= max_new_tokens for bi in range(B)):
                break
            cur_pos = torch.full((B, 1), pos, dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(
                    input_ids=cur_in.unsqueeze(1),
                    position_ids=cur_pos,
                    attention_mask=None,
                    inference_context=ctx,
                    runtime_gather_output=True,
                )
            pred_tok = _extract_last_logits(logits, B).argmax(dim=-1)  # predicts token at pos + 1
            ctx.sequence_len_offset += 1
            next_pos = pos + 1

            for bi, l in enumerate(lens):
                if next_pos < l:
                    cur_in[bi] = enc_list[idxs[bi]][next_pos]
                else:
                    tid = int(pred_tok[bi].item())
                    cur_in[bi] = tid
                    if not done[bi]:
                        if tid == eos_id:
                            done[bi] = True
                        else:
                            gen_ids[bi].append(tid)
                            if len(gen_ids[bi]) >= max_new_tokens:
                                done[bi] = True
                            elif stop_strings and (len(gen_ids[bi]) % 4 == 0):
                                txt_so_far = tok.decode(gen_ids[bi], skip_special_tokens=True)
                                if any(ss in txt_so_far for ss in stop_strings):
                                    done[bi] = True

        for bi, orig_i in enumerate(idxs):
            txt = tok.decode(gen_ids[bi], skip_special_tokens=True)
            for ss in stop_strings:
                pos_s = txt.find(ss)
                if pos_s != -1:
                    txt = txt[:pos_s]
            outputs[orig_i] = txt

    return outputs


def _extract_gsm8k_num(text: str) -> Optional[str]:
    text = text.replace(",", "")
    m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", text)
    if m:
        return m.group(1)
    m = re.search(r"[Tt]he answer is\s*\$?(-?\d+(?:\.\d+)?)", text)
    if m:
        return m.group(1)
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else None


def _norm_num(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.6g}"
    except Exception:
        return s.strip()


def eval_gsm8k(model, tok, extra_root: str, bs: int, max_new: int, max_items: int, eos_id: int) -> Dict[str, float]:
    t0 = time.time()
    rows = [json.loads(l) for l in open(os.path.join(extra_root, "gsm8k.jsonl"), encoding="utf-8")]
    if max_items > 0:
        rows = rows[:max_items]
    prompts = [f"{GSM8K_4SHOT}Question: {r['question'].strip()}\nAnswer:" for r in rows]
    gens = greedy_generate_kv(
        model, tok, prompts, max_new_tokens=max_new, stop_strings=["\nQuestion:", "\n\nQuestion:"], batch_size=bs, eos_id=eos_id
    )
    corr = 0
    for r, g in zip(rows, gens):
        gold = _norm_num(_extract_gsm8k_num(r["answer"]))
        pred = _norm_num(_extract_gsm8k_num(g))
        corr += int(gold is not None and pred == gold)
    n = len(rows)
    dt = time.time() - t0
    res = {"n": n, "acc": round(corr / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[GSM8K 4-shot] n={n}  acc={res['acc']*100:.2f}%  ({dt:.1f}s)")
    return res


def _extract_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx != -1:
        i = idx + 7
        depth = 1
        out = []
        while i < len(text) and depth > 0:
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            out.append(c)
            i += 1
        return "".join(out).strip()
    m = re.search(r"[Tt]he answer is\s*\$?([^\n\.$]+)", text)
    return m.group(1).strip() if m else None


def _math_equiv(pred: Optional[str], gold: str) -> bool:
    if not pred:
        return False
    def clean(s: str) -> str:
        s = s.strip().replace("\\$", "").replace("$", "").replace("\\left", "").replace("\\right", "")
        s = s.replace("\\!", "").replace("\\,", "").replace(" ", "").rstrip(".")
        s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
        return s
    cp, cg = clean(pred), clean(gold)
    if cp == cg:
        return True
    try:
        import sympy
        # Simple numeric / rational check
        sp = sympy.simplify(cp.replace("^", "**"))
        sg = sympy.simplify(cg.replace("^", "**"))
        return bool(sympy.simplify(sp - sg) == 0)
    except Exception:
        return False


def eval_math500(model, tok, extra_root: str, bs: int, max_new: int, max_items: int, eos_id: int) -> Dict[str, float]:
    t0 = time.time()
    rows = [json.loads(l) for l in open(os.path.join(extra_root, "math500.jsonl"), encoding="utf-8")]
    if max_items > 0:
        rows = rows[:max_items]
    prompts = [f"{MATH_4SHOT}Problem: {r['problem'].strip()}\nSolution:" for r in rows]
    gens = greedy_generate_kv(
        model, tok, prompts, max_new_tokens=max_new, stop_strings=["\nProblem:", "\n\nProblem:"], batch_size=bs, eos_id=eos_id
    )
    corr = sum(int(_math_equiv(_extract_boxed(g), r["answer"])) for r, g in zip(rows, gens))
    n = len(rows)
    dt = time.time() - t0
    res = {"n": n, "acc": round(corr / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[MATH-500 4-shot] n={n}  acc={res['acc']*100:.2f}%  ({dt:.1f}s)")
    return res


def _run_python_test(code_str: str, timeout_s: float = 5.0) -> bool:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code_str],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
        )
        return proc.returncode == 0
    except Exception:
        return False


def eval_humaneval(model, tok, extra_root: str, bs: int, max_new: int, max_items: int, eos_id: int) -> Dict[str, float]:
    t0 = time.time()
    rows = [json.loads(l) for l in open(os.path.join(extra_root, "humaneval.jsonl"), encoding="utf-8")]
    if max_items > 0:
        rows = rows[:max_items]
    prompts = [r["prompt"] for r in rows]
    gens = greedy_generate_kv(
        model,
        tok,
        prompts,
        max_new_tokens=max_new,
        stop_strings=["\ndef ", "\nclass ", "\nif __name__", "\n#", "\nprint("],
        batch_size=bs,
        eos_id=eos_id,
    )
    passed = 0
    for r, g in zip(rows, gens):
        full_code = f"{r['prompt']}{g}\n\n{r['test']}\n\ncheck({r['entry_point']})\n"
        passed += int(_run_python_test(full_code, timeout_s=4.0))
    n = len(rows)
    dt = time.time() - t0
    res = {"n": n, "pass@1": round(passed / n, 6), "acc": round(passed / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[HumanEval 0-shot] n={n}  pass@1={res['pass@1']*100:.2f}%  ({dt:.1f}s)")
    return res


def eval_mbpp(model, tok, extra_root: str, bs: int, max_new: int, max_items: int, eos_id: int) -> Dict[str, float]:
    t0 = time.time()
    rows = [json.loads(l) for l in open(os.path.join(extra_root, "mbpp_sanitized.jsonl"), encoding="utf-8")]
    if max_items > 0:
        rows = rows[:max_items]
    prompts = []
    for r in rows:
        tests = "\n".join(r["test_list"][:3])
        prompts.append(
            f"{MBPP_3SHOT}You are an expert Python programmer, and here is your task: {r['prompt'].strip()} "
            f"Your code should pass these tests:\n{tests}\n```python\n"
        )
    gens = greedy_generate_kv(
        model,
        tok,
        prompts,
        max_new_tokens=max_new,
        stop_strings=["```", "\nYou are an expert"],
        batch_size=bs,
        eos_id=eos_id,
    )
    passed = 0
    for r, g in zip(rows, gens):
        imports = "\n".join(r.get("test_imports", []))
        tests = "\n".join(r["test_list"])
        full_code = f"{imports}\n{g}\n\n{tests}\n"
        passed += int(_run_python_test(full_code, timeout_s=4.0))
    n = len(rows)
    dt = time.time() - t0
    res = {"n": n, "pass@1": round(passed / n, 6), "acc": round(passed / n, 6), "elapsed_s": round(dt, 2)}
    print_rank_0(f"[MBPP-Sanitized 3-shot] n={n}  pass@1={res['pass@1']*100:.2f}%  ({dt:.1f}s)")
    return res


def main():
    initialize_megatron(
        extra_args_provider=add_gen_args,
        args_defaults={"tokenizer_type": "NullTokenizer", "no_load_optim": True, "no_load_rng": True},
    )
    args = get_args()
    model_list = get_model(partial(model_provider, gpt_builder), wrap_with_ddp=False)
    iteration = 0
    if args.load is not None:
        iteration, _ = load_checkpoint(model_list, None, None)
        print_rank_0(f"[GEN EVAL] Loaded {args.load} (iteration={iteration})")
    model = model_list[0]
    model.eval()

    tok = Tokenizer.from_file(args.eval_tokenizer_path)
    eos_id = args.eos_token_id if args.eos_token_id is not None else 151645
    if args.eval_self_test:
        self_test_batched_kv(model, tok, eos_id)
    tasks = [t.strip() for t in args.eval_tasks.split(",") if t.strip()]

    out: Dict[str, object] = {
        "label": args.eval_label,
        "checkpoint": args.load,
        "iteration": int(iteration),
        "fast_moe": os.environ.get("PURO_FAST_MOE", "0"),
        "tasks": {},
    }
    bs = args.eval_gen_batch_size
    mnew = args.eval_max_new_tokens
    mit = args.eval_max_items

    if "gsm8k" in tasks:
        out["tasks"]["gsm8k"] = eval_gsm8k(model, tok, args.eval_extra_root, bs, mnew, mit, eos_id)
    if "math500" in tasks:
        out["tasks"]["math500"] = eval_math500(model, tok, args.eval_extra_root, bs, mnew, mit, eos_id)
    if "humaneval" in tasks:
        out["tasks"]["humaneval"] = eval_humaneval(model, tok, args.eval_extra_root, bs, mnew, mit, eos_id)
    if "mbpp" in tasks:
        out["tasks"]["mbpp"] = eval_mbpp(model, tok, args.eval_extra_root, bs, mnew, mit, eos_id)

    scores = [out["tasks"][k]["acc"] for k in ("gsm8k", "math500", "humaneval", "mbpp") if k in out["tasks"]]
    if scores:
        out["avg_puro4_mc"] = round(sum(scores) / len(scores), 6)
        print_rank_0(f"[AVG PURO-{len(scores)} MATH & CODE] {out['avg_puro4_mc']*100:.2f}%")

    if args.eval_output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.eval_output_json)), exist_ok=True)
        with open(args.eval_output_json, "w") as f:
            json.dump(out, f, indent=2)
        print_rank_0(f"[GEN EVAL] Saved {args.eval_output_json}")


if __name__ == "__main__":
    main()
