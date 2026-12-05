#!/usr/bin/env python3
"""Download & normalize all 9 remaining official Puro-2B benchmarks into eval_data/.

Combined with our existing 6 Reasoning/Knowledge benchmarks (arc_easy, arc_challenge,
hellaswag, piqa, winogrande, mmlu — plus lambada_openai & ceval), this gives 100%
coverage of Puro-2B's official 15-benchmark suite (arXiv:2608.27370, Avg15 = 57.81):
  - Reasoning & Knowledge (11):
      MMLU, MMLU-Pro, ARC-Challenge, ARC-Easy, BoolQ, CommonsenseQA,
      HellaSwag, PIQA, SocialIQA, WinoGrande, BBH
  - Math & Code (4):
      GSM8K, MATH (MATH-500), sanitized-MBPP, HumanEval
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
OUT_DIR = Path(os.environ.get("EVAL_DATA_DIR", os.path.expanduser("~/projects/puro/eval_data")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
api = HfApi(endpoint=ENDPOINT)


def dl(repo_id: str, filename: str) -> str:
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        endpoint=ENDPOINT,
    )


def save_jsonl(name: str, rows: list[dict]) -> None:
    p = OUT_DIR / name
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Saved {p} ({len(rows)} rows)", flush=True)


def main():
    # 1. BoolQ (validation: 3,270)
    print("[1/9] google/boolq...", flush=True)
    p = dl("google/boolq", "data/validation-00000-of-00001.parquet")
    rows = pq.read_table(p).to_pylist()
    save_jsonl("boolq.jsonl", [
        {"passage": r["passage"], "question": r["question"], "answer": bool(r["answer"])}
        for r in rows
    ])

    # 2. CommonsenseQA (validation: 1,221)
    print("[2/9] tau/commonsense_qa...", flush=True)
    p = dl("tau/commonsense_qa", "data/validation-00000-of-00001.parquet")
    rows = pq.read_table(p).to_pylist()
    save_jsonl("commonsense_qa.jsonl", [
        {
            "question": r["question"],
            "choices": r["choices"],
            "answerKey": r["answerKey"],
        }
        for r in rows
        if r.get("answerKey")
    ])

    # 3. SocialIQA (validation: 1,954)
    print("[3/9] lighteval/siqa...", flush=True)
    files = api.list_repo_files("lighteval/siqa", repo_type="dataset")
    val_f = [f for f in files if "validation" in f and f.endswith(".parquet")][0]
    p = dl("lighteval/siqa", val_f)
    rows = pq.read_table(p).to_pylist()
    save_jsonl("social_iqa.jsonl", [
        {
            "context": r["context"],
            "question": r["question"],
            "choices": [r["answerA"], r["answerB"], r["answerC"]],
            "label": int(r["label"]) - 1 if str(r["label"]) in {"1", "2", "3"} else int(r["label"]),
        }
        for r in rows
    ])

    # 4. MMLU-Pro (test: 12,032; plus validation for few-shot if needed)
    print("[4/9] TIGER-Lab/MMLU-Pro...", flush=True)
    p = dl("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet")
    rows = pq.read_table(p).to_pylist()
    save_jsonl("mmlu_pro.jsonl", [
        {
            "question": r["question"],
            "options": r["options"],
            "answer_index": int(r["answer_index"]),
            "category": r.get("category", ""),
        }
        for r in rows
    ])

    # 5. BBH (27 subtasks from lukaemon/bbh)
    print("[5/9] lukaemon/bbh (27 subtasks)...", flush=True)
    files = sorted([f for f in api.list_repo_files("lukaemon/bbh", repo_type="dataset") if f.endswith(".parquet")])
    bbh_rows = []
    for f in files:
        subtask = f.split("/")[0]
        p = dl("lukaemon/bbh", f)
        for r in pq.read_table(p).to_pylist():
            bbh_rows.append({"subtask": subtask, "input": r["input"], "target": str(r["target"])})
    save_jsonl("bbh.jsonl", bbh_rows)

    # 6. GSM8K (main test: 1,319)
    print("[6/9] openai/gsm8k...", flush=True)
    p = dl("openai/gsm8k", "main/test-00000-of-00001.parquet")
    rows = pq.read_table(p).to_pylist()
    save_jsonl("gsm8k.jsonl", [
        {"question": r["question"], "answer": r["answer"]}
        for r in rows
    ])

    # 7. MATH-500 (HuggingFaceH4/MATH-500: 500 problems)
    print("[7/9] HuggingFaceH4/MATH-500...", flush=True)
    p = dl("HuggingFaceH4/MATH-500", "test.jsonl")
    rows = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
    save_jsonl("math500.jsonl", [
        {
            "problem": r["problem"],
            "answer": str(r["answer"]),
            "subject": r.get("subject", ""),
            "level": r.get("level", 0),
        }
        for r in rows
    ])

    # 8. HumanEval (openai/openai_humaneval: 164 problems)
    print("[8/9] openai/openai_humaneval...", flush=True)
    p = dl("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet")
    rows = pq.read_table(p).to_pylist()
    save_jsonl("humaneval.jsonl", [
        {
            "task_id": r["task_id"],
            "prompt": r["prompt"],
            "test": r["test"],
            "entry_point": r["entry_point"],
        }
        for r in rows
    ])

    # 9. sanitized-MBPP (google-research-datasets/mbpp)
    print("[9/9] google-research-datasets/mbpp (sanitized)...", flush=True)
    files = api.list_repo_files("google-research-datasets/mbpp", repo_type="dataset")
    san_test = [f for f in files if "sanitized" in f and "test" in f and f.endswith(".parquet")]
    if not san_test:
        san_test = [f for f in files if "test" in f and f.endswith(".parquet")]
    p = dl("google-research-datasets/mbpp", san_test[0])
    rows = pq.read_table(p).to_pylist()
    save_jsonl("mbpp_sanitized.jsonl", [
        {
            "task_id": r.get("task_id"),
            "prompt": r.get("prompt", r.get("text", "")),
            "code": r.get("code", ""),
            "test_imports": r.get("test_imports", []),
            "test_list": r.get("test_list", []),
        }
        for r in rows
    ])

    print("ALL 9 PURO-15 BENCHMARKS DOWNLOADED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
