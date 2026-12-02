#!/usr/bin/env python3
"""Sprint #2 Track E2-Nemotron: 10-Domain RegMix on FULL puro-combined-20261201 Phase 1 (458.9B tok).

Covers ALL 6 Public + 4 Nemotron semantic domains (zero-copy mmap, immune to metadata.json shuffle):
  Public (44.68%):   pub_en_web_edu, pub_synthetic_edu, pub_zh_web_edu, pub_math, pub_code, pub_academic_arxiv
  Nemotron (55.32%): nem_hq_web, nem_hq_synth, nem_math_4plus, nem_synth_code
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regmix_phase1 import FastDownstreamMiniEval, Qwen3ProxyLM, fit_ridge


class Nemotron10DataPool:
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
        self.domains: List[str] = list(self.dmap["domains"])
        self.w_natural = np.array(
            [self.dmap["natural_phase1_weights"][d] for d in self.domains], dtype=np.float64
        )
        self.w_natural /= self.w_natural.sum()
        self.target_puro15 = np.array(
            [self.dmap["target_puro15_weights"][d] for d in self.domains], dtype=np.float64
        )
        self.target_puro15 /= self.target_puro15.sum()
        self.target_balanced = np.ones(len(self.domains), dtype=np.float64) / len(self.domains)

        self.train_dir = train_dir
        with open(os.path.join(train_dir, "metadata.json")) as f:
            tmeta = json.load(f)
        # Sort shards strictly by pacdata_XXXXXXX path per source prefix (invariant to metadata shuffle)
        src_train_files = {
            "shards": sorted([p for p in tmeta["file_list"] if p.startswith("shards/")]),
            "nemotron": sorted([p for p in tmeta["file_list"] if p.startswith("nemotron/")]),
        }
        self.domain_files: Dict[str, List[str]] = {}
        for d in self.domains:
            src = self.dmap["domain_source"][d]
            flist = src_train_files[src]
            files = []
            for lo, hi in self.dmap["train_shard_ranges"][d]:
                lo_c = max(0, int(lo))
                hi_c = min(len(flist), int(hi))
                files.extend(flist[lo_c:hi_c])
            assert len(files) >= 40, f"Domain {d} has only {len(files)} shards!"
            self.domain_files[d] = files

        self._mmap_cache: Dict[str, np.ndarray] = {}

        # Load validation shards sorted by pacdata ID per source prefix
        with open(os.path.join(valid_dir, "metadata.json")) as f:
            vmeta = json.load(f)
        src_valid = {}
        for src in ("shards", "nemotron"):
            vfiles = sorted([p for p in vmeta["file_list"] if p.startswith(f"{src}/")])
            varrs = [np.load(os.path.join(valid_dir, rel), mmap_mode="r") for rel in vfiles]
            vcum = np.cumsum([0] + [len(a) for a in varrs])
            src_valid[src] = (varrs, vcum, int(vcum[-1]))

        self.val_chunks: Dict[str, torch.Tensor] = {}
        for d in self.domains:
            src = self.dmap["domain_source"][d]
            varrs, vcum, total_vrows = src_valid[src]
            pool_rows = []
            for lo, hi in self.dmap["valid_row_ranges"][d]:
                pool_rows.extend(range(max(0, int(lo)), min(total_vrows, int(hi))))
            step = max(1, len(pool_rows) // val_chunks_per_domain)
            chosen = pool_rows[::step][:val_chunks_per_domain]
            buf = np.empty((len(chosen), seq_len + 1), dtype=np.int64)
            for j, gidx in enumerate(chosen):
                si = int(np.searchsorted(vcum, gidx, side="right") - 1)
                row = varrs[si][gidx - int(vcum[si])]
                buf[j] = row[: seq_len + 1].astype(np.int64)
            self.val_chunks[d] = torch.from_numpy(buf)

    def _get_shard(self, rel_path: str) -> np.ndarray:
        arr = self._mmap_cache.get(rel_path)
        if arr is None:
            if len(self._mmap_cache) > 512:
                for k in list(self._mmap_cache.keys())[:128]:
                    del self._mmap_cache[k]
            arr = np.load(os.path.join(self.train_dir, rel_path), mmap_mode="r")
            self._mmap_cache[rel_path] = arr
        return arr

    def sample_batch(
        self,
        weights: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
        active_files: Dict[str, List[str]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dom_ids = rng.choice(len(self.domains), size=batch_size, p=weights)
        out = np.empty((batch_size, self.seq_len + 1), dtype=np.int64)
        max_off = 4096 - self.seq_len
        for i, di in enumerate(dom_ids):
            d = self.domains[di]
            pool = active_files[d]
            rel = pool[int(rng.integers(0, len(pool)))]
            arr = self._get_shard(rel)
            r = int(rng.integers(0, len(arr)))
            off = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
            out[i] = arr[r, off : off + self.seq_len + 1]
        return torch.from_numpy(out[:, :-1]), torch.from_numpy(out[:, 1:])


def build_sweep_mixtures(pool: Nemotron10DataPool, num_mixtures: int = 32, seed: int = 2027):
    rng = np.random.default_rng(seed)
    D = len(pool.domains)
    mixes = []
    mixes.append(("natural_phase1_combined", pool.w_natural.copy()))
    mixes.append(("uniform_10dom", np.ones(D, dtype=np.float64) / D))
    # 10 corner-heavy anchors (0.46 on domain d, 0.06 on each other)
    for d_idx, d_name in enumerate(pool.domains):
        w = np.full(D, 0.06, dtype=np.float64)
        w[d_idx] = 0.46
        mixes.append((f"anchor_{d_name}", w / w.sum()))
    rem = num_mixtures - len(mixes)
    for k in range(rem):
        alpha = 1.0 if k < rem // 2 else 0.5
        w = rng.dirichlet(np.full(D, alpha))
        w = np.clip(w, 0.015, 1.0)
        w = w / w.sum()
        mixes.append((f"dir_{alpha:.1f}_{k:02d}", w))
    return mixes


@torch.no_grad()
def eval_val_domains(model: Qwen3ProxyLM, pool: Nemotron10DataPool, device: torch.device, batch_size: int = 32):
    model.eval()
    res = {}
    for d in pool.domains:
        data = pool.val_chunks[d]
        tot_loss, n_b = 0.0, 0
        for i in range(0, len(data), batch_size):
            chunk = data[i : i + batch_size].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model.forward_loss_chunked(chunk[:, :-1], chunk[:, 1:], chunk_tokens=4096)
            tot_loss += float(loss.item()) * len(chunk)
            n_b += len(chunk)
        res[d] = round(tot_loss / max(1, n_b), 6)
    vals = np.array([res[d] for d in pool.domains], dtype=np.float64)
    res["balanced_mean"] = round(float(np.dot(vals, pool.target_balanced)), 6)
    res["puro15_weighted"] = round(float(np.dot(vals, pool.target_puro15)), 6)
    res["natural_weighted"] = round(float(np.dot(vals, pool.w_natural)), 6)
    return res


def train_single_mixture(
    name: str,
    weights: np.ndarray,
    pool: Nemotron10DataPool,
    mini_eval: FastDownstreamMiniEval,
    tokens: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    seed: int,
    device: torch.device,
    eval_every_tokens: Optional[int] = None,
    use_compile: bool = True,
):
    t0 = time.time()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = Qwen3ProxyLM(max_seq_len=seq_len).to(device)
    if use_compile:
        for bi in range(len(model.blocks)):
            model.blocks[bi] = torch.compile(model.blocks[bi])

    decay_params = [p for _, p in model.named_parameters() if p.dim() >= 2]
    nodecay_params = [p for _, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    tokens_per_step = batch_size * seq_len
    total_steps = max(1, tokens // tokens_per_step)
    warmup_steps = max(10, int(0.05 * total_steps))
    min_lr = lr * 0.1

    rng = np.random.default_rng(seed + 1000)
    active_files = {}
    for d in pool.domains:
        all_f = pool.domain_files[d]
        k = min(40, len(all_f))
        idxs = rng.choice(len(all_f), size=k, replace=False)
        active_files[d] = [all_f[int(i)] for i in idxs]

    eval_every_steps = max(1, eval_every_tokens // tokens_per_step) if eval_every_tokens else total_steps + 1
    trajectory = []

    model.train()
    for step in range(1, total_steps + 1):
        if step <= warmup_steps:
            cur_lr = lr * step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x_cpu, y_cpu = pool.sample_batch(weights, batch_size, rng, active_files)
        x = x_cpu.to(device, non_blocking=True)
        y = y_cpu.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.forward_loss_chunked(x, y, chunk_tokens=4096)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 50:
            dt50 = time.time() - t0
            tps = (50 * tokens_per_step) / max(dt50, 1e-6)
            print(f"  [{name}] step 50/{total_steps} | loss={loss.item():.4f} | {tps/1e3:.1f}k tok/s", flush=True)

        if step % eval_every_steps == 0 and step < total_steps:
            v_mid = eval_val_domains(model, pool, device)
            trajectory.append({"step": step, "tokens": step * tokens_per_step, "val": v_mid})
            model.train()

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
        "weights": {d: round(float(weights[i]), 6) for i, d in enumerate(pool.domains)},
        "tokens": int(total_steps * tokens_per_step),
        "steps": int(total_steps),
        "elapsed_s": round(elapsed, 2),
        "val_loss": val_final,
        "downstream": ds_final,
        "trajectory": trajectory,
    }


def _design_matrix(W: np.ndarray) -> np.ndarray:
    return np.concatenate([np.ones((len(W), 1)), W, np.log(np.clip(W, 1e-4, 1.0))], axis=1)


def loocv_ridge(W: np.ndarray, y: np.ndarray, lam_grid=(0.1, 0.5, 1.0, 2.5, 5.0, 10.0)):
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
        rx, rp = np.argsort(np.argsort(y)), np.argsort(np.argsort(preds))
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
    domains: List[str],
    domain_betas: Dict[str, np.ndarray],
    target_weights: np.ndarray,
    min_w: float = 0.02,
    n_candidates: int = 300_000,
    seed: int = 123,
):
    D = len(domains)
    rng = np.random.default_rng(seed)
    cands = []
    for alpha in (0.3, 0.7, 1.5, 3.0):
        c = rng.dirichlet(np.full(D, alpha), size=n_candidates // 4)
        c = min_w + (1.0 - D * min_w) * c
        cands.append(c)
    W_cand = np.vstack(cands)
    B_mat = np.stack([domain_betas[d] for d in domains], axis=1)
    obj = (_design_matrix(W_cand) @ B_mat) @ target_weights
    bi = int(np.argmin(obj))
    best_w, best_obj = W_cand[bi].copy(), float(obj[bi])

    for step_scale in (0.05, 0.02, 0.005):
        pert = best_w + rng.normal(0.0, step_scale, size=(25_000, D))
        pert = np.clip(pert, min_w, 1.0)
        pert = pert / pert.sum(axis=1, keepdims=True)
        pert = np.maximum(pert, min_w)
        pert = pert / pert.sum(axis=1, keepdims=True)
        obj_p = (_design_matrix(pert) @ B_mat) @ target_weights
        bi = int(np.argmin(obj_p))
        if float(obj_p[bi]) < best_obj:
            best_obj = float(obj_p[bi])
            best_w = pert[bi].copy()

    x_best = _design_matrix(best_w[None, :])
    pred_per_dom = {d: round(float((x_best @ domain_betas[d])[0]), 5) for d in domains}
    return best_w, round(best_obj, 5), pred_per_dom


def run_analysis(domain_map_path: str, out_dir: str):
    with open(domain_map_path) as f:
        dmap = json.load(f)
    domains = list(dmap["domains"])
    w_nat = np.array([dmap["natural_phase1_weights"][d] for d in domains], dtype=np.float64)
    w_nat /= w_nat.sum()
    t_p15 = np.array([dmap["target_puro15_weights"][d] for d in domains], dtype=np.float64)
    t_p15 /= t_p15.sum()
    t_bal = np.ones(len(domains), dtype=np.float64) / len(domains)

    runs = []
    for fn in sorted(os.listdir(out_dir)):
        if fn.startswith("sweep_") and fn.endswith(".json"):
            with open(os.path.join(out_dir, fn)) as f:
                runs.append(json.load(f))
    if len(runs) < 12:
        raise RuntimeError(f"Need >=12 sweep runs in {out_dir}, found {len(runs)}")

    W = np.array([[r["weights"][d] for d in domains] for r in runs], dtype=np.float64)
    domain_fits, domain_betas = {}, {}
    print(f"=== 10-Domain Nemotron-Inclusive RegMix Analysis ({len(runs)} Proxy Runs) ===")
    for d in domains:
        y = np.array([r["val_loss"][d] for r in runs], dtype=np.float64)
        fit = loocv_ridge(W, y)
        domain_betas[d] = fit.pop("beta")
        domain_fits[d] = fit
        print(
            f"  Domain {d:20s} | LOOCV R^2={fit['loocv_r2']:.4f} | "
            f"Spearman={fit['loocv_spearman']:.4f} | MAE={fit['loocv_mae']:.5f} (lam={fit['lam']})"
        )

    y_bal = np.array([r["val_loss"]["balanced_mean"] for r in runs], dtype=np.float64)
    y_p15 = np.array([r["val_loss"]["puro15_weighted"] for r in runs], dtype=np.float64)
    fit_bal = loocv_ridge(W, y_bal); fit_bal.pop("beta")
    fit_p15 = loocv_ridge(W, y_p15); fit_p15.pop("beta")
    print(f"  Aggregate balanced_mean | LOOCV R^2={fit_bal['loocv_r2']:.4f} | Spearman={fit_bal['loocv_spearman']:.4f}")
    print(f"  Aggregate puro15_weight | LOOCV R^2={fit_p15['loocv_r2']:.4f} | Spearman={fit_p15['loocv_spearman']:.4f}")

    w_bal, pred_bal, pred_bal_doms = optimize_simplex_mixture(domains, domain_betas, t_bal)
    w_p15, pred_p15, pred_p15_doms = optimize_simplex_mixture(domains, domain_betas, t_p15)

    nat_run = next((r for r in runs if "natural" in r["name"]), runs[0])
    print("\n=== Optimal 10-Domain RegMix Mixtures (Public + Nemotron) ===")
    print("  Domain               | Natural | RegMix-Bal | RegMix-Puro15")
    for i, d in enumerate(domains):
        print(f"  {d:20s} | {w_nat[i]*100:6.2f}% | {w_bal[i]*100:9.2f}% | {w_p15[i]*100:12.2f}%")

    summary = {
        "dataset_release": dmap.get("dataset_release", "puro-combined-20261201"),
        "num_runs": len(runs),
        "domains": domains,
        "natural_weights": {d: round(float(w_nat[i]), 5) for i, d in enumerate(domains)},
        "target_puro15_weights": {d: round(float(t_p15[i]), 5) for i, d in enumerate(domains)},
        "domain_loocv": domain_fits,
        "aggregate_loocv": {"balanced_mean": fit_bal, "puro15_weighted": fit_p15},
        "optimal_mixtures": {
            "regmix_balanced": {
                "weights": {d: round(float(w_bal[i]), 5) for i, d in enumerate(domains)},
                "predicted_objective": pred_bal,
                "predicted_per_domain": pred_bal_doms,
            },
            "regmix_puro15": {
                "weights": {d: round(float(w_p15[i]), 5) for i, d in enumerate(domains)},
                "predicted_objective": pred_p15,
                "predicted_per_domain": pred_p15_doms,
            },
        },
        "observed_natural": nat_run,
        "all_runs": runs,
    }
    out_json = os.path.join(out_dir, "regmix_nemotron10_analysis.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[ANALYZE] Saved {out_json}")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sanity", "sweep", "analyze", "verify"], required=True)
    p.add_argument("--domain-map", default="results/phase1_nemotron10_domain_map.json")
    p.add_argument("--out-dir", default="results/regmix_nemotron10")
    p.add_argument("--num-mixtures", type=int, default=32)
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
        run_analysis(args.domain_map, args.out_dir)
        return

    pool = Nemotron10DataPool(args.domain_map, seq_len=args.seq_len)
    if args.mode == "sanity":
        print("Sanity PASS! Domains:", len(pool.domains))
        for d in pool.domains:
            print(f"  {d:20s} train_shards={len(pool.domain_files[d]):5d} val_chunks={tuple(pool.val_chunks[d].shape)}")
        return

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    mini_eval = FastDownstreamMiniEval()

    if args.mode == "sweep":
        mixes = build_sweep_mixtures(pool, args.num_mixtures)
        my_indices = [i for i in range(len(mixes)) if i % args.num_workers == args.worker_id]
        print(f"[SWEEP worker {args.worker_id}/{args.num_workers}] {len(my_indices)}/{len(mixes)} mixes", flush=True)
        for idx in my_indices:
            name, w = mixes[idx]
            out_path = os.path.join(args.out_dir, f"sweep_{idx:02d}_{name}.json")
            if os.path.exists(out_path):
                print(f"  [SKIP] {out_path}", flush=True)
                continue
            res = train_single_mixture(
                name, w, pool, mini_eval, args.tokens_per_run, args.batch_size, args.seq_len, args.lr, 42, device,
                use_compile=not args.no_compile,
            )
            res["mix_idx"] = idx
            with open(out_path, "w") as f:
                json.dump(res, f, indent=2)

    elif args.mode == "verify":
        with open(os.path.join(args.out_dir, "regmix_nemotron10_analysis.json")) as f:
            analysis = json.load(f)
        opt_bal = np.array([analysis["optimal_mixtures"]["regmix_balanced"]["weights"][d] for d in pool.domains])
        opt_p15 = np.array([analysis["optimal_mixtures"]["regmix_puro15"]["weights"][d] for d in pool.domains])
        verify_list = [
            ("verify_natural_combined", pool.w_natural / pool.w_natural.sum()),
            ("verify_regmix_balanced", opt_bal / opt_bal.sum()),
            ("verify_regmix_puro15", opt_p15 / opt_p15.sum()),
        ]
        my_indices = [i for i in range(len(verify_list)) if i % args.num_workers == args.worker_id]
        for idx in my_indices:
            name, w = verify_list[idx]
            out_path = os.path.join(args.out_dir, f"{name}.json")
            if os.path.exists(out_path):
                print(f"  [SKIP] {out_path}", flush=True)
                continue
            res = train_single_mixture(
                name, w, pool, mini_eval, args.verify_tokens, args.batch_size, args.seq_len, args.lr, 100, device,
                eval_every_tokens=25_000_000, use_compile=not args.no_compile,
            )
            with open(out_path, "w") as f:
                json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
