# S1 Throughput & Feasibility Report (H100)

Date: 2026-11-29  
Hardware: `llm-node01` (`dev` partition), NVIDIA H100 80GB HBM3, Driver 580.178.04  
Software: `~/venvs/puro` — PyTorch `2.14.0+cu130`, Transformer Engine `2.12.0`, FlashAttention `3.0.0b1`, Emerging-Optimizers `0.2.0`, Puro-Megatron (`a7b80e873`), no Apex.

Raw JSON measurements saved in this directory:
- `s1_layer_h100_mbs2_37410.json` / `s1_layer_h100_mbs4_37410.json` (Slurm job `37410`, `scripts/bench_s1_layer.py`)
- `s1_breakdown_h100_37415.json` (Slurm job `37415`, `scripts/bench_s1_breakdown.py`)
- `s1_gmm_ceiling_h100_37425.json` (Slurm job `37425`, `scripts/bench_s1_compiled_moe.py`)
- `s1_e2e_h100_37413.json` (Slurm job `37413`, `scripts/bench_s1_e2e.sbatch`, parsed by `scripts/parse_s1_e2e.py`)

---

## Executive Summary

1. **Puro-Megatron MoE + MuonH + BF16/FP8 works end-to-end** (`exit_code=0`, zero NaNs, clean loss drop on 2×H100 full 28-layer Puro-2B size). Memory overhead is modest (+6–11 GB on DP=2; projects to only +1.6–3.2 GB/GPU at production PP=2–4, DP=12–24 → fits RTX 5090 32 GB).
2. **Exact MLP FLOP share in Puro-2B is 54.05% (not 60%)**, per Puro-Megatron's theoretical FLOPs report (`1537.94 TFLOPs/microbatch` at `mbs=2, seq=4096`):
   - MLP (`fc1 + fc2`): **54.05%** (`831.23 TF`)
   - Attention linear (`QKV + Proj`): **18.02%** (`277.08 TF`)
   - Core GQA attention (`thd`, BF16): **12.01%** (`184.72 TF`)
   - LM Head (`vocab=151936`, BF16): **15.92%** (`244.92 TF`)
   - Consequence: replacing MLP with `16 × 768` experts gives theoretical total FLOP savings of **40.5% (`k=2`)**, **33.8% (`k=3`)**, and **27.0% (`k=4`)**. **`k=4` cannot reach 30% saving even at 100% ideal MoE efficiency.**
3. **CRITICAL FINDING — Stock `Puro-Megatron` (`TEGroupedMLP`, TE 2.12) is 1.50×–1.82× SLOWER than Dense end-to-end!**
   - Root cause: `transformer_engine.pytorch.module.grouped_linear.py` executes 20+ Python `for i in range(num_gemms)` loops per forward/backward, creating ~4.5–6.5 ms of fixed CPU launch/dispatch overhead per layer. As a result, `k=2`, `k=3`, and `k=4` all take virtually identical wall-clock time (`~2600 ms/iter` BF16, `~3130 ms/iter` FP8 vs Dense `1735 / 1759 ms/iter`).
   - Additionally, `MuonHyperball` optimizer step time increases 3.1× (`104 ms → 319 ms` on DP=2) due to running Newton-Schulz on 16× more MLP matrices (`896` vs `56`). On production `DP=12–24` with `32–64` microbatches/step this amortizes to `<1%`, but matters on small-GPU proxy runs.
4. **Hardware Ceiling (`torch._grouped_mm` & FP8 `torch._scaled_grouped_mm`) PROVES MoE IS Viable Once Launch Overhead Is Removed**:
   - PyTorch 2.14 native single-kernel `torch._grouped_mm` (BF16, GEMM+SwiGLU only) achieves **421–477 TFLOP/s (78%–88% of Dense TFLOP/s)** and **0.286×–0.322× Dense MLP time** at `k=2`.
   - Full BF16 MoE layer with `torch._grouped_mm` + compiled SwiGLU + naive PyTorch permute/unpermute achieves **1.93 ms (`0.564×` Dense, +23.6% est. model saving)** at `mbs=2` and **3.25 ms (`0.473×` Dense, +28.5% est. model saving)** at `mbs=4` — **2.5× faster than stock Megatron `TEGroupedMLP`**.
   - Native FP8 single-kernel `torch._scaled_grouped_mm` (GEMM only) reaches **728–817 TFLOP/s** (`113%–127%` of TE blockwise FP8 Dense's `644 TFLOP/s`!) whenever tokens per expert `per_e >= 2048` (`mbs=4` for `k=2,3,4`, or `mbs=2, k=4`), giving a **32.8%–42.1%** theoretical full-model saving ceiling. Below `per_e = 2048` (`mbs=2, k=2,3`), CUTLASS drops to `285–299 TFLOP/s`.
   - **RTX 5090 implication**: RTX 5090 has a 2.5× lower compute-to-bandwidth ridge point than H100 (FP8: `419 TF / 1.79 TB/s = 234` vs H100 `1979 / 3.35 = 591`), so memory-bound permute/small-GEMM ops will be *less* penalized relative to Dense on 5090 — **provided** we eliminate `TEGroupedLinear`'s Python launch loop (or verify whether TE 2.21 on 5090 fixes it).

---

## 1. Exact Theoretical FLOPs Breakdown (Puro-2B, `28L, H=2048, seq=4096, mbs=2`)

From Puro-Megatron's built-in `THEORETICAL FLOPS REPORT` (job `37413`):

| Architecture | Block Params | Total TFLOPs / mbs=2 | MLP TFLOPs | FLOP Saving vs Dense | Required MoE Layer Time (vs Dense) for ≥30% Net Saving |
|---|---:|---:|---:|---:|---:|
| Dense (`FFN=6144`) | 1.41B (2.03B total) | 1537.94 | 831.23 (54.05%) | 0.0% | 1.000× |
| MoE `16×768`, `k=2` | 2.47B (3.09B total) | 914.52 | 207.81 (22.72%) | **40.54%** | **≤ 0.445×** (rel TFLOP/s ≥ 56%) |
| MoE `16×768`, `k=3` | 2.47B (3.09B total) | 1018.42 | 311.71 (30.61%) | **33.78%** | **≤ 0.445×** (rel TFLOP/s ≥ 84%) |
| MoE `16×768`, `k=4` | 2.47B (3.09B total) | 1122.33 | 415.62 (37.03%) | **27.02%** | Impossible from MoE alone |

> Non-MLP ops (`706.71 TF` = `45.95%` of Dense) are fixed: `QKV+Proj = 277.08 TF (18.02%)`, `GQA core_attn = 184.72 TF (12.01%, stays BF16)`, `LM Head (152k vocab) = 244.92 TF (15.92%, stays BF16)`.

---

## 2. S1a: Stock Megatron Isolated Layer Benchmark (Job `37410`)

Single layer (`H=2048`, dense `FFN=6144`, `seq=4096`), forward + backward median of 30 iters on 1×H100:

### `MBS=2` (`T=8192` tokens, Puro-2B production microbatch size)

| Config | Prec | Fwd (ms) | Bwd (ms) | Total (ms) | TFLOP/s | Rel TFLOP/s | Layer Time vs Dense | Peak Mem (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_6144` | BF16 | 1.30 | 2.15 | **3.45** | 537.9 | 1.00 | 1.00× | 928 |
| `moe_16x768_k2` (`TEGroupedMLP`, natural) | BF16 | 2.49 | 2.77 | **5.26** | 88.2 | 0.16 | **1.52×** | 902 |
| `moe_16x768_k3` (`TEGroupedMLP`, natural) | BF16 | 2.50 | 2.79 | **5.29** | 131.5 | 0.24 | **1.53×** | 1101 |
| `moe_16x768_k4` (`TEGroupedMLP`, balanced) | BF16 | 3.21 | 3.62 | **6.95** | 133.4 | 0.25 | **2.02×** | 1301 |
| `moe_16x768_k2` (`SequentialMLP`) | BF16 | 5.05 | 5.84 | **10.90** | 42.6 | 0.08 | **3.16×** | 908 |
| `moe_8x1536_k1` (`TEGroupedMLP`, balanced) | BF16 | 2.61 | 2.71 | **5.32** | 87.2 | 0.16 | **1.54×** | 866 |
| `moe_32x384_k4` (`TEGroupedMLP`, balanced) | BF16 | 3.37 | 4.34 | **7.71** | 60.2 | 0.11 | **2.23×** | 1159 |
| `dense_6144` | FP8 | 1.24 | 1.83 | **3.08** | 603.3 | 1.00 | 1.00× | 1177 |
| `moe_16x768_k2` (`TEGroupedMLP`, natural) | FP8 | 3.42 | 3.45 | **6.87** | 67.5 | 0.11 | **2.23×** | 1075 |
| `moe_16x768_k3` (`TEGroupedMLP`, natural) | FP8 | 3.42 | 3.45 | **6.88** | 101.2 | 0.17 | **2.24×** | 1286 |
| `moe_16x768_k4` (`TEGroupedMLP`, balanced) | FP8 | 3.52 | 3.48 | **7.00** | 132.5 | 0.22 | **2.28×** | 1497 |
| `moe_16x768_k2` (`SequentialMLP`) | FP8 | 9.30 | 9.38 | **18.67** | 24.8 | 0.04 | **6.07×** | 1099 |
| `moe_8x1536_k1` (`TEGroupedMLP`, balanced) | FP8 | 3.00 | 2.65 | **5.64** | 82.2 | 0.14 | **1.83×** | 1000 |
| `moe_32x384_k4` (`TEGroupedMLP`, balanced) | FP8 | 4.46 | 5.09 | **9.54** | 48.6 | 0.08 | **3.10×** | 1370 |

### `MBS=4` (`T=16384` tokens)

| Config | Prec | Total (ms) | TFLOP/s | Rel TFLOP/s | Layer Time vs Dense |
|---|---|---:|---:|---:|---:|
| `dense_6144` | BF16 | **6.65** | 557.8 | 1.00 | 1.00× |
| `moe_16x768_k2` (`TEGroupedMLP`, natural) | BF16 | **5.49** | 168.9 | 0.30 | **0.83×** |
| `moe_16x768_k3` (`TEGroupedMLP`, natural) | BF16 | **6.34** | 219.6 | 0.39 | **0.95×** |
| `dense_6144` | FP8 | **5.82** | 637.2 | 1.00 | 1.00× |
| `moe_16x768_k2` (`TEGroupedMLP`, natural) | FP8 | **7.07** | 131.2 | 0.21 | **1.22×** |
| `moe_16x768_k3` (`TEGroupedMLP`, natural) | FP8 | **7.66** | 181.6 | 0.28 | **1.32×** |

---

## 3. Bottleneck Breakdown & Single-Kernel Hardware Ceiling (Jobs `37415`, `37425`)

### Stage breakdown of Megatron `TEGroupedMLP` (`16×768, k=2`, natural routing, `MBS=2`):
- **BF16 (`4.84 ms` total)**: `router=0.55 ms`, `dispatch+perm=0.54 ms`, `experts_fwd=0.96 ms`, `unperm=0.29 ms` (`fwd=2.33 ms`, `bwd=2.50 ms`).
- **FP8 (`6.45 ms` total)**: `router=0.61 ms`, `dispatch+perm=0.74 ms`, `experts_fwd=1.58 ms`, `unperm=0.34 ms` (`fwd=3.28 ms`, `bwd=3.17 ms`).
- Doubling `MBS` from `2` to `4` changes total time by only `+0.39 ms` (BF16: `4.84 → 5.23 ms`) / `+0.27 ms` (FP8: `6.45 → 6.72 ms`), proving it is almost entirely fixed CPU/dispatch overhead.

### Single-kernel PyTorch `torch._grouped_mm` & FP8 `torch._scaled_grouped_mm` ceiling (`16×768`):

| Kernel / Path | MBS | Prec | Total (ms) | TFLOP/s | Layer Time vs Dense | Est. Full-Model Saving (`54.05%` MLP) |
|---|---:|---|---:|---:|---:|---:|
| Dense MLP (`torch` BF16 / `TE` FP8) | 2 | BF16 / FP8 | 3.43 / 3.00 | 541 / 619 | 1.00× / 1.00× | 0.0% |
| `k=2` `torch._grouped_mm` GEMM+SwiGLU only | 2 | BF16 | **1.10** | 421.0 | **0.322×** | +36.7% (GEMM ceiling) |
| `k=2` Full MoE (naive perm + compiled SwiGLU + `_grouped_mm`) | 2 | BF16 | **1.93** | 239.9 | **0.564×** | **+23.6%** |
| `k=3` Full MoE (naive perm + compiled SwiGLU + `_grouped_mm`) | 2 | BF16 | **2.48** | 280.4 | **0.724×** | **+14.9%** |
| `k=4` Full MoE (naive perm + compiled SwiGLU + `_grouped_mm`) | 2 | BF16 | **3.07** | 302.5 | **0.894×** | **+5.7%** |
| `k=2` FP8 `_scaled_grouped_mm` GEMM only (`3×fwd`, `per_e=1024`) | 2 | FP8 | 1.63 (fwd 0.54) | 285.3 | 0.542× | +24.7% (small-M tile cliff) |
| `k=4` FP8 `_scaled_grouped_mm` GEMM only (`3×fwd`, `per_e=2048`) | 2 | FP8 | **1.24** (fwd 0.41) | **750.4** | **0.412×** | **+31.8%** (GEMM ceiling) |
| Dense MLP (`torch` BF16 / `TE` FP8) | 4 | BF16 / FP8 | 6.89 / 5.77 | 539 / 644 | 1.00× / 1.00× | 0.0% |
| `k=2` `torch._grouped_mm` GEMM+SwiGLU only | 4 | BF16 | **1.97** | 470.1 | **0.286×** | +38.6% (GEMM ceiling) |
| `k=2` Full MoE (naive perm + compiled SwiGLU + `_grouped_mm`) | 4 | BF16 | **3.25** | 285.1 | **0.473×** | **+28.5%** |
| `k=3` Full MoE (naive perm + compiled SwiGLU + `_grouped_mm`) | 4 | BF16 | **4.48** | 310.5 | **0.651×** | **+18.9%** |
| `k=2` FP8 `_scaled_grouped_mm` GEMM only (`3×fwd`, `per_e=2048`) | 4 | FP8 | **1.27** (fwd 0.43) | **728.3** | **0.221×** | **+42.1%** (GEMM ceiling) |
| `k=3` FP8 `_scaled_grouped_mm` GEMM only (`3×fwd`, `per_e=3072`) | 4 | FP8 | **1.80** (fwd 0.60) | **773.0** | **0.312×** | **+37.2%** (GEMM ceiling) |
| `k=4` FP8 `_scaled_grouped_mm` GEMM only (`3×fwd`, `per_e=4096`) | 4 | FP8 | **2.27** (fwd 0.76) | **817.0** | **0.394×** | **+32.8%** (GEMM ceiling) |

---

## 4. S1b: Full Puro-2B End-to-End Training Benchmark (Job `37413`, 2×H100)

`28L, H=2048, seq=4096, mbs=2, gbs=32` (8 grad-accum microbatches/step, `DP=2`, `MuonHyperball` + layerwise distributed optimizer, 12 steps, steady-state median of iters 4–12):

| Case | Prec | Block Params | Iter (ms) | vs Dense | TFLOP/s/GPU | Fwd (ms) | Bwd (ms) | Opt (ms) | Peak Mem (GB) | Loss (iter 12) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_bf16` | BF16 | 1.41B | **1734.8** | 1.00× | 443.3 | 546.3 | 1074.6 | 104.1 | 39.42 | 9.450 |
| `moe_16x768_k2_bf16` (balanced) | BF16 | 2.47B | **2610.0** | **1.50×** | 175.2 | 1129.5 | 1135.8 | 319.2 | 45.34 | 9.024 |
| `moe_16x768_k3_bf16` (balanced) | BF16 | 2.47B | **2596.1** | **1.50×** | 196.1 | 1117.7 | 1135.6 | 317.3 | 47.20 | 8.685 |
| `moe_16x768_k4_bf16` (balanced) | BF16 | 2.47B | **2607.0** | **1.50×** | 215.3 | 1123.5 | 1143.8 | 323.3 | 49.07 | 8.573 |
| `moe_16x768_k2_bf16_natural` | BF16 | 2.47B | **2979.7** | **1.72×** | 153.5 | 1243.7 | 1418.4 | 332.3 | 45.34 | **8.697** (val 8.657) |
| `dense_fp8` | FP8 | 1.41B | **1759.2** | 1.00× | 437.1 | 673.0 | 966.9 | 104.1 | 39.94 | 9.467 |
| `moe_16x768_k2_fp8` (balanced) | FP8 | 2.47B | **3132.4** | **1.78×** | 146.0 | 1430.6 | 1355.3 | 319.0 | 48.67 | 9.234 |
| `moe_16x768_k3_fp8` (balanced) | FP8 | 2.47B | **3194.5** | **1.82×** | 159.4 | 1443.9 | 1410.9 | 332.6 | 49.87 | 9.474 |
| `moe_16x768_k4_fp8` (balanced) | FP8 | 2.47B | **3121.4** | **1.77×** | 179.8 | 1424.6 | 1347.8 | 315.6 | 51.19 | 9.339 |

*(Note: `moe_16x768_k2_bf16_adamw` exited with an arg validation assertion because `--layerwise-optimizer-memory-balance` in `run_proxy.sh` requires an emerging optimizer; `MuonH` optimizer overhead is already directly isolated from the `Opt (ms)` column: `104.1 ms` Dense vs `319.2 ms` MoE = `+215 ms/step` on DP=2.)*

---

## 5. Key Actionable Takeaways for Next Steps

1. **Systems requirement for MoE**: Stock Megatron `TEGroupedMLP` (TE 2.12) cannot realize MoE FLOP savings at Puro-2B scale. To turn MoE FLOP reduction into real GPU-hour savings, we need either:
   - Integrating a single-kernel grouped GEMM (`torch._grouped_mm` / `torch._scaled_grouped_mm` or Triton/CUTLASS grouped GEMM + fused permute/unpermute, e.g., replacing `TEGroupedMLP` in `Puro-Megatron`), and/or
   - Verifying TE 2.21 on RTX 5090 (where the lower compute/bandwidth ratio also helps, and we must check whether `per_e >= 2048` / `8×1536` granularity avoids the FP8 small-M tile cliff).
2. **Expert configuration refinement**:
   - Drop `k=4` as a standalone 30% candidate (only 27.0% FLOP saving due to true 54.05% MLP share).
   - Focus quality experiments (E1) on **`k=2` (40.5% FLOP saving)** and **`k=3` (33.8% FLOP saving)**, and also consider **`8 experts × 1536` (`k=1, 2`)** vs `16 × 768` since fewer, wider experts double tokens-per-expert (`per_e`) and halve launch/MuonH matrix count!
3. **E0 proxy architecture audit** (discovered while comparing `PLAN.md` vs `references/resolved_0b17_author.yaml`):
   - `12L / 768H untied` puts **73.3% of params in embeddings** and **48.7% of FLOPs in the 152k LM head** (MLP is only 26.6%).
   - Author's `qwen3_0b17` (`28L / 512H / FFN=1536 / kv=64 / tied embeddings`, 173M total / 95M non-emb) reduces embedding share to 44.9% and comes with author-tuned MuonH hyperparameters (`lr=0.007, lr_mult=3, linear decay`). Recommend aligning E0/E1 with `qwen3_0b17` (or `12L/768H tied`) once the cluster tokenized dataset is ready.
