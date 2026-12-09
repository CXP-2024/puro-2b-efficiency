# Improving the Compute Efficiency of Puro-2B

课程项目（LLMs from Scratch, Fall 2026 — Speedrun Track, Topic 1）。

- **在线交互式项目导览（GitHub Pages）**：[https://changxunpan.com/puro-2b-efficiency/](https://changxunpan.com/puro-2b-efficiency/)（亦支持 [https://cxp-2024.github.io/puro-2b-efficiency/](https://cxp-2024.github.io/puro-2b-efficiency/) 自动跳转）
- **最新阶段报告（Sprint #7）**：[results/SPRINT7_REPORT.md](results/SPRINT7_REPORT.md)
- **完整时间线日志**：[docs/PROGRESS.md](docs/PROGRESS.md)

**目标**：在不低于 [Puro-2B](https://arxiv.org/abs/2608.27370) 官方 15 项下游基准均分（`57.81`）的前提下，将 RTX 5090 训练总算力压缩 **≥ 30%**（从 `22,514` 降至 `≤ 15,760` RTX 5090 GPU 小时）。

## 当前三级逐层累加方案（锁定官方 `1.4006T` 数据集）

| 方案层级 | 配置组合（逐级累加） | 预估 1.4T RTX 5090 卡时 | 相对基线节省 | 当前验证状态 |
|---|---|---:|---:|---|
| 官方基线 | Puro-2B Dense FP8 + 原版 Phase 1/2 (`PP=4`) | `22,514 H` | `0.0%` | 论文基线（15 项均分 `57.81`） |
| **Tier 1（默认方案）** | 单核融合 `FastGroupedMoE` (`k=3`, 全注意 `4-in-1`, `3D MuonH`, `scale=2.5`, `PP=4 7\|8\|8\|5`, BF16 LM Head) + Phase-1 `RegMix` + Phase-2 `Tail-55%` + 冻结路由 Soup | **`11,343 H`** | **`-49.6%`** | H100 真 2B 两阶段代理对照（`~14–17B` tok）实测 `35.64% > 35.28%` + 跨机 `<32 GB` 已验证 |
| **Tier 2（Puro-Next）** | 在 Tier 1 基础上升级为 `Shared+k2` + `Compact GPU Engram (PP=4)` + 原创 `25%` 难词稀疏 `MTP-1`（0 推理开销） | **`~10,600 H`** | **`-52.9%`** | `0.6B` Mix 6/6 高于随机（`MC-4 +56.6% rel`）+ 跨机 `PP=4` `31.15 GB < 32 GB` + 真 2B `@2,648` 未退火 `31.26%` |
| **Tier 3（Blackwell NVFP4）** | 在 Tier 2 基础上叠加 Blackwell 原生 `Hybrid 80% NVFP4 → 20% FP8` | **`~8,600 H`** | **`-61.8%`** | 配对门控精确 `0.00 pp` 已验证；待 5090 首日 500 步实测放行 |

> **实验规模与外推说明**：受 H100 预算限制，上述真 2B 对比为 `10.49B`（Phase 1）与 `~14–17B`（两阶段）代理对照，全部在原论文同款 15 项基准（`64,464` 题）上逐题实测完成。针对向全量 `1.4T` 外推的风险，已完成 `0.17B @ 220 TPP` / `0.6B @ 83.5 TPP` 高过训验证、4 尺度 Scaling Law 盲测真 2B（误差 `0.27%`）与全量 `439B` Phase-1 重复度审计（各域 `≤ 2.44×`）；正式 5090 训练可依托 `19.6 pp` 预算余量在 Phase-2 中途按需动态放宽截断比例（如 `Tail-70% ~ 75%`）。

## 文档与报告

- [docs/index.html](docs/index.html) / [docs/puro_overview.html](docs/puro_overview.html) — 交互式项目架构与实验导览页（已部署至 GitHub Pages）
- [docs/PLAN.md](docs/PLAN.md) — 整体技术路线、实验协议与里程碑
- [docs/PROGRESS.md](docs/PROGRESS.md) — 全程按日期倒序进展日志（Sprint #1–#7）
- [results/SPRINT7_REPORT.md](results/SPRINT7_REPORT.md) — Sprint #7 跨机 5090、25% 稀疏 MTP、融合 Triton AttnRes v2.1 与全注意真 2B 报告
- [docs/REQUIREMENTS_AND_RUBRIC.md](docs/REQUIREMENTS_AND_RUBRIC.md) — Topic 1 任务要求与约束
- [docs/OPEN_QUESTIONS.md](docs/OPEN_QUESTIONS.md) — 待确认问题记录

## 目录结构

```text
docs/       项目计划、进度日志与 GitHub Pages 交互式导览页
fast_moe/   单核融合 FastGroupedMoE、3D MuonH、Engram、25% 难词稀疏 MTP、融合 Triton AttnRes、NVFP4 仿真
patches/    面向 Puro-Megatron 的完整纯净补丁（fast_moe_puro_megatron.patch）
configs/    代理与生产实验配置
scripts/    集群训练、15-Benchmark 评测、跨机 5090 预检与画图脚本
results/    全部阶段报告、Official Puro-15 JSON、跨机系统汇总与配图（不含 checkpoint）
```

## 上游仓库与数据集

- 训练代码：[thu-pacman/Puro-Megatron](https://github.com/thu-pacman/Puro-Megatron)（基于 Megatron-LM `core_v0.16.0`）
- 数据：[thu-pacman/Puro-2B](https://huggingface.co/datasets/thu-pacman/Puro-2B)
- 模型：[thu-pacman/Puro-2B-Base](https://huggingface.co/thu-pacman/Puro-2B-Base)
