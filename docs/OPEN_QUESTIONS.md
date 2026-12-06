# 待确认问题

向助教 / Puro 作者确认。有答复后把结论写在对应条目下。

## 资源

1. ~~把 Puro 数据（HF `thu-pacman/Puro-2B`，约 727 GB）下载到集群共享存储。~~
   **已解决（2026-11-29）：** 吕凯风老师已将完整原始数据下载到 `/mnt/oss/datasets/puro-2b`（含 `phase1` 18 源、`phase2` 41 源及 tokenizer），并于 19:11 在 4 节点（Slurm job `37405`）上按作者提供的 `puro_150k_seq4097.zip` 脚本进行官方全量 tokenize + NPY 打包。
2. ~~论文中 0.17B–1.7B 阶梯实验的小模型配置。~~
   **部分解决（2026-11-29）：** 作者已在群内给出 `qwen3_0b17` 阶梯实验配置（归档于 `references/resolved_0b17_author.yaml`：28L/512H/FFN 1536/8 heads/8 kv_groups/kv_dim 64，`untie=false`，MuonH `lr=0.007, lr_mult=3`，linear decay，FP8 blockwise）。0.6B/1.7B 的超参如需精确对齐仍可进一步确认。
3. 数据筛选用的 Qwen3-0.6B 代理 checkpoint。
4. 15 个 benchmark 的 OpenCompass 评测配置。

## 技术

5. ~~FP8 blockwise 配方能否在 H100 上运行，还是只支持 RTX 5090？~~
   **已自行验证（2026-11-25）：能跑。** 极小模型上比 BF16 慢约 17%。
6. 5090 集群什么时候可用，能给多少卡时？
   - **补充（2026-11-29）：** 作者已给出 4090/5090 集群（CUDA 13.0）的 uv 建环境脚本，归档于 `references/install_megatron_uv_author.sh`（PyTorch 2.9.1+cu130 + TE 2.21 + FA 2.8.3 + Apex）。

## 评判标准

7. “算力”按什么计：5090 GPU 小时，还是 FLOPs？（题面表述为 `30% less compute` 且强调 `efficiently on RTX 5090 GPUs`，具体官方计费/计时细则仍可向助教二次确认）
8. 最终是否要求全量训练验证，还是代理实验加外推即可？（题面注明提供 RTX 5090 集群用于 Topic 1，实际全量运行配额待 5090 开放时确认）
9. ~~改架构（如 MoE）后总参数量变大，是否仍算“匹配 Puro-2B”？~~
   **已解决（2026-12-06，核对原始题面）：** 原始题面明确将 **MoE** 列为 Architecture 方向首位推荐（`Architecture: MoE, Attention Residuals, Engram, etc.`），未设总参数量上限，唯一硬约束是在 RTX 5090 上高效实现（`You must implement your proposed architecture efficiently on RTX 5090 GPUs`）；Data 方向同样首位点名 **RegMix**。完整要求与评分细则已归档于 [`docs/REQUIREMENTS_AND_RUBRIC.md`](REQUIREMENTS_AND_RUBRIC.md)。
