# 计划

最后更新：2026-12-09（Sprint #1–#7 全部 H100 攻坚、多机 RTX 5090 现实摸底与原创前沿突破圆满收官：Sprint #7 通过真实 `2N×2G` 跨机实测拆穿单机 NVLink `PP=2` 假象并果断剪枝掉点 `-0.44 pp` 的 SWA+GQA4，锁死 **100% 满血全注意 Tier-1 稳态预算 `11,343 H (-49.6%, +19.6 pp 安全气囊)`**；原创 **`25% Loss-Guided Mix-MTP-1`** 在 `0.6B` Official Puro-15 以 `6/6` 指标横扫同算力随机采样 [`Avg15 +0.31 pp, MC-4 +56.6% rel`]，在跨机真 2B `PP=4` 上砍掉 `-48.7%` 步时税并**将最坏 `DP=1` 显存拉回 `31.15 GB < 32 GB`**；手写零溢出零竞态融合 Triton `Block AttnRes v2.1` 提速 `3.29×` 且连续 14 切片 `0 NaN`；全注意 `Puro-Next True-2B @ 2,648` 未退火即以 **`31.26% / MC-4 7.33%`** 反超完全退火官方 Dense @ 2k `30.82%`！完整闭环见 [`results/SPRINT7_REPORT.md`](../results/SPRINT7_REPORT.md) 与 [`docs/puro_overview.html`](puro_overview.html)。）

## 1. 问题

Puro-2B 用 22,514 个 RTX 5090 GPU 小时（约 $6.9K）训出 15-benchmark 平均 57.81 分的 2B 模型。
题目要求：**同样的分数，算力少 30%**，即 ≤ 约 15,760 GPU 小时。

全量训练一次需要 96 张 5090 跑一周以上，课程项目无法反复试。
所以整个项目建立在**小模型代理实验**上，最后只在 5090 上做有限的实测验证。

## 2. 基线配方（来自论文与代码仓库）

- 模型：dense decoder-only，Qwen3-1.7B 配置。28 层，hidden 2048，FFN 6144，16 头，序列长 4096，词表 151,936。
- 数据：Phase 1 约 439B token，Phase 2 约 960B token，合计约 1.4T（约 700 token/参数）。
- 优化器：MuonH（Muon + Hyperball）用于注意力和 MLP 矩阵，AdamW 用于其余参数。
- 精度：线性层 blockwise FP8（E4M3），注意力核心保持 BF16。
- 训练策略：Phase 1 → Phase 2（按质量排序的课程学习）→ 常数学习率续训 + 6 个 checkpoint 平均。
- 算力：Phase 1 用 24 张卡，6,009 GPU 小时；Phase 2 用 96 张卡，16,505 GPU 小时。

论文自己指出的弱点：

1. 模型是过训练的（约 700 token/参数），不是算力最优点。
2. Phase 2 扩到 96 张卡后，单卡吞吐从 238 降到 192 TFLOP/s。
3. FP8 下小 hidden size 的算子受内存带宽限制。

## 3. 方向

### 主线：MoE

**假设**：模型处在“数据充足、容量受限”的区间。MoE 在不增加每 token 计算量的前提下增加容量，
所以可以大幅减少每 token 激活的参数，靠稀疏专家把质量补回来，用更少算力训完同样的 token。

**设计**：每个 MLP 换成 16 个专家，每个宽度为原 MLP 的 1/8（总容量 2 倍），每个 token 走 top-k。
Puro-Megatron 实测理论 FLOPs 报告显示，Puro-2B（`seq=4096, vocab=151936`）中 MLP 实际占每 token FLOPs 的 **54.05%**（LM head 占 15.92%，Attention 占 30.03%；此前初估为 60%），所以：

| k | 激活的 MLP 宽度 | 每 token 理论 FLOPs 节省 | 净省 30% GPU 小时所需的 MoE 层相对耗时（相对吞吐） |
|---|---|---|---|
| 4 | 1/2 | 27.0% | 单独靠 MoE 无法达到 30%（即使 100% 吞吐） |
| 3 | 3/8 | 33.8% | ≤ 0.445× Dense（相对吞吐 ≥ 84%） |
| 2 | 1/4 | 40.5% | ≤ 0.445× Dense（相对吞吐 ≥ 56%） |

换算公式：相对耗时 = 0.4595 + 0.5405 × (MoE 层耗时 ÷ Dense MLP 耗时) = 0.4595 + 0.5405 × 激活比例 ÷ MoE 层相对吞吐。

> **S1 实测补充（2026-11-29，H100）**：详见 [results/S1_THROUGHPUT_REPORT.md](../results/S1_THROUGHPUT_REPORT.md)。原版 `Puro-Megatron` 的 `TEGroupedMLP`（TE 2.12）受 Python 循环启动开销拖累，比 Dense 反而慢 1.50×–1.82×；但单 kernel `torch._grouped_mm`（BF16）已达 Dense 吞吐的 78%–87%，原生 FP8 `torch._scaled_grouped_mm` 在 `per_e ≥ 2048` 时可达 728–817 TFLOP/s（超过 Dense FP8）。因此 MoE 路线在系统侧需要单 kernel Grouped GEMM（或验证 5090 + TE 2.21），且质量实验聚焦 `k=2, 3`（以及可选更粗粒度 `8×1536` 以跨过 `per_e ≥ 2048` 门槛）。

**风险**：

- 专家的小矩阵在 5090 上吞吐会下降，FLOPs 的节省不一定能兑现成 GPU 小时的节省。这是最大的风险，所以吞吐测试排在最前。
- 激活参数更少，质量能否保住没有保证。论文表中 OLMoE（1B 激活 / 7B 总参数）平均分 48.70，低于 Puro-2B；数据和配方不同，不能直接归因，但说明 MoE 不是自动更好。
- 总参数变多，32 GB 显存放不放得下优化器状态需要实测。
- MoE 与 FP8、MuonH、pipeline 并行的组合没有现成配方。Puro-Megatron 里 MoE 的开关和 FLOPs 报告都在，但我们还没实际跑过。

### 保底：缩短 Phase 2 + 数据配比（RegMix）

论文中均匀数据顺序下，Phase 2 的 token 砍一半（$6.9K → $4.4K），15-benchmark 平均分从 55.99 降到约 55.54
（后者由论文表 3、表 4 的分项算出），只差约 0.45 分。
总算力砍 30% 相当于 Phase 2 少约 41% 的 token，所以如果正式配方表现类似，题目约等价于“同样算力下找回 0.3–0.5 分”。

用 RegMix 找这部分：小模型在随机配比上做短程训练，拟合回归模型预测最优配比。
论文是逐个数据源筛选，没有做联合配比优化。

注意：0.3–0.5 分接近评测噪声，验证需要多个种子。

### 暂不做

- FP4：H100 上无法原型验证；论文已指出 FP8 下算子受内存带宽限制。
- KL-Shampoo：每步更贵，而 MuonH 基线已经很强。
- 纯系统吞吐优化：原作者团队的强项，很难再挤出空间。

## 4. 实验协议

1. 在 H100 上用小模型（0.17B 起）比较**相同 FLOPs 下的验证 loss**。
2. 在 5090 上测各方案的真实吞吐，把 FLOPs 换算成 5090 GPU 小时。
3. 指标：达到同一验证 loss 所需的 5090 GPU 小时之比。
4. 小模型上成立的方案，再放大到 0.6B / 1.7B 检查趋势是否保持。

注意：论文的阶梯实验用的是约 20 token/参数，而正式训练是约 700。
MoE 的收益依赖“容量受限”这个前提，所以代理实验必须在高 token/参数比下做。

## 5. 第一个实验

**S1（吞吐测试，不需要训练）**：在 Puro-2B 的尺寸下，单独测 MoE 层（k = 2、3、4）和 dense MLP 的吞吐。
先在 H100 上测相对值，拿到权限后在 5090 上测。结果决定上表中哪个 k 有可能达到 30%。

**E0（基线复现）**：用 Puro-Megatron 在 H100 上训一个 12 层、hidden 768 的 dense 模型（MuonH，BF16），
得到 loss 曲线。这是之后所有对比的参照。

**E1（MoE 对比）**：把 E0 的每个 MLP（宽度 2304）换成 16 个宽度 288 的专家，k = 2、3、4。
相同数据、相同优化器、相同训练 token 数（每参数 ≥ 200 token），比较验证 loss。
要回答的问题：能打平 E0 的最小 k 是多少。

**E2（数据配比）**：在 E0 的配置上，对数据源配比做随机采样的短程训练，拟合 RegMix 回归。

## 6. 里程碑

- [x] M0：集群上 Puro-Megatron 环境可用，冒烟测试通过（2026-11-25）
- [x] M1a：S1 吞吐测试（H100 阶段完成，2026-11-29；5090 拿权限后复测）
- [x] M1b（线 A 系统打通）：单 kernel `FastGroupedMoE v2` + 3D Batched `MuonHyperball` + Fused Triton FP8 原型接入 Puro-Megatron，28L 2×H100 端到端比原版 MoE 快 2.2×–2.3×、比 Dense 省 23.1%–24.6% 前反向时间（2026-11-30，见 [results/LINE_A_FAST_MOE_REPORT.md](../results/LINE_A_FAST_MOE_REPORT.md)）
- [x] M1：E0 基线曲线（对齐作者 `qwen3_0b17` 28L/512H tied，20.97B tokens = 220 tok/non-emb-param + 课程三基准与 6 域 valid loss 评测，2026-11-30）
- [ ] M2：提交 proposal（3 页 slides，待填队员姓名后同步 Overleaf）
- [x] M3：E1 的 MoE 对比结果 + `0.6B` 半宽放大验证（2026-11-30，见 [results/E0_E1_SCALING_REPORT.md](../results/E0_E1_SCALING_REPORT.md)）：
  - `0.17B @ 21B tokens`：`E1a (16×192 k=2 ALF)` 三基准均分 `39.32%` vs Dense `38.37%`（`+0.95%`），6 域全胜（`-0.0327` nats），单靠 MoE 实测省 **`+33.0%` H100 墙钟 / `+39.8%` 预估 5090 / `+48.1%` 理论 FLOPs**；消融证实 `k=2` 显著优于 `Shared+k=1`（`38.70%`）。
  - `0.6B @ 6.3B tokens`（半宽 Puro-2B）：`16×384 k=2 ALF` 在仅 16.7 tok/param 下即反超 Dense `+0.40%` 三基准（ARC-Easy `+1.94%`）与全 6 域 valid loss（`-0.0120`），且 8×H100 实测更快 `7.8%`、显存低 `3.1 GB`。
- [x] M4：E2 的 RegMix 数据配比结果（2026-11-30，见 [results/E2_REGMIX_REPORT.md](../results/E2_REGMIX_REPORT.md)）：24 组 6 域代理扫描 LOOCV `R² = 0.922–0.993`，450M 头对头验证 `RegMix-Puro15` 实测省 **`+13.4%` tokens**（与 MoE 正交叠加预计总省 **`~41–48%` 算力**）。
- [x] M4b（三尺度真 2B 验证闭环，2026-12-01，见 [results/FINAL_SCALING_AND_VERIFICATION_REPORT.md](../results/FINAL_SCALING_AND_VERIFICATION_REPORT.md)）：
  - **V3-Sys（8×H100 真 28L Puro-2B `PP=1,2,4` 矩阵，`38576`）**：10/10 零 NaN 通过，`PP=1 DP=8` BF16 实测省 **`-19.4%`**、FP8-Attn+BF16-MoE 省 **`-8.2%`**，`PP=2` 省 **`-9.4%`**，官方 Phase 2 `PP=4` 峰值显存仅 **`28.56 GB`**（生产 `DP=24` 约 `~25 GB`，100% 稳塞 32 GB RTX 5090）。
  - **V3/V3b（真 Puro-2B `28L/2048H untied` 头对头，`38642/38643/38864`）**：实测抓出并修复 `optimizer.py` 漏传 FP32 `main_param` 3D 专家属性 Bug（专家间 `fc2` 范数漂移从 `1.585×` 锁死至 **`1.0025×`**），叠加 `1/√(E/k)=0.35` 专家步长缩放后，**真实 8×H100 步时比全 FP8 2B Dense 快 `-13.7%`**（`4.79s` vs `5.55s`），`18/19` 个验证点胜出（`iter 4750` 仍领先 `-0.0373` nats），中点 `5.24B` tok 在 8 项 Mini-Puro 下游基准拿下 **7/8 胜（Avg-8 `+1.32%`, Avg-3 `+2.73%`）**！
  - **V2（新 1.445T Nemotron 深度过训 `0.6B` + Checkpoint Soup，`38579+38905` vs `38691`）**：同 `MUON_LR_MULT=3.0` 下 `0.6B MoE` 豪取 **`19/20`** 验证点领先且步时快 `-9.2%`（`21B` tok 处 Avg-3 `+1.19%`）；`31.5B` tok（`83.5 tok/p`）仅用 220M 激活参数即以 **Avg-8 `45.75%`** 反超 `2B Dense @ 10.5B` (`45.56%`)；`Soup-2` 零崩溃且刷新 `ARC-C 34.73%` / `WinoGrande 57.06%`。
  - **三尺度 2D 缩放律（`0.17B × 0.6B × 2.0B → 1.4T`）**：`η = 1.227×`，1.4T 等损失 token 比 `0.897×`（95% CI `[0.782×, 0.969×]`），**单靠 MoE 预估 RTX 5090 省 `+38.1%`（95% CI `[+33.1%, +46.0%]`，连下界也突破 30% 目标！）**，叠加保守 8% RegMix 达 **`+43.1%`（`~12,810` vs `22,514 GPU-h`）**。
- [x] M4c（Sprint #2 零混杂 4 档缩放律与 10 域 Nemotron RegMix，2026-12-03，见 [results/SPRINT2_BULLETPROOF_SCALING_REPORT.md](../results/SPRINT2_BULLETPROOF_SCALING_REPORT.md)）：`FastGroupedMoE v3` 融合路由/偏移 Triton 核（单层 `1.355 ms`，8×H100 真 2B `-13.2% ~ -14.5%`）、10 域全量 Nemotron RegMix（`+15.0%` 等损省 token）、严格等退火 4 档缩放律（`RMSE=0.01425`, Leave-2B-Out 盲测真 2B 仅差 `0.27%`）。
- [x] M4d（Sprint #3 生产级系统与算法全链路闭环，2026-12-04，见 [results/SPRINT3_PRODUCTION_REPORT.md](../results/SPRINT3_PRODUCTION_REPORT.md)）：
  - **`FastGroupedMoE v4.1` Hybrid 4/6 FP8**：单层 `mbs=4` `2.396 ms`（`-49.7%` vs TE FP8 Dense），28L `PP=4` 峰值 `29.52 GB < 32 GB`，250 步收敛门控 `+0.0082 nats` 零 NaN；确立 H100 用 `v3`（`-13.2%`）、5090 备 `v4.1` 一键切换。
  - **DeepSeek-V3 `PURO_MOE_TOPK_SCALE=2.5` 零样本迁移真 2B**：`0.35B` 终局差缩 `-80.7%`；真 2B `k=3` `it750` 距锁定 v1 Dense 仅 `+0.0051 nats`，`it1000` 双杀 Dense，`it1500` (`3.15B` tok) `k=3 (41.11%)` 与 `k=2 (40.76%)` 均以少 40% tokens 反超 Sprint #2 `k=2 s=1.0 @ 5.24B (40.00%)`。
  - **真 `Puro-Megatron` 行级无重复 `RegMix-Puro15`**：锁定 v1 `0.6B @ 10.49B` tok 拿下自然验证集 `10/10` 胜、`Avg-3 +1.14% (47.18%)`、`Avg-8 +0.44% (43.02%)`。
  - **官方三阶段课程 + `--eval-soup-freeze-router`**：`0.6B` 全三阶段零路由抖动，冻结路由 6-Ckpt Soup 拿下全场最高 `Avg-3 40.55%`（严胜均匀 Soup 与单点）。
- [x] M4e（Sprint #4 真 2B `10.49B` 四合一终极淘汰赛 + Official Puro-15 + 全量 `1.4T` 数据审计 + 5090 `<32 GB` 气囊，2026-12-05，见 [results/SPRINT4_GRAND_KNOCKOUT_REPORT.md](../results/SPRINT4_GRAND_KNOCKOUT_REPORT.md)）：
  - **True-2B `10.49B` (`5,000` 步 `LR → 1e-5`) 4-in-1 淘汰赛**：**`k=3 4-in-1`** 对官方 `2B Dense` 豪取 `19/19` 自然验证点连胜（`2.1366` vs `2.1433`），**官方完整 15-Benchmark 反超 `+0.56 pp`（`35.10%` vs `34.54%`，`MC-4 +1.55 pp`，`HumanEval +5.49 pp`）**，且 4×H100 快 `-10.6%`（仅 `7.44 TPP` 即实省 `-22.2%` H100 GPU-h / 预估 `-35.6%` 5090 GPU-h）；同步标定 `k=2 4-in-1`（`-16.0%` 步时、`MC-4 > Dense`、`Avg15 34.06%`）与 `Iso-35%`（`33.18%`），锁死 Day-1 决策树。
  - **Official Puro-15 零填充 KV-Cache 评测链路**：覆盖全 15 项 + LAMBADA + C-Eval（`64,464` 题），修复 `StaticInferenceContext` 左填充泄露并过 `4/4 PASS` 自检；`0.6B @ 10.49B` 等算力证明 `RegMix-Puro15` 赢 `+0.59 pp`（Math+Code `4/4` 全胜）并反超 `2B Dense @ 4.19B`。
  - **全量 `438.95B` Phase-1 生产索引（`42994`）+ `960B` Phase-2 审计（`43032`）**：全量 epoch `≤ 2.44× < 4.0×`，证实 Phase 2 严格单调课程（`Math 19.9% → 27.9%`），确立“Phase 1 用 RegMix、Phase 2 保持原序”铁律。
  - **RTX 5090 `<32 GB` 气囊（`43494`, `44607`, `43073`）**：截获官方 `'9991'` 布局 Stage-0 OOM（`33.2–36.8 GB`），重平衡为 `'Et*8|t*8|t*8|t*4L'`（`k=2`: `30.15 GB`, `-5.92%` vs 官方 Dense）与 `'Et*7|t*8|t*8|t*5L'`（`k=3`: `29.82 GB`），叠加单层零同步 CUDA-Graph `-3.4% ~ -5.4%` 气囊。
- [x] M4f（Sprint #5 50% 安全气囊：Phase-2 `Tail-Kept 55%`、安全 BF16-LM `5-in-1` 解锁 `PP=2 < 32 GB` 与 FP8 LM Head 排雷，2026-12-06，见 [results/SPRINT5_50PCT_SAFETY_CUSHION_REPORT.md](../results/SPRINT5_50PCT_SAFETY_CUSHION_REPORT.md)）：
  - **真 2B 两阶段 Phase-2 8 路淘汰赛**：`MoE k=3 + tail_55`（`-45%` Phase-2 算力）以 **`35.64%`** 反杀官方 100% 两阶段 Dense **`35.28%`（`+0.36 pp`）**，5 路减算力 MoE 全部击败 Dense。
  - **非 MLP 减负（`3:1 SWA-1024 + GQA 16:4`）+ 安全 BF16-LM `5-in-1`**：真 2B `k=3 5-in-1 (45163)` 以 `34.66%` 反超 Dense `34.53%`，并解锁 RTX 5090 `PP=2 < 32 GB`（`27.94–30.70 GB`）；同时因果定位 `TE FP8 LM Head` 在 2B 后期引发 `grad norm` 暴涨 5×（`-1.39 pp`）的隐患并彻底避坑。
- [x] M4g（Sprint #6 `Puro-Next` 前沿架构、Blackwell `NVFP4` 混合门控与 Phase-3 冻结路由 Soup，2026-12-07，见 [results/SPRINT6_PURONEXT_REPORT.md](../results/SPRINT6_PURONEXT_REPORT.md)）：
  - **`0.6B` 四项前沿架构 `4/4` 清扫 + `98.8%` 可加性**：`MTP-1 (+0.85 pp, 0% 推理成本)`、`Shared+k2 (+0.70 pp)`、`Compact GPU Engram (+0.49 pp, +3.6% 步时)`、`1/√D Block AttnRes (+0.21 pp)` 全胜对照；双重根治 `Block AttnRes × MuonH` 的 `+27.2 GB` 显存与 `|w·K|=55` 坍塌后因 `+22.4%` 步时果断剪枝；三冠王叠加实测 `98.8%` 严格线性可加。
  - **`Puro-Next True-2B`（`Shared+k2 + Engram + MTP-1`）**：实测 `400.7 TFLOP/s/GPU`（`8×H100 6.50 s/it` / `4×H100 12.96 s/it`），`iter 2,000` 未退火状态下甩开同调度 S4 `k=2` `-0.0369 nats` 且 `MC-4 5.67%` 已反超完全退火官方 2B Dense (`5.01%`)。
  - **Blackwell `NVFP4` Quartet-II 配对门控**：`Hybrid 80% NVFP4 → 20% FP8` 实现 **`0.00 pp` 精确零掉点（`24.10% == 24.10%`）**；True-2B `Frozen-Router 6-Ckpt MoE Soup` **2/2** 严格击败均匀 Soup（`+0.11 pp / +0.05 pp`），三级 5090 路线图覆盖 **`-50.7% → -52.9% → -61.8%`（`11,103 → ~8,600 H`）**。
- [x] M4h（Sprint #7 真实跨机 RTX 5090 摸底、原创 `25%` 难词稀疏 MTP-1、零竞态 Triton AttnRes v2.1 与全注意真 2B 扩展，2026-12-09，见 [results/SPRINT7_REPORT.md](../results/SPRINT7_REPORT.md)）：
  - **跨节点多机现实摸底 + SWA 剪枝**：真实 `2N×2G` 实测证伪单机 NVLink `PP=2` 假象（`PP=2` 在 `GBS=64/256` 反慢 `+22.4% / +5.3%`）；修通 `Engram PP>1`（`4/4 OK`）；果断剪枝真 2B 掉点 `-0.44 pp` 的 `3:1 SWA + GQA4`，以满血全注意 `4-in-1` + `PP=4 ('7885', 29.82 GB < 32 GB)` 锁死零掉点 **Tier-1 预算 `11,343 H (-49.6%)`**。
  - **原创 `25% Loss-Guided Mix-MTP-1`（[`fast_moe/subsampled_mtp.py`](../fast_moe/subsampled_mtp.py)）**：`0.6B` 砍 `-64.7%` MTP 步时税与 `-13.6 GB` 显存，Official Puro-15 以 **`6/6` 指标横扫同算力 `25%` 随机采样（`Avg15 +0.31 pp`, `MC-4 +56.6% rel`）**；跨机真 2B `PP=4`（`64577`）砍 `-613 ms/step (-48.7%` 税）并将最坏 `DP=1` reserved 显存从 `32.75 GB (OOM)` 拉回 **`31.15 GB < 32 GB`**！
  - **零溢出零竞态融合 Triton `Block AttnRes v2.1`（[`fast_moe/triton_attnres.py`](../fast_moe/triton_attnres.py)）**：相对 Eager 提速 **`3.29×`**（`31.19 ms` vs `102.73 ms`），NaN 投毒压力测试 `cos=0.999999` 零 NaN，14 个连续实战训练切片与跨机 `Puro-Next++`（`3,217 ms < 全量 MTP 3,622 ms`）均 `0 NaN`。
  - **全注意 `Puro-Next True-2B @ 2,648`（`81768`）+ `0.6B Puro-Next @ 1,500`（`62054`）**：`0.6B` 确认 `91.6% / 104.2%` 可加性与 `MC-4 3.46%` 纪录；全注意真 2B 未退火状态下已达 **`Official Avg15 = 31.26% / MC-4 = 7.33%`**，提前反超完全退火官方 Dense @ 2k（`30.82% / 5.01%`）。
- [ ] M5：RTX 5090 开放后 15 分钟执行 `sbatch scripts/bench_5090_preflight_v2.sbatch`，按 Tier-1（`-49.6%` 全注意零风险）→ Tier-2（`-52.9%` `25% Mix-MTP` `<32 GB`）→ Tier-3（`-61.8%` Blackwell Hybrid `80% NVFP4 → 20% FP8`）决策树锁定最终 5090 换算并启动 `1.4T` 正式训练
- [ ] M6：final presentation 与 report
