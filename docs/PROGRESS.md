# 进度日志

按日期倒序。每条写清：做了什么、结果是什么、还没验证什么。

## 2026-11-29

**微信群 & 集群数据/参考资产同步**

- 归档了作者在群内提供的两份关键参考到 `references/`：
  - `references/resolved_0b17_author.yaml`：作者 `qwen3_0b17` 数据扩展实验完整配置（`28L / H=512 / FFN=1536 / 8 heads / 8 kv_groups / kv_dim=64`，**`untie=false` 共享词表权重**，`fp8_blockwise_e4m3`，MuonH `lr=0.007, lr_mult=3`，linear decay，`mbs=4, gbs=512, 20k steps`）。
  - `references/install_megatron_uv_author.sh`：作者针对 4090/5090（CUDA 13.0）的 uv 建环境脚本（PyTorch 2.9.1+cu130 + TE 2.21 + FA 2.8.3 + Apex；注意脚本只放行 `NVTE_CUDA_ARCHS=89/120`，不要直接覆盖课程 H100 上已跑通的 `~/venvs/puro`，留待 5090 集群或 H100 补编 Apex 时参考）。
  - 官方数据转换流程（`puro_150k_seq4097.zip`）：两步 `raw_text2tokenized_parquet.py` → `parquet2npy.py`，输出 4097-ID `uint32` NPY（`EOS=151645`，尾部补 `PAD=151653`，写 `metadata.json` + `meta_data.json`）。
- **集群公共数据进展**：吕凯风老师已于今日 18:07 将完整 `thu-pacman/Puro-2B` 原始数据下载到 `/mnt/oss/datasets/puro-2b/`（`phase1` 18 个源、`phase2` 41 个源），并于 19:11 提交 4 节点 256 核作业 `37405 (puro-2b-tokenize-megatron)` 按官方脚本全量 tokenize（截至 20:02 已运行 ~51 分钟，仍在进行中）。后续 E0/E1 可直接使用集群公共 tokenized 数据，无需自行下载或占用个人 1T 配额。
- 已同步更新 [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md)。

**M1a：S1 吞吐测试（H100 阶段全部完成）**

完整表格与分析见 [results/S1_THROUGHPUT_REPORT.md](../results/S1_THROUGHPUT_REPORT.md)，脚本位于 `scripts/bench_s1_layer.py`、`scripts/bench_s1_breakdown.py`、`scripts/bench_s1_compiled_moe.py`、`scripts/bench_s1_e2e.sbatch`、`scripts/parse_s1_e2e.py`（均已同步至集群 `~/projects/puro/scripts/`）。核心发现：

1. **Puro-2B 真实 MLP FLOPs 占比为 54.05%（而非之前估算的 60%）**：来自 Puro-Megatron 实测理论 FLOPs 报告（`mbs=2, seq=4096` 共 `1537.94 TF`：MLP `54.05%`，Attn 线性 `18.02%`，GQA core_attn `12.01%` BF16，152k 词表 LM Head `15.92%` BF16）。因此 `16×768` MoE 的理论总 FLOPs 节省为：**`k=2` 省 40.5%**、**`k=3` 省 33.8%**、**`k=4` 仅省 27.0%**（**`k=4` 即使 100% 理想效率也无法单靠 MoE 达到 30% 目标**）。
2. **Puro-Megatron 端到端 MoE + MuonH + BF16/FP8 兼容性验证通过（job `37413`，2×H100 全 28 层 2B）**：所有 9 组 Dense/MoE（`k=2,3,4`，BF16 与 FP8 blockwise，含自然路由 `aux_loss=0.01`）全部 `exit_code=0`、零 NaN、loss 正常下降（12 步后自然路由 MoE `k=2` val loss `8.66`，低于 Dense 的 `8.98`）。峰值显存 DP=2 下 Dense `39.4 GB`、MoE `k=2` `45.3–48.7 GB`，按生产并行（`PP=2–4, DP=12–24`）折算仅增约 `1.6–3.2 GB/GPU`，**可放进 RTX 5090 32 GB 显存**。
3. **关键瓶颈：原版 `Puro-Megatron` 的 `TEGroupedMLP`（TE 2.12）比 Dense 反而慢 1.50×–1.82×！**
   - 孤立层（job `37410`，`mbs=2`）：Dense BF16 `3.45 ms` / FP8 `3.08 ms`，而 `TEGroupedMLP 16×768 k=2` 高达 BF16 `5.26 ms`（1.52× 慢）/ FP8 `6.87 ms`（2.23× 慢），且 `k=2/3/4` 耗时几乎完全一致。
   - 端到端 28 层（job `37413`，2×H100）：Dense `1735 ms`（BF16）/ `1759 ms`（FP8），MoE `k=2,3,4` 全部卡在 `~2600 ms`（BF16，1.50× 慢）和 `~3130 ms`（FP8，1.78× 慢）。
   - 根因定位（job `37415` + 源码审计）：TE 2.12 的 `grouped_linear.py` 在前反向中执行 20+ 个 Python `for i in range(num_gemms)` 循环，导致每层 ~4.5–6.5 ms 的固定 CPU 调度/启动开销；此外 MuonH 对 16× 更多专家矩阵（896 vs 56）做 Newton-Schulz 使 DP=2 下单步优化器耗时从 `104 ms` 升至 `319 ms`（生产 DP=12–24 / 32–64 microbatches 下可摊薄到 <1%）。
4. **硬件极限测试证明单 kernel Grouped GEMM 可以兑现 MoE 加速（jobs `37415`, `37425`）**：
   - PyTorch 2.14 原生单 kernel `torch._grouped_mm`（BF16 纯 GEMM+SwiGLU）：`16×768 k=2` 达到 **421–470 TFLOP/s（Dense 效率的 78%–87%）**，耗时仅为 Dense 的 **0.322×（mbs=2）/ 0.286×（mbs=4）**。
   - 加上 router + 朴素 PyTorch permute/unpermute + compiled SwiGLU 后，完整 BF16 MoE 层降至 **1.93 ms（mbs=2，0.564× Dense，估省 23.6%）** 和 **3.25 ms（mbs=4，0.473× Dense，估省 28.5%）**，比原版 Megatron `TEGroupedMLP` 快 **2.5×**。
   - 原生 FP8 单 kernel `torch._scaled_grouped_mm`（纯 GEMM）在每专家 token 数 `per_e >= 2048`（如 `mbs=4` 或 `8×1536`）时可达 **728–817 TFLOP/s**（高于 TE blockwise FP8 Dense 的 `644 TFLOP/s`），`k=2` 理论整网加速上限达 **42.1%**；但 `per_e < 2048`（`mbs=2, 16×768 k=2,3`）存在 CUTLASS tile 跌崖（掉到 `~290 TFLOP/s`）。
   - RTX 5090 的计算/带宽拐点比 H100 低 2.5×（FP8 `234` vs `591` FLOP/B），因此 permute 与小矩阵在 5090 上相对 Dense 反而更友好，前提是必须绕开 `TEGroupedLinear` 的 Python 循环启动开销。

**E0 代理模型结构审查**

- 核算了 `12L/768H untied` 与作者 `qwen3_0b17`（`28L/512H tied`）的参数与 FLOPs 占比：`12L/768H untied` 的 152k 词表占了 **73.3% 参数**和 **48.7% FLOPs**（MLP 仅占 26.6%）；而作者 `qwen3_0b17` 共享词表后嵌入占比降到 44.9%，且已有现成调好的 MuonH 超参（`resolved_0b17_author.yaml`）。

**还没验证什么 / 下一步**

- 等集群作业 `37405` 完成并确认公共 tokenized NPY 路径后，敲定 E0/E1 代理模型规模（对齐 `qwen3_0b17` 或 `12L/768H tied`）并启动 E0 基线 + E1（`16×768` `k=2,3` 及可选 `8×1536`）质量对比。
- 系统侧：在 `Puro-Megatron` 中实现/接入单 kernel `torch._grouped_mm`（或 `torch._scaled_grouped_mm` + fused permute）的快速 MoE 专家层，并在拿到 5090 权限后用同一套 `bench_s1_*.py` 复测（同时验证 TE 2.21 在 5090 上的表现）。
- Proposal 待填队员姓名并同步 Overleaf。

## 2026-11-25

**调研**

- 读完选题文档、Puro-2B 论文（网页版，附录部分只读到摘要）和 Puro-Megatron 仓库的 README、文档、启动脚本。
- 确定方向：主线 MoE，副线数据配比。见 [PLAN.md](PLAN.md)。

**集群现状（课程 H100 集群）**

- 8 个节点，每个 8 张 H100，Slurm 调度。每人上限 48 张卡，单作业最长 24 小时。
- 有一个限时 10 小时的 dev 分区。
- 共享存储上有 ClimbMix 已分词数据（约 1.9 TB），Puro 数据尚未下载。
- 直连不了 huggingface.co，hf-mirror.com 和 GitHub 可用。

**发现的缺口**

- 公开仓库只有 2B 全量配置，没有小模型配置、没有评测脚本。
- FP8 blockwise 配方能否在 H100 上跑：当时未确认，后来冒烟测试验证了能跑（见下）。
- 这些问题记在 [OPEN_QUESTIONS.md](OPEN_QUESTIONS.md)。

**环境（集群上）**

- 虚拟环境 `~/venvs/puro`，复用课程共享的 Python 3.12 + PyTorch 2.14 (CUDA 13)。用 `source ~/venvs/puro/env.sh` 激活。
- 已装：Puro-Megatron（可编辑安装）、Transformer Engine 2.12.0（仓库锁定的版本，PyTorch 扩展从源码编译）、Emerging-Optimizers v0.2.0（MuonH）。
- CPU 和 GPU（H100）上导入测试全部通过。
- 踩过的坑：
  - 计算节点没有外网，所有安装只能在登录节点做。
  - 登录节点没有 CUDA 工具链。用 pip 的 `nvidia-cuda-nvcc`、`nvidia-cuda-crt`、`nvidia-cuda-cccl` 加共享环境里的头文件，拼出 `~/venvs/puro/cuda_home` 才编过 Transformer Engine。
  - PyPI 官方源超时，改用阿里云镜像。GitHub 从集群访问不稳定，Emerging-Optimizers 是本机克隆后传上去的。
  - Transformer Engine 运行时要设 `CUDNN_PATH`，否则报找不到 cuDNN。

**数据**

- 通过 hf-mirror 下载了 `phase1/fineweb-edu-dedup` 的前 4 个 Parquet 文件和分词器，共 9.0 GB。
- 训练代码读的格式：一个 `metadata.json` 加若干 `.npy`，每行 `序列长度 + 1` 个 token，文档边界由 EOS（151645）在运行时识别。
- 写了转换脚本 [scripts/pack_parquet_to_npy.py](../scripts/pack_parquet_to_npy.py)。试转了 1.54 亿 token（8 线程约 190 万 token/秒）。
- 我们的打包方式（文档首尾相接后按固定长度切行、保持原始顺序）是自己选的，不保证与作者一致。只影响与论文绝对 loss 的对比。

**训练脚本**

- [scripts/run_proxy.sh](../scripts/run_proxy.sh)：照 Puro-2B 的 phase1 配方缩小，模型大小、batch、精度、GPU 数用环境变量控制。
- [scripts/smoke.sbatch](../scripts/smoke.sbatch)：导入测试，然后一个极小模型分别用 BF16 和 FP8 跑 30 步。
- [scripts/env.sh](../scripts/env.sh)：集群上环境脚本的副本。

**冒烟测试结果（1 张 H100，8 层、hidden 512，batch 8，序列长 4096，30 步）**

| 精度 | 训练 loss（第 1 步 → 第 30 步） | 验证 loss | 每步耗时 | 吞吐 |
|---|---|---|---|---|
| BF16 | 12.01 → 6.75 | 6.94 | 约 183 ms | 约 128 TFLOP/s |
| FP8 blockwise | 12.01 → 6.74 | 6.94 | 约 214 ms | 约 110 TFLOP/s |

- 训练代码、MuonH、我们自己打包的数据，端到端跑通。
- **FP8 blockwise 配方能在 H100 上跑**，但在这个极小模型上比 BF16 慢约 17%。H100 上的代理实验先用 BF16。
- 只有 30 步、一个极小模型，这些数字只说明流程通了，不代表基线质量。

**跑通前修的三个问题**

- 虚拟环境里没有 `torchrun`，改用 `python -m torch.distributed.run`。
- 输出层的梯度累加融合需要 Apex 的 CUDA 扩展，我们没装，用 `--no-gradient-accumulation-fusion` 关掉。作者的环境装了 Apex，这是一处与原配方的差异（影响速度和显存，不影响数值）。
- 计算节点系统里有 CUDA 12 运行库，Transformer Engine 发现 `libcudart.so.12` 和 `.13` 都能加载就拒绝运行。在库搜索路径最前面放一个同名空文件，让系统那份加载不了。

**Proposal**

- 3 页 Beamer 初稿在 [proposal/main.tex](../proposal/main.tex)，关键数字已对照论文原文核对。
- 已写进 Overleaf 项目的 `main.tex` 并在网页版编译通过（3 页）。该实例没有 Git 同步，之后改动以本仓库的 `proposal/main.tex` 为准，再同步过去。
- 讨论 MoE 可行性后修订：设计改为 16 个专家、top-k 可调以留出余量；吞吐测试提到第一步；数据配比从副线改为保底方案。理由见 [PLAN.md](PLAN.md) 第 3 节。
- 待办：填队员姓名。

**下一步**

- 把 4 个 Parquet 全量转换，跑 E0 基线。
- 定 E0 的具体规模和 token 数（取决于再下多少数据）。
