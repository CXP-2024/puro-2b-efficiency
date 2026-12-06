# Course Project Requirements & Grading Rubric (Speedrun — Topic 1)

> **Course**: LLMs from Scratch: Theory and Practice (Fall 2026) — Speedrun Track  
> **Privacy Note**: Per course FAQ policy (*do not publicly share the full course topic list without instructor/TA approval*), this document archives **only our own chosen Topic 1 specification** alongside the general project timeline, deliverables, and grading rubric (omitting internal links and other course topics).

---

## 1. Topic 1 Specification: Improve the Compute Efficiency of Puro-2B

- **Baseline**: [Puro-2B](https://arxiv.org/abs/2608.27370) — a Qwen2-1.5B-level 2B dense model pretrained from scratch on RTX 5090 GPUs (`22,514` RTX 5090 GPU-hours, `< $5,090`–`$6,900`), evaluated by the **average score across the 15 benchmarks** used in the paper (`57.81`).
- **Core Objective**: Match Puro-2B's downstream performance (**15-benchmark average ≥ `57.81`**) with **30% less compute** (`≤ 15,760` RTX 5090 GPU-hours).
- **Explicitly Allowed & Recommended Optimization Axes**:
  - **Architecture**: **MoE**, Attention Residuals, Engram, etc.  
    - **Mandatory Hardware Constraint**: *Must implement the proposed architecture efficiently on RTX 5090 GPUs* (32 GB VRAM, consumer PCIe interconnect).
    - No hard cap on total parameters is stated, provided the architecture runs efficiently on the RTX 5090 cluster and achieves ≥ 30% compute savings.
  - **Optimization**: Learning rate schedule, FP4 training, KL-Shampoo, etc.
  - **Data**: **RegMix**, data rewriting and rephrasing, etc.
- **Provided Hardware**: Course **RTX 5090 cluster** access is provided for Topic 1.
- **Speedrun Track Rule**: Goal is to beat the baseline set by the TAs; teams are ranked if ≥ 3 teams select the same topic. Cannot switch tracks after Week 8 commitment.

---

## 2. Project Timeline, Deliverables & Grading Rubric

Total project score structure (plus `+5` bonus award):

| Milestone | Due | Weight | Format & Key Requirements |
|---|---|---:|---|
| **Team Formation** | Week 8 | — | 2–3 students per team; commit to track (`Speedrun`). |
| **Project Proposal** | Week 11 | **10 pts** | 1–3 pages of slides explaining Title, Motivation, Problem, Method, Expected Results (≥30% confidence), and Initial Results so classmates understand in 2 min. Up to `-1 pt` if too vague on first experiment; up to `-5 pts` if incomprehensible (even when using AI). |
| **Mid-term Report** | **Week 14** | **Required (Ungraded)** | **Mandatory for Speedrun Track.** Short PDF written in LaTeX demonstrating progress; instructor/TAs provide feedback to help improve the project. |
| **Project Presentation** | **Weeks 16 & 17** | **25 pts** | **12 min total = 10 min talk + 2 min Q&A** (practice to finish in ~7 min). **Slides MUST be in English** (may present in English or Chinese). Upload slides to Web Learning Platform afterward. Recommended 1 presenter for time efficiency; **all team members stand together at the final slide for Q&A**. |
| **Final Project Report** | **Week 18** | **25 pts** | **Exactly 6 pages in English** (excluding references; unlimited appendices, though appendices may not be read word-by-word). **Mandatory template**: ICLR 2027 (`https://github.com/ICLR/Master-Template/raw/master/iclr2027.zip`). **No late submissions** (only exception: pre-deadline email if an active run needs a few extra hours). |
| **Best Project Award** | End of Term | **+5 Bonus pts** | Awarded to 1–2 projects making the most significant contributions to solving or deepening understanding of important challenges in building large models (generally prioritizes projects without external PI supervision). |

---

## 3. Detailed Grading Criteria & Deduction Red Lines

### 3.1 Presentation Checklist (25 pts — Weeks 16 & 17)
- **Readability**: Recommended font size `20–24 pt` (`18 pt` only when unavoidable; never dump walls of text).
- **Audience Calibration**: Explain all crucial background so course classmates can follow easily.
- **Plots & Tables**: Explicitly explain x-axis, y-axis, curves, and exact takeaways for the most important plots/tables.
- **Mandatory Final Slide**: Summarize **each team member's contributions** AND **how AI contributed** to the project.
- **Rebuttal-Style Improvement**: Incorporating presentation feedback from instructor/TAs into the Week 18 report is explicitly guaranteed to improve the final grade.
- 🚨 **AI Deduction Red Line**: AI usage is allowed freely, **but up to `-15 pts` will be deducted** if the presentation is difficult to understand or if presenters appear **unfamiliar with parts done by AI**.

### 3.2 Final 6-Page Report Checklist (25 pts — Week 18, ICLR 2027 Template)
Required sections in English (strictly **6 pages** excluding references + optional unlimited appendices):
1. **Abstract**: Concise, single-paragraph summary of the entire report.
2. **Introduction**: Motivation, problem statement, and high-level summary of main results.
3. **Related Works**: Group prior works by similarity → 1 paragraph per group summarizing connection → end each paragraph with 1–2 sentences explaining how our project differs or why prior work did not solve our problem.
4. **Main Results**: Clear background, experimental/theoretical setup, and empirical results (move heavy implementation details/extra tables to appendices).
5. **Conclusions**: First 1–2 sentences summarize key takeaways (assuming reader read the report), followed by limitations and future directions.
6. **Contributions**: Clearly state each team member's contribution (and report any non-contributing member honestly).

🚨 **Report Deduction Red Lines**:
- **Compute-to-Output Efficiency**: *"If you use a huge amount of compute but only produce little output, your score will be lowered. No one's compute or money comes for free!"*
- **Clarity / AI Polish**: Up to **`-10 pts` deducted** if the report is difficult to understand.

---

## 4. Scientific Rigor & Negative-Result Policy (Course FAQ)

- **Science Over Blind Hacking**: *"This course is largely about the science of LLMs, not 'getting things done no matter what'."*
- **Value of Controlled Failure Analysis**: Failed or negative experiments are explicitly valued when:
  1. Code is bug-free and failure results are 100% reproducible;
  2. Follow-up diagnostic experiments isolate **why** the idea failed and which underlying assumption was violated.
  - *(Direct match to our project: causal proof of `TE Blockwise E4M3 FP8 LM Head` late-stage gradient divergence after `iter 1,250`, 16-chunk CE HBM bandwidth bottleneck, and `StaticInferenceContext` left-padding attention leakage!)*
- **Publication / Co-authorship**: Teams may submit strong course projects to conferences/journals; include course staff as co-authors if they made strong contributions beyond minor feedback.
- **Confidentiality**: Do **not** share the course's internal topic list with non-enrolled students without explicit instructor/TA permission.
