# Hist2ST 实战教程与复现仓库 / Hist2ST Hands-on Tutorial & Reproduction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

中文 | [English below](#english)

---

## 这是什么

一份围绕 **[Hist2ST](https://github.com/biomed-AI/Hist2ST)**（从 H&E 病理图像预测空间转录组
基因表达的深度学习模型，Zeng et al. 2021）的**完整实战教程 + 可复现实验仓库**。

它不是又一个模型实现，而是回答一个很具体的问题：**拿到 Hist2ST 之后，怎么把它真正跑起来、
理解透、并迁移到一个新的组织 / 数据集上？** 仓库里记录了完整的探索过程——包括跑通时踩的每个坑、
对模型与数据的逐行理解、在公开胃癌 Visium 数据上的端到端 workflow，以及一个用公开数据做的
pseudo-bulk 自洽性验证。目标是**别人从零读进来，能完整复现整个分析过程**。

> 模型代码归原作者所有（见 [致谢与引用](#致谢与引用)）。本仓库是教程与复现材料，
> 通过 git submodule 引用上游模型代码，不重新分发。

## 仓库内容 / What's inside

```
.
├── README.md                     # 本文件（中英双语）
├── LICENSE                       # MIT（仅覆盖本仓库的教程/脚本，不含上游模型代码）
├── docs/
│   ├── 01_environment_setup.md        # 从零跑通的环境配置 + 5 个报错的根因与修复
│   ├── 02_tutorial_zh.md              # Hist2ST 完全入门教程（数据结构 / 架构 / 数据流，逐行讲解）
│   ├── 03_data_formats.md             # HER2ST vs GSE246011 vs GSE251950 三套数据格式对比 + 上采样原理
│   ├── 04_analysis_log.md             # 完整分析日志：epoch 决策 / OOM 踩坑 / 瓶颈诊断（含失败的尝试）
│   ├── 05_escc_public_st_datasets.md  # 人类 ESCC 公开空间转录组数据集调研
│   ├── 06_data_acquisition.md         # 数据从哪下、怎么转成 Hist2ST 格式、怎么复现实验
│   └── 07_notebook_builder_pattern.md # 工程约定：用 builder 脚本生成 notebook
├── notebooks/
│   ├── Hist2ST_workflow.ipynb         # 端到端 workflow（GSE246011 + GSE251950 → 转换 → 训练 → 预测）
│   └── GSE251950_pseudobulk.ipynb     # 公开数据 pseudo-bulk 自洽性验证
├── scripts/
│   ├── run_gse251950_pseudobulk.py    # 独立可复现训练 + pseudo-bulk 脚本
│   └── sanitize_notebook.py           # notebook 脱敏脚本（生成本仓库公开版的工具）
└── results/                           # 实跑产物（指标 CSV / 图）
```

## 快速开始 / Quick start

```bash
# 1. clone（含上游模型 submodule）
git clone --recurse-submodules <this-repo-url>
cd <repo>

# 2. 建环境（详见 docs/01_environment_setup.md）
python -m venv .venv && source .venv/bin/activate
pip install "pytorch-lightning<2" scanpy anndata scprep pandas "numpy<2" \
    scipy scikit-learn tqdm matplotlib seaborn pillow einops easydl tensorboard "setuptools<81"
pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121

# 3. 按 docs/03 准备公开数据（GSE246011 / GSE251950，从 GEO 下载并转换）

# 4. 复现 pseudo-bulk 验证
python scripts/run_gse251950_pseudobulk.py --mode loocv
```

## 推荐阅读顺序 / Suggested reading order

1. **`docs/02_tutorial_zh.md`** — 先理解 Hist2ST 在做什么（输入/输出、模型架构、数据流）
2. **`docs/01_environment_setup.md`** — 把环境搭起来
3. **`docs/03_data_formats.md`** — 搞清三套数据集格式差异（这是迁移到新数据的关键）
4. **`notebooks/Hist2ST_workflow.ipynb`** — 跟着跑一遍完整 workflow
5. **`docs/04_analysis_log.md`** — 看完整的实验迭代与踩坑（为什么这么做）
6. **`notebooks/GSE251950_pseudobulk.ipynb`** — pseudo-bulk 验证
7. **`docs/05_escc_public_st_datasets.md`** — 如果你想迁移到食管/其它组织

## 关键发现速览 / Key findings

在公开胃癌 Visium 数据 **GSE251950（10 个 GC 样本）** 上做 10-fold LOOCV（200 epoch +
EarlyStopping），实跑结果（见 `results/gc_pseudobulk_loocv.csv`）：

| 指标 | 均值 ± 标准差 | 区间 |
|------|--------------|------|
| **spot-level Pearson R** | **0.031 ± 0.039** | −0.001 ～ 0.104 |
| **pseudo-bulk Pearson R** | **0.808 ± 0.065** | 0.706 ～ 0.895（10/10 fold 都 p < 1e-119）|
| pseudo-bulk Spearman ρ | 0.880 ± 0.012 | — |

- 在**上采样的低分辨率** Visium 图上，Hist2ST 学到的是**样本级别**的"组织类型→主导基因"映射
  （pseudo-bulk R ≈ **0.81**），而非 **spot 级别**的精细视觉→表达映射（spot-level R ≈ **0.03**）。
- 一个细节很说明问题：训练到 >100 epoch 才被 EarlyStopping 停的 fold，spot-level R 平均 **0.080**；
  ≤60 epoch 就停的只有 **0.008**——相差 10 倍。说明**训练量/数据量确实有用**（GC 10 样本比早期
  4-STAD 实验的 spot-R≈0.003 高了一个量级），但 spot-level 仍远低于"可用"区间。
- 综合 → **瓶颈在图像分辨率**（上采样不增加信息），而非数据量或 HVG 选择。详见
  `docs/04_analysis_log.md`。
- 所有数字都是**实跑得到、可复现**的，包括失败的尝试（4 次 OOM 的完整复盘）。

## 致谢与引用 / Acknowledgements & Citation

模型与原始代码来自 **Hist2ST**（[biomed-AI/Hist2ST](https://github.com/biomed-AI/Hist2ST)）。
如果你使用了模型，请引用原论文：

```bibtex
@article{zengys,
  title={Spatial Transcriptomics Prediction from Histology jointly through Transformer and Graph Neural Networks},
  author={Yuansong Zeng and Zhuoyi Wei and Weijiang Yu and Rui Yin and Bingling Li and Zhonghui Tang and Yutong Lu and Yuedong Yang},
  journal={biorxiv},
  year={2021},
  publisher={Cold Spring Harbor Laboratory}
}
```

数据来源（公开）：HER2ST（almaan/her2st）、GSE246011（METI, Wang et al.）、
GSE251950（gastric cancer Visium, Kim et al.）。各数据集请遵循其原始许可与引用要求。

本仓库的教程文字、文档与脚本以 [MIT](LICENSE) 许可发布；**不覆盖**上游模型代码与第三方数据集。

---

<a name="english"></a>
## English

A **hands-on tutorial and reproduction repository** built around
**[Hist2ST](https://github.com/biomed-AI/Hist2ST)** (a deep-learning model predicting
spatial transcriptomics from H&E histology, Zeng et al. 2021).

This is **not** another model implementation. It answers a concrete question: *once you
have Hist2ST, how do you actually get it running, understand it deeply, and adapt it to a
new tissue / dataset?* The repo captures the full exploration — every blocker hit while
getting it to run, a line-by-line understanding of the model and data, an end-to-end
workflow on public gastric-cancer Visium data, and a pseudo-bulk self-consistency check
on public data. The goal is that **a newcomer can reproduce the entire analysis from
scratch.**

> Model code belongs to the original authors (see [Citation](#致谢与引用)). This repo
> contains tutorial/reproduction material and references the upstream model code via a
> git submodule rather than redistributing it.

**Reading order**: `docs/02` (what Hist2ST does) → `docs/01` (environment) →
`docs/03` (data formats) → `notebooks/Hist2ST_workflow.ipynb` → `docs/04` (analysis log
with failures) → `notebooks/GSE251950_pseudobulk.ipynb` → `docs/05` (ESCC datasets for
tissue transfer).

**Key finding** (10-fold LOOCV on public gastric-cancer Visium **GSE251950**, 200 epoch +
EarlyStopping; see `results/gc_pseudobulk_loocv.csv`): spot-level Pearson R =
**0.031 ± 0.039**, pseudo-bulk Pearson R = **0.808 ± 0.065** (all 10 folds p < 1e-119).
On upsampled low-resolution Visium images, Hist2ST learns a *sample-level*
"tissue-type → dominant-genes" mapping (pseudo-bulk R ≈ 0.81) rather than *spot-level*
visual→expression mapping (spot-level R ≈ 0.03). Folds that trained past 100 epochs reached
spot-level R ≈ 0.080 vs ≈ 0.008 for those stopped by epoch 60 — more data/training helps
(an order of magnitude above the earlier 4-sample experiment's ≈0.003), but spot-level
stays far below usable. The bottleneck is **image resolution**, not data volume or HVG
choice. All numbers are reproducible and include the failed attempts (full write-up of
four OOM debugging rounds in `docs/04`).

Tutorial text, docs and scripts here are released under [MIT](LICENSE); this does **not**
cover the upstream model code or third-party datasets, which keep their own licenses.
