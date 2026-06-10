# 人类食管鳞癌 (ESCC) 空间转录组公开数据集调研 / Public ESCC Spatial-Transcriptomics Datasets

> 目的：为"把 Hist2ST 类模型迁移到食管鳞癌 (ESCC)"寻找**真正可用的人类 ESCC 空间转录组**
> （理想是 10x Visium：spot grid + 配套 H&E）。本文只汇总**公开可查证的事实**
> （accession、平台、物种、访问状态），不含任何私人联系方式或申请内容。
> 检索时间 2026-06；数据状态会变，使用前请按链接重新核对。
>
> Goal: find genuinely usable human ESCC spatial transcriptomics — ideally 10x Visium
> (spot grid + paired H&E) — to adapt a Hist2ST-style model. Only publicly verifiable
> facts are listed (accession, platform, species, access status); no private contact
> details. Snapshot 2026-06; verify current status before use.

## 一句话结论 / TL;DR

**截至 2026-06，能直接 `wget` 下载的人类 ESCC 10x Visium 数据集 ≈ 0。** 真正是 Visium
平台的 ESCC 数据都处于 embargo / 受限申请 / 仅作者请求状态。一个反复出现的硬障碍：
很多空间数据库（NGDC/GSA、JGA 等）**只存测序数据 (FASTQ/矩阵)，不存 H&E 图像**——
而 H&E 恰恰是 Hist2ST 的输入。

## 为什么平台必须区分清楚

Hist2ST 需要三件套：**规则 spot grid + 每个 spot 的 H&E patch + spot 邻接图**。
据此判断各平台适配度：

| 平台 | spot grid | H&E | 对 Hist2ST |
|------|-----------|-----|------------|
| **10x Visium / Visium HD** | ✅ 原生 | ✅ 原生 | 直接可用 |
| **CosMx / MERFISH（单细胞成像）** | ⚠️ 需 bin 成 pseudo-spot | ❌ 荧光，需另找 H&E | 需改造 + 找配套 H&E |
| **GeoMx DSP（ROI 级）** | ❌ ROI 不是网格、数量太少 | ❌ 荧光圈选 | 基本不可用 |

> ⚠️ **平台命名陷阱**：论文标题里的 "microarray-based spatial transcriptomics" 既可能指
> 旧版 Ståhl 2016 ST array，也被一些作者用来泛指 Visium 的 spot-array 概念。**判断平台
> 不能只看标题/摘要，必须读 Methods 找试剂盒货号**（10x Visium 的货号形如 `PN-1000184`）。

## 真 Visium ESCC 候选（公开可查证，均不可直接下载）

| Accession / 论文 | 平台（核实依据） | 队列 | 访问状态 |
|------------------|------------------|------|----------|
| **PRJCA039752**（Theranostics 2026, Cun & Guo 等, *MIF-expressing tumor cells…ESCC*, PMC12679699） | Visium **HD**（论文 DAS 明写）；但 NGDC 只 deposit **FASTQ**，**未含 H&E/CytAssist 图** | 2 患者 × 4 FFPE，免疫治疗前后 | NGDC embargo（页面返回 "not released" = 真实存在但未释放）|
| **EBioMedicine 2022**（Liu et al., *Integrating microarray-based spatial transcriptomics and single-cell RNA-sequencing reveals tissue architecture in ESCC*, 84:104281, PMID 36162205, PMC9519476） | **真 10x Visium**：Methods 写 Visium 试剂盒货号 `PN-1000184`，~2353–2896 spots/切片（Visium 量级），配 H&E（标题"microarray-based"易误导，已核实）| 3 ESCC（T1/T2/T3）+ 1 normal | 无公共 accession，仅作者请求 |
| **JGAS000712 / JGAD000845**（Oyoshi/Kageyama et al., Sci Adv 2023, *radiotherapy-induced macrophage infiltration in ESCC*, PMID 38091397, PMC10848745） | Visium + CODEX | ESCC + 放疗前后 | DDBJ JGA controlled-access（需 DAC 申请）|
| **Cancer Sci 2025**（Ishiyama/Fujii et al., 116:2296, PMID 40418639, PMC12317382） | 10x Visium（FFPE+frozen）| 38 例**下咽 SCC**（注意：是头颈 SCC，非食管，组织学相近）| 论文未给公共 accession |

## 非 Visium（平台不合适，列此以免重复踩坑）

| Accession / 论文 | 平台 | 说明 |
|------------------|------|------|
| HRA008867（Genome Med 2024）| GeoMx + CosMx | ROI/单细胞成像，非 spot grid；H&E 不在 deposit |
| HRA003627（Nat Comms 2023）| GeoMx WTA | ESPL→ESCC 多阶段；ROI 级，样本量小 |
| Cancer Cell 2023（Chen et al., PMID 36963399, 林东昕组）| 含 10x Visium（5 例 ESCC）| accession 未在可达来源确认；与下方 Cancer Cell 2025 是**不同两篇**，勿混淆 |

## 明确排除的"假阳性"

- **EAC / Barrett's 腺癌**：GSE288235 / GSE292971 / GSE251990 等是食管腺癌或 Barrett's，**不是 ESCC 鳞癌**。
- **ESCC scRNA-seq（非空间）**：GSE160269 / GSE145370 / GSE199654 / GSE203115 / GSE221561 是单细胞，常被当参考集复用，但没有空间信息。
- **小鼠**：GSE271795 是小鼠胚胎/新生食管 Visium。
- **GSE251950 = 胃癌 Visium**（非 ESCC，但常被误검索到；本项目用它做胃癌侧的演示数据）。

## 对本项目的意义

由于公开 ESCC Visium 暂不可得，本仓库的可复现实验改用**公开的胃癌 Visium**
（[GSE251950](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE251950)，10 例 GC）与
**胃/肺/膀胱 Visium**（[GSE246011 / METI](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE246011)）
做方法学演示。食管迁移留作后续——一旦上述任一 ESCC Visium 释放，可直接套用本仓库的
数据转换 + 训练 + pseudo-bulk 验证流程。
