# 数据获取与准备 / Getting & Preparing the Data

> 本仓库**不分发**任何原始数据（数据集都有各自的许可与体量限制）。本文说明如何从公开来源
> 下载，以及如何转换成 Hist2ST 期望的格式。转换代码见 `notebooks/Hist2ST_workflow.ipynb` §5–§6。

## 1. 上游模型代码（必需）

模型本身来自 [biomed-AI/Hist2ST](https://github.com/biomed-AI/Hist2ST)。本仓库以
git submodule 方式引用：

```bash
git submodule update --init --recursive
# 或 clone 时：git clone --recurse-submodules <this-repo>
```

submodule 会出现在 `Hist2ST/`。脚本通过环境变量 `HIST2ST_REPO` 找到它（默认 `Hist2ST`）。

## 2. HER2ST（教程 Part 1 用）

原始乳腺癌 HER2+ ST 数据，来自 [almaan/her2st](https://github.com/almaan/her2st)：

```bash
cd Hist2ST/data
git clone https://github.com/almaan/her2st.git
# count 文件是 .tsv.gz，需解压（见 docs/01 问题 4）
cd her2st/data/ST-cnts && gunzip *.gz
```

## 3. GSE246011（胃/肺/膀胱 Visium，METI）

```bash
# 从 GEO 下载 supplementary（约数 GB）
wget https://ftp.ncbi.nlm.nih.gov/geo/series/GSE246nnn/GSE246011/suppl/GSE246011_RAW.tar
tar -xf GSE246011_RAW.tar -C data/GSE246011_RAW/
```

每个样本 4 个文件：`*-count.csv`、`*-Metadata.csv`、`*_spot_coordinates.csv`、`*.tif`。
⚠️ TIFF 是 lowres 缩略图，pixel 坐标是 fullres 尺度——转换时需上采样（见 `docs/03`）。

## 4. GSE251950（胃癌 Visium，本仓库 pseudo-bulk 验证用）

```bash
wget https://ftp.ncbi.nlm.nih.gov/geo/series/GSE251nnn/GSE251950/suppl/GSE251950_RAW.tar
tar -xf GSE251950_RAW.tar -C data/GSE251950_RAW/
# 每个样本是 .tar.gz，内部是标准 Space Ranger 输出，需各自再解一次
```

文件：`matrix.mtx.gz + barcodes + features` 三件套、`tissue_positions_list.csv`（**无 header**）、
`tissue_hires_image.png`、`scalefactors_json.json`。⚠️ 无 fullres TIFF，需用 hires PNG 上采样。

> 注：GSE251950 GEO 上只有 hires PNG。如需 full-resolution `.tif`，原作者（Kim, The Catholic
> University of Korea）在收到合理请求后通常会提供——本仓库的实验用的是 GEO 上的 hires 版本，
> 以保证任何人都能完全复现。

## 5. 转换成 Hist2ST 格式

运行 `notebooks/Hist2ST_workflow.ipynb` §5（GSE246011）和 §6（GSE251950）的转换函数，
产出：

```
data/<dataset>/
├── counts/<sample>.tsv               # spot × gene
├── positions/<sample>_selection.tsv  # x, y, pixel_x, pixel_y
└── images/<sample>.jpg               # 上采样到 fullres 比例的 H&E
```

## 6. 复现 pseudo-bulk 验证

```bash
export HIST2ST_REPO=Hist2ST
export GSE251950_DATA=data/gastric_visium
python scripts/run_gse251950_pseudobulk.py --mode smoke   # 单 fold 冒烟测试
python scripts/run_gse251950_pseudobulk.py --mode loocv   # 完整 10-fold LOOCV
```

结果写到 `results/gc_pseudobulk_*.csv`。脚本会在 10 个 GC 样本上联合重选 HVG
（`results/gc_hvg_785.npy`），做 LOOCV 训练，并对每个留出样本计算 spot-level R 与
pseudo-bulk（预测 spot 均值 vs 真实 spot 均值）的 Pearson/Spearman 相关。
