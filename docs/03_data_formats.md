# 三套空间转录组数据格式对比 + 上采样原理 / ST Data Formats & Upsampling

> 把 Hist2ST 迁移到新数据集时，最大的摩擦不是模型，而是**数据格式**。本文对比三套常见的
> Visium 数据"出身"，讲清它们的坐标系、图像分辨率、以及为什么常常需要"上采样"。
> 对应 `notebooks/Hist2ST_workflow.ipynb` 的 §4.5。

## 三套数据的"出身"

| | **HER2ST** | **GSE246011 (METI)** | **GSE251950 (gastric)** |
|---|---|---|---|
| 来源 | Spatial Transcriptomics 早期论文私有格式（almaan/her2st）| 论文作者自己整理的 CSV | 10x 标准 **Space Ranger** 输出 |
| count 矩阵 | `*.tsv`（spot × gene）| `*-count.csv` | `matrix.mtx.gz + barcodes + features` 三件套 |
| 坐标 | `*_selection.tsv`（含 pixel_x/y）| `*_spot_coordinates.csv` / `*-Metadata.csv` | `tissue_positions_list.csv`（**无 header**）|
| 图像 | `*_HE_small.jpg`（**原生 ≈ fullres**）| `.tif`（**lowres 缩略图**）| `tissue_hires_image.png` + lowres（**无 fullres TIFF**）|
| 缩放信息 | 无（jpg 直接对齐 pixel 坐标）| 无（pixel 坐标是 fullres 尺度，但图是缩略图）| `scalefactors_json.json` |

## 坐标系的关键陷阱

**所有三套数据的 `pixel_x/y`（或 `pxl_*_in_fullres`）都是 full-resolution 坐标。**
问题在于提供的图像往往**不是** full resolution：

- **HER2ST**：jpg 原生尺寸 ≈ fullres（ratio = jpg_size / pixel_max ≈ 1.0–1.6），**无需上采样**，pixel 坐标直接能用。
- **GSE246011**：TIFF 是 1430²–3000² 的缩略图，但 pixel 坐标是 fullres 尺度 → **ratio ≈ 0.06–0.25，尺度对不上**。
- **GSE251950**：只给 hires PNG（~2000²）+ lowres，连 fullres TIFF 都没有 → 同样对不上。

> 如果不处理，直接用 fullres 坐标去索引缩略图，会全部越界 / 错位。

## `scalefactors_json.json` 四个字段（Space Ranger）

| 字段 | 含义 |
|------|------|
| `spot_diameter_fullres` | 一个 spot 在 **fullres 图**上的直径（像素），Visium 典型 ~200+ |
| `tissue_hires_scalef` | hires PNG 相对 fullres 的缩放比（典型 ~0.07）|
| `tissue_lowres_scalef` | lowres PNG 相对 fullres 的缩放比 |
| `fiducial_diameter_fullres` | 定位基准点在 fullres 上的直径（对齐用，建模不需要）|

几何关系：`pxl_in_fullres × tissue_hires_scalef ≈ 该 spot 在 hires PNG 上的像素坐标`。
（本仓库 notebook §4.5 用代码实测验证过这个等式。）

## "上采样"到底在做什么

由于 pixel 坐标是 fullres 尺度、图却是缩略图，一个常用 workaround 是把缩略图
**用 BICUBIC 插值放大回 fullres 比例**，让 112×112 的 patch 在像素层面"有意义"：

```python
from PIL import Image
ratio = pixel_x_max / thumb_width          # 估计缩放比
im_up = im.resize((int(W*ratio), int(H*ratio)), resample=Image.BICUBIC)
```

⚠️ **必须诚实认识到的代价**：上采样**不增加任何信息**，只是把已有像素插值放大。
112×112 patch 里的高频纹理是"猜"出来的，不是真实组织细节。本仓库 `docs/04_analysis_log.md`
的瓶颈诊断正是基于这一点——在上采样图上训练，模型学不到 spot 级别的精细视觉→表达映射。
要根本解决，需要**原生 full-resolution H&E**。

## Hist2ST 期望的格式

转换目标（见 notebook §5–§6 的转换函数）：

```
data/<dataset>/
├── counts/<sample>.tsv              # spot × gene，行索引形如 "10x13"
├── positions/<sample>_selection.tsv # 含 x, y, pixel_x, pixel_y
└── images/<sample>.jpg              # 上采样到 fullres 比例后的 H&E
```

另外两个常见适配点：
- **`n_pos`**：Hist2ST 默认 `n_pos=64`，但 Visium 的 `array_row/col` 最大可达 ~77/127，**会越界** → 调成 `n_pos=128`。
- **HVG**：不要直接用 paper 的 `her_hvg_cut_1000.npy`（那是乳腺癌 HER2+ 上选的），换数据集要**在自己的样本上联合重选** HVG，且 `n_genes` 必须等于 HVG 列表长度。
