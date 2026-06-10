# Hist2ST 完全入门教程

## 这个项目是干什么的？

**Hist2ST** = **Hist**ology image **to** **S**patial **T**ranscriptomics

### 一句话总结

用**组织学切片图像（H&E染色图片）** 来 **预测每个位点的基因表达量**。

### 背景知识

| 概念 | 解释 |
|------|------|
| **空间转录组学 (Spatial Transcriptomics, ST)** | 一种技术，可以在保留组织空间位置信息的同时测量基因表达。相当于在显微镜图片上每个"点"都做了RNA测序 |
| **组织学图像 (Histology Image)** | H&E染色的组织切片全扫描图像 (WSI)，是病理学中最常用的检查手段 |
| **问题** | ST测序成本高、通量有限；而H&E图像便宜且广泛使用。能否从H&E图像直接预测基因表达？ |
| **Hist2ST的解决方案** | 用深度学习（CNN + Transformer + GNN）从图像patch预测该位置的基因表达向量 |

### 类比理解

```
传统方式：拍照片 + 做测序 → 得到每个位置的基因表达
Hist2ST：只拍照片 → 模型预测每个位置的基因表达（省去昂贵的测序步骤）
```

---

## 整体输入/输出

```
┌─────────────────────────────────────────────────────────────┐
│                        输入 (Input)                          │
├─────────────────────────────────────────────────────────────┤
│  1. 组织切片图像 (H&E Image)      → 大的全扫描图片           │
│  2. 每个spot的坐标 (Coordinates)  → 告诉模型在图片什么位置   │
│  3. 邻接矩阵 (Adjacency Matrix)   → 描述spot之间的空间关系   │
└─────────────────────────────────────────────────────────────┘
                              ↓
                     ┌──────────────┐
                     │   Hist2ST    │
                     │   模型推理    │
                     └──────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                        输出 (Output)                         │
├─────────────────────────────────────────────────────────────┤
│  每个spot的基因表达预测值 [N个spot × G个基因]                 │
│  例如: 293个spot × 785个基因 的矩阵                          │
└─────────────────────────────────────────────────────────────┘
```

---

## 模型架构

Hist2ST 是一个三层级混合模型，但实际有 **5 个关键阶段**（前面教程版本只画了 3 个，遗漏了 patch→token 投影和 JK-Net）：

```
                    ┌──────────────────────────┐
  图像patch         │  Stage 1: ConvMixer       │  → 提取每个patch的视觉特征
  [N,3,112,112]    │  Patch Embed (7×7 conv)   │     (纹理、颜色、形态)
                    │  + depth1 个 mixer block │     输出: [N, 32, 16, 16]
                    │  (Depthwise + Pointwise)  │
                    └──────────────────────────┘
                              ↓
                    ┌──────────────────────────┐
                    │  Stage 2: Patch→Token    │  → 1×1 conv 把 32 通道压缩到 4
                    │  (1×1 Conv → Flatten)    │     再 flatten 成每 spot 一个 dim=1024 token
                    └──────────────────────────┘     输出: [N, 1024]
                              ↓
                    ┌──────────────────────────┐
  + 位置编码       │  Stage 3: Transformer     │  → 捕获 spot 之间的全局依赖
  x_embed+y_embed   │  depth2 个 attn_block     │     (Multi-head Attention)
                    │  (Pre-LN, residual)       │     输出: [N, 1024]
                    └──────────────────────────┘
                              ↓
                    ┌──────────────────────────┐
  + 邻接矩阵       │  Stage 4: GNN + JK-Net   │  → depth3 层 GraphSAGE 卷积
                    │  depth3 个 gs_block       │     每层输出堆叠 → 2 层 LSTM (jknet)
                    │  + LSTM 跨层聚合          │     → mean pool 跨层
                    └──────────────────────────┘     输出: [N, 1024]
                              ↓
                    ┌──────────────────────────┐
                    │  Stage 5: Gene Head       │  → MSE 主损失走 LayerNorm+Linear
                    │  Linear → 表达值          │     ZINB 走另一个并行的 m/d/π 三头
                    │  + (可选) ZINB 三个头     │
                    └──────────────────────────┘
                              ↓
                    预测的基因表达 [N, 785]
```

### 两个特殊设计

1. **ZINB Loss** (零膨胀负二项分布): 基因表达数据中有大量0值，ZINB分布能更好建模这种特性。代码里 ZINB 头与 MSE 头是 **并行的两个分支**：MSE 走 `gene_head`（输出连续的 log 表达），ZINB 走 `mean/disp/pi` 三个头（输出 NB 分布参数），两个损失相加。
2. **Self-Distillation** (自蒸馏): 对 patch 做 N 次随机增强（`bake` 个版本），每次过一遍模型得到 `(pred_i, h_i)`；用一个学习到的小 MLP 把 `h_i` 映射成标量权重 `coef_i` → softmax → 当作注意力权重对 N 个 `pred_i` 加权求和得到 `new_pred`；最后让 `MSE(new_pred, pred_原始)`。这是**学习权重的 ensemble distillation**，不是简单的"一致性正则"。

---

## 代码结构

| 文件 | 功能 | 核心内容 |
|------|------|----------|
| `HIST2ST.py` | 模型定义 | `Hist2ST` class (PyTorch Lightning Module) |
| `HIST2ST_train.py` | 训练脚本 | 命令行参数解析 + 训练流程 |
| `dataset.py` | 数据加载 | `ViT_HER2ST`, `ViT_SKIN` Dataset 类 |
| `predict.py` | 预测评估 | `test()`, `get_R()`, `cluster()` |
| `graph_construction.py` | 图构建 | `calcADJ()` - 基于坐标构建KNN邻接矩阵 |
| `transformer.py` | Attention层 | `Attention`, `attn_block`, `PreNorm` |
| `gcn.py` | GNN层 | `gs_block` - GraphSAGE风格的图卷积 |
| `NB_module.py` | 损失函数 | `ZINB_loss()`, `NB_loss()` |
| `utils.py` | 工具函数 | 数据预处理、聚类等辅助函数 |

---

# Part 1: HER2ST 原始数据完整展示

数据来源: https://github.com/almaan/her2st  
下载方式: 在 `data/` 目录下执行 `git clone https://github.com/almaan/her2st.git`，然后 `cd her2st/data/ST-cnts/ && gunzip *.gz`

下载后的实际目录结构:

```
data/her2st/
└── data/
    ├── ST-cnts/          ← 基因表达count矩阵 (36个 .tsv.gz 文件，对应 36 个样本)
    │   ├── A1.tsv.gz
    │   ├── A2.tsv.gz
    │   ├── ...
    │   └── H3.tsv.gz
    ├── ST-imgs/          ← H&E组织切片图像 (按首字母分子目录)
    │   ├── A/
    │   │   ├── A1/
    │   │   │   └── 9769_C1_HE_small.jpg     ← 注意: 文件名不规则!
    │   │   ├── A2/
    │   │   │   └── 9769_C2_HE_small.jpg
    │   │   └── ...
    │   ├── B/
    │   │   ├── B1/
    │   │   │   └── BT10737_C1_HE.jpg
    │   │   └── ...
    │   ├── C/ ... D/ ... E/ ... F/ ... G/ ... H/
    ├── ST-spotfiles/     ← spot空间坐标 (每个样本一个文件)
    │   ├── A1_selection.tsv
    │   ├── A2_selection.tsv
    │   └── ...
    └── ST-pat/
        └── lbl/          ← 组织区域标注 (仅9个样本有)
            ├── A1_labeled_coordinates.tsv
            ├── B1_labeled_coordinates.tsv
            ├── C1_labeled_coordinates.tsv
            ├── D1_labeled_coordinates.tsv
            ├── E1_labeled_coordinates.tsv
            ├── F1_labeled_coordinates.tsv
            ├── G2_labeled_coordinates.tsv
            ├── H1_labeled_coordinates.tsv
            └── J1_labeled_coordinates.tsv
```

共 36 个样本: A1-A6, B1-B6, C1-C6, D1-D6, E1-E3, F1-F3, G1-G3, H1-H3  
(`ST-cnts/` 下确实是 36 个 .tsv 文件；标注目录 `ST-pat/lbl/` 额外有 J1，但 J1 没有 cnt 数据)
(代码中 `samples = names[1:33]` 即跳过 A1，使用其中 32 个做 leave-one-out 交叉验证)

---

## 文件1: 基因表达矩阵 — `ST-cnts/A1.tsv`

**源码位置**: `dataset.py:158-162` → `get_cnt()`

```python
def get_cnt(self, name):
    path = self.cnt_dir + '/' + name + '.tsv'       # → data/her2st/data/ST-cnts/A1.tsv
    df = pd.read_csv(path, sep='\t', index_col=0)    # 第一列作为行索引
    return df
```

**实际文件内容** (A1.tsv, 解压后):

```
       FO538757.1  SAMD11  NOC2L  KLHL17  PLEKHN1  PERM1  HES4  ISG15  AGRN  ...  ZFY  TBL1Y  UTY  KDM5D  EIF1AY
10x13  0           6       1      0       0        0      2     0      0     ...  0    0      0    0      0
10x14  0           6       3      1       0        0      3     0      1     ...  0    0      0    0      0
10x15  1           1       0      0       0        0      6     1      2     ...  0    0      0    0      0
10x16  0           6       1      0       0        0      3     0      0     ...  0    0      0    0      0
10x17  0           1       2      0       0        0      4     0      1     ...  0    0      0    0      0
...
9x23   ...
9x24   ...
9x25   ...
9x26   ...
9x27   ...
```

| 要素 | 实际值 |
|------|--------|
| **行索引** | spot ID，格式 = `{x}x{y}`，如 `"10x13"`, `"9x27"`。x,y 是芯片网格坐标 (整数) |
| **列名** | 真实基因名 (FO538757.1, SAMD11, NOC2L, ...) |
| **值** | 原始 UMI count，非负整数，大量为0 |
| **维度** | A1样本: **346行 (spots) × 15045列 (基因)** |
| **注意** | 原始15045个基因，代码只取 `her_hvg_cut_1000.npy` 中的 **785** 个高变基因 |

**各样本的 spot 数量**（下面是 `*_selection.tsv` 的行数；模型实际使用的是 count 矩阵与坐标 `join` 之后、有表达值的 spot 数，可能略少——例如 A1 selection 有 348 行，join 后为 **346** 个 spot，全文数据流图统一用 346）:
```
A1: 348 spots    B1: 295 spots    C1: 177 spots    D1: 309 spots
A2: 325 spots    B2: 270 spots    C2: 187 spots    D2: 305 spots
A3: 360 spots    B3: 299 spots    C3: 182 spots    ...
A4: 344 spots    B4: 284 spots    C4: 187 spots    E1: 587 spots
A5: 333 spots    B5: 290 spots    C5: 183 spots    F1: 692 spots
A6: 361 spots    B6: 278 spots    C6: 179 spots    G2: 475 spots
```

**代码中如何使用**:

```python
# dataset.py:83-86 — 只取高变基因，做 library size normalization + log transform
self.exp_dict = {
    i: scp.transform.log(scp.normalize.library_size_normalize(m[self.gene_set].values))
    for i, m in self.meta_dict.items()
}
# 输入: raw counts [N_spots, 785]  (整数, 稀疏, 有大量0)
# 输出: log-normalized [N_spots, 785]  (浮点, 连续值, 范围约 0~8)
```

---

## 文件2: Spot坐标文件 — `ST-spotfiles/A1_selection.tsv`

**源码位置**: `dataset.py:164-178` → `get_pos()`

```python
def get_pos(self, name):
    path = self.pos_dir + '/' + name + '_selection.tsv'
    df = pd.read_csv(path, sep='\t')
    x = df['x'].values
    y = df['y'].values
    x = np.around(x).astype(int)      # 四舍五入取整
    y = np.around(y).astype(int)
    id = []
    for i in range(len(x)):
        id.append(str(x[i]) + 'x' + str(y[i]))   # 拼接成 "22x12" 格式
    df['id'] = id
    return df
```

**实际文件内容** (A1_selection.tsv, 共7列, 348行+表头):

```
x    y    new_x    new_y    pixel_x   pixel_y   selected
22   12   21.939   11.948   4550.31   2394.07   1
21   12   20.918   11.969   4328.43   2398.66   1
16   12   15.999   11.995   3259.47   2404.35   1
20   12   20.128   11.977   4156.75   2400.41   1
26   12   26.018   11.992   5436.72   2403.69   1
19   12   18.98    12.02    3907.28   2409.81   1
25   12   25.024   12.017   5220.72   2409.16   1
12   12   12.063   12.058   2404.13   2418.12   1
23   12   23.159   12.078   4815.43   2422.5    1
...
```

| 列名 | 实际值范围 (A1) | 用途 |
|------|-----------------|------|
| **x** | 3 ~ 26 (整数) | 网格列坐标。代码 round 后用来生成 spot ID、位置编码、邻接矩阵 |
| **y** | 12 ~ 28 (整数) | 网格行坐标。同上 |
| **new_x** | 2.876 ~ 26.099 | 精确浮点坐标 (代码未使用) |
| **new_y** | 11.948 ~ 28.032 | 精确浮点坐标 (代码未使用) |
| **pixel_x** | 407.68 ~ 5454.33 | spot在图像中的像素x坐标。**用于裁切patch** |
| **pixel_y** | 2394.07 ~ 5911.26 | spot在图像中的像素y坐标。**用于裁切patch** |
| **selected** | 全部为1 | 标记是否选中 (代码未使用) |

**关键操作 — join (通过 spot ID 合并 count 和坐标)**:

```python
# dataset.py:180-185 → get_meta()
cnt = self.get_cnt(name)    # index: "10x13", "10x14", "22x12", ...
pos = self.get_pos(name)    # 新增 id 列: "22x12", "21x12", "16x12", ...
meta = cnt.join(pos.set_index('id'))

# join 后的 meta DataFrame:
#        FO538757.1  SAMD11  ...  x   y   new_x   new_y   pixel_x   pixel_y  selected
# 10x13  0           6      ...  10  13  10.xxx  13.xxx  xxxx.xx   xxxx.xx   1
# 22x12  ...         ...    ...  22  12  21.939  11.948  4550.31   2394.07   1
```

**⚠️ 注意: 坐标是整数但 pixel 坐标是大浮点数**  
- 网格坐标 `x=22, y=12` → spot ID `"22x12"` → 对应图像像素位置 `(4550, 2394)`
- 相邻spot (如 `21x12`) 的像素间距约 200 像素 (4550-4328=222)
- 这就是为什么 patch 是 112×112 (直径) — 略小于 spot 间距

---

## 文件3: H&E组织切片图像 — `ST-imgs/A/A1/*.jpg`

**源码位置**: `dataset.py:151-156` → `get_img()`

```python
def get_img(self, name):
    pre = self.img_dir + '/' + name[0] + '/' + name    # → ST-imgs/A/A1/
    fig_name = os.listdir(pre)[0]                        # 取目录下第一个文件
    path = pre + '/' + fig_name                          # → ST-imgs/A/A1/9769_C1_HE_small.jpg
    im = Image.open(path)
    return im
```

**实际图像信息**:

| 样本 | 文件名 | 分辨率 | 大小 |
|------|--------|--------|------|
| A1 | `9769_C1_HE_small.jpg` | **6954×7435** | 27MB |
| A2 | `9769_C2_HE_small.jpg` | 6966×7441 | ~27MB |
| B1 | `BT10737_C1_HE.jpg` | **9260×9912** | 4.7MB |
| B2 | `BT10737_C2_HE.jpg` | 9282×9897 | ~5MB |
| C1 | `5714_HE_BT_C1.jpg` | **9252×9932** | ~5MB |

**注意事项**:
- 格式是 **JPEG (.jpg)**，不是 TIFF！(之前教程写错了)
- 文件名不规则（9769_C1_HE_small.jpg, BT10737_C1_HE.jpg 等），代码用 `os.listdir(pre)[0]` 自动取
- 目录结构: `ST-imgs/{首字母}/{样本名}/{任意文件名}.jpg`
- 不同患者的图像分辨率不同 (A系列约7000×7400, B/C系列约9200×9900)

**代码中如何使用 — 裁切 Patch**:

```python
# dataset.py:125-138 → __getitem__()
self.r = 224 // r   # r=4 → self.r = 56

# 加载图像并转置
# 注意: PIL 默认得到 (H, W, 3)；permute(1,0,2) 把它变成 (W, H, 3)
# 这是 Hist2ST 一个非标准但有意为之的约定，目的是让后面可以
# 直接用 im[pixel_x, pixel_y] 索引（而不是 im[pixel_y, pixel_x]）。
im = self.img_dict[ID]        # PIL → torch.Tensor 后 shape: (H, W, 3)
im = im.permute(1, 0, 2)      # 转置后 shape: (W, H, 3)

# 对每个spot，用 pixel_x, pixel_y 裁切 112×112 的patch
for i in range(n_patches):
    center = centers[i]        # [pixel_x, pixel_y] 如 [4550, 2394]
    x, y = center              # x=pixel_x, y=pixel_y
    # im 已是 (W, H, 3)，所以 im[x-56:x+56, y-56:y+56] 含义是
    # 沿 width 取 ±56、沿 height 取 ±56，结果 [112, 112, 3]
    patch = im[(x-56):(x+56), (y-56):(y+56), :]
    patches[i] = patch.permute(2, 0, 1)             # 转为 [3, 112, 112]
```

```
以A1为例 (6954 × 7435 像素的大图):

pixel_x 范围: 407 ~ 5454   (spot分布在x方向约 5000 像素的范围内)
pixel_y 范围: 2394 ~ 5911  (spot分布在y方向约 3500 像素的范围内)

┌───────────────────────────────────────────── 6954 px ──┐
│                                                         │
│   (407,2394)                           (5454,2394)     │ ← y=2394
│       ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●     │
│       ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●     │
│       ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●     │
│       ●  ●  ┌────────┐  ●  ●  ●  ●  ●  ●  ●  ●     │
│       ●  ●  │112×112 │  ●  ●  ●  ●  ●  ●  ●  ●     │
│       ●  ●  │ patch  │  ●  ●  ●  ●  ●  ●  ●  ●     │
│       ●  ●  └────────┘  ●  ●  ●  ●  ●  ●  ●  ●     │
│       ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●  ●     │
│   (407,5911)                                           │ ← y=5911
│                                                         │
└─────────────────────────────────────────────────────────┘
                                                    7435 px

每个 ● = 一个 spot, 间距约 200 像素
```

---

## 文件4: 组织标注文件 — `ST-pat/lbl/A1_labeled_coordinates.tsv`

**源码位置**: `dataset.py:187-205` → `get_lbl()`

**仅 9 个样本有标注**: A1, B1, C1, D1, E1, F1, G2, H1, J1

**实际文件内容** (A1_labeled_coordinates.tsv):

```
Row.names   x      y       pixel_x   pixel_y            label
1002x1762   9.02   20.994  1002.5    1761.87241176471   invasive cancer
1002x2642   9.018  13.999  1002.25   2641.80226470588   invasive cancer
1003x1001   9.026  27.045  1003.25   1000.69220588235   adipose tissue
1004x1628   9.031  22.06   1003.875  1627.77588235294   invasive cancer
1006x1514   9.05   22.964  1006.25   1514.058           invasive cancer
1006x2137   9.046  18.015  1005.75   2136.61308823529   invasive cancer
1006x2389   9.048  16.007  1006      2389.20767647059   invasive cancer
1006x2768   9.051  12.993  1006.375  2768.35114705882   invasive cancer
1007x1886   9.056  20.006  1007      1886.157           invasive cancer
```

**⚠️ 注意: Row.names 的格式与 count 文件不同!**
- Count 文件的 index: `"10x13"` = `grid_x` × `grid_y` (网格坐标)
- Label 文件的 Row.names: `"1002x1762"` = `round(pixel_x)` × `round(pixel_y)` (像素坐标!)
- **代码通过 x, y 列重新生成 ID** (round(9.02)=9, round(20.994)=21 → `"9x21"`)，而不是用 Row.names

**A1 样本的标注分布**:
```
invasive cancer:    284 spots (81.6%)
connective tissue:   24 spots
cancer in situ:      21 spots
adipose tissue:      12 spots
undetermined:         5 spots
immune infiltrate:    2 spots
```

**标注类别映射**:

```python
# dataset.py:60-63
self.lbl2id = {
    'invasive cancer': 0,
    'breast glands': 1,
    'immune infiltrate': 2,
    'cancer in situ': 3,
    'connective tissue': 4,
    'adipose tissue': 5,
    'undetermined': -1
}
```

用途: 仅用于评估聚类质量 (ARI, NMI)，不参与训练损失计算。

---

## 文件5: 高变基因列表 — `data/her_hvg_cut_1000.npy`

**源码位置**: `dataset.py:35`

```python
gene_list = list(np.load('data/her_hvg_cut_1000.npy', allow_pickle=True))
```

| 要素 | 实际值 |
|------|--------|
| **格式** | NumPy `.npy` 文件 |
| **内容** | 1维字符串数组，每个元素是一个基因名 |
| **长度** | 785 个基因 |
| **dtype** | `<U9` (每个基因名最长9个字符的Unicode字符串) |

**实际内容 (前30个和后10个)**:

```
[  0] HPS6         [  1] TNC          [  2] NR1H2        [  3] NUP93
[  4] HNRNPUL2     [  5] MARS         [  6] SUGP1        [  7] DEAF1
[  8] WDR13        [  9] FLNA         [ 10] ELN          [ 11] MX2
[ 12] COQ4         [ 13] LARP7        [ 14] TXNDC17      [ 15] MIIP
[ 16] AQP1         [ 17] POSTN        [ 18] PSCA         [ 19] FAM117A
[ 20] AKT1S1       [ 21] DVL1         [ 22] SPIN1        [ 23] LUC7L
[ 24] TTC31        [ 25] CIR1         [ 26] GAR1         [ 27] RALGAPA2
[ 28] TIMP1        [ 29] GNAI2        ...
[775] TP53I3       [776] TGFBR2       [777] UBXN1        [778] EIF3F
[779] SLC2A8       [780] LLGL1        [781] SLC16A3      [782] VAV1
[783] NDRG1        [784] TNFRSF14
```

这785个基因是从原始15045个基因中，在所有 HER2+ 样本上联合筛选出的高变基因 (HVG)。

---

## 数据流全图: 从文件到模型输入

以 A1 样本为例:

```
文件层                              代码处理层                              模型输入层

ST-cnts/A1.tsv ──────┐
  346行 × 15045列     │   get_meta(): cnt.join(pos)
  行: "10x13"         ├──────────────────────┐
  列: 基因名          │                      │
  值: raw counts      │                      ▼
                      │            meta DataFrame
ST-spotfiles/         │            346行 × (15045基因 + 7坐标列)
A1_selection.tsv ─────┘                      │
  348行, 7列                                 │
  x, y, new_x, new_y,                       ├──→ exp_dict["A1"]
  pixel_x, pixel_y,                         │    = log(normalize(meta[785基因]))
  selected                                  │    shape: [346, 785] float
                                            │    → 模型的训练标签 exps
                                            │
                                            ├──→ center_dict["A1"]
                                            │    = floor(meta[['pixel_x','pixel_y']])
                                            │    shape: [346, 2] int
                                            │    如: [[4550, 2394], [4328, 2398], ...]
                                            │    → 用于裁切 patch
                                            │
                                            └──→ loc_dict["A1"]
                                                 = meta[['x','y']]
                                                 shape: [346, 2] int
                                                 如: [[22, 12], [21, 12], ...]
                                                 → 用于 calcADJ() 和 位置编码

ST-imgs/A/A1/
9769_C1_HE_small.jpg ──────────→ img_dict["A1"]
  6954×7435 像素, RGB            torch.Tensor
                                         │
                    center_dict ─────────→├──→ patches: [346, 3, 112, 112]
                    (pixel坐标)           │    以 (4550,2394) 为中心裁 [4494:4606, 2338:2450, :]
                                         │
                    loc_dict ────────────→├──→ positions: [346, 2] LongTensor
                    (网格坐标 3~26)       │    (输入 nn.Embedding(64, dim))
                                         │
                    loc_dict ────────────→└──→ adj: [346, 346] 邻接矩阵
                    (网格坐标)                 (calcADJ: 网格距离≤2 → 连边)

最终 DataLoader 输出 (batch_size=1):
  [patches,       positions,  exps,       adj,         oris,       sfs,    centers    ]
  [1,346,3,112,112] [1,346,2] [1,346,785] [1,346,346] [1,346,785] [1,346] [1,346,2]
```

---

# Part 2: 只有 H&E 图像，没有 spot 信息怎么办？

如果你只有一张 H&E 图像，没有 ST 测序数据（也就没有 spot 坐标和表达矩阵），你需要**自己创建虚拟的 spot 网格**来让模型进行预测。

### 核心思路

训练时必须有 ST 数据（图像 + 坐标 + 表达）。但**预测时只需要图像 + 坐标**，不需要表达矩阵。所以你可以：

1. 用公开的 ST 数据训练模型
2. 在你自己的 H&E 图像上创建一个虚拟的 spot 网格
3. 用训练好的模型预测每个虚拟 spot 的基因表达

### 具体步骤: 从纯 H&E 图像生成 spot 信息

```python
import numpy as np
import pandas as pd
from PIL import Image

# ============================================
# Step 1: 加载你的H&E图像
# ============================================
img = Image.open('my_esophagus_sample.tif')
img_array = np.array(img)
H, W, _ = img_array.shape
print(f"图像尺寸: {H} x {W}")

# ============================================
# Step 2: 检测组织区域 (排除背景)
# ============================================
# H&E图像中，背景通常是白色/浅灰色，组织区域有颜色
# 简单方法: 用灰度阈值
gray = np.mean(img_array, axis=2)           # 转灰度
tissue_mask = gray < 220                    # 白色背景 > 220, 组织 < 220
# 更精确的方法: 用大津阈值或颜色空间分析

# ============================================
# Step 3: 在组织区域上创建规则网格
# ============================================
patch_size = 112   # 与 Hist2ST 的 patch 大小一致
stride = 112       # 步长 = patch_size (不重叠)，也可以用 56 (50%重叠) 增加密度
margin = 56        # 边缘留白 = patch半径，避免裁切超出边界

spots = []
grid_x_id, grid_y_id = 0, 0

for px in range(margin, H - margin, stride):
    grid_y_id = 0
    for py in range(margin, W - margin, stride):
        # 检查该位置是否在组织区域内
        patch_region = tissue_mask[px-margin:px+margin, py-margin:py+margin]
        tissue_ratio = patch_region.mean()
        
        if tissue_ratio > 0.5:  # 至少50%是组织
            spots.append({
                'x': grid_x_id,        # 网格坐标 (用于Embedding)
                'y': grid_y_id,
                'pixel_x': float(px),   # 像素坐标 (用于裁切patch)
                'pixel_y': float(py),
            })
        grid_y_id += 1
    grid_x_id += 1

spots_df = pd.DataFrame(spots)
print(f"生成了 {len(spots_df)} 个 spots")
print(spots_df.head(10))

# ============================================
# Step 4: 保存为 Hist2ST 需要的格式
# ============================================
spots_df.to_csv('data/my_data/positions/MySample_selection.tsv', 
                sep='\t', index=False)

# ============================================
# Step 5: 可视化 spot 分布
# ============================================
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

axes[0].imshow(img_array)
axes[0].set_title('H&E Image')

axes[1].imshow(img_array)
axes[1].scatter(spots_df['pixel_y'], spots_df['pixel_x'], 
                c='red', s=5, alpha=0.5)
axes[1].set_title(f'Generated Spots (n={len(spots_df)})')

plt.tight_layout()
plt.savefig('spot_visualization.png', dpi=150)
plt.show()
```

### 关键注意事项

```
1. patch_size 和 stride 的选择:
   - patch_size 必须 = 112 (与训练时一致)
   - stride = 112: 不重叠，类似于真实 ST 的 spot 间距
   - stride = 56:  50% 重叠，分辨率更高但预测量翻倍
   - stride ≤ 56:  更密，但相邻 patch 高度相似，意义不大

2. 网格坐标 x, y 的设计 (⚠️ 重要踩坑点):
   - 必须是非负整数 (用于 nn.Embedding 查找)
   - 范围不能超过 n_pos (默认64)，即 x,y ∈ [0, 63]
   - 最好与 stride 成正比递增 (0, 1, 2, 3, ...)
   - **警告**: 标准 10x Visium 的 array_row 最大 ≈ 77, array_col 最大 ≈ 127
     直接用 Visium 的 array_row/array_col 喂 Hist2ST 会**越界**!
     解决方法二选一:
       (a) 把 n_pos 调大 (修改 Hist2ST 构造函数 n_pos=128)
       (b) 在数据预处理时把 array_row/col 做下采样或取模到 [0, 63]
     HER2ST 数据 x ∈ [3,26], y ∈ [12,28] 没问题，所以原代码用 64 够用。

3. 组织检测很重要:
   - 背景区域的 patch 没有意义，会引入噪声
   - 可以用更复杂的方法: 颜色空间转换(HSV/LAB)、形态学操作、预训练模型

4. 没有 count 矩阵怎么办:
   - 预测时不需要！模型只需要 patches + positions + adj
   - 但这意味着你无法在这些图像上评估预测质量
   - 评估需要通过其他方式（见下面的实验设计）
```

### 仅用于预测的简化 Dataset

```python
class PredictionDataset(torch.utils.data.Dataset):
    """只需要图像和坐标，不需要表达矩阵"""
    def __init__(self, image_path, spots_df, r=4, neighs=4, prune='NA'):
        super().__init__()
        self.r = 224 // r
        
        im = Image.open(image_path)
        self.img = torch.Tensor(np.array(im)).permute(1, 0, 2)  # [W, H, 3] — permute 后是 (W,H,3)，与训练 Dataset 一致，便于用 img[pixel_x, pixel_y] 索引
        
        self.centers = np.floor(spots_df[['pixel_x','pixel_y']].values).astype(int)
        self.positions = torch.LongTensor(spots_df[['x','y']].values)
        
        from graph_construction import calcADJ
        self.adj = calcADJ(spots_df[['x','y']].values, neighs, pruneTag=prune)
        
        # 预裁切所有patches
        n = len(self.centers)
        self.patches = torch.zeros((n, 3, 2*self.r, 2*self.r))
        for i in range(n):
            x, y = self.centers[i]
            patch = self.img[(x-self.r):(x+self.r), (y-self.r):(y+self.r), :]
            self.patches[i] = patch.permute(2, 0, 1)
    
    def __getitem__(self, index):
        # 返回格式与训练 Dataset 兼容
        # 注意: 没有 exps, oris, sfs — 预测时不需要
        dummy_exp = torch.zeros(len(self.centers), 785)  # 占位
        return [self.patches, self.positions, dummy_exp, 
                self.adj, dummy_exp, torch.ones(len(self.centers)),
                torch.Tensor(self.centers)]
    
    def __len__(self):
        return 1  # 只有一个样本
```

---

# Part 3: Esophagus 食管数据的完整实验设计

## 你的情况梳理

```
你有的:
  ✓ Esophagus 的 H&E 图像 (若干张)
  ✓ 部分图像有对应的 bulk RNAseq (sample-level, 不是 spot-level)
  ✗ 没有 esophagus 的空间转录组 (ST) 数据

你想做的:
  → 训练 Hist2ST 模型来预测 esophagus 上每个位置的基因表达
  → 用有 RNAseq 的样本做验证 (pseudo-bulk)
  → 对没有 RNAseq 的样本做纯预测
```

## 整体实验路线图

```
Phase 1: 数据准备
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ┌─────────────────┐     ┌─────────────────────┐
  │ 公开 Esophagus  │     │  你的 Esophagus      │
  │ ST 数据集       │     │  H&E + bulk RNAseq   │
  │ (图像+坐标+表达) │     │  (部分有，部分没有)    │
  └────────┬────────┘     └──────────┬──────────┘
           │                         │
           ▼                         ▼
  下载 & 整理成              在图像上生成虚拟 spot 网格
  Hist2ST 需要的格式

Phase 2: 模型训练
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ┌──────────────────────────────────┐
  │  用公开 Esophagus ST 数据训练     │
  │  Leave-one-out 交叉验证          │
  │  Spot-level 评估 (Pearson R)    │
  └────────────────┬─────────────────┘
                   │
                   ▼
  训练好的 Hist2ST 模型 (.ckpt)

Phase 3: 应用到你的数据
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ┌─────────────────────────┐     ┌─────────────────────────┐
  │  有 bulk RNAseq 的样本   │     │  没有 RNAseq 的样本      │
  │  → Pseudo-bulk 验证      │     │  → 纯预测               │
  └────────────┬────────────┘     └────────────┬────────────┘
               │                                │
               ▼                                ▼
  将 spot-level 预测聚合成           直接使用 spot-level
  sample-level pseudo-bulk,          预测做下游分析
  与真实 bulk RNAseq 比较            (空间可视化、区域识别等)

Phase 4: 下游分析
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  预测的 spot-level 基因表达矩阵
              │
              ├──→ 空间区域识别 (聚类)
              ├──→ 差异基因分析 (不同组织区域)
              ├──→ 空间基因表达可视化
              └──→ 与病理注释对比
```

---

## Phase 1 详解: 寻找公开 Esophagus ST 数据

### 搜索结论

**Human esophagus 的 10x Visium ST 数据极为稀缺。** 经过全面搜索 NCBI GEO、PubMed、CNCB 后，以下是所有可用数据的汇总：

> ⚠️ **数据集信息免责声明**
> 下面列出的样本数、文件结构、URL 是基于公开页面在某一时间点的检索结果。
> Visium 数据在不同 paper 中**列名差异很大** (`array_row` vs `row`、`pxl_row_in_fullres` vs `pixel_x` 等)，
> **TIFF 是 fullres 还是 hires 缩略图**也会决定 pixel 坐标是否需要乘 scalefactor。
> **使用前请务必到 GEO 页面核对实际 filelist，并解压一个样本验证字段名**。
> 配套 notebook 里有自动验证步骤。

---

### ★★★ 首选推荐: GSE246011 — 人类胃腺癌 Visium (最适合 Hist2ST)

| 项目 | 详情 |
|------|------|
| **论文** | METI: Deep profiling of tumor ecosystems by integrating cell morphology and spatial transcriptomics |
| **DOI** | 10.1038/s41467-024-51708-9 |
| **GEO** | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE246011 |
| **物种** | Human (人) |
| **组织** | 4 STAD (胃腺癌, G1-G4) + 2 BLCA (膀胱癌, B1-B2) + 1 LUAD (肺腺癌, 14C)，共 **7 个 Visium 样本** |
| **平台** | 10x Visium |
| **关键优势** | 每个样本都有 **TIFF 图像 + count 矩阵 (CSV) + spot 坐标 (CSV)**，格式扁平 |
| **整包大小** | `GSE246011_RAW.tar` ≈ **198 MB** |
| **⚠️ 注意** | TIFF 文件只有 3-25 MB（远小于标准 Visium fullres TIFF 的 1-2 GB），**很可能是缩略图而非全分辨率**。这意味着 spot_coordinates.csv 里的 pixel 坐标可能需要重新缩放才能对齐到提供的 TIFF。配套 notebook 里有验证脚本。 |
| **为什么首选** | (1) 人类消化道肿瘤，与 esophagus 较相近 (2) 数据结构相对扁平 (3) 论文本身做的就是形态+ST整合分析 |

**每个样本包含 4 个文件** (以 STAD-G1 为例，下面是真实 filelist 中的字节数):

```
GSM7853983_STAD-G1.tif.gz                  3.7 MB   ← H&E 切片图像 (TIFF, 疑似缩略图)
GSM7853983_STAD-G1-count.csv.gz            6.1 MB   ← 基因表达 count 矩阵 (CSV)
GSM7853983_STAD-G1_spot_coordinates.csv.gz  67 KB   ← Spot 坐标 (CSV)
GSM7853983_STAD-G1-Metadata.csv.gz          20 KB   ← 元数据 (CSV)
```

**完整样本清单**:

| GSM | 样本 | 类型 | TIFF 大小 | count 大小 |
|-----|------|------|----------|-----------|
| GSM7853983 | STAD-G1 | 胃腺癌 | 3.7 MB | 6.1 MB |
| GSM7853984 | STAD-G2 | 胃腺癌 | 6.1 MB | 26 MB |
| GSM7853985 | STAD-G3 | 胃腺癌 | 3.3 MB | 30 MB |
| GSM7853986 | STAD-G4 | 胃腺癌 | 5.4 MB | 16 MB |
| GSM7853987 | BLCA-B1 | 膀胱癌 | 21 MB | 14 MB |
| GSM7853988 | BLCA-B2 | 膀胱癌 | 26 MB | 18 MB |
| GSM8775962 | LUAD-14C | 肺腺癌 | 5.6 MB | 16 MB |

**下载命令** (整包，推荐):
```bash
mkdir -p data/GSE246011_RAW && cd data/GSE246011_RAW
wget https://ftp.ncbi.nlm.nih.gov/geo/series/GSE246nnn/GSE246011/suppl/GSE246011_RAW.tar
tar -xf GSE246011_RAW.tar
gunzip *.gz
```

配套的 `Hist2ST_workflow.ipynb` notebook 里已经写好了完整下载 + 解压 + 验证的代码。

---

### ★★ 备选2: GSE251950 — 人类胃癌 Visium (10个样本，量最大)

| 项目 | 详情 |
|------|------|
| **论文** | Spatial dissection of tumour microenvironments in gastric cancers |
| **DOI** | 10.1136/gutjnl-2024-332901 |
| **GEO** | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE251950 |
| **物种** | Human (人) |
| **组织** | 10 个胃癌样本 (filelist 显示 GSM7990473–GSM7990482) |
| **平台** | 10x Visium |
| **格式** | 每个样本打包为 .tar.gz (Space Ranger 完整输出) |
| **整包大小** | `GSE251950_RAW.tar` ≈ **668 MB** |

**下载命令**:
```bash
mkdir -p data/GSE251950_RAW && cd data/GSE251950_RAW
wget https://ftp.ncbi.nlm.nih.gov/geo/series/GSE251nnn/GSE251950/suppl/GSE251950_RAW.tar
tar -xf GSE251950_RAW.tar
# 每个样本是一个 .tar.gz，解压后包含完整的 spaceranger output
# 包内典型结构:  filtered_feature_bc_matrix/  spatial/{tissue_positions.csv, tissue_hires_image.png, scalefactors_json.json, ...}
```

**优势**: 样本量最大 (10 个)，标准 Space Ranger 输出，每个样本都有 `tissue_positions.csv` + `scalefactors_json.json`，pixel 坐标对齐有据可查
**劣势**: 数据以 Space Ranger tar 包形式提供，需要自行提取图像和坐标；解压后每个样本通常没有 fullres TIFF（一般只有 tissue_hires_image.png），因此 pixel 坐标必须乘 `tissue_hires_scalef`

---

### ★★ 备选3: GSE271795 — 小鼠食管 Visium (唯一真正的食管数据)

| 项目 | 详情 |
|------|------|
| **论文** | Lgr5 Marks Stem/Progenitor Cells in Mouse Esophagus |
| **DOI** | 10.1038/s41467-024-51559-4 |
| **GEO** | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE271795 |
| **物种** | Mouse (小鼠) ⚠️ |
| **组织** | 胚胎/新生小鼠食管 (E13.5, E16.5, P0×2) |
| **平台** | 10x Visium |
| **样本数** | 4 |

**每个样本的文件 (标准 Space Ranger 输出)**:
```
GSM8385442_E13_5_tissue_hires_image.png.gz    ← H&E图像 (高分辨率)
GSM8385442_E13_5_tissue_lowres_image.png.gz   ← H&E图像 (低分辨率)
GSM8385442_E13_5_matrix.mtx.gz               ← count矩阵 (sparse)
GSM8385442_E13_5_barcodes.tsv.gz             ← barcode列表
GSM8385442_E13_5_features.tsv.gz             ← 基因列表
GSM8385442_E13_5_tissue_positions.csv.gz     ← spot坐标
GSM8385442_E13_5_scalefactors_json.json.gz   ← 缩放因子
GSM8385442_E13_5_aligned_fiducials.jpg.gz    ← fiducial对齐图
GSM8385442_E13_5_detected_tissue_image.jpg.gz ← 组织检测结果
```

**下载命令**:
```bash
wget ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE271nnn/GSE271795/suppl/GSE271795_RAW.tar
tar -xf GSE271795_RAW.tar
gunzip *.gz
```

**优势**: 唯一的食管 Visium 数据，完整 Space Ranger 输出  
**劣势**: 小鼠而非人类，胚胎/新生期组织（不是成年/肿瘤）

---

## Phase 1 补充: 人类 ESCC 公开空间转录组数据集

> 把本模型迁移到食管鳞癌 (ESCC) 时，需要先找到真正可用的人类 ESCC 空间转录组数据。
> 这部分的完整调研（4 个真 Visium 候选 + 平台甄别 + 假阳性排除）整理在独立文档：
> **[`docs/05_escc_public_st_datasets.md`](05_escc_public_st_datasets.md)**。
>
> 一句话结论：截至 2026-06，能直接下载的人类 ESCC 10x Visium ≈ 0，真 Visium 的 ESCC 数据
> 都处于 embargo / 受限申请状态；一个常见硬障碍是很多数据库只存测序数据、不存 H&E 图像。

### 数据格式转换: GSE246011 → Hist2ST

GSE246011 的数据格式 (CSV + TIFF) 与 Hist2ST 期望的格式非常接近，转换简单：

```python
import pandas as pd
import numpy as np
from PIL import Image
import scanpy as sc
import os

# ============================================
# 转换 GSE246011 数据为 Hist2ST 格式
# ============================================

# 假设下载并解压后文件在 data/GSE246011_RAW/ 目录:
#   GSM7853983_STAD-G1.tif
#   GSM7853983_STAD-G1-count.csv
#   GSM7853983_STAD-G1_spot_coordinates.csv
#   GSM7853983_STAD-G1-Metadata.csv
#   ... (G2, G3, G4 类似)

raw_dir = 'data/GSE246011_RAW'
out_dir = 'data/gastric_st'
os.makedirs(f'{out_dir}/images', exist_ok=True)
os.makedirs(f'{out_dir}/counts', exist_ok=True)
os.makedirs(f'{out_dir}/positions', exist_ok=True)

samples = {
    'STAD-G1': 'GSM7853983',
    'STAD-G2': 'GSM7853984',
    'STAD-G3': 'GSM7853985',
    'STAD-G4': 'GSM7853986',
}

for sample_name, gsm_id in samples.items():
    print(f"Processing {sample_name}...")
    
    # 1. 读取 count 矩阵
    count_path = f'{raw_dir}/{gsm_id}_{sample_name}-count.csv'
    count_df = pd.read_csv(count_path, index_col=0)
    # count_df: 行=barcode, 列=基因名, 值=count
    
    # 2. 读取 spot 坐标
    coord_path = f'{raw_dir}/{gsm_id}_{sample_name}_spot_coordinates.csv'
    coord_df = pd.read_csv(coord_path, index_col=0)
    # coord_df 通常包含: barcode, in_tissue, array_row, array_col, 
    #                    pxl_row_in_fullres, pxl_col_in_fullres
    
    # 3. 只保留组织上的 spot
    if 'in_tissue' in coord_df.columns:
        tissue_mask = coord_df['in_tissue'] == 1
        coord_df = coord_df[tissue_mask]
        count_df = count_df.loc[coord_df.index]
    
    # 4. 生成 Hist2ST 格式的 spot ID
    # 确定网格坐标列名 (可能是 array_row/array_col 或 row/col)
    if 'array_row' in coord_df.columns:
        grid_x = coord_df['array_row'].values.astype(int)
        grid_y = coord_df['array_col'].values.astype(int)
    else:
        # 如果没有标准列名，用像素坐标除以间距生成网格坐标
        grid_x = np.arange(len(coord_df))
        grid_y = np.zeros(len(coord_df), dtype=int)
    
    # 确定像素坐标列名
    if 'pxl_row_in_fullres' in coord_df.columns:
        pixel_x = coord_df['pxl_row_in_fullres'].values
        pixel_y = coord_df['pxl_col_in_fullres'].values
    elif 'pixel_x' in coord_df.columns:
        pixel_x = coord_df['pixel_x'].values
        pixel_y = coord_df['pixel_y'].values
    else:
        # 尝试其他常见列名
        cols = coord_df.columns.tolist()
        print(f"  Warning: 未知坐标列名: {cols}")
        print(f"  请手动检查并修改代码")
        continue
    
    # 5. 保存 count 矩阵 (Hist2ST格式: 行索引="14x20"格式)
    spot_ids = [f"{x}x{y}" for x, y in zip(grid_x, grid_y)]
    count_df.index = spot_ids
    count_df.to_csv(f'{out_dir}/counts/{sample_name}.tsv', sep='\t')
    
    # 6. 保存坐标文件
    pos_df = pd.DataFrame({
        'x': grid_x,
        'y': grid_y,
        'pixel_x': pixel_x,
        'pixel_y': pixel_y,
    })
    pos_df.to_csv(f'{out_dir}/positions/{sample_name}_selection.tsv', 
                  sep='\t', index=False)
    
    # 7. 拷贝/链接图像
    img_src = f'{raw_dir}/{gsm_id}_{sample_name}.tif'
    img_dst = f'{out_dir}/images/{sample_name}.tif'
    os.symlink(os.path.abspath(img_src), img_dst)  # 或 shutil.copy
    
    print(f"  → {len(count_df)} spots, {count_df.shape[1]} genes")

# ============================================
# 选择高变基因 (在所有样本上联合选择)
# ============================================
all_counts = []
for sample_name in samples:
    df = pd.read_csv(f'{out_dir}/counts/{sample_name}.tsv', sep='\t', index_col=0)
    all_counts.append(df)

combined = pd.concat(all_counts, axis=0).fillna(0)
adata = sc.AnnData(combined)
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=1000)

hvg = adata.var_names[adata.var.highly_variable].tolist()
np.save(f'{out_dir}/gastric_hvg_1000.npy', hvg)
print(f"Selected {len(hvg)} highly variable genes")
```

> ⚠️ **维度踩坑提示**: 这里选的是 **1000** 个基因（命名 `gastric_hvg_1000.npy`），而 HER2ST 自带的 `her_hvg_cut_1000.npy` 实际只有 **785** 个。两套 HVG 列表基因数不同，**不能混用**：如果你用这份 1000 基因的 npy 训练/预测，必须把模型的 `n_genes` 同步改成 1000，否则会维度不匹配报错。换数据集时务必让 `n_genes` == 实际加载的 HVG 列表长度（`len(np.load(...))`）。

### 数据格式转换: GSE271795 (Space Ranger 输出) → Hist2ST

```python
import scanpy as sc
import json

# Space Ranger 输出的标准结构:
#   tissue_hires_image.png   ← H&E 图像
#   matrix.mtx + barcodes.tsv + features.tsv  ← count矩阵
#   tissue_positions.csv     ← spot坐标
#   scalefactors_json.json   ← 缩放因子

sample_name = 'E13_5'
prefix = f'data/GSE271795_RAW/GSM8385442_{sample_name}'

# 1. 读取 count 矩阵
import scipy.io
matrix = scipy.io.mmread(f'{prefix}_matrix.mtx')
barcodes = pd.read_csv(f'{prefix}_barcodes.tsv', header=None)[0].tolist()
features = pd.read_csv(f'{prefix}_features.tsv', sep='\t', header=None)[1].tolist()
count_df = pd.DataFrame(matrix.toarray().T, index=barcodes, columns=features)

# 2. 读取坐标
pos_df = pd.read_csv(f'{prefix}_tissue_positions.csv')
# 列: barcode, in_tissue, array_row, array_col, pxl_row_in_fullres, pxl_col_in_fullres

# 3. 读取缩放因子
with open(f'{prefix}_scalefactors_json.json') as f:
    sf = json.load(f)
# sf['tissue_hires_scalef'] = hires图像相对于全分辨率的缩放比

# 4. 关键: 像素坐标对应哪个图像?
# tissue_positions.csv 中的 pxl_row/col_in_fullres 对应原始全分辨率图像
# 但 supplementary 中只有 hires 图像
# 所以需要: pixel_coord_for_hires = pxl_in_fullres * tissue_hires_scalef
scale = sf['tissue_hires_scalef']

pos_tissue = pos_df[pos_df['in_tissue'] == 1].copy()
grid_x = pos_tissue['array_row'].values.astype(int)
grid_y = pos_tissue['array_col'].values.astype(int)
pixel_x = (pos_tissue['pxl_row_in_fullres'].values * scale).astype(int)
pixel_y = (pos_tissue['pxl_col_in_fullres'].values * scale).astype(int)

# 然后保存为 Hist2ST 格式 (同上)
```

**坐标系注意事项**:

```
10x Visium 坐标系 vs Hist2ST:
  - tissue_positions.csv 中:
    barcode, in_tissue, array_row, array_col, pxl_row_in_fullres, pxl_col_in_fullres
  
  - array_row/col → Hist2ST 的 x/y (位置编码 + 邻接矩阵)
  - pxl_row/col_in_fullres → Hist2ST 的 pixel_x/pixel_y (裁切patch用)
  
  关键检查:
  1. pixel坐标是否对应你使用的图像版本 (fullres vs hires vs lowres)
  2. 确保 pixel_coord ± 56 不超出图像边界
  3. 如果用 hires 图像，需要乘以 scalefactor
  4. 建议: 加载图像后画出 spot 位置验证对齐是否正确
```

---

## Phase 2 详解: 训练模型

```python
# ============================================
# 用公开 esophagus ST 数据训练
# ============================================

# 假设你找到了 N 个 esophagus ST 样本
# 已转换为 Hist2ST 格式, 放在 data/eso_st/

# 方案1: Leave-one-out 交叉验证 (样本少时)
for fold in range(N):
    python HIST2ST_train.py \
        --data eso_st \          # 需要修改代码支持新数据集
        --fold {fold} \
        --epochs 350 \
        --gpu 0 \
        --tag 5-7-2-8-4-16-32 \
        --zinb 0.25 \
        --bake 5 \
        --lamb 0.5 \
        --prune NA \             # Visium 用 NA (不是规则网格)
        --neighbor 4

# 方案2: 全部数据训练，留你自己的数据做验证
# (如果公开数据量够大)
```

**需要修改的代码**: 你需要在 `dataset.py` 中新增一个 Dataset 类（或修改已有的类），指向你的数据目录。参考之前教程中的 `MySTDataset` 模板。

---

## Phase 3 详解: Pseudo-bulk 验证

这是你最关键的问题。你有 sample-level 的 bulk RNAseq，但模型输出的是 spot-level 的预测。如何对比？

### 什么是 Pseudo-bulk？

```
Pseudo-bulk = 把一个样本上所有 spot 的预测值聚合成一个 sample-level 的值

真正的 ST:    spot1: [g1=2, g2=5, g3=0, ...]
              spot2: [g1=0, g2=3, g3=1, ...]
              spot3: [g1=4, g2=0, g3=2, ...]
              ...
                        ↓ 聚合 (求和 或 求均值)
Pseudo-bulk:  sample: [g1=6, g2=8, g3=3, ...]   ← 与 bulk RNAseq 比较
```

### Pseudo-bulk 验证代码

```python
import numpy as np
import anndata as ad
from scipy.stats import pearsonr, spearmanr

# ============================================
# Step 1: 用训练好的模型预测
# ============================================
# 加载你的 esophagus 图像 (有 bulk RNAseq 的那些)
# 生成虚拟 spot 网格 (见 Part 2)
# 运行模型预测

model = Hist2ST(...)
model.load_state_dict(torch.load('model/eso_model.ckpt'))
pred_adata, _ = test(model, my_data_loader, device='cuda')
# pred_adata.X shape: [N_spots, N_genes]

# ============================================
# Step 2: 聚合为 pseudo-bulk
# ============================================
# 方法1: 直接对 log-normalized 值取均值 (推荐)
pseudo_bulk_mean = pred_adata.X.mean(axis=0)   # [N_genes]

# 方法2: 对 log-normalized 值求和
pseudo_bulk_sum = pred_adata.X.sum(axis=0)     # [N_genes]

# 方法3: 先 expm1 还原到 library-size-normalized count, 再求和, 再 log
# ⚠️ 注意: 模型输出是 scp.transform.log(library_size_normalize(raw)) (即 log1p(LSN))
#         expm1 只能还原到 LSN 空间, **不是** raw UMI count
#         所以 bulk RNA-seq 也必须做相同的 library-size + log 处理才能对比
pred_lsn = np.expm1(pred_adata.X)              # log1p → LSN (library-size-normalized)
pseudo_bulk_lsn = pred_lsn.sum(axis=0)         # 跨 spot 聚合
pseudo_bulk_log = np.log1p(pseudo_bulk_lsn)    # 重新 log，与 bulk RNA-seq 的 log(CPM+1) 比较

# ============================================
# Step 3: 准备 bulk RNAseq 数据 (同一个样本)
# ============================================
# 你的 bulk RNAseq 数据也需要做相同的预处理:
#   raw counts → normalize → log1p
# 关键: 只取与模型预测相同的基因!
gene_list = np.load('data/eso_hvg_1000.npy', allow_pickle=True)
bulk_expression = bulk_df[gene_list].values.flatten()   # [N_genes]

# ============================================
# Step 4: 比较
# ============================================
# Pearson correlation (overall)
r_overall, pval = pearsonr(pseudo_bulk_mean, bulk_expression)
print(f"Overall Pearson R: {r_overall:.4f}, p={pval:.2e}")

# Spearman correlation (rank-based, 更稳健)
rho, pval = spearmanr(pseudo_bulk_mean, bulk_expression)
print(f"Overall Spearman rho: {rho:.4f}, p={pval:.2e}")

# 散点图
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 8))
plt.scatter(bulk_expression, pseudo_bulk_mean, alpha=0.3, s=10)
plt.xlabel('Bulk RNAseq (log-normalized)')
plt.ylabel('Predicted Pseudo-bulk (log-normalized)')
plt.title(f'Pseudo-bulk Validation\nPearson R={r_overall:.3f}')

# 标注一些关键基因
for gene_name, bx, py in zip(gene_list, bulk_expression, pseudo_bulk_mean):
    if abs(bx - py) > 2:  # 标注偏差大的基因
        plt.annotate(gene_name, (bx, py), fontsize=6)

plt.plot([0, max(bulk_expression)], [0, max(bulk_expression)], 
         'r--', alpha=0.5, label='y=x')
plt.legend()
plt.tight_layout()
plt.savefig('pseudo_bulk_validation.png', dpi=150)
plt.show()

# ============================================
# Step 5: 多样本汇总
# ============================================
# 对所有有 bulk RNAseq 的样本重复上述过程
all_R = []
for sample_name in samples_with_rnaseq:
    # ... 预测 + pseudo-bulk + 比较 ...
    all_R.append(r_value)

print(f"跨样本平均 Pearson R: {np.mean(all_R):.4f} ± {np.std(all_R):.4f}")
```

### Pseudo-bulk 验证的局限性和注意事项

```
1. 基因集对齐:
   - 模型只预测训练时选定的高变基因 (如 785 个)
   - bulk RNAseq 检测全部基因 (2万+)
   - 对比时只能比较两者的交集基因
   - 可能很多高变基因在 bulk 中表达量很低 (因为空间差异被平均掉了)

2. 预处理一致性:
   - 模型输出是 log(library_size_normalized(count)) 空间的值
   - bulk RNAseq 也需要做类似的 normalization
   - 推荐: TPM → log1p(TPM) 或 CPM → log1p(CPM)

3. 聚合方式:
   - 真实的 bulk RNAseq 是所有细胞 RNA 的混合
   - Pseudo-bulk 理论上应该是 count 的加和再归一化
   - 但实际操作中 mean 和 sum 在相关性评估时差异不大

4. 合理的期望值:
   - Pseudo-bulk vs bulk 的相关性通常在 0.3~0.7
   - 原因: (a) 模型预测本身有误差
   -        (b) 虚拟 spot 不完全覆盖真实组织
   -        (c) bulk 包含了切片厚度方向的信息，而 ST 只看表面
   -        (d) 高变基因在 bulk 中可能被稀释

5. 更好的评估 — 按基因类别分析:
   - 把基因按功能分组 (如: 结构基因, 免疫相关, 代谢相关)
   - 分别计算每组基因的 pseudo-bulk 相关性
   - 高表达基因通常比低表达基因相关性更高
```

---

## Phase 4 详解: 对没有 RNAseq 的样本做预测和下游分析

```python
# ============================================
# 预测
# ============================================
# 对每张 H&E 图像:
# 1. 生成虚拟 spot 网格 (见 Part 2)
# 2. 用模型预测

pred_adata, _ = test(model, my_loader, device='cuda')
# pred_adata.X:           [N_spots, N_genes] — 预测的基因表达
# pred_adata.obsm['spatial']:  [N_spots, 2]  — spot 坐标

# ============================================
# 下游分析 1: 空间区域识别
# ============================================
import scanpy as sc

# PCA + 聚类
sc.pp.pca(pred_adata)
sc.pp.neighbors(pred_adata)
sc.tl.leiden(pred_adata, resolution=0.5)

# 空间可视化聚类结果
sc.pl.spatial(pred_adata, img=None, color='leiden', spot_size=112)
# → 可以看到不同组织区域 (上皮、固有层、黏膜肌层等)

# ============================================
# 下游分析 2: 空间基因表达可视化
# ============================================
# 查看特定基因的空间分布
genes_of_interest = ['KRT5', 'KRT14', 'VIM', 'COL1A1']  # 食管相关标志物
sc.pl.spatial(pred_adata, img=None, color=genes_of_interest, spot_size=112)

# ============================================
# 下游分析 3: 差异基因分析
# ============================================
# 不同聚类/区域之间的差异基因
sc.tl.rank_genes_groups(pred_adata, groupby='leiden', method='wilcoxon')
sc.pl.rank_genes_groups(pred_adata, n_genes=20)

# ============================================
# 下游分析 4: 与病理注释对比
# ============================================
# 如果你有病理医生的区域标注，可以比较:
# - 模型预测的聚类 vs 病理标注的区域
# - 计算 ARI, NMI 等指标
```

---

## 完整实验设计检查清单

```
□ Phase 0: 可行性评估
  □ 搜索公开 esophagus ST 数据，确认有几个样本可用
  □ 确认你的 H&E 图像质量和分辨率足够 (每个 spot 112×112 需要足够的细节)
  □ 确认 bulk RNAseq 的基因覆盖度

□ Phase 1: 数据准备
  □ 下载公开 ST 数据
  □ 转换为 Hist2ST 格式 (counts.tsv + positions.tsv + image)
  □ 选择高变基因 (在公开 ST 数据上选)
  □ 在你的 H&E 图像上生成虚拟 spot 网格
  □ 可视化确认 spot 覆盖了组织区域

□ Phase 2: 模型训练
  □ 修改 dataset.py 支持你的数据格式
  □ 在公开 ST 数据上训练 (交叉验证)
  □ 记录 spot-level Pearson R (这是模型能力的上限)
  □ 选择最佳超参数

□ Phase 3: 验证
  □ 对有 bulk RNAseq 的样本做预测
  □ 计算 pseudo-bulk 并与 bulk RNAseq 比较
  □ 分析哪些基因/基因类别预测较好
  □ 确认结果合理再继续

□ Phase 4: 应用
  □ 对所有样本做预测
  □ 空间聚类和区域识别
  □ 差异基因分析
  □ 结果可视化
  □ 生物学解读

□ 论文中需要展示的 Figure:
  □ Fig 1: 方法流程图
  □ Fig 2: 公开 ST 数据上的交叉验证结果 (Pearson R)
  □ Fig 3: Pseudo-bulk 验证 (散点图 + 相关系数)
  □ Fig 4: 空间区域识别 vs 病理标注
  □ Fig 5: 关键基因的空间分布
  □ Fig S: 超参数消融实验, 不同基因的预测质量分布
```

---

## 关键参数速查表

| 参数 | 默认值 | 说明 |
|------|--------|------|
| **模型结构** |||
| kernel_size | 5 | ConvMixer depthwise 卷积核大小 |
| patch_size | 7 | Patch Embedding 步长 |
| depth1 | 2 | ConvMixer 层数 (视觉特征) |
| depth2 | 8 | Transformer Attention 层数 (全局上下文) |
| depth3 | 4 | GNN 层数 (空间邻域) |
| heads | 16 | Attention 头数 |
| channel | 32 | ConvMixer 通道数 |
| n_genes | 785/171 | 基因数 (HER2+=785, cSCC=171) |
| **训练参数** |||
| lr | 1e-5 | 学习率 |
| epochs | 350 | 训练轮数 |
| dropout | 0.2 | Dropout 率 |
| zinb | 0.25 | ZINB loss 权重 (0=不使用) |
| bake | 5 | 自蒸馏增强图像数 (0=不使用) |
| lamb | 0.5 | 自蒸馏 loss 权重 |
| **数据参数** |||
| r | 4 | patch 大小: (224/r)×2 = 112 像素 |
| neighbor | 4 | GNN 邻居数 |
| prune | Grid/NA/STD | 边剪枝: Grid=只保留距离≤2的近邻 (规则网格用), NA=不剪枝 (Visium六角形排列用), STD=用 mean+std 做距离阈值 |
| policy | mean | GNN 聚合: mean 或 max |

---

## FAQ

**Q: 我有 10x Visium 数据，能用吗？**
可以。设 `prune='NA'`（Visium 是六角形排列），从 spaceranger 输出获取坐标，转换为 `x, y, pixel_x, pixel_y` 格式。

**Q: 需要多少训练样本？**
论文用约 30 个切片。得益于自蒸馏，少量样本也能获得合理结果。但越多越好。

**Q: 训练多长时间？**
单卡 GPU，HER2+ 350 epochs 约 2-4 小时。

**Q: 为什么 batch_size=1？**
每个切片的 spot 数量不同，无法对齐成固定 batch。

**Q: pixel 坐标不准怎么办？**
必须精确！确保 `pixel坐标 ± 56` 不超出图像边界。

**Q: 可以不用 ZINB / 自蒸馏吗？**
可以。`zinb=0` 只用 MSE；`bake=0` 关闭自蒸馏。但两者通常能提升效果。

**Q: 用 breast cancer 的模型直接预测 esophagus 可以吗？**
不推荐。不同组织的形态-基因表达映射关系差异很大。模型学到的是"这种形态的细胞表达什么基因"，breast 和 esophagus 的细胞类型和组织结构不同。应该用 esophagus (或相近消化道组织) 的 ST 数据重新训练。

**Q: Pseudo-bulk 验证的相关系数多少算好？**
0.3~0.5 算合理，0.5~0.7 算好，>0.7 非常好。要考虑：(a) bulk 包含切片厚度信息而 ST 只看表面，(b) 虚拟 spot 不完全等价于真实测序的 spot。

---

## 总结

```
Hist2ST 核心概念:

输入: H&E 组织图像 + spot 空间坐标
        ↓
裁 patch → ConvMixer (视觉) → 1×1 Conv 投影成 token
        ↓
+ 位置编码 → Transformer (全局)
        ↓
+ 邻接矩阵 → GNN + JK-Net LSTM (空间邻域 + 跨层聚合)
        ↓
Gene Head (MSE) ‖ ZINB 三个头 (m, d, π)
        ↓
+ Self-Distillation (bake 个增强 → 注意力加权 ensemble)
        ↓
输出: 每个 spot 的基因表达预测值

训练需要: 图像 + 坐标 + 基因表达 (标签)    ← 公开 ST 数据提供
预测只需: 图像 + 坐标                       ← 你自己生成 spot 网格
验证方式: pseudo-bulk vs bulk RNAseq        ← 你现有的数据可以做

核心价值: 用廉价的 H&E 图像替代昂贵的 ST 测序
```

---

## 配套资源

- **`Hist2ST_workflow.ipynb`**: 配套 notebook，包含可执行的代码 chunk —— HER2ST 数据结构探索、模型组件演示、GSE246011/GSE251950 数据转换、训练/验证/预测完整 workflow。本文档只讲"为什么"，notebook 讲"怎么跑"。
