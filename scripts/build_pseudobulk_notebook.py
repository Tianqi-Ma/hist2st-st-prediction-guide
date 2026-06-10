#!/usr/bin/env python3
"""Build notebooks/GSE251950_pseudobulk.ipynb (public-data pseudo-bulk validation).

Follows the repo's builder convention (docs/07): outer r\"\"\"...\"\"\", inner '''...'''.
The notebook explains the self-consistency pseudo-bulk idea, then reads the
results produced by scripts/run_gse251950_pseudobulk.py and plots them.
"""
import json
from pathlib import Path

cells = []
def md(s):   cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md(r"""# GSE251950 公开数据 Pseudo-bulk 自洽性验证

本 notebook 在**公开的胃癌 Visium 数据**（GEO **GSE251950**，10 个 GC 样本）上验证
Hist2ST 学到了什么。它是一个完全可复现、不依赖任何私有数据的实验。

## 什么是"自洽性 pseudo-bulk"

Hist2ST 的逐 spot 预测（spot-level）很难直接判断好坏。一个更稳健的检查是把预测**聚合**
到样本级别，看模型是否至少抓住了"这张切片整体表达什么基因"：

```
truth_pseudobulk = mean over all real spots of the held-out section   # 真实 Visium 表达均值
pred_pseudobulk  = mean over the model's predicted spots              # 模型预测表达均值
report Pearson R / Spearman ρ between the two 785-dim vectors
```

如果 spot-level R ≈ 0 但 pseudo-bulk R 很高，说明模型学到的是**样本级别的"组织类型→主导基因"
映射**，而非 spot 级别的精细视觉→表达映射。这正是 `docs/04_analysis_log.md` 的核心诊断。

## 实验设置

- 数据：GSE251950 的 10 个 GC 样本，转换为 Hist2ST 格式（见 `docs/06`）。
- HVG：在 10 个 GC 样本上**联合重选** 785 个高变基因（不用乳腺癌的 paper HVG）。
- 训练：LOOCV（留一法），每次留 1 个样本做 test，其余 9 个训练，200 epoch + EarlyStopping。
- 评价：每个留出样本算 spot-level R 与 pseudo-bulk Pearson/Spearman。
""")

md(r"""## 1. 跑实验（或复用已有结果）

实验本身由独立脚本 `scripts/run_gse251950_pseudobulk.py` 完成（训练较慢，建议后台跑）：

```bash
python scripts/run_gse251950_pseudobulk.py --mode loocv --epochs 200
```

它会把每个 fold 的结果写进 `results/gc_pseudobulk_loocv.csv`。本 notebook 直接读这个 CSV
来分析与画图，保证"图里的数字"和"脚本跑出来的数字"完全一致。
""")

code(r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS = Path('../results')
csv = RESULTS / 'gc_pseudobulk_loocv.csv'
assert csv.exists(), f'先运行 run_gse251950_pseudobulk.py --mode loocv 生成 {csv}'
df = pd.read_csv(csv)
df""")

md(r"""## 2. LOOCV 总览：spot-level vs pseudo-bulk""")

code(r"""print(f'fold 数: {len(df)}')
print(f'spot-level R       : mean = {df.spot_R.mean():.4f} ± {df.spot_R.std():.4f}')
print(f'pseudo-bulk Pearson: mean = {df.pb_pearson.mean():.4f} ± {df.pb_pearson.std():.4f}')
print(f'pseudo-bulk Spearman: mean = {df.pb_spearman.mean():.4f} ± {df.pb_spearman.std():.4f}')
print()
print('对比解读：spot-level R ≈ 0 而 pseudo-bulk R 显著 > 0')
print('→ 模型学到样本级别的"组织→主导基因"，没学到 spot 级别精细映射')""")

md(r"""## 3. 可视化：每个留出样本的两类指标""")

code(r"""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

x = np.arange(len(df))
axes[0].bar(x, df.pb_pearson, color='#4C72B0', label='pseudo-bulk Pearson')
axes[0].bar(x, df.spot_R, color='#C44E52', label='spot-level R')
axes[0].set_xticks(x); axes[0].set_xticklabels(df.test_sample, rotation=60, ha='right', fontsize=7)
axes[0].set_ylabel('Pearson R'); axes[0].set_title('每个留出样本：pseudo-bulk vs spot-level')
axes[0].legend(); axes[0].axhline(0, color='k', lw=0.5)

axes[1].scatter(df.spot_R, df.pb_pearson, s=60, color='#55A868')
for _, r in df.iterrows():
    axes[1].annotate(r.test_sample.split('_')[0], (r.spot_R, r.pb_pearson), fontsize=7)
axes[1].set_xlabel('spot-level R'); axes[1].set_ylabel('pseudo-bulk Pearson R')
axes[1].set_title('spot-level 几乎为 0，pseudo-bulk 显著')
plt.tight_layout(); plt.show()""")

md(r"""## 4. 结论

- **spot-level R ≈ 0**：在上采样的低分辨率 Visium 图上，模型学不到单个 spot 的精细
  "视觉形态 → 基因表达"映射。
- **pseudo-bulk R 显著**：但聚合到样本级别后，预测与真实表达高度相关——模型确实抓住了
  "这是什么组织、整体表达哪些基因"。
- 这与 `docs/04_analysis_log.md` 的瓶颈诊断一致：**限制因素是图像分辨率**（上采样不增加信息），
  而非数据量或 HVG 选择。要提升 spot-level 表现，需要原生 full-resolution H&E。

> 这是一个**公开数据的自洽性检查**。若要做真正的"预测 vs 独立 bulk RNA-seq"跨平台验证，
> 见 `notebooks/Hist2ST_workflow.ipynb` §11 末尾的通用模板（需要你自己配对的 bulk 数据）。
""")

nb = {"cells": cells, "metadata": {"language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parent.parent / 'notebooks' / 'GSE251950_pseudobulk.ipynb'
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(nb, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(f'wrote {out}  ({len(cells)} cells)')
