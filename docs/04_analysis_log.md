# 完整分析日志：决策、踩坑与瓶颈诊断 / Analysis Log

> 这份日志记录在公开胃癌 Visium 数据（GSE246011 STAD + GSE251950 GC）上把 Hist2ST 跑起来、
> 调出可解释结果的**完整迭代过程**——包括失败的尝试和被推翻的判断。目的是让读者看到
> "为什么这么做"，而不只是最终结论。所有数字均为实跑得到、可复现。

## 背景

- Notebook 已跑通一遍 5-epoch smoke test，LOOCV mean spot-level R ≈ 0.0008，等于"完全没学到"。
- 需要回答三件事：训练多少 epoch？瓶颈在哪？怎么验证模型确实学到了东西？

---

## 决策一：训练多少 epoch？

### 三种思路

| 思路 | 数值 | 评价 |
|------|------|------|
| 简单按 paper | 350 | 公平、保证收敛；但小数据上 350 epoch ~12 小时且大概率过拟合 |
| 按数据量缩放 | 350 × (4/30) ≈ 47 | **错误前提**：数据量小 ≠ 收敛快；梯度更新更稀疏，反而需要更多 epoch |
| **收敛曲线 + EarlyStopping** | **200 + EarlyStopping** | 给足收敛余地，又能在 valid_loss 不再下降时及早停 |

**最终选择**：`max_epochs=200` + `EarlyStopping(monitor='valid_loss', mode='min', patience=8, min_delta=0.001)`，配合 `check_val_every_n_epoch=5`（即 40 epoch 不降才停）。

### ⚠️ 踩坑：`monitor='R'` 会让训练秒退

第一次用 `EarlyStopping(monitor='R', mode='max')` 想监控验证集 Pearson R，结果每个 fold 只跑了 5 epoch 就停，R 和旧版一模一样。

**根因链**：
1. `HIST2ST.validation_step` 用 `pearsonr` 逐基因算相关；
2. 表达**全 0 的基因** `pearsonr` 返回 `(nan, nan)`；
3. `R = torch.Tensor(r).mean()` 不是 `nanmean`，一个 NaN 就让整体 R = NaN；
4. PyTorch Lightning 的 EarlyStopping 默认 `check_finite=True`，看到 NaN 立即 stop。

**为什么旧 5-epoch 没踩**：旧 LOOCV 用 `check_val_every_n_epoch=n_epochs+1`（永不验证），旧 demo 验证但没挂 EarlyStopping callback，NaN 只写 log 不停训练。

**修复**：`monitor='valid_loss', mode='min'`（MSE，永不 NaN）。
这是经典的"潜在 bug 在 callback 接入时才被显式触发"。

### 结果（修复后）

- 总训练时间 ~22 分钟（4 STAD LOOCV）；EarlyStopping 在 70–75 epoch 触发，valid_loss 在 ~30–35 epoch 收敛。
- LOOCV 4 fold mean spot-level R = **0.0030 ± 0.0025**（< 0.02，仍"几乎没学到"）。
- **Pseudo-bulk** Pearson R = **0.515** (p=2.2e-54)，Spearman ρ = 0.666 —— 比 spot-level 高 ~170 倍。
- 仅图像 zero-shot 预测 top5 基因：REG1A / TFF1 / PSCA / RABAC1 / IGHM（4/5 是胃癌/胃黏膜相关）。

**诊断**：模型**没**学到 spot 级别的"视觉→表达"，但**学到了**样本级别的"组织类型→主导基因"。

---

## 决策二：训练时要不要做组织 QC 背景过滤？

**结论：公开 Visium 数据训练阶段不做 QC 过滤。**
- GEO 标准化数据已经过作者 QC，且只留 `in_tissue=1`，背景 spot 基本已排除；
- 公开 Visium 图是 lowres 上采样的，在低信息密度图上跑 QC 容易误报；
- 多一道链路多一层潜在 bug。

预测**自己的临床切片**时则建议加 QC（HistoQC 之类）——真实临床 H&E 常有 marker pen / 失焦 / 气泡，简单灰度阈值不够。注意 QC mask 只能用于它自己那批切片。

---

## Round 1：加数据 + 重选 HVG（联合改动）

为定位瓶颈，把训练集从 4 STAD 扩到 14 sample（+10 GC from GSE251950），并在 14 sample 上联合重选 HVG。

### ⚠️ 四次 OOM 踩坑（完整复盘）

这是整个项目最有教训价值的部分——同一个"内存"问题在四个不同尺度上反复出现。

**坑 1（误诊）**：第一次 Round 1（bake=2, max_spots=1500）45 分钟后 kernel died。当时因为单独跑 HVG 重选只用 15GB，**误判为 GPU OOM**。错。

**坑 2（找到真根因）**：改 bake=0 重跑，54 分钟又死。这次详查：
- `nvidia-smi`：GPU 只占 46MB → 不是 GPU OOM；
- `free -h`：105/125 GB used → 是 **CPU RAM** OOM；
- 算账：`ViT_GastricCombined.__init__` 把所有训练图像 load 成 float32 Tensor，13 个上采样后 ~28000² 的图 ≈ **100 GB**。
- **修复**：`img_dict` 改存 uint8 而非 float32（4× 省内存，100→25 GB）；`patches = torch.zeros(..., float32)` 自动 cast 回来，行为不变。

**坑 3（fold 间累积）**：uint8 修复后 fold 0 跑完、初始化 fold 1 时又死。根因：fold 0 的 `trainset/model/DataLoader` 在函数返回后没被立即 GC，fold 1 又分配 25 GB → 叠加撞墙。
- **修复**：fold 循环末尾 `del` 所有大对象 + `gc.collect() + torch.cuda.empty_cache()`，并加 `psutil` RAM 监控。

**坑 4（单 fold 内峰值）**：del + gc 也不够——单 fold `__init__` 里 `img_dict = {13 个 uint8 图}` = 25 GB 峰值从创建那刻就在。
- **真正修复（crop-then-discard）**：`__init__` 里逐样本 load 原图 → 立即裁出 1500 个 patch（每样本 56MB）→ `del` 原图。任意时刻只有"当前正在裁的那一张"在内存，单 fold RAM ~10 GB 峰值，持久占用 13×56MB ≈ 730MB。等价性：裁出的 patch 字节级一致，只是把"`__getitem__` 首次访问时裁"提前到"`__init__` 逐样本裁完丢原图"。

**教训**：
1. 不要凭空猜 OOM 是 CPU 还是 GPU——先看 `nvidia-smi` + `free -h` + `ps aux --sort=-%mem`。
2. 上采样图像看着 jpg 几十 MB，**float32 RAM 占用是 30–50 倍**。
3. 修好一个 OOM 不代表都修好了——同类问题在 intra-fold / inter-fold 不同尺度都要排查。
4. 承认初次诊断可能是错的（坑 1），不要止步于"看似合理的解释"。

### Round 1.A 结果（14 sample + 14-sample HVG + bake=0）

| 指标 | Round 0 (4 STAD) | Round 1.A (14 sample) | 变化 |
|------|------------------|------------------------|------|
| LOOCV mean spot-level R | 0.0030 ± 0.0025 | **0.0034 ± 0.0090** | mean 几乎不动；**std ×3.6** |
| Pseudo-bulk R (fold 0) | 0.515 | **0.624** | +0.109 ✓ |
| HVG 共有率 (R0 vs R1) | — | **14.3%** | 极低 |

**解读**：
- spot-level mean R 不动，但 std ×3.6 → 数据量起作用但**双向**（胃癌异质性对某些 fold 有帮助、对另一些是干扰）。
- HVG 共有率仅 14.3% → 4-sample HVG 大半是噪声，多 sample 重选更可信。
- Pseudo-bulk 明显提升 → 数据量让模型在**样本级别**学到更多。
- EarlyStopping 触发更早 → 模型在 lowres 图上**达到了信息上限**。

---

## 阶段性假设：瓶颈可能是图像分辨率

把三轮证据放一起，当时形成了一个**假设**（注意：这个假设后来被 full-resolution 对照实验**推翻**了，见文末）：

1. spot-level R ≈ 0 而 pseudo-bulk R ≈ 0.5–0.6 → 模型只能分辨"组织类型"，分辨不了"单个 spot 的精细形态→表达"。
2. 加 4× 数据、重选 HVG，spot-level R 仍不动 → **不是数据量、不是 HVG 选择**的问题。
3. 训练用的图都是 lowres TIFF / hires PNG **上采样**出来的——112×112 patch 里的高频纹理是插值出来的假细节。

→ 由此**推测**：自蒸馏（正则化手段）治不了"信息不够"，跳过；真正的下一步应是提升输入图像信息量，即拿到 **full-resolution H&E** 来验证。

**这个推测听起来很合理，但我们没有止步于"听起来合理"——而是真的去拿了原图来验证。结果见文末"full-resolution 对照实验"，它推翻了这个假设。**

---

## GSE251950 验证：10 个 GC 样本的完整 LOOCV（可复现）

为了把前面的诊断在**更大的公开数据**上验证一遍，我们在 GSE251950 的 10 个胃癌样本上做了
完整 10-fold LOOCV（200 epoch + EarlyStopping，HVG 在 10 样本上联合重选）。脚本：
`scripts/run_gse251950_pseudobulk.py --mode loocv`，结果：`results/gc_pseudobulk_loocv.csv`。

| fold | test sample | spot-level R | pseudo-bulk R | epoch |
|------|-------------|--------------|----------------|-------|
| 0 | 20_00331 | 0.013 | 0.783 | 50 |
| 1 | 21_00731 | 0.023 | 0.889 | 65 |
| 2 | 21_00732 | 0.101 | 0.895 | 140 |
| 3 | 21_00733 | 0.104 | 0.847 | 160 |
| 4 | 21_00734 | 0.034 | 0.834 | 135 |
| 5 | 21_01251 | 0.001 | 0.782 | 50 |
| 6 | 21_01252 | 0.012 | 0.721 | 50 |
| 7 | 21_01253 | 0.007 | 0.706 | 55 |
| 8 | 21_01254 | 0.015 | 0.778 | 50 |
| 9 | 21_01675 | −0.001 | 0.846 | 60 |
| **mean** | | **0.031 ± 0.039** | **0.808 ± 0.065** | |

**三点观察**：

1. **pseudo-bulk 高度稳定**（0.71–0.90，10/10 fold p < 1e-119）→ 模型稳定抓住"样本级组织指纹"，
   且比早期 4-STAD 实验（0.515）更高、更稳。
2. **spot-level 仍低，但比 4-STAD 强一个量级**（0.031 vs 0.003）→ 数据量（4→10 样本）确实有用。
3. **训练量与 spot-level 强相关**：训练到 >100 epoch 才停的 fold（2/3/4）spot-level R 平均 **0.080**，
   ≤60 epoch 就停的（0/5/6/7/8/9）只有 **0.008**——相差 10 倍。说明 `monitor='valid_loss'` 的
   EarlyStopping 可能停早了（valid_loss 与 spot-level R 不严格同步），值得后续试"跑满 epoch"或改监控指标。

数据量/训练量能把 spot-level R 从 0 推到 0.03–0.10，但推不进"可用"区间（>0.15）。
当时据此推测"根本限制是上采样图像的信息量"——**这个推测下面被直接验证推翻了。**

---

## full-resolution 对照实验：推翻"分辨率瓶颈"假设

为验证"瓶颈是图像分辨率"这个假设，我们向数据作者拿到了 GSE251950 的**真·全分辨率 H&E
原图**（~27000×27000 的 `.tif`，9 个样本；第 10 个样本无原图，故为 9-fold），用它替换
上采样图，**其它一切不变**（同 HVG、同参数、同 LOOCV、同样直接裁 112×112，唯一变量 =
像素是真实扫描 vs BICUBIC 插值），重跑一遍。

### ⚠️ 第一次对照不干净 —— 又一个 EarlyStopping 陷阱

第一次 fullres 跑（带早停）后，表面看 fullres spot-level R（0.012）**比上采样还低**。
但一查 epoch 就发现对照不公平：

| | spot-R 高的 fold(2/3/4) |
|---|---|
| 上采样版 | 训到 **135–160 epoch** |
| fullres 版 | 全部 **60 epoch 就早停** |

fullres 的 valid_loss 收敛更快 → 更早触发早停 → spot-R 还没爬上来就停了。**差异来自训练
时长，不是分辨率。** 于是关掉早停、让 fullres 全部跑满 200 epoch，重做干净对照。

### 干净对照结果（均训满 200 epoch，三个 level）

**最干净的子集**是上采样版本来就训满（>100ep）的 3 个 fold，与 fullres 满 200ep 同条件对照：

| Level | 上采样 | fullres | Δ |
|-------|--------|---------|---|
| spot-level | 0.0797 | 0.0810 | **+0.001** |
| gene-level | 0.5682 | 0.5667 | **−0.002** |
| sample-level (pseudo-bulk) | 0.8584 | 0.8564 | **−0.002** |

完整 9-fold（含上采样训不够的 fold，对照偏向 fullres）也一样无实质差异，配对 Wilcoxon
在三个 level 上 p 均无法支持 fullres 更优：spot p=0.098、gene p=0.039（fullres 略**低**）、
sample p=0.027（fullres 略**低**）。

### 结论：分辨率不是瓶颈 —— 假设被推翻

> **拿到真·全分辨率原图，在同等训练下，spot / gene / sample 三个 level 全部没有提升
> （Δ≈0，甚至微降）。之前"瓶颈是图像分辨率"的假设不成立。**

这是本项目最重要的一次"证伪"：一个听起来非常合理的诊断（上采样=假细节=信息不足），
用真实原图一验证就站不住。教训——**合理的假设必须用对照实验证伪，不能因为"讲得通"就当结论写进报告。**

那真正的瓶颈是什么？现有证据指向**更本质的方向**：单个 112×112 H&E patch 的形态信息，
与该点的全转录组表达之间的可学习映射本就很弱（这也是 Hist2ST 原文 spot-level R 仅 ~0.18
的同源问题），换更清晰的像素并不增加这种映射的可学性。后续方向应转向 patch 尺度/上下文、
模型容量、或任务本身的可学习上限，而非纠结输入分辨率。

### 一个被忽略的维度：gene-level 其实不差

这次还顺带补算了**gene-level**（per-gene：每个基因跨所有 spot 的空间分布预测 vs 真实）。
三个 level 拉开看，模型能力是**分层**的：

| Level | R | 解读 |
|-------|---|------|
| spot-level（逐点全谱） | ~0.05 | 几乎不可用——说不准"每个点的完整表达谱" |
| **gene-level（逐基因空间分布）** | **~0.55** | **中等可用**——对"某个基因在切片里大致怎么分布"有相当预测力 |
| sample-level（整体伪 bulk） | ~0.82 | 强——稳定抓住"整张切片整体表达谱 / 组织指纹" |

这比"只会认组织类型"的旧结论更细致也更乐观：模型在**基因的空间梯度**上确实学到了东西，
只是落到"任意单个 spot 的完整 785 维表达"才失效。做下游分析时应优先用 gene-level /
sample-level 的输出，避免依赖单 spot 预测。

---

## 这份日志怎么用

下次有人问"为什么 epoch 选 200""为什么不加自蒸馏""分辨率到底是不是瓶颈"，直接指这里。
特别是最后一节——它示范了一次完整的"提出假设 → 拿真原图做对照 → 假设被证伪"的过程。
配套的可复现实验见 `notebooks/Hist2ST_workflow.ipynb`（§9–§14）、
`notebooks/GSE251950_pseudobulk.ipynb`，full-res 对照脚本与三 level 结果见
`results/gc_fullres_3level.csv` 与 `results/gc_upsampled_3level.csv`。
