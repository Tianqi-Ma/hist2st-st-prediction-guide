# 环境搭建与踩坑记录 / Environment Setup & Debugging Log

> 本文记录把原始 [biomed-AI/Hist2ST](https://github.com/biomed-AI/Hist2ST) 仓库在一台
> Linux + NVIDIA GPU 服务器上从零跑通的全过程，包括每个报错的根因和修复。
> 路径用 `<PROJECT_ROOT>` 表示你 clone 本项目的根目录。
>
> This file documents bringing the original
> [biomed-AI/Hist2ST](https://github.com/biomed-AI/Hist2ST) repo up from scratch on a
> Linux + NVIDIA GPU server, with the root cause and fix for every error hit along
> the way. `<PROJECT_ROOT>` denotes wherever you cloned this project.

## 目标 / Goal

让 `Hist2ST/tutorial.ipynb` 在项目虚拟环境里跑起来，越过 import、数据加载、GPU runtime 三类阻塞。

## 实测可用环境 / Known-good environment

- Python `3.10.x`（venv: `<PROJECT_ROOT>/.venv`）
- GPU: NVIDIA（开发时用 Quadro RTX 5000, 16 GB）
- NVIDIA driver `535.x` / CUDA `12.2`（shell 中 `nvidia-smi` 报告）

关键 Python 包版本：

| 包 | 版本 |
|----|------|
| torch | `2.1.1+cu121` |
| torchvision | `0.16.1+cu121` |
| pytorch-lightning | `1.9.5` |
| scanpy | `1.11.5` |
| anndata | `0.11.4` |
| scprep | `1.2.3` |
| numpy | `1.26.4` |
| pandas | `2.0.3` |
| scipy | `1.15.3` |
| scikit-learn | `1.7.2` |
| matplotlib | `3.10.8` |
| seaborn | `0.13.2` |
| einops | `0.8.2` |
| easydl | `2.2.0` |
| setuptools | `80.10.2`（必须 `<81`，见问题 2）|
| tensorboard | `2.20.0` |

安装顺序：

```bash
cd <PROJECT_ROOT>
python -m venv .venv && source .venv/bin/activate
python -m pip install "pytorch-lightning<2" scanpy anndata scprep pandas "numpy<2" \
    scipy scikit-learn tqdm matplotlib seaborn pillow einops easydl tensorboard
python -m pip install "setuptools<81"
# CUDA 版 torch（不要装成 CPU 版，见问题 5）
python -m pip install torch==2.1.1 torchvision==0.16.1 \
    --index-url https://download.pytorch.org/whl/cu121
```

## 五个报错的根因与修复 / Five blockers, causes, and fixes

### 1. `ModuleNotFoundError: No module named 'torch'`
**根因**: `.venv` 已存在但只是个最小 Jupyter 环境，没装模型依赖。
**修复**: 按上面的安装序把依赖装进 `.venv`。

### 2. `ModuleNotFoundError: No module named 'pkg_resources'`（import pytorch_lightning 时）
**根因**: `lightning_fabric` 需要 `pkg_resources`，新版 `setuptools`（≥81）不再以预期方式暴露它。
**修复**: `python -m pip install "setuptools<81"`（最终 `80.10.2`）。

### 3. `ImportError: cannot import name 'Iterable' from 'collections'`
**根因**: 第三方包 `easydl` 老旧，仍写 `from collections import Iterable`；Python 3.10 起 `Iterable` 移到了 `collections.abc`。
**修复**: 打补丁改 `.venv` 里安装好的 easydl 文件——
`<PROJECT_ROOT>/.venv/lib/python3.10/site-packages/easydl/pytorch/utils.py`
把 `from collections import Iterable` 改为 `from collections.abc import Iterable`。
⚠️ 如果重建 `.venv` 或重装 easydl，这个补丁要重打。

### 4. `FileNotFoundError: data/her2st/data/ST-cnts/C1.tsv`
**根因**: HER2ST 的 count 文件只有压缩版 `C1.tsv.gz`，loader 却要明文 `.tsv`（原 README 也提到了）。
**修复**:
```bash
cd <PROJECT_ROOT>/Hist2ST/data/her2st/data/ST-cnts
gunzip *.gz          # 或 gzip -dk *.tsv.gz 保留压缩包
```

### 5. `MisconfigurationException: CUDAAccelerator can not run on your system`
**根因**: 服务器有 GPU、`nvidia-smi` 也正常，但装成了 CPU-only 的 torch（`2.1.1+cpu`），Lightning 只看到 CPU，于是拒绝 `pl.Trainer(gpus=[0], ...)`。
**修复**: 卸掉 CPU 版换 CUDA 版——
```bash
python -m pip uninstall -y torch torchvision
python -m pip install torch==2.1.1 torchvision==0.16.1 \
    --index-url https://download.pytorch.org/whl/cu121
```
为什么是 `cu121`：PyTorch 官方为 `2.1.1` 提供的 Linux wheel 是 `cu121`；服务器报告 CUDA `12.2`，官方 `cu121` wheel 是最接近的受支持匹配。

## 验证命令 / Verification

```bash
which python && which pip
python -m pip show torch torchvision
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, \
    torch.cuda.is_available(), torch.cuda.device_count())"
```

## 从零重建的最短顺序 / Shortest rebuild order

1. 创建并激活 `.venv`
2. 安装 Python 依赖
3. `pip install "setuptools<81"`
4. 打 `easydl` 补丁
5. 解压 `ST-cnts/*.tsv.gz`
6. 从真实 server shell 验证 CUDA 版 PyTorch 可用

> 备注：命令行 import 时可能出现 matplotlib/fontconfig 缓存告警，噪音而已，不是阻塞点。
