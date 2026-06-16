#!/usr/bin/env python3
"""
GSE251950 FULL-RESOLUTION pseudo-bulk validation —— 验证"图像分辨率是瓶颈"的对照实验。

与上采样版 (hist2st-tutorial-repo/scripts/run_gse251950_pseudobulk.py) 唯一区别 = 图像来源：
  - 上采样版：hires PNG (~2000px) BICUBIC 放大 ~14x → 假细节
  - 本版本：Kim 提供的真 fullres tif (~27000px) → 真实扫描像素

裁切策略（保证"只变分辨率质量、不变视野"——严格干净对照）：
  关键事实：上采样版用的 jpg 已被放大到 fullres 尺度（~28000px，与真 tif 尺寸差<100px），
  它直接裁 112×112（覆盖约半个 spot 直径）。所以本版本也在真 fullres tif 上【直接裁 112×112】，
  视野与上采样版完全相同，唯一变量 = 像素是真实扫描 vs BICUBIC 插值。
  （不做 226→112 的 resize，那会引入视野变量。）

GC tif ↔ 样本映射（GEO Sample_description 官方 + scalefactor 几何双重确认）：
  GC1=20_00331 GC2=21_00731 GC3=21_00732 GC4=21_00733 GC5=21_00734
  GC6=21_01251 GC7=21_01253 GC8=21_01254 GC9=21_01675
  缺：21_01252 = GC6-PM（GC6 配对转移灶），Kim 未提供其 fullres 图 → 排除
  → 9 样本 9-fold LOOCV，HVG/参数与上采样版完全一致。
"""
import os, sys, json, argparse, warnings, gc, glob
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

PROJECT = Path(os.environ.get('PROJECT_ROOT', '.'))
HIST2ST_REPO = PROJECT / 'Hist2ST'
RAW = PROJECT / 'Hist2ST/data/GSE251950_RAW'
VISIUM = PROJECT / 'Hist2ST/data/gastric_visium'   # counts/ positions/（pixel 已是 fullres 坐标）
OUT_DIR = PROJECT / 'hist2st-tutorial-repo/results'
CKPT_DIR = OUT_DIR / 'checkpoints_fullres'
OUT_DIR.mkdir(parents=True, exist_ok=True); CKPT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HIST2ST_REPO))

import torch
from torch.utils.data import Dataset, DataLoader
import scprep as scp
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from scipy.stats import pearsonr, spearmanr
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
from HIST2ST import Hist2ST
from predict import test, get_R
from graph_construction import calcADJ

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

SAMPLE_TO_TIF = {
    '20_00331_LI_SING': 'GC1.tif', '21_00731_LI_SING': 'GC2.tif',
    '21_00732_LI_SING': 'GC3.tif', '21_00733_LI_SING': 'GC4.tif',
    '21_00734_LI_SING': 'GC5.tif', '21_01251_LI_SING': 'GC6.tif',
    '21_01253_LI_SING': 'GC7.tif', '21_01254_LI_SING': 'GC8.tif',
    '21_01675_LI_SING': 'GC9.tif',
}
SAMPLES = list(SAMPLE_TO_TIF.keys())
HVG_PATH = OUT_DIR / 'gc_hvg_785.npy'   # 复用上采样版选好的 HVG（保证 HVG 变量不变）


def spot_diameter(sample):
    sf = json.load(open(glob.glob(str(RAW / sample / '*scalefactors_json.json'))[0]))
    return sf['spot_diameter_fullres']


class ViT_GC_FullRes(Dataset):
    """复用上采样版 ViT_GC 的对齐逻辑（counts.join(selection by 'x'x'y')），
    但图像换成真 fullres tif，patch 以 spot_diameter 裁窗口再 resize 到 112。"""
    def __init__(self, train, fold, hvg, prune='NA', neighs=8,
                 samples=SAMPLES, max_spots=1200, seed=42, out_px=112):
        super().__init__()
        self.gene_set = list(hvg); self.out_px = out_px
        te = [samples[fold]]
        self.names = [n for n in samples if n not in te] if train else te
        print(f'  [FullRes] train={train} samples={self.names}', flush=True)
        rng = np.random.RandomState(seed)
        self.meta_dict, self.patch_dict = {}, {}
        for n in self.names:
            m = self._meta(n)
            if max_spots and len(m) > max_spots:
                idx = sorted(rng.choice(len(m), max_spots, replace=False))
                m = m.iloc[idx]
            self.meta_dict[n] = m
            self.patch_dict[n] = self._crop_fullres(n, m)
            gc.collect()
        # 表达 / size factor / 邻接（与上采样版相同）
        self.exp_dict, self.ori_dict, self.counts_dict, self.loc_dict, self.adj_dict = {}, {}, {}, {}, {}
        for n, m in self.meta_dict.items():
            X = m[self.gene_set].values.astype(np.float32)
            self.exp_dict[n] = scp.transform.log(scp.normalize.library_size_normalize(X))
            self.ori_dict[n] = X
            nc = X.sum(1); med = np.median(nc) if np.median(nc) > 0 else 1.0
            self.counts_dict[n] = nc / med
            self.loc_dict[n] = m[['x', 'y']].values
            self.adj_dict[n] = calcADJ(self.loc_dict[n], neighs, pruneTag=prune)
        self.id2name = dict(enumerate(self.names))

    def _meta(self, name):
        cnt = pd.read_csv(VISIUM / 'counts' / f'{name}.tsv', sep='\t', index_col=0)
        pos = pd.read_csv(VISIUM / 'positions' / f'{name}_selection.tsv', sep='\t')
        pos['id'] = pos['x'].astype(str) + 'x' + pos['y'].astype(str)
        return cnt.join(pos.set_index('id'), how='inner')

    def _crop_fullres(self, name, m):
        """直接在 fullres tif 上裁 out_px×out_px（与上采样版严格一致：r=56, 裁 112×112）。
        上采样版的 jpg 已是 fullres 尺度并直接裁 112，故此处不缩放，唯一变量=像素真假。"""
        im = Image.open(RAW / SAMPLE_TO_TIF[name]).convert('RGB')
        W, H = im.size
        arr = np.asarray(im); del im
        r = self.out_px // 2  # 56，与上采样版 224//4 一致
        centers = np.floor(m[['pixel_x', 'pixel_y']].values).astype(int)
        patches = torch.zeros((len(m), 3, self.out_px, self.out_px))
        for i, (cx, cy) in enumerate(centers):
            xs, xe = max(0, cx - r), min(W, cx + r)
            ys, ye = max(0, cy - r), min(H, cy + r)
            crop = arr[ys:ye, xs:xe, :]
            ch, cw = crop.shape[0], crop.shape[1]
            if ch == self.out_px and cw == self.out_px:
                patches[i] = torch.Tensor(crop).permute(2, 0, 1)
            elif ch >= 2 and cw >= 2:  # 边界 spot：补齐到 out_px
                pad = torch.zeros((self.out_px, self.out_px, 3))
                pad[:ch, :cw, :] = torch.Tensor(crop)
                patches[i] = pad.permute(2, 0, 1)
        del arr; gc.collect()
        print(f'    [{name}] {len(m)} patches(112x112 direct) from {SAMPLE_TO_TIF[name]} ({W}x{H})', flush=True)
        return patches

    def __getitem__(self, idx):
        n = self.id2name[idx]
        return [self.patch_dict[n], torch.LongTensor(self.loc_dict[n]),
                torch.Tensor(self.exp_dict[n]), self.adj_dict[n],
                torch.Tensor(self.ori_dict[n]), torch.Tensor(self.counts_dict[n]),
                torch.Tensor(self.loc_dict[n])]

    def __len__(self):
        return len(self.exp_dict)


def make_model(n_genes):
    return Hist2ST(depth1=2, depth2=8, depth3=4, n_genes=n_genes,
                   learning_rate=1e-5, kernel_size=5, patch_size=7, fig_size=112,
                   heads=16, channel=32, dropout=0.2, zinb=0.25, nb=False,
                   bake=0, lamb=0, policy='mean', n_pos=128)


def run_fold(fold, hvg, n_epochs=200, max_spots=1200, patience=8, val_every=5,
             no_early_stop=False):
    pl.seed_everything(42)
    tr = ViT_GC_FullRes(True, fold, hvg, max_spots=max_spots)
    te = ViT_GC_FullRes(False, fold, hvg, max_spots=max_spots)
    trl = DataLoader(tr, batch_size=1, shuffle=True, num_workers=0)
    tel = DataLoader(te, batch_size=1, shuffle=False, num_workers=0)
    model = make_model(len(hvg))
    callbacks = []
    if not no_early_stop:
        callbacks.append(EarlyStopping(monitor='valid_loss', mode='min', patience=patience,
                                       min_delta=0.001, verbose=False))
    trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=n_epochs,
                         enable_progress_bar=False, logger=False,
                         check_val_every_n_epoch=val_every, callbacks=callbacks)
    trainer.fit(model, trl, tel)
    torch.save(model.state_dict(), CKPT_DIR / f'gc_fullres_fold{fold}.ckpt')
    pred, gt = test(model, tel, DEVICE)
    R = get_R(pred, gt)[0]; spot_R = float(np.nanmean(R))
    pb_pred = np.asarray(pred.X).mean(0); pb_gt = np.asarray(gt.X).mean(0)
    rp, pp = pearsonr(pb_pred, pb_gt); rs, ps = spearmanr(pb_pred, pb_gt)
    ep = trainer.current_epoch
    del tr, te, trl, tel, model, trainer; gc.collect(); torch.cuda.empty_cache()
    return dict(fold=fold, test_sample=SAMPLES[fold], spot_R=spot_R,
                pb_pearson=float(rp), pb_pearson_p=float(pp),
                pb_spearman=float(rs), pb_spearman_p=float(ps), epochs=ep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['smoke', 'loocv'], default='smoke')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--max_spots', type=int, default=1200)
    ap.add_argument('--folds', type=str, default='', help='逗号分隔的 fold 序号，如 2,3,4；空=按 mode')
    ap.add_argument('--no_early_stop', action='store_true', help='关闭 EarlyStopping，跑满 epochs')
    ap.add_argument('--tag', type=str, default='', help='输出文件名后缀')
    args = ap.parse_args()
    print(f'DEVICE={DEVICE}  RAW={RAW}  no_early_stop={args.no_early_stop}', flush=True)
    hvg = list(np.load(HVG_PATH, allow_pickle=True))
    print(f'[hvg] reuse {HVG_PATH.name}: {len(hvg)} genes', flush=True)
    if args.folds:
        folds = [int(x) for x in args.folds.split(',')]
    else:
        folds = [0] if args.mode == 'smoke' else range(len(SAMPLES))
    results = []
    for f in folds:
        print(f'\n=== Fold {f}: test = {SAMPLES[f]} ===', flush=True)
        r = run_fold(f, hvg, n_epochs=args.epochs, max_spots=args.max_spots,
                     no_early_stop=args.no_early_stop)
        results.append(r)
        print(f'  -> spot_R={r["spot_R"]:.4f}  pseudobulk Pearson={r["pb_pearson"]:.4f} '
              f'(p={r["pb_pearson_p"]:.1e})  Spearman={r["pb_spearman"]:.4f}  [{r["epochs"]} ep]', flush=True)
        suffix = args.tag if args.tag else args.mode
        pd.DataFrame(results).to_csv(OUT_DIR / f'gc_fullres_{suffix}.csv', index=False)
    df = pd.DataFrame(results)
    print('\n' + '=' * 50); print(df.to_string(index=False))
    if len(df) > 1:
        print(f'\nFULLRES mean spot_R       = {df.spot_R.mean():.4f} ± {df.spot_R.std():.4f}')
        print(f'FULLRES mean pseudobulk R = {df.pb_pearson.mean():.4f} ± {df.pb_pearson.std():.4f}')
    print(f'\nsaved -> {OUT_DIR}/gc_fullres_{args.tag if args.tag else args.mode}.csv', flush=True)


if __name__ == '__main__':
    main()
