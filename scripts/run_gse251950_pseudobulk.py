#!/usr/bin/env python3
"""
GSE251950 (10 gastric-cancer Visium samples) self-consistency pseudo-bulk validation.

This is the *public-data* replacement for an internal pseudo-bulk experiment.
It trains Hist2ST with leave-one-out cross-validation (LOOCV) on the 10 GC
samples, then for each held-out sample compares the model's predicted spot
expression aggregated to a "pseudo-bulk" vector against the ground-truth
Visium expression aggregated the same way.

Self-consistency pseudo-bulk:
    truth_pseudobulk = mean over all real spots of the held-out section
    pred_pseudobulk  = mean over the model's predicted spots
    report Pearson R / Spearman rho between the two 785-dim vectors.

All data used here is public (GEO GSE251950). No internal data is referenced.

Usage:
    python run_gse251950_pseudobulk.py --mode smoke   # one fold, sanity check
    python run_gse251950_pseudobulk.py --mode loocv   # full 10-fold LOOCV
"""
import os, sys, json, argparse, warnings, gc
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Paths. HIST2ST_REPO must point at a clone of biomed-AI/Hist2ST (model code).
# DATA_ROOT must contain counts/ positions/ images/ for the GC samples.
# Both are overridable by env vars so the script is portable.
# ---------------------------------------------------------------------------
HIST2ST_REPO = Path(os.environ.get('HIST2ST_REPO', 'Hist2ST')).resolve()
DATA_ROOT    = Path(os.environ.get('GSE251950_DATA', 'Hist2ST/data/gastric_visium')).resolve()
OUT_DIR      = Path(os.environ.get('OUT_DIR', 'hist2st-tutorial-repo/results')).resolve()
CKPT_DIR     = OUT_DIR / 'checkpoints'
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(HIST2ST_REPO))

import torch
from torch.utils.data import Dataset, DataLoader
import scprep as scp
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from collections import defaultdict as dfd
from scipy.stats import pearsonr, spearmanr

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
from HIST2ST import Hist2ST
from predict import test, get_R
from graph_construction import calcADJ

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

GC_SAMPLES = [
    '20_00331_LI_SING', '21_00731_LI_SING', '21_00732_LI_SING',
    '21_00733_LI_SING', '21_00734_LI_SING', '21_01251_LI_SING',
    '21_01252_LI_SING', '21_01253_LI_SING', '21_01254_LI_SING',
    '21_01675_LI_SING',
]
HVG_PATH = OUT_DIR / 'gc_hvg_785.npy'


def select_hvg(n_top=785):
    """Jointly select highly-variable genes across all 10 GC samples.

    The paper-provided / STAD-derived HVG list does not fully cover the GC
    samples, so we reselect on GSE251950 itself (this is the honest choice
    for a GSE251950 self-consistency experiment).
    """
    if HVG_PATH.exists():
        hvg = list(np.load(HVG_PATH, allow_pickle=True))
        print(f'[hvg] reuse {HVG_PATH.name}: {len(hvg)} genes')
        return hvg
    import scanpy as sc
    import anndata as ad
    mats = []
    for n in GC_SAMPLES:
        df = pd.read_csv(DATA_ROOT / 'counts' / f'{n}.tsv', sep='\t', index_col=0)
        mats.append(df)
    common = sorted(set.intersection(*[set(m.columns) for m in mats]))
    print(f'[hvg] gene intersection across 10 GC samples: {len(common)}')
    combined = pd.concat([m[common] for m in mats], axis=0).fillna(0)
    adata = ad.AnnData(combined.values.astype(np.float32),
                       var=pd.DataFrame(index=common))
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top)
    hvg = adata.var_names[adata.var.highly_variable].tolist()
    np.save(HVG_PATH, np.array(hvg, dtype=object))
    print(f'[hvg] selected {len(hvg)} HVG -> {HVG_PATH.name}')
    return hvg


class ViT_GC(Dataset):
    """Hist2ST dataset for GSE251950 GC samples (crop-then-discard to bound RAM)."""
    def __init__(self, train, fold, hvg, r=4, prune='NA', neighs=8,
                 samples=GC_SAMPLES, root=DATA_ROOT, max_spots=1200, seed=42):
        super().__init__()
        self.cnt_dir, self.img_dir, self.pos_dir = (
            Path(root)/'counts', Path(root)/'images', Path(root)/'positions')
        self.r = 224 // r
        self.gene_set = list(hvg)
        te = [samples[fold]]
        self.names = [n for n in samples if n not in te] if train else te
        print(f'  [ViT_GC] train={train} samples={self.names}')

        rng = np.random.RandomState(seed)
        self.meta_dict, self.patch_dict = {}, {}
        for n in self.names:
            m = self._meta(n)
            if max_spots and len(m) > max_spots:
                idx = sorted(rng.choice(len(m), max_spots, replace=False))
                m = m.iloc[idx]
            self.meta_dict[n] = m
            # crop patches immediately, then drop the full image (bounds RAM)
            im = torch.Tensor(np.array(self._img(n))).permute(1, 0, 2)  # (W,H,3)
            centers = np.floor(m[['pixel_x', 'pixel_y']].values).astype(int)
            self.patch_dict[n] = self._crop(im, centers)
            del im; gc.collect()

        self.exp_dict = {n: scp.transform.log(
            scp.normalize.library_size_normalize(m[self.gene_set].values))
            for n, m in self.meta_dict.items()}
        self.ori_dict = {n: m[self.gene_set].values for n, m in self.meta_dict.items()}
        self.counts_dict = {}
        for n, m in self.ori_dict.items():
            nc = m.sum(1); med = np.median(nc) if np.median(nc) > 0 else 1.0
            self.counts_dict[n] = nc / med
        self.center_dict = {n: np.floor(m[['pixel_x', 'pixel_y']].values).astype(int)
                            for n, m in self.meta_dict.items()}
        self.loc_dict = {n: m[['x', 'y']].values for n, m in self.meta_dict.items()}
        self.adj_dict = {n: calcADJ(self.loc_dict[n], neighs, pruneTag=prune)
                         for n in self.names}
        self.id2name = dict(enumerate(self.names))

    def _crop(self, im, centers):
        n = len(centers); r = self.r
        patches = torch.zeros((n, 3, 2*r, 2*r))
        W, H = im.shape[0], im.shape[1]
        for i, (x, y) in enumerate(centers):
            xs, xe = max(0, x-r), min(W, x+r)
            ys, ye = max(0, y-r), min(H, y+r)
            p = im[xs:xe, ys:ye, :]
            if p.shape[0] != 2*r or p.shape[1] != 2*r:
                pad = torch.zeros((2*r, 2*r, 3)); pad[:p.shape[0], :p.shape[1], :] = p; p = pad
            patches[i] = p.permute(2, 0, 1)
        return patches

    def __getitem__(self, idx):
        n = self.id2name[idx]
        data = [self.patch_dict[n], torch.LongTensor(self.loc_dict[n]),
                torch.Tensor(self.exp_dict[n]), self.adj_dict[n],
                torch.Tensor(self.ori_dict[n]), torch.Tensor(self.counts_dict[n]),
                torch.Tensor(self.center_dict[n])]
        return data

    def __len__(self):
        return len(self.exp_dict)

    def _img(self, n):
        for ext in ['.jpg', '.tif', '.png', '.tiff']:
            p = self.img_dir / f'{n}{ext}'
            if p.exists():
                return Image.open(p).convert('RGB')
        raise FileNotFoundError(n)

    def _meta(self, n):
        cnt = pd.read_csv(self.cnt_dir / f'{n}.tsv', sep='\t', index_col=0)
        pos = pd.read_csv(self.pos_dir / f'{n}_selection.tsv', sep='\t')
        pos['id'] = [f'{int(x)}x{int(y)}' for x, y in zip(pos['x'], pos['y'])]
        return cnt.join(pos.set_index('id'), how='inner')


def make_model(n_genes):
    return Hist2ST(depth1=2, depth2=8, depth3=4, n_genes=n_genes,
                   learning_rate=1e-5, kernel_size=5, patch_size=7, fig_size=112,
                   heads=16, channel=32, dropout=0.2, zinb=0.25, nb=False,
                   bake=0, lamb=0, policy='mean', n_pos=128)


def run_fold(fold, hvg, n_epochs=200, max_spots=1200, patience=8, val_every=5):
    pl.seed_everything(42)
    tr = ViT_GC(True, fold, hvg, max_spots=max_spots)
    te = ViT_GC(False, fold, hvg, max_spots=max_spots)
    trl = DataLoader(tr, batch_size=1, shuffle=True, num_workers=0)
    tel = DataLoader(te, batch_size=1, shuffle=False, num_workers=0)
    model = make_model(len(hvg))
    es = EarlyStopping(monitor='valid_loss', mode='min', patience=patience,
                       min_delta=0.001, verbose=False)
    trainer = pl.Trainer(accelerator='gpu', devices=1, max_epochs=n_epochs,
                         enable_progress_bar=False, logger=False,
                         check_val_every_n_epoch=val_every, callbacks=[es])
    trainer.fit(model, trl, tel)
    torch.save(model.state_dict(), CKPT_DIR / f'gc_fold{fold}.ckpt')
    pred, gt = test(model, tel, DEVICE)
    R = get_R(pred, gt)[0]
    spot_R = float(np.nanmean(R))
    # pseudo-bulk
    pb_pred = np.asarray(pred.X).mean(0)
    pb_gt = np.asarray(gt.X).mean(0)
    rp, pp = pearsonr(pb_pred, pb_gt)
    rs, ps = spearmanr(pb_pred, pb_gt)
    ep = trainer.current_epoch
    del tr, te, trl, tel, model, trainer; gc.collect(); torch.cuda.empty_cache()
    return dict(fold=fold, test_sample=GC_SAMPLES[fold], spot_R=spot_R,
                pb_pearson=float(rp), pb_pearson_p=float(pp),
                pb_spearman=float(rs), pb_spearman_p=float(ps), epochs=ep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['smoke', 'loocv'], default='smoke')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--max_spots', type=int, default=1200)
    args = ap.parse_args()

    print(f'DEVICE={DEVICE}  DATA_ROOT={DATA_ROOT}')
    hvg = select_hvg()
    folds = [0] if args.mode == 'smoke' else range(len(GC_SAMPLES))
    results = []
    for f in folds:
        print(f'\n=== Fold {f}: test = {GC_SAMPLES[f]} ===', flush=True)
        r = run_fold(f, hvg, n_epochs=args.epochs, max_spots=args.max_spots)
        results.append(r)
        print(f'  -> spot_R={r["spot_R"]:.4f}  pseudobulk Pearson={r["pb_pearson"]:.4f} '
              f'(p={r["pb_pearson_p"]:.1e})  Spearman={r["pb_spearman"]:.4f}  '
              f'[{r["epochs"]} ep]', flush=True)
        pd.DataFrame(results).to_csv(OUT_DIR / f'gc_pseudobulk_{args.mode}.csv', index=False)

    df = pd.DataFrame(results)
    print('\n' + '=' * 50)
    print(df.to_string(index=False))
    if len(df) > 1:
        print(f'\nLOOCV mean spot_R       = {df.spot_R.mean():.4f} ± {df.spot_R.std():.4f}')
        print(f'LOOCV mean pseudobulk R = {df.pb_pearson.mean():.4f} ± {df.pb_pearson.std():.4f}')
    (OUT_DIR / f'gc_pseudobulk_{args.mode}_summary.json').write_text(
        json.dumps(results, indent=2))
    print(f'\nsaved -> {OUT_DIR}/gc_pseudobulk_{args.mode}.csv')


if __name__ == '__main__':
    main()
