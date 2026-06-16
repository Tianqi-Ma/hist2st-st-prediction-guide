#!/usr/bin/env python3
"""用已训好的 fullres 满200ep ckpt 做推理，补算 gene-level R（dim=0）。
   同时输出 spot-level / sample-level(pseudo-bulk) 三个 level 完整对照。
   只推理、不训练。"""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.argv = ['x']  # 防止 import 时 argparse 报错
import run_gse251950_fullres as R
import torch
from torch.utils.data import DataLoader
from predict import test, get_R
from scipy.stats import pearsonr, spearmanr

CKPT = R.CKPT_DIR
hvg = list(np.load(R.HVG_PATH, allow_pickle=True))
rows = []
for fold in range(len(R.SAMPLES)):
    ck = CKPT / f'gc_fullres_fold{fold}.ckpt'
    if not ck.exists():
        print(f'fold{fold}: ckpt 缺失，跳过'); continue
    te = R.ViT_GC_FullRes(False, fold, hvg, max_spots=1200)
    tel = DataLoader(te, batch_size=1, shuffle=False, num_workers=0)
    model = R.make_model(len(hvg))
    model.load_state_dict(torch.load(ck, map_location=R.DEVICE))
    pred, gt = test(model, tel, R.DEVICE)
    spot_R = float(np.nanmean(get_R(pred, gt, dim=1)[0]))   # 逐spot
    gene_R = float(np.nanmean(get_R(pred, gt, dim=0)[0]))   # 逐gene
    pb_pred, pb_gt = np.asarray(pred.X).mean(0), np.asarray(gt.X).mean(0)
    pb = pearsonr(pb_pred, pb_gt)[0]
    rows.append(dict(fold=fold, sample=R.SAMPLES[fold],
                     spot_R=spot_R, gene_R=gene_R, sample_pb=float(pb)))
    print(f'fold{fold} {R.SAMPLES[fold]}: spot={spot_R:.4f} gene={gene_R:.4f} sample_pb={pb:.4f}', flush=True)
    del te, tel, model, pred, gt
    import gc; gc.collect(); torch.cuda.empty_cache()

df = pd.DataFrame(rows)
df.to_csv(R.OUT_DIR / 'gc_fullres_3level.csv', index=False)
print('\n=== fullres 满200ep 三 level 均值 ===')
print(f'spot-level   : {df.spot_R.mean():.4f} ± {df.spot_R.std():.4f}')
print(f'gene-level   : {df.gene_R.mean():.4f} ± {df.gene_R.std():.4f}')
print(f'sample-level : {df.sample_pb.mean():.4f} ± {df.sample_pb.std():.4f}')
print(f'saved -> {R.OUT_DIR}/gc_fullres_3level.csv')
