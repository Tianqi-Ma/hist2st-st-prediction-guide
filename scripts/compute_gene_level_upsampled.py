#!/usr/bin/env python3
"""用上采样版已训好的 ckpt 推理，补算 gene-level R（dim=0），输出三 level 对照。
   只推理、不训练。对应 fullres 版的 compute_gene_level.py。"""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.argv = ['x']
import importlib.util
spec = importlib.util.spec_from_file_location(
    'upmod', str(Path(__file__).parent / 'run_gse251950_pseudobulk.py'))
U = importlib.util.module_from_spec(spec); spec.loader.exec_module(U)
import torch, gc
from torch.utils.data import DataLoader
from predict import test, get_R
from scipy.stats import pearsonr

hvg = list(np.load(U.HVG_PATH, allow_pickle=True))
rows = []
for fold in range(len(U.GC_SAMPLES)):
    ck = U.CKPT_DIR / f'gc_fold{fold}.ckpt'
    if not ck.exists():
        print(f'fold{fold}: ckpt 缺失'); continue
    te = U.ViT_GC(False, fold, hvg, max_spots=1200)
    tel = DataLoader(te, batch_size=1, shuffle=False, num_workers=0)
    model = U.make_model(len(hvg))
    model.load_state_dict(torch.load(ck, map_location=U.DEVICE))
    pred, gt = test(model, tel, U.DEVICE)
    spot_R = float(np.nanmean(get_R(pred, gt, dim=1)[0]))
    gene_R = float(np.nanmean(get_R(pred, gt, dim=0)[0]))
    pb = pearsonr(np.asarray(pred.X).mean(0), np.asarray(gt.X).mean(0))[0]
    rows.append(dict(fold=fold, sample=U.GC_SAMPLES[fold],
                     spot_R=spot_R, gene_R=gene_R, sample_pb=float(pb)))
    print(f'fold{fold} {U.GC_SAMPLES[fold]}: spot={spot_R:.4f} gene={gene_R:.4f} pb={pb:.4f}', flush=True)
    del te, tel, model, pred, gt; gc.collect(); torch.cuda.empty_cache()

df = pd.DataFrame(rows)
df.to_csv(U.OUT_DIR / 'gc_upsampled_3level.csv', index=False)
print('\n=== 上采样版 三 level 均值 ===')
print(f'spot-level   : {df.spot_R.mean():.4f} ± {df.spot_R.std():.4f}')
print(f'gene-level   : {df.gene_R.mean():.4f} ± {df.gene_R.std():.4f}')
print(f'sample-level : {df.sample_pb.mean():.4f} ± {df.sample_pb.std():.4f}')
print(f'saved -> {U.OUT_DIR}/gc_upsampled_3level.csv')
