#!/usr/bin/env python3
"""Compare R2AD (one SafetyZone model) with legacy ADVIS (four per-area VAE-GANs)
on IDENTICAL frames and labels.

Inputs
  --r2ad-test        R2AD test scores.csv (evaluate_r2ad.py, ideally with --area-scores)
  --r2ad-threshold   R2AD calibration/threshold.json
  --advis-test       ADVIS infer_offline.py scores CSV on the SAME test.csv
  --advis-val        optional ADVIS scores on R2AD val.csv -> recalibrates ADVIS per-area
                     thresholds with the SAME percentile rule and frames as R2AD
  --heldout-root     optional source root (e.g. r2ad/sources/unexpected); adds a
                     "heldout" scope restricted to recordings neither method trained on

ADVIS frame decision = any area anomalous; its frame score = max_area(score / threshold).
Threshold-free AUROC/AUPRC are the primary fair comparison; thresholded metrics depend
on each method's own calibration.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

AREAS = ('PLeft', 'PRight', 'RoboArm', 'ConvBelt')


def key(value):
    return str(Path(str(value)).expanduser().resolve())


def metrics(y, score, pred):
    y, score, pred = (np.asarray(v) for v in (y, score, pred))
    tp, fp = int(((y == 1) & pred).sum()), int(((y == 0) & pred).sum())
    fn, tn = int(((y == 1) & ~pred).sum()), int(((y == 0) & ~pred).sum())
    div = lambda a, b: a / b if b else float('nan')
    recall, tnr = div(tp, tp + fn), div(tn, tn + fp)
    both = len(np.unique(y)) == 2
    return dict(n=len(y), n_normal=int((y == 0).sum()), n_anomalous=int((y == 1).sum()),
                tp=tp, fp=fp, tn=tn, fn=fn, precision=div(tp, tp + fp), recall=recall,
                f1=div(2 * tp, 2 * tp + fp + fn), fpr=div(fp, fp + tn),
                balanced_accuracy=(recall + tnr) / 2,
                auroc=float(roc_auc_score(y, score)) if both else float('nan'),
                auprc=float(average_precision_score(y, score)) if both else float('nan'))


def load_advis(path):
    df = pd.read_csv(path)
    missing = {'sample_id', 'safety_area', 'anomaly_score', 'threshold'} - set(df.columns)
    if missing:
        raise ValueError(f'ADVIS CSV {path} lacks {sorted(missing)}; use infer_offline.py --input_type frames')
    df['file'] = df['sample_id'].map(key)
    wide = df.pivot_table(index='file', columns='safety_area', values=['anomaly_score', 'threshold'], aggfunc='first')
    wide.columns = [f'advis_{"score" if v == "anomaly_score" else "thr"}_{a}' for v, a in wide.columns]
    absent = [a for a in AREAS if f'advis_score_{a}' not in wide]
    if absent:
        raise ValueError(f'ADVIS CSV {path} has no rows for {absent}; run with --safety_areas ALL')
    return wide.reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--r2ad-test', required=True)
    p.add_argument('--r2ad-threshold', required=True)
    p.add_argument('--advis-test', required=True)
    p.add_argument('--advis-val')
    p.add_argument('--heldout-root')
    p.add_argument('--out-dir', required=True)
    a = p.parse_args()

    cal = json.loads(Path(a.r2ad_threshold).read_text())
    r2 = pd.read_csv(a.r2ad_test)
    if 'ground_truth' not in r2:
        raise ValueError('R2AD scores lack ground_truth: evaluate on the annotated split test.csv')
    r2['file'] = r2['file'].map(key)
    r2 = r2[r2['ground_truth'].isin(['normal', 'anomalous'])]
    adv = load_advis(a.advis_test)
    df = r2.merge(adv, on='file', how='left', validate='one_to_one')
    if (lost := df['advis_score_PLeft'].isna().sum()):
        raise ValueError(f'{lost} R2AD test frames have no ADVIS score; run ADVIS on the same test.csv')

    # Threshold variants for ADVIS: as previously deployed, and recalibrated like R2AD.
    variants = {'ADVIS (native thr)': {ar: df[f'advis_thr_{ar}'] for ar in AREAS}}
    pct = float(cal.get('calibration_percentile', 99.0))
    if a.advis_val:
        val = load_advis(a.advis_val)
        variants[f'ADVIS (val p{pct:g})'] = {
            ar: pd.Series(float(np.percentile(val[f'advis_score_{ar}'], pct)), index=df.index) for ar in AREAS}

    scopes = {'test (all)': np.ones(len(df), bool)}
    if a.heldout_root:
        root = key(a.heldout_root) + '/'
        scopes['heldout'] = df['file'].str.startswith(root).to_numpy()

    rows, scen_rows = [], []

    def add(scope, level, method, y, score, pred, sub=None):
        rows.append(dict(scope=scope, level=level, method=method, **metrics(y, score, pred)))
        if level == 'SafetyZone':
            for scen, g in sub.assign(_y=y, _p=pred).groupby('scenario' if 'scenario' in sub else 'file'):
                scen_rows.append(dict(scope=scope, method=method, scenario=scen,
                                      **metrics(g['_y'], g['_p'].astype(float), g['_p'].to_numpy())))

    for scope, mask in scopes.items():
        sub = df[mask]
        if sub.empty:
            continue
        y = sub['ground_truth'].eq('anomalous').astype(int).to_numpy()
        add(scope, 'SafetyZone', 'R2AD', y, sub['score'], (sub['score'] > cal['threshold']).to_numpy(), sub)
        for name, thr in variants.items():
            ratio = np.column_stack([sub[f'advis_score_{ar}'] / thr[ar][mask] for ar in AREAS]).max(1)
            add(scope, 'SafetyZone', name, y, ratio, ratio > 1, sub)
        for ar in AREAS:  # per-area: each area's own label
            lab = sub.get(f'label_{ar}')
            if lab is None:
                continue
            keep = lab.isin(['normal', 'anomalous']).to_numpy()
            ya = lab[keep].eq('anomalous').astype(int).to_numpy()
            if f'score_{ar}' in sub and 'area_thresholds' in cal:
                s = sub[f'score_{ar}'][keep]
                ok = s.notna().to_numpy()
                add(scope, ar, 'R2AD', ya[ok], s[ok], (s[ok] > cal['area_thresholds'][ar]).to_numpy())
            for name, thr in variants.items():
                r = (sub[f'advis_score_{ar}'][keep] / thr[ar][mask][keep]).to_numpy()
                add(scope, ar, name, ya, r, r > 1)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / 'comparison.csv', index=False)
    pd.DataFrame(scen_rows).to_csv(out / 'per_scenario.csv', index=False)
    cols = ['scope', 'level', 'method', 'n', 'n_anomalous', 'auroc', 'auprc', 'recall', 'fpr', 'precision', 'f1', 'balanced_accuracy']
    fmt = lambda v: f'{v:.3f}' if isinstance(v, float) else str(v)
    md = '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] +
                   ['| ' + ' | '.join(fmt(v) for v in r) + ' |' for r in table[cols].itertuples(index=False)])
    (out / 'comparison.md').write_text(
        '# R2AD vs ADVIS (identical frames)\n\n'
        f'R2AD threshold: {cal["threshold"]:.6f} (p{pct:g} of normal val). '
        'ADVIS frame = any of 4 areas anomalous.\n\n' + md + '\n')
    print(md)
    print(f'[saved] {out}/comparison.csv, comparison.md, per_scenario.csv')


if __name__ == '__main__':
    main()
