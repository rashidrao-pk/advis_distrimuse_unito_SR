#!/usr/bin/env python3
"""Per-scenario, per-area AUROC/AUPR: existing per-area ADVIS versus R2AD on identical frames.

Inputs
------
--manifest      R2AD virtual split CSV (normally ``annotated_split/test.csv``). It is the
                ground truth: ``label`` (frame) and ``label_<Area>`` (normal/anomalous/unknown),
                plus ``scenario``. Unknown labels are excluded per level, never coerced.
--r2ad          One or more ``NAME=scores.csv`` from ``evaluate_r2ad.py`` run on that manifest
                (column ``file`` = source path; optional ``score_<Area>``, ``anomalous*``).
--r2ad-threshold Optional ``NAME=threshold.json`` for thresholded metrics and normalised
                any-area scores (``area_thresholds``).
--advis         One or more ``NAME=scores.csv`` from ``infer_offline.py --input_type frames
                --input test.csv --rolling none`` (long format: sample_id, safety_area,
                anomaly_score, normalized_score, is_anomalous).

Frame-level score per method
----------------------------
* ADVIS: max over areas of ``normalized_score`` (each area divided by its own calibrated
  threshold, so areas are comparable); decision = any area anomalous.
* R2AD: ``score`` (single SafetyZone q99) and, when area thresholds exist,
  ``max_area_normalized`` = max_a score_a / tau_a; decision = ``anomalous`` / ``anomalous_any_area``.

Protocols reported for every (method, level, scenario)
------------------------------------------------------
* ``within``: only that scenario's labelled frames. AUROC exists when both classes occur.
* ``vs_normal_pool``: that scenario's anomalous frames against ALL normal test frames from
  every scenario. This is the usual per-anomaly-type protocol and is defined for every
  scenario with at least one anomalous frame.
* ``ALL``: every labelled frame, with a 95% confidence interval from a *scenario-block*
  bootstrap (neighbouring video frames are correlated, so frames are not resampled alone).

Only frames scored by every method are compared (inner join on the exact source path).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r2ad.frame_manifest import read_frame_manifest  # noqa: E402

AREAS = ('PLeft', 'PRight', 'RoboArm', 'ConvBelt')
LEVEL_FRAME = 'frame'


def named_paths(values, flag):
    out = {}
    for value in values or []:
        if '=' not in value:
            raise SystemExit(f'{flag} expects NAME=path, got {value!r}')
        name, path = value.split('=', 1)
        if name in out:
            raise SystemExit(f'Duplicate method name {name!r}')
        out[name] = Path(path).expanduser()
    return out


def binary(label):
    label = str(label).strip().lower()
    return 1 if label == 'anomalous' else 0 if label == 'normal' else np.nan


def load_truth(manifest):
    rows = read_frame_manifest(manifest, with_metadata=True)
    truth = pd.DataFrame(rows)
    truth['file'] = truth['source'].astype(str)
    if 'label' not in truth:
        raise ValueError('Manifest needs a label column (use the annotated split)')
    truth['scenario'] = truth.get('scenario', pd.Series(index=truth.index, dtype=str))
    missing = truth['scenario'].isna() | (truth['scenario'].astype(str).str.strip() == '')
    truth.loc[missing, 'scenario'] = truth.loc[missing, 'file'].map(lambda p: Path(p).parent.name.removeprefix('scenario_'))
    out = pd.DataFrame({'file': truth['file'], 'scenario': truth['scenario'].astype(str),
                        f'y_{LEVEL_FRAME}': truth['label'].map(binary)})
    for area in AREAS:
        column = f'label_{area}'
        out[f'y_{area}'] = truth[column].map(binary) if column in truth else np.nan
    if out['file'].duplicated().any():
        raise ValueError('Duplicate sources in manifest')
    return out


def load_r2ad(name, scores_csv, threshold_json=None):
    df = pd.read_csv(scores_csv, low_memory=False)
    if 'file' not in df or 'score' not in df:
        raise ValueError(f'{scores_csv}: expected evaluate_r2ad.py scores.csv')
    df['file'] = df['file'].astype(str)
    if df['file'].duplicated().any():
        raise ValueError(f'{scores_csv}: duplicate files')
    thresholds = json.loads(Path(threshold_json).read_text()) if threshold_json else {}
    area_tau = thresholds.get('area_thresholds') or {}
    tau = thresholds.get('threshold')
    out = pd.DataFrame({'file': df['file']})
    out[f's_{LEVEL_FRAME}'] = df['score']
    if tau is not None:
        out[f'p_{LEVEL_FRAME}'] = (df['score'] > float(tau)).astype(float)
    elif 'anomalous' in df:
        out[f'p_{LEVEL_FRAME}'] = df['anomalous'].astype(float)
    normalized = []
    for area in AREAS:
        column = f'score_{area}'
        if column not in df:
            continue
        out[f's_{area}'] = df[column]
        if area in area_tau:
            out[f'p_{area}'] = np.where(df[column].notna(), (df[column] > area_tau[area]).astype(float), np.nan)
            normalized.append(df[column] / area_tau[area])
        elif f'anomalous_{area}' in df:
            out[f'p_{area}'] = df[f'anomalous_{area}'].astype(float)
    methods = {name: out}
    if normalized:
        # Same model, frame decision = any area over its own threshold.
        any_area = out[['file']].copy()
        any_area[f's_{LEVEL_FRAME}'] = pd.concat(normalized, axis=1).max(axis=1, skipna=True)
        any_area[f'p_{LEVEL_FRAME}'] = (any_area[f's_{LEVEL_FRAME}'] > 1).astype(float)
        for area in AREAS:
            for prefix in ('s_', 'p_'):
                if f'{prefix}{area}' in out:
                    any_area[f'{prefix}{area}'] = out[f'{prefix}{area}']
        methods[f'{name}[max-area]'] = any_area
    return methods


def load_advis(name, scores_csv):
    df = pd.read_csv(scores_csv, low_memory=False)
    required = {'sample_id', 'safety_area', 'anomaly_score', 'normalized_score', 'is_anomalous'}
    if missing := required - set(df.columns):
        raise ValueError(f'{scores_csv}: missing ADVIS columns {sorted(missing)}')
    if 'rolling_policy' in df and (df['rolling_policy'].astype(str) != 'none').any():
        print(f'[warn] {name}: rolling policy is not "none"; rolling windows cross scenario '
              'boundaries in a mixed manifest. Re-run with --rolling none for a fair comparison.')
    df['sample_id'] = df['sample_id'].astype(str)
    if df.duplicated(['sample_id', 'safety_area']).any():
        raise ValueError(f'{scores_csv}: duplicate (sample_id, safety_area) rows')
    flag = df['is_anomalous'].astype(str).str.lower().isin(('1', 'true', 'yes')).astype(float)
    wide_s = df.pivot(index='sample_id', columns='safety_area', values='normalized_score')
    wide_p = flag.groupby([df['sample_id'], df['safety_area']]).first().unstack()
    out = pd.DataFrame({'file': wide_s.index.astype(str)})
    for area in AREAS:
        if area in wide_s:
            out[f's_{area}'] = wide_s[area].to_numpy()
            out[f'p_{area}'] = wide_p[area].reindex(wide_s.index).to_numpy()
    area_s = [c for c in out if c.startswith('s_')]
    area_p = [c for c in out if c.startswith('p_')]
    out[f's_{LEVEL_FRAME}'] = out[area_s].max(axis=1)
    out[f'p_{LEVEL_FRAME}'] = out[area_p].max(axis=1)
    return {name: out}


def safe_auc(y, s):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def thresholded(y, p):
    if p is None or np.isnan(p).all():
        return {}
    p = p.astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    tn = int(((p == 0) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    tpr = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    tnr = 1 - fpr if not np.isnan(fpr) else np.nan
    balanced = np.nanmean([tpr, tnr]) if not (np.isnan(tpr) and np.isnan(tnr)) else np.nan
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, tpr=tpr, fpr=fpr, precision=precision, f1=f1,
                balanced_accuracy=balanced)


def block_bootstrap(frame, n_boot, seed):
    """95% CI for AUROC/AUPR resampling whole scenarios with replacement."""
    if n_boot <= 0:
        return {}
    groups = {k: g for k, g in frame.groupby('scenario')}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    aurocs, auprs = [], []
    for _ in range(n_boot):
        sample = pd.concat([groups[keys[i]] for i in rng.integers(len(keys), size=len(keys))])
        auroc, aupr = safe_auc(sample['y'].to_numpy(), sample['s'].to_numpy())
        if not np.isnan(auroc):
            aurocs.append(auroc); auprs.append(aupr)
    if len(aurocs) < max(20, n_boot // 10):
        return dict(auroc_ci_low=np.nan, auroc_ci_high=np.nan, aupr_ci_low=np.nan, aupr_ci_high=np.nan,
                    bootstrap_valid=len(aurocs))
    return dict(auroc_ci_low=float(np.percentile(aurocs, 2.5)), auroc_ci_high=float(np.percentile(aurocs, 97.5)),
                aupr_ci_low=float(np.percentile(auprs, 2.5)), aupr_ci_high=float(np.percentile(auprs, 97.5)),
                bootstrap_valid=len(aurocs))


def evaluate(joined, methods, levels, n_boot=1000, seed=0):
    rows = []
    for method in methods:
        for level in levels:
            s_col, p_col, y_col = f'{method}::s_{level}', f'{method}::p_{level}', f'y_{level}'
            if s_col not in joined:
                continue
            base = joined[['scenario', y_col, s_col] + ([p_col] if p_col in joined else [])].rename(
                columns={y_col: 'y', s_col: 's', p_col: 'p'})
            base = base[base['y'].notna() & base['s'].notna()].copy()
            if base.empty:
                continue
            base['y'] = base['y'].astype(int)
            pool = base[base['y'] == 0]

            def record(scenario, protocol, part, extra=None):
                y, s = part['y'].to_numpy(), part['s'].to_numpy()
                auroc, aupr = safe_auc(y, s)
                row = dict(method=method, level=level, scenario=scenario, protocol=protocol,
                           n=len(part), n_anomalous=int(y.sum()), n_normal=int((y == 0).sum()),
                           auroc=auroc, aupr=aupr, anomaly_rate=float(y.mean()) if len(y) else np.nan)
                row.update(thresholded(y, part['p'].to_numpy(dtype=float) if 'p' in part else None))
                row.update(extra or {})
                rows.append(row)

            record('ALL', 'all', base, block_bootstrap(base, n_boot, seed))
            for scenario, part in base.groupby('scenario', sort=True):
                record(scenario, 'within', part)
                if part['y'].any():
                    vs_pool = pd.concat([part[part['y'] == 1], pool[pool['scenario'] != scenario], part[part['y'] == 0]])
                    record(scenario, 'vs_normal_pool', vs_pool)
    return pd.DataFrame(rows)


def to_markdown(results, coverage):
    lines = ['# ADVIS vs R2AD — per-scenario comparison', '',
             f"Frames compared (inner join of every method): **{coverage['joined']}** of "
             f"{coverage['manifest']} manifest frames.", '']
    for name, n in coverage['per_method'].items():
        lines.append(f'- `{name}`: {n} frames scored')
    lines += ['', 'AUROC/AUPR are threshold-free. TPR/FPR use each method\'s own normal-only calibrated threshold.',
              'CIs resample whole scenarios (frames inside a recording are correlated).', '']
    overall = results[(results['protocol'] == 'all') & (results['level'] == LEVEL_FRAME)]
    if not overall.empty:
        lines += ['## Overall (frame level)', '', '| method | level | n (anom/norm) | AUROC [95% CI] | AUPR [95% CI] | TPR | FPR |',
                  '|---|---|---|---|---|---|---|']
        for _, r in overall.sort_values(['level', 'method']).iterrows():
            ci = lambda a, b: f' [{a:.3f}, {b:.3f}]' if pd.notna(a) else ''
            lines.append(f"| {r.method} | {r.level} | {r.n_anomalous}/{r.n_normal} | "
                         f"{fmt(r.auroc)}{ci(r.get('auroc_ci_low'), r.get('auroc_ci_high'))} | "
                         f"{fmt(r.aupr)}{ci(r.get('aupr_ci_low'), r.get('aupr_ci_high'))} | "
                         f"{fmt(r.get('tpr'))} | {fmt(r.get('fpr'))} |")
    for protocol, title in [('vs_normal_pool', 'Per scenario: scenario anomalies vs all normal test frames'),
                            ('within', 'Per scenario: within-recording (normal vs anomalous frames of the same recording)')]:
        part = results[(results['protocol'] == protocol) & (results['level'] == LEVEL_FRAME)]
        if part.empty:
            continue
        table = part.pivot_table(index='scenario', columns='method', values='auroc', aggfunc='first', dropna=False)
        table = table.dropna(how='all')
        if table.empty:
            lines += ['', f'## {title}', '', 'No scenario contains both classes; AUROC is undefined for this protocol.']
            continue
        lines += ['', f'## {title} — frame-level AUROC', '', '| scenario | ' + ' | '.join(table.columns) + ' |',
                  '|---' * (len(table.columns) + 1) + '|']
        for scenario, row in table.iterrows():
            best = row.max(skipna=True)
            cells = [f'**{fmt(v)}**' if pd.notna(v) and v == best and row.notna().sum() > 1 else fmt(v) for v in row]
            lines.append(f'| {scenario} | ' + ' | '.join(cells) + ' |')
    area = results[(results['protocol'] == 'all') & (results['level'] != LEVEL_FRAME)].copy()
    if not area.empty:
        # AUROC where the area has anomalies; FPR at the calibrated threshold is always informative.
        area['cell'] = [f'{fmt(a) or "—"} / {fmt(f) or "—"}' for a, f in zip(area['auroc'], area['fpr'] if 'fpr' in area else [np.nan] * len(area))]
        table = area.pivot_table(index='level', columns='method', values='cell', aggfunc='first')
        counts = area.groupby('level')['n_anomalous'].max()
        lines += ['', '## Per area — AUROC / FPR on area labels (all scenarios)', '',
                  '"—" AUROC: no anomalous frame in that area. FPR: normal frames over that area\'s own threshold.', '',
                  '| area | anomalous frames | ' + ' | '.join(table.columns) + ' |', '|---' * (len(table.columns) + 2) + '|']
        for level, row in table.iterrows():
            lines.append(f'| {level} | {counts[level]} | ' + ' | '.join(str(v) for v in row) + ' |')
    lines += ['', 'Empty cells: the metric is undefined (one class only in that subset) or the method has no score there.']
    return '\n'.join(lines) + '\n'


def fmt(value):
    return '' if value is None or (isinstance(value, float) and np.isnan(value)) else f'{value:.3f}'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', required=True, type=Path)
    p.add_argument('--r2ad', nargs='*', default=[], help='NAME=scores.csv from evaluate_r2ad.py')
    p.add_argument('--r2ad-threshold', nargs='*', default=[], help='NAME=threshold.json (same NAME as --r2ad)')
    p.add_argument('--advis', nargs='*', default=[], help='NAME=scores.csv from infer_offline.py')
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--bootstrap', type=int, default=1000, help='Scenario-block bootstrap resamples; 0 disables')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--allow-partial', action='store_true',
                   help='Allow methods that scored different frame subsets (comparison uses the intersection)')
    args = p.parse_args(argv)

    r2ad = named_paths(args.r2ad, '--r2ad'); thresholds = named_paths(args.r2ad_threshold, '--r2ad-threshold')
    advis = named_paths(args.advis, '--advis')
    if not r2ad and not advis:
        p.error('Provide at least one --r2ad or --advis score file')
    if unknown := set(thresholds) - set(r2ad):
        p.error(f'--r2ad-threshold names without --r2ad scores: {sorted(unknown)}')

    truth = load_truth(args.manifest)
    methods = {}
    for name, path in r2ad.items():
        methods.update(load_r2ad(name, path, thresholds.get(name)))
    for name, path in advis.items():
        methods.update(load_advis(name, path))

    joined = truth.copy(); per_method = {}
    for name, table in methods.items():
        unknown_files = set(table['file']) - set(truth['file'])
        if unknown_files:
            raise ValueError(f'{name}: {len(unknown_files)} scored files are not in the manifest '
                             f'(e.g. {next(iter(unknown_files))}); check that both ran on {args.manifest}')
        per_method[name] = len(table)
        joined = joined.merge(table.rename(columns={c: f'{name}::{c}' for c in table if c != 'file'}),
                              on='file', how='inner')
    if len(joined) < len(truth) and not args.allow_partial:
        p.error(f'Only {len(joined)}/{len(truth)} manifest frames were scored by every method. '
                'Re-run the missing scores or pass --allow-partial to compare on the intersection.')
    if joined.empty:
        p.error('No frame is scored by every method')

    results = evaluate(joined, list(methods), [LEVEL_FRAME, *AREAS], args.bootstrap, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / 'comparison_metrics.csv', index=False)
    joined.to_csv(args.output_dir / 'joined_scores.csv', index=False)
    coverage = dict(manifest=len(truth), joined=len(joined), per_method=per_method)
    (args.output_dir / 'comparison_summary.json').write_text(json.dumps(dict(
        coverage=coverage, methods=list(methods), manifest=str(args.manifest),
        inputs=dict(r2ad={k: str(v) for k, v in r2ad.items()}, r2ad_thresholds={k: str(v) for k, v in thresholds.items()},
                    advis={k: str(v) for k, v in advis.items()}),
        overall=results[results['protocol'] == 'all'].replace({np.nan: None}).to_dict('records')), indent=2))
    report = to_markdown(results, coverage)
    (args.output_dir / 'comparison.md').write_text(report)
    print(report)
    print(f'[saved] {args.output_dir}/comparison_metrics.csv, comparison.md, joined_scores.csv')
    return results


if __name__ == '__main__':
    main()
