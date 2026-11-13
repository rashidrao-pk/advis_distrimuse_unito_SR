import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import compare_advis_r2ad as cmp  # noqa: E402

AREAS = ('PLeft', 'PRight', 'RoboArm', 'ConvBelt')


def make_split(tmp_path):
    """Two normal recordings and two anomalous recordings; RoboArm carries the anomaly."""
    rows = []
    for scenario, n, anomalous_frames in [('1_0', 6, []), ('2_0', 6, []), ('8_1', 8, range(3, 7)), ('9_2', 6, range(0, 6))]:
        for i in range(n):
            path = tmp_path / 'frames' / f'scenario_{scenario}' / f'frame_{i:06d}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'x')
            bad = i in anomalous_frames
            labels = {a: 'normal' for a in AREAS}
            if bad:
                labels['RoboArm'] = 'anomalous'
            if scenario == '9_2' and i == 0:
                labels['PLeft'] = 'unknown'
            rows.append(dict(split='test', label='anomalous' if bad else 'normal', source=str(path.resolve()),
                             scenario=scenario, camera='back_view', frame_id=i,
                             **{f'label_{a}': v for a, v in labels.items()}))
    manifest = tmp_path / 'test.csv'
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return manifest, rows


def write_r2ad(tmp_path, rows, perfect=True):
    out = []
    for r in rows:
        bad = r['label_RoboArm'] == 'anomalous'
        robo = (.9 if bad else .1) if perfect else .5
        out.append(dict(file=r['source'], score=max(robo, .2), score_PLeft=.2, score_PRight=.2,
                        score_RoboArm=robo, score_ConvBelt=.2))
    path = tmp_path / 'r2ad_scores.csv'; pd.DataFrame(out).to_csv(path, index=False)
    thr = tmp_path / 'threshold.json'
    thr.write_text(json.dumps(dict(threshold=.5, area_thresholds={a: .5 for a in AREAS})))
    return path, thr


def write_advis(tmp_path, rows, invert=False):
    out = []
    for r in rows:
        bad = r['label_RoboArm'] == 'anomalous'
        for area in AREAS:
            score = (.4 if bad else 1.6) if (invert and area == 'RoboArm') else (1.6 if bad and area == 'RoboArm' else .4)
            out.append(dict(sample_id=r['source'], safety_area=area, anomaly_score=score, normalized_score=score,
                            is_anomalous=score > 1, rolling_policy='none', threshold=1.0))
    path = tmp_path / 'advis.csv'; pd.DataFrame(out).to_csv(path, index=False)
    return path


def test_perfect_and_inverted_methods(tmp_path):
    manifest, rows = make_split(tmp_path)
    r2ad, thr = write_r2ad(tmp_path, rows)
    advis = write_advis(tmp_path, rows, invert=True)
    res = cmp.main(['--manifest', str(manifest), '--r2ad', f'R2AD={r2ad}', '--r2ad-threshold', f'R2AD={thr}',
                    '--advis', f'ADVIS={advis}', '--output-dir', str(tmp_path / 'out'), '--bootstrap', '50'])
    overall = res[(res.protocol == 'all') & (res.level == 'frame')].set_index('method')
    assert overall.loc['R2AD', 'auroc'] == pytest.approx(1.0)
    assert overall.loc['R2AD[max-area]', 'auroc'] == pytest.approx(1.0)
    assert overall.loc['R2AD', 'tpr'] == 1 and overall.loc['R2AD', 'fpr'] == 0
    # Inverted RoboArm scores: anomalies score lower than normals in the area that matters.
    assert overall.loc['ADVIS', 'auroc'] < .5
    # vs_normal_pool exists for both anomalous scenarios; within exists only where both classes occur.
    pool = res[(res.protocol == 'vs_normal_pool') & (res.level == 'frame') & (res.method == 'R2AD')]
    assert set(pool.scenario) == {'8_1', '9_2'}
    assert pool.set_index('scenario').loc['9_2', 'n_normal'] == 16  # every normal test frame (6+6 normal recordings + 4 from 8_1)
    within = res[(res.protocol == 'within') & (res.level == 'frame') & (res.method == 'R2AD')].set_index('scenario')
    assert within.loc['8_1', 'auroc'] == pytest.approx(1.0)
    assert np.isnan(within.loc['9_2', 'auroc']) and np.isnan(within.loc['1_0', 'auroc'])
    # Unknown area labels are excluded at that area's level only.
    pleft = res[(res.protocol == 'all') & (res.level == 'PLeft') & (res.method == 'R2AD')].iloc[0]
    assert pleft.n == len(rows) - 1
    assert (tmp_path / 'out' / 'comparison.md').read_text().startswith('# ADVIS vs R2AD')


def test_rejects_partial_and_foreign_frames(tmp_path):
    manifest, rows = make_split(tmp_path)
    r2ad, _ = write_r2ad(tmp_path, rows[:-2])
    with pytest.raises(SystemExit):
        cmp.main(['--manifest', str(manifest), '--r2ad', f'R={r2ad}', '--output-dir', str(tmp_path / 'o'), '--bootstrap', '0'])
    res = cmp.main(['--manifest', str(manifest), '--r2ad', f'R={r2ad}', '--output-dir', str(tmp_path / 'o'),
                    '--bootstrap', '0', '--allow-partial'])
    assert res[(res.protocol == 'all') & (res.level == 'frame')].iloc[0].n == len(rows) - 2
    foreign = pd.read_csv(r2ad); foreign.loc[0, 'file'] = '/elsewhere/frame.png'; foreign.to_csv(r2ad, index=False)
    with pytest.raises(ValueError, match='not in the manifest'):
        cmp.main(['--manifest', str(manifest), '--r2ad', f'R={r2ad}', '--output-dir', str(tmp_path / 'o'), '--allow-partial'])


def test_cli_runs(tmp_path):
    manifest, rows = make_split(tmp_path)
    advis = write_advis(tmp_path, rows)
    done = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'compare_advis_r2ad.py'), '--manifest', str(manifest),
                           '--advis', f'ADVIS={advis}', '--output-dir', str(tmp_path / 'cli'), '--bootstrap', '20'],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert 'Per area' in (tmp_path / 'cli' / 'comparison.md').read_text()


def test_advis_offline_reads_r2ad_manifest(tmp_path):
    """ADVIS frames mode accepts the R2AD split CSV, so sample_id == R2AD 'file'."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    from infer_offline import image_paths
    manifest, rows = make_split(tmp_path)
    paths = image_paths(manifest)
    assert [str(p) for p in paths] == [r['source'] for r in rows]
