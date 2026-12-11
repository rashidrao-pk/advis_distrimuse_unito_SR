import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from r2ad.core import area_scores  # noqa: E402

AREAS = ('PLeft', 'PRight', 'RoboArm', 'ConvBelt')


def write_inputs(tmp, with_val=True):
    frames = [tmp / 'sources' / sub / f'frame_{i:06d}.png'
              for sub, i in [('normal/scenario_3_0', 0), ('normal/scenario_3_0', 1),
                             ('unexpected/scenario_8_0', 0), ('unexpected/scenario_8_0', 1)]]
    gt = ['normal', 'normal', 'normal', 'anomalous']
    r2 = pd.DataFrame({'file': [str(f) for f in frames], 'score': [.1, .2, .15, .9],
                       'ground_truth': gt, 'scenario': ['3_0', '3_0', '8_0', '8_0']})
    for ar in AREAS:
        r2[f'label_{ar}'] = ['normal', 'normal', 'normal', 'anomalous' if ar == 'PLeft' else 'normal']
        r2[f'score_{ar}'] = [.1, .2, .15, .9 if ar == 'PLeft' else .1]
    r2.to_csv(tmp / 'r2.csv', index=False)
    (tmp / 'thr.json').write_text(json.dumps({'threshold': .5, 'calibration_percentile': 99,
                                              'area_thresholds': dict.fromkeys(AREAS, .5)}))
    rows = []
    for f, g in zip(frames, gt):
        for ar in AREAS:
            hit = g == 'anomalous' and ar == 'PLeft'
            rows.append(dict(sample_id=str(f), safety_area=ar, anomaly_score=3. if hit else 1., threshold=2.))
    pd.DataFrame(rows).to_csv(tmp / 'advis.csv', index=False)
    val = pd.DataFrame([dict(sample_id=str(tmp / f'v{i}.png'), safety_area=ar, anomaly_score=1. + i / 10, threshold=2.)
                        for i in range(5) for ar in AREAS])
    val.to_csv(tmp / 'advis_val.csv', index=False)
    return frames


def run(tmp, *extra):
    cmd = [sys.executable, str(ROOT / 'scripts/compare_r2ad_advis.py'), '--r2ad-test', str(tmp / 'r2.csv'),
           '--r2ad-threshold', str(tmp / 'thr.json'), '--advis-test', str(tmp / 'advis.csv'),
           '--out-dir', str(tmp / 'out'), *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_compare_identical_frames(tmp_path):
    write_inputs(tmp_path)
    res = run(tmp_path, '--advis-val', str(tmp_path / 'advis_val.csv'),
              '--heldout-root', str(tmp_path / 'sources/unexpected'))
    assert res.returncode == 0, res.stderr
    t = pd.read_csv(tmp_path / 'out/comparison.csv')
    zone = t[(t.level == 'SafetyZone') & (t.scope == 'test (all)')].set_index('method')
    assert set(zone.index) == {'R2AD', 'ADVIS (native thr)', 'ADVIS (val p99)'}
    assert zone.loc['R2AD', 'recall'] == 1 and zone.loc['R2AD', 'fpr'] == 0
    assert zone.loc['ADVIS (native thr)', 'tp'] == 1 and zone.loc['ADVIS (native thr)', 'fp'] == 0
    assert t[t.scope == 'heldout']['n'].max() == 2
    assert {'PLeft', 'PRight'} <= set(t.level)
    assert (tmp_path / 'out/comparison.md').read_text().startswith('# R2AD vs ADVIS')


def test_missing_advis_frame_is_an_error(tmp_path):
    frames = write_inputs(tmp_path)
    adv = pd.read_csv(tmp_path / 'advis.csv')
    adv[adv.sample_id != str(frames[0])].to_csv(tmp_path / 'advis.csv', index=False)
    res = run(tmp_path)
    assert res.returncode != 0 and 'no ADVIS score' in res.stderr


def test_area_scores_uses_only_covered_area_pixels():
    amap = np.zeros((4, 4), np.float32)
    amap[:2] = 1.0
    covered = np.ones((4, 4), bool)
    covered[0, 0] = False
    top = np.zeros((4, 4), np.uint8); top[:2] = 1
    empty = np.zeros((4, 4), np.uint8)
    out = area_scores({'map': amap, 'covered': covered}, {'Top': top, 'None': empty})
    assert out['score_Top'] == pytest.approx(1.0)
    assert out['coverage_Top'] == pytest.approx(7 / 8)
    assert np.isnan(out['score_None'])


def test_advis_frames_mode_reads_r2ad_split_csv(tmp_path):
    sys.path.insert(0, str(ROOT / 'scripts'))
    from infer_offline import image_paths
    (tmp_path / 'a.png').write_bytes(b'')
    (tmp_path / 'split.csv').write_text('source,label\na.png,normal\n' + f'{tmp_path / "b.png"},anomalous\n')
    assert image_paths(tmp_path / 'split.csv') == [tmp_path / 'a.png', tmp_path / 'b.png']
