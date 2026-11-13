"""End-to-end: conditioned/no-GAN training -> per-area calibration -> per-area evaluation."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
AREAS = ('PLeft', 'PRight', 'RoboArm', 'ConvBelt')


def setup(tmp_path):
    h, w = 96, 128
    rng = np.random.default_rng(0)
    masks = {}
    for i, area in enumerate(AREAS):
        m = np.zeros((h, w), np.uint8); m[:, i * 32:(i + 1) * 32] = 255
        masks[area] = tmp_path / 'masks' / f'{area}.png'; masks[area].parent.mkdir(exist_ok=True)
        cv2.imwrite(str(masks[area]), m)
    zone = tmp_path / 'masks' / 'SafetyZone.png'; cv2.imwrite(str(zone), np.full((h, w), 255, np.uint8))
    rows = []
    for split, scenarios in [('train', ['1_0']), ('val', ['2_0']), ('test', ['3_0', '8_1'])]:
        for scenario in scenarios:
            for i in range(3):
                frame = (rng.integers(80, 120, (h, w, 3))).astype(np.uint8)
                bad = scenario == '8_1' and i > 0
                if bad:
                    frame[30:60, 70:90] = 255                       # bright object in RoboArm
                path = tmp_path / 'frames' / f'scenario_{scenario}' / f'frame_{i:06d}.png'
                path.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(path), frame)
                labels = {a: 'normal' for a in AREAS}
                if bad:
                    labels['RoboArm'] = 'anomalous'
                rows.append(dict(split=split, label='anomalous' if bad else 'normal', source=str(path), scenario=scenario,
                                 camera='back_view', frame_id=i, **{f'label_{a}': v for a, v in labels.items()}))
    for split in ('train', 'val', 'test'):
        with (tmp_path / f'{split}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader()
            writer.writerows(r for r in rows if r['split'] == split)
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump({'data': {'dataset_base': str(tmp_path), 'mask_types': {a: str(p) for a, p in masks.items()}},
                                      'results': {'output_dir': str(tmp_path / 'results')},
                                      'r2ad': {'safety_zone_mask': str(zone), 'train_frames': str(tmp_path / 'train.csv'),
                                               'val_frames': str(tmp_path / 'val.csv'), 'test_frames': str(tmp_path / 'test.csv')}}))
    return config


def run(*args):
    done = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


@pytest.mark.parametrize('condition,adv', [('coord_area', ['--adv-weight', '0']), ('coord', ['--adv-mode', 'feature'])])
def test_conditioned_train_calibrate_evaluate(tmp_path, condition, adv):
    config = setup(tmp_path)
    model = tmp_path / 'run' / 'model_r2ad.pt'
    out = run('scripts/train_r2ad.py', '--config', config, '--safety-area', 'SafetyZone', '--output', model,
              '--epochs', '1', '--batch-size', '2', '--workers', '0', '--device', 'cpu', '--latent-dims', '8',
              '--patch-size', '32', '--fixed-patch-size', '--samples-per-frame', '2', '--monitor-every', '0',
              '--no-latent-audit', '--no-save-training-preview', '--condition', condition,
              '--recon-loss', 'mse_ssim', *adv)
    assert f'mode={condition}' in out
    ck = torch.load(model, map_location='cpu', weights_only=False)
    assert ck['config']['condition'] == condition and ck['config']['recon_loss'] == 'mse_ssim'
    assert (ck['config']['condition_areas'] == list(AREAS)) == (condition == 'coord_area')
    calib = tmp_path / 'calib'
    run('scripts/evaluate_r2ad.py', '--config', config, '--safety-area', 'SafetyZone', '--checkpoint', model,
        '--input', tmp_path / 'val.csv', '--output-dir', calib, '--calibrate', '--stride', '32', '--device', 'cpu',
        '--score-mode', 'mix')
    thr = json.loads((calib / 'threshold.json').read_text())
    assert thr['score_mode'] == 'mix' and set(thr['area_thresholds']) == set(AREAS) and thr['condition'] == condition
    test = tmp_path / 'test'
    run('scripts/evaluate_r2ad.py', '--config', config, '--safety-area', 'SafetyZone', '--checkpoint', model,
        '--input', tmp_path / 'test.csv', '--output-dir', test, '--threshold-json', calib / 'threshold.json',
        '--stride', '32', '--device', 'cpu')
    with (test / 'scores.csv').open() as f:
        scores = list(csv.DictReader(f))
    assert len(scores) == 6
    for column in ['score_RoboArm', 'coverage_RoboArm', 'anomalous_RoboArm', 'anomalous_any_area', 'label_RoboArm', 'scenario']:
        assert column in scores[0]
    # Comparison script consumes these outputs directly.
    report = tmp_path / 'cmp'
    run('scripts/compare_advis_r2ad.py', '--manifest', tmp_path / 'test.csv', '--r2ad', f'R2AD={test / "scores.csv"}',
        '--r2ad-threshold', f'R2AD={calib / "threshold.json"}', '--output-dir', report, '--bootstrap', '10')
    assert 'R2AD[max-area]' in (report / 'comparison.md').read_text()


def test_threshold_score_mode_mismatch_rejected(tmp_path):
    config = setup(tmp_path)
    model = tmp_path / 'run' / 'model_r2ad.pt'
    run('scripts/train_r2ad.py', '--config', config, '--safety-area', 'SafetyZone', '--output', model,
        '--epochs', '1', '--batch-size', '2', '--workers', '0', '--device', 'cpu', '--latent-dims', '8',
        '--patch-size', '32', '--fixed-patch-size', '--samples-per-frame', '1', '--monitor-every', '0',
        '--no-latent-audit', '--no-save-training-preview')
    calib = tmp_path / 'calib'
    run('scripts/evaluate_r2ad.py', '--config', config, '--safety-area', 'SafetyZone', '--checkpoint', model,
        '--input', tmp_path / 'val.csv', '--output-dir', calib, '--calibrate', '--stride', '32', '--device', 'cpu')
    assert json.loads((calib / 'threshold.json').read_text())['score_mode'] == 'l1'
    done = subprocess.run([sys.executable, 'scripts/evaluate_r2ad.py', '--config', str(config), '--safety-area', 'SafetyZone',
                           '--checkpoint', str(model), '--input', str(tmp_path / 'test.csv'), '--output-dir', str(tmp_path / 't'),
                           '--threshold-json', str(calib / 'threshold.json'), '--stride', '32', '--device', 'cpu',
                           '--score-mode', 'ssim'], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode != 0 and 'score_mode' in done.stderr
