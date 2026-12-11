import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from r2ad.core import Decoder, Encoder  # noqa: E402


def test_smoke_test_reports_checks(tmp_path):
    rng = np.random.default_rng(0)
    rows = {'val': [], 'test': []}
    for split, label in (('val', 'normal'), ('val', 'normal'), ('test', 'anomalous')):
        path = tmp_path / f'{split}_{len(rows[split])}.png'
        cv2.imwrite(str(path), rng.integers(0, 255, (192, 192, 3), dtype=np.uint8))
        rows[split].append(f'{path},{label}')
    for split, lines in rows.items():
        (tmp_path / f'{split}.csv').write_text('source,label\n' + '\n'.join(lines) + '\n')
    cv2.imwrite(str(tmp_path / 'mask.png'), np.full((192, 192), 255, np.uint8))
    run = tmp_path / 'run'
    run.mkdir()
    torch.save(dict(encoder_state_dict=Encoder(8).state_dict(), decoder_state_dict=Decoder(8).state_dict(),
                    latent_dims=8, epoch=1, config=dict(patch_size=64)), run / 'model_r2ad.pt')
    (run / 'training_summary.json').write_text(json.dumps(dict(
        status='completed', config=dict(epochs=2), best_epoch=2, best_validation_mse=.1,
        epochs=[dict(validation_mse=.2), dict(validation_mse=.1)])))
    res = subprocess.run([sys.executable, str(ROOT / 'scripts/smoke_test_r2ad_model.py'),
                          '--run-dir', str(run), '--split-dir', str(tmp_path), '--mask', str(tmp_path / 'mask.png'),
                          '--frames', '2', '--device', 'cpu'], capture_output=True, text=True)
    report = json.loads((run / 'smoke_test/report.json').read_text())
    status = {c['check']: c['status'] for c in report['checks']}
    assert status['checkpoint'] == 'PASS', res.stdout + res.stderr
    assert status['training status'] == 'PASS' and status['validation MSE'] == 'PASS'
    assert status['inference normal'] == 'PASS' and 'separation' in status and 'learning' in status
    assert (run / 'smoke_test/normal_0.jpg').is_file()
    # An untrained model need not beat the baseline: exit code mirrors FAIL checks.
    assert res.returncode == (1 if 'FAIL' in status.values() else 0)


def test_missing_checkpoint_fails(tmp_path):
    res = subprocess.run([sys.executable, str(ROOT / 'scripts/smoke_test_r2ad_model.py'),
                          '--run-dir', str(tmp_path), '--split-dir', str(tmp_path)], capture_output=True, text=True)
    assert res.returncode == 1 and 'not found' in res.stdout
