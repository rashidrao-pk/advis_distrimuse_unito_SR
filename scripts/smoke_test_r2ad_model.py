#!/usr/bin/env python3
"""Smoke test of a trained R2AD checkpoint: is it complete, sane and usable for inference?

  python scripts/smoke_test_r2ad_model.py --config $CFG --run-dir $RUN --split-dir $SPLIT --device cuda

Checks (PASS / WARN / FAIL; exit code 1 on any FAIL):
  1. checkpoint   loads, has encoder/decoder, finite weights, patch size + latent dims recorded
  2. training     training_summary.json status, epochs done vs planned, finite and improving val MSE
  3. inference    a few normal (val.csv) + anomalous (test.csv) frames: finite scores, mask coverage,
                  non-blank reconstruction, deterministic repeat
  4. learning     model reconstruction error beats a trivial "mean colour of the patch" predictor
  5. separation   anomalous frames score higher on average than normal ones (small sample: WARN only)
Writes <run-dir>/smoke_test/report.json and one original|reconstruction|error image per tested frame.
"""
import argparse, csv, json, math, sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r2ad.config import load_config, DEFAULT_CONFIG
from r2ad.core import boxes, checkpoint_patch_settings, extract, infer_map, load_models, read_mask

results = []


def check(name, status, detail):
    results.append(dict(check=name, status=status, detail=detail))
    print(f'[{status:4}] {name}: {detail}', flush=True)


def pick(csv_path, label, n, seed):
    if not csv_path.is_file():
        return []
    with csv_path.open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r.get('label', 'normal') == label]
    if not rows:
        return []
    idx = np.random.default_rng(seed).choice(len(rows), min(n, len(rows)), replace=False)
    return [Path(rows[i]['source']) for i in sorted(idx)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(DEFAULT_CONFIG))
    p.add_argument('--run-dir', required=True, help='Folder with model_r2ad.pt and training_summary.json')
    p.add_argument('--checkpoint', help='Default: <run-dir>/model_r2ad.pt')
    p.add_argument('--split-dir', required=True, help='Folder with val.csv and test.csv')
    p.add_argument('--mask', help='Default: r2ad.safety_zone_mask from the config')
    p.add_argument('--frames', type=int, default=3, help='Frames per class')
    p.add_argument('--stride', type=int)
    p.add_argument('--min-coverage', type=float, default=.85)
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    run, split = Path(a.run_dir), Path(a.split_dir)
    ckpt = Path(a.checkpoint or run / 'model_r2ad.pt')
    out = run / 'smoke_test'
    out.mkdir(parents=True, exist_ok=True)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device

    # 1. Checkpoint
    if not ckpt.is_file():
        check('checkpoint', 'FAIL', f'not found: {ckpt}')
        return finish(out)
    try:
        enc, dec, ck = load_models(ckpt, device)
    except Exception as e:  # noqa: BLE001 - report any load error
        check('checkpoint', 'FAIL', f'cannot load {ckpt}: {e}')
        return finish(out)
    bad = [k for m in (enc, dec) for k, v in m.state_dict().items() if not torch.isfinite(v).all()]
    cfg = ck.get('config', {})
    check('checkpoint', 'FAIL' if bad else 'PASS',
          f'non-finite weights in {bad[:3]}' if bad else
          f'{ckpt.name}: epoch {ck.get("epoch")}, val MSE {ck.get("val_mse") or ck.get("best_val_mse")}, '
          f'patch {cfg.get("patch_size")}, latent {ck.get("latent_dims")}, {ckpt.stat().st_size / 1e6:.0f} MB')
    if cfg.get('patch_size') is None:
        check('checkpoint config', 'WARN', 'patch_size not recorded; inference falls back to 224')

    # 2. Training record
    summary_path = run / 'training_summary.json'
    if summary_path.is_file():
        s = json.loads(summary_path.read_text())
        planned = s.get('config', {}).get('epochs')
        done = len(s.get('epochs', []))
        status = 'PASS' if s.get('status') == 'completed' else 'WARN'
        check('training status', status, f'status={s.get("status")}, epochs {done}/{planned}, '
              f'best epoch {s.get("best_epoch")} (val MSE {s.get("best_validation_mse")})')
        vals = [e.get('validation_mse') for e in s.get('epochs', []) if e.get('validation_mse') is not None]
        if vals:
            finite = all(math.isfinite(v) for v in vals)
            improved = min(vals) < vals[0]
            check('validation MSE', 'PASS' if finite and improved else 'FAIL' if not finite else 'WARN',
                  f'first {vals[0]:.5f} -> best {min(vals):.5f} -> last {vals[-1]:.5f}')
    else:
        check('training status', 'WARN', f'no {summary_path.name} (older run?)')
    if not (run / 'last_checkpoint.pt').is_file():
        check('resume state', 'WARN', 'no last_checkpoint.pt: training cannot be resumed')

    # 3-5. Inference on real frames
    mask_path = a.mask or (load_config(a.config).get('r2ad') or {}).get('safety_zone_mask')
    patch, stride = checkpoint_patch_settings(ck, None, a.stride)
    normal = pick(split / 'val.csv', 'normal', a.frames, a.seed)
    anomalous = pick(split / 'test.csv', 'anomalous', a.frames, a.seed)
    if not normal:
        check('inference', 'FAIL', f'no normal frames in {split / "val.csv"}')
        return finish(out)
    if not anomalous:
        check('inference', 'WARN', f'no anomalous frames in {split / "test.csv"}; separation not checked')
    scores = {'normal': [], 'anomalous': []}
    model_err, base_err = [], []
    mask = None
    for label, paths in (('normal', normal), ('anomalous', anomalous)):
        for i, path in enumerate(paths):
            frame = cv2.imread(str(path))
            if frame is None:
                check('inference', 'FAIL', f'unreadable frame {path}')
                continue
            mask = mask if mask is not None else read_mask(mask_path, frame.shape)
            r = infer_map(frame, mask, enc, dec, device, patch, stride, a.min_coverage, 32, 1., return_reconstruction=True)
            ok = math.isfinite(r['score']) and r['coverage_ratio'] > .5 and r['reconstruction'][r['covered']].std() > 2
            if i == 0:  # deterministic repeat
                again = infer_map(frame, mask, enc, dec, device, patch, stride, a.min_coverage, 32, 1.)['score']
                ok &= abs(again - r['score']) < 1e-5 * max(1, abs(r['score']))
            check(f'inference {label}', 'PASS' if ok else 'FAIL',
                  f'{path.parent.name}/{path.name}: score {r["score"]:.5f}, coverage {r["coverage_ratio"]:.2f}, '
                  f'{len(r["boxes"])} patches')
            scores[label].append(r['score'])
            if label == 'normal':  # learning: model vs mean-colour baseline on the same patches
                inp = torch.stack([extract(frame, b) for b in r['boxes'][:64]]).to(device)
                with torch.inference_mode():
                    pred = dec(enc(inp)[0])
                model_err.append((inp - pred).abs().mean().item())
                base_err.append((inp - inp.mean((2, 3), keepdim=True)).abs().mean().item())
            heat = cv2.applyColorMap(np.clip(r['map'] / .5 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_HOT)
            panel = np.hstack([frame, r['reconstruction'], heat])
            cv2.imwrite(str(out / f'{label}_{i}.jpg'), cv2.resize(panel, None, fx=.4, fy=.4))
    if model_err:
        m, b = float(np.mean(model_err)), float(np.mean(base_err))
        check('learning', 'PASS' if m < b else 'FAIL',
              f'normal-patch L1: model {m:.4f} vs mean-colour baseline {b:.4f}')
    if scores['normal'] and scores['anomalous']:
        n, an = float(np.mean(scores['normal'])), float(np.mean(scores['anomalous']))
        check('separation', 'PASS' if an > n else 'WARN',
              f'mean score anomalous {an:.5f} vs normal {n:.5f} ({len(scores["anomalous"])}+{len(scores["normal"])} frames)')
    return finish(out, dict(checkpoint=str(ckpt), patch_size=patch, stride=stride, device=device, scores=scores))


def finish(out, extra=None):
    failed = any(r['status'] == 'FAIL' for r in results)
    (out / 'report.json').write_text(json.dumps(dict(passed=not failed, checks=results, **(extra or {})), indent=2))
    print(f'\n{"FAILED" if failed else "OK"}: report in {out / "report.json"}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
