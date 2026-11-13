#!/usr/bin/env python3
"""Synthetic location/appearance sanity check for R2AD (see doc/R2AD/LOCATION_PER_AREA_AND_COMPARISON.md section 7).

Usage: python scripts/make_r2ad_location_synth.py OUTPUT_DIR
Writes frames, four component masks, a SafetyZone mask, train/val/test CSVs and config.yaml.
"""
import csv, sys
from pathlib import Path
import cv2, numpy as np, yaml
root = Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True)
H, W = 96, 192; AREAS = ('PLeft', 'PRight', 'RoboArm', 'ConvBelt'); rng = np.random.default_rng(0)
masks = {}
for i, a in enumerate(AREAS):
    m = np.zeros((H, W), np.uint8); m[:, i*48:(i+1)*48] = 255
    masks[a] = root/'masks'/f'{a}.png'; masks[a].parent.mkdir(exist_ok=True); cv2.imwrite(str(masks[a]), m)
cv2.imwrite(str(root/'masks'/'SafetyZone.png'), np.full((H, W), 255, np.uint8))
def frame(kind):
    f = rng.integers(70, 110, (H, W, 3)).astype(np.uint8)          # same texture everywhere
    f = cv2.GaussianBlur(f, (3, 3), 0)
    def square(x0, color):
        x = int(rng.integers(x0+4, x0+48-20)); y = int(rng.integers(4, H-20)); f[y:y+16, x:x+16] = color
    square(0, (235, 235, 235))                                       # normal: 'person' always in PLeft
    if kind == 'location': square(96, (235, 235, 235))               # same object, wrong area (RoboArm)
    if kind == 'appearance': square(48, (40, 40, 220))               # unseen object (PRight)
    return f
rows = []
plan = [('train', '1_0', 'normal', 240), ('val', '2_0', 'normal', 60), ('test', '3_0', 'normal', 40),
        ('test', '8_1', 'location', 40), ('test', '9_1', 'appearance', 40)]
for split, scen, kind, n in plan:
    for i in range(n):
        p = root/'frames'/f'scenario_{scen}'/f'frame_{i:06d}.png'; p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), frame(kind))
        lab = {a: 'normal' for a in AREAS}
        if kind == 'location': lab['RoboArm'] = 'anomalous'
        if kind == 'appearance': lab['PRight'] = 'anomalous'
        rows.append(dict(split=split, label='normal' if kind == 'normal' else 'anomalous', source=str(p.resolve()),
                         scenario=scen, camera='back_view', frame_id=i, **{f'label_{a}': v for a, v in lab.items()}))
for s in ('train', 'val', 'test'):
    with (root/f'{s}.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(r for r in rows if r['split'] == s)
(root/'config.yaml').write_text(yaml.safe_dump({'data': {'dataset_base': str(root), 'mask_types': {a: str(p) for a, p in masks.items()}},
    'results': {'output_dir': str(root/'results')}, 'r2ad': {'safety_zone_mask': str(root/'masks'/'SafetyZone.png'),
    'train_frames': str(root/'train.csv'), 'val_frames': str(root/'val.csv'), 'test_frames': str(root/'test.csv')}}))
print('ok', len(rows))
