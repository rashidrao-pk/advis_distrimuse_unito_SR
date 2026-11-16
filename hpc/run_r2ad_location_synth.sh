#!/usr/bin/env bash
# Synthetic location/appearance sanity check (doc/R2AD/LOCATION_PER_AREA_AND_COMPARISON.md, section 7),
# written under results/r2ad_location/synth instead of /tmp.
# Trains B (no conditioning) and D (coord_area), calibrates, evaluates and compares them.
# Usage (repo root, GPU node, pt_312 active):  bash hpc/run_r2ad_location_synth.sh [cuda|cpu]
set -euo pipefail
cd "$(dirname "$0")/.."
DEVICE=${1:-cuda}
OUT=$(pwd)/results/r2ad_location/synth      # absolute: the generator writes these paths into config.yaml
RUNS=$OUT/runs

[ -f "$OUT/config.yaml" ] || python scripts/make_r2ad_location_synth.py "$OUT"

COMMON=(--config "$OUT/config.yaml" --safety-area SafetyZone --epochs 4 --batch-size 32 --device "$DEVICE"
  --latent-dims 16 --patch-size 32 --fixed-patch-size --samples-per-frame 12 --monitor-every 0
  --aug-translate 0 --aug-rotate 0 --aug-contrast 0 --aug-brightness 0 --seed 1
  --adv-weight 0 --recon-loss mse_ssim --no-persistent-workers)

declare -A COND=([B]=none [D]=coord_area)
for NAME in B D; do
  R=$RUNS/$NAME
  python -u scripts/train_r2ad.py "${COMMON[@]}" --condition "${COND[$NAME]}" --output "$R/model_r2ad.pt"
  python -u scripts/evaluate_r2ad.py --config "$OUT/config.yaml" --safety-area SafetyZone \
    --input "$OUT/val.csv" --checkpoint "$R/model_r2ad.pt" --output-dir "$R/calib" \
    --calibrate --stride 16 --device "$DEVICE"
  python -u scripts/evaluate_r2ad.py --config "$OUT/config.yaml" --safety-area SafetyZone \
    --input "$OUT/test.csv" --checkpoint "$R/model_r2ad.pt" --output-dir "$R/test" \
    --threshold-json "$R/calib/threshold.json" --stride 16 --device "$DEVICE"
done

python scripts/compare_advis_r2ad.py --manifest "$OUT/test.csv" \
  --r2ad B="$RUNS/B/test/scores.csv" D="$RUNS/D/test/scores.csv" \
  --r2ad-threshold B="$RUNS/B/calib/threshold.json" D="$RUNS/D/calib/threshold.json" \
  --output-dir "$OUT/compare" --bootstrap 200

echo "Done. Read $OUT/compare/comparison.md"
