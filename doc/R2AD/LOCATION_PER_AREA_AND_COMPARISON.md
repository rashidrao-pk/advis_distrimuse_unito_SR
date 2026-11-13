# R2AD: location conditioning, GAN-free losses, per-area scoring, and the ADVIS comparison

Added 2026-11-12. Old checkpoints, thresholds and commands still work unchanged; every new
behaviour is opt-in through a flag and is recorded in the checkpoint / `threshold.json`.

## Why

| Problem in the SafetyZone R2AD run | Change |
| --- | --- |
| One model for the union of four areas sees random rectangles **without knowing where they came from**. A normal-looking object in the wrong area (operator in RoboArm, a box on a walkway) can reconstruct well and pass. | `--condition coord` / `coord_area` |
| Discriminator at ~98.7% accuracy by epoch 16 and the weighted GAN term (~0.056) is about the size of the reconstruction term (~0.067); probes show distorted normal edges. | `--adv-weight 0` (plain VAE), `--adv-mode feature`, `--recon-loss mse_ssim` |
| Raw RGB L1 residual is high on normal edges/texture. | `--score-mode ssim` / `mix` at calibration/evaluation |
| One SafetyZone q99 over ~300k pixels can dilute a small anomaly in one area; no per-area alarm. | Per-area q99 scores and per-area thresholds, frame alarm = any area |

## 1. Location conditioning (`--condition`)

Conditioning travels **inside the model input** as extra channels after RGB, so every
existing `enc(x)` call keeps working:

* `coord` — 2 CoordConv channels: absolute frame x and y of every pixel in [-1, 1]. These
  encode both position and patch extent.
* `coord_area` — `coord` plus one binary membership channel per component area
  (`data.mask_types.PLeft/PRight/RoboArm/ConvBelt`, 6 channels in total).

The encoder sees all channels. The decoder also gets a compact location vector (spatial
mean and std of each conditioning channel) concatenated to `z`, so the location prior
reaches the reconstruction directly. Residuals are always computed on RGB only. Camera
augmentation warps the component masks with the same matrix as the image and SafetyZone
mask. Coordinates are those of the sampled box in the augmented scene, i.e. fixed image
coordinates, which is also what inference uses.

Checkpoints record `condition`, `condition_areas` and the absolute component-mask paths.
`load_models` rebuilds the conditioner and attaches it to the encoder, so `infer_map`,
benchmarks, animations, stress tests and checkpoint inspection need no extra arguments.
`evaluate_r2ad.py` prefers the masks from `--config` (machine-portable). A conditioned
encoder called without its conditioner fails with an explicit error; it is never fed
3 channels silently.

**What conditioning does not do.** With KL weight 1e-4 the latent is almost unconstrained.
The encoder can still carry "there is a person here" through `z`, and a large-capacity
decoder may then reproduce it anywhere. Conditioning gives the model the *ability* to learn
location-specific normality; whether it does is an empirical question for section 4. If
location anomalies are still missed, try a larger `--kl-weight` (e.g. 1e-3 to 1e-2) so that
`z` carries less and the decoder relies more on the location prior.

The synthetic sanity check at the end of this document tests the mechanism.

Resuming a run with a different `--condition` is refused: encoder/decoder shapes differ.

## 2. Reducing or removing the GAN

| Flag | Effect |
| --- | --- |
| `--adv-weight 0` | The discriminator is never run or updated: a plain VAE. Discriminator metrics are reported as 0. |
| `--adv-mode feature` | Feature matching: the generator matches discriminator conv features of the input instead of trying to fool it (Salimans et al. 2016). This is far more stable when D is winning. |
| `--recon-loss mse_ssim --ssim-weight 0.5` | Adds `(1 - SSIM)` (11×11 Gaussian window) to MSE: structure-aware and less blurry. |
| `--recon-loss l1` | L1 instead of MSE. |

Validation selection still uses plain MSE, so `validation_mse` stays comparable across runs.
The `train_mse` column is the chosen reconstruction objective.

## 3. Score modes and per-area scoring

`evaluate_r2ad.py --score-mode {l1,ssim,mix}`:

* `l1` — the legacy mean absolute RGB residual / 2.
* `ssim` — `(1 - SSIM) / 2`.
* `mix` — the average of the two.

All three lie in [0, 1], go through the same Hann stitching, and take the SafetyZone q99.
`threshold.json` records `score_mode`; evaluating with a different mode is rejected, and
older thresholds are read as `l1`.

Per-area scoring is on by default (`--no-area-scores` disables it). It is the q99 of the same
stitched map inside each component area, using covered pixels only. An area with no covered
pixel scores **NaN, not 0**, so it is never silently "normal". Calibration writes
`area_thresholds` (the same percentile per area, on normal validation frames). Evaluation
adds:

`score_<Area>`, `coverage_<Area>`, `anomalous_<Area>`, `anomalous_any_area`

alongside the existing `score` / `anomalous` and the annotation columns `label_<Area>`.

## 4. Experiment matrix on Epito

Keep the split, patch size, epochs and seed fixed, and change one thing at a time. Each run
below uses the 128-px setup from `PATCH_AND_LATENT_EXPERIMENTS.md`:

```bash
export SPLIT=/beegfs/home/mrashid/datasets/AD/SR/V6/r2ad/annotated_split
COMMON="--config configs/cf_dataset_epito.yaml --safety-area SafetyZone \
  --train-dir $SPLIT/train.csv --val-dir $SPLIT/val.csv \
  --patch-size 128 --fixed-patch-size --latent-dims 64 --epochs 20 --batch-size 32 \
  --workers 8 --device cuda --precision bf16 --samples-per-frame 6 --save-cp-k 1 \
  --aug-translate 0.005 --aug-rotate 0 --aug-zoom-min 1 --aug-zoom-max 1.03 \
  --aug-contrast 0.05 --aug-brightness 4"

# A. control: current objective (VAE-GAN, no location)
python -u scripts/train_r2ad.py $COMMON --output results/r2ad/SZ_p128_A_control/model_r2ad.pt
# B. GAN off + SSIM
python -u scripts/train_r2ad.py $COMMON --adv-weight 0 --recon-loss mse_ssim \
  --output results/r2ad/SZ_p128_B_nogan_ssim/model_r2ad.pt
# C. B + location (coordinates)
python -u scripts/train_r2ad.py $COMMON --adv-weight 0 --recon-loss mse_ssim --condition coord \
  --output results/r2ad/SZ_p128_C_coord/model_r2ad.pt
# D. B + location + area channels
python -u scripts/train_r2ad.py $COMMON --adv-weight 0 --recon-loss mse_ssim --condition coord_area \
  --output results/r2ad/SZ_p128_D_coordarea/model_r2ad.pt
# Optional E: D with feature matching instead of no GAN
python -u scripts/train_r2ad.py $COMMON --adv-weight 0.01 --adv-mode feature --recon-loss mse_ssim \
  --condition coord_area --output results/r2ad/SZ_p128_E_coordarea_fm/model_r2ad.pt
```

The B vs C/D difference isolates location; A vs B isolates the objective. Do not pick a
winner from validation MSE: lower MSE can mean the model also reconstructs anomalies.

Calibrate and evaluate each run (repeat per `RUN`, and optionally per score mode):

```bash
RUN=results/r2ad/SZ_p128_D_coordarea; MODE=mix
python -u scripts/evaluate_r2ad.py --config configs/cf_dataset_epito.yaml --safety-area SafetyZone \
  --input $SPLIT/val.csv --checkpoint $RUN/model_r2ad.pt --output-dir $RUN/calib_$MODE \
  --calibrate --score-mode $MODE --batch-size 64 --device cuda
python -u scripts/evaluate_r2ad.py --config configs/cf_dataset_epito.yaml --safety-area SafetyZone \
  --input $SPLIT/test.csv --checkpoint $RUN/model_r2ad.pt --output-dir $RUN/test_$MODE \
  --threshold-json $RUN/calib_$MODE/threshold.json --batch-size 64 --device cuda
```

## 5. Per-area ADVIS on exactly the same frames

`infer_offline.py --input_type frames` now accepts the split CSV, so ADVIS scores the same
source frames, and its `sample_id` equals R2AD's `file`:

```bash
python -u scripts/infer_offline.py --input_type frames --input $SPLIT/test.csv \
  --config configs/cf_dataset_epito.yaml --dataset_version V6 \
  --threshold_calibration_mode val --threshold_strategy percentile --threshold_percentile 99 \
  --rolling none --scores-only --output_csv results/compare/advis_test_scores.csv
```

* `--threshold_calibration_mode val` is required for an honest comparison. The default
  `auto` **prefers test-calibrated thresholds**, which would bias ADVIS TPR/FPR. AUROC/AUPR
  are threshold-free and unaffected.
* `--rolling none`: a rolling window over a multi-scenario CSV would carry scores across
  recording boundaries. (Rolling or temporal policies can be compared later, per recording.)
* Keep the same TAAS `--offset/--sigma/--quantile` that the ADVIS thresholds were calibrated with.

## 6. Comparison: per scenario, per area, AUROC/AUPR

```bash
python scripts/compare_advis_r2ad.py --manifest $SPLIT/test.csv \
  --advis ADVIS=results/compare/advis_test_scores.csv \
  --r2ad A_control=results/r2ad/SZ_p128_A_control/test_l1/scores.csv \
         D_coordarea=results/r2ad/SZ_p128_D_coordarea/test_mix/scores.csv \
  --r2ad-threshold A_control=results/r2ad/SZ_p128_A_control/calib_l1/threshold.json \
                   D_coordarea=results/r2ad/SZ_p128_D_coordarea/calib_mix/threshold.json \
  --output-dir results/compare/advis_vs_r2ad --bootstrap 1000
```

Outputs: `comparison.md` (tables), `comparison_metrics.csv` (every number),
`joined_scores.csv` (per-frame scores of every method plus labels) and
`comparison_summary.json`.

How to read it:

* **Methods.** ADVIS's frame score is max over areas of its threshold-normalised score.
  `NAME` is R2AD's single SafetyZone q99. `NAME[max-area]` is the same R2AD model scored as
  max over areas of `score_area / tau_area`, which is the like-for-like counterpart of ADVIS.
* **Levels.** `frame` uses the frame label (anomalous if any area is anomalous). `PLeft`
  through `ConvBelt` score each area against its own `label_<Area>`; unknown labels are
  excluded at that level only.
* **Protocols.**
  * `vs_normal_pool`: one scenario's anomalous frames against every normal test frame. This
    is the per-anomaly-type number to report.
  * `within`: normal vs anomalous frames of the same recording. Defined only when both
    occur; it measures localisation in time.
  * `all`: everything pooled, with a 95% CI from a scenario-block bootstrap. Frames inside
    a recording are correlated, so whole scenarios are resampled.
* **Integrity.** The script refuses scores for files that are not in the manifest. It also
  refuses a comparison on fewer frames than the manifest unless `--allow-partial` is passed,
  in which case it reports the intersection.
* `test.csv` excludes unknown frames by construction. `unknown_test.csv` can be scored
  separately but carries no ground truth.

## 7. Synthetic sanity check (CPU, 2026-11-12)

A designed test, not evidence about the real data. Frames are 96×192 with four 48-px
vertical areas and identical texture everywhere. In normal frames a white 16×16
"person" appears only in PLeft. Test anomalies: `8_1` has the same white square inside
RoboArm (location only); `9_1` has an unseen blue square in PRight (appearance). Patch 32,
latent 16, 8 epochs, no augmentation, same seed; frame-level AUROC, `vs_normal_pool`:

Both runs: GAN off, `mse_ssim`, 4 epochs (B fresh; D resumed from epoch 3 to 4), L1 scoring,
99th-percentile normal-validation thresholds. B has no location input; D uses `coord_area`.

| frame score | 8_1 location | 9_1 appearance | all frames AUROC | FPR |
| --- | ---: | ---: | ---: | ---: |
| B, single SafetyZone q99 | 1.000 | 0.591 | 0.796 | 0.000 |
| B, max-area normalised | 1.000 | 1.000 | 1.000 | 0.100 |
| D, single SafetyZone q99 | 1.000 | 0.424 | 0.712 | 0.075 |
| D, max-area normalised | 1.000 | 1.000 | 1.000 | 0.150 |

Per-area FPR at each area's own threshold: RoboArm 0.212 (B) vs 0.025 (D); PLeft 0.017 (B)
vs 0.150 (D).

What this shows, and what it does not:

1. **Per-area scoring is the important fix.** The normal PLeft "person" already dominates
   the single SafetyZone q99, so an anomaly elsewhere can sit below normal frames' scores
   (AUROC 0.42–0.59). Normalising each area by its own threshold restores 1.00 for both models.
   Report `[max-area]` as R2AD's frame score.
2. **The location test saturated, so it does not demonstrate conditioning.** The unconditioned
   B also catches the wrong-place square. After 4 CPU epochs the model reconstructs
   squares poorly everywhere, and RoboArm's threshold is low because normal RoboArm never
   contains one. Per-area calibration alone therefore gives location sensitivity for
   objects the model reconstructs *badly*. Conditioning matters when a well-trained model
   reconstructs the object *well*, which is exactly the risk with the real 20-epoch SafetyZone
   model, and only the Epito runs (section 4) can test that.
3. Conditioning moved false alarms between areas (RoboArm down, PLeft up); it did not remove
   them. Treat C/D as hypotheses to test against B, not as the default.

Reproduce (about 10 CPU minutes per model):

```bash
python scripts/make_r2ad_location_synth.py /tmp/synth
COMMON="--config /tmp/synth/config.yaml --safety-area SafetyZone --epochs 4 --batch-size 32 --device cpu \
  --latent-dims 16 --patch-size 32 --fixed-patch-size --samples-per-frame 12 --monitor-every 0 \
  --aug-translate 0 --aug-rotate 0 --aug-contrast 0 --aug-brightness 0 --seed 1 --adv-weight 0 --recon-loss mse_ssim"
python scripts/train_r2ad.py $COMMON --output /tmp/synth/runs/B/model_r2ad.pt
python scripts/train_r2ad.py $COMMON --condition coord_area --output /tmp/synth/runs/D/model_r2ad.pt
# then evaluate_r2ad.py --calibrate on val.csv, evaluate on test.csv (stride 16), and compare_advis_r2ad.py
```

A useful next version of this check trains long enough that B reconstructs the square well
in PLeft, which is the regime where conditioning should matter.
