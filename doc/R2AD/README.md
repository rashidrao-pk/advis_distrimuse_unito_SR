# R²AD vs ADVIS: run order

Run everything from the repo root on Epito. Every step writes into `$RUN` or `$CMP`.

|                | ADVIS (previous)                                    | R²AD (this branch)                                         |
| -------------- | --------------------------------------------------- | ---------------------------------------------------------- |
| Models         | 4 VAE-GANs: PLeft, PRight, RoboArm, ConvBelt        | 1 VAE-GAN for the SafetyZone (union of the 4 areas)        |
| Training input | Masked bounding-box crop per area, resized to 128²  | Random patches inside the SafetyZone mask, resized to 128² |
| Frame score    | TAAS (offset, sigma, quantile) for each area        | Stitched residual map, spatial q99 (also per area)         |
| Decision       | Anomalous if any area is over its threshold         | Score > p99 of normal validation scores                    |

## 0. Session

From the mercurio login node, in the repo root:

```bash
bash hpc/gpu_check.sh                 # free GPUs on every partition, best first
bash hpc/gpu.sh best --tmux r2ad      # or: a100 | h100 | h200 | l40s | v100 | l4 | t4
```

`gpu.sh` opens a shell on the GPU node. The right environment is already active and checked: `pt_312` on aarch64 (A100, GH200), and `pt_312_x86` on x86_64 (H200, L40S, V100S, T4, L4). The x86 environment is built automatically the first time. To run one command without opening a shell: `bash hpc/gpu.sh best -- python -u scripts/train_r2ad.py ...`. To use an existing allocation: `source hpc/node_env.sh`.

```bash
export CFG=configs/cf_dataset_epito.yaml
export SPLIT=/beegfs/home/mrashid/datasets/AD/SR/V6/r2ad/annotated_split
export ANN=reports/safety_area_annotations/saved_annotation/scenario_8_16_back_view_annotations.csv
export PATCH=96 STRIDE=96 Z=64                          # the R²AD variant under test
export RUN=results/r2ad/SafetyZone_p${PATCH}_z${Z}
export CMP=$RUN/compare_advis
mkdir -p "$CMP"; git rev-parse HEAD > "$RUN/git_commit.txt"
```

## 1. Data (once; skip if `$SPLIT` exists)

```bash
# Full-resolution frames, scenarios 1-7 (normal) and 8-16 (unexpected)
python scripts/process_rosbags_to_frames_rrad.py --config $CFG --all --camera back_view --process-to frames --progress

# SafetyZone union mask, then the annotation-aware split (scenario-grouped, no copies)
python scripts/preprocess_r2ad.py --config $CFG --mask-only
python scripts/preprocess_r2ad.py --config $CFG --transfer manifest --split-mode grouped \
  --val-fraction 0.20 --test-fraction 0.20 --seed 42 \
  --annotations $ANN --camera back_view --output-dir $SPLIT

# Check the split before training: must PASS
python scripts/check_r2ad_workflow.py --config $CFG --split-dir $SPLIT --run-dir $RUN
python scripts/preview_r2ad_splits.py --config $CFG --split-dir $SPLIT --output-dir $RUN/split_preview
```

Split outputs: `train.csv`/`val.csv` (normal only), `test.csv` (labelled normal + anomalous), `normal_test.csv`, `unknown_test.csv` (left out of scoring).

## 2. Train R²AD

```bash
python -u scripts/train_r2ad.py --config $CFG --safety-area SafetyZone \
  --train-dir $SPLIT/train.csv --val-dir $SPLIT/val.csv --output $RUN/model_r2ad.pt \
  --patch-size $PATCH --fixed-patch-size --latent-dims $Z \
  --epochs 20 --batch-size 32 --workers 8 --device cuda --precision bf16 \
  --aug-translate 0.005 --aug-rotate 0 --aug-zoom-min 1 --aug-zoom-max 1.03 \
  --aug-contrast 0.05 --aug-brightness 4 --samples-per-frame 6 \
  --save-cp-k 1 --latent-audit-every 5 2>&1 | tee $RUN/train.log
```

- Append `--preview-only` first to check the inputs in `$RUN/training_setup/index.html`.
- Resume: `python -u scripts/train_r2ad.py --resume $RUN/last_checkpoint.pt --epochs 20`. `--epochs` is the total, not the number of extra epochs.
- `model_r2ad.pt` is the checkpoint with the best validation MSE. Never pick a checkpoint by its test results.

**Smoke-test the trained model** before step 3 (takes about a minute; exit code 1 if anything fails):

```bash
python scripts/smoke_test_r2ad_model.py --config $CFG --run-dir $RUN --split-dir $SPLIT --device cuda
```

It checks that the checkpoint loads with finite weights and that training completed with a falling validation MSE. It then runs 3 normal and 3 anomalous frames to check that scores are finite, the mask is covered, the reconstruction isn't blank and a repeat run gives the same result. Finally, it checks that the model reconstructs better than a mean-colour baseline and that anomalous frames score higher on average. Results go to `$RUN/smoke_test/` (`report.json` plus original | reconstruction | error images). Add `--checkpoint $RUN/checkpoints/model_r2ad_epoch_0010.pt` to test a different epoch.

## 3. Calibrate and score R²AD

```bash
EVAL="--config $CFG --safety-area SafetyZone --checkpoint $RUN/model_r2ad.pt \
  --patch-size $PATCH --stride $STRIDE --min-coverage 0.85 --sigma 1 \
  --batch-size 32 --device cuda --area-scores"

python -u scripts/evaluate_r2ad.py $EVAL --input $SPLIT/val.csv \
  --output-dir $RUN/calibration --calibrate --threshold-percentile 99 &&
python -u scripts/evaluate_r2ad.py $EVAL --input $SPLIT/test.csv \
  --output-dir $RUN/test --threshold-json $RUN/calibration/threshold.json
```

`--area-scores` needs the four `data.mask_types` masks in the config to exist. It scores the same stitched map inside each ADVIS area mask, and calibration saves a threshold for each area. One model then gives results per area as well as one SafetyZone result.

## 4. Score ADVIS on the same frames

The ADVIS models and thresholds are the ones already trained (`models.checkpoints`, `results/V6/thresholds`). Use the TAAS setting you selected before:

```bash
ADVIS="--config $CFG --input_type frames --safety_areas PLeft PRight RoboArm ConvBelt \
  --threshold_calibration_mode val --threshold_strategy percentile --threshold_percentile 99.0 \
  --offset 3 --sigma 1.5 --quantile 0.99 --taas_backend cython --scores-only"

python scripts/infer_offline.py $ADVIS --input $SPLIT/test.csv --output_csv $CMP/advis_test.csv
python scripts/infer_offline.py $ADVIS --input $SPLIT/val.csv  --output_csv $CMP/advis_val.csv
```

`--input` accepts the R²AD split CSVs directly, so both methods score exactly the same full-resolution PNGs.

## 5. Compare

```bash
python scripts/compare_r2ad_advis.py \
  --r2ad-test $RUN/test/scores.csv --r2ad-threshold $RUN/calibration/threshold.json \
  --advis-test $CMP/advis_test.csv --advis-val $CMP/advis_val.csv \
  --heldout-root /beegfs/home/mrashid/datasets/AD/SR/V6/r2ad/sources/unexpected \
  --out-dir $CMP
```

Outputs in `$CMP`:

| File               | Contents                                                                             |
| ------------------ | ------------------------------------------------------------------------------------ |
| `comparison.md`    | Main table: AUROC, AUPRC, recall, FPR, precision, F1 and balanced accuracy           |
| `comparison.csv`   | Same table with confusion counts; `level` = SafetyZone or one of the 4 areas          |
| `per_scenario.csv` | SafetyZone recall/FPR for each scenario, to find failures that the totals hide        |

The table has three rows for each scope and level:

- `R2AD`: the R²AD model with its own p99 validation threshold.
- `ADVIS (native thr)`: the previous method as it was deployed, with its own thresholds.
- `ADVIS (val p99)`: the ADVIS thresholds recalibrated with R²AD's rule on the same `val.csv`.

## 6. Report the results

- **Main result:** AUROC and AUPRC in the `heldout` scope (scenarios 8–16). Neither method trained on these scenarios. The `test (all)` scope also contains normal recordings that the ADVIS models may have trained on, which lowers ADVIS's FPR.
- **Thresholded metrics:** report both ADVIS rows. Calibrating on the same frames with the same rule is fair to R²AD. The native thresholds show how the previous system behaved.
- **Per area:** R²AD has no area-specific model. Its per-area score is the shared map restricted to that area's mask, so check `coverage_<area>` in `test/scores.csv`.
- **Do not:** tune on test, mix the thresholds of the two methods, or count unknown frames as normal.

## Optional diagnostics

```bash
# Camera-shift robustness (normal frames only)
python scripts/stress_test_r2ad.py --config $CFG --safety-area SafetyZone \
  --input $SPLIT/normal_test.csv --checkpoint $RUN/model_r2ad.pt \
  --threshold-json $RUN/calibration/threshold.json --output-dir $RUN/robustness --device cuda

# Visual checkpoint comparison on fixed normal/anomalous scenes
python scripts/inspect_r2ad_checkpoints.py --config $CFG --split-dir $SPLIT \
  --checkpoint-dir $RUN --output-dir $RUN/checkpoint_inspection \
  --patch-size $PATCH --stride $STRIDE --device cuda

# Inference animation for one frame
python scripts/animate_r2ad_inference.py --config $CFG --checkpoint $RUN/model_r2ad.pt \
  --image /beegfs/home/mrashid/datasets/AD/SR/V6/r2ad/sources/unexpected/scenario_8_1/frame_000164.png \
  --output $RUN/inference.gif --patch-size $PATCH --stride $STRIDE --device cuda
```

Background and design notes: [TRAINING_RUNBOOK.md](TRAINING_RUNBOOK.md) (full details), [PATCH_AND_LATENT_EXPERIMENTS.md](PATCH_AND_LATENT_EXPERIMENTS.md).
