# LoGRef training and calibration

Fit the heading forests on your own labelled tracker stream, calibrate the axial strength and flip cutoff on separate recordings, and select the moderate length rule under a per-tracker harm budget. All commands below start in the LoGRef release root and use Python 3.10. Each command writes a new output directory.

## Run on your data

```sh
python -m pip install -r training/requirements.txt
python training/prepare_frames.py frames.jsonl run/tables
python training/train_heading.py run/tables/heading.csv run/heading
python training/calibrate_length.py run/tables/length.csv run/length
python training/export_weights.py run/heading run/length run/weights
python -m logref --weights run/weights --input evaluation_frames.jsonl --output predictions.jsonl
```

For separate heading and length cohorts, run the preparer on each manifest and pass the corresponding CSV to each fitter. The reference used RobMOT development features for heading and the two public trackers' development emissions for length. The tools also accept precomputed CSVs directly.

The release runtime accepts all 76 fitted length options. In the history pair, `[0, 0]` disables the optional 85th-percentile increment; the median baseline still runs. The point channel `off` skips point-based growth, `current` uses the current span, `both` uses the smaller of current and historical support, and `either` uses the larger. A fresh weights directory can be selected with `--weights`.

## Frame and annotation contract

Start with the JSONL frame format in [INFERENCE.md](../INFERENCE.md). Use native boxes and every upstream emission, including predictions, unmatched tracks and all neighboring boxes. Keep the original confidence, real timestamps, metric dimensions, signed input yaw and synchronized LiDAR pose. Each `(tracker, record, segment)` stream must be chronologically ordered. Give each independent sequence a distinct segment identifier within its recording. Scan paths resolve relative to the manifest.

Add these fields to the inference format:

| Level | Field | Meaning |
|---|---|---|
| Frame | `tracker`, `record` | Nonempty string identifiers. Use the same recording ID across trackers for paired LOO. |
| Frame | `partition` | `fit`, `cal` or `holdout`, consistent across all frames and trackers of a recording. Heading uses fit/cal separately. The preparer includes only fit/cal recordings in the length development CSV. |
| Matched box | `gt_yaw`, `vehicle` | Annotated world front in radians and a stable ground-truth vehicle ID within the sequence. The preparer computes the wrapped residual from input yaw. |
| Matched box | `gt_length` | Ground-truth full longitudinal extent in metres, positive. |

Supply annotations after matching each emitted box to a ground-truth instance at the same timestamp. Missing targets can be omitted or JSON null. The two targets are independently optional. All emissions contribute native history even when a target is missing. The extraction code uses the deployment geometry and dynamics kernels. Length span uses current neighboring native boxes to remove points inside them.

**Direct CSV interface.** One row per emission, unique on `tracker,record,segment,track,frame`. Use nonempty string IDs, integer frame, finite `time` in seconds increasing with frame per track, and empty cells for missing targets. Boolean fields accept true/false or 1/0. Preserve original fitting row order for exact forest reproduction.

| CSV | Additional columns |
|---|---|
| Heading | `partition,vehicle,angle,yaw,speed,forward,eligible`, then `g0..g68,h0..h26,s0..s22`. The reader orders feature columns by numeric suffix. `angle` is wrapped GT minus input yaw in radians. `speed` is planar speed and `forward` is signed longitudinal velocity, both in m/s from the eight-emission dynamics window. |
| Length | `raw,measurement,span,ref`. Lengths and spans are metres. `measurement` is the upstream detection-update flag. Use zero current span when unsupported or prediction-only. `ref` is matched GT length. Supply only development recordings to this CSV. |

The heading geometry vector is the first output of `logref.kernels.scan_features`. The three nine-value dynamics blocks from `dynamics` use 3, 8 and 20 preceding native boxes. The shape vector is row zero of the two end orderings returned by `scan_features`. Its first five values are length, width, height, distance and absolute longitudinal viewing component. Each nine-value end block contains inner/outer log counts, inner/outer roof, inner/outer width, setback and inner/outer intensity. Positive end precedes negative end. Missing end descriptors use −5. Eligibility requires at least 24 points, at least 12 in one outer end, and at least 8 across the two inner regions. For a new dataset, the frame preparer computes all these fields from scans and boxes.

## What the fitted parameters mean

**Heading.** The 72-tree joint regressor predicts cosine and sine of twice the angular residual, plus reversal probability. The 64-tree shape classifier fits the original and end-swapped eligible examples from the fit recordings, with inverse-square-root counts per sequence/vehicle. On calibration recordings, the preliminary flip vote uses up to 19 preceding emissions within 3 s, transports their signs to the current yaw, and discounts reversal evidence with forward motion. Search axial scales `0, 0.5, 1` and strict flip cutoffs `0.35, 0.5, 0.65, 0.8, 1` for minimum matched mean absolute wrapped heading error. Ties favor the higher cutoff, then smaller scale. The grid error in `calibration.json` evaluates this preliminary decision. Full replay then applies its contiguous-displacement check and the eligible symmetric shape veto at the fixed keep threshold 0.80. The veto can cancel a proposed flip. It does not change the axis.

**Length.** Build history before selecting labelled rows. Retain up to 20 previous emissions of the same track, resetting across a missing frame or a gap over 0.75 s. Measured native lengths provide the median and 85th percentile. The second-highest past point span provides historical support. Use the original median baseline, then search all 76 combinations of upper-history and point-span parameters; cap total growth at 35%. Prediction-only boxes pass through. On each LOO split, hold one complete recording out across every tracker. Minimize the unweighted mean of the mean absolute errors in observed tracker/recording cells. Retain the first feasible option in grid order on ties.

For each tracker separately, define raw-normal as absolute raw length error ≤10% of reference length. An incremental harm is a raw-normal observation still normal after the median baseline that falls outside tolerance under the candidate. The calibration cap is `floor(0.01 × raw_normal_count)` for that tracker. Existing baseline harms and repairs elsewhere do not offset incremental harms. Held-out harm counts are observations; the cap was enforced on the calibration complement.

| Output | Use |
|---|---|
| `heading/calibration.json` | Fit/cal recording lists, matched counts, all 15 grid results, selected scale and cutoff. |
| `length/final_folds.json`, `length/loo_predictions.csv` | Held recording, chosen moderate option, calibration and held-out counts by tracker, per-emission held predictions (including unmatched emissions within evaluated records). Use these for LOO comparisons. |
| `length/mining_preset.json` | Moderate option refitted on all development matches for deployment. Its calibration MAE uses those same matches. |
| `weights/` | Two estimators in the release loader's filenames plus `preset.json` containing thresholds, length option and SHA-256 digests. The loader's `UR_0` filenames are retained for custom runs; the preset tags them as custom. Only load trusted joblib files. |

## Check against the project replay

With the original trusted output archive available, run:

```sh
python training/verify_archive.py path/to/project/outputs
```

The check regenerates the two training tables in a temporary directory. For heading it uses the UR_0 fit/cal recording lists and compares `axis_scale, flip_threshold` with `settings.verified` in `joint_pose_20261129/calibration.json`. It compares the joint forest against the saved `('split', True)` model and both end orderings against the local veto model. For other recording-held-out heading runs use the fit/cal lists for that recording's fold. One fixed UR_0 model is used by the shipped deployment preset.

On the original UR_0 data: 1,172 labelled fit emissions, 880 eligible for shape fitting, 767 labelled calibration emissions. The selected scale and cutoff were 1.0 and 0.5. The largest prediction difference across 2,066 archived development emissions was zero for both forests. This comparison checks model reproduction and includes training observations.

For length, join both tracker streams to current-span evidence and the matched reference lengths. Compare the held recording's option against `mine_length_calibrated_20261205/final_folds.json` and the prediction by tracker, recording, segment, track and frame against `final_predictions.csv` (moderate). All seven choices matched on the original archive with 1,544 labelled emissions. The maximum discrepancy over all 1,676 held-out emissions was 3.55×10⁻¹⁵ m. The all-development preset matched `mining_preset.json`: upper gap 0.08, step 0.6 m; `either` span, margin 0.3 m, step 0.8 m. The refitted rule matched the two deployment prediction tables across all 1,740 emissions to within 3.55×10⁻¹⁵ m. The exported bundle loaded in the release runtime.

To exercise preset replacement without the project archive, run `python training/test_length_presets.py`. It loads each of the 76 configurations through the public weights interface and compares a twelve-frame synthetic scan stream to the independent batch length rule. The stream exercises prediction-only frames, missing frames, time gaps, conflicting spans and the median baseline with upper-history growth disabled.
