# Reproduce the LoGRef replay tables

This directory reproduces the paper’s heading-recovery, fixed-pair geometry and length-tolerance tables from held-recording outputs on URScenes mini. The two CSVs contain one row per scored tracker-to-annotation pair. The evaluator identifies reversal episodes from the input sequence and computes 3D intersection and union from relative box geometry. The distributed data contain neither episode labels nor IoU scores.

The [data supplement](derived/) provides geometry, timing and AutoMine coverage. The commands below evaluate URScenes mini. For AutoMine Table S6, run `python3 derived/table_s6.py` from this directory. This checks the archived aggregates against their per-scene counts. The AutoMine run kept lengths fixed and used travel direction inferred from annotated centers. The joint geometry claims use URScenes mini.

## Run

From this directory, run with Python 3.9 or later. The primary evaluation uses the standard library and runs offline.

```sh
python3 evaluate.py --check
python3 -B test_evaluation.py
```

The first command prints tab-separated tables and checks every displayed cell against the paper values in `paper_tables.tsv`. A mismatch produces a diff and a nonzero exit status. Without `--check`, the evaluator computes the tables without reading that reference file. The second command checks analytic box intersections, episode boundaries and the per-recording populations.

To include the length table’s six paired 95% confidence intervals, use a Python environment with NumPy installed and run the following command.

```sh
python3 evaluate.py --intervals --check
```

## Checkpoints

| Held-out result | AB3DMOT | SimpleTrack |
|---|---:|---:|
| Complete episodes, LoGRef / calibrated velocity | 18/23 vs 1/23 | 18/23 vs 1/23 |
| Mean 3D IoU, incoming / heading only / length only / joint | 0.5400 / 0.5936 / 0.5470 / 0.6060 | 0.5433 / 0.5991 / 0.5504 / 0.6115 |
| Length MAE in m, same four arms | 1.073 / 1.073 / 0.781 / 0.781 | 1.057 / 1.057 / 0.763 / 0.763 |
| Initially in-tolerance boxes pushed outside, LoGRef / fleet-or-tree | 4/450 vs 34/450 | 3/451 vs 34/451 |

The heading table also includes RobMOT. LoGRef recovers 13/16 complete episodes on its 544 fixed pairs, compared with 1/16 for the velocity control.

During release verification, every reconstructed interval and its velocity and LoGRef recovery decisions agreed with the original episode ledger on all three trackers. A separate calculation in the original world coordinates checked all 6,176 individual IoUs across the four arms. The largest absolute difference from this evaluator was below 0.00000000003.

## Reading the length comparison

URScenes mini distinguishes Wide_body_vehicle from Mine_truck. This study evaluates the former, labelled vehicle.construction in the converted data. The fleet median or tree comparator selected its settings on inner splits of RobMOT training recordings. LoGRef selected its length update on the six other validation recordings of the public trackers. Both excluded the held recording. To assess the contribution of point spans use the matched ablation in Table 5 with the same history grid, recordings and harm budget. The data supplement includes the original selected settings and counts.

## Scoring protocol

- **Fixed pairs.** AB3DMOT and SimpleTrack used the same archived detection inputs and retained their own associations. The original replay paired outputs with annotations by Hungarian assignment with a 3 m center gate and a size ratio below two in each dimension. Each scored output keeps its original annotated truck in every arm. This is a conditional box and cab evaluation on matched observations. Official tracking benchmarks, re-assignment at IoU gates, false positives, misses and identity switches require a separate evaluation of the full streams. In particular, the two replay scenes with zero in-range annotations contribute no fixed pairs. Their incoming-length fallback belongs to the full-stream tracking evaluation.
- **Held recordings.** The CSVs contain out-of-fold predictions. The evaluated recording was excluded from fitting and calibration. Length-rule selection used the other six recordings. The velocity control used calibration recordings assigned to the same heading fold. These recordings had been inspected during development. This evaluation scores the archived decisions directly, without refitting on the seven recordings.
- **Cab and episodes.** An absolute wrapped heading error of at most 90° counts as correct. Form maximal runs of at least three reversed inputs for the same recording, segment, native tracker identity and annotated truck. Adjacent replay frame indices must differ by one and timestamps by at most 750,000 microseconds. Complete recovery requires the method to identify the correct end in every frame. The evaluator checks the two public trackers’ truck identities and frame intervals for equality across all 23 shared episodes. Frame-level repairs, harms and MAE use all matched observations, including those outside episodes. The velocity control keeps the input or reverses it by 180° according to its frozen per-frame decision.
- **Box geometry.** Heading-only substitutes the LoGRef yaw. Length-only substitutes the bounded history-and-span length. Joint uses both. All four arms share the predicted center, width, height and reference box. For each pair, the evaluator clips the predicted yawed rectangle against the reference footprint and multiplies the intersection area by the vertical overlap. It then averages individual 3D IoUs over observations. Mean center error is Euclidean in three dimensions. An exact half turn changes the reported front while preserving overlap.
- **Length tolerance.** A repair starts below 90% of reference length and ends within the inclusive ±10% band. A harm starts inside the band and ends outside. Length MAE includes initially short, in-tolerance and long pairs. The fleet-or-tree comparator uses its own held-recording predictions. For confidence intervals, each of 20,000 draws samples seven recordings with replacement in sorted recording order (NumPy seed 6205). Each replicate divides the sum of paired error reductions over selected observations by their count. The interval uses the 2.5th and 97.5th percentiles.

## Derived data

`data/public_pairs.csv` contains 778 AB3DMOT and 766 SimpleTrack pairs. For each tracker, the export joined the fixed heading and calibrated-velocity replay to the held-recording length predictions on replay segment, native track, frame and annotated truck. Reference geometry came from the matched annotation. `data/robmot_pairs.csv` contains the 544 heading-only pairs used for the third stream. Each recording constitutes one evaluation fold. Counts below give the number of observations, not the number of independent trials.

| Held recording | AB3DMOT | SimpleTrack | RobMOT |
|---|---:|---:|---:|
| BSH_21_2025_01_24 | 43 | 39 | 4 |
| NLT_20_2025_01_04 | 68 | 68 | 58 |
| NLT_20_2025_01_05 | 337 | 334 | 278 |
| NLT_75_2024_10_18 | 71 | 69 | 32 |
| NLT_75_2024_10_19 | 117 | 115 | 92 |
| NLT_83_2024_10_18 | 63 | 63 | 31 |
| NLT_83_2024_10_19 | 79 | 78 | 49 |

| Columns | Interpretation |
|---|---|
| `tracker, recording, segment, track, truck` | Tracker and fold identifiers, replay segment, native track ID and shared anonymous annotation ID. Track IDs are scoped to tracker and segment. |
| `frame, elapsed_us` | Zero-based replay frame and microseconds relative to the earliest archived public output in the segment. Time differences define episode continuity. |
| `velocity_flip` | Held-recording velocity decision, 0 for keep or 1 for a half turn. |
| `input_yaw_deg, logref_yaw_deg` | Signed yaw differences, predicted minus reference, wrapped to ±180°. RobMOT instead supplies the two absolute errors as `input_error_deg, logref_error_deg`. |
| `dx, dy, dz` | Predicted center minus reference center in meters. The horizontal axes are rotated so that the reference box has zero yaw. The vertical axis points up. |
| `ref_length, ref_width, ref_height, input_width, input_height` | Full box dimensions in meters. |
| `input_length, median_length, quantile_length, logref_length, fleet_or_tree_length` | Incoming length and the four held-recording estimates in meters, on the same pair. |

Numeric measurements are stored to at most ten decimal places. Paired outputs, relative offsets and dimensions are sufficient to reproduce the tables. No sensor recordings, global poses, model weights, tracker implementations or third-party source code are required by this evaluator.
