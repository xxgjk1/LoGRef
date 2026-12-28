# LoGRef derived data

[Download the data supplement](LoGRef-data.zip) for URScenes mini endpoint geometry, calibration folds, stage comparisons, timing records and scripts. It also contains the AutoMine tables and protocol below. The same archive accompanies the submission. The original scans, images and third-party annotations remain with their respective providers.

## AutoMine Mine-00 | Section 4.10 and Supplement S5

[Coverage by scene and group](automine_coverage.csv) · [All methods](group_metrics.csv) · [Scene 03 control](registered_scene03.csv) · [Check Table S6](table_s6.py)

The URScenes mini study evaluates the cab and bed ends and length recovery. This separate AutoMine check evaluates **only heading against travel** with input length held fixed. Travel can point toward the bed during reversing. The scores cannot establish cab correctness, length accuracy, endpoint error or detector recall. The two trackers share sequences. Do not add the denominators across trackers.

After duplicate archives were removed, the ten scenes contained 132 sequences and 14,012 scans. Scenes 01 and 02 (20 sequences, 2,399 scans) had already been scored. Scenes 03 through 10 (112 sequences, 11,613 scans) were scored after freezing predictions. The pooled row includes both groups. The three group rows and their component scene rows overlap.

|New scenes 03–10|Annotated truck observations|Matched|Travel unavailable|Scored|Sequences scored|Sequence-local truck IDs|
|---|---:|---:|---:|---:|---:|---:|
|AB3DMOT|7,814|530 (6.78%)|45|485 (6.21%)|25|28|
|SimpleTrack|7,814|513 (6.57%)|45|468 (5.99%)|23|26|

Neither tracker had an eligible input episode on scenes 03–10. Each tracker had 14 initially opposed observations. LoGRef repaired 7 and introduced 14 disagreements on AB3DMOT, and repaired 8 and introduced 15 on SimpleTrack. Each output stream acquired one new run of at least three consecutive disagreements on previously aligned inputs in scene 03. It lasted five observations on AB3DMOT and three on SimpleTrack. These are disagreements with travel, with no inference about cab identity.

The largest reduction in the sample occurs before the motion filter. Both percentages use all annotated truck observations within each tracker and scene group. An observation is one annotated truck in one scan. A sequence-local ID counts once per sequence. No score was available for scenes 01, 04 or 05. Scene 05 had spatial matches but none with observable travel.

### Prediction and scoring protocol

1. Reset odometry, trackers and history per sequence. The replay used CenterPoint detections (MMDetection3D pillar checkpoint 191a3822, truck and construction vehicle head), the current sweep and up to nine earlier sweeps, and causal KISS-ICP poses. Tracker outputs were frozen before scoring. The three outputs are incoming heading (raw), the URScenes fold 0 velocity rule (speed) and the frozen fold 0 LoGRef heading branch including axis adjustment and end selection (full). The rule flips when speed exceeds 0.5 m/s and the velocity component along the incoming heading is below −0.65 times speed. Here full refers only to the heading branch.
2. Match tracker boxes to truck annotations one to one within each scan by Hungarian assignment on 3D center distance. Accept distances at most 3 m. For length, width and height individually, the larger value divided by the smaller must be below 2. Sort horizontal annotation dimensions into length and width. Heading never enters the cost. All three outputs share the same matches.
3. Build a reference from ego-motion compensated annotation centers for a continuous truck ID. A missing scan or a gap above 0.75 s breaks the sequence. Use the first and last centers within ±0.5 s, requiring at least 0.5 s of support, horizontal displacement of at least 1 m, displacement divided by duration of at least 1 m/s and displacement of at least 80% of total horizontal path length. Only scoring sees future centers. The reference uses no annotation yaw. Exclude pairs without a valid travel direction after spatial matching.
4. Compute absolute wrapped angle to travel. A reversal exceeds 90 degrees. A repair brings it to at most 90 degrees. A harm crosses in the opposite direction. Net equals repairs minus harms. Episodes require at least three consecutive scored frames on the same sequence, track and annotation ID with input deviation above 90 degrees and adjacent gaps at most 0.75 s. Recovery requires agreement on every frame. Zero eligible episodes means that the recovery rate is undefined. All eligible input episodes came from one truck in scene 02.
5. The comparison specified before scoring on scene 03 retains the axis and applies only the end decision (flip_only). The earlier flip-only comparison in Fig. S5 is retrospective.

### File conventions

Run **python3 table_s6.py** in this folder to print the six rows of Table S6 and check the aggregate counts using the Python standard library. The script reads archived aggregates only. It does not perform inference, rematch boxes or reconstruct individual trajectories.

* group_metrics.csv contains the archived group and scene totals. matched_all is the count before the motion filter. scored is matched_all minus unobservable. emitted counts all output boxes. raw_bad and raw_correct partition the scored pairs. episodes and complete count eligible runs and runs restored in full. persistent_harms counts runs of at least three newly reversed frames. Blank mean errors indicate no scored pairs.
* registered_scene03.csv uses matched for the final scored denominator and fix and harm for repairs and harms. It reports the additional flip_only control. Blank rates have a zero denominator.
* automine_coverage.csv displays both percentages and the number of sequences and sequence-local truck IDs contributing scores. It has one row per tracker and group or scene.

## File identity

SHA256 of LoGRef-data.zip, identical to LoGRef_Derived_Data.zip from the submission

    d0f1db6b68c7b6c9fe363fac671fc4fda3485a6c51c14b66b5971650c3313c43
