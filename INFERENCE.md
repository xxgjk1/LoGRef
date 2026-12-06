# LoGRef inference

LoGRef consumes one LiDAR scan and all world-coordinate truck boxes emitted by one tracker at that timestamp. It returns a corrected heading and length for each input box in input order. Use one model instance or CLI invocation per upstream tracker. The runtime reads only the supplied observations, pose and local weights.

## Run

From the LoGRef release directory, use Python 3.10 and install the runtime dependencies.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m logref --input frames.jsonl --output predictions.jsonl
```

For a self-contained interface check, run `python examples/make_demo.py demo`, then `python -m logref --input demo/frames.jsonl --output demo/predictions.jsonl`. This example generates four artificial frames.

Keep the sibling directories `logref/` and `weights/` together. To use a different location for the release weights, pass `--weights DIR` or `LoGRef(weights=DIR)`. The loader checks each estimator against the SHA-256 digest in the preset. Use trusted weights because joblib uses pickle serialization.

## Frame and box contract

| Field | Meaning |
|---|---|
| `segment` | Nonempty sequence identifier. A segment transition starts a fresh history for all tracks. |
| `frame`, `time_s` | Integer frame index and timestamp in seconds. Both increase within a segment. Preserve real gaps and send empty frames as `tracks: []`. |
| `points` | In Python, a numeric array with rows `[x, y, z, intensity, ...]`. XYZ are metres in the current LiDAR frame. In JSONL this field is a path relative to the manifest. Supported formats are numeric `.npy` and headerless little-endian float32 `.bin`. For `.bin` give the row width as `point_columns`, e.g. 5 for URScenes. Extra columns are ignored. Nonfinite XYZ are filtered and the local intensity feature uses finite returns. |
| `world_from_lidar` | A synchronized rigid 4×4 matrix, provided as four rows. For column vectors, `p_world = R @ p_lidar + t`. The world frame is right-handed and z-up. |
| `tracks` | All emitted boxes from the same tracker in the current frame, including extrapolated and unmatched tracks. Each has a stable `track_id` (string or integer), unique in the frame. |
| `x, y, z` | World coordinates of the **geometric center**, in metres. |
| `length, width, height` | Full box extents in metres. The local positive longitudinal axis points to the incoming hypothesized front. |
| `yaw` | Incoming world heading, radians counterclockwise from +x around +z. |
| `score` | The finite confidence attached to this upstream emission. Supply the original value on its original scale. |
| `measurement` | JSON boolean. True for an observed/detection-updated box, false for a prediction-only box. |

The following line illustrates the schema. Supply the real synchronized scan, pose and tracker output for each frame.

```json
{"segment":"run_A","frame":0,"time_s":0.0,"points":"scans/0000.bin","point_columns":5,"world_from_lidar":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],"tracks":[{"track_id":"7","x":20.1,"y":3.2,"z":1.4,"length":9.6,"width":4.5,"height":4.1,"yaw":0.2,"score":0.84,"measurement":true}]}
```

## Python

```python
from logref import LoGRef

refiner = LoGRef()
for f in stream:
    boxes = refiner.update_frame(
        segment=f["segment"], frame=f["frame"], time_s=f["time_s"],
        points=f["lidar_array"], world_from_lidar=f["world_from_lidar"],
        tracks=f["tracks"],
    )
```

`update_frame` returns a list of dictionaries. The CLI writes one JSON object per frame with `segment`, `frame`, `time_s` and that same list under `tracks`. Each box carries its ID, score, measurement flag, center, width, height, corrected `yaw` and `length`, original `input_yaw` and `input_length`, and diagnostics `heading_delta` (radians) and `length_changed` (boolean). The output yaw is exactly `input_yaw + heading_delta` and can extend outside ±π. For another independent stream call `reset()` or construct a new instance. Feed **native tracker outputs** at subsequent steps.

## Frozen policies and state

* The UR_0 heading regressor has 72 extra trees and the local end-shape veto classifier has 64. Current point geometry and earlier native boxes provide the axis and flip features. Past local votes are read against the current input end. Reliable prior motion can resolve the end, and eligible current cab evidence can veto a flip. The heading path processes both observed and extrapolated boxes. Its dynamics use up to 20 earlier emissions of the same ID in the segment, its vote window uses up to 19 earlier emissions within 3 s, and its motion check requires a contiguous history.
* The moderate length preset was selected on the seven development recordings. It uses up to 20 earlier emissions, with raw measured lengths contributing to history. Missing frame indices or a gap over 0.75 s clear length history. All current **native** neighboring boxes, including extrapolated boxes, mask their interior returns from the target’s length evidence. The current span and the second-largest earlier span provide the two sources of point support. Measurement-gated updates are capped at 1.35 times incoming length. Prediction-only emissions pass through their incoming length.
* The shipped preset fixes UR_0 for every stream and uses the refitted moderate parameters. The manuscript’s recording-held-out replay selects different heading models and length parameters by recording. Use the matching reference for numerical comparison.

## Release verification

Both public upstreams were replayed from original URScenes mini validation LiDAR scans and synchronized poses, 600 frames per tracker. The streaming package received native boxes, confidence and measurement flags only. The heading reference was a separate replay of the original batch implementation at fixed UR_0 using its saved feature tables. Original saved heading deltas were also compared directly wherever their recorded fold was UR_0. All lengths were compared directly to the original per-tracker `*_preset.csv` deployment predictions.

| Upstream | Emissions | Prediction-only | Length changes | Max absolute heading difference, fixed UR_0 (rad) | Max absolute length difference (m) | Saved UR_0 rows checked |
|---|---:|---:|---:|---:|---:|---:|
| AB3DMOT | 887 | 72 | 297 | 4.45e−16 | 0 | 24 |
| SimpleTrack | 853 | 61 | 273 | 1.12e−15 | 1.78e−15 | 18 |

Across the 42 rows with archived UR_0 deltas, the maximum direct difference was 2.23e−16 rad. The weight preset records the source hashes for the original heading and shape model bundles. No model was retrained for this export.

The CLI was also run from a standalone copy containing only the runtime and weights. Across 12 real frames (31 outputs), alternating binary and NumPy scans gave the same output as the Python API. Replaying the first six frames alone gave exactly the same six-frame prefix.
