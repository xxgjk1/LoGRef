# LoGRef

**Longitudinal Geometry Refinement** updates the heading and length of a tracked mine truck from a partial LiDAR scan and earlier observations of the same vehicle. It takes boxes from an upstream tracker. It preserves their centers, widths, heights and track IDs.

A historical flip vote refers to one end of the box that produced it. When the tracker exchanges its end labels, LoGRef changes the sign of the vote before pooling it with newer evidence. A supported span of returns along the body axis keeps the same length under this exchange. Together with earlier measured lengths, it can justify a bounded extension even when the cab is indistinct.

Paper: *LoGRef: Longitudinal Box Refinement for Partially Visible Mine Trucks*, Yangyue Feng and Fuyang Ke.

[English manuscript](paper/LoGRef-en.pdf) · [Chinese manuscript](paper/LoGRef-zh.pdf) · [LaTeX source and figure assets](paper/LoGRef-LaTeX.zip)

## What the two replays measure

On URScenes mini, LoGRef reduced mean horizontal distance to the corresponding cab and bed ends by 65.2% on AB3DMOT and 65.6% on SimpleTrack. Both trackers use the same recordings. The evaluated class is Wide_body_vehicle (annotation vehicle.construction, detector construction_vehicle). The separately listed Mine_truck category is excluded. For initially short boxes, extending the box along the refined axis saved another 20 cm per end on average. [Paired data and scripts](evaluation/derived/LoGRef-data.zip) cover endpoint geometry, upstream stages, calibration by fold, tracking metrics and processing time. Adding return spans to box history recovered 51 and 42 additional short boxes with three additional tolerance violations per tracker, under the same calibration budget.

On AutoMine Mine-00, we held length fixed and checked **heading against travel**. In the eight newly scored scenes, 530 and 513 of 7,814 truck observations matched, with usable travel directions for 485 and 468. No eligible persistent input reversal occurred in this subset. The heading branch introduced seven net additional disagreements with travel on each tracker. Previously aligned inputs acquired one new run of disagreement per tracker in scene 03, lasting five and three observations, respectively. [Protocol, coverage and Table S6](evaluation/derived/) distinguish these scenes from the two previously scored ones.

## Run a short sequence

From the repository root, using Python 3.10:

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/make_demo.py /tmp/logref-demo
python -m logref --input /tmp/logref-demo/frames.jsonl --output /tmp/logref-demo/corrected.jsonl
```

The synthetic example has four frames. The last input box is 6 m long, following three 8 m measurements. The bundled preset extends it to 8 m. For a real sequence, provide points in sensor coordinates, the world-from-LiDAR pose and all tracker outputs for each frame. The Python interface accepts frames as they arrive. See [inference and coordinate conventions](INFERENCE.md).

## Reproduce the reported comparisons

```sh
python evaluation/evaluate.py --check --intervals
```

The evaluation uses paired, recording-held-out outputs. It scores whole reversal episodes, counts incorrect changes to initially correct inputs, evaluates length error and reproduces the four heading/length comparisons. The two public trackers share the same 23 persistent reversal episodes. A complete recovery requires the correct cab end in every frame. See the [evaluation notes](evaluation/README.md).

The inference weights combine a frozen mine heading model with the length preset fitted on the full development replay. Use the held-out predictions for the paper's results. Replaying the deployment preset on its development data answers a different question. For fitting and calibration on your own observations see [training](training/README.md).

Original sensor recordings and third-party trackers are distributed by their respective providers. The included example is synthetic; the evaluation inputs are derived numerical observations. The reported mine results concern URScenes mini. Verify the endpoint scorer and length limits for a new fleet.

[中文说明](README.zh-CN.md)
