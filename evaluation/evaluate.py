"""Evaluate LoGRef's released, fixed-pair replay using local derived measurements."""

import argparse
import csv
import difflib
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from statistics import mean
from typing import Optional

HERE = Path(__file__).resolve().parent
PUBLIC = ("AB3DMOT", "SimpleTrack")
TRACKERS = PUBLIC + ("RobMOT",)
LENGTH_RULES = ("Incoming", "Median", "Upper quantile", "LoGRef", "Fleet or tree")


@dataclass(frozen=True)
class Geometry:
    dx: float
    dy: float
    dz: float
    ref_length: float
    ref_width: float
    ref_height: float
    width: float
    height: float
    lengths: tuple


@dataclass(frozen=True)
class Pair:
    recording: str
    segment: str
    track: int
    truck: int
    frame: int
    elapsed_us: int
    incoming: float
    corrected: float
    velocity: float
    geometry: Optional[Geometry]


def read_pairs(directory):
    streams = defaultdict(list)
    seen_tracks = set()
    seen_trucks = set()
    for filename, public in (("public_pairs.csv", True), ("robmot_pairs.csv", False)):
        with (directory / filename).open(encoding="utf-8", newline="") as handle:
            for line, row in enumerate(csv.DictReader(handle), start=2):
                try:
                    tracker = row["tracker"]
                    allowed = PUBLIC if public else ("RobMOT",)
                    if tracker not in allowed or row["velocity_flip"] not in ("0", "1"):
                        raise ValueError("unexpected tracker or velocity decision")
                    recording, segment = row["recording"], row["segment"]
                    track, truck, frame, elapsed = (int(row[k]) for k in
                                                    ("track", "truck", "frame", "elapsed_us"))
                    if not recording or not segment or min(frame, elapsed) < 0:
                        raise ValueError("invalid replay key")
                    base = (tracker, recording, segment, frame)
                    if base + (track,) in seen_tracks or base + (truck,) in seen_trucks:
                        raise ValueError("assignment is not one-to-one")
                    seen_tracks.add(base + (track,))
                    seen_trucks.add(base + (truck,))

                    geometry = None
                    if public:
                        incoming, corrected = float(row["input_yaw_deg"]), float(row["logref_yaw_deg"])
                        offset = tuple(float(row[k]) for k in ("dx", "dy", "dz"))
                        dims = tuple(float(row[k]) for k in ("ref_length", "ref_width", "ref_height",
                                                             "input_width", "input_height"))
                        lengths = tuple(float(row[k + "_length"]) for k in
                                        ("input", "median", "quantile", "logref", "fleet_or_tree"))
                        if not all(math.isfinite(x) for x in offset) or not all(
                                math.isfinite(x) and x > 0 for x in dims + lengths):
                            raise ValueError("invalid box geometry")
                        geometry = Geometry(*offset, *dims, lengths)
                    else:
                        incoming, corrected = float(row["input_error_deg"]), float(row["logref_error_deg"])
                    if not all(-180 <= x <= 180 for x in (incoming, corrected)):
                        raise ValueError("invalid angular residual")
                    velocity = abs(incoming) if row["velocity_flip"] == "0" else 180 - abs(incoming)
                    streams[tracker].append(Pair(recording, segment, track, truck, frame, elapsed,
                                                 incoming, corrected, velocity, geometry))
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError(f"{filename}:{line}: {exc}") from exc
    if set(streams) != set(TRACKERS):
        raise ValueError("incomplete tracker coverage")
    return streams


def episodes(pairs):
    def identity(p):
        return p.recording, p.segment, p.track, p.truck

    ordered = sorted(pairs, key=lambda p: (identity(p), p.frame))
    for _, rows in groupby(ordered, identity):
        run = []
        for p in rows:
            reversed_input = abs(p.incoming) > 90
            if run and (not reversed_input or p.frame != run[-1].frame + 1
                        or not 0 < p.elapsed_us - run[-1].elapsed_us <= 750000):
                if len(run) >= 3:
                    yield run
                run = []
            if reversed_input:
                run.append(p)
        if len(run) >= 3:
            yield run


def clip_edge(vertices, axis, bound, direction):
    """Keep vertices on the inside of one edge of the reference rectangle."""
    result = []
    if not vertices:
        return result
    previous = vertices[-1]
    for current in vertices:
        a = direction * (previous[axis] - bound)
        b = direction * (current[axis] - bound)
        if (a < 0) != (b < 0):
            fraction = a / (a - b)
            result.append(tuple(p + fraction * (q - p) for p, q in zip(previous, current)))
        if b >= 0:
            result.append(current)
        previous = current
    return result


def box_iou(g, length, yaw):
    """Volume IoU in a coordinate system centered and aligned with the reference."""
    angle = math.radians(yaw)
    c, s = math.cos(angle), math.sin(angle)
    vertices = []
    for i, j in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        x, y = i * length / 2, j * g.width / 2
        vertices.append((g.dx + c*x - s*y, g.dy + s*x + c*y))
    for axis, span in enumerate((g.ref_length, g.ref_width)):
        vertices = clip_edge(vertices, axis, -span/2, 1)
        vertices = clip_edge(vertices, axis, span/2, -1)
    if len(vertices) < 3:
        return 0.0
    area = abs(sum(x0*y1 - x1*y0 for (x0, y0), (x1, y1) in
                   zip(vertices, vertices[1:] + vertices[:1]))) / 2
    bottom = max(-g.ref_height/2, g.dz - g.height/2)
    top = min(g.ref_height/2, g.dz + g.height/2)
    intersection = area * max(0.0, top - bottom)
    union = length*g.width*g.height + g.ref_length*g.ref_width*g.ref_height - intersection
    return intersection / union


def heading_table(streams):
    lines = ["Heading recovery",
             "Tracker\tEstimate\tEpisodes\tMAE_deg\tRepairs\tHarms\tHarm_%\tNet"]
    intervals = {}
    for tracker in TRACKERS:
        pairs = streams[tracker]
        runs = list(episodes(pairs))
        intervals[tracker] = {(r[0].recording, r[0].segment, r[0].truck, r[0].frame, r[-1].frame)
                              for r in runs}
        wrong = sum(abs(p.incoming) > 90 for p in pairs)
        correct = len(pairs) - wrong
        for name, field in (("Incoming", "incoming"), ("Calibrated velocity", "velocity"),
                            ("LoGRef", "corrected")):
            errors = [abs(getattr(p, field)) for p in pairs]
            complete = sum(all(abs(getattr(p, field)) <= 90 for p in run) for run in runs)
            repairs = sum(abs(p.incoming) > 90 and e <= 90 for p, e in zip(pairs, errors))
            harms = sum(abs(p.incoming) <= 90 and e > 90 for p, e in zip(pairs, errors))
            lines.append(f"{tracker}\t{name}\t{complete}/{len(runs)}\t{mean(errors):.2f}\t"
                         f"{repairs}/{wrong}\t{harms}/{correct}\t{100*harms/correct:.1f}\t{repairs-harms}")
    if intervals[PUBLIC[0]] != intervals[PUBLIC[1]]:
        raise ValueError("the public trackers do not share the same truck intervals")
    return lines


def geometry_table(streams):
    lines = ["Fixed-pair geometry",
             "Tracker\tArm\tPairs\tYaw_MAE_deg\tCab_%\tLength_MAE_m\tMean_3D_IoU\tCenter_error_m"]
    arms = (("Incoming", "incoming", 0), ("Heading only", "corrected", 0),
            ("Length only", "incoming", 3), ("Joint", "corrected", 3))
    for tracker in PUBLIC:
        pairs = streams[tracker]
        center = mean(math.hypot(p.geometry.dx, p.geometry.dy, p.geometry.dz) for p in pairs)
        for name, field, index in arms:
            residuals, lengths, overlaps = [], [], []
            for p in pairs:
                g, yaw = p.geometry, getattr(p, field)
                length = g.lengths[index]
                residuals.append(abs(yaw))
                lengths.append(abs(length - g.ref_length))
                overlaps.append(box_iou(g, length, yaw))
            cab = 100 * sum(e <= 90 for e in residuals) / len(pairs)
            lines.append(f"{tracker}\t{name}\t{len(pairs)}\t{mean(residuals):.2f}\t{cab:.2f}\t"
                         f"{mean(lengths):.3f}\t{mean(overlaps):.4f}\t{center:.3f}")
    return lines


def length_table(streams):
    lines = ["Length and tolerance crossings",
             "Tracker\tRule\tMAE_m\tShort_repaired / initially_short\tHarmed / initially_in_tolerance"]
    for tracker in PUBLIC:
        boxes = [p.geometry for p in streams[tracker]]
        short = [g for g in boxes if g.lengths[0] < .9*g.ref_length]
        normal = [g for g in boxes if abs(g.lengths[0]-g.ref_length) <= .1*g.ref_length]
        for i, name in enumerate(LENGTH_RULES):
            mae = mean(abs(g.lengths[i]-g.ref_length) for g in boxes)
            repairs = sum(abs(g.lengths[i]-g.ref_length) <= .1*g.ref_length for g in short)
            harms = sum(abs(g.lengths[i]-g.ref_length) > .1*g.ref_length for g in normal)
            lines.append(f"{tracker}\t{name}\t{mae:.3f}\t{repairs}/{len(short)}\t{harms}/{len(normal)}")
    return lines


def bootstrap_table(streams):
    import numpy as np

    lines = ["Paired recording bootstrap", "Tracker\tRule\tGain_over_median_m\tLower95_m\tUpper95_m"]
    for tracker in PUBLIC:
        groups = defaultdict(list)
        for p in streams[tracker]:
            groups[p.recording].append(p.geometry)
        ordered = [groups[k] for k in sorted(groups)]
        n = len(ordered)
        draws = np.random.default_rng(6205).integers(n, size=(20000, n))
        counts = np.array([len(g) for g in ordered])
        for i in (2, 3, 4):
            gains = np.array([sum(abs(g.lengths[1]-g.ref_length) - abs(g.lengths[i]-g.ref_length)
                                  for g in group) for group in ordered])
            sampled = gains[draws].sum(axis=1) / counts[draws].sum(axis=1)
            low, high = np.quantile(sampled, [.025, .975])
            lines.append(f"{tracker}\t{LENGTH_RULES[i]}\t{gains.sum()/counts.sum():.3f}\t"
                         f"{low:.3f}\t{high:.3f}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE/"data")
    parser.add_argument("--check", action="store_true", help="compare tables with the paper at print precision")
    parser.add_argument("--intervals", action="store_true", help="also reproduce bootstrap CIs (requires NumPy)")
    args = parser.parse_args()
    streams = read_pairs(args.data_dir)
    tables = [heading_table(streams), geometry_table(streams), length_table(streams)]
    if args.intervals:
        try:
            tables.append(bootstrap_table(streams))
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            parser.error("--intervals requires NumPy; omit this option to run the primary tables")
    report = "\n\n".join("\n".join(rows) for rows in tables)
    print(report)
    if args.check:
        reference = (HERE/"paper_tables.tsv").read_text(encoding="utf-8").strip().split("\n\n")
        expected = "\n\n".join(reference if args.intervals else reference[:-1])
        if expected != report:
            diff = difflib.unified_diff(expected.splitlines(), report.splitlines(),
                                        fromfile="paper", tofile="computed", lineterm="")
            print("\n".join(diff), file=sys.stderr)
            return 1
        print("All requested tables match the published precision.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
