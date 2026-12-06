"""Build heading and length calibration CSVs from annotated native frame streams."""
import argparse
from collections import defaultdict, deque
import csv
import json
from pathlib import Path
import sys

import numpy as np

from common import GEOMETRY, HISTORY, KEY, SHAPE, output_dir

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from logref.__main__ import load_scan
from logref.kernels import dynamics, local_points, observed_span, rot, scan_features, wrap
from logref.model import BOX_FIELDS


def point_span(scan, tf, i, boxes):
    b = boxes[i]
    pts = local_points(scan, b[:3], b[6], b[4], b[5], b[3] / 2 + 2.5, tf)
    for j, other in enumerate(boxes):
        offset = b[:3] - other[:3]
        if j == i or np.linalg.norm(offset) > b[3] / 2 + other[3] / 2 + 8:
            continue
        world = np.einsum('ij,kj->ik', pts, rot(b[6])) + offset
        relative = np.einsum('ij,jk->ik', world, rot(other[6]))
        pts = pts[~(abs(relative) < other[3:6] / 2).all(axis=1)]
    return observed_span(pts, b[3])


def prepare(source, dest):
    emitted = 0
    last = {}
    partitions = {}
    histories = defaultdict(lambda: deque(maxlen=20))
    with output_dir(dest) as out, source.open(encoding='utf-8') as frames, (
            out / 'heading.csv').open('w', newline='', encoding='utf-8') as head, (
            out / 'length.csv').open('w', newline='', encoding='utf-8') as length:
        hw, lw = csv.writer(head), csv.writer(length)
        hw.writerow(KEY + ['time', 'partition', 'vehicle', 'angle', 'yaw', 'speed', 'forward',
                           'eligible', *GEOMETRY, *HISTORY, *SHAPE])
        lw.writerow(KEY + ['time', 'raw', 'measurement', 'span', 'ref'])
        for number, line in enumerate(frames, 1):
            try:
                row = json.loads(line)
                group = tuple(row[k] for k in ('tracker', 'record', 'segment'))
                frame, ts = row['frame'], float(row['time_s'])
                if (not all(isinstance(k, str) and k for k in group) or type(frame) is not int
                        or not np.isfinite(ts) or row['partition'] not in ('fit', 'cal', 'holdout')):
                    raise ValueError('Invalid stream identifiers, frame, timestamp or partition')
                if partitions.setdefault(row['record'], row['partition']) != row['partition']:
                    raise ValueError('A recording must stay in one partition across all trackers')
                if group in last and (frame <= last[group][0] or ts <= last[group][1]):
                    raise ValueError('Frames must increase within a stream')
                last[group] = frame, ts
                tf = np.asarray(row['world_from_lidar'], dtype=float)
                if (tf.shape != (4, 4) or not np.isfinite(tf).all() or
                    not np.allclose(tf[3], [0, 0, 0, 1], atol=1e-6) or
                    not np.allclose(tf[:3, :3].T @ tf[:3, :3], np.eye(3), atol=1e-4) or
                    abs(np.linalg.det(tf[:3, :3]) - 1) > 1e-4):
                    raise ValueError('Invalid rigid transform')
                scan = load_scan(row, source.parent)
                if scan.ndim != 2 or scan.shape[1] < 4 or scan.dtype.kind not in 'fiu':
                    raise ValueError('Expected a numeric Nx4 or wider scan')
                scan = scan[np.isfinite(scan[:, :3]).all(axis=1)]
                tracks = row['tracks']
                ids = [t['track_id'] for t in tracks]
                if (any(type(k) not in (str, int) or str(k) == '' for k in ids)
                        or len(set(map(str, ids))) != len(tracks)):
                    raise ValueError('Invalid or duplicate track ID')
                boxes = [np.array([t[k] for k in BOX_FIELDS], dtype=float) for t in tracks]
                for i, (b, t) in enumerate(zip(boxes, tracks)):
                    measured = t['measurement']
                    score = float(t['score'])
                    if (not np.isfinite(b).all() or (b[3:6] <= 0).any() or
                            type(measured) is not bool or not np.isfinite(score)):
                        raise ValueError('Invalid upstream box, score or measurement flag')
                    key = (*group, str(ids[i]))
                    past = histories[key]
                    geom, shape, eligible = scan_features(scan, tf, b, score)
                    dynamic, speed, forward = dynamics(past, ts, b)
                    past.append((ts, b))
                    label = t.get('gt_yaw')
                    angle = None if label is None else float(wrap(float(label) - b[6]))
                    ref, vehicle = t.get('gt_length'), t.get('vehicle')
                    if angle is not None and (not np.isfinite(angle) or vehicle in (None, '')):
                        raise ValueError('A finite matched heading needs a vehicle ID')
                    if ref is not None and (not np.isfinite(float(ref)) or float(ref) <= 0):
                        raise ValueError('Invalid ground-truth length')
                    hw.writerow([*key, frame, ts, row['partition'], vehicle, angle, b[6], speed,
                                 forward, eligible, *geom, *dynamic, *shape[0]])
                    if row['partition'] != 'holdout':
                        span = point_span(scan, tf, i, boxes) if measured else 0.
                        lw.writerow([*key, frame, ts, b[3], measured, span, ref])
                    emitted += 1
            except (ValueError, KeyError, OSError, TypeError) as exc:
                raise ValueError(f'Manifest line {number}: {exc}') from exc
        if emitted == 0:
            raise ValueError('Input contains no tracker emissions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    prepare(args.manifest, args.out)
