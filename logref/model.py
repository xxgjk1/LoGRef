"""Stateful, one-stream inference with the frozen UR_0 heading and moderate length preset."""
from collections import deque
from hashlib import sha256
from pathlib import Path
import json

import joblib
import numpy as np

from .kernels import decide, direction, dynamics, local_points, observed_span, rot, scan_features

BOX_FIELDS = ('x', 'y', 'z', 'length', 'width', 'height', 'yaw')


class TrackHistory:
    def __init__(self, previous=None):
        self.boxes = deque(previous.boxes if previous else (), maxlen=20)
        self.votes = deque(previous.votes if previous else (), maxlen=19)
        self.lengths = deque(previous.lengths if previous else (), maxlen=20)


def length_update(scan, transform, idx, boxes, measured, history, option):
    b = boxes[idx]
    raw = b[3]
    if not measured:
        history.append((None, 0.))
        return raw
    pts = local_points(scan, b[:3], b[6], b[4], b[5], raw/2 + 2.5, transform)
    for j, other in enumerate(boxes):
        offset = b[:3] - other[:3]
        if idx == j or np.linalg.norm(offset) > raw/2 + other[3]/2 + 8:
            continue
        world_offset = np.einsum('ij,kj->ik', pts, rot(b[6])) + offset
        neighbor = np.einsum('ij,jk->ik', world_offset, rot(other[6]))
        pts = pts[~(abs(neighbor) < other[3:6]/2).all(axis=1)]
    span = observed_span(pts, raw)
    past_span = sorted(s for _, s in history)[-2] if len(history) >= 2 else 0.
    lengths = [v for v, _ in history if v is not None]
    history.append((raw, span))
    result = raw
    if len(lengths) >= 3:
        med = np.median(lengths)
        if med - raw >= max(.4, .05*med):
            result = min(med, raw*1.35)
    (gap, step), (channel, margin, span_step) = option
    if step and len(lengths) >= 2:
        high = np.quantile(lengths, .85)
        if high-result >= gap*high:
            result = max(result, min(high, result+step, raw*1.35))
    if channel == 'off':
        return result
    if channel == 'current':
        support = span
    elif channel == 'both':
        support = min(span, past_span)
    elif channel == 'either':
        support = max(span, past_span)
    else:
        raise ValueError(f'Unknown length span channel: {channel}')
    target = support - margin
    if target >= result + .25:
        result = max(result, min(target, result+span_step, raw*1.35))
    return result


class LoGRef:
    def __init__(self, weights=None):
        directory = Path(weights) if weights is not None else Path(__file__).resolve().parents[1]/'weights'
        self.preset = json.loads((directory/'preset.json').read_text())
        names = ('heading_UR_0.joblib', 'veto_UR_0.joblib')
        for name in names:
            if sha256((directory/name).read_bytes()).hexdigest() != self.preset['sha256'][name]:
                raise ValueError(f'Weight checksum mismatch: {name}')
        self.heading, self.veto = [joblib.load(directory/name) for name in names]
        self.reset()

    def reset(self):
        self.segment = self.last_frame = self.last_time = None
        self.history = {}

    def update_frame(self, segment, frame, time_s, points, world_from_lidar, tracks):
        """Consume one complete frame of one upstream stream; see INFERENCE.md for the schema."""
        if not isinstance(segment, str) or not segment:
            raise ValueError('segment must be a nonempty string')
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)) or not np.isfinite(time_s):
            raise ValueError('Expected an integer frame and finite timestamp in seconds')
        same = segment == self.segment
        if same and (frame <= self.last_frame or time_s <= self.last_time):
            raise ValueError('Frames and timestamps must increase within a segment')
        tf = np.asarray(world_from_lidar, dtype=float)
        if (tf.shape != (4,4) or not np.isfinite(tf).all() or
            not np.allclose(tf[3], [0,0,0,1], atol=1e-6, rtol=0) or
            not np.allclose(tf[:3,:3].T @ tf[:3,:3], np.eye(3), atol=1e-4, rtol=0) or
            abs(np.linalg.det(tf[:3,:3])-1) > 1e-4):
            raise ValueError('world_from_lidar must be a proper rigid 4x4 transform')
        scan = np.asarray(points)
        if scan.ndim != 2 or scan.shape[1] < 4 or scan.dtype.kind not in 'fiu':
            raise ValueError('points must be a numeric Nx4 or wider array: x, y, z, intensity')
        scan = scan[np.isfinite(scan[:, :3]).all(axis=1)]
        tracks = list(tracks)
        ids, boxes, scores = [], [], []
        for t in tracks:
            tid = t['track_id']
            if isinstance(tid, bool) or not isinstance(tid, (str, int, np.integer)) or not str(tid):
                raise ValueError('track_id must be a nonempty string or integer')
            ids.append(str(tid))
            b = np.array([t[k] for k in BOX_FIELDS], dtype=float)
            if not np.isfinite(b).all() or (b[3:6] <= 0).any():
                raise ValueError('Expected a finite world box with positive L/W/H')
            if not isinstance(t['measurement'], (bool, np.bool_)):
                raise ValueError('measurement must be a boolean')
            score = float(t['score'])
            if not np.isfinite(score):
                raise ValueError('score must be finite')
            boxes.append(b)
            scores.append(score)
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate track_id in frame')

        state = self.history if same else {}
        updates, rows = {}, []
        for i, (tid, b, t) in enumerate(zip(ids, boxes, tracks)):
            h = TrackHistory(state.get(tid))
            if h.boxes and (frame != h.boxes[-1][0]+1 or time_s-h.boxes[-1][1] > .75):
                h.lengths.clear()
            geometry, ends, eligible = scan_features(scan, tf, b, scores[i])
            dynamic, speed, forward = dynamics([(ts, box) for _,ts,box in h.boxes], time_s, b)
            motion = direction(h.boxes, frame, time_s)
            c, s, p = self.heading.predict([geometry+dynamic])[0]
            prob = self.veto.predict_proba(ends)[:,1]
            axis = self.preset['axis_scale'] * .5 * np.arctan2(s, c)
            delta = decide(h.votes, time_s, b[6], p, axis, speed, forward, self.preset['flip_threshold'],
                           motion, .5*(1+prob[0]-prob[1]), eligible)
            length = length_update(scan, tf, i, boxes, t['measurement'], h.lengths, self.preset['length_option'])
            h.boxes.append((frame, time_s, b))
            updates[tid] = h
            row = dict(zip(BOX_FIELDS, map(float, b)))
            row.update(track_id=int(t['track_id']) if isinstance(t['track_id'], np.integer) else t['track_id'],
                       score=scores[i], measurement=bool(t['measurement']), input_yaw=float(b[6]),
                       input_length=float(b[3]), yaw=float(b[6]+delta), heading_delta=float(delta),
                       length=float(length), length_changed=bool(length != b[3]))
            rows.append(row)
        state.update(updates)
        self.history = state
        self.segment, self.last_frame, self.last_time = segment, frame, time_s
        return rows
