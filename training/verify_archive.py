"""Optional reproduction against trusted project output tables, without scans or legacy code."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd

from calibrate_length import calibrate, corrected, histories
from common import GEOMETRY, HISTORY, KEY, SHAPE
from export_weights import export
from train_heading import train


def check(outputs, tmp):
    pose = outputs / 'joint_pose_20261129'
    local = outputs / 'local_polarity_20261129'
    lengths = outputs / 'mine_length_calibrated_20261205'
    archive = json.loads((pose / 'calibration.json').read_text())
    spec = next(row for row in archive if row['tag'] == 'UR_0')
    keys = ['split', 'segment', 'track', 'frame']
    obs = pd.read_pickle(pose / 'ur_train.pkl')
    shape_rows = pd.read_pickle(local / 'local_ur_train.pkl')
    d = obs.merge(shape_rows, on=keys, validate='one_to_one')
    assert len(d) == len(obs) == len(shape_rows)
    d['tracker'] = 'RobMOT'
    d['partition'] = np.select([d.record.isin(spec['fit']), d.record.isin(spec['cal'])],
                               ['fit', 'cal'], default='holdout')
    d['eligible'] = ((d.points >= 24) & (np.maximum(d.plus_outer_count, d.minus_outer_count) >= 12)
                     & (d.plus_inner_count + d.minus_inner_count >= 8))
    ends = []
    for end in ('plus', 'minus'):
        fields = ['inner_count', 'outer_count', 'inner_roof', 'outer_roof', 'inner_width',
                  'outer_width', 'setback', 'inner_intensity', 'outer_intensity']
        x = d[[f'{end}_{v}' for v in fields]].to_numpy(dtype=float, copy=True)
        x[:, :2] = np.log1p(x[:, :2])
        ends.append(np.nan_to_num(x, nan=-5.))
    x = np.column_stack([d[['length', 'width', 'height', 'distance', 'abs_view']], *ends])
    d[SHAPE] = x
    d[KEY + ['time', 'partition', 'vehicle', 'angle', 'yaw', 'speed', 'forward', 'eligible']
      + GEOMETRY + HISTORY + SHAPE].to_csv(tmp / 'heading.csv', index=False)
    train(tmp / 'heading.csv', tmp / 'head')
    result = json.loads((tmp / 'head/calibration.json').read_text())
    assert [result['axis_scale'], result['flip_threshold']] == spec['settings']['verified']
    assert result['fit_matches'] == spec['n_fit'] and result['cal_matches'] == spec['n_cal']
    axis = joblib.load(pose / 'UR_0.joblib')['models']['split', True]
    shape = joblib.load(local / 'UR_0_veto.joblib')['model']
    axis.n_jobs = shape.n_jobs = 1
    matrix = d[GEOMETRY + HISTORY].to_numpy()
    pred = joblib.load(tmp / 'head/heading.joblib').predict(matrix)
    axis_diff = abs(axis.predict(matrix) - pred).max()
    shape_fit = joblib.load(tmp / 'head/veto.joblib')
    swapped = np.column_stack([x[:, :5], x[:, 14:], x[:, 5:14]])
    shape_diff = max(abs(shape.predict_proba(m) - shape_fit.predict_proba(m)).max() for m in (x, swapped))
    np.testing.assert_allclose([axis_diff, shape_diff], 0, atol=1e-12)

    read = dict(dtype={'track': str}, float_precision='round_trip')
    extent = pd.read_csv(lengths / 'guarded/extent_predictions.csv', **read).query("method == 'old_extent'")
    labels = pd.read_csv(lengths / 'final_matched.csv', **read).query("method == 'moderate'")
    streams = []
    for tracker in sorted(extent.tracker.unique()):
        t = pd.read_pickle(outputs / 'mine_published_trackers' / f'ur_val_{tracker}.pkl')
        t['tracker'] = tracker
        streams.append(t[KEY + ['time']])
    d = pd.concat(streams).merge(extent[KEY + ['raw', 'span', 'measurement']], on=KEY, validate='one_to_one')
    assert len(d) == len(extent) == sum(map(len, streams))
    d = d.merge(labels[KEY + ['ref']], on=KEY, how='left', validate='one_to_one')
    assert d.ref.notna().sum() == len(labels)
    d.to_csv(tmp / 'length.csv', index=False)
    calibrate(tmp / 'length.csv', tmp / 'len')
    load = lambda path: json.loads(path.read_text())
    actual = load(tmp / 'len/final_folds.json')
    expected = load(lengths / 'final_folds.json')
    choices = lambda rows: {r['held_record']: r['option'] for r in rows if r['method'] == 'moderate'}
    assert choices(actual) == choices(expected)
    option = load(tmp / 'len/mining_preset.json')['options']['moderate']
    assert option == load(lengths / 'mining_preset.json')['options']['moderate']
    saved = pd.read_csv(lengths / 'final_predictions.csv', **read).query("method == 'moderate'")
    loo = pd.read_csv(tmp / 'len/loo_predictions.csv', **read)
    both = saved.merge(loo, on=KEY, validate='one_to_one', suffixes=('_saved', '_fit'))
    assert len(both) == len(saved) == len(loo)
    length_diff = abs(both.length_saved - both.length_fit).max()
    np.testing.assert_allclose(length_diff, 0, atol=1e-12)
    full = histories(d)
    full['length'] = corrected(full, option)
    fixed = pd.concat([pd.read_csv(lengths / f'{name}_preset.csv', **read).assign(tracker=name)
                       for name in full.tracker.unique()])
    joined = full.merge(fixed, on=['tracker', 'segment', 'track', 'frame'], validate='one_to_one',
                        suffixes=('_fit', '_saved'))
    assert len(joined) == len(full) == len(fixed)
    fixed_diff = abs(joined.length_fit - joined.length_saved).max()
    np.testing.assert_allclose(fixed_diff, 0, atol=1e-12)
    export(tmp / 'head', tmp / 'len', tmp / 'weights')
    print(f"UR_0: {result['fit_matches']} fit, {result['cal_matches']} calibration matches, "
          f"{result['veto_matches']} eligible fit. Max forest differences on {len(matrix)} rows: "
          f"heading {axis_diff:.3g}, shape {shape_diff:.3g}.")
    print(f"Length: {len(actual)} LOO folds, {len(labels)} matches; {len(both)} replay rows, "
          f"maximum difference {length_diff:.3g} m. Refit {option}, {len(joined)} rows, "
          f"maximum difference {fixed_diff:.3g} m. Runtime load passed.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('outputs', type=Path)
    parser.add_argument('--scratch', type=Path, help='Parent for temporary files')
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.scratch) as directory:
        check(args.outputs, Path(directory))
