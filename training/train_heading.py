"""Fit the joint axial/flip forest and symmetric end-shape veto, then calibrate."""
import argparse
from collections import deque
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from common import GEOMETRY, GROUP, HISTORY, SHAPE, emissions, output_dir, write_json


def calibrate(data, model):
    d = data.sort_values('frame', kind='stable').reset_index(drop=True)
    c, s, local = model.predict(d[GEOMETRY + HISTORY].to_numpy()).T
    axis = .5 * np.arctan2(s, c)
    time, yaw = d.time.to_numpy(), d.yaw.to_numpy()
    vote = local.copy()
    for idx in d.groupby(GROUP, sort=False).indices.values():
        history = deque(maxlen=19)
        for i in idx:
            past = np.asarray(history, dtype=int)
            age = time[i] - time[past]
            use = (age <= 3) & (abs(local[past] - .5) >= .25)
            w = np.exp(-age[use] / 1.5)
            prev = past[use]
            signed = (local[prev] - .5) * np.sign(np.cos(yaw[prev] - yaw[i]))
            vote[i] = .5 + (local[i] - .5 + w @ signed) / (1 + w.sum())
            history.append(i)
    vote[(d.speed >= 1) & (d.forward > .65 * d.speed)] *= .5
    use = d.angle.notna().to_numpy()
    target = d.angle.to_numpy()[use]
    grid = []
    for scale in (0., .5, 1.):
        for cut in (.35, .5, .65, .8, 1.):
            delta = target - scale * axis[use] - np.pi * (vote[use] > cut)
            mae = np.abs(np.arctan2(np.sin(delta), np.cos(delta))).mean()
            grid.append(dict(axis_scale=scale, flip_threshold=cut, mae_rad=float(mae)))
    return min(grid, key=lambda x: (x['mae_rad'], -x['flip_threshold'], x['axis_scale'])), grid


def train(source, dest):
    d = emissions(source, ['partition', 'vehicle', 'angle', 'yaw', 'speed', 'forward',
                           'eligible', *GEOMETRY, *HISTORY, *SHAPE])
    if not d.partition.isin(['fit', 'cal', 'holdout']).all() or d.groupby('record').partition.nunique().max() != 1:
        raise ValueError('Assign each recording entirely to fit, cal or holdout')
    fit = d[(d.partition == 'fit') & d.angle.notna()]
    cal = d[d.partition == 'cal']
    veto = fit[fit.eligible]
    if fit.empty or not cal.angle.notna().any() or veto.empty or veto.vehicle.isna().any():
        raise ValueError('Need matched fit/cal rows and identified eligible shape training rows')
    angle = fit.angle.to_numpy()
    model = ExtraTreesRegressor(n_estimators=72, max_depth=13, min_samples_leaf=7,
                                max_features=.85, random_state=602, n_jobs=1)
    model.fit(fit[GEOMETRY + HISTORY].to_numpy(),
              np.c_[np.cos(2 * angle), np.sin(2 * angle), np.cos(angle) < 0])
    x = veto[SHAPE].to_numpy()
    swapped = np.column_stack([x[:, :5], x[:, 14:], x[:, 5:14]])
    keep = np.cos(veto.angle.to_numpy()) > 0
    counts = veto.groupby(['tracker', 'record', 'segment', 'vehicle']).frame.transform('size')
    shape = ExtraTreesClassifier(n_estimators=64, min_samples_leaf=5, max_features=.85,
                                 max_depth=14, random_state=602, n_jobs=1)
    shape.fit(np.vstack([x, swapped]), np.r_[keep, ~keep],
              sample_weight=np.tile(1 / np.sqrt(counts), 2))
    result, grid = calibrate(cal, model)
    with output_dir(dest) as out:
        joblib.dump(model, out / 'heading.joblib', compress=3)
        joblib.dump(shape, out / 'veto.joblib', compress=3)
        write_json(out / 'calibration.json', dict(**result, veto_threshold=.8, grid=grid,
                   fit_matches=len(fit), veto_matches=len(veto), cal_emissions=len(cal),
                   cal_matches=int(cal.angle.notna().sum()),
                   records={p: sorted(d.loc[d.partition == p, 'record'].unique())
                            for p in ('fit', 'cal', 'holdout')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('out')
    args = parser.parse_args()
    train(args.csv, args.out)
