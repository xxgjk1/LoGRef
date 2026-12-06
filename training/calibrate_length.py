"""Select moderate length updates under a per-tracker budget, holding out whole recordings."""
import argparse
from collections import deque
from itertools import product

import numpy as np
import pandas as pd

from common import GROUP, KEY, emissions, output_dir, write_json

UPPER = [(0., 0.), (.08, .6), (.14, .6), (.14, 1.2)]
SPAN = [('off', 0., 0.)] + list(product(('current', 'both', 'either'), (.3, .8, 1.3), (.4, .8)))
OPTIONS = list(product(UPPER, SPAN))


def histories(d):
    d = d.sort_values(KEY).reset_index(drop=True)
    stats = np.zeros((len(d), 4))
    for _, group in d.groupby(GROUP, sort=False):
        q = deque(maxlen=20)
        last_frame = last_time = None
        for r in group.itertuples():
            if last_frame is not None and (r.frame != last_frame + 1 or r.time - last_time > .75):
                q.clear()
            lengths = [l for l, _ in q if l is not None]
            med, high = np.quantile(lengths, [.5, .85]) if lengths else (r.raw, r.raw)
            prior = sorted(s for _, s in q)[-2] if len(q) >= 2 else 0.
            stats[r.Index] = len(lengths), med, high, prior
            q.append((r.raw if r.measurement else None, r.span if r.measurement else 0.))
            last_frame, last_time = r.frame, r.time
    d[['hist_count', 'long_med', 'long_q85', 'past_span']] = stats
    return d


def corrected(d, option):
    (gap, step), (channel, margin, span_step) = option
    raw, med, high = (d[k].to_numpy() for k in ['raw', 'long_med', 'long_q85'])
    measured = d.measurement.to_numpy()
    apply = measured & (d.hist_count >= 3) & (med - raw >= np.maximum(.4, .05 * med))
    base = np.where(apply, np.minimum(med, 1.35 * raw), raw)
    if step:
        apply = measured & (d.hist_count >= 2) & (high - base >= gap * high)
        base = np.where(apply, np.maximum(base, np.minimum.reduce([high, base + step, 1.35 * raw])), base)
    if channel == 'off':
        return base
    span, past = d.span.to_numpy(), d.past_span.to_numpy()
    support = {'current': span, 'both': np.minimum(span, past), 'either': np.maximum(span, past)}[channel]
    target = support - margin
    apply = measured & (target >= base + .25)
    return np.where(apply, np.maximum(base, np.minimum.reduce([target, base + span_step, 1.35 * raw])), base)


def budget(d, values):
    tolerance = .10 * d.ref.to_numpy()
    normal = (d.raw - d.ref).abs().to_numpy() <= tolerance
    err = abs(values - d.ref.to_numpy()[:, None])
    harm = (normal & (err[:, 0] <= tolerance))[:, None] & (err > tolerance[:, None])
    score = np.mean([err[idx].mean(axis=0) for idx in d.groupby(['tracker', 'record']).indices.values()], axis=0)
    allowed = np.ones(values.shape[1], bool)
    counts = {}
    for tracker, idx in d.groupby('tracker').indices.items():
        n = int(normal[idx].sum())
        cap = int(np.floor(.01 * n))
        harms = harm[idx].sum(axis=0)
        allowed &= harms <= cap
        counts[tracker] = (n, cap, harms)
    return score, allowed, counts


def report(d, values, index=None):
    scores, allowed, counts = budget(d, values)
    if index is None:
        index = int(np.argmin(np.where(allowed, scores, np.inf)))
    info = dict(macro_mae_m=float(scores[index]), matches=len(d),
                trackers={k: dict(raw_normal=n, budget=cap, incremental_harms=int(harms[index]))
                          for k, (n, cap, harms) in counts.items()})
    return index, info


def calibrate(source, dest):
    d = emissions(source, ['raw', 'measurement', 'span', 'ref'])
    if (d.raw <= 0).any() or (d.ref.dropna() <= 0).any() or (d.span < 0).any() or (d.loc[~d.measurement, 'span'] != 0).any():
        raise ValueError('Expect positive lengths, nonnegative spans and zero span for predictions')
    d = histories(d)
    matched = d.ref.notna().to_numpy()
    records = sorted(d.loc[matched, 'record'].unique())
    if len(records) < 2:
        raise ValueError('LOO requires matched annotations from at least two recordings')
    values = np.column_stack([corrected(d, opt) for opt in OPTIONS])
    folds, predictions = [], []
    for hold in records:
        test = (d.record == hold).to_numpy()
        fit = matched & ~test
        index, fitted = report(d[fit], values[fit])
        use = matched & test
        _, observed = report(d[use], values[use], index)
        folds.append(dict(held_record=hold, method='moderate', option=OPTIONS[index],
                          calibration=fitted, held_out=observed))
        rows = d.loc[test, KEY + ['raw', 'ref']].copy()
        rows['length'] = values[test, index]
        predictions.append(rows)
    index, fitted = report(d[matched], values[matched])
    with output_dir(dest) as out:
        write_json(out / 'final_folds.json', folds)
        write_json(out / 'mining_preset.json', dict(options={'moderate': OPTIONS[index]}, history=20,
                   min_median_observations=3, max_gap_seconds=.75, max_total_growth=.35,
                   min_point_excess_m=.25, calibration=fitted))
        pd.concat(predictions).to_csv(out / 'loo_predictions.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('out')
    args = parser.parse_args()
    calibrate(args.csv, args.out)
