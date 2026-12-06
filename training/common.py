"""Shared CSV contract and all-or-nothing output directories."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd

GROUP = ['tracker', 'record', 'segment', 'track']
KEY = GROUP + ['frame']
GEOMETRY = [f'g{i}' for i in range(69)]
HISTORY = [f'h{i}' for i in range(27)]
SHAPE = [f's{i}' for i in range(23)]


def emissions(path, required):
    cols = list(dict.fromkeys(KEY + ['time'] + required))
    ids = set(GROUP + ['vehicle', 'partition'])
    d = pd.read_csv(path, usecols=cols, dtype={k: str for k in ids if k in cols},
                    float_precision='round_trip', keep_default_na=False, na_values=[''])
    if d.empty or d[GROUP].isna().any().any() or d.duplicated(KEY).any():
        raise ValueError('Expected nonempty, unique emissions with complete stream identifiers')
    numbers = [k for k in cols if k not in ids and k not in ('eligible', 'measurement')]
    for k in numbers:
        d[k] = pd.to_numeric(d[k], errors='raise')
        values = d[k].to_numpy(dtype=float)
        if np.isinf(values).any() or (k not in ('ref', 'angle') and np.isnan(values).any()):
            raise ValueError(f'Invalid numeric field {k}')
    if (d.frame % 1 != 0).any():
        raise ValueError('Expected integer frame indices')
    dt = d.sort_values('frame').groupby(GROUP).time.diff().dropna()
    if (dt <= 0).any():
        raise ValueError('Time must increase with frame within each track')
    for k in ('eligible', 'measurement'):
        if k in d:
            d[k] = d[k].astype(str).str.lower().map({'1': True, '0': False, 'true': True, 'false': False})
            if d[k].isna().any():
                raise ValueError(f'{k} must be true/false or 1/0')
    return d


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


@contextmanager
def output_dir(destination):
    target = Path(destination)
    if target.exists():
        raise FileExistsError(f'Choose a new output directory: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / 'result'
        stage.mkdir()
        yield stage
        stage.rename(target)
