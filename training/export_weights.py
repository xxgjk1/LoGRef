"""Assemble a separate weights directory for the release LoGRef loader."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import sys

from common import output_dir, write_json
from calibrate_length import OPTIONS


def export(heading, length, dest):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from logref.model import LoGRef

    settings = json.loads((heading / 'calibration.json').read_text())
    preset = json.loads((length / 'mining_preset.json').read_text())
    constants = dict(history=20, min_median_observations=3, max_gap_seconds=.75,
                     max_total_growth=.35, min_point_excess_m=.25)
    for key, expected in constants.items():
        if preset.get(key) != expected:
            raise ValueError(f'The runtime requires {key}={expected}')
    option = preset['options']['moderate']
    if (tuple(map(tuple, option)) not in OPTIONS or settings['veto_threshold'] != .8
            or settings['axis_scale'] not in (0., .5, 1.)
            or settings['flip_threshold'] not in (.35, .5, .65, .8, 1.)):
        raise ValueError('Incompatible calibration settings')
    with output_dir(dest) as out:
        hashes = {}
        for kind in ('heading', 'veto'):
            name = f'{kind}_UR_0.joblib'  # Loader filenames, independent of training recording IDs.
            copyfile(heading / f'{kind}.joblib', out / name)
            hashes[name] = sha256((out / name).read_bytes()).hexdigest()
        write_json(out / 'preset.json', dict(heading_fold='custom', axis_scale=settings['axis_scale'],
                   flip_threshold=settings['flip_threshold'], length_policy='moderate',
                   length_option=option, sha256=hashes))
        model = LoGRef(weights=out)
        if model.heading.n_features_in_ != 96 or model.veto.n_features_in_ != 23:
            raise ValueError('Unexpected model feature dimension')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('heading', type=Path)
    parser.add_argument('length', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    export(args.heading, args.length, args.out)
