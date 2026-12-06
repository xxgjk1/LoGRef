"""Run LoGRef on one chronologically ordered JSON-lines stream."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .model import LoGRef


def load_scan(row, directory):
    path = directory / row['points']
    if path.suffix == '.npy':
        return np.load(path, allow_pickle=False)
    if path.suffix == '.bin':
        columns = row.get('point_columns')
        if type(columns) is not int or columns < 4:
            raise ValueError('binary scans require integer point_columns >= 4')
        if path.stat().st_size % (4 * columns):
            raise ValueError(f'Incomplete float32 point record: {path.name}')
        return np.fromfile(path, dtype='<f4').reshape(-1, columns)
    raise ValueError('points must name an .npy or little-endian float32 .bin scan')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, required=True, help='Frame manifest (JSONL)')
    ap.add_argument('--output', type=Path, required=True, help='Corrected frames (JSONL)')
    ap.add_argument('--weights', type=Path, help='Directory containing preset.json and both forests')
    args = ap.parse_args()
    if args.output.resolve() == args.input.resolve():
        ap.error('Input and output must be different files')
    model = LoGRef(args.weights)
    tmp = None
    try:
        with args.input.open(encoding='utf-8') as source, NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=args.output.parent, delete=False) as out:
            tmp = Path(out.name)
            for number, line in enumerate(source, 1):
                try:
                    row = json.loads(line)
                    header = {k:row[k] for k in ('segment','frame','time_s')}
                    tracks = model.update_frame(**header, points=load_scan(row,args.input.parent),
                                                world_from_lidar=row['world_from_lidar'], tracks=row['tracks'])
                    out.write(json.dumps(dict(**header, tracks=tracks), ensure_ascii=False, allow_nan=False)+'\n')
                except (KeyError, ValueError, TypeError, OSError) as exc:
                    raise ValueError(f'Frame manifest line {number}: {exc}') from exc
        tmp.replace(args.output)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
