"""Write a small artificial sequence for exercising the command-line interface."""
import argparse
import json
from pathlib import Path

import numpy as np


def write_demo(directory):
    directory.mkdir(parents=True, exist_ok=True)
    frames = []
    for frame, length in enumerate([8.0, 8.0, 8.0, 6.0]):
        x, z = np.meshgrid(np.linspace(-4, 4, 41), np.linspace(-0.5, 0.7, 7))
        center_x = 15 + 0.6 * frame
        points = np.column_stack((center_x + x.ravel(), np.full(x.size, 0.9),
                                  2 + z.ravel(), np.full(x.size, 0.5))).astype('<f4')
        filename = f'scan_{frame}.npy'
        np.save(directory / filename, points)
        track = dict(track_id="truck", score=0.9, measurement=True, x=center_x, y=0.0,
                     z=2.0, length=length, width=2.5, height=2.0, yaw=0.0)
        frames.append(dict(segment="demo", frame=frame, time_s=0.5 * frame, points=filename,
                           world_from_lidar=np.eye(4).tolist(), tracks=[track]))
    (directory / 'frames.jsonl').write_text(
        ''.join(json.dumps(frame) + '\n' for frame in frames), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    write_demo(parser.parse_args().directory)
