"""Compare every exported length option at the public inference entry point to training replay."""
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from calibrate_length import OPTIONS, corrected, histories
from prepare_frames import point_span
from logref import LoGRef


class PresetReplayTest(unittest.TestCase):
    def test_all_options(self):
        # Current and prior spans lead on different frames. Include extrapolation,
        # a frame gap, a time gap, and a median baseline with the upper rule off.
        lengths = [8, 8, 6, 6, 5.5, 6, 6, 6, 6, 6, 6, 6]
        extents = [10, 10, 5, 5, 5, 5, 10, 6, 5, 10, 6, 5]
        frames = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12]
        times = [f * .2 + (1 if f >= 11 else 0) for f in frames]
        scans, tracks, rows = [], [], []
        for i, (length, extent) in enumerate(zip(lengths, extents)):
            x, y, z = np.meshgrid(np.arange(-extent/2, extent/2+.01, .1), [-.45, .45], [-.3, .3])
            scan = np.column_stack([x.ravel(), y.ravel(), z.ravel(), np.ones(x.size)])
            box = np.array([0., 0., 0., length, 2., 2., 0.])
            t = dict(track_id='a', measurement=i != 4, x=0., y=0., z=0., yaw=0.,
                     length=length, width=2., height=2., score=.9)
            span = point_span(scan, np.eye(4), 0, [box]) if t['measurement'] else 0.
            rows.append(dict(tracker='T', record='R', segment='S', track='a', frame=frames[i],
                             time=times[i], raw=length, span=span, measurement=t['measurement']))
            scans.append(scan)
            tracks.append(t)
        table = histories(pd.DataFrame(rows))
        reference = {opt: corrected(table, opt) for opt in OPTIONS}
        off = reference[((0., 0.), ('off', 0., 0.))]
        self.assertEqual(off[2], 6)
        self.assertEqual(off[3], 8)
        self.assertGreater(reference[((.08, .6), ('off', 0., 0.))][2], off[2])
        channels = [off] + [reference[((0., 0.), (channel, .3, .8))]
                            for channel in ('current', 'both', 'either')]
        self.assertEqual(len({tuple(values) for values in channels}), 4)
        release = Path(__file__).resolve().parents[1] / 'weights'
        preset = json.loads((release / 'preset.json').read_text())
        with TemporaryDirectory() as directory:
            out = Path(directory)
            for name in preset['sha256']:
                copyfile(release / name, out / name)
            for opt, expected in reference.items():
                with self.subTest(option=opt):
                    preset['length_option'] = opt
                    (out / 'preset.json').write_text(json.dumps(preset))
                    model = LoGRef(weights=out)
                    actual = [model.update_frame('S', f, ts, s, np.eye(4), [t])[0]['length']
                              for f, ts, s, t in zip(frames, times, scans, tracks)]
                    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
                    self.assertEqual(actual[4], tracks[4]['length'])


if __name__ == '__main__':
    unittest.main()
