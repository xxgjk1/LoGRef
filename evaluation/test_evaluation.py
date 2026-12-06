"""Analytic metric cases and replay-population checks. Run with python3 -B test_evaluation.py."""

import unittest
from collections import Counter
from dataclasses import replace

from evaluate import HERE, Geometry, Pair, box_iou, episodes, read_pairs


class GeometryTests(unittest.TestCase):
    def test_analytic_overlaps(self):
        box = Geometry(0, 0, 0, 4, 2, 2, 2, 2, (4,) * 5)
        for yaw, expected in ((0, 1), (90, 1/3), (180, 1)):
            self.assertAlmostEqual(box_iou(box, 4, yaw), expected)
        self.assertAlmostEqual(box_iou(box, 2, 0), .5)
        self.assertAlmostEqual(box_iou(replace(box, dx=2), 4, 0), 1/3)
        self.assertAlmostEqual(box_iou(replace(box, dz=1), 4, 0), 1/3)
        self.assertEqual(box_iou(replace(box, dz=2), 4, 30), 0)
        self.assertEqual(box_iou(replace(box, dx=6), 4, 30), 0)
        square = replace(box, ref_length=2)
        self.assertAlmostEqual(box_iou(square, 2, 45), 2**-.5)


class EpisodeTests(unittest.TestCase):
    def test_input_defines_runs(self):
        p = Pair("record", "segment", 0, 1, 0, 0, 179, 0, 0, None)
        run = [replace(p, frame=i, elapsed_us=750000*i) for i in range(3)]
        self.assertEqual(list(episodes(run[::-1])), [run])
        bad_endings = [
            replace(run[-1], incoming=90),
            replace(run[-1], frame=3),
            replace(run[-1], elapsed_us=1500001),
            replace(run[-1], track=1),
            replace(run[-1], truck=2),
            replace(run[-1], segment="other"),
            replace(run[-1], recording="other"),
        ]
        for end in bad_endings:
            with self.subTest(end=end):
                self.assertEqual(list(episodes([*run[:2], end])), [])
        # An incorrect output disqualifies recovery, but preserves the input interval.
        still_reversed = [*run[:2], replace(run[-1], corrected=150)]
        self.assertEqual(list(episodes(still_reversed)), [still_reversed])


class PopulationTests(unittest.TestCase):
    def test_recording_counts(self):
        # Same sorted recording order as the per-recording length table.
        counts = {"AB3DMOT": [43, 68, 337, 71, 117, 63, 79],
                  "SimpleTrack": [39, 68, 334, 69, 115, 63, 78],
                  "RobMOT": [4, 58, 278, 32, 92, 31, 49]}
        streams = read_pairs(HERE / "data")
        recordings = sorted({p.recording for pairs in streams.values() for p in pairs})
        for tracker, expected in counts.items():
            observed = Counter(p.recording for p in streams[tracker])
            self.assertEqual([observed[k] for k in recordings], expected)


if __name__ == "__main__":
    unittest.main()
