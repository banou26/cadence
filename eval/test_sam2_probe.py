"""SAM 2 prompt geometry controls; optional neural dependencies are not required."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from probes.probe_sam2 import collect_points, sample_seed_mask


class Sam2ProbeTests(unittest.TestCase):
    def test_native_xy_points_are_not_scaled_or_swapped(self):
        points, labels, shape = collect_points([(1530, 630)], [(1330, 540)], (1080, 1920, 3))
        np.testing.assert_array_equal(points, [[1530, 630], [1330, 540]])
        np.testing.assert_array_equal(labels, [1, 0])
        self.assertIsNone(shape)
        with self.assertRaisesRegex(ValueError, 'inside'):
            collect_points([(630, 1530)], [], (1080, 1920, 3))

    def test_analysis_seed_centers_map_to_native_coordinates(self):
        mask = np.zeros((360, 640), bool)
        mask[210, 510] = True
        np.testing.assert_array_equal(sample_seed_mask(mask, (1080, 1920), 3, 48), [[1531, 631]])
        self.assertEqual(sample_seed_mask(np.zeros_like(mask), (1080, 1920), 3, 48).shape, (0, 2))

    def test_automatic_seeds_use_only_observed_polarities(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'seeds.npz'
            positive = np.zeros((20, 30), bool)
            negative = np.zeros_like(positive)
            positive[3:9, 4:10] = True
            negative[13:19, 22:29] = True
            np.savez(path, positive=positive, negative=negative)
            points, labels, shape = collect_points([], [], (200, 300), path, 3, 25)
            self.assertEqual(shape, [20, 30])
            for point, label in zip(points, labels):
                x, y = np.floor((point + .5) / 10).astype(int)
                self.assertTrue((positive if label else negative)[y, x])
            self.assertEqual(int(labels.sum()), 3)
            for polarity in (0, 1):
                group = points[labels == polarity]
                distance = np.linalg.norm(group[:, None] - group[None, :], axis=2)
                self.assertGreaterEqual(float(distance[np.triu_indices(len(group), 1)].min()), 25)
            negative[4, 5] = True
            np.savez(path, positive=positive, negative=negative)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                collect_points([], [], (200, 300), path)

    def test_missing_positive_and_contradictory_points_fail(self):
        with self.assertRaisesRegex(ValueError, 'positive'):
            collect_points([], [(10, 20)], (100, 100))
        with self.assertRaisesRegex(ValueError, 'both'):
            collect_points([(10, 20)], [(10, 20)], (100, 100))


if __name__ == '__main__':
    unittest.main()
