import unittest

import cv2
import numpy as np

from cadence.placement import translation_witness
from probes.probe_occluded_placement import (build_registration, eroded, local_match,
    patch_correspondences, reference_mask, screen_raster_evidence)


class OccludedPlacementTests(unittest.TestCase):
    def test_unsupported_crossing_is_not_zero_motion(self):
        times = [1, 4, 7, 10]
        witnesses = [dict(status='local_reference_supported', translation_xy=[-20, 1]),
                     dict(status='unsupported', translation_xy=[-70, 30]),
                     dict(status='local_reference_supported', translation_xy=[-19, 2])]
        positions, known, runs = build_registration(times, witnesses)
        np.testing.assert_allclose(positions[:2], [[0, 0], [-20, 1]])
        self.assertTrue(np.isnan(positions[2:]).all())
        self.assertEqual(known.tolist(), [True, True, False, False])
        self.assertEqual(runs, [[0, 1], [2, 3]])

    def test_mask_does_not_supply_displacement(self):
        image = np.full((100, 140), 100, np.float32)
        a, b = np.zeros_like(image, bool), np.zeros_like(image, bool)
        a[10:80, 10:80], b[10:80, 50:120] = True, True
        p, q, evidence = patch_correspondences(image, image, a, b)
        self.assertEqual(len(p), 0)
        self.assertEqual(len(q), 0)
        self.assertEqual(evidence, [])

    def test_correlated_grain_without_structure_is_unsupported(self):
        rng = np.random.default_rng(74)
        image = 100+rng.normal(0, 1.5, (100, 140)).astype(np.float32)
        moved = np.roll(image, 8, axis=1)
        mask = np.ones_like(image, bool)
        p, q, _ = patch_correspondences(image, moved, mask, mask)
        self.assertEqual(translation_witness(p, q)['status'], 'unsupported')

    def test_known_translation_with_independent_grain(self):
        rng = np.random.default_rng(104)
        image = np.full((170, 230), 70, np.float32)
        for _ in range(60):
            x, y = rng.integers([35, 35], [170, 130])
            cv2.circle(image, (int(x), int(y)), int(rng.integers(2, 7)),
                       float(rng.integers(20, 220)), -1)
        matrix = np.float32([[1, 0, 14], [0, 1, -5]])
        moved = cv2.warpAffine(image, matrix, (230, 170), borderValue=70)
        image += rng.normal(0, 1.2, image.shape).astype(np.float32)
        moved += rng.normal(0, 1.2, moved.shape).astype(np.float32)
        mask = np.zeros(image.shape, bool)
        mask[15:-15, 15:-15] = True
        p, q, _ = patch_correspondences(image, moved, mask, mask, search_radius=(25, 15))
        witness = translation_witness(p, q)
        self.assertEqual(witness['status'], 'local_reference_supported')
        np.testing.assert_allclose(witness['translation_xy'], [14, -5], atol=.1)

    def test_complete_filter_and_patch_footprint(self):
        mask = np.ones((35, 35), bool)
        mask[17, 17] = False
        support = eroded(mask, 10)
        self.assertFalse(support[7:28, 7:28].any())

    def test_repeated_patch_has_no_distinctive_match(self):
        rng = np.random.default_rng(66)
        template = rng.normal(100, 30, (13, 13)).astype(np.float32)
        image = np.full((60, 100), 100, np.float32)
        image[20:33, 20:33] = template
        image[20:33, 60:73] = template
        support = np.ones(image.shape, bool)
        self.assertIsNone(local_match(image, template, support, [50, 27], (45, 20), 6))

    def test_reference_window_only_rejects_pixels(self):
        semantic = np.zeros((60, 70), bool)
        semantic[10:50, 15:55] = True
        result = reference_mask(semantic.shape, semantic, [0, 0, 30, 30])
        self.assertEqual(int(result.sum()), 20*15)
        self.assertFalse((result & ~semantic).any())

    def test_raster_clock_tolerates_noise_but_flags_artwork(self):
        rng = np.random.default_rng(91)
        source = np.full((80, 80), 80, np.float32)
        source[30:50, 30:50] = 160
        noisy = source+rng.normal(0, 1.5, source.shape).astype(np.float32)
        changed = source.copy()
        changed[30:50, 30:50] = 30
        mask = np.ones(source.shape, bool)
        self.assertEqual(screen_raster_evidence(source, noisy, mask, mask)['status'], 'held_local_raster')
        self.assertEqual(screen_raster_evidence(source, changed, mask, mask)['status'], 'local_raster_changed')

    def test_invisible_reference_has_unknown_clock_not_a_hold(self):
        image = np.full((40, 40), 80, np.float32)
        mask = np.zeros(image.shape, bool)
        row = screen_raster_evidence(image, image, mask, mask)
        self.assertEqual(row['status'], 'insufficient_visible_interior')

    def test_invalid_reference_times_and_witness_rejected(self):
        with self.assertRaises(ValueError):
            build_registration([1, 1], [dict(status='unsupported')])
        with self.assertRaises(ValueError):
            build_registration([1, 4], [])
        with self.assertRaises(ValueError):
            build_registration([1, 4], [dict(status='local_reference_supported', translation_xy=[np.nan, 0])])


if __name__ == '__main__':
    unittest.main()
