"""Focused contracts for the new, non-destructive first-stage analysis."""
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from cadence.analysis import AnalysisConfig, analyze_sequence


def painting(seed=3, shape=(128, 192)):
    rng = np.random.default_rng(seed)
    image = rng.uniform(0, 255, (*shape, 3)).astype(np.float32)
    image = cv2.GaussianBlur(image, (0, 0), 2.0)
    image = (image - image.min()) / (image.max() - image.min()) * 180 + 35
    for _ in range(15):
        x, y = rng.integers(0, shape[1]), rng.integers(0, shape[0])
        cv2.circle(image, (int(x), int(y)), int(rng.integers(5, 25)),
                   tuple(float(v) for v in rng.uniform(20, 235, 3)), -1)
    return image.astype(np.float32)


class AnalysisTests(unittest.TestCase):
    def test_hard_cut_and_half_open_partition(self):
        a, b = painting(3), painting(21)
        result = analyze_sequence([a, a, b, b])
        self.assertEqual([boundary.label for boundary in result.boundaries],
                         ['continuous', 'hard_cut', 'continuous'])
        self.assertEqual([(shot.start, shot.stop) for shot in result.shots], [(0, 2), (2, 4)])
        self.assertEqual([(scene.start, scene.stop) for scene in result.candidate_scenes], [(0, 2), (2, 4)])
        self.assertTrue(result.boundaries[1].scene_barrier)

    def test_pan_is_not_a_cut(self):
        wide = painting(shape=(128, 280))
        frames = [wide[:, offset:offset + 192] for offset in (0, 6, 12, 24)]
        result = analyze_sequence(frames)
        self.assertTrue(all(not boundary.barrier for boundary in result.boundaries), result.summary())
        self.assertAlmostEqual(result.boundaries[0].shift_xy[0], -6, delta=.6)
        self.assertEqual([(shot.start, shot.stop) for shot in result.shots], [(0, 4)])

    def test_pan_with_independent_correlated_grain(self):
        wide = painting(shape=(128, 280))
        rng = np.random.default_rng(109)
        frames = []
        for offset in (0, 6, 12):
            art = wide[:, offset:offset + 192]
            grain = cv2.GaussianBlur(rng.normal(size=art.shape).astype(np.float32), (0, 0), 1.2)
            grain *= 2.0 / grain.std()
            frames.append(np.clip(art + grain, 0, 255))
        result = analyze_sequence(frames)
        self.assertTrue(all(not boundary.barrier for boundary in result.boundaries), result.summary())
        for supplied, frame in zip(frames, result.frames):
            np.testing.assert_array_equal(frame.original, supplied)

    def test_local_redraw_is_not_a_hard_cut(self):
        a = painting()
        b = a.copy()
        cv2.rectangle(b, (65, 55), (82, 77), (30, 45, 25), -1)
        result = analyze_sequence([a, b])
        self.assertEqual(result.boundaries[0].label, 'continuous')

    def test_large_foreground_redraw_during_pan_keeps_candidate_scene(self):
        wide = painting(shape=(128, 240))
        a, b = wide[:, :192].copy(), wide[:, 6:198].copy()
        # Independently redrawn foreground occupies 44% of the view. The world
        # painting remains fixed; changing the crop introduces a six-pixel pan.
        a[:, :85] = (30, 40, 50)
        b[:, :85] = (220, 210, 200)
        result = analyze_sequence([a, b])
        boundary = result.boundaries[0]
        self.assertGreater(boundary.changed_fraction, .25)
        self.assertEqual(boundary.label, 'ambiguous')
        self.assertTrue(boundary.barrier)
        self.assertFalse(boundary.scene_barrier)
        self.assertEqual([(part.start, part.stop) for part in result.aggregation_ranges], [(0, 1), (1, 2)])
        self.assertIs(result.aggregation_ranges, result.shots)
        self.assertEqual(len(result.candidate_scenes), 1)
        scene = result.candidate_scenes[0]
        self.assertEqual((scene.start, scene.stop), (0, 2))
        self.assertEqual(scene.aggregation_range_indices, (0, 1))
        self.assertEqual(scene.unresolved_boundary_indices, (1,))
        self.assertFalse(scene.summary()['permits_temporal_averaging'])

    def test_flash_remains_ambiguous_and_isolates_aggregation(self):
        a = painting()
        flash = a * .55 + 110
        result = analyze_sequence([a, flash, a])
        self.assertEqual([b.label for b in result.boundaries], ['flash_or_insert', 'flash_or_insert'])
        self.assertEqual([(shot.start, shot.stop) for shot in result.shots], [(0, 1), (1, 2), (2, 3)])
        self.assertEqual([(scene.start, scene.stop) for scene in result.candidate_scenes],
                         [(0, 1), (1, 2), (2, 3)])
        self.assertTrue(all(boundary.scene_barrier for boundary in result.boundaries))
        self.assertTrue(all(boundary.label != 'hard_cut' for boundary in result.boundaries))
        for shot in result.shots:
            self.assertTrue(all(shot.start <= index < shot.stop for index in shot.nuisance.sampled_indices))

    def test_uniform_brightness_transition_is_not_certified_cut(self):
        result = analyze_sequence([np.full((40, 60, 3), value, np.uint8) for value in (30, 180)])
        self.assertEqual(result.boundaries[0].label, 'ambiguous')
        self.assertTrue(result.boundaries[0].barrier)

    def test_exposure_change_with_structure_is_labeled(self):
        a = painting()
        result = analyze_sequence([a, a * .7 + 60])
        self.assertEqual(result.boundaries[0].label, 'ambiguous_lighting')
        self.assertEqual(len(result.candidate_scenes), 1)
        self.assertEqual(result.candidate_scenes[0].unresolved_boundary_indices, (1,))

    def test_candidate_scene_unresolved_indices_are_absolute(self):
        a, b = painting(), painting(21)
        result = analyze_sequence([a, a, b, b * .7 + 60])
        self.assertEqual([(scene.start, scene.stop) for scene in result.candidate_scenes], [(0, 2), (2, 4)])
        self.assertEqual(result.candidate_scenes[0].aggregation_range_indices, (0,))
        self.assertEqual(result.candidate_scenes[1].aggregation_range_indices, (1, 2))
        self.assertEqual(result.candidate_scenes[1].unresolved_boundary_indices, (3,))
        json.dumps(result.summary(), allow_nan=False)

    def test_native_thin_detail_and_input_ownership(self):
        original = np.full((32, 48, 3), 31001, np.uint16)
        original[:, 19] = 30893
        before = original.copy()
        result = analyze_sequence([original])
        frame = result.frames[0]
        np.testing.assert_array_equal(frame.original, before)
        original[:] = 0
        np.testing.assert_array_equal(frame.original, before)
        self.assertEqual(frame.original.dtype, np.uint16)
        self.assertGreater(float(np.abs(frame.filtered_residual).max()), 0)
        np.testing.assert_allclose(frame.analysis_bgr + frame.filtered_residual,
                                   before.astype(np.float32) / 257, atol=1e-5)
        for array in (frame.original, frame.analysis_bgr, frame.filtered_residual):
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError):
                array.setflags(write=True)

    def test_analysis_does_not_average_neighbors(self):
        a, b = painting(), painting(40)
        alone = analyze_sequence([a]).frames[0]
        in_sequence = analyze_sequence([b, a, b]).frames[1]
        np.testing.assert_array_equal(alone.analysis_bgr, in_sequence.analysis_bgr)
        np.testing.assert_array_equal(alone.filtered_residual, in_sequence.filtered_residual)

    def test_noise_reduction_is_not_a_grain_claim(self):
        rng = np.random.default_rng(813)
        a = np.full((160, 224, 3), 120, np.float32)
        frames = [a + rng.normal(0, 2, a.shape).astype(np.float32) for _ in range(3)]
        result = analyze_sequence(frames)
        self.assertTrue(all(not boundary.barrier for boundary in result.boundaries))
        self.assertLess(float(result.frames[0].analysis_bgr.std()), float(frames[0].std()) * .5)
        self.assertEqual(result.shots[0].nuisance.temporal_status, 'uncalibrated')
        self.assertIsNone(result.shots[0].nuisance.temporal_sigma)
        self.assertGreater(result.shots[0].nuisance.supported_profiles, 0)
        self.assertIn('not pure noise', result.summary()['residual_scope'])

    def test_cut_partition_precedes_profile_work(self):
        import cadence.analysis as module
        a, b = painting(), painting(21)
        calls = []
        original_pair, original_nuisance = module._pair, module._nuisance

        def pair(*args):
            calls.append('pair')
            return original_pair(*args)

        def nuisance(frames, start, stop, *args):
            calls.append(('profile', start, stop))
            return original_nuisance(frames, start, stop, *args)

        with patch.object(module, '_pair', side_effect=pair), patch.object(module, '_nuisance', side_effect=nuisance):
            result = analyze_sequence([a, a, b, b])
        first_profile = next(i for i, value in enumerate(calls) if isinstance(value, tuple))
        self.assertTrue(all(value == 'pair' for value in calls[:first_profile]))
        self.assertNotIn('pair', calls[first_profile:])
        self.assertEqual([value[1:] for value in calls[first_profile:]], [(0, 2), (2, 4)])
        for shot in result.shots:
            self.assertTrue(all(shot.start <= index < shot.stop for index in shot.nuisance.sampled_indices))

    def test_empty_singleton_and_tiny_frames(self):
        empty = analyze_sequence([])
        self.assertEqual((empty.frames, empty.boundaries, empty.shots), ((), (), ()))
        self.assertEqual(empty.candidate_scenes, ())
        single = analyze_sequence([np.zeros((1, 1, 3), np.uint8)])
        self.assertEqual((single.shots[0].start, single.shots[0].stop), (0, 1))
        self.assertEqual((single.candidate_scenes[0].start, single.candidate_scenes[0].stop), (0, 1))
        self.assertEqual(single.shots[0].nuisance.supported_profiles, 0)
        tiny_pair = analyze_sequence([np.zeros((1, 1, 3), np.uint8)] * 2)
        self.assertEqual(tiny_pair.boundaries[0].label, 'continuous')
        json.dumps(empty.summary(), allow_nan=False)
        json.dumps(single.summary(), allow_nan=False)

    def test_narrow_and_noncontiguous_inputs(self):
        for h, w in ((1, 21), (19, 1), (8, 8), (17, 15)):
            a = np.full((h, w, 3), 180, np.uint16)
            result = analyze_sequence([a, a])
            self.assertEqual(result.boundaries[0].label, 'continuous')
            json.dumps(result.summary(), allow_nan=False)
        a = painting()[:, ::-1]
        result = analyze_sequence([a])
        np.testing.assert_array_equal(result.frames[0].original, a)

    def test_explicit_float_scale_and_native_equivalence(self):
        image8 = np.full((20, 30, 3), 127, np.uint8)
        versions = [analyze_sequence([image8]), analyze_sequence([image8.astype(np.uint16) * 257]),
                    analyze_sequence([image8.astype(np.float64)]),
                    analyze_sequence([image8.astype(np.float64) / 255], float_range='0_1')]
        for version in versions:
            np.testing.assert_allclose(version.frames[0].analysis_bgr, 127, atol=1e-5)
            json.dumps(version.summary(), allow_nan=False)
        dark = analyze_sequence([np.full((2, 2, 3), .5, np.float32)])
        np.testing.assert_allclose(dark.frames[0].analysis_bgr, .5)
        json.dumps(analyze_sequence([], config=AnalysisConfig(spatial_sigma=np.float32(1))).summary(),
                   allow_nan=False)

    def test_invalid_shapes_dtypes_ranges_and_config(self):
        bad = [np.zeros((3, 3)), np.zeros((0, 3, 3)), np.zeros((3, 3, 4)),
               np.zeros((3, 3, 3), np.int16), np.zeros((3, 3, 3), bool)]
        bad += [np.full((3, 3, 3), value) for value in (-1.0, 256.0, np.nan, np.inf)]
        for image in bad:
            with self.subTest(dtype=image.dtype, shape=image.shape), self.assertRaises(ValueError):
                analyze_sequence([image])
        with self.assertRaises(ValueError):
            analyze_sequence([np.ones((3, 3, 3)) * 2], float_range='0_1')
        with self.assertRaises(ValueError):
            analyze_sequence([], float_range='auto')
        with self.assertRaises(ValueError):
            analyze_sequence([np.zeros((3, 3, 3)), np.zeros((4, 3, 3))])
        for kwargs in ({'spatial_sigma': 0}, {'spatial_sigma': np.inf}, {'spatial_sigma': True},
                       {'coarse_max_dimension': 8}, {'profile_samples_per_shot': 0}):
            with self.assertRaises(ValueError):
                AnalysisConfig(**kwargs)


if __name__ == '__main__':
    unittest.main()
