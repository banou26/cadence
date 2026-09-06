"""Independent controls for source identity and retention of redrawn world layers.

Run with ``./py -m unittest eval.test_layers``. These tests supply explicit
geometry and zero screen masks to isolate the renderer from motion inference.
"""

import unittest

import cv2
import numpy as np

from cadence.camera import CameraPath
from cadence.layers import LayeredRenderer, minimum_opacity, warp_image, warp_validity


class LayeredRendererTests(unittest.TestCase):
    """The current drawing must survive camera resampling up to its next redraw."""

    def test_every_source_timestamp_is_bit_identical(self):
        frames = np.random.default_rng(821).uniform(0, 255, (4, 64, 80, 3)).astype(np.float32)
        path = CameraPath.from_positions([[0, 0], [4, 0], [8, 0], [12, 0]])
        renderer = LayeredRenderer(frames, path, np.zeros(frames.shape[:3], bool))
        for i in range(len(frames)):
            np.testing.assert_array_equal(renderer.render(i), frames[i])

    def test_opacity_bound_is_sufficient_and_necessary_for_bounded_color(self):
        rng = np.random.default_rng(492)
        source = rng.uniform(0, 255, (40, 50, 3)).astype(np.float32)
        background = rng.uniform(0, 255, source.shape).astype(np.float32)
        alpha = minimum_opacity(source, background)
        premultiplied = source - (1 - alpha.astype(np.float64)[:, :, None]) * background
        self.assertGreaterEqual(float(premultiplied.min()), -3e-5)
        self.assertLessEqual(float((premultiplied - 255 * alpha.astype(np.float64)[:, :, None]).max()), 3e-5)
        smaller = np.maximum(alpha - 0.001, 0)[:, :, None]
        invalid = source - (1 - smaller) * background
        violation = (invalid < -1e-5) | (invalid > 255 * smaller + 1e-5)
        self.assertTrue(np.all(violation.any(axis=2)[alpha > 0.001]))

    def test_opacity_bound_handles_extremes_without_forcing_unneeded_opacity(self):
        source = np.array([[[0, 0, 0], [255, 255, 255], [0, 255, 60], [80, 80, 80]]], np.float32)
        background = np.array([[[255, 255, 255], [0, 0, 0], [0, 255, 60], [200, 200, 200]]], np.float32)
        np.testing.assert_allclose(minimum_opacity(source, background), [[1, 1, 0, .6]], atol=1e-6)
        np.testing.assert_allclose(minimum_opacity(source.astype(np.uint8), background.astype(np.uint8)),
                                   [[1, 1, 0, .6]], atol=1e-6)

    def test_prepared_layer_has_no_impossible_premultiplied_foreground(self):
        yy, xx = np.mgrid[:48, :64]
        background = np.stack([xx * 3, yy * 4, 40 + xx * 2], axis=2).astype(np.float32)
        frames = np.stack([background, np.roll(background, 8, axis=1)])
        frames[0, 12:36, 24:40] = (70, 100, 80)
        masks = np.zeros(frames.shape[:3], bool)
        masks[0, 12:36, 24:40] = True
        renderer = LayeredRenderer(frames, CameraPath.from_positions([[0, 0], [8, 0]]), masks)
        renderer._alpha[0] = masks[0].astype(np.float32) * .05
        layer = renderer.prepare(0)
        premultiplied = frames[0] - (1 - layer.alpha[:, :, None]) * layer.background
        self.assertGreaterEqual(float(premultiplied.min()), -3e-5)
        self.assertLessEqual(float((premultiplied - 255 * layer.alpha[:, :, None]).max()), 3e-5)
        self.assertGreater(renderer.diagnostics[-1]['infeasible_matte_pixels'], 0)

    def test_world_limb_is_held_until_redraw(self):
        yy, xx = np.mgrid[:64, :80]
        background = np.stack([95 + 0.2 * xx, 115 + 0.1 * yy, 130 + 0.1 * xx], axis=2).astype(np.float32)
        drawings = []
        for endpoint in ((37, 16), (37, 16), (37, 48)):
            drawing = background.copy()
            cv2.rectangle(drawing, (19, 26), (26, 40), (25, 70, 180), -1)
            cv2.line(drawing, (25, 31), endpoint, (30, 220, 40), 2)
            drawings.append(drawing)
        path = CameraPath.from_positions([[0, 0], [4, 0], [8, 0]])
        frames = np.stack([cv2.warpAffine(frame, matrix[:2], (80, 64), flags=cv2.INTER_CUBIC,
                                         borderMode=cv2.BORDER_REFLECT_101)
                           for frame, matrix in zip(drawings, path.matrices)])
        renderer = LayeredRenderer(frames, path, np.zeros(frames.shape[:3], bool))
        result = renderer.render(1.75)
        expected = cv2.warpAffine(drawings[1], np.float32([[1, 0, 7], [0, 1, 0]]), (80, 64))
        future = cv2.warpAffine(drawings[2], np.float32([[1, 0, 7], [0, 1, 0]]), (80, 64))
        np.testing.assert_allclose(result[:, 12:70], expected[:, 12:70], atol=1e-5)
        self.assertGreater(float(np.abs(result[:, 12:70] - future[:, 12:70]).sum()), 1000)
        np.testing.assert_array_equal(renderer.render(2), frames[2])

    def test_border_extension_cannot_introduce_a_future_drawing(self):
        for screen_held in (False, True):
            with self.subTest(screen_held=screen_held):
                frames = np.full((2, 64, 80, 3), 100, np.float32)
                frames[1, 20:40, :12] = (0, 0, 240)
                masks = np.zeros(frames.shape[:3], bool)
                masks[1, 20:40, :12] = screen_held
                path = CameraPath.from_positions([[0, 0], [8, 0]])
                renderer = LayeredRenderer(frames, path, masks)
                output, info = renderer.render(0.75, return_info=True)
                np.testing.assert_allclose(output, 100, atol=2e-5)
                self.assertGreater(info['unobserved_border_pixels'], 0)
                self.assertGreater(info['inferred_pixels'], 0)
                np.testing.assert_array_equal(renderer.render(1), frames[1])

    def test_cubic_border_ringing_is_not_valid_observation(self):
        transform = np.array([[1, 0, .4], [0, 1, 0], [0, 0, 1]], float)
        all_valid = np.ones((16, 24), bool)
        values = warp_image(np.full(all_valid.shape, 100, np.float32), transform)
        rounded = warp_image(all_valid.astype(np.uint8), transform) > .999
        overshooting = warp_image(all_valid.astype(np.float32), transform) > .999
        self.assertTrue(rounded[8, 0])
        self.assertTrue(overshooting[8, 1])
        self.assertGreater(abs(float(values[8, 0]) - 100), 30)
        self.assertGreater(abs(float(values[8, 1]) - 100), 5)
        valid = warp_validity(all_valid, transform)
        self.assertFalse(valid[8, 0])
        self.assertFalse(valid[8, 1])
        self.assertTrue(valid[8, 8])
        np.testing.assert_allclose(values[valid], 100, atol=2e-5)

    def test_donor_footprint_cannot_reach_into_a_masked_pixel(self):
        valid = np.ones((16, 24), bool)
        valid[:, 12] = False
        source = np.full((16, 24), 100, np.float32)
        source[:, 12] = 240
        transform = np.array([[1, 0, .4], [0, 1, 0], [0, 0, 1]], float)
        warped = warp_image(source, transform)
        accepted = warp_validity(valid, transform)
        self.assertTrue(accepted[8, 6])
        np.testing.assert_allclose(warped[accepted], 100, atol=2e-5)

    def test_explicit_donor_world_masks_preserve_default_when_all_true(self):
        frames = np.full((3, 48, 64, 3), 100, np.float32)
        frames[:, 12:36, 20:44] = (40, 90, 200)
        masks = np.zeros(frames.shape[:3], bool)
        masks[:, 12:36, 20:44] = True
        path = CameraPath.from_positions([[0, 0], [8, 0], [16, 0]])
        default = LayeredRenderer(frames, path, masks)
        explicit = LayeredRenderer(frames, path, masks,
                                   donor_world_masks=np.ones(frames.shape[:3], bool))
        for time in (.5, 1.5):
            np.testing.assert_array_equal(default.render(time), explicit.render(time))
        for index in (0, 1):
            np.testing.assert_array_equal(default.prepare(index).background, explicit.prepare(index).background)
            np.testing.assert_array_equal(default.prepare(index).donor, explicit.prepare(index).donor)
            np.testing.assert_array_equal(default.prepare(index).inferred, explicit.prepare(index).inferred)

    def test_missing_semantic_mask_does_not_certify_a_clean_donor(self):
        frames = np.full((3, 48, 64, 3), 100, np.float32)
        frames[:, 12:36, 20:44] = 200
        actual_screen = np.zeros(frames.shape[:3], bool)
        actual_screen[:, 12:36, 20:44] = True
        masks = actual_screen.copy()
        masks[0] = False
        world = ~actual_screen
        path = CameraPath.from_positions([[0, 0], [8, 0], [16, 0]])
        unchecked = LayeredRenderer(frames, path, masks).prepare(1)
        checked_renderer = LayeredRenderer(frames, path, masks, donor_world_masks=world)
        checked = checked_renderer.prepare(1)
        contaminated = (unchecked.donor == 0) & (unchecked.background[:, :, 0] > 150)
        self.assertGreater(int(contaminated.sum()), 0)
        self.assertFalse(np.any(checked.donor[contaminated] == 0))
        self.assertTrue(checked.inferred[24, 32])
        self.assertEqual(int(checked.donor[24, 32]), -1)
        report = checked_renderer.diagnostics[-1]
        self.assertGreater(report['donor_confidence_rejected_pixels'], 0)
        self.assertGreater(report['inferred_after_donor_confidence_rejection_pixels'], 0)
        for index in range(len(frames)):
            np.testing.assert_array_equal(checked_renderer.render(index), frames[index])

    def test_unknown_donor_pixel_invalidates_its_entire_cubic_footprint(self):
        frames = np.full((2, 32, 48, 3), 100, np.float32)
        frames[1, :, 24] = 240
        masks = np.zeros(frames.shape[:3], bool)
        masks[0, 8:24, 12:36] = True
        frames[0, masks[0]] = 180
        world = np.ones(frames.shape[:3], bool)
        world[1, :, 24] = False
        path = CameraPath.from_positions([[0, 0], [-.4, 0]])
        renderer = LayeredRenderer(frames, path, masks, donor_world_masks=world)
        layer = renderer.prepare(0)
        allowed = warp_validity(world[1], path.matrices[0] @ np.linalg.inv(path.matrices[1]))
        self.assertFalse(np.any((layer.donor == 1) & ~allowed))
        np.testing.assert_allclose(layer.background[layer.donor == 1], 100, atol=1e-5)
        self.assertTrue(layer.inferred[16, 24])

    def test_donor_world_masks_require_boolean_matching_geometry(self):
        frames = np.full((2, 16, 24, 3), 100, np.float32)
        masks = np.zeros(frames.shape[:3], bool)
        path = CameraPath.from_positions([[0, 0], [1, 0]])
        for invalid in (np.ones((1, 16, 24), bool), np.ones(frames.shape[:3], np.float32)):
            with self.subTest(shape=invalid.shape, dtype=str(invalid.dtype)):
                with self.assertRaises(ValueError):
                    LayeredRenderer(frames, path, masks, donor_world_masks=invalid)

    def test_prepare_does_not_label_partial_border_samples_as_donors(self):
        frames = np.full((2, 48, 64, 3), 100, np.float32)
        frames[0, 10:25, :4] = (20, 40, 200)
        masks = np.zeros(frames.shape[:3], bool)
        masks[0, 10:25, :4] = True
        path = CameraPath.from_positions([[0, 0], [-.4, 0]])
        renderer = LayeredRenderer(frames, path, masks)
        layer = renderer.prepare(0)
        self.assertEqual(int(layer.donor[17, 0]), -1)
        self.assertTrue(layer.inferred[17, 0])
        self.assertTrue(np.any(layer.donor == 1))

    def test_opaque_recolor_cannot_be_misread_as_transparency(self):
        yy, xx = np.mgrid[:64, :80]
        background = np.repeat((80 + xx)[:, :, None], 3, axis=2).astype(np.float32)
        masks = np.zeros((4, 64, 80), bool)
        masks[:, 20:44, 20:44] = True
        frames = np.stack([background - 4 * i for i in range(4)])
        for i, frame in enumerate(frames):
            frame[masks[i]] = 180 - 4 * i
        path = CameraPath.from_positions([[4 * i, 0] for i in range(4)])
        renderer = LayeredRenderer(frames, path, masks)
        refined = renderer._temporal_alpha(0, masks[0].astype(np.float32), background,
                                           np.zeros((64, 80), bool))
        self.assertEqual(float(refined[21, 30]), 1.0)
        self.assertEqual(float(refined[30, 30]), 1.0)

    def test_spatial_fill_is_not_counted_as_a_temporal_observation(self):
        frames = np.full((2, 48, 64, 3), 100, np.float32)
        masks = np.zeros(frames.shape[:3], bool)
        masks[:, 8:40, 16:48] = True
        frames[:, 8:40, 16:48] = (20, 40, 200)
        path = CameraPath.from_positions([[0, 0], [0.2, 0]])
        renderer = LayeredRenderer(frames, path, masks)
        layer = renderer.prepare(0)
        self.assertTrue(layer.inferred.any())
        _, info = renderer.render(0.5, return_info=True)
        observed = (layer.donor >= 0) & (layer.donor != 0)
        temporal = warp_image(observed.astype(np.uint8), path.at(0.5), nearest=True) > 0
        expected = int(((layer.alpha < .995) & temporal).sum())
        self.assertEqual(info['temporal_background_pixels'], expected)

    def test_cache_release_does_not_change_later_rendering(self):
        frames = np.full((3, 32, 48, 3), 100, np.float32)
        path = CameraPath.from_positions([[0, 0], [1, 0], [2, 0]])
        renderer = LayeredRenderer(frames, path, np.zeros(frames.shape[:3], bool))
        expected = renderer.render(0.5)
        renderer.prepare(1)
        renderer.release_before(1)
        self.assertNotIn(0, renderer._alpha)
        self.assertNotIn(0, renderer._layers)
        self.assertIn(1, renderer._layers)
        np.testing.assert_array_equal(renderer.render(0.5), expected)

    def test_held_core_still_refines_a_mixed_edge(self):
        yy, xx = np.mgrid[:64, :80]
        background = np.repeat((80 + xx)[:, :, None], 3, axis=2).astype(np.float32)
        masks = np.zeros((4, 64, 80), bool)
        masks[:, 20:44, 20:44] = True
        truth_alpha = masks[0].astype(np.float32)
        truth_alpha[20:22, 20:44] = 0.4
        truth_alpha[42:44, 20:44] = 0.4
        truth_alpha[20:44, 20:22] = 0.4
        truth_alpha[20:44, 42:44] = 0.4
        frames = np.stack([(background - 4 * i) * (1 - truth_alpha[:, :, None])
                           + 180 * truth_alpha[:, :, None] for i in range(4)])
        initial = np.where(truth_alpha == 0.4, 0.8, truth_alpha).astype(np.float32)
        path = CameraPath.from_positions([[4 * i, 0] for i in range(4)])
        renderer = LayeredRenderer(frames, path, masks)
        refined = renderer._temporal_alpha(0, initial, background, np.zeros((64, 80), bool))
        self.assertLess(abs(float(refined[21, 30]) - 0.4), 0.08)
        self.assertEqual(float(refined[30, 30]), 1.0)


if __name__ == "__main__":
    unittest.main()
