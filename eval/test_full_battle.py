import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from probes.render_full_battle import FullRenderer, source_coefficients


class FullBattleTests(unittest.TestCase):
    def fixture(self):
        frames = np.full((4, 20, 30, 3), 30, np.float32)
        masks = np.zeros((4, 1, 20, 30), bool)
        # One held drawing has source registration jitter, then a new drawing.
        for index, x in enumerate([8, 9, 8, 7]):
            masks[index, 0, 7:12, x:x + 5] = True
            frames[index, masks[index, 0]] = [200 if index < 3 else 100, 80, 40]
        cameras = np.repeat(np.eye(3)[None], 4, axis=0)
        observed = np.zeros((4, 1, 2))
        observed[:, 0, 0] = [0, 1, 0, -1]
        desired = observed.copy()
        desired[:, 0, 0] = [0, -1, -2, -3]
        motion = dict(group_names=np.array(['central_human']), observed_position_xy=observed,
                      desired_position_xy=desired)
        return FullRenderer(frames, masks, {}, motion, cameras)

    @staticmethod
    def background(frames, atlas, camera, shape):
        return np.full((*shape, 3), 30, np.float32), np.ones(shape, bool)

    def test_current_donor_registration_removes_held_source_jitter(self):
        renderer = self.fixture()
        with patch('probes.render_full_battle.render_atlas', self.background):
            for time in [0., .5, 1., 1.5, 2.]:
                image, ledger = renderer.render(time)
                weight = image[..., 0] - 30
                center = (weight * np.arange(30)[None]).sum() / weight.sum()
                self.assertAlmostEqual(center, 10 - time)
                self.assertEqual(ledger['renderer'], 'full_shot_layered')
                self.assertFalse(ledger['legacy_video_fallback'])
                self.assertEqual(ledger['layer_donors'], [int(time)])
                if time == 0:
                    self.assertTrue(ledger['placement_collapsed_to_source_warp'])
                elif time == 1:
                    self.assertFalse(ledger['placement_collapsed_to_source_warp'])

    def test_no_ghost_at_old_source_footprint(self):
        renderer = self.fixture()
        with patch('probes.render_full_battle.render_atlas', self.background):
            image, _ = renderer.render(2)
        np.testing.assert_array_equal(image[7:12, 11:13], 30)
        np.testing.assert_array_equal(image[7:12, 6:11], np.broadcast_to([200, 80, 40], (5, 5, 3)))

    def test_erasure_cannot_remove_source_complement_next_to_foreground(self):
        renderer = self.fixture()
        renderer.masks[0, 0, 9, 10] = False
        renderer.frames[0, 9, 10] = [70, 180, 40]
        with patch('probes.render_full_battle.render_atlas', self.background):
            image, _ = renderer.render(0.)
        # A supplied alpha-zero pixel belongs to the retained source complement.
        # Dilating erasure into it creates a dark ring around unmodeled light.
        np.testing.assert_array_equal(image[9, 10], renderer.frames[0, 9, 10])

    def test_drawing_changes_discretely_without_temporal_rgb_blend(self):
        renderer = self.fixture()
        with patch('probes.render_full_battle.render_atlas', self.background):
            before, _ = renderer.render(2.9)
            after, _ = renderer.render(3.)
        self.assertEqual(before[..., 0].max(), 200)
        self.assertEqual(after[..., 0].max(), 100)

    def test_final_exposure_holds_endpoint_without_old_frame_bypass(self):
        renderer = self.fixture()
        with patch('probes.render_full_battle.render_atlas', self.background):
            start, _ = renderer.render(3.)
            tail, ledger = renderer.render(3.99)
        np.testing.assert_array_equal(start, tail)
        self.assertEqual(ledger['source'], 3)
        with self.assertRaises(ValueError):
            renderer.render(4.)

    def test_missing_matte_cannot_silently_change_method(self):
        renderer = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            renderer.matte_directory = Path(directory)
            with self.assertRaisesRegex(ValueError, 'silently fall back'):
                renderer.prepare(0)

    def test_invalid_mixed_source_is_unmixed_not_added_to_background(self):
        image = np.full((4, 4, 3), 20, np.float32)
        alpha = np.full((4, 4), .25, np.float32)
        alpha[0, 0], alpha[0, 1] = 0, 1
        background = np.full_like(image, 180)
        observed = np.ones((4, 4), bool)
        with patch('probes.render_full_battle.estimate_foreground_colors',
                   return_value={'offset_ml': alpha[..., None] * image}):
            p, inferred = source_coefficients(image, background, observed, alpha)
        self.assertTrue(inferred[1:, :].all())
        self.assertFalse(inferred[0, :2].any())
        self.assertTrue((p <= 255 * alpha[..., None]).all())
        np.testing.assert_array_equal(p[0, 0], 0)
        np.testing.assert_array_equal(p[0, 1], image[0, 1])

    def test_positive_light_offset_is_not_clipped_to_ordinary_alpha_color(self):
        image = np.full((4, 4, 3), 180, np.float32)
        background = np.full_like(image, 20)
        alpha = np.full((4, 4), .25, np.float32)
        with patch('probes.render_full_battle.estimate_foreground_colors') as estimate:
            p, inferred = source_coefficients(image, background, np.ones((4, 4), bool), alpha)
        estimate.assert_not_called()
        self.assertTrue(inferred.all())
        self.assertTrue((p > 255 * alpha[..., None]).all())
        np.testing.assert_array_equal(p + (1 - alpha[..., None]) * background, image)


if __name__ == '__main__':
    unittest.main()
