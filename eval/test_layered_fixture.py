"""Controls proving the synthetic evaluator detects actual interpolation errors.

Run with ``./py -m unittest eval.test_layered_fixture``. These tests exercise
known drawing timing and the scoreboard, independently of the reconstruction.
"""

from dataclasses import replace
import unittest

import cv2
import numpy as np

from eval.layered_fixture import FixtureConfig, LayeredFixture, evaluate_outputs, render_baseline


class LayeredFixtureTests(unittest.TestCase):
    """Known-good and deliberately wrong outputs calibrate the public benchmark."""

    @classmethod
    def setUpClass(cls):
        cls.config = FixtureConfig(width=160, height=96, nframes=10, noise_sigma=0)
        cls.fixture = LayeredFixture(cls.config)

    def test_source_instants_and_independent_noise(self):
        clean = self.fixture
        noisy = LayeredFixture(replace(self.config, noise_sigma=1.2))
        repeat = LayeredFixture(replace(self.config, noise_sigma=1.2))
        np.testing.assert_array_equal(noisy.source_frames, repeat.source_frames)
        self.assertGreater(float(np.abs(noisy.source_frames.astype(float) - clean.source_frames).mean()), 100)
        for i in range(self.config.nframes):
            np.testing.assert_array_equal(clean.source_frames[i], clean.render(i).image)
            np.testing.assert_array_equal(clean.render(i).image, noisy.render(i).image)

    def test_drawing_changes_happen_at_exact_timestamps(self):
        before = self.fixture.render(2.999)
        after = self.fixture.render(3.0)
        np.testing.assert_array_equal(self.fixture.render(0).screen_alpha, before.screen_alpha)
        self.assertGreater(float(np.abs(before.screen_alpha - after.screen_alpha).sum()), 10)
        self.assertFalse(self.fixture.render(0.4).pose_change_mask.any())
        self.assertTrue(self.fixture.render(1.6).pose_change_mask.any())
        self.assertTrue(self.fixture.render(2.4).pose_change_mask.any())

    def test_world_drawing_follows_camera_inside_a_hold(self):
        origin = self.fixture.render(0).world_alpha
        target = self.fixture.render(1.6).world_alpha
        matrix = self.fixture.camera_matrix(1.6)
        predicted = cv2.warpAffine(origin, matrix, (self.config.width, self.config.height))
        self.assertLess(float(np.abs(predicted - target).mean()), 0.01)
        self.assertGreater(float(np.abs(origin - target).mean()), 0.01)

    def test_perfect_truth_and_source_copy_score_zero(self):
        fixture = self.fixture
        scores = evaluate_outputs(fixture, fixture.ground_truth(), source_outputs=fixture.source_frames)
        for key in ("all_mae", "background_mae", "foreground_mae", "boundary_mae",
                    "pose_change_mae", "source_reconstruction_mae", "source_reconstruction_max"):
            self.assertEqual(scores[key], 0, key)
        self.assertEqual(scores["psnr_db"], 99)
        for pixels in scores["region_pixels"].values():
            self.assertGreater(pixels, 0)

    def test_shifted_truth_fails_spatial_regions(self):
        fixture = self.fixture
        frames = np.roll(fixture.ground_truth(), 2, axis=2)
        scores = evaluate_outputs(fixture, frames)
        self.assertGreater(scores["background_mae"], 3)
        self.assertGreater(scores["boundary_mae"], 10)
        self.assertGreater(scores["source_reconstruction_max"], 20)

    def test_crossfade_and_flow_corrupt_held_screen_drawing(self):
        fixture = self.fixture
        times = np.array([2.4, 2.8, 5.6, 5.8])
        scores = {mode: evaluate_outputs(fixture, render_baseline(fixture, times, mode), times)
                  for mode in ("hold", "crossfade", "flow")}
        self.assertLess(scores["hold"]["screen_foreground_mae"], 0.001)
        for mode in ("crossfade", "flow"):
            self.assertGreater(scores[mode]["screen_foreground_mae"], 2)
            self.assertGreater(scores[mode]["pose_change_mae"], scores["hold"]["pose_change_mae"])

    def test_nonfinite_or_wrong_shape_cannot_pass(self):
        frames = self.fixture.ground_truth().astype(np.float32) / 257
        with self.assertRaises(ValueError):
            evaluate_outputs(self.fixture, frames[:-1])
        frames[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            evaluate_outputs(self.fixture, frames)

    def test_similarity_and_compression_are_real_perturbations(self):
        fixture = LayeredFixture(replace(self.config, camera="similarity", jpeg_quality=75))
        self.assertGreater(abs(float(fixture.camera_matrix(7)[0, 1])), 0.005)
        self.assertGreater(float(np.abs(fixture.source_frames[4].astype(float)
                                       - fixture.render(4).image).mean()), 100)
        np.testing.assert_allclose(fixture.render(2.4).screen_alpha,
                                   self.fixture.render(2.4).screen_alpha)


if __name__ == "__main__":
    unittest.main()
