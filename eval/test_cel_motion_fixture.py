"""Independent exposure, placement, and occlusion controls for moving cels."""
import unittest

import numpy as np

from eval.cel_motion_fixture import CelMotionConfig, CelMotionFixture
from eval.layered_fixture import FixtureConfig, LayeredFixture


class CelMotionFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = CelMotionFixture(CelMotionConfig(width=320, height=192, nframes=25))

    def test_artwork_is_held_on_independent_twos_and_threes(self):
        fixture = self.fixture
        self.assertEqual(fixture.drawing_index('rear', 1.999999), 0)
        self.assertEqual(fixture.drawing_index('rear', 2), 1)
        self.assertEqual(fixture.drawing_index('front', 2.999999), 0)
        self.assertEqual(fixture.drawing_index('front', 3), 1)

    def test_exact_repeated_artwork_still_has_continuous_independent_motion(self):
        fixture = self.fixture
        for name in fixture.depth_order:
            self.assertEqual(fixture.drawing_index(name, 0), fixture.drawing_index(name, 1))
            matrices = [fixture.placement(name, t) for t in (0, .4, .8, 1)]
            self.assertGreater(np.linalg.norm(matrices[-1][:2, 2] - matrices[0][:2, 2]), 1)
            np.testing.assert_allclose(matrices[1][:2, 2],
                                       .6 * matrices[0][:2, 2] + .4 * matrices[-1][:2, 2])
        rear = fixture.placement('rear', 1)[0, 2] - fixture.placement('rear', 0)[0, 2]
        front = fixture.placement('front', 1)[0, 2] - fixture.placement('front', 0)[0, 2]
        self.assertGreater(rear, 0)
        self.assertLess(front, 0)
        self.assertGreater(np.max(np.abs(fixture.source_frames[1] - fixture.source_frames[0])), 20)

    def test_held_placement_control_is_wrong_inside_unchanged_exposure(self):
        fixture = self.fixture
        truth = fixture.render(.8)
        wrong = fixture.composite(.8, mode='held-placement')[0]
        error = np.abs(wrong - truth.image).max(axis=2)
        self.assertGreater((error > 10).sum(), 100)
        self.assertFalse(truth.redraw_mask.any())

    def test_drawing_blend_control_invents_artwork_before_exposure_change(self):
        fixture = self.fixture
        truth = fixture.render(1.8)
        wrong = fixture.composite(1.8, mode='drawing-blend')[0]
        self.assertGreater(truth.redraw_mask.sum(), 100)
        self.assertGreater(np.abs(wrong - truth.image)[truth.redraw_mask].mean(), 5)
        np.testing.assert_array_equal(fixture.composite(1, mode='drawing-blend')[0], fixture.render(1).image)

    def test_explicit_depth_order_matters_where_characters_cross(self):
        fixture = self.fixture
        overlap = [(fixture.render(t).layer_alpha['rear'] * fixture.render(t).layer_alpha['front']).sum()
                   for t in fixture.source_times]
        time = float(np.argmax(overlap))
        self.assertGreater(max(overlap), 100)
        truth = fixture.render(time)
        reversed_image = fixture.composite(time, reverse_depth=True)[0]
        self.assertGreater(np.max(np.abs(truth.image - reversed_image)), 20)
        np.testing.assert_allclose(truth.visible_alpha['rear'],
                                   truth.layer_alpha['rear'] * (1 - truth.layer_alpha['front']))

    def test_optional_rotation_scale_do_not_change_exposure_schedule(self):
        fixture = CelMotionFixture(CelMotionConfig(width=320, height=192, nframes=13, similarity=True))
        for name in fixture.depth_order:
            first, later = fixture.placement(name, 0), fixture.placement(name, 4.5)
            self.assertFalse(np.allclose(first[:2, :2], later[:2, :2]))
            self.assertEqual(fixture.drawing_index(name, 1), 0)

    def test_sprite_accessor_returns_artwork_copies_without_truth_mutation(self):
        fixture = LayeredFixture(FixtureConfig(nframes=2, noise_sigma=0))
        original = fixture.render(0).image.copy()
        pixels, alpha = fixture.sprite_asset('world', 0)
        pixels[:] = 0
        alpha[:] = 0
        self.assertGreater(fixture.sprite_asset('world', 0)[0].max(), 0)
        np.testing.assert_array_equal(fixture.render(0).image, original)


if __name__ == '__main__':
    unittest.main()
