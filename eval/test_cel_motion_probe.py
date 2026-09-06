"""Supplied cel layers reproduce a separately implemented moving-drawing oracle."""
import unittest

import numpy as np

from eval.cel_motion_fixture import CelMotionConfig, CelMotionFixture
from probes.probe_cel_motion import make_renderer


class CelMotionProbeTests(unittest.TestCase):
    def test_translation_matches_independent_truth_across_exposures(self):
        fixture = CelMotionFixture(CelMotionConfig(width=320, height=192, nframes=13))
        renderer = make_renderer(fixture)
        for time in fixture.output_times:
            truth, candidate = fixture.render(time), renderer.render(time)
            np.testing.assert_array_equal(candidate.image, truth.image)
            self.assertTrue(candidate.known.all())
            self.assertEqual(candidate.drawing_indices, (0, truth.drawings['rear'], truth.drawings['front']))

    def test_similarity_matches_independent_truth_across_exposures(self):
        fixture = CelMotionFixture(CelMotionConfig(width=320, height=192, nframes=13, similarity=True))
        renderer = make_renderer(fixture)
        for time in fixture.output_times:
            np.testing.assert_array_equal(renderer.render(time).image, fixture.render(time).image)

    def test_adapter_does_not_consume_oracle_composite_or_source_pixels(self):
        fixture = CelMotionFixture(CelMotionConfig(width=320, height=192, nframes=13))
        truth = fixture.render(.8).image.copy()
        fixture.source_frames[:] = 0
        fixture.render = lambda time: (_ for _ in ()).throw(AssertionError('truth must not be read by adapter'))
        renderer = make_renderer(fixture)
        np.testing.assert_array_equal(renderer.render(.8).image, truth)


if __name__ == '__main__':
    unittest.main()
