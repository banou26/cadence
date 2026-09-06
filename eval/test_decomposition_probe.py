"""Independent source reconstruction and negative controls for the first recovery stage."""
from dataclasses import replace
import unittest

import numpy as np

from eval.decomposition_fixture import make_decomposition_suite
from probes.probe_decomposition import (composite_for_evaluation, observed_drawing,
                                        reconstruction_score, recover_fixture_inputs)


class DecompositionProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = make_decomposition_suite()[0]
        cls.recovered = recover_fixture_inputs(cls.case.observations, .01)

    def test_all_original_frames_reconstruct_without_original_image_bypass(self):
        observations = self.case.observations
        for index, time in enumerate(observations.times):
            sample = self.recovered[observations.drawing_ids[index]].render(
                observations.local_to_screen[index], observations.frames.shape[1:3], require_complete=False)
            image, known = composite_for_evaluation(sample, self.case.truth.layers_at(time))
            self.assertTrue(known.all())
            np.testing.assert_array_equal(image, observations.frames[index])

    def test_recovery_adapter_does_not_need_truth_object(self):
        drawings = recover_fixture_inputs(self.case.observations, .01)
        self.assertEqual(set(drawings), {'a', 'b'})
        for name, drawing in drawings.items():
            thin = self.case.truth.thin_appendage[name]
            never = self.case.truth.never_observed_foreground[name]
            self.assertTrue((drawing.known & drawing.opaque)[thin].all())
            self.assertFalse(drawing.known[never].any())

    def test_wrong_transparency_fails_original_reconstruction(self):
        observations = self.case.observations
        broken = replace(observations, visible_opaque=np.zeros_like(observations.visible_opaque),
                          confirmed_transparent=observations.visible_opaque | observations.confirmed_transparent)
        drawings = recover_fixture_inputs(broken, .01)
        failures = 0
        for index, time in enumerate(observations.times):
            sample = drawings[observations.drawing_ids[index]].render(
                observations.local_to_screen[index], observations.frames.shape[1:3], require_complete=False)
            candidate, known = composite_for_evaluation(sample, self.case.truth.layers_at(time))
            failures += reconstruction_score(observations.frames[index], candidate, known,
                                               tolerance=.01)['pixels_over_tolerance']
        self.assertGreater(failures, 1000)

    def test_all_unknown_cannot_pass_from_empty_error_denominator(self):
        image = np.zeros((4, 5, 3), np.float32)
        score = reconstruction_score(image, image, np.zeros((4, 5), bool), tolerance=0)
        self.assertEqual(score['unknown_pixels'], 20)
        self.assertIsNone(score['maximum_known_error'])
        self.assertFalse(score['within_declared_tolerance'])

    def test_known_error_is_not_hidden_as_noise(self):
        image = np.zeros((4, 5, 3), np.float32)
        other = image.copy()
        other[1, 2] = 5
        score = reconstruction_score(image, other, np.ones((4, 5), bool), tolerance=1)
        self.assertEqual(score['pixels_over_tolerance'], 1)
        self.assertFalse(score['within_declared_tolerance'])

    def test_exposure_boundary_is_discrete_and_no_extrapolation(self):
        observations = self.case.observations
        boundary = observations.times[6]
        self.assertEqual(observed_drawing(observations, np.nextafter(boundary, 0))[1], 'a')
        self.assertEqual(observed_drawing(observations, boundary)[1], 'b')
        for time in (-1, 3, np.nan):
            with self.assertRaises(ValueError):
                observed_drawing(observations, time)


if __name__ == '__main__':
    unittest.main()
