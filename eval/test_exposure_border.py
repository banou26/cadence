"""Observed border samples cannot alter retained RGB or ignore redraw witnesses."""
from fractions import Fraction
import unittest

import cv2
import numpy as np

from cadence.camera import CameraPath
from cadence.exposure_border import ObservedBorderExtension
from probes.render_exposure_control import relative_transform, render_exposure


def fixture(count=9, *, noise=0.):
    h, w, step = 40, 64, 4
    rng = np.random.default_rng(117)
    painting = rng.uniform(50, 210, (h, w + step * (count + 1), 3)).astype(np.float32)
    painting = cv2.GaussianBlur(painting, (5, 5), 1)
    frames = []
    for index in range(count):
        pixels = painting[:, index * step:index * step + w].copy()
        pixels += rng.normal(0, noise, pixels.shape)
        frames.append(np.clip(np.rint(pixels * 257), 0, 65535).astype(np.uint16))
    camera = CameraPath.from_positions([[-index * step, 0] for index in range(count)])
    return frames, camera, painting


def render(helper, frames, camera, time=Fraction(1, 2)):
    donor, matrix = relative_transform(camera, time)
    base, valid = render_exposure(frames[donor], matrix)
    return helper.render(time, base, valid), base, valid


class ExposureBorderTests(unittest.TestCase):
    def test_static_painting_border_is_recovered_from_observed_original_donor(self):
        frames, camera, painting = fixture()
        result, base, valid = render(ObservedBorderExtension(frames, camera), frames, camera)
        self.assertTrue(result.filled[4:-4, -2:].all())
        expected = np.rint(painting[:, 2:66]).astype(np.uint8)
        np.testing.assert_array_equal(result.image[result.filled], expected[result.filled])
        np.testing.assert_array_equal(result.image[valid], base[valid])
        self.assertTrue(result.diagnostics['future_donors_used'])
        self.assertFalse(result.diagnostics['unobserved_drawing_identity_proven'])

    def test_source_pixel_values_and_unknown_output_pixels_are_untouched(self):
        frames, camera, _ = fixture(count=2)
        result, base, valid = render(ObservedBorderExtension(frames, camera), frames, camera)
        self.assertFalse(result.filled.any())
        np.testing.assert_array_equal(result.image, base)
        self.assertEqual(result.diagnostics['unresolved_pixels'], int((~valid).sum()))

    def test_spaced_donors_are_distinct_and_have_required_separation(self):
        frames, camera, _ = fixture()
        helper = ObservedBorderExtension(frames, camera)
        for index in range(len(frames)):
            donors = helper.prepare(index).diagnostics['donor_indices']
            self.assertNotIn(index, donors)
            self.assertEqual(len(donors), len(set(donors)))
            self.assertTrue(all(abs(a - b) >= 2 for i, a in enumerate(donors) for b in donors[i + 1:]))

    def test_an_intervening_redraw_vetoes_even_when_other_donors_agree(self):
        frames, camera, _ = fixture()
        # Donor 3 contradicts the same world locations observed in donors 1 and 5.
        frames[3][10:30, 50:57] = (0, 0, 65535)
        result, _, _ = render(ObservedBorderExtension(frames, camera), frames, camera)
        self.assertFalse(result.filled[12:28, -2:].any())
        self.assertTrue(result.filled[4:7, -2:].all())

    def test_current_edge_redraw_cannot_be_overruled_by_identical_future_frames(self):
        frames, camera, _ = fixture()
        frames[0][10:30, -7:] = (65535, 0, 0)
        result, _, _ = render(ObservedBorderExtension(frames, camera), frames, camera)
        self.assertFalse(result.filled[12:28, -2:].any())

    def test_redraw_at_offset_omitted_by_spaced_support_still_vetoes(self):
        frames, camera, _ = fixture()
        frames[2][10:30, 54:60] = (0, 65535, 0)
        helper = ObservedBorderExtension(frames, camera)
        prepared = helper.prepare(0)
        self.assertNotIn(2, prepared.diagnostics['donor_indices'])
        self.assertIn(2, prepared.diagnostics['contradiction_witness_indices'])
        result, _, _ = render(helper, frames, camera)
        self.assertFalse(result.filled[12:28, -2:].any())

    def test_correlated_noise_does_not_require_exact_pixel_equality(self):
        frames, camera, _ = fixture(noise=.65)
        result, _, _ = render(ObservedBorderExtension(frames, camera), frames, camera)
        self.assertGreater(result.filled[4:-4, -2:].mean(), .9)

    def test_known_full_frame_and_integer_endpoints_do_not_consult_donors(self):
        frames, camera, _ = fixture()
        helper = ObservedBorderExtension(frames, camera)
        for time in (Fraction(0), Fraction(3), Fraction(8)):
            result, base, valid = render(helper, frames, camera, time)
            self.assertTrue(valid.all())
            self.assertFalse(result.filled.any())
            self.assertFalse((result.donors >= 0).any())
            np.testing.assert_array_equal(result.image, base)
        self.assertFalse(helper._prepared)

    def test_unseen_drawing_identity_is_not_claimed_from_repeated_future_observations(self):
        frames, camera, _ = fixture()
        # Two latent scenes can differ before an offscreen drawing is first seen.
        # The observations cannot distinguish them; the result must stay conditional.
        helper = ObservedBorderExtension(frames, camera)
        result, _, _ = render(helper, frames, camera)
        self.assertTrue(result.diagnostics['conditional_static_continuation'])
        self.assertFalse(result.diagnostics['unobserved_drawing_identity_proven'])
        self.assertTrue((result.donors[result.filled] > 0).all())

    def test_frames_and_base_are_not_mutated(self):
        frames, camera, _ = fixture()
        before = [frame.copy() for frame in frames]
        helper = ObservedBorderExtension(frames, camera)
        result, base, valid = render(helper, frames, camera)
        for frame, expected in zip(frames, before):
            np.testing.assert_array_equal(frame, expected)
        np.testing.assert_array_equal(result.image[valid], base[valid])
        self.assertFalse((result.filled & valid).any())

    def test_invalid_input_geometry_and_rates_fail(self):
        frames, camera, _ = fixture()
        with self.assertRaises(ValueError):
            ObservedBorderExtension([frame.astype(np.float32) for frame in frames], camera)
        with self.assertRaises(ValueError):
            ObservedBorderExtension(frames, camera, min_donors=1)
        helper = ObservedBorderExtension(frames, camera)
        with self.assertRaises(ValueError):
            helper.prepare(-1)
        with self.assertRaises(ValueError):
            helper.render(Fraction(-1), np.zeros((40, 64, 3), np.uint8), np.ones((40, 64), bool))


if __name__ == '__main__':
    unittest.main()
