import unittest

import cv2
import numpy as np

from cadence.cohort_matte import CohortMatteConfig, fit_cohort_matte


def fixture(noise=0., redraw=False):
    rng = np.random.default_rng(1431)
    height, width = 56, 76
    alpha = np.zeros((height, width), np.float32)
    alpha[12:45, 17:52] = 1
    alpha[10:12, 25:27] = 1  # Thin extension outside the coarse mask.
    alpha[8:11, 26:27] = 1
    alpha[11, 17:52] = .5
    alpha[45, 17:52] = .3
    backgrounds = rng.uniform(20, 190, (5, height, width, 3)).astype(np.float32)
    foreground = np.full((height, width, 3), [75, 115, 155], np.float32)
    images = alpha[None, ..., None] * foreground + (1-alpha[None, ..., None]) * backgrounds
    images += rng.normal(0, noise, images.shape).astype(np.float32)
    if redraw:
        images[2, 16:22, 25:32] += 25
    mask = np.zeros((height, width), bool)
    mask[13:44, 18:51] = True
    masks = np.repeat(mask[None], 5, axis=0)
    valid = np.ones((5, height, width), bool)
    return images, backgrounds, valid, masks, alpha


class CohortMatteTests(unittest.TestCase):
    def test_recovers_boundary_and_single_pixel_extension(self):
        images, backgrounds, valid, masks, truth = fixture()
        result = fit_cohort_matte(images, backgrounds, valid, masks)
        self.assertTrue(result.known[8:12, 26].all())
        np.testing.assert_array_equal(result.alpha[8:11, 26], 1)
        support = truth > 0
        self.assertTrue(result.known[support].all())
        np.testing.assert_allclose(result.alpha[support], truth[support], atol=2e-6)
        self.assertEqual(int(((truth == 0) & (np.nan_to_num(result.alpha) > .01)).sum()), 0)

    def test_noise_does_not_change_opaque_core(self):
        images, backgrounds, valid, masks, truth = fixture(noise=.4)
        before = images.copy()
        result = fit_cohort_matte(images, backgrounds, valid, masks)
        self.assertGreater(result.opaque_core.sum(), 300)
        np.testing.assert_array_equal(result.alpha[result.opaque_core], 1)
        np.testing.assert_array_equal(images, before)
        edge = (truth > 0) & (truth < 1) & result.measured
        self.assertGreater(edge.sum(), 50)
        self.assertLess(np.abs(result.alpha[edge]-truth[edge]).mean(), .015)

    def test_missing_background_never_extends_outline(self):
        images, backgrounds, valid, masks, truth = fixture()
        valid[1, :13] = False
        result = fit_cohort_matte(images, backgrounds, valid, masks)
        self.assertTrue(result.unknown[8:12, 26].all())
        self.assertTrue(np.isnan(result.alpha[8:12, 26]).all())

    def test_flat_background_is_not_identifiable(self):
        images, backgrounds, valid, masks, truth = fixture()
        backgrounds[:] = backgrounds[:1]
        foreground = np.full_like(backgrounds[0], [75, 115, 155])
        images = truth[None, ..., None]*foreground + (1-truth[None, ..., None])*backgrounds
        result = fit_cohort_matte(images, backgrounds, valid, masks)
        self.assertTrue(np.isnan(result.alpha[8:12, 26]).all())
        self.assertFalse(result.measured[truth > 0].any())
        self.assertTrue(result.opaque_core.any())

    def test_redraw_is_not_a_shared_opaque_core(self):
        images, backgrounds, valid, masks, _ = fixture(redraw=True)
        result = fit_cohort_matte(images, backgrounds, valid, masks)
        self.assertFalse(result.opaque_core[16:22, 25:32].any())
        self.assertFalse(result.measured[16:22, 25:32].any())

    def test_world_control_has_no_foreground_extension(self):
        _, backgrounds, valid, masks, _ = fixture()
        result = fit_cohort_matte(backgrounds.copy(), backgrounds, valid, masks)
        self.assertEqual(result.report['exterior_extension_pixels'], 0)
        self.assertFalse(result.opaque_core.any())
        self.assertTrue((result.alpha[result.known] == 0).all())

    def test_empty_prior_cannot_create_an_unseeded_object(self):
        images, backgrounds, valid, masks, _ = fixture()
        masks[:] = False
        result = fit_cohort_matte(images, backgrounds, valid, masks)
        self.assertEqual(result.report['exterior_extension_pixels'], 0)
        self.assertFalse(result.opaque_core.any())

    def test_disconnected_opaque_distractor_is_not_attached(self):
        images, backgrounds, valid, masks, _ = fixture()
        images[:, 3:5, 60:62] = [70, 100, 125]
        result = fit_cohort_matte(images, backgrounds, valid, masks)
        self.assertTrue(np.isnan(result.alpha[3:5, 60:62]).all())

    def test_additive_offset_is_not_silently_clamped_to_alpha(self):
        images, backgrounds, valid, masks, _ = fixture()
        images[:, 8:13, 17:24] = backgrounds[:, 8:13, 17:24] + 35
        result = fit_cohort_matte(images, backgrounds, valid, masks)
        region = np.s_[8:13, 17:24]
        self.assertTrue(result.transmission_fit_valid[region].all())
        self.assertFalse(result.physical_alpha_compatible[region].any())
        self.assertTrue(np.isnan(result.alpha[region]).all())
        np.testing.assert_allclose(result.q_unconstrained[region], 1, atol=1e-6)
        np.testing.assert_allclose(result.premultiplied_offset[region], 35, atol=5e-5)

    def test_three_source_leave_one_out(self):
        images, backgrounds, valid, masks, truth = fixture()
        result = fit_cohort_matte(images[:3], backgrounds[:3], valid[:3], masks[:3])
        support = (truth > 0) & (truth < 1)
        self.assertTrue(result.measured[support].all())
        np.testing.assert_allclose(result.alpha[support], truth[support], atol=2e-6)

    def test_rejects_geometry_and_nonfinite_input(self):
        images, backgrounds, valid, masks, _ = fixture()
        with self.assertRaises(ValueError):
            fit_cohort_matte(images[:2], backgrounds[:2], valid[:2], masks[:2])
        with self.assertRaises(ValueError):
            fit_cohort_matte(images, backgrounds, valid.astype(np.uint8), masks)
        with self.assertRaises(ValueError):
            fit_cohort_matte(images, backgrounds, valid, masks,
                             config=CohortMatteConfig(source_sigma=float('nan')))
        images[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            fit_cohort_matte(images, backgrounds, valid, masks)


if __name__ == '__main__':
    unittest.main()
