import unittest

import numpy as np

from probes.probe_v8_pixel_identifiability import background_evidence, fixed_alpha_profile, scipy_profile


class PixelIdentifiabilityTests(unittest.TestCase):
    def test_random_spd_matches_independent_box_solver(self):
        rng = np.random.default_rng(218)
        for index in range(30):
            basis = rng.normal(size=(3, 3))
            precision = basis.T @ basis + .05*np.eye(3)
            image, background = rng.uniform(0, 255, (2, 9, 3))
            alpha = (0., .25, .5, .75, 1.)[index % 5]
            profile = fixed_alpha_profile(image, background, precision, alpha)
            independent, success = scipy_profile(image, background, precision, alpha)
            self.assertTrue(success)
            np.testing.assert_allclose(profile['premultiplied_bgr'], independent, atol=1e-7, rtol=0)
            p = np.asarray(profile['premultiplied_bgr'])
            self.assertTrue(np.all((p >= 0) & (p <= 255*alpha)))
            residual = p+(1-alpha)*background-image
            direct = np.einsum('ni,ij,nj->', residual, precision, residual)
            self.assertAlmostEqual(profile['weighted_sse_code_squared'], direct, places=7)

    def test_coupled_projection_is_not_channel_clip(self):
        w = np.array([[1, .8, 0], [.8, 1, 0], [0, 0, 1.]])
        result = fixed_alpha_profile([[1.2*255, .2*255, .4*255]], [[0, 0, 0]], w, 1.)
        np.testing.assert_allclose(result['premultiplied_bgr'], 255*np.array([1, .36, .4]), atol=1e-10)

    def test_background_hull_detects_chroma_extrapolation(self):
        background = np.array([[200, 190, 170], [201, 191, 171], [202, 192, 172.]])
        evidence = background_evidence(background, np.array([200, 192, 171.]))
        self.assertFalse(evidence['query_outside_channel_range'])
        self.assertGreater(evidence['convex_hull_distance_l2'], .5)
        self.assertEqual(evidence['maximum_centered_chroma_norm'], 0)

    def test_background_hull_interpolation(self):
        evidence = background_evidence([[20, 20, 20], [40, 40, 40]], [30, 30, 30])
        self.assertLess(evidence['convex_hull_distance_l2'], 1e-8)

    def test_invalid_inputs(self):
        for alpha in (-.01, 1.01, float('nan')):
            with self.assertRaises(ValueError):
                fixed_alpha_profile([[1, 2, 3]], [[1, 2, 3]], np.eye(3), alpha)
        with self.assertRaises(ValueError):
            fixed_alpha_profile([], [], np.eye(3), .5)
        with self.assertRaises(np.linalg.LinAlgError):
            fixed_alpha_profile([[1, 2, 3]], [[1, 2, 3]], np.zeros((3, 3)), .5)


if __name__ == '__main__':
    unittest.main()
