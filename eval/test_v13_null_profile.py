import unittest

import numpy as np

from cadence.trajectory_drawing import fit_trajectory_pixel
from probes.probe_v13_null_profile import physical_profiles


class NullProfileTests(unittest.TestCase):
    def test_matches_independent_full_trajectory_kernel(self):
        rng = np.random.default_rng(757)
        b = rng.uniform(30, 220, (9, 3))
        images = rng.uniform(-10, 270, (12, 9, 3))
        matrix = rng.normal(size=(3, 3))
        w = matrix@matrix.T+np.eye(3)
        w *= 3/np.trace(w)
        covariance = np.kron(np.eye(9), np.linalg.inv(w)-.25**2*np.eye(3))
        result = physical_profiles(images, b, w)
        for index, image in enumerate(images):
            exact = fit_trajectory_pixel(image, b, covariance)
            self.assertAlmostEqual(result['alpha'][index], exact.alpha, places=10)
            np.testing.assert_allclose(result['premultiplied'][index], exact.premultiplied, atol=1e-8)
            self.assertAlmostEqual(result['continuous_cost'][index], exact.source_cost, places=7)
            self.assertAlmostEqual(result['null_profile_gain'][index],
                                   exact.transparent_cost-exact.source_cost, places=7)

    def test_persistent_null_noise_can_exceed_old_marginal_cap(self):
        b = np.full((12, 3), 120.)
        images = b[None]+np.array([1., -1.])[:, None, None]
        result = physical_profiles(images, b, np.eye(3))
        noise_energy = 12*3.
        old_cap = .25*noise_energy+4*noise_energy/12
        np.testing.assert_allclose(result['null_profile_gain'], noise_energy, atol=1e-9)
        self.assertTrue((result['null_profile_gain'] > old_cap).all())

    def test_strong_single_pixel_and_fractional_art_remain_distinct_from_null(self):
        b = np.repeat(np.linspace(100, 180, 12)[:, None], 3, axis=1)
        null = physical_profiles(b[None]+np.array([1., -1.])[:, None, None], b, np.eye(3))
        for alpha in (.35, 1.):
            image = alpha*20+(1-alpha)*b
            art = physical_profiles(image[None], b, np.eye(3))
            self.assertAlmostEqual(art['alpha'][0], alpha, places=10)
            self.assertGreater(art['null_profile_gain'][0], null['null_profile_gain'].max())

    def test_source_identical_weak_art_has_no_safe_null_classification(self):
        b = np.full((12, 3), 120.)
        observed = np.full((1, 12, 3), 121.)
        null = physical_profiles(b[None]+1, b, np.eye(3))
        opaque = physical_profiles(observed, b, np.eye(3))
        np.testing.assert_array_equal(null['null_profile_gain'], opaque['null_profile_gain'])

    def test_nonfinite_asymmetric_and_shape_errors_rejected(self):
        b = np.full((12, 3), 120.)
        for image, below, precision in ((b, b, np.eye(3)), (b[None], b, -np.eye(3)),
            (np.full((1, 12, 3), np.nan), b, np.eye(3)), (b[None], b+200, np.eye(3)),
            (b[None], b, np.triu(np.ones((3, 3))))):
            with self.assertRaises(ValueError):
                physical_profiles(image, below, precision)


if __name__ == '__main__':
    unittest.main()
