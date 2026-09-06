"""Fixed tiny controls for a diagnostic projection, not a proposed fitter."""
import unittest

import numpy as np

from probes.audit_v12_chroma_paths import projected_statistics


class ChromaPathDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.axis = np.ones(3)/np.sqrt(3)
        self.chroma = np.array([1., -1., 0.])/np.sqrt(2)
        self.t = np.linspace(-1, 1, 17)[:, None, None]
        self.background = 120+5*self.t*self.axis+2*self.t*self.chroma
        self.alpha = .35
        self.difference = self.alpha*(np.array([60., 150., 100.])-self.background)+3*self.t*self.axis
        self.seen = np.ones((17, 1), bool)

    def fit(self, background=None, difference=None, axis=None, supported=None):
        return projected_statistics(self.background if background is None else background,
            self.difference if difference is None else difference, self.seen,
            self.axis if axis is None else axis, np.ones(1, bool) if supported is None else supported)

    def test_common_channel_noise_cancels_and_missing_support_abstains(self):
        actual = self.fit()
        self.assertTrue(actual['eligible'][0])
        self.assertAlmostEqual(actual['relaxed_alpha'][0], self.alpha, places=12)
        self.assertLess(actual['fitted_chroma_residual_energy'][0], 1e-20)
        self.assertFalse(self.fit(supported=np.zeros(1, bool))['eligible'][0])

    def test_slight_independent_chroma_noise_is_not_discarded(self):
        rng = np.random.default_rng(624)
        noisy = self.difference+.01*rng.normal(size=(17, 1, 1))*self.chroma
        actual = self.fit(difference=noisy)
        self.assertGreater(actual['fitted_chroma_residual_energy'][0], 1e-5)
        self.assertGreater(abs(actual['relaxed_alpha'][0]-self.alpha), 1e-6)

    def test_gray_only_background_variation_is_rank_deficient(self):
        b = 120+5*self.t*self.axis
        d = self.alpha*(np.array([60., 150., 100.])-b)+3*self.t*self.axis
        actual = self.fit(background=b, difference=d)
        self.assertFalse(actual['eligible'][0])
        self.assertTrue(np.isnan(actual['relaxed_alpha'][0]))
        self.assertLessEqual(actual['variance_chroma_background'][0], actual['roundoff_excitation_floor'][0])

    def test_axis_perturbation_can_bias_weak_chroma_despite_a_tiny_fit_residual(self):
        b = 120+.1*self.t*self.chroma
        d = self.alpha*(np.array([60., 150., 100.])-b)+5*self.t*self.axis
        perturbed = self.axis+.01*self.chroma
        perturbed /= np.linalg.norm(perturbed)
        actual = self.fit(background=b, difference=d, axis=perturbed)
        self.assertTrue(actual['eligible'][0])
        self.assertGreater(abs(actual['relaxed_alpha'][0]-self.alpha), .4)
        self.assertLess(actual['fitted_chroma_residual_energy'][0], 1e-18)


if __name__ == '__main__':
    unittest.main()
