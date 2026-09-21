"""End-to-end known-answer coverage for the supplied-bound V20 study."""
import unittest
from fractions import Fraction

import numpy as np

from probes.probe_contrast_bounds import PRODUCERS, run_controls
from probes.contrast_physical_model import PhysicalContrastModel


class ContrastBoundControlTests(unittest.TestCase):
    def test_all_declared_controls_and_conditional_decisions(self):
        results = run_controls()
        by_name = {result['name']: result for result in results}
        self.assertEqual(len(results), len(by_name))
        self.assertEqual(len(results), 18)
        self.assertEqual(by_name['shared_grain_contrast']['separate_endpoint_product_interval'], [12., 28.])
        self.assertFalse(by_name['independent_grain_contrast']['proposal']['accepted'])
        self.assertTrue(by_name['shared_grain_contrast']['proposal']['accepted'])
        self.assertFalse(by_name['wrong_supplied_bound_is_not_a_certificate']['actual_truth_in_supplied_family'])
        self.assertFalse(by_name['inconsistent_observations']['interval_available'])

    def test_producers_bind_all_new_numerical_helpers_and_controls(self):
        expected = ('linear_bounds', 'physical_model', 'render_check')
        for suffix in expected:
            self.assertIn('probes/contrast_'+suffix+'.py', PRODUCERS)
            self.assertIn('eval/test_contrast_'+suffix+'.py', PRODUCERS)
        self.assertIn('eval/test_contrast_bound_controls.py', PRODUCERS)

    def test_random_dyadic_physical_witnesses_remain_inside_joint_bounds(self):
        rng = np.random.default_rng(20260912)
        keys = (('art', 'query'), ('art', 'donor'))
        for trial in range(24):
            with self.subTest(trial=trial):
                model = PhysicalContrastModel(keys, bound_provenance='random analytic dyadic witness',
                    nuisance_bounds={name: ([-4.]*3, [4.]*3) for name in ('shared', 'time_mode')})
                values = {}
                noise = {name: rng.integers(-12, 13, size=3)/4 for name in model.nuisances}
                for key in keys:
                    alpha = float(rng.integers(4, 17))/16
                    p = rng.integers(48, 161, size=3)*alpha
                    values[key] = [*p, alpha]
                    for frame in range(3):
                        bg = rng.integers(32, 193, size=3).astype(float)
                        loading = float(frame-1)
                        residual = rng.integers(-4, 5, size=3)/8
                        image = p+(1-alpha)*bg+noise['shared']+loading*noise['time_mode']+residual
                        model.observe(key, bg, image, error_bound=[.5]*3,
                                      nuisance_loadings={'shared': 1., 'time_mode': loading})
                witness = model.witness(values, noise)
                self.assertTrue(model.contains(witness))
                backgrounds = rng.integers(0, 256, size=(2, 3))
                expression = model.contrast(model.composite(keys[0], backgrounds[0]),
                                            model.composite(keys[1], backgrounds[1]))
                bounded = model.bounds(expression)
                self.assertEqual(bounded['status'], 'bounded')
                for channel in range(3):
                    exact = []
                    for side, key in enumerate(keys):
                        p = Fraction.from_float(values[key][channel])
                        alpha = Fraction.from_float(values[key][3])
                        exact.append(p+(1-alpha)*int(backgrounds[side, channel]))
                    truth = exact[0]-exact[1]
                    self.assertLessEqual(Fraction.from_float(float(bounded['lower'][channel])), truth)
                    self.assertGreaterEqual(Fraction.from_float(float(bounded['upper'][channel])), truth)


if __name__ == '__main__':
    unittest.main()
