"""Independent source-quadratic and halo controls for the local palette prior."""
from dataclasses import replace
import unittest

import numpy as np

from cadence.local_color_segment import fit_local_color_segment, fit_segment_profile, segment_quadratic
from eval.test_local_color_segment import edge_control


def exact_triangle_minimum(h, g, c):
    vertices = np.array([[0., 0.], [1., 0.], [1., 1.]])
    candidates = [*vertices]
    for first, second in ((0, 1), (0, 2), (1, 2)):
        start, delta = vertices[first], vertices[second]-vertices[first]
        curvature = float(delta@h@delta)
        fraction = np.clip(-float(delta@(h@start+g))/curvature, 0, 1) if curvature > 0 else 0.
        candidates.append(start+fraction*delta)
    if np.linalg.det(h) > 0:
        point = -np.linalg.solve(h, g)
        if 0 <= point[1] <= point[0] <= 1:
            candidates.append(point)
    costs = [float(z@h@z+2*g@z+c) for z in candidates]
    index = int(np.argmin(costs))
    return max(0., costs[index]), candidates[index]


class LocalColorSegmentOracleTests(unittest.TestCase):
    def test_profile_interval_contains_every_feasible_grid_alpha(self):
        rng = np.random.default_rng(461)
        for _ in range(40):
            b = rng.uniform(20, 230, (9, 3))
            first, second = rng.uniform(10, 245, (2, 3))
            alpha, beta = .38, .12
            d = alpha*(first-b)+beta*(second-first)+rng.normal(0, .2, b.shape)
            matrix = rng.normal(size=(3, 3))
            w = matrix.T@matrix+.1*np.eye(3)
            bc, dc = b-b.mean(0), d-d.mean(0)
            quadratic = segment_quadratic(len(b), b.mean(0), d.mean(0),
                np.einsum('ni,ij,nj->', bc, w, bc), np.einsum('ni,ij,nj->', dc, w, dc),
                np.einsum('ni,ij,nj->', bc, w, dc), w, first, second)
            minimum, point = exact_triangle_minimum(*quadratic)
            ceiling = minimum+200
            actual = fit_segment_profile(quadratic, ceiling)
            self.assertIn(actual['status'], ('compatible', 'unresolved_solver'), actual)
            self.assertLessEqual(abs(actual['cost']-minimum), 1e-5)
            if actual['status'] == 'unresolved_solver':
                np.testing.assert_array_equal(actual['interval'], [0., 1.])
            lower, upper = actual['interval']
            for a in np.linspace(0, 1, 401):
                betas = np.linspace(0, a, 101)
                residual = a*(first-b)[None]+betas[:, None, None]*(second-first)-d
                costs = np.einsum('tni,ij,tnj->t', residual, w, residual)
                if costs.min() <= ceiling:
                    self.assertLessEqual(lower, a+1e-12)
                    self.assertGreaterEqual(upper, a-1e-12)

    def test_emitted_cost_cap_matches_original_source_rgb(self):
        conditioned, observations, _, _ = edge_control()
        actual = fit_local_color_segment(conditioned)
        w = conditioned.stats['precision']
        direct = np.zeros(actual.drawing.alpha.shape)
        for observation in observations:
            prediction = actual.drawing.premultiplied.astype(float)+(1-actual.drawing.alpha.astype(float)[..., None])*observation.background
            residual = prediction-observation.image
            direct += np.einsum('...i,ij,...j->...', residual, w, residual)
        np.testing.assert_allclose(direct, actual.diagnostics['emitted_source_cost'], atol=1e-7, rtol=1e-7)
        self.assertTrue((direct <= actual.diagnostics['source_ceiling']+1e-7).all())
        self.assertTrue((actual.drawing.premultiplied.astype(float) <= 255*actual.drawing.alpha.astype(float)[..., None]).all())

    def test_three_pixel_halo_preserves_interior_decisions_and_tie_order(self):
        conditioned, _, _, _ = edge_control()
        fields = ('alpha', 'premultiplied', 'supported', 'observation_count', 'information_ratio')
        def tile(value):
            return np.tile(value, (3, 3)+(1,)*(value.ndim-2))
        full_baseline = replace(conditioned.baseline, **{name: tile(getattr(conditioned.baseline, name)) for name in fields})
        full_stats = conditioned.stats.copy()
        for name in ('count', 'noise_energy_sum', 'mean_b', 'mean_d', 'variance_b', 'variance_d', 'covariance'):
            full_stats[name] = tile(full_stats[name])
        full_stats['shape'] = full_baseline.alpha.shape
        full = replace(conditioned, baseline=full_baseline, stats=full_stats)
        whole_result = fit_local_color_segment(full)
        region = np.s_[3:12, 5:16]
        crop_baseline = replace(full_baseline, **{name: getattr(full_baseline, name)[region].copy() for name in fields})
        cropped_stats = full_stats.copy()
        for name in ('count', 'noise_energy_sum', 'mean_b', 'mean_d', 'variance_b', 'variance_d', 'covariance'):
            cropped_stats[name] = full_stats[name][region].copy()
        cropped_stats['shape'] = crop_baseline.alpha.shape
        crop_result = fit_local_color_segment(replace(full, baseline=crop_baseline, stats=cropped_stats))
        local, global_ = np.s_[3:-3, 3:-3], np.s_[6:9, 8:13]
        for name in ('alpha', 'premultiplied'):
            np.testing.assert_array_equal(getattr(crop_result.drawing, name)[local], getattr(whole_result.drawing, name)[global_])
        for name in ('reasons', 'local_donor_count'):
            np.testing.assert_array_equal(crop_result.diagnostics[name][local], whole_result.diagnostics[name][global_])
        self.assertTrue(crop_result.diagnostics['changed'][local].any())


if __name__ == '__main__':
    unittest.main()
