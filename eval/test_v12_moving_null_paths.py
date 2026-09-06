"""Moving-path versus fixed-screen dependence and transport-mismatch controls."""
from dataclasses import replace
import json
import unittest

import numpy as np

from cadence.endpoint_noise_diagnostic import NoiseTrajectoryControls, diagnose_endpoint_noise
from cadence.inverse_drawing import CompositeObservation
from cadence.screen_grain_conditioning import conditional_operator
from probes.probe_v12_moving_null_paths import collect_moving_null_paths


def spatial_control(*, travels_with_canvas=False, covered_shift=0.):
    observations = []
    yy, xx = np.indices((32, 64))
    for i in range(12):
        background = np.broadcast_to(np.array([100., 140., 80.])
            +.5*np.cos(2*np.pi*i/12)*np.array([1., -1., 0.]), (32, 64, 3)).copy()
        residual = 2*np.sin(2*np.pi*(xx-(i if travels_with_canvas else 0))/12)
        image = background+residual[..., None]
        image[16:24, 16+i:24+i] += covered_shift
        matrix = np.eye(3)
        matrix[:2, 2] = [16+i, 16]
        observations.append(CompositeObservation(i, 'a', i/24, image, background, matrix, np.ones((32, 64), bool)))
    return observations


def collect(observations, *, conditioning=None, ids=range(12), offsets=None):
    offsets = np.array([[i, -14] for i in range(12)]) if offsets is None else offsets
    return collect_moving_null_paths(observations, (8, 8), (2, 2), offsets, ids,
        outside_known=True, conditioning=conditioning)


def summary_for(controls, observations, *, image=None):
    backgrounds = np.asarray([o.background[4, 18].astype(float) for o in observations])
    return diagnose_endpoint_noise(backgrounds+controls.residuals[0] if image is None else image,
        backgrounds, controls, source_ids=range(12), precision=np.eye(3))


class MovingNullPathsTests(unittest.TestCase):
    def test_matching_moving_path_changes_fitted_mean_gain_despite_equal_marginals(self):
        observations = spatial_control()
        moving, record = collect(observations)
        fixed_values = np.asarray([[o.image[4, 18+k].astype(float)-o.background[4, 18+k]
            for o in observations] for k in range(12)])
        fixed = NoiseTrajectoryControls(fixed_values, tuple(range(12)), 'deliberately mismatched fixed-screen comparison')
        np.testing.assert_allclose(np.mean(np.sum(moving.residuals**2, axis=(1, 2))),
            np.mean(np.sum(fixed.residuals**2, axis=(1, 2))), atol=1e-3)
        a, b = summary_for(moving, observations), summary_for(fixed, observations)
        self.assertLess(a['fitted_mean_nuisance_gain']['maximum'], 1e-9)
        self.assertAlmostEqual(b['fitted_mean_nuisance_gain']['mean'], 72., delta=1e-3)
        self.assertLess(a['transparent_null_opaque_advantage']['maximum'], -2.9)
        self.assertGreater(b['transparent_null_opaque_advantage']['maximum'], 140)
        self.assertEqual(record['complete_paths'], 12)
        self.assertFalse(record['fixed_screen_covariance_substituted'])
        json.dumps(record, allow_nan=False)

    def test_persistent_structure_moving_with_canvas_survives_path_matching(self):
        observations = spatial_control(travels_with_canvas=True)
        controls, _ = collect(observations)
        report = summary_for(controls, observations)
        self.assertAlmostEqual(report['fitted_mean_nuisance_gain']['mean'], 72., delta=1e-3)
        self.assertGreater(report['transparent_null_opaque_advantage']['maximum'], 140)
        self.assertIsNone(report['opacity_decision'])
        self.assertFalse(report['calibrated_probability_bound'])

    def test_covered_only_persistent_change_does_not_change_null_controls(self):
        original, changed = spatial_control(), spatial_control(covered_shift=1.)
        first, _ = collect(original)
        second, record = collect(changed)
        np.testing.assert_array_equal(first.residuals, second.residuals)
        b = np.asarray([o.background[4, 18].astype(float) for o in original])
        # Same calibrated exterior paths are compatible with an unmodeled
        # persistent +1 residual restricted to the covered material region.
        report = summary_for(first, original, image=b+1)
        self.assertTrue(report['source_advantage_above_empirical_null_max'])
        self.assertGreater(report['opaque_advantage'], 32.9)
        self.assertIsNone(report['opacity_decision'])
        self.assertFalse(record['covered_residuals_used_as_noise'])

    def test_frozen_conditioner_is_evaluated_on_actual_translated_null_donors(self):
        observations = spatial_control()
        covariance = np.tile(np.eye(3), (12, 12))*4
        rows = {}
        for i in range(1, 12):
            operator, _ = conditional_operator(covariance, np.arange(3), np.arange(3*i, 3*i+3), .01)
            rows[i] = dict(observed_source_ids=[0], operator=operator,
                mean_query=np.zeros(3), mean_observed=np.zeros(3))
        controls, record = collect(observations, conditioning=rows, ids=range(1, 12))
        self.assertTrue(record['conditioning_applied'])
        self.assertLess(np.max(np.abs(controls.residuals)), .0001)
        self.assertFalse(record['fixed_screen_covariance_substituted'])

    def test_query_null_is_insufficient_if_a_conditioning_donor_is_covered(self):
        observations = spatial_control()
        rows = {i: dict(observed_source_ids=[0], operator=np.eye(3),
            mean_query=np.zeros(3), mean_observed=np.zeros(3)) for i in (4, 5)}
        controls, record = collect(observations, conditioning=rows, ids=(4, 5),
            offsets=np.array([[-4, 0], [-5, 0]]))
        self.assertIsNone(controls)
        self.assertTrue(np.all(np.asarray(record['invalid_codes']) == 8))
        self.assertEqual(record['complete_paths'], 0)

    def test_visibility_and_geometry_drop_entire_paths_not_individual_times(self):
        observations = spatial_control()
        visible = observations[5].unoccluded.copy()
        visible[4, 23] = False
        observations[5] = replace(observations[5], unoccluded=visible)
        controls, record = collect(observations)
        self.assertEqual(record['complete_paths'], 11)
        self.assertEqual(controls.residuals.shape, (11, 12, 3))
        self.assertEqual(record['invalid_codes'][0][5], 4)
        _, bad = collect(observations, offsets=np.array([[0, 0], [-100, 0]]))
        self.assertEqual(bad['complete_paths'], 0)
        with self.assertRaises(ValueError):
            collect_moving_null_paths(observations, (8, 8), (2, 2), np.array([[0, -14], [1, -14]]), range(12))


if __name__ == '__main__':
    unittest.main()
