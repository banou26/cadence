from dataclasses import replace
import json
import unittest

import numpy as np

from cadence.cross_art_integer_drawing import CrossArtAliasConfig, fit_cross_art_integer_drawings, with_alias_budget
from cadence.covariance_integer_drawing import fit_covariance_integer_drawing
from cadence.inverse_drawing import CompositeObservation, InverseConfig
from eval.test_covariance_integer_drawing import calibration as _calibration


def calibration(covariance, source_ids=tuple(range(12))):
    return replace(_calibration(covariance), diagnostics=dict(source_ids=list(source_ids),
        provenance='analytically supplied covariance control over the declared test inputs'))


def observations(*, redraw=False, hidden=False, labels=False):
    shape = (3, 4)
    result = []
    for index in range(12):
        identity = 'a' if index % 2 == 0 else 'b'
        background = np.full((*shape, 3), 30+18*index, np.float32)
        alpha = np.full(shape, .6)
        colors = np.broadcast_to([30., 95., 130.], (*shape, 3)).copy()
        if redraw and identity == 'b':
            colors[1, 1] = [130, 20, 15]
            alpha[1, 2], colors[1, 2] = 0, 0
        image = colors*alpha[..., None]+(1-alpha[..., None])*background
        visible = np.ones(shape, bool)
        if hidden:
            visible[0, 0] = False
        known = np.zeros(shape, bool)
        known[2, 3] = labels
        result.append(CompositeObservation(index, identity, index/24, image, background,
            np.eye(3), visible, known_opaque=known))
    return result


class CrossArtIntegerTests(unittest.TestCase):
    def fit(self, values, **kwargs):
        return fit_cross_art_integer_drawings(lambda: iter(values), (3, 4),
            noise_calibration=calibration(np.full((3, 3), 2.89)), **kwargs)

    def test_shared_art_and_separate_source_costs(self):
        values = observations()
        result = self.fit(values)
        self.assertTrue(result.alias_mask.all())
        self.assertEqual(result.report['source_replay_passes'], 3)
        self.assertEqual(result.report['retained_source_images'], 0)
        precision = np.asarray(result.report['precision'])
        for index, identity in enumerate(('a', 'b')):
            cost = np.zeros((3, 4))
            drawing = result.joint_drawing
            for observation in values:
                if observation.drawing_id != identity:
                    continue
                residual = (drawing.premultiplied.astype(float)+(1-drawing.alpha[..., None].astype(float))
                            *observation.background-observation.image)
                cost += np.einsum('...i,ij,...j->...', residual, precision, residual)
            np.testing.assert_allclose(result.diagnostics['joint_sse'][index], cost, atol=1e-8)
            self.assertFalse(result.drawings[identity].report['solver']['is_original_per_drawing_objective_minimizer'])

    def test_real_redraw_and_single_pixel_toggle_are_not_merged(self):
        result = self.fit(observations(redraw=True))
        for variant in (result, with_alias_budget(result, noise_energy_factor=1.)):
            self.assertFalse(variant.alias_mask[1, 1])
            self.assertFalse(variant.alias_mask[1, 2])
            self.assertTrue(variant.alias_mask[2, 2])
            self.assertEqual(variant.drawings['b'].alpha[1, 2], variant.baseline_drawings['b'].alpha[1, 2])

    def test_hidden_pixels_stay_unsupported(self):
        result = self.fit(observations(hidden=True))
        self.assertFalse(result.alias_mask[0, 0])
        for identity in ('a', 'b'):
            self.assertFalse(result.drawings[identity].supported[0, 0])
            for name in ('supported', 'observation_count', 'information_ratio'):
                np.testing.assert_array_equal(getattr(result.drawings[identity], name),
                                              getattr(result.baseline_drawings[identity], name))

    def test_fewer_than_three_views_are_not_promoted_and_sources_are_unchanged(self):
        values = observations()[:4]
        original = [(item.image.tobytes(), item.background.tobytes(), item.local_to_screen.tobytes())
                    for item in values]
        result = self.fit(values)
        self.assertFalse(result.alias_mask.any())
        self.assertTrue(np.all(result.diagnostics['reason_code'] & 1))
        self.assertEqual(original, [(item.image.tobytes(), item.background.tobytes(), item.local_to_screen.tobytes())
                                    for item in values])

    def test_zero_noise_reuses_original_arrays_and_certificate_exactly(self):
        values = observations(redraw=True)
        result = fit_cross_art_integer_drawings(lambda: iter(values), (3, 4), noise_calibration=calibration(np.zeros((3, 3))))
        self.assertIsNone(result.joint_drawing)
        self.assertFalse(result.alias_mask.any())
        for identity in ('a', 'b'):
            self.assertIs(result.drawings[identity], result.baseline_drawings[identity])
            independent = fit_covariance_integer_drawing((o for o in values if o.drawing_id == identity),
                (3, 4), noise_calibration=calibration(np.zeros((3, 3))))
            for name in ('alpha', 'premultiplied', 'supported', 'information_ratio', 'observation_count'):
                self.assertEqual(getattr(result.drawings[identity], name).tobytes(), getattr(independent, name).tobytes())
            self.assertEqual(result.drawings[identity].report['solver'], independent.report['solver'])

    def test_second_budget_reuses_fits_and_does_not_mutate_first(self):
        result = self.fit(observations())
        alternate = with_alias_budget(result, noise_energy_factor=1.)
        self.assertIs(alternate.joint_drawing, result.joint_drawing)
        self.assertIs(alternate.baseline_drawings, result.baseline_drawings)
        self.assertEqual(result.report['config']['noise_energy_factor'], .25)
        self.assertEqual(alternate.report['config']['noise_energy_factor'], 1.)
        self.assertTrue(np.all(~result.alias_mask | alternate.alias_mask))

    def test_mutating_replay_identity_geometry_or_rgb_rejected(self):
        values = observations()
        for field in ('image', 'local_to_screen', 'drawing_id'):
            calls = [0]
            def factory():
                calls[0] += 1
                changed = list(values)
                if calls[0] >= 2:
                    if field == 'image':
                        changed[0] = replace(changed[0], image=changed[0].image+1)
                    elif field == 'drawing_id':
                        changed[0] = replace(changed[0], drawing_id='b')
                    else:
                        matrix = np.eye(3)
                        matrix[0, 2] = 1
                        changed[0] = replace(changed[0], local_to_screen=matrix)
                return iter(changed)
            with self.assertRaisesRegex(ValueError, 'changed between passes'):
                fit_cross_art_integer_drawings(factory, (3, 4), noise_calibration=calibration(np.ones((3, 3))))

    def test_invalid_ids_geometry_labels_and_chronology(self):
        values = observations()
        for changed in (values[::-1], [values[0], values[0], *values[1:]], observations(labels=True),
                        [replace(values[0], drawing_id='c'), *values[1:]]):
            with self.assertRaises(ValueError):
                self.fit(changed)
        matrix = np.eye(3)
        matrix[0, 2] = .00000000001
        with self.assertRaises(ValueError):
            self.fit([replace(values[0], local_to_screen=matrix), *values[1:]])
        first = values[0]
        cropped = replace(first, image=first.image[:, :3], background=first.background[:, :3],
            unoccluded=first.unoccluded[:, :3], known_opaque=first.known_opaque[:, :3],
            known_transparent=first.known_transparent[:, :3])
        with self.assertRaisesRegex(ValueError, 'one shape across identities'):
            self.fit([cropped, *values[1:]])
        for bad in (float('nan'), -1, True):
            with self.assertRaises(ValueError):
                CrossArtAliasConfig(noise_energy_factor=bad)
        with self.assertRaises(ValueError):
            CrossArtAliasConfig(minimum_views=2)

    def test_numpy_config_scalars_serialize_as_builtin_values(self):
        settings = CrossArtAliasConfig(minimum_views=np.int64(3), noise_energy_factor=np.float32(.25))
        self.assertIs(type(settings.minimum_views), int)
        self.assertIs(type(settings.noise_energy_factor), float)
        result = self.fit(observations(), alias_config=settings)
        json.dumps(result.report, allow_nan=False)
        for drawing in result.drawings.values():
            json.dumps(drawing.report, allow_nan=False)

    def test_calibration_partition_is_bound_and_superset_is_allowed(self):
        values = observations()
        for noise in (_calibration(np.ones((3, 3))), calibration(np.ones((3, 3)), range(11)),
                      calibration(np.ones((3, 3)), [0, 0])):
            with self.assertRaisesRegex(ValueError, 'calibration'):
                fit_cross_art_integer_drawings(lambda: iter(values), (3, 4), noise_calibration=noise)
        result = fit_cross_art_integer_drawings(lambda: iter(values), (3, 4),
            noise_calibration=calibration(np.ones((3, 3)), range(20)))
        self.assertEqual(result.report['calibration_source_ids'], list(range(20)))


if __name__ == '__main__':
    unittest.main()
