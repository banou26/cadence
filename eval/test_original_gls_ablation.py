"""Original-GLS ablation against the independent established compose/restore path."""
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence import original_gls_ablation as ablation
from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import CompositeObservation
from probes.accepted_context_stream import CandidateContextView
from probes.accepted_opaque_stream import IdentityCandidateView
from probes.audit_regression import restore_frame
from probes.audit_v15_scenes import compose


def drawing(offset=0):
    alpha = np.array([[.2, .6, 1.], [0., .4, .8]], np.float32)
    color = np.array([30 + offset, 150 - offset, 80 + offset], np.float32)
    return dict(premultiplied=alpha[..., None] * color, alpha=alpha,
        supported=np.ones(alpha.shape, bool), observation_count=np.full(alpha.shape, 7, np.int64),
        information_ratio=np.full(alpha.shape, .5, np.float64))


def packet(drawings, *, output_index=1, art='a', query_position=(2, 1),
           source_position=(1, 1), noise=True, outside_known=True):
    shape = (4, 7)
    y, x = np.indices(shape)
    background = np.stack((80 + x + .2*y, 100 + y + .1*x, 120 + x + y), axis=-1).astype(np.float32)
    front_p, front_a = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32)
    clean, _ = compose(drawings[art], source_position, background, front_p, front_a, outside_known)
    residual = ((np.arange(np.prod(clean.shape)).reshape(clean.shape) % 7) - 3) * .25 if noise else 0
    image = np.clip(clean.astype(np.float64) + residual, 0, 255).astype(np.float32)
    matrix = np.eye(3)
    matrix[:2, 2] = source_position
    source_id = output_index * 24 // 60
    source = CompositeObservation(source_id, art, source_id / 24, image, background,
                                  matrix, np.ones(shape, bool))
    query_background = background + np.float32(3.125)
    accepted_image = np.full(clean.shape, 77., np.float32)
    if output_index % 5 == 0:
        query_position, query_background, accepted_image = source_position, source.background, source.image
    accepted = CandidateContextView(output_index, source_id, art, np.asarray(query_position, np.int64),
        accepted_image, np.ones(shape, bool), query_background, np.ones(shape, bool))
    return IdentityCandidateView(accepted, source, observation_fingerprint(source))


def expected(candidate, value):
    view, source = value.accepted, value.source
    if view.output_index % 5 == 0:
        return source.image.copy(), np.zeros(view.supported.shape, bool)
    front_p = np.zeros_like(source.image)
    front_a = np.zeros(source.image.shape[:2], np.float32)
    q, qknown = compose(candidate.drawings[view.drawing_id], view.position,
        view.background, front_p, front_a, candidate.outside_known[view.drawing_id])
    h, hknown = compose(candidate.drawings[source.drawing_id], source.local_to_screen[:2, 2],
        source.background, front_p, front_a, candidate.outside_known[source.drawing_id])
    applied = view.supported & qknown & hknown & view.unoccluded & source.unoccluded
    image = view.image.copy()
    image[applied] = restore_frame(q, h, source.image)[applied]
    return image, applied


class OriginalGLSAblationTests(unittest.TestCase):
    def assert_bits(self, actual, reference):
        self.assertEqual(actual.dtype, reference.dtype)
        self.assertEqual(actual.shape, reference.shape)
        self.assertEqual(actual.tobytes(), reference.tobytes())

    def check(self, candidate, value):
        reference, applied = expected(candidate, value)
        actual = candidate(value)
        self.assert_bits(actual.image, reference)
        self.assert_bits(actual.applied, applied)
        self.assert_bits(actual.supported, value.accepted.supported)
        self.assert_bits(actual.image[~applied], value.accepted.image[~applied])
        self.assertEqual(actual.report['applied_pixels'], int(applied.sum()))
        changed = np.any(actual.image.view(np.uint32) != value.accepted.image.view(np.uint32), axis=-1)
        self.assertEqual(actual.report['changed_pixels'], int(changed.sum()))
        return actual

    def test_clean_and_noisy_arithmetic_match_existing_compose_restore_exactly(self):
        drawings = {'a': drawing()}
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        for noise in (False, True):
            with self.subTest(noise=noise):
                value = packet(drawings, noise=noise)
                result = self.check(candidate, value)
                self.assertTrue(result.applied.all())
                self.assertTrue(result.report['same_rule_for_clean_and_grain'])
        clean = candidate(packet(drawings, noise=False)).image
        noisy = candidate(packet(drawings, noise=True)).image
        self.assertTrue(np.any(clean != noisy))

    def test_fixed_mask_intersects_accepted_both_canonical_and_both_visibility(self):
        drawings = {'a': drawing()}
        drawings['a']['supported'][0, 1] = False
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        value = packet(drawings)
        known, visible, source_visible = (np.ones((4, 7), bool) for _ in range(3))
        known[0, 0], visible[0, 1], source_visible[0, 2] = False, False, False
        source = replace(value.source, unoccluded=source_visible)
        value = replace(value, accepted=replace(value.accepted, supported=known, unoccluded=visible),
                        source=source, source_fingerprint=observation_fingerprint(source))
        result = self.check(candidate, value)
        for y, x in ((0, 0), (0, 1), (0, 2), (1, 2), (1, 3)):
            self.assertFalse(result.applied[y, x])
        self.assertGreater(result.report['applied_pixels'], 0)

    def test_unknown_accepted_pixels_never_gain_support_or_change_color(self):
        drawings = {'a': drawing()}
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        value = packet(drawings)
        value = replace(value, accepted=replace(value.accepted, supported=np.zeros((4, 7), bool)))
        result = self.check(candidate, value)
        self.assertFalse(result.applied.any())
        self.assertEqual(result.report['changed_pixels'], 0)

    def test_outside_contract_and_clipped_spawn_are_used_on_both_sides(self):
        drawings = {'a': drawing()}
        for exterior in (False, True):
            with self.subTest(exterior=exterior):
                candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': exterior})
                value = packet(drawings, source_position=(-2, 0), query_position=(-1, 0), outside_known=exterior)
                result = self.check(candidate, value)
                self.assertEqual(result.report['applied_pixels'], 28 if exterior else 2)

    def test_separate_artwork_uses_matching_frozen_stage_and_rejects_mismatch(self):
        drawings = {'a': drawing(), 'b': drawing(20)}
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': True, 'b': False})
        for art in drawings:
            self.check(candidate, packet(drawings, art=art, outside_known=candidate.outside_known[art]))
        value = packet(drawings, art='a')
        with self.assertRaises(ValueError):
            candidate(replace(value, accepted=replace(value.accepted, drawing_id='b')))

    def test_every_fifth_output_is_exact_anchor_without_composition(self):
        drawings = {'a': drawing()}
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': False})
        for index in (0, 5, 10, 120):
            value = packet(drawings, output_index=index)
            image = value.source.image.copy()
            image[0, 0] = [np.float32(-0.), np.nextafter(np.float32(0), np.float32(1)), 0.]
            source = replace(value.source, image=image)
            value = replace(value, accepted=replace(value.accepted, image=source.image),
                            source=source, source_fingerprint=observation_fingerprint(source))
            with self.subTest(index=index), patch.object(ablation, '_compose', side_effect=AssertionError('anchor composed')):
                result = candidate(value)
            self.assert_bits(result.image, source.image)
            self.assert_bits(result.supported, value.accepted.supported)
            self.assertFalse(result.applied.any())
            self.assertEqual(result.report['changed_pixels'], 0)
            self.assertTrue(result.report['coincident_original'])

    def test_source_change_flag_is_not_an_anchor_clock(self):
        drawings = {'a': drawing()}
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        value = packet(drawings, output_index=3)
        proxy = SimpleNamespace(accepted=value.accepted, source=value.source,
            source_fingerprint=value.source_fingerprint, source_changed=True)
        result = self.check(candidate, proxy)
        self.assertFalse(result.report['coincident_original'])
        self.assertTrue(result.applied.all())

    def test_anchor_changed_rgb_background_visibility_or_position_is_rejected(self):
        drawings = {'a': drawing()}
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        value = packet(drawings, output_index=5)
        changes = dict(image=np.zeros_like(value.accepted.image),
            background=np.zeros_like(value.accepted.background), unoccluded=np.zeros((4, 7), bool),
            position=np.array([2, 1], np.int64))
        for name, changed in changes.items():
            with self.subTest(field=name), self.assertRaises(ValueError):
                candidate(replace(value, accepted=replace(value.accepted, **{name: changed})))

    def test_clip_and_cast_happen_after_unchanged_float64_residual_order(self):
        drawings = {'a': drawing()}
        drawings['a']['alpha'][:] = 0
        drawings['a']['premultiplied'][:] = 0
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        value = packet(drawings)
        background = np.full_like(value.source.background, 100)
        image = np.empty_like(background)
        image[:] = [255, 0, 50]
        source = replace(value.source, background=background, image=image)
        query_background = np.empty_like(background)
        query_background[:] = [255, 0, 128]
        value = replace(value, source=source, source_fingerprint=observation_fingerprint(source),
                        accepted=replace(value.accepted, background=query_background))
        result = self.check(candidate, value)
        np.testing.assert_array_equal(result.image, np.broadcast_to(np.float32([255, 0, 78]), image.shape))

    def test_nonanchor_signed_zero_and_subnormal_match_audit_arithmetic(self):
        drawings = {'a': drawing()}
        drawings['a']['alpha'][:] = 0
        drawings['a']['premultiplied'][:] = 0
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        value = packet(drawings)
        background = np.zeros_like(value.source.background)
        background[..., 0] = -0.
        image = background.copy()
        image[..., 1] = np.nextafter(np.float32(0), np.float32(1))
        source = replace(value.source, background=background, image=image)
        value = replace(value, source=source, source_fingerprint=observation_fingerprint(source),
                        accepted=replace(value.accepted, background=background.copy()))
        self.check(candidate, value)

    def test_applied_counts_are_distinct_from_actual_changed_counts(self):
        drawings = {'a': drawing()}
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        value = packet(drawings)
        first = candidate(value)
        result = self.check(candidate, replace(value, accepted=replace(value.accepted, image=first.image)))
        self.assertEqual(result.report['applied_pixels'], 28)
        self.assertEqual(result.report['changed_pixels'], 0)

    def test_constructor_owns_immutable_arrays_and_mappings(self):
        drawings, outside = {'a': drawing()}, {'a': True}
        value = packet(drawings)
        candidate = ablation.OriginalGLSAblation(drawings, outside_known=outside)
        first = candidate(value)
        for array in drawings['a'].values():
            array[:] = 0
        outside['a'] = False
        self.assert_bits(candidate(value).image, first.image)
        for array in candidate.drawings['a'].values():
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        with self.assertRaises(TypeError):
            candidate.drawings['a']['alpha'] = np.zeros((2, 3), np.float32)
        with self.assertRaises(TypeError):
            candidate.outside_known['a'] = False
        with self.assertRaises(FrozenInstanceError):
            candidate.drawings = {}

    def test_output_arrays_are_immutable_private_snapshots(self):
        drawings = {'a': drawing()}
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        value = packet(drawings)
        original = value.accepted.image.copy()
        result = candidate(value)
        self.assert_bits(value.accepted.image, original)
        snapshot = result.image.tobytes()
        value.accepted.image[:] = 0
        value.accepted.supported[:] = False
        self.assertEqual(result.image.tobytes(), snapshot)
        self.assertTrue(result.supported.all())
        for array in (result.image, result.supported, result.applied):
            with self.assertRaises(ValueError):
                array.setflags(write=True)

    def test_nonfinite_or_malformed_canonical_fields_are_rejected(self):
        for field in ('alpha', 'premultiplied', 'information_ratio'):
            for bad in (np.nan, np.inf, -np.inf):
                drawings = {'a': drawing()}
                drawings['a'][field].flat[0] = bad
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        for field, bad in (('alpha', np.zeros((2, 3), np.float64)),
                           ('supported', np.zeros((2, 3), np.uint8)),
                           ('observation_count', np.zeros((2, 3), float)),
                           ('premultiplied', np.zeros((2, 4, 3), np.float32))):
            drawings = {'a': drawing()}
            drawings['a'][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        for outside in ({}, {'a': 1}, {'a': True, 'b': False}):
            with self.subTest(outside=outside), self.assertRaises(ValueError):
                ablation.OriginalGLSAblation({'a': drawing()}, outside_known=outside)

    def test_malformed_packet_clock_geometry_fingerprint_and_pixels_are_rejected(self):
        drawings = {'a': drawing()}
        candidate = ablation.OriginalGLSAblation(drawings, outside_known={'a': True})
        value = packet(drawings)
        for change in (dict(source_id=1), dict(output_index=True), dict(output_index=-1),
                       dict(position=np.array([.25, 1.])), dict(position=np.array([0., np.inf])),
                       dict(drawing_id='missing'), dict(supported=np.ones((4, 7), np.uint8)),
                       dict(unoccluded=np.ones((1, 1), bool))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                candidate(replace(value, accepted=replace(value.accepted, **change)))
        for field in ('image', 'background'):
            invalid = getattr(value.accepted, field).copy()
            invalid[0, 0, 0] = np.nan
            with self.subTest(field=field), self.assertRaises(ValueError):
                candidate(replace(value, accepted=replace(value.accepted, **{field: invalid})))
        with self.assertRaises(ValueError):
            candidate(replace(value, source_fingerprint='0' * 64))
        with self.assertRaises(ValueError):
            candidate(SimpleNamespace())
        matrix = value.source.local_to_screen.copy()
        matrix[0, 0] = 2
        source = replace(value.source, local_to_screen=matrix)
        with self.assertRaises(ValueError):
            candidate(replace(value, source=source, source_fingerprint=observation_fingerprint(source)))


if __name__ == '__main__':
    unittest.main()
