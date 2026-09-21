from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.clean_display_families import (DISABLED, NOT_CANDIDATE, OBSERVED,
    UNSEEN, collect_clean_display_families)
from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import CompositeObservation


def rgb(values, shape=(1, 4)):
    result = np.empty((*shape, 3), np.float32)
    value = np.asarray(values, np.float32)
    result[:] = value if value.ndim != 1 or value.size == 3 else value[None, :, None]
    return result


def source(sid, *, image=80, background=64, visible=None, position=(0, 0),
           shape=(1, 4), drawing_id='a', time=None):
    transform = np.eye(3)
    transform[:2, 2] = position
    return CompositeObservation(sid, drawing_id, sid/24 if time is None else time,
        rgb(image, shape), rgb(background, shape), transform,
        np.ones(shape, bool) if visible is None else visible)


def hashes(sources):
    return {int(row.source_id): observation_fingerprint(row) for row in sources}


def collect(sources, shape=(1, 4), **kwargs):
    options = dict(drawing_id='a', expected_fingerprints=hashes(sources),
        candidate_mask=np.ones(shape, bool), zero_noise_confirmed=True,
        zero_noise_provenance='independent clean source control')
    options.update(kwargs)
    return collect_clean_display_families(iter(sources), shape, **options)


def equation(result, family):
    arrays = result.to_arrays()
    start, end = arrays['family_offsets'][family:family+2]
    ids = arrays['family_equation_ids'][start:end]
    return arrays['equation_bits'][ids]


class CleanDisplayFamiliesTests(unittest.TestCase):
    def test_equation_sets_ignore_repetition_and_order_but_keep_source_assignments(self):
        sources = [source(0, image=[80, 90, 80, 80]),
            source(3, image=[80, 80, 80, 90]), source(63, image=[90, 80, 80, 90])]
        result = collect(sources)
        a = result.to_arrays()
        family = a['family_id'][0]
        self.assertEqual(family[0], family[1])
        self.assertEqual(family[0], family[3])
        self.assertNotEqual(family[0], family[2])
        self.assertEqual(len(equation(result, family[0])), 2)
        self.assertEqual(len(equation(result, family[2])), 1)
        self.assertEqual(result.report['visible_source_occurrences'], 12)
        self.assertEqual(result.report['families'], 2)
        np.testing.assert_array_equal(a['observation_count'], 3)
        np.testing.assert_array_equal(a['source_membership_bits'], (1 << 0) | (1 << 3) | (1 << 63))
        self.assertNotEqual(a['source_equation_ids'][:, 0].tobytes(), a['source_equation_ids'][:, 1].tobytes())
        self.assertFalse(result.report['deterministic_equations_use_multiplicity'])

    def test_same_equation_set_with_different_visibility_counts_keeps_provenance(self):
        hidden = np.ones((1, 4), bool); hidden[0, 1] = False
        sources = [source(0, image=[80, 90, 80, 80]), source(3, visible=hidden),
            source(63, image=[90, 80, 80, 80])]
        result = collect(sources)
        a = result.to_arrays()
        self.assertEqual(a['family_id'][0, 0], a['family_id'][0, 1])
        np.testing.assert_array_equal(a['observation_count'][:2], [3, 2])
        self.assertEqual(int(a['source_membership_bits'][1]), (1 << 0) | (1 << 63))
        self.assertEqual(a['source_equation_ids'][1, 1], -1)

    def test_background_image_pairing_and_channel_order_are_part_of_identity(self):
        sources = [source(0, background=[64, 64, 100, 100], image=[80, 90, 80, 90]),
            source(1, background=[100, 100, 64, 64], image=[90, 80, 90, 80])]
        a = collect(sources).to_arrays()
        self.assertNotEqual(a['family_id'][0, 0], a['family_id'][0, 1])
        self.assertEqual(a['family_id'][0, 0], a['family_id'][0, 3])
        self.assertEqual(a['family_id'][0, 1], a['family_id'][0, 2])
        color = rgb(80); color[0, 0] = [16, 32, 64]; color[0, 1] = [64, 32, 16]
        a = collect([source(0, image=color)]).to_arrays()
        self.assertNotEqual(a['family_id'][0, 0], a['family_id'][0, 1])

    def test_digest_collision_does_not_merge_distinct_equation_sets(self):
        sources = [source(0, image=[80, 81, 82, 83])]
        with patch('cadence.clean_display_families._array_sha', return_value='0'*64):
            result = collect(sources)
        self.assertEqual(result.report['families'], 4)
        self.assertEqual(len(np.unique(result.to_arrays()['family_id'])), 4)
        self.assertFalse(result.report['equation_identity_uses_hash_only'])

    def test_signed_zero_and_one_bit_differences_remain_distinct(self):
        background, image = rgb(64), rgb(80)
        background[0, :2, 0] = [0., -0.]
        image[0, 2, 0] = np.float32(0)
        image[0, 3, 0] = np.float32(-0.)
        result = collect([source(0, image=image, background=background)])
        self.assertEqual(result.report['families'], 4)
        image = rgb(80); image[0, 1, 0] = np.nextafter(np.float32(80), np.float32(81))
        a = collect([source(0, image=image)]).to_arrays()
        self.assertNotEqual(a['family_id'][0, 0], a['family_id'][0, 1])

    def test_clipped_channels_are_retained_not_censored_away(self):
        image = rgb(80)
        image[0, 0], image[0, 1], image[0, 2] = [0, 255, 80], [-0., 80, 255], [80, 80, 80]
        result = collect([source(0, image=image), source(1, image=image)])
        a = result.to_arrays()
        self.assertTrue((a['state'] == OBSERVED).all())
        np.testing.assert_array_equal(a['observation_count'], 2)
        first = a['source_equation_ids'][0, 0]
        np.testing.assert_array_equal(a['equation_clipped_channels'][first], [True, True, False])
        self.assertEqual(a['equation_bits'][first, 3:].tobytes(), image[0, 0].tobytes())

    def test_hidden_junk_is_absent_not_an_extra_equation(self):
        hidden = np.ones((1, 4), bool); hidden[0, 0] = False
        sources = [source(0, image=[255, 80, 80, 80], visible=hidden), source(1)]
        result = collect(sources)
        a = result.to_arrays()
        self.assertEqual(result.report['distinct_equations'], 1)
        self.assertEqual(a['source_equation_ids'][0, 0], -1)
        self.assertEqual(int(a['source_membership_bits'][0]), 2)
        self.assertFalse(a['equation_clipped_channels'].any())

    def test_offscreen_entry_registers_actual_later_original_without_padding(self):
        sources = [source(0, position=(-2, 0), image=[30, 40, 99, 99]),
            source(1, image=[10, 20, 30, 40])]
        result = collect(sources)
        a = result.to_arrays()
        np.testing.assert_array_equal(a['observation_count'], [1, 1, 2, 2])
        np.testing.assert_array_equal(a['source_membership_bits'], [2, 2, 3, 3])
        for x, expected in enumerate((10, 20, 30, 40)):
            values = np.ascontiguousarray(equation(result, a['family_id'][0, x])[:, 3:]).view(np.float32)
            np.testing.assert_array_equal(values, expected)

    def test_unseen_noncandidate_and_empty_mask_states_are_distinct(self):
        mask = np.array([[True, True, False, False]])
        visible = np.array([[True, False, True, True]])
        result = collect([source(0, visible=visible)], candidate_mask=mask)
        a = result.to_arrays()
        np.testing.assert_array_equal(a['state'], [[OBSERVED, UNSEEN, NOT_CANDIDATE, NOT_CANDIDATE]])
        np.testing.assert_array_equal(a['candidate_flat_indices'], [0, 1])
        np.testing.assert_array_equal(a['family_id'][0, 1:], -1)
        self.assertEqual(result.report['families'], 1)
        result = collect([source(0)], candidate_mask=np.zeros((1, 4), bool))
        a = result.to_arrays()
        self.assertEqual(a['source_equation_ids'].shape, (1, 0))
        self.assertEqual(a['equation_bits'].shape, (0, 6))
        np.testing.assert_array_equal(a['family_offsets'], [0])
        self.assertTrue((a['state'] == NOT_CANDIDATE).all())

    def test_all64_source_memberships_do_not_overflow(self):
        result = collect([source(i) for i in range(64)])
        a = result.to_arrays()
        np.testing.assert_array_equal(a['observation_count'], 64)
        np.testing.assert_array_equal(a['source_membership_bits'], np.uint64((1 << 64)-1))
        self.assertEqual(result.report['total_family_equations'], 1)

    def test_full_roster_missing_extra_order_identity_and_fingerprint_fail(self):
        sources = [source(0), source(3)]
        expected = hashes(sources)
        for values in (sources[:1], sources[::-1], sources+[sources[1]],
                [sources[0], source(3, image=81)], [sources[0], source(3, drawing_id='b')],
                [sources[0], sources[0]]):
            with self.subTest(ids=[s.source_id for s in values]), self.assertRaises(ValueError):
                collect(values, expected_fingerprints=expected)
        with self.assertRaises(ValueError):
            collect([source(64)])
        with self.assertRaises(ValueError):
            collect(sources, expected_fingerprints={0: '0'*64, 3: expected[3]})

    def test_drawing_identity_and_chronological_clock_are_not_merged(self):
        with self.assertRaises(ValueError):
            collect([source(0, time=1), source(1, time=0)])
        first = collect([source(0)])
        second = collect([source(0, drawing_id='b')], drawing_id='b')
        self.assertNotEqual(first.report['drawing_id'], second.report['drawing_id'])
        self.assertNotEqual(first.report['source_hashes'], second.report['source_hashes'])
        self.assertEqual(first.to_arrays()['equation_bits'].tobytes(), second.to_arrays()['equation_bits'].tobytes())

    def test_positive_target_labels_rejected_even_when_clean_disabled(self):
        original = source(0)
        labels = np.zeros((1, 4), bool); labels[0, 0] = True
        for name in ('known_opaque', 'known_transparent'):
            for enabled in (True, False):
                obs = replace(original, **{name: labels})
                with self.subTest(name=name, enabled=enabled), self.assertRaisesRegex(ValueError, 'unlabelled'):
                    collect([obs], zero_noise_confirmed=enabled)

    def test_nonclean_validates_sources_but_returns_explicit_disabled_evidence(self):
        sources = [source(0), source(1)]
        result = collect(sources, zero_noise_confirmed=False, zero_noise_provenance=None)
        a = result.to_arrays()
        self.assertTrue((a['state'] == DISABLED).all())
        self.assertFalse(a['observation_count'].any())
        self.assertFalse(a['source_membership_bits'].any())
        self.assertTrue((a['source_equation_ids'] == -1).all())
        self.assertEqual(result.report['distinct_equations'], 0)
        self.assertEqual(result.report['disabled_candidate_pixels'], 4)
        self.assertEqual(result.report['unseen_candidate_pixels'], 0)
        self.assertTrue(result.report['all_expected_originals_verified'])
        with self.assertRaises(ValueError):
            collect(sources[:1], expected_fingerprints=hashes(sources), zero_noise_confirmed=False)

    def test_integer_geometry_shape_and_independent_clean_contract_required(self):
        for position in ((.5, 0), (0, -.1), (1 << 63, 0)):
            with self.subTest(position=position), self.assertRaises(ValueError):
                collect([source(0, position=position)])
        scale = np.eye(3); scale[0, 0] = 2
        with self.assertRaises(ValueError):
            collect([replace(source(0), local_to_screen=scale)])
        with self.assertRaises(ValueError):
            collect([source(0), source(1, shape=(2, 4))])
        for settings in (dict(zero_noise_provenance=None), dict(zero_noise_confirmed=np.bool_(True)),
                dict(candidate_mask=np.ones((1, 4), np.uint8)), dict(candidate_mask=np.ones((2, 4), bool))):
            with self.subTest(settings=list(settings)), self.assertRaises(ValueError):
                collect([source(0)], **settings)

    def test_extreme_integer_offscreen_geometry_never_wraps_to_visible(self):
        result = collect([source(0, position=(-(1 << 63), 0))])
        a = result.to_arrays()
        self.assertTrue((a['state'] == UNSEEN).all())
        self.assertFalse(a['observation_count'].any())

    def test_resource_limits_reject_whole_population_without_sampling(self):
        for options in (dict(maximum_pixels=3), dict(maximum_candidate_samples=7),
                        dict(maximum_pixels=True), dict(maximum_candidate_samples=0)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                collect([source(0), source(1)], **options)

    def test_private_immutable_arrays_report_and_caller_mask(self):
        candidate = np.ones((1, 4), bool)
        result = collect([source(0), source(1)], candidate_mask=candidate)
        candidate[:] = False
        arrays = result.to_arrays()
        self.assertTrue(arrays['candidate_mask'].all())
        for name, value in arrays.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                value.setflags(write=True)
        report = result.report
        report['families'] = -1
        self.assertEqual(result.report['families'], 1)
        arrays.pop('equation_bits')
        self.assertIn('equation_bits', result.to_arrays())

    def test_scalar_original_replay_matches_every_equation_family_and_membership(self):
        rng = np.random.default_rng(713)
        shape, screen = (3, 4), (5, 7)
        candidate = rng.random(shape) > .25
        sources = []
        for sid, position in zip((0, 3, 12, 63), ((-2, -1), (1, 0), (0, 2), (2, 1))):
            sources.append(source(sid, position=position, shape=screen,
                image=rng.integers(0, 4, (*screen, 3)).astype(np.float32),
                background=rng.integers(60, 63, (*screen, 3)).astype(np.float32),
                visible=rng.random(screen) > .25))
        result = collect(sources, shape, candidate_mask=candidate)
        a = result.to_arrays()
        expected_families, expected_global = {}, set()
        for column, flat in enumerate(a['candidate_flat_indices']):
            y, x = divmod(int(flat), shape[1])
            equations, bits, count = set(), 0, 0
            for row, obs in enumerate(sources):
                dx, dy = map(int, obs.local_to_screen[:2, 2])
                sx, sy = x+dx, y+dy
                equation_id = a['source_equation_ids'][row, column]
                if not (0 <= sx < screen[1] and 0 <= sy < screen[0] and obs.unoccluded[sy, sx]):
                    self.assertEqual(equation_id, -1)
                    continue
                bits |= 1 << int(obs.source_id)
                count += 1
                pair = np.concatenate((obs.background[sy, sx], obs.image[sy, sx])).view(np.uint32)
                key = tuple(map(int, pair))
                equations.add(key); expected_global.add(key)
                self.assertEqual(a['equation_bits'][equation_id].tobytes(), pair.tobytes())
            self.assertEqual(int(a['source_membership_bits'][column]), bits)
            self.assertEqual(int(a['observation_count'][column]), count)
            family = int(a['family_id'][y, x])
            if not equations:
                self.assertEqual(family, -1)
                self.assertEqual(a['state'][y, x], UNSEEN)
                continue
            signature = tuple(sorted(equations))
            expected_families.setdefault(signature, family)
            self.assertEqual(family, expected_families[signature])
            self.assertEqual(tuple(tuple(map(int, row)) for row in equation(result, family)), signature)
        self.assertEqual(result.report['families'], len(expected_families))
        self.assertEqual(tuple(tuple(map(int, row)) for row in a['equation_bits']), tuple(sorted(expected_global)))

    def test_zero_candidates_still_require_the_complete_original_roster(self):
        sources = [source(0), source(1)]
        with self.assertRaisesRegex(ValueError, 'missing original'):
            collect(sources[:1], expected_fingerprints=hashes(sources),
                candidate_mask=np.zeros((1, 4), bool))


if __name__ == '__main__':
    unittest.main()
