import unittest
from types import SimpleNamespace

import numpy as np

from cadence.clean_opaque_components import fit_clean_opaque_components
from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import CompositeObservation


def sources(shape, count=3, *, colors=None, shifts=None, image_at=None,
            background_at=None, visibility_at=None, identity='a'):
    colors = np.full((*shape, 3), 64, np.float32) if colors is None else colors
    screen_shape = tuple(n+2 for n in shape)
    result = []
    for t in range(count):
        background = np.full((*screen_shape, 3), 128+4*t, np.float32)
        if background_at is not None:
            background_at(t, background)
        image = background.copy()
        visible = np.ones(screen_shape, bool)
        dx, dy = (1, 1) if shifts is None else shifts[t]
        for y in range(shape[0]):
            for x in range(shape[1]):
                if 0 <= x+dx < screen_shape[1] and 0 <= y+dy < screen_shape[0]:
                    image[y+dy, x+dx] = colors[y, x]
        if image_at is not None:
            image_at(t, image)
        if visibility_at is not None:
            visibility_at(t, visible)
        matrix = np.eye(3)
        matrix[:2, 2] = [dx, dy]
        result.append(CompositeObservation(t, identity, t/24,
            image, background, matrix, visible))
    return result


def accepted(shape, seeds=((0, 0),), colors=None):
    supported = np.zeros(shape, bool)
    alpha = np.zeros(shape, np.float32)
    p = np.zeros((*shape, 3), np.float32)
    for y, x in seeds:
        supported[y, x], alpha[y, x] = True, 1
        p[y, x] = 64 if colors is None else colors[y, x]
    return dict(existing_supported=supported, existing_alpha=alpha,
        existing_premultiplied=p)


def hashes(observations):
    return {int(obs.source_id): observation_fingerprint(obs) for obs in observations}


def fit(observations, shape, **kwargs):
    settings = dict(drawing_id='a', expected_source_hashes=hashes(observations),
        zero_noise_confirmed=True, zero_noise_provenance='independent clean control',
        **accepted(shape))
    settings.update(kwargs)
    return fit_clean_opaque_components(iter(observations), shape, **settings)


class CleanOpaqueComponentTests(unittest.TestCase):
    def test_constant_paint_propagates_and_copies_original_bits_without_mutation(self):
        shape = (3, 5)
        observations, arrays = sources(shape), accepted(shape)
        before = {k: value.tobytes() for k, value in arrays.items()}
        original_hashes = hashes(observations)
        result = fit(observations, shape, **arrays)
        np.testing.assert_array_equal(result.proposal, ~arrays['existing_supported'])
        self.assertTrue((result.source_rgb[result.proposal] == 64).all())
        self.assertTrue((result.source_rgb[~result.proposal] == 0).all())
        self.assertEqual(result.report['proposal_pixels'], 14)
        self.assertEqual(result.report['accepted_seed_pixels'], 1)
        self.assertEqual(result.report['component_count'], 1)
        self.assertEqual(result.report['source_hashes'], {str(i): h for i, h in original_hashes.items()})
        self.assertEqual(before, {k: value.tobytes() for k, value in arrays.items()})
        self.assertEqual(hashes(observations), original_hashes)
        for name, value in result.to_arrays().items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                value.flags.writeable = True
        report = result.report
        report['proposal_pixels'] = -1
        self.assertEqual(result.report['proposal_pixels'], 14)
        self.assertFalse(result.report['coefficient_arrays_modified'])
        self.assertFalse(result.report['renderer_support_modified'])

    def test_source_rgb_is_own_first_observation_not_a_float_conversion(self):
        shape = (1, 3)
        colors = np.full((*shape, 3), np.float32(64.125), np.float32)
        colors[..., 1] = np.float32(63.875)
        colors[..., 2] = np.nextafter(np.float32(64), np.float32(65))
        observations = sources(shape, colors=colors)
        result = fit(observations, shape, **accepted(shape, colors=colors))
        self.assertEqual(result.source_rgb[result.proposal].tobytes(), colors[result.proposal].tobytes())
        self.assertEqual(result.to_arrays()['first_source'][0, 2], 0)

    def test_no_accepted_seed_no_proposal_even_with_unsupported_alpha_one(self):
        shape = (2, 3)
        values = accepted(shape, seeds=())
        values['existing_alpha'][:] = 1
        values['existing_premultiplied'][:] = 64
        result = fit(sources(shape), shape, **values)
        self.assertTrue(result.to_arrays()['eligible'].all())
        self.assertFalse(result.proposal.any())
        self.assertEqual(result.report['seeded_component_count'], 0)

    def test_seed_requires_exact_alpha_and_matching_source_color(self):
        shape = (1, 3)
        for field, value in (('existing_alpha', np.nextafter(np.float32(1), np.float32(0))),
                             ('existing_premultiplied', np.nextafter(np.float32(64), np.float32(65)))):
            values = accepted(shape)
            values[field][0, 0] = value
            result = fit(sources(shape), shape, **values)
            self.assertFalse(result.proposal.any())
            self.assertTrue(result.to_arrays()['protected_supported'][0, 0])

    def test_other_supported_states_block_propagation(self):
        shape = (1, 5)
        for alpha in (0., .5):
            values = accepted(shape)
            values['existing_supported'][0, 2] = True
            values['existing_alpha'][0, 2] = alpha
            values['existing_premultiplied'][0, 2] = 64*alpha
            result = fit(sources(shape), shape, **values)
            np.testing.assert_array_equal(result.proposal, [[False, True, False, False, False]])

    def test_different_paints_do_not_join_or_borrow_seeds(self):
        shape = (1, 5)
        colors = np.full((*shape, 3), 64, np.float32)
        colors[:, 2:] = 96
        observations = sources(shape, colors=colors)
        one = fit(observations, shape, **accepted(shape, colors=colors))
        np.testing.assert_array_equal(one.proposal, [[False, True, False, False, False]])
        two = fit(observations, shape, **accepted(shape, seeds=((0, 0), (0, 4)), colors=colors))
        np.testing.assert_array_equal(two.proposal, [[False, True, True, True, False]])
        self.assertEqual(two.report['component_count'], 2)
        self.assertEqual(two.to_arrays()['horizontal_joint_count'][0, 1], 0)

    def test_every_visible_original_must_match_including_last_source(self):
        shape = (1, 5)
        def change(t, image):
            if t == 2:
                image[1, 3, 0] = np.nextafter(np.float32(64), np.float32(65))
        result = fit(sources(shape, image_at=change), shape)
        np.testing.assert_array_equal(result.proposal, [[False, True, False, False, False]])
        self.assertFalse(result.to_arrays()['same_image'][0, 2])
        self.assertEqual(result.report['source_varying_pixels'], 1)

    def test_signed_zero_is_not_equal_paint_bits(self):
        shape = (1, 2)
        colors = np.zeros((*shape, 3), np.float32)
        values = accepted(shape, colors=colors)
        def change(t, image):
            image[1, 2, 0] = np.float32(-0.)
        result = fit(sources(shape, colors=colors, image_at=change), shape, **values)
        self.assertFalse(result.proposal.any())
        self.assertTrue(result.to_arrays()['same_image'].all())
        self.assertEqual(result.to_arrays()['horizontal_joint_count'][0, 0], 0)
        def temporal(t, image):
            if t == 2:
                image[1, 2, 0] = np.float32(-0.)
        result = fit(sources(shape, colors=colors, image_at=temporal), shape, **values)
        self.assertFalse(result.to_arrays()['same_image'][0, 1])

    def test_two_views_per_node_do_not_replace_two_joint_edge_views(self):
        shape = (1, 2)
        def visibility(t, mask):
            if t == 1:
                mask[1, 2] = False
            elif t == 2:
                mask[1, 1] = False
        result = fit(sources(shape, visibility_at=visibility), shape)
        self.assertTrue((result.to_arrays()['observation_count'] == 2).all())
        self.assertEqual(result.to_arrays()['horizontal_joint_count'][0, 0], 1)
        self.assertFalse(result.proposal.any())

    def test_never_visible_and_diagonal_contacts_do_not_bridge(self):
        shape = (2, 2)
        def visibility(t, mask):
            mask[1, 2] = mask[2, 1] = False
        result = fit(sources(shape, visibility_at=visibility), shape)
        self.assertFalse(result.proposal.any())
        self.assertEqual(result.to_arrays()['first_source'][0, 1], -1)
        self.assertEqual(result.report['component_count'], 2)

    def test_offscreen_entry_counts_only_later_visible_originals(self):
        shape = (2, 3)
        observations = sources(shape, count=4, shifts=[(-10, -10), (-10, -10), (1, 1), (1, 1)])
        one = fit(observations[:3], shape)
        self.assertFalse(one.proposal.any())
        two = fit(observations, shape)
        self.assertEqual(two.report['proposal_pixels'], 5)
        self.assertTrue((two.to_arrays()['first_source'] == 2).all())
        self.assertTrue((two.to_arrays()['observation_count'] == 2).all())

    def test_single_original_and_single_pixel_do_not_manufacture_support(self):
        result = fit(sources((1, 1), count=1), (1, 1))
        self.assertFalse(result.proposal.any())
        self.assertFalse(result.to_arrays()['eligible'].any())
        self.assertEqual(result.to_arrays()['horizontal_joint_count'].shape, (1, 0))
        self.assertEqual(result.to_arrays()['vertical_joint_count'].shape, (0, 1))

    def test_grain_disabled_but_complete_hash_validation_still_required(self):
        observations = sources((1, 3))
        result = fit(observations, (1, 3), zero_noise_confirmed=False, zero_noise_provenance=None)
        self.assertFalse(result.proposal.any())
        self.assertFalse(result.source_rgb.any())
        self.assertFalse(result.to_arrays()['observation_count'].any())
        self.assertEqual(result.report['source_ids'], [0, 1, 2])
        self.assertTrue(result.report['all_expected_sources_verified'])
        with self.assertRaisesRegex(ValueError, 'missing original'):
            fit(observations[:-1], (1, 3), expected_source_hashes=hashes(observations),
                zero_noise_confirmed=False)

    def test_roster_rejects_missing_extra_duplicate_reordered_and_changed_sources(self):
        observations = sources((1, 3))
        expected = hashes(observations)
        for supplied in (observations[:-1], observations+[observations[-1]],
                         observations[::-1], [observations[0], observations[0], observations[2]]):
            with self.subTest(length=len(supplied)), self.assertRaises(ValueError):
                fit(supplied, (1, 3), expected_source_hashes=expected)
        extra = sources((1, 3), count=4)
        with self.assertRaises(ValueError):
            fit(extra, (1, 3), expected_source_hashes=expected)
        changed = sources((1, 3), image_at=lambda t, im: im.__setitem__((0, 0), 22))
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            fit(changed, (1, 3), expected_source_hashes=expected)

    def test_wrong_art_time_transform_shape_and_supplied_opacity_labels_rejected(self):
        observations = sources((2, 3))
        changes = [dict(drawing_id='b'), dict(time=0.),
            dict(local_to_screen=np.array([[1., 0., .5], [0., 1., 1.], [0., 0., 1.]])),
            dict(known_opaque=np.ones(observations[1].image.shape[:2], bool))]
        for change in changes:
            values = vars(observations[1]).copy(); values.update(change)
            other = list(observations); other[1] = CompositeObservation(**values)
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                fit(other, (2, 3))
        other = list(observations)
        value = sources((3, 3))[1]
        other[1] = value
        with self.assertRaises(ValueError):
            fit(other, (2, 3))

    def test_native_compatible_wrapper_matches_normalized_result(self):
        observations = sources((2, 3))
        expected = fit(observations, (2, 3))
        result = fit_clean_opaque_components(
            (SimpleNamespace(**vars(obs)) for obs in observations), (2, 3),
            drawing_id='a', expected_source_hashes=hashes(observations),
            zero_noise_confirmed=True, zero_noise_provenance='independent clean control',
            **accepted((2, 3)))
        self.assertEqual(result.report, expected.report)
        for name, value in expected.to_arrays().items():
            self.assertEqual(result.to_arrays()[name].tobytes(), value.tobytes())

    def test_mutating_accepted_input_during_collection_is_rejected(self):
        shape = (1, 3)
        observations, values = sources(shape), accepted(shape)
        def stream():
            yield observations[0]
            values['existing_alpha'][0, 0] = .5
            yield from observations[1:]
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            fit_clean_opaque_components(stream(), shape, drawing_id='a',
                expected_source_hashes=hashes(observations), zero_noise_confirmed=True,
                zero_noise_provenance='independent clean control', **values)

    def test_invalid_settings_rosters_and_array_contracts_fail_closed(self):
        shape = (1, 3)
        observations = sources(shape)
        invalid = [dict(minimum_views=1), dict(minimum_views=True), dict(maximum_sources=1),
            dict(maximum_pixels=2), dict(minimum_views=129), dict(drawing_id=''),
            dict(zero_noise_confirmed=1), dict(zero_noise_provenance=None),
            dict(zero_noise_provenance=' '), dict(expected_source_hashes={}),
            dict(expected_source_hashes={'0': '0'*64}),
            dict(expected_source_hashes={False: '0'*64}),
            dict(expected_source_hashes={0: 'G'*64}),
            dict(existing_alpha=np.zeros(shape, np.float64)),
            dict(existing_alpha=np.full(shape, np.nan, np.float32)),
            dict(existing_supported=np.zeros(shape, np.uint8)),
            dict(existing_premultiplied=np.full((*shape, 3), 256, np.float32))]
        for values in invalid:
            with self.subTest(values=list(values)), self.assertRaises(ValueError):
                fit(observations, shape, **values)
        with self.assertRaises(ValueError):
            fit_clean_opaque_components(observations, (0, 3), drawing_id='a',
                expected_source_hashes=hashes(observations), **accepted(shape))

    def test_randomized_cropped_evidence_matches_literal_original_pixel_graph(self):
        rng = np.random.default_rng(638)
        for trial in range(20):
            shape = tuple(map(int, rng.integers(1, 6, 2)))
            colors = np.full((*shape, 3), 64, np.float32)
            colors[rng.random(shape) < .2] = 96
            shifts = [tuple(map(int, row)) for row in rng.integers(-2, 3, (5, 2))]
            def visibility(t, mask):
                mask[rng.random(mask.shape) < .2] = False
            observations = sources(shape, count=5, colors=colors, shifts=shifts,
                visibility_at=visibility)
            values = accepted(shape, colors=colors)
            result = fit(observations, shape, **values)
            seen = {(y, x): [] for y in range(shape[0]) for x in range(shape[1])}
            edges = {}
            for obs in observations:
                dx, dy = map(int, obs.local_to_screen[:2, 2])
                present = {}
                for y, x in seen:
                    sx, sy = x+dx, y+dy
                    if (0 <= sx < obs.image.shape[1] and 0 <= sy < obs.image.shape[0]
                            and obs.unoccluded[sy, sx]):
                        color = obs.image[sy, sx].tobytes()
                        seen[y, x].append(color)
                        present[y, x] = color
                for pixel, color in present.items():
                    y, x = pixel
                    for neighbor in ((y+1, x), (y, x+1)):
                        if present.get(neighbor) == color:
                            key = (pixel, neighbor)
                            edges[key] = edges.get(key, 0)+1
            constant = {pixel for pixel, colors_seen in seen.items()
                        if len(colors_seen) >= 2 and len(set(colors_seen)) == 1}
            seeds = {pixel for pixel in constant if values['existing_supported'][pixel]
                and values['existing_alpha'][pixel] == 1
                and values['existing_premultiplied'][pixel].tobytes() == seen[pixel][0]}
            nodes = {pixel for pixel in constant if
                not values['existing_supported'][pixel] or pixel in seeds}
            adjacency = {pixel: set() for pixel in nodes}
            for (a, b), count in edges.items():
                if count >= 2 and a in nodes and b in nodes and seen[a][0] == seen[b][0]:
                    adjacency[a].add(b)
                    adjacency[b].add(a)
            reached, pending = set(seeds), list(seeds)
            while pending:
                for neighbor in adjacency[pending.pop()] - reached:
                    reached.add(neighbor)
                    pending.append(neighbor)
            expected = np.zeros(shape, bool)
            for pixel in reached-seeds:
                expected[pixel] = True
            with self.subTest(trial=trial, shape=shape):
                np.testing.assert_array_equal(result.proposal, expected)
                actual = result.to_arrays()
                for pixel, colors_seen in seen.items():
                    self.assertEqual(actual['observation_count'][pixel], len(colors_seen))
                    self.assertEqual(actual['same_image'][pixel], bool(colors_seen) and len(set(colors_seen)) == 1)
                    if colors_seen:
                        self.assertEqual(actual['first_image'][pixel].tobytes(), colors_seen[0])
                    if expected[pixel]:
                        self.assertEqual(result.source_rgb[pixel].tobytes(), colors_seen[0])
                for y in range(shape[0]):
                    for x in range(shape[1]-1):
                        self.assertEqual(actual['horizontal_joint_count'][y, x], edges.get(((y, x), (y, x+1)), 0))
                for y in range(shape[0]-1):
                    for x in range(shape[1]):
                        self.assertEqual(actual['vertical_joint_count'][y, x], edges.get(((y, x), (y+1, x)), 0))

    def test_transparent_camouflage_really_is_falsely_painted_by_64_codes(self):
        self._camouflage_control(0., 128., 64.)

    def test_fractional_camouflage_really_is_falsely_painted_by_32_codes(self):
        self._camouflage_control(.5, 96., 32.)

    def _camouflage_control(self, true_alpha, expected_query, expected_error):
        shape = (1, 2)
        observations = sources(shape,
            background_at=lambda t, bg: bg.__setitem__((1, 2), 64))
        for obs in observations:
            np.testing.assert_array_equal(obs.image[1, 2],
                true_alpha*64+(1-true_alpha)*obs.background[1, 2])
        result = fit(observations, shape)
        self.assertTrue(result.proposal[0, 1])
        query = true_alpha*64+(1-true_alpha)*128
        self.assertEqual(query, expected_query)
        self.assertEqual(float(np.max(np.abs(result.source_rgb[0, 1]-query))), expected_error)
        self.assertFalse(result.report['opacity_or_pixel_perfect_certificate'])
        self.assertIn('NOT identified opacity', result.report['semantics'])


if __name__ == '__main__':
    unittest.main()
