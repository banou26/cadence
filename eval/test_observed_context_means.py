from dataclasses import fields, replace
import unittest

import numpy as np

from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import CompositeObservation
from cadence.observed_context_means import collect_observed_context_means


def image(value, shape=(2, 6)):
    return np.full((*shape, 3), value, np.float32)


def original(sid, *, rgb=64, background=100, position=(0, 0), shape=(2, 6),
             visible=None, drawing_id='a', time=None):
    matrix = np.eye(3)
    matrix[:2, 2] = position
    rgb = image(rgb, shape) if np.ndim(rgb) == 0 else np.asarray(rgb, np.float32)
    background = image(background, shape) if np.ndim(background) == 0 else np.asarray(background, np.float32)
    return CompositeObservation(sid, drawing_id, sid/24 if time is None else time,
        rgb, background, matrix, np.ones(shape, bool) if visible is None else visible)


def collect(sources, shape=(2, 3), *, outside=False, expected=None):
    return collect_observed_context_means(iter(sources), shape, drawing_id='a',
        expected_fingerprints={int(o.source_id): observation_fingerprint(o) for o in sources}
            if expected is None else expected,
        outside_known=outside, outside_provenance='independently supplied canvas exterior' if outside else None)


class ObservedContextMeansTests(unittest.TestCase):
    def test_complete_chronological_same_context_means_and_source_id_bits(self):
        sources = [original(s, rgb=value) for s, value in ((0, 61), (4, 65), (63, 69))]
        table = collect(sources)
        query = table.query(image(100), [0, 0], unoccluded=np.ones((2, 6), bool))
        np.testing.assert_array_equal(query.mean[:, :3], 65)
        np.testing.assert_array_equal(query.mean[:, 3:], 0)
        np.testing.assert_array_equal(query.count[:, :3], 3)
        np.testing.assert_array_equal(query.source_bits[:, :3], (1 << 0) | (1 << 4) | (1 << 63))
        self.assertTrue(query.available[:, :3].all())
        self.assertFalse(query.available[:, 3:].any())
        self.assertEqual(query.source_ids, (0, 4, 63))
        self.assertEqual(query.source_fingerprints, tuple(observation_fingerprint(s) for s in sources))

    def test_all64_originals_count_without_uint8_overflow(self):
        sources = [original(i, rgb=i+1) for i in range(64)]
        query = collect(sources).query(image(100), [0, 0], unoccluded=np.ones((2, 6), bool))
        self.assertEqual(int(query.source_bits[0, 0]), (1 << 64)-1)
        self.assertEqual(int(query.count[0, 0]), 64)
        self.assertEqual(query.mean[0, 0, 0], 32.5)

    def test_background_match_is_float32_bits_including_signed_zero(self):
        positive, negative = image(0), image(-0.)
        sources = [original(0, rgb=32, background=positive), original(1, rgb=96, background=negative)]
        table = collect(sources)
        for background, bit, expected in ((positive, 1, 32), (negative, 2, 96)):
            query = table.query(background, [0, 0], unoccluded=np.ones((2, 6), bool))
            self.assertEqual(query.source_bits[0, 0], bit)
            self.assertEqual(query.mean[0, 0, 0], expected)
        changed = positive.copy()
        changed[:, :3, 2] = np.nextafter(np.float32(0), np.float32(1))
        query = table.query(changed, [0, 0], unoccluded=np.ones((2, 6), bool))
        self.assertFalse(query.available.any())
        self.assertFalse(query.source_bits.any())

    def test_any_matching_censored_channel_invalidates_entire_context(self):
        censored = image(70)
        censored[0, 0, 1], censored[0, 1, 2] = 0, 255
        sources = [original(0, rgb=62), original(1, rgb=censored), original(2, rgb=66)]
        query = collect(sources).query(image(100), [0, 0], unoccluded=np.ones((2, 6), bool))
        np.testing.assert_array_equal(query.source_bits[:, :3], 7)
        np.testing.assert_array_equal(query.count[:, :3], 3)
        self.assertFalse(query.available[0, :2].any())
        self.assertTrue(query.censored[0, :2].all())
        np.testing.assert_array_equal(query.mean[0, :2], 0)
        self.assertTrue(query.available[1, :3].all())
        hidden = np.ones((2, 6), bool)
        hidden[0, :2] = False
        sources[1] = original(1, rgb=censored, visible=hidden)
        query = collect(sources).query(image(100), [0, 0], unoccluded=np.ones((2, 6), bool))
        self.assertTrue(query.available[:, :3].all())
        self.assertFalse(query.censored.any())
        np.testing.assert_array_equal(query.source_bits[0, :2], 5)

    def test_censored_different_background_is_not_a_matching_observation(self):
        table = collect([original(0, rgb=0, background=99), original(1, rgb=65)])
        query = table.query(image(100), [0, 0], unoccluded=np.ones((2, 6), bool))
        self.assertTrue(query.available[:, :3].all())
        self.assertFalse(query.censored.any())
        np.testing.assert_array_equal(query.source_bits[:, :3], 2)

    def test_offscreen_emergence_uses_full_next_original_same_art(self):
        first = image(11)
        second = image(11)
        first[:, 0] = 77
        second[:, :3] = np.array([33, 55, 77], np.float32)[None, :, None]
        sources = [original(0, rgb=first, position=(-2, 0)), original(1, rgb=second)]
        query = collect(sources).query(image(100), [-1, 0], unoccluded=np.ones((2, 6), bool))
        np.testing.assert_array_equal(query.mean[:, 0], 55)
        np.testing.assert_array_equal(query.mean[:, 1], 77)
        np.testing.assert_array_equal(query.source_bits[:, 0], 2)
        np.testing.assert_array_equal(query.source_bits[:, 1], 3)
        self.assertFalse(query.available[:, 2:].any())

    def test_no_inside_context_never_becomes_exterior_or_zero_cancellation(self):
        sources = [original(0)]
        table = collect(sources, outside=True)
        query = table.query(image(99), [0, 0], unoccluded=np.ones((2, 6), bool))
        self.assertFalse(query.available[:, :3].any())
        self.assertFalse(query.exterior[:, :3].any())
        self.assertTrue(query.exterior[:, 3:].all())
        np.testing.assert_array_equal(query.mean[:, 3:], 99)
        pair = table.compose_pair(sources[0], image(99), [0, 0], unoccluded=np.ones((2, 6), bool))
        self.assertFalse(pair.available[:, :3].any())
        np.testing.assert_array_equal(pair.image[:, :3], 0)
        self.assertFalse(pair.original_preserved.any())

    def test_exterior_requires_explicit_independent_contract_and_visibility(self):
        source = original(0)
        closed = collect([source])
        opened = collect([source], outside=True)
        visible = np.ones((2, 6), bool)
        visible[1, 4] = False
        for table, expected in ((closed, False), (opened, True)):
            query = table.query(image(0), [40, 40], unoccluded=visible)
            self.assertEqual(bool(query.available[0, 0]), expected)
            self.assertFalse(query.available[1, 4])
            self.assertFalse(query.source_bits.any())
            self.assertFalse(query.count.any())
        with self.assertRaisesRegex(ValueError, 'independent exterior'):
            collect_observed_context_means([source], (2, 3), drawing_id='a',
                expected_fingerprints={0: observation_fingerprint(source)},
                outside_known=True, outside_provenance=None)

    def test_integer_registration_cannot_truncate_or_wrap(self):
        source = original(0)
        for position in ((.5, 0), (0, -.1)):
            with self.assertRaisesRegex(ValueError, 'translation coordinates'):
                collect([original(0, position=position)])
        table = collect([source])
        for position in ((.1, 0), (np.nan, 0), (1 << 63, 0), (True, False)):
            with self.subTest(position=position), self.assertRaises(ValueError):
                table.query(image(100), position, unoccluded=np.ones((2, 6), bool))
        for position in ((-(1 << 63), 0), ((1 << 63)-1, 0)):
            query = table.query(image(100), np.array(position, np.int64), unoccluded=np.ones((2, 6), bool))
            self.assertFalse(query.available.any())
        rotated = np.eye(3); rotated[0, 0] = 2
        with self.assertRaisesRegex(ValueError, 'translation-only'):
            collect([replace(source, local_to_screen=rotated)])

    def test_full_roster_identity_fingerprints_and_clock_are_enforced(self):
        sources = [original(0), original(3)]
        expected = {int(s.source_id): observation_fingerprint(s) for s in sources}
        for bad in (sources[:1], sources[::-1], sources+[sources[1]],
                    [sources[0], original(3, drawing_id='b')], [sources[0], original(3, rgb=65)]):
            with self.subTest(bad=[s.source_id for s in bad]), self.assertRaises(ValueError):
                collect(bad, expected=expected)
        with self.assertRaises(ValueError):
            collect([original(64)])
        with self.assertRaisesRegex(ValueError, 'chronological clocks'):
            collect([original(0, time=1), original(1, time=0)])
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            collect(sources, expected={0: '0'*64, 3: expected[3]})

    def test_source_and_query_arrays_are_private_bytes_backed_and_immutable(self):
        supplied_rgb, supplied_background = image(64), image(100)
        source = original(0, rgb=supplied_rgb, background=supplied_background)
        table = collect([source])
        supplied_rgb[:] = 90; supplied_background[:] = 80
        query_bg, visible = image(100), np.ones((2, 6), bool)
        pair = table.compose_pair(source, query_bg, [0, 0], unoccluded=visible)
        query_bg[:] = 12; visible[:] = False
        np.testing.assert_array_equal(pair.image[:, :3], 64)
        for packet in (table, pair, pair.query, pair.held):
            for field in fields(packet):
                value = getattr(packet, field.name)
                if isinstance(value, np.ndarray):
                    with self.subTest(packet=type(packet).__name__, field=field.name):
                        with self.assertRaises(ValueError):
                            value.setflags(write=True)
        np.testing.assert_array_equal(pair.query.background, 100)
        np.testing.assert_array_equal(table.image[0], 64)

    def test_query_and_pair_only_accept_the_declared_native_array_contract(self):
        table = collect([original(0)])
        for background, visible in ((image(100).astype(np.float64), np.ones((2, 6), bool)),
                (image(np.nan), np.ones((2, 6), bool)), (image(256), np.ones((2, 6), bool)),
                (image(100), np.ones((2, 6), np.uint8)), (image(100, (1, 6)), np.ones((1, 6), bool))):
            with self.assertRaises(ValueError):
                table.query(background, [0, 0], unoccluded=visible)
        for source in (original(1), original(0, rgb=65), original(0, drawing_id='b')):
            with self.assertRaises(ValueError):
                table.compose_pair(source, image(100), [0, 0], unoccluded=np.ones((2, 6), bool))

    def test_pair_uses_float64_query_plus_original_minus_held_in_that_order(self):
        # Different visible contexts need both means, even with an opaque-looking source.
        sources = [original(0, rgb=np.float32(17.125), background=90),
            original(1, rgb=np.float32(19.333334), background=90),
            original(2, rgb=np.float32(81.375), background=100),
            original(3, rgb=np.float32(83.666664), background=100)]
        table = collect(sources)
        result = table.compose_pair(sources[0], image(100), [0, 0], unoccluded=np.ones((2, 6), bool))
        h = (sources[0].image.astype(np.float64)+sources[1].image.astype(np.float64))/2
        q = (sources[2].image.astype(np.float64)+sources[3].image.astype(np.float64))/2
        expected = np.clip(q+(sources[0].image.astype(np.float64)-h), 0, 255).astype(np.float32)
        self.assertEqual(result.image[:, :3].tobytes(), expected[:, :3].tobytes())
        np.testing.assert_array_equal(result.query.source_bits[:, :3], 12)
        np.testing.assert_array_equal(result.held.source_bits[:, :3], 3)
        self.assertFalse(result.original_preserved.any())
        self.assertEqual(result.held_source_id, 0)
        np.testing.assert_array_equal(result.query.position, [0, 0])
        np.testing.assert_array_equal(result.held.position, [0, 0])

    def test_pair_clips_once_and_does_not_add_residual_twice(self):
        for held_rgb, companion_rgb, query_rgb, expected in ((1, 253, 2, 0), (253, 1, 254, 255)):
            sources = [original(0, rgb=held_rgb, background=90),
                original(1, rgb=companion_rgb, background=90), original(2, rgb=query_rgb, background=100)]
            pair = collect(sources).compose_pair(sources[0], image(100), [0, 0], unoccluded=np.ones((2, 6), bool))
            self.assertTrue(pair.available[:, :3].all())
            np.testing.assert_array_equal(pair.image[:, :3], expected)
        sources = [original(0, rgb=60, background=90), original(1, rgb=64, background=90),
            original(2, rgb=80, background=100)]
        pair = collect(sources).compose_pair(sources[0], image(100), [0, 0], unoccluded=np.ones((2, 6), bool))
        np.testing.assert_array_equal(pair.image[:, :3], 78)

    def test_exact_same_terms_copy_original_bits_including_subnormals_and_exterior_zero(self):
        rgb = image(np.nextafter(np.float32(0), np.float32(1)))
        rgb[:, 3:] = -0.
        source = original(0, rgb=rgb)
        table = collect([source], outside=True)
        pair = table.compose_pair(source, source.background, [0, 0], unoccluded=source.unoccluded)
        self.assertTrue(pair.available.all())
        self.assertTrue(pair.original_preserved.all())
        self.assertEqual(pair.image.tobytes(), source.image.tobytes())
        self.assertTrue(np.signbit(pair.image[:, 3:]).all())

    def test_accidentally_equal_means_with_different_evidence_do_not_claim_cancellation(self):
        sources = [original(0, rgb=64, background=90), original(1, rgb=64, background=100)]
        table = collect(sources)
        pair = table.compose_pair(sources[0], image(100), [0, 0], unoccluded=np.ones((2, 6), bool))
        np.testing.assert_array_equal(pair.query.mean, pair.held.mean)
        self.assertFalse(pair.original_preserved.any())
        moved = table.compose_pair(sources[0], image(90), [1, 0], unoccluded=np.ones((2, 6), bool))
        self.assertTrue(moved.available[:, 1:3].all())
        self.assertFalse(moved.original_preserved.any())

    def test_positive_target_opacity_labels_are_refused(self):
        source = original(0)
        labels = np.zeros((2, 6), bool); labels[:, :3] = True
        opaque = replace(source, known_opaque=labels)
        transparent = replace(source, known_transparent=labels)
        for source in (opaque, transparent):
            with self.assertRaisesRegex(ValueError, 'target opacity labels'):
                collect([source])

    def test_float64_parenthesization_and_no_accidental_equal_mean_copy(self):
        tiny = np.nextafter(np.float32(0), np.float32(1))
        sources = [original(i, rgb=value, background=90 if i < 3 else 100)
            for i, value in enumerate((tiny, 127, 129, tiny, 127, 129))]
        pair = collect(sources).compose_pair(sources[0], image(100), [0, 0], unoccluded=np.ones((2, 6), bool))
        self.assertTrue(pair.available[:, :3].all())
        self.assertFalse(pair.original_preserved.any())
        expected = (pair.query.mean[:, :3]
            + (sources[0].image[:, :3].astype(np.float64)-pair.held.mean[:, :3])).astype(np.float32)
        reordered = ((pair.query.mean[:, :3]-pair.held.mean[:, :3])
            + sources[0].image[:, :3].astype(np.float64)).astype(np.float32)
        self.assertEqual(pair.image[:, :3].tobytes(), expected.tobytes())
        self.assertNotEqual(pair.image[:, :3].tobytes(), reordered.tobytes())

    def test_all49_source_context_bits_match_frozen_calibration_semantics(self):
        from probes import moving_context_validation as calibration
        from probes.probe_v15_multiscene import SourceOnlyCase
        sources = []
        for sid in range(49):
            background, rgb = image(100), image(sid+30)
            background[:, 0] = np.float32(-0. if sid % 2 else 0.)
            visible = np.ones((2, 6), bool)
            if sid % 4 == 0:
                visible[0, 2] = False
            if sid % 5 == 0:
                rgb[1, 1, 2] = 255
            sources.append(original(sid, rgb=rgb, background=background,
                position=(sid % 3-1, 0), visible=visible))
        expected = {str(s.source_id): observation_fingerprint(s) for s in sources}
        facade = SourceOnlyCase(tuple(range(49)), ('a',), (2, 3), (2, 6),
            lambda sid: sources[sid], lambda sid: 'a')
        records, translations, _, _, _ = calibration.source_tables(facade, expected, {'a': True})
        table = collect(sources, outside=True)
        np.testing.assert_array_equal(table.translations, translations)
        for position in ((-2, 0), (0, 0), (2, 0), (40, 0)):
            background, visible = image(100), np.ones((2, 6), bool)
            background[:, 0] = -0.
            visible[0, 4] = False
            query = table.query(background, position, unoccluded=visible)
            bits, censored = calibration.context_bits(records['a'], background,
                np.array(position), visible, table.local_shape)
            self.assertEqual(query.source_bits.tobytes(), bits.tobytes())
            self.assertEqual(query.censored.tobytes(), censored.tobytes())
            count = sum(((bits >> np.uint64(sid)) & np.uint64(1)).astype(np.uint8) for sid in range(49))
            np.testing.assert_array_equal(query.count, count)
            exterior = ~calibration.canvas(position, table.local_shape, table.screen_shape) & visible
            np.testing.assert_array_equal(query.exterior, exterior)
            np.testing.assert_array_equal(query.available, exterior | ((bits != 0) & ~censored))

    def test_paired_mean_error_matches_spatial_source_stencil_not_wrong_held_offset(self):
        from probes.context_mean_contrast import mean_contrast_stencil, sample_contrasts
        grains = np.zeros((5, 2, 6, 3), np.float64)
        grains[0] = (np.arange(6, dtype=np.float64)**2/8)[None, :, None]
        grains[4] = ((np.arange(6, dtype=np.float64)+1)/4)[None, :, None]
        sources = []
        for position, sid in enumerate((0, 4)):
            rgb = image(100).astype(np.float64)+grains[sid]
            rgb[:, position:position+3] -= 10
            sources.append(original(sid, rgb=rgb.astype(np.float32), position=(position, 0)))
        table = collect(sources)
        pair = table.compose_pair(sources[0], image(100), [1, 0], unoccluded=np.ones((2, 6), bool))
        x, y = 2, 0
        qids = np.array([sid for sid in table.source_ids if int(pair.query.source_bits[y, x]) & (1 << sid)])
        hids = np.array([sid for sid in table.source_ids if int(pair.held.source_bits[y, x]) & (1 << sid)])
        self.assertEqual(table.source_ids, (0, 4))
        self.assertEqual(int(pair.query.source_bits[y, x]), 17)
        translations = np.zeros((5, 2), np.int64)
        for index, sid in enumerate(table.source_ids):
            translations[sid] = table.translations[index]
        with self.assertRaises(ValueError):
            mean_contrast_stencil(table.translations, pair.query.position, pair.held.position, qids, hids)
        stencil = mean_contrast_stencil(translations, pair.query.position, pair.held.position, qids, hids)
        known = np.full((2, 6), 17, np.uint64)
        measured = sample_contrasts(grains, known, np.array([[x, y]]), stencil)[0]
        error = pair.image[y, x].astype(np.float64)-(90+grains[0, y, x])
        self.assertEqual(error.tobytes(), measured.tobytes())
        self.assertTrue(np.any(error != 0))
        wrong = mean_contrast_stencil(translations, pair.query.position, pair.query.position, qids, hids)
        self.assertEqual(len(wrong.weights), 0)
        self.assertFalse(pair.original_preserved[y, x])


if __name__ == '__main__':
    unittest.main()
