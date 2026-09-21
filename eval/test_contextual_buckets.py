"""Independent exact-context controls without scene truth or fitted alpha."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import weakref

import numpy as np

from cadence.contextual_buckets import (ARRAY_FIELDS, ContextualBucketEvidence,
    DEFAULT_MINIMUM_VIEWS, fit_contextual_buckets)
from cadence.contextual_composite import fit_contextual_composite, observation_fingerprint
from cadence.inverse_drawing import CompositeObservation


PROVENANCE = 'independent declared clean source and independently measured zero-noise calibration'
SHAPE = (2, 3)


def observation(source_id, *, drawing_id='a', background=None, image=None,
                visible=None, matrix=None, screen_shape=SHAPE):
    background = np.full((*screen_shape, 3), 64., np.float32) if background is None else background
    image = np.full_like(background, 112.) if image is None else image
    matrix = np.eye(3) if matrix is None else matrix
    visible = np.ones(background.shape[:2], bool) if visible is None else visible
    return CompositeObservation(source_id, drawing_id, source_id/24, image, background, matrix, visible)


def clean(sources, shape=SHAPE, **kwargs):
    return fit_contextual_buckets(sources, shape, zero_noise_confirmed=True,
        zero_noise_provenance=PROVENANCE, **kwargs)


def query(evidence, source, **kwargs):
    return evidence.query(kwargs.get('background', source.background),
        kwargs.get('matrix', source.local_to_screen),
        unoccluded=kwargs.get('visible', source.unoccluded))


class ContextualBucketTests(unittest.TestCase):
    def test_other_background_contexts_do_not_veto_repeated_exact_bucket(self):
        first, second = observation(0), observation(2)
        other = observation(1, background=np.full((2, 3, 3), 180., np.float32),
            image=np.full((2, 3, 3), 90., np.float32))
        evidence = clean((first, other, second))
        result = query(evidence, first)
        self.assertEqual(result.image.tobytes(), first.image.tobytes())
        self.assertTrue(result.supported.all())
        self.assertFalse(query(evidence, other).supported.any())
        old = fit_contextual_composite((first, other, second), SHAPE,
            zero_noise_confirmed=True, zero_noise_provenance=PROVENANCE)
        self.assertFalse(query(old, first).supported.any())
        self.assertEqual(evidence.summary()['stored_buckets'], 12)
        self.assertEqual(evidence.summary()['eligible_buckets'], 6)

    def test_multiple_valid_background_buckets_return_their_own_pixels(self):
        sources = tuple(observation(i, background=np.full((2, 3, 3), 32.+64*(i % 2), np.float32),
            image=np.full((2, 3, 3), 80.+32*(i % 2), np.float32)) for i in range(4))
        evidence = clean(sources)
        for source in sources:
            self.assertTrue(query(evidence, source).supported.all())
            self.assertEqual(query(evidence, source).image.tobytes(), source.image.tobytes())
        self.assertEqual(evidence.summary()['eligible_buckets'], 12)

    def test_same_background_inconsistency_is_permanent_and_local_to_bucket(self):
        first = observation(0)
        other_b = np.full((2, 3, 3), 128., np.float32)
        other = observation(1, background=other_b)
        changed = first.image.copy()
        changed[0, 1, 2] = np.nextafter(changed[0, 1, 2], np.float32(np.inf))
        sources = (first, other, observation(2, image=changed),
            observation(3, background=other_b), observation(4))
        evidence = clean(sources)
        result = query(evidence, first)
        self.assertEqual(int(result.supported.sum()), 5)
        self.assertFalse(result.supported[0, 1])
        self.assertTrue(query(evidence, other).supported.all())
        self.assertEqual(evidence.summary()['inconsistent_image_buckets'], 1)

    def test_exact_composite_does_not_establish_identifiable_alpha(self):
        # Both opaque P=112 and fractional P=80, alpha=.5 explain I=112 at B=64.
        background = np.full((2, 3, 3), 64., np.float32)
        opaque = np.full_like(background, 112.)
        fractional = np.full_like(background, 80.)+(np.float32(1)-np.float32(.5))*background
        np.testing.assert_array_equal(opaque, fractional)
        first, second = observation(0, image=opaque), observation(1, image=fractional)
        evidence = clean((first, second))
        self.assertTrue(query(evidence, first).supported.all())
        self.assertFalse(hasattr(evidence, 'alpha'))
        self.assertFalse(hasattr(query(evidence, first), 'alpha'))
        novel = background.copy(); novel[0, 0] += 1
        self.assertFalse(query(evidence, first, background=novel).supported[0, 0])

    def test_stationary_noisy_constancy_does_not_authorize_a_clean_branch(self):
        first, second = observation(0), observation(1)
        for provenance in (None, 'declared grain source including stationary correlated noise'):
            evidence = fit_contextual_buckets((first, second), SHAPE,
                zero_noise_confirmed=False, zero_noise_provenance=provenance)
            self.assertFalse(query(evidence, first).supported.any())
            self.assertFalse(query(evidence, first).image.any())
            self.assertEqual(evidence.summary()['stored_buckets'], 0)
            self.assertEqual(evidence.source_fingerprints,
                (observation_fingerprint(first), observation_fingerprint(second)))
            evidence.verify_sources((first, second))

    def test_background_next_float_and_signed_zero_are_distinct_keys(self):
        b = np.zeros((2, 3, 3), np.float32)
        first, second = observation(0, background=b), observation(1, background=b)
        evidence = clean((first, second))
        for value in (np.float32(-0.), np.nextafter(np.float32(0), np.float32(1))):
            changed = b.copy(); changed[0, 0, 0] = value
            result = query(evidence, first, background=changed)
            self.assertEqual(int(result.supported.sum()), 5)
            self.assertFalse(result.supported[0, 0])
        neg_b = b.copy(); neg_b[0, 0, 0] = -0.
        negative = observation(2, background=neg_b)
        full = clean((first, second, negative, observation(3, background=neg_b)))
        self.assertTrue(query(full, first).supported.all())
        self.assertTrue(query(full, negative).supported.all())
        self.assertEqual(len(full.pixel_index), 7)

    def test_signed_zero_image_difference_rejects_same_background_bucket(self):
        image = np.zeros((2, 3, 3), np.float32)
        first = observation(0, image=image)
        image[0, 0, 1] = -0.
        evidence = clean((first, observation(1, image=image)))
        self.assertFalse(query(evidence, first).supported[0, 0])

    def test_one_view_singleton_context_and_source_repetition_do_not_count_twice(self):
        first = observation(0)
        self.assertEqual(DEFAULT_MINIMUM_VIEWS, 2)
        self.assertFalse(query(clean((first,)), first).supported.any())
        with self.assertRaises(ValueError):
            clean((first, first))
        with self.assertRaises(ValueError):
            clean((first, observation(1)), minimum_views=1)
        evidence = clean((first, observation(1)), minimum_views=3)
        self.assertFalse(query(evidence, first).supported.any())

    def test_frozen_sparse_candidate_mask_prevents_unrequested_evidence(self):
        mask = np.zeros(SHAPE, bool); mask[0, 1] = True
        first, second = observation(0), observation(1)
        evidence = clean((first, second), candidate_mask=mask)
        mask[:] = True
        self.assertEqual(evidence.pixel_index.tolist(), [1])
        self.assertEqual(query(evidence, first).supported.tolist(), [[False, True, False], [False, False, False]])
        self.assertEqual(evidence.summary()['candidate_pixels'], 1)
        empty = clean((first, second), candidate_mask=np.zeros(SHAPE, bool))
        self.assertEqual(empty.summary()['stored_buckets'], 0)
        self.assertFalse(query(empty, first).supported.any())

    def test_registration_cropping_and_partial_occlusion_preserve_missing_support(self):
        matrix = np.eye(3); matrix[:2, 2] = [-2, 0]
        first, second = observation(0, matrix=matrix), observation(1, matrix=matrix)
        evidence = clean((first, second))
        result = query(evidence, first, matrix=np.eye(3))
        self.assertEqual(result.supported.tolist(), [[False, False, True], [False, False, True]])
        visible = first.unoccluded.copy(); visible[1, 2] = False
        result = query(evidence, first, matrix=np.eye(3), visible=visible)
        self.assertEqual(int(result.supported.sum()), 1)
        original_visible = first.unoccluded.copy(); original_visible[0, 0] = False
        occluded = clean((replace(first, unoccluded=original_visible),
            replace(second, unoccluded=original_visible)))
        self.assertEqual(occluded.pixel_index.tolist(), [5])
        offscreen = np.eye(3); offscreen[0, 2] = -3
        absent = clean((replace(first, local_to_screen=offscreen),
            replace(second, local_to_screen=offscreen)))
        self.assertEqual(absent.summary()['observed_candidate_pixels'], 0)
        self.assertFalse(query(absent, first).supported.any())

    def test_integer_transport_copies_exact_art_and_uses_query_context(self):
        shape = (4, 6)
        image = np.arange(np.prod((*shape, 3)), dtype=np.float32).reshape(*shape, 3)
        matrix = np.eye(3); matrix[:2, 2] = [1, 1]
        first = observation(0, screen_shape=shape, image=image, matrix=matrix)
        second = observation(1, screen_shape=shape, image=image, matrix=matrix)
        evidence = clean((first, second))
        moved = matrix.copy(); moved[0, 2] = 2
        result = query(evidence, first, matrix=moved)
        self.assertEqual(result.image[1:3, 2:5].tobytes(), image[1:3, 1:4].tobytes())
        self.assertEqual(int(result.supported.sum()), 6)
        changed = first.background.copy(); changed[1, 2, 0] += 1
        self.assertFalse(query(evidence, first, matrix=moved, background=changed).supported[1, 2])

    def test_art_identity_source_order_and_invalid_geometry_fail_closed(self):
        first, second = observation(0), observation(1)
        for sources in ((), (second, first), (first, observation(2, drawing_id='b')), (object(),)):
            with self.assertRaises(ValueError):
                clean(sources)
        evidence = clean((first, second))
        with self.assertRaises(ValueError):
            evidence.verify_source(observation(0, drawing_id='b'))
        for matrix in (np.diag([2., 1., 1.]), np.array([[1., 0., .5], [0., 1., 0.], [0., 0., 1.]])):
            with self.assertRaises(ValueError):
                clean((replace(first, local_to_screen=matrix),))
            with self.assertRaises(ValueError):
                query(evidence, first, matrix=matrix)

    def test_full_source_replay_detects_pixels_even_outside_candidate_mask(self):
        first, second = observation(0), observation(1)
        mask = np.zeros(SHAPE, bool); mask[0, 0] = True
        evidence = clean((first, second), candidate_mask=mask)
        evidence.verify_sources(iter((first, second)))
        image = first.image.copy(); image[1, 2, 2] += 1
        altered = replace(first, image=image)
        with self.assertRaisesRegex(ValueError, 'changed after evidence freeze'):
            evidence.verify_source(altered)
        with self.assertRaisesRegex(ValueError, 'did not reproduce'):
            evidence.verify_sources((altered, second))
        with self.assertRaises(ValueError):
            evidence.verify_sources((first,))

    def test_round_trip_is_immutable_and_rejects_tampered_metadata_or_arrays(self):
        first, second = observation(0), observation(1)
        evidence = clean((first, second))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'buckets.npz'
            np.savez_compressed(path, **evidence.to_arrays())
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            metadata = json.loads(json.dumps(evidence.summary(), allow_nan=False))
            restored = ContextualBucketEvidence.from_arrays(arrays, metadata)
        restored.verify_sources((first, second))
        for key in ARRAY_FIELDS:
            self.assertEqual(getattr(evidence, key).tobytes(), getattr(restored, key).tobytes())
            with self.assertRaises(ValueError):
                getattr(restored, key).setflags(write=True)
        self.assertEqual(query(restored, first).image.tobytes(), first.image.tobytes())
        altered = dict(metadata, eligible_buckets=123)
        with self.assertRaises(ValueError):
            ContextualBucketEvidence.from_arrays(arrays, altered)
        broken = {key: value.copy() for key, value in arrays.items()}
        broken['pixel_index'][1] = broken['pixel_index'][0]
        with self.assertRaises(ValueError):
            ContextualBucketEvidence.from_arrays(broken, metadata)
        with self.assertRaises(ValueError):
            replace(evidence, count=evidence.count+1)

    def test_source_stream_is_not_retained_and_repeated_context_storage_is_compact(self):
        references = []
        def originals():
            for index in range(49):
                if references:
                    self.assertIsNone(references[-1]())
                source = observation(index)
                references.append(weakref.ref(source))
                yield source
                del source
        evidence = clean(originals())
        self.assertTrue(all(reference() is None for reference in references))
        self.assertEqual(len(evidence.pixel_index), 6)
        self.assertEqual(evidence.count.tolist(), [49]*6)
        self.assertEqual(evidence.summary()['retained_source_images'], 0)
        self.assertLess(evidence.summary()['evidence_bytes'], 49*6*3*4)

    def test_independent_dictionary_reference_covers_context_merges_and_visibility(self):
        rng = np.random.default_rng(1507)
        candidates = rng.random((4, 5)) > .25
        sources, expected = [], {}
        for index in range(12):
            b = rng.integers(0, 3, (4, 5, 3)).astype(np.float32)*64
            # Every pair repeats one complete source context, except a poisoned cell.
            if index % 2:
                b = sources[-1].background.copy()
            image = np.float32(40)+np.float32(.5)*b
            if index == 7:
                image[1, 1, 0] += 1
            visible = rng.random((4, 5)) > .15
            source = observation(index, background=b, image=image, visible=visible)
            sources.append(source)
            for y in range(4):
                for x in range(5):
                    if candidates[y, x] and visible[y, x]:
                        key = (y*5+x, source.background[y, x].tobytes())
                        expected.setdefault(key, []).append(source.image[y, x].tobytes())
        evidence = clean(iter(sources), shape=(4, 5), candidate_mask=candidates)
        self.assertEqual(len(evidence.pixel_index), len(expected))
        for source in sources:
            result = query(evidence, source)
            for y in range(4):
                for x in range(5):
                    values = expected.get((y*5+x, source.background[y, x].tobytes()), [])
                    accepted = (source.unoccluded[y, x] and len(values) >= 2 and len(set(values)) == 1)
                    self.assertEqual(bool(result.supported[y, x]), accepted)
                    if accepted:
                        self.assertEqual(result.image[y, x].tobytes(), values[0])
        evidence.verify_sources(sources)

    def test_invalid_clean_contract_mask_query_and_count_are_rejected(self):
        sources = (observation(0), observation(1))
        for kwargs in (dict(zero_noise_confirmed=True), dict(zero_noise_confirmed='yes'),
                dict(zero_noise_provenance=' '), dict(minimum_views=True), dict(minimum_views=1),
                dict(candidate_mask=np.zeros(SHAPE)), dict(candidate_mask=np.zeros((3, 2), bool))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fit_contextual_buckets(sources, SHAPE, **kwargs)
        evidence = clean(sources)
        for kwargs in (dict(background=sources[0].background.astype(np.float64)),
                dict(visible=sources[0].unoccluded.astype(float)),
                dict(background=np.full((2, 3, 3), np.nan, np.float32))):
            with self.assertRaises(ValueError):
                query(evidence, sources[0], **kwargs)
        with self.assertRaises(ValueError):
            replace(evidence, zero_noise_confirmed=False)


if __name__ == '__main__':
    unittest.main()
