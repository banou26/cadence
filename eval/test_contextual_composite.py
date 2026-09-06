"""Exact contextual RGB controls, independent of scene fixtures and target art."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cadence.contextual_composite import (ARRAY_FIELDS, ContextualCompositeEvidence,
    DEFAULT_MINIMUM_VIEWS, fit_contextual_composite, observation_fingerprint,
    overlay_contextual_composite)
from cadence.inverse_drawing import CompositeObservation, InverseConfig
from probes.v15_scene_pipeline import observation_hash


SHAPE = (2, 3)
PROVENANCE = 'independently declared clean input plus independently measured zero-noise calibration'


def observation(source_id, *, drawing_id='a', background=None, image=None, visible=None, matrix=None):
    b = np.broadcast_to(np.array([30., 70., 120.], np.float32), (4, 6, 3)).copy() if background is None else background
    if image is None:
        image = b.copy()
        image[1:3, 1:4] = np.array([[[30., 70., 120.], [0., 0., 0.], [63., 76., 78.]],
            [[120., 180., 90.], [30., 70., 120.], [200., 100., 50.]]], np.float32)
    if matrix is None:
        matrix = np.eye(3); matrix[:2, 2] = [1, 1]
    return CompositeObservation(source_id, drawing_id, source_id/24, image, b, matrix,
        np.ones(b.shape[:2], bool) if visible is None else visible)


def clean(observations, shape=SHAPE, **kwargs):
    return fit_contextual_composite(observations, shape, zero_noise_confirmed=True,
        zero_noise_provenance=PROVENANCE, **kwargs)


class ContextualCompositeTests(unittest.TestCase):
    def test_exact_composite_moves_intact_without_any_alpha_semantics(self):
        first, second = observation(0), observation(1)
        evidence = clean(iter((first, second)))
        matrix = first.local_to_screen.copy(); matrix[0, 2] += 1
        result = evidence.query(first.background, matrix, unoccluded=first.unoccluded)
        np.testing.assert_array_equal(result.image[1:3, 2:5], first.image[1:3, 1:4])
        self.assertEqual(int(result.supported.sum()), 6)
        self.assertFalse(result.supported[0].any())
        self.assertFalse(hasattr(result, 'alpha'))
        self.assertFalse(hasattr(evidence, 'alpha'))
        self.assertEqual(DEFAULT_MINIMUM_VIEWS, InverseConfig().minimum_views)
        self.assertEqual(DEFAULT_MINIMUM_VIEWS, 2)

    def test_unconfirmed_or_noisy_constancy_always_abstains(self):
        first, second = observation(0), observation(1)
        # Identical repeated RGB can include a stationary nuisance pattern.
        for provenance in (None, 'declared noisy source, including stationary correlated grain'):
            evidence = fit_contextual_composite((first, second), SHAPE,
                zero_noise_confirmed=False, zero_noise_provenance=provenance)
            self.assertEqual(evidence.summary()['consistent_source_pixels'], 6)
            result = evidence.query(first.background, first.local_to_screen, unoccluded=first.unoccluded)
            self.assertFalse(result.supported.any())
            self.assertFalse(result.image.any())

    def test_minimum_views_and_all_offscreen_sources_never_fill_missing_pixels(self):
        first = observation(0)
        one = clean((first,))
        self.assertFalse(one.query(first.background, first.local_to_screen,
            unoccluded=first.unoccluded).supported.any())
        matrix = np.eye(3); matrix[0, 2] = -3
        missing = clean((replace(first, local_to_screen=matrix), replace(observation(1), local_to_screen=matrix)))
        self.assertEqual(missing.summary()['never_observed_pixels'], 6)
        self.assertFalse(missing.query(first.background, first.local_to_screen,
            unoccluded=first.unoccluded).supported.any())

    def test_next_float_background_and_signed_zero_are_not_exact_matches(self):
        first, second = observation(0), observation(1)
        evidence = clean((first, second))
        query = first.background.copy()
        query[1, 1, 0] = np.nextafter(query[1, 1, 0], np.float32(np.inf))
        result = evidence.query(query, first.local_to_screen, unoccluded=first.unoccluded)
        self.assertEqual(int(result.supported.sum()), 5)
        changed = second.background.copy(); changed[1, 1, 0] = query[1, 1, 0]
        varied = clean((first, replace(second, background=changed)))
        self.assertFalse(varied.same_background[0, 0])
        self.assertFalse(varied.query(first.background, first.local_to_screen,
            unoccluded=first.unoccluded).supported[1, 1])
        b = first.background.copy(); b[1, 1, 0] = 0.
        positive = replace(first, background=b)
        negative_b = b.copy(); negative_b[1, 1, 0] = -0.
        signed = clean((positive, replace(second, background=negative_b)))
        self.assertFalse(signed.same_background[0, 0])

    def test_inconsistent_image_is_rejected_even_with_exact_background(self):
        first, second = observation(0), observation(1)
        image = second.image.copy()
        image[1, 2, 2] = np.nextafter(image[1, 2, 2], np.float32(np.inf))
        evidence = clean((first, replace(second, image=image)))
        self.assertTrue(evidence.same_background.all())
        self.assertFalse(evidence.same_image[0, 1])
        result = evidence.query(first.background, first.local_to_screen, unoccluded=first.unoccluded)
        self.assertEqual(int(result.supported.sum()), 5)
        self.assertFalse(result.supported[1, 2])

    def test_artworks_cannot_share_observations(self):
        first, other = observation(0), observation(1, drawing_id='b')
        with self.assertRaisesRegex(ValueError, 'one drawing'):
            clean((first, other))
        b = clean((other, observation(2, drawing_id='b')))
        with self.assertRaisesRegex(ValueError, 'same drawing'):
            b.verify_source(first)

    def test_registered_partial_view_and_query_occlusion_remain_unknown(self):
        matrix = np.eye(3); matrix[:2, 2] = [-2, 0]
        first, second = observation(0, matrix=matrix), observation(1, matrix=matrix)
        evidence = clean((first, second))
        np.testing.assert_array_equal(evidence.count, [[0, 0, 2], [0, 0, 2]])
        moved = np.eye(3)
        result = evidence.query(first.background, moved, unoccluded=first.unoccluded)
        self.assertEqual(int(result.supported.sum()), 2)
        self.assertFalse(result.supported[:, :2].any())
        visible = first.unoccluded.copy(); visible[0, 2] = False
        result = evidence.query(first.background, moved, unoccluded=visible)
        self.assertEqual(int(result.supported.sum()), 1)
        visible = first.unoccluded.copy(); visible[1, 1] = False
        occluded = clean((observation(0, visible=visible), observation(1, visible=visible)))
        self.assertEqual(occluded.count[0, 0], 0)
        self.assertFalse(occluded.query(first.background, observation(0).local_to_screen,
            unoccluded=first.unoccluded).supported[1, 1])

    def test_source_replay_matches_existing_hashes_and_refuses_any_changed_source(self):
        sources = (observation(0), observation(1))
        evidence = clean(iter(sources))
        for value in sources:
            self.assertEqual(observation_fingerprint(value), observation_hash(value))
            evidence.verify_source(value)
        evidence.verify_sources(iter(sources))
        image = sources[0].image.copy(); image[0, 0, 0] += 1
        changed = replace(sources[0], image=image)
        with self.assertRaisesRegex(ValueError, 'changed after evidence freeze'):
            evidence.verify_source(changed)
        with self.assertRaisesRegex(ValueError, 'did not reproduce'):
            evidence.verify_sources((changed, sources[1]))
        with self.assertRaises(ValueError):
            evidence.verify_sources(sources[:1])

    def test_npz_json_restore_is_immutable_and_query_equivalent(self):
        first, second = observation(0), observation(1)
        evidence = clean((first, second))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'context.npz'
            np.savez_compressed(path, **evidence.to_arrays())
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            metadata = json.loads(json.dumps(evidence.summary(), allow_nan=False))
            restored = ContextualCompositeEvidence.from_arrays(arrays, metadata)
        restored.verify_sources((first, second))
        for key in ARRAY_FIELDS:
            self.assertEqual(getattr(evidence, key).tobytes(), getattr(restored, key).tobytes())
            self.assertFalse(getattr(restored, key).flags.writeable)
            with self.assertRaises(ValueError):
                getattr(restored, key).setflags(write=True)
        first_result = evidence.query(first.background, first.local_to_screen, unoccluded=first.unoccluded)
        restored_result = restored.query(first.background, first.local_to_screen, unoccluded=first.unoccluded)
        np.testing.assert_array_equal(first_result.image, restored_result.image)
        np.testing.assert_array_equal(first_result.supported, restored_result.supported)

    def test_overlay_only_adds_support_and_preserves_all_other_bytes(self):
        first, second = observation(0), observation(1)
        evidence = clean((first, second))
        base = first.image.astype(np.float64)*.7
        base[0, 0, 0] = -0.
        supported = np.ones(base.shape[:2], bool); supported[1:3, 1:4] = False
        supported[1, 1] = True
        old_rgb, old_support = base.tobytes(), supported.tobytes()
        result = overlay_contextual_composite(base, supported, evidence, first.background,
            first.local_to_screen, unoccluded=first.unoccluded)
        self.assertEqual(int(result.applied.sum()), 5)
        self.assertEqual(result.image[~result.applied].tobytes(), base[~result.applied].tobytes())
        self.assertEqual(base.tobytes(), old_rgb)
        self.assertEqual(supported.tobytes(), old_support)
        self.assertTrue(result.supported.all())
        all_known = np.ones_like(supported)
        unchanged = overlay_contextual_composite(base, all_known, evidence, first.background,
            first.local_to_screen, unoccluded=first.unoccluded)
        self.assertIs(unchanged.image, base)
        self.assertIs(unchanged.supported, all_known)
        noisy = fit_contextual_composite((first, second), SHAPE)
        unchanged = overlay_contextual_composite(base, supported, noisy, first.background,
            first.local_to_screen, unoccluded=first.unoccluded)
        self.assertIs(unchanged.image, base)
        self.assertIs(unchanged.supported, supported)

    def test_source_and_query_are_independent_and_source_residual_anchor_is_exact(self):
        first, second = observation(0), observation(1)
        evidence = clean((first, second))
        base = np.full(first.image.shape, 17., np.float64)
        known = np.zeros(first.image.shape[:2], bool)
        source = overlay_contextual_composite(base, known, evidence, first.background,
            first.local_to_screen, unoccluded=first.unoccluded)
        residual = first.image.astype(np.float64)-source.image
        query = overlay_contextual_composite(base, known, evidence, first.background,
            first.local_to_screen, unoccluded=first.unoccluded)
        restored = (query.image+residual).astype(np.float32)
        self.assertEqual(restored.tobytes(), first.image.tobytes())
        changed_b = first.background.copy(); changed_b[1, 1, 0] += 1
        query = overlay_contextual_composite(base, known, evidence, changed_b,
            first.local_to_screen, unoccluded=first.unoccluded)
        self.assertTrue(source.supported[1, 1])
        self.assertFalse(query.supported[1, 1])

    def test_invalid_inputs_and_restoration_are_rejected(self):
        first, second = observation(0), observation(1)
        for kwargs in (dict(zero_noise_confirmed=True), dict(minimum_views=0), dict(minimum_views=True),
                       dict(zero_noise_confirmed='yes'), dict(zero_noise_provenance=' ')):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                fit_contextual_composite((first, second), SHAPE, **kwargs)
        for values in ((), (first, first), (second, first), (object(),)):
            with self.assertRaises(ValueError):
                clean(values)
        matrix = first.local_to_screen.copy(); matrix[0, 2] += .5
        with self.assertRaises(ValueError):
            clean((replace(first, local_to_screen=matrix),))
        evidence = clean((first, second))
        with self.assertRaises(ValueError):
            evidence.query(first.background.astype(np.float64), first.local_to_screen, unoccluded=first.unoccluded)
        with self.assertRaises(ValueError):
            evidence.query(first.background, first.local_to_screen, unoccluded=first.unoccluded.astype(float))
        matrix = first.local_to_screen.copy(); matrix[2, 0] = 1
        with self.assertRaises(ValueError):
            evidence.query(first.background, matrix, unoccluded=first.unoccluded)
        metadata = evidence.summary(); metadata['shape'] = [3, 2]
        with self.assertRaises(ValueError):
            ContextualCompositeEvidence.from_arrays(evidence.to_arrays(), metadata)


if __name__ == '__main__':
    unittest.main()
