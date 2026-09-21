"""Fixed tiny controls with explicitly supplied masks/held groups, not recovery."""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from cadence.held_layer_pooling import (HeldObservation, HeldPoolingConfig,
    _masked_rmse_surface, pool_held_observations)


def artwork():
    values = np.random.default_rng(109).uniform(25, 230, (14, 16, 3)).astype(np.float32)
    mask = np.ones((14, 16), bool)
    mask[:3, :4] = False
    mask[8:11, 6:9] = False
    return values, mask


def observation(sid, origin=(30, 28), *, camera=(0, 0), noise=0., values=None,
                observed=None, redraw=None, shape=(80, 100)):
    values, full = artwork() if values is None else (values, artwork()[1])
    y, x = np.indices(shape)
    background = np.stack([15+(x-camera[0]) % 17, 15+(y-camera[1]) % 19,
        15+(x+y-camera[0]-camera[1]) % 13], axis=2).astype(np.float32)
    px, py = origin
    h, w = full.shape
    state = values.copy()
    if redraw is not None:
        state[redraw] = 255-state[redraw]
    # Cropped rendering is used only to construct the explicit clipping control.
    sx, sy, ex, ey = max(0, px), max(0, py), min(shape[1], px+w), min(shape[0], py+h)
    local = (slice(sy-py, ey-py), slice(sx-px, ex-px))
    mask = full[local]
    background[sy:ey, sx:ex][mask] = state[local][mask]
    if noise:
        background += np.random.default_rng(700+sid).normal(0, noise, background.shape).astype(np.float32)
        background = np.clip(background, 0, 255)
    selected = full.copy() if observed is None else observed.copy()
    return HeldObservation(sid, background, origin, selected)


class HeldLayerPoolingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.threads)

    def pool(self, rows, **kwargs):
        return pool_held_observations(rows, reference_frame_id=rows[0].frame_id, **kwargs)

    def assert_refused(self, result, status):
        self.assertEqual(result.status, 'refused')
        self.assertTrue(any(row.status == status for row in result.registrations))
        self.assertIsNone(result.pooled_mask)
        self.assertIsNone(result.pooled_origin)
        self.assertEqual(dict(result.projected_masks), {})

    def test_scalar_masked_ssd_matches_every_search_candidate(self):
        rng = np.random.default_rng(123)
        template = rng.uniform(0, 255, (6, 7, 3)).astype(np.float32)
        window = rng.uniform(0, 255, (10, 12, 3)).astype(np.float32)
        mask = rng.random((6, 7)) > .3
        actual = _masked_rmse_surface(window, template, mask)
        expected = np.zeros((5, 6), np.float64)
        for y in range(5):
            for x in range(6):
                difference = window[y:y+6, x:x+7][mask].astype(np.float64)-template[mask]
                expected[y, x] = np.sqrt(np.mean(difference**2))
        np.testing.assert_allclose(actual, expected, atol=.0001, rtol=0)

    def test_clean_identity_is_measured_not_a_fallback(self):
        rows = [observation(0), observation(1)]
        result = self.pool(rows)
        self.assertEqual(result.status, 'pooled_registration_proposal')
        self.assertEqual(result.registrations[1].reference_origin, (30, 28))
        self.assertEqual(result.registrations[1].status, 'registered_proposal')
        self.assertGreater(result.registrations[1].candidate_count, 1)
        np.testing.assert_array_equal(result.pooled_mask, artwork()[1])
        self.assertEqual(result.pooled_origin, (0, 0))

    def test_camera_only_and_independently_moving_drawings_do_not_smear(self):
        for camera in ((5, -3), (-7, 4)):
            with self.subTest(camera=camera):
                rows = [observation(0), observation(1, (35, 25), camera=camera),
                    observation(2, (23, 33), camera=(10, -8))]
                result = self.pool(rows)
                self.assertEqual(result.status, 'pooled_registration_proposal')
                self.assertEqual([row.reference_origin for row in result.registrations],
                    [(30, 28), (35, 25), (23, 33)])
                np.testing.assert_array_equal(result.pooled_mask, artwork()[1])
                self.assertEqual(int(result.pooled_mask.sum()), int(artwork()[1].sum()))
                for row in rows:
                    expected = np.zeros(row.image.shape[:2], bool)
                    x, y = row.origin
                    expected[y:y+14, x:x+16] = artwork()[1]
                    np.testing.assert_array_equal(result.projected_masks[row.frame_id], expected)

    def test_different_observed_bbox_origins_are_not_registration_origins(self):
        values, full = artwork()
        first = observation(0)
        second = observation(1, (35, 25), camera=(-7, 4))
        first = replace(first, mask=full[:, :8].copy())
        second = replace(second, origin=(43, 25), mask=full[:, 8:].copy())
        result = self.pool([first, second])
        self.assertEqual(result.status, 'pooled_registration_proposal')
        self.assertEqual(result.registrations[1].reference_origin, (35, 25))
        self.assertNotEqual(result.registrations[1].reference_origin, second.origin)
        np.testing.assert_array_equal(result.pooled_mask, full)

    def test_camera_coordinate_union_smears_but_registered_union_does_not(self):
        rows = [observation(0), observation(1, (35, 25), camera=(-7, 4)),
            observation(2, (23, 33), camera=(10, -8))]
        # These are isolated evaluation metadata, never registration arguments.
        camera_spots = [(0, 0), (7, -4), (-10, 8)]
        old_origins = [(row.origin[0]+spot[0], row.origin[1]+spot[1])
            for row, spot in zip(rows, camera_spots)]
        left = min(x for x, y in old_origins)
        top = min(y for x, y in old_origins)
        right = max(x+16 for x, y in old_origins)
        bottom = max(y+14 for x, y in old_origins)
        camera_union = np.zeros((bottom-top, right-left), bool)
        for row, (x, y) in zip(rows, old_origins):
            camera_union[y-top:y-top+14, x-left:x-left+16] |= row.mask
        result = self.pool(rows)
        self.assertEqual(int(camera_union.sum()), 581)
        self.assertEqual(int(result.pooled_mask.sum()), 203)
        np.testing.assert_array_equal(result.pooled_mask, artwork()[1])

    def test_canonical_union_can_extend_left_of_reference_crop(self):
        full = artwork()[1]
        first = replace(observation(0), origin=(38, 28), mask=full[:, 8:].copy())
        second = observation(1, (34, 26))
        result = self.pool([first, second])
        self.assertEqual(result.status, 'pooled_registration_proposal')
        self.assertEqual(result.registrations[1].reference_origin, (42, 26))
        self.assertEqual(result.pooled_origin, (-8, 0))
        np.testing.assert_array_equal(result.pooled_mask, full)

    def test_fixed_independent_grain_same_art_remains_a_proposal(self):
        result = self.pool([observation(0, noise=1.7), observation(1, (36, 24), noise=1.7)])
        self.assertEqual(result.status, 'pooled_registration_proposal')
        self.assertEqual(result.registrations[1].reference_origin, (36, 24))
        self.assertGreater(result.registrations[1].best_rmse, 0)
        self.assertLess(result.registrations[1].best_rmse, HeldPoolingConfig().maximum_match_rmse)
        self.assertFalse(result.contract['noise_guarantee_calibrated'])

    def test_optional_analysis_blur_does_not_modify_or_emit_rgb(self):
        rows = [observation(0, noise=1.7), observation(1, (34, 26), noise=1.7)]
        before = [row.image.copy() for row in rows]
        result = self.pool(rows, config=HeldPoolingConfig(analysis_blur_sigma=.5))
        self.assertEqual(result.status, 'pooled_registration_proposal')
        for row, image in zip(rows, before):
            np.testing.assert_array_equal(row.image, image)
        self.assertFalse(result.contract['original_rgb_modified'])
        self.assertFalse(result.contract['output_rgb_emitted'])
        self.assertFalse(result.contract['grain_removed_from_output'])

    def test_flat_reference_is_refused(self):
        rows = [observation(0), observation(1)]
        for row in rows:
            row.image[:] = (50, 100, 150)
        self.assert_refused(self.pool(rows), 'insufficient_reference_texture')

    def test_identical_candidates_are_refused_without_identity_fallback(self):
        first = observation(0)
        second = observation(1)
        values, full = artwork()
        # Repeated3-pixel pattern creates many exact placements inside the search.
        tile = np.array([30, 120, 220], np.float32)
        for row in (first, second):
            row.image[:] = tile[np.indices(row.image.shape[:2])[1] % 3][..., None]
        result = self.pool([first, second])
        self.assert_refused(result, 'ambiguous_match')
        self.assertIsNone(result.registrations[1].reference_origin)

    def test_large_in_mask_redraw_is_refused(self):
        rows = [observation(0), observation(1, (34, 26), redraw=artwork()[1])]
        self.assert_refused(self.pool(rows), 'high_mismatch')

    def test_redraw_outside_reference_mask_is_explicitly_not_detectable(self):
        full = artwork()[1]
        first = replace(observation(0), mask=full[:, :8].copy())
        redraw = np.zeros_like(full)
        redraw[:, 8:] = full[:, 8:]
        second = observation(1, (34, 26), redraw=redraw)
        result = self.pool([first, second])
        self.assertEqual(result.status, 'pooled_registration_proposal')
        self.assertFalse(result.contract['artwork_identity_inferred'])
        self.assertTrue(result.contract['proposal_only'])
        self.assertTrue(any('outside the reference mask' in line for line in result.contract['limitations']))

    def test_wrong_search_center_and_boundary_winner_are_refused(self):
        target = observation(1, (45, 28))
        target = replace(target, origin=(30, 28))
        self.assert_refused(self.pool([observation(0), target]), 'high_mismatch')
        target = replace(observation(1, (42, 28)), origin=(30, 28))
        self.assert_refused(self.pool([observation(0), target]), 'search_boundary')

    def test_clipped_reference_or_observation_refuses_entire_pool(self):
        self.assert_refused(self.pool([observation(0, (-3, 28)), observation(1)]), 'reference_clipped')
        self.assert_refused(self.pool([observation(0), observation(1, (0, 28))]), 'observation_clipped')
        result = self.pool([observation(0), observation(1), observation(2, (0, 28))])
        self.assert_refused(result, 'observation_clipped')
        self.assertEqual(result.registrations[1].status, 'registered_proposal')

    def test_inputs_preserved_and_returned_masks_and_diagnostics_immutable(self):
        rows = [observation(0), observation(1, (34, 26))]
        images, masks = [row.image.copy() for row in rows], [row.mask.copy() for row in rows]
        result = self.pool(rows)
        for row, image, mask in zip(rows, images, masks):
            np.testing.assert_array_equal(row.image, image)
            np.testing.assert_array_equal(row.mask, mask)
        for array in (result.pooled_mask, result.projected_masks[0], result.registrations[1].rmse_surface):
            with self.assertRaises(ValueError):
                array.flags.writeable = True
        with self.assertRaises(TypeError):
            result.contract['config']['search_radius'] = 30
        with self.assertRaises(TypeError):
            result.source_hashes[0] = 'changed'

    def test_invalid_inputs_and_configs_rejected(self):
        first, second = observation(0), observation(1)
        for image in (second.image.astype(np.float64), second.image.astype(object),
                      second.image*np.nan, second.image*np.inf, second.image-300):
            with self.subTest(dtype=image.dtype), self.assertRaises(ValueError):
                self.pool([first, replace(second, image=image)])
        for kwargs in (dict(search_radius=0), dict(search_radius=33), dict(search_radius=True),
                       dict(maximum_match_rmse=np.nan), dict(minimum_runner_up_gap=0),
                       dict(analysis_blur_sigma=3)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HeldPoolingConfig(**kwargs)
        with self.assertRaises(ValueError):
            self.pool([first, first])
        with self.assertRaises(ValueError):
            pool_held_observations([first, second], reference_frame_id=999)


if __name__ == '__main__':
    unittest.main()
