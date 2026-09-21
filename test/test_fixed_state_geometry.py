import unittest
from unittest.mock import patch

import numpy as np

import extract
from fixed_state_geometry import states_in_fixed_coordinates


class FixedStateGeometryTests(unittest.TestCase):
    def fixture(self, xs):
        rng = np.random.default_rng(711)
        art = rng.integers(30, 220, (8, 8, 3), dtype=np.uint16) * 257
        frames = np.zeros((len(xs), 24, 40, 3), np.uint16)
        entries = []
        for index, x in enumerate(xs):
            frames[index, 8:16, x:x + 8] = art
            entries.append((index, x, 8, 8, 8, np.ones((8, 8), bool)))
        return frames, entries, np.zeros((len(xs), 2))

    def run_fixed(self, frames, entries, spots, **kwargs):
        return states_in_fixed_coordinates(frames, entries, [list(range(len(frames)))], spots,
                                           **kwargs)

    def test_preserves_legacy_home_and_physical_translation(self):
        frames, entries, spots = self.fixture([8, 9, 10])
        pooled = extract.union_over_hold(entries, [[0, 1, 2]], spots, frames.shape[1:3])
        at = {entry[0]: entry for entry in pooled}
        home = extract.home_of([0, 1, 2], at, frames)
        _, hx, hy, w, h, mask = at[home]
        old_rgb = frames[home, hy:hy + h, hx:hx + w]
        legacy = {index: extract.fit(frames[index], old_rgb, mask,
                                    at[index][1], at[index][2])[:2] for index in range(3)}
        result = self.run_fixed(frames, entries, spots)
        self.assertEqual(result.refusals, [])
        report = result.diagnostics[0]
        self.assertEqual(report['original_home'], home)
        nx, ny = report['source_origin']
        for place in result.placements:
            old_x, old_y = legacy[place['frame']]
            self.assertEqual((place['x'] - nx, place['y'] - ny), (old_x - hx, old_y - hy))
        rgb, _ = result.states[0]
        np.testing.assert_array_equal(rgb, frames[home, ny:ny + rgb.shape[0], nx:nx + rgb.shape[1]])

    def test_fractional_camera_pooling_is_replaced_by_fitted_geometry(self):
        frames, entries, spots = self.fixture([8, 8])
        spots[1, 0] = 0.51
        entries[0][5][:, -1] = False
        result = self.run_fixed(frames, entries, spots, max_wrong=0)
        self.assertEqual(result.refusals, [])
        self.assertEqual(int(result.states[0][1].sum()), 64)
        self.assertEqual([p['x'] for p in result.placements], [8, 8])
        self.assertTrue(result.diagnostics[0]['physical_translation_unchanged'])

    def test_distinct_drawings_refused_at_fixed_placement(self):
        frames, entries, spots = self.fixture([8, 9])
        frames[1, 11, 12] = 65535 - frames[1, 11, 12]
        result = self.run_fixed(frames, entries, spots, max_wrong=0)
        self.assertEqual(result.states, [])
        self.assertEqual(result.refusals[0]['run'], [0, 1])
        self.assertIn('fixed placement', result.refusals[0]['attempts'][0]['reason'])

    def test_singleton_keeps_padded_raw_source_mask(self):
        frames, entries, spots = self.fixture([8])
        entries[0][5][:, -1] = False
        result = self.run_fixed(frames, entries, spots, max_wrong=0)
        rgb, alpha = result.states[0]
        np.testing.assert_array_equal(rgb, frames[0, 8:16, 8:16])
        np.testing.assert_array_equal(alpha, entries[0][5])
        self.assertEqual(result.placements[0]['x'], 8)

    def test_frozen_home_cannot_supply_newly_revealed_offscreen_piece(self):
        frames, entries, spots = self.fixture([0, 2])
        frames[1, 8, 0] = 30000
        mask = np.zeros((8, 10), bool)
        mask[:, 2:] = True
        mask[0, 0] = True
        entries[1] = (1, 0, 8, 10, 8, mask)
        result = self.run_fixed(frames, entries, spots)
        self.assertEqual(result.states, [])
        self.assertEqual(result.refusals[0]['attempts'][0]['reason'],
                         'source does not contain pooled silhouette')

    def test_counts_added_and_removed_alpha_without_using_them_as_selection(self):
        frames, entries, spots = self.fixture([8, 8])
        spots[1, 0] = 0.51
        result = self.run_fixed(frames, entries, spots)
        self.assertEqual(result.refusals, [])
        diagnostic = result.diagnostics[0]
        self.assertEqual(diagnostic['new_alpha_pixels'], 64)
        self.assertEqual(diagnostic['old_alpha_pixels'] - diagnostic['removed_alpha_pixels']
                         + diagnostic['added_alpha_pixels'], diagnostic['new_alpha_pixels'])
        self.assertEqual(sum(row['wrong'] for row in diagnostic['new_alpha_identity'].values()), 0)

    def expanded_fixture(self):
        rng = np.random.default_rng(992)
        art = rng.integers(30, 220, (8, 12, 3), dtype=np.uint16) * 257
        frames = np.zeros((2, 24, 40, 3), np.uint16)
        entries, legacy = [], []
        for index, x in enumerate((8, 11)):
            frames[index, 8:16, x:x + 12] = art
            raw_mask = np.ones((8, 12), bool)
            raw_mask[:, 4:6] = False
            entries.append((index, x, 8, 12, 8, raw_mask))
            legacy.append((index, x + 2, 8, 8, 8, np.ones((8, 8), bool)))
        return frames, entries, np.zeros((2, 2)), legacy

    def test_additive_alpha_expands_both_sides_without_erasing_legacy_coverage(self):
        frames, entries, spots, legacy = self.expanded_fixture()
        with patch('fixed_state_geometry.extract.union_over_hold', return_value=legacy):
            result = self.run_fixed(frames, entries, spots, max_wrong=0, retain_prior_alpha=True)
        self.assertEqual(result.refusals, [])
        report = result.diagnostics[0]
        self.assertEqual(report['original_source_origin'], [10, 8])
        self.assertEqual(report['source_origin'], [8, 8])
        self.assertEqual(report['crop_origin_delta'], [-2, 0])
        self.assertTrue(report['retain_prior_alpha'])
        self.assertEqual(report['removed_alpha_pixels'], 0)
        self.assertEqual(report['added_alpha_pixels'], 32)
        rgb, alpha = result.states[0]
        self.assertEqual(rgb.shape[1], 12)
        self.assertTrue(alpha.all())
        for placement, old in zip(result.placements, legacy):
            index, ox, oy, ow, oh, old_alpha = old
            old_rgb = frames[0, 8:16, 10:18]
            sx, sy = ox - placement['x'], oy - placement['y']
            self.assertTrue(alpha[sy:sy + oh, sx:sx + ow][old_alpha].all())
            np.testing.assert_array_equal(rgb[sy:sy + oh, sx:sx + ow][old_alpha],
                                          old_rgb[old_alpha])
            self.assertEqual(placement['x'], (8, 11)[index])

    def test_prior_alpha_retention_is_opt_in(self):
        frames, entries, spots, legacy = self.expanded_fixture()
        with patch('fixed_state_geometry.extract.union_over_hold', return_value=legacy):
            result = self.run_fixed(frames, entries, spots, max_wrong=0)
        self.assertEqual(result.refusals, [])
        self.assertFalse(result.diagnostics[0]['retain_prior_alpha'])
        self.assertEqual(result.diagnostics[0]['removed_alpha_pixels'], 16)

    def test_additive_singleton_still_retains_exact_source_rectangle(self):
        frames, entries, spots = self.fixture([8])
        entries[0][5][:, -1] = False
        result = self.run_fixed(frames, entries, spots, retain_prior_alpha=True)
        self.assertTrue(result.diagnostics[0]['retain_prior_alpha'])
        self.assertEqual(result.diagnostics[0]['removed_alpha_pixels'], 0)
        np.testing.assert_array_equal(result.states[0][0], frames[0, 8:16, 8:16])
        np.testing.assert_array_equal(result.states[0][1], entries[0][5])

    def validated_expansion(self, frames, entries, spots, legacy, **kwargs):
        with patch('fixed_state_geometry.extract.union_over_hold', return_value=legacy), \
                patch('fixed_state_geometry.extract.home_of', return_value=0), \
                patch('fixed_state_geometry.extract.fit', wraps=extract.fit) as fit:
            result = self.run_fixed(frames, entries, spots, retain_prior_alpha=True,
                                    validate_added_components=True, **kwargs)
            self.assertEqual(fit.call_count, len(frames))
        return result

    def test_connected_bad_addition_is_rejected_whole_but_disconnected_good_is_retained(self):
        frames, entries, spots, legacy = self.expanded_fixture()
        frames[1, 10, 11] = 65535 - frames[1, 10, 11]
        result = self.validated_expansion(frames, entries, spots, legacy, max_wrong=0)
        self.assertEqual(result.refusals, [])
        rgb, alpha = result.states[0]
        self.assertFalse(alpha[:, :2].any())
        self.assertTrue(alpha[:, 2:].all())
        report = result.diagnostics[0]['added_component_validation']
        self.assertEqual(report['proposed_components'], 2)
        self.assertEqual(report['proposed_pixels'], 32)
        self.assertEqual(report['accepted_components'], 1)
        self.assertEqual(report['accepted_pixels'], 16)
        self.assertEqual(report['rejected_components'], 1)
        self.assertEqual(report['rejected_pixels'], 16)
        rejected = next(row for row in report['components'] if not row['accepted'])
        self.assertEqual(rejected['reasons'], ['source_identity'])
        self.assertEqual(rejected['source_observations'][1]['wrong_pixels'], 1)
        self.assertGreater(rejected['worst_source_error'], 30)
        np.testing.assert_array_equal(rgb, frames[0, 8:16, 8:20])

    def test_all_refused_additions_leave_exact_legacy_pixels_and_screen_coordinates(self):
        frames, entries, spots, legacy = self.expanded_fixture()
        frames[1, 10, 11] = 65535 - frames[1, 10, 11]
        frames[1, 10, 22] = 65535 - frames[1, 10, 22]
        result = self.validated_expansion(frames, entries, spots, legacy, max_wrong=0)
        self.assertEqual(result.refusals, [])
        rgb, alpha = result.states[0]
        diagnostic = result.diagnostics[0]
        self.assertEqual(diagnostic['added_alpha_pixels'], 0)
        self.assertEqual(diagnostic['removed_alpha_pixels'], 0)
        self.assertEqual(diagnostic['added_component_validation']['rejected_components'], 2)
        old_rgb = frames[0, 8:16, 10:18]
        for place, entry in zip(result.placements, legacy):
            _, ox, oy, ow, oh, old_alpha = entry
            actual_alpha = np.zeros(frames.shape[1:3], bool)
            actual_rgb = np.zeros(frames.shape[1:], np.uint16)
            x, y = place['x'], place['y']
            actual_alpha[y:y + alpha.shape[0], x:x + alpha.shape[1]] = alpha > 0
            actual_rgb[y:y + alpha.shape[0], x:x + alpha.shape[1]] = rgb * alpha[..., None]
            expected_alpha = np.zeros_like(actual_alpha)
            expected_rgb = np.zeros_like(actual_rgb)
            expected_alpha[oy:oy + oh, ox:ox + ow] = old_alpha
            expected_rgb[oy:oy + oh, ox:ox + ow] = old_rgb
            np.testing.assert_array_equal(actual_alpha, expected_alpha)
            np.testing.assert_array_equal(actual_rgb, expected_rgb)

    def test_component_validation_requires_additive_alpha(self):
        frames, entries, spots = self.fixture([8, 8])
        with self.assertRaisesRegex(ValueError, 'requires retain_prior_alpha'):
            self.run_fixed(frames, entries, spots, validate_added_components=True)

    def test_offscreen_in_any_member_rejects_whole_added_component(self):
        frames, entries, spots, legacy = self.expanded_fixture()
        art = frames[0, 8:16, 8:20].copy()
        frames[1] = 0
        frames[1, 8:16, 30:40] = art[:, :10]
        entries[1] = (1, 30, 8, 10, 8, entries[1][5][:, :10].copy())
        legacy[1] = (1, 32, 8, 8, 8, np.ones((8, 8), bool))
        result = self.validated_expansion(frames, entries, spots, legacy, max_wrong=0)
        self.assertEqual(result.refusals, [])
        self.assertTrue(result.states[0][1][:, :10].all())
        self.assertFalse(result.states[0][1][:, 10:].any())
        report = result.diagnostics[0]['added_component_validation']
        self.assertEqual(report['rejected_pixels'], 16)
        rejected = next(row for row in report['components'] if not row['accepted'])
        self.assertEqual(rejected['reasons'], ['offscreen_support'])
        self.assertEqual(rejected['source_observations'][1]['offscreen_pixels'], 16)

    def test_component_offscreen_in_frozen_home_does_not_erase_legacy_alpha(self):
        frames, entries, spots, _ = self.expanded_fixture()
        art = frames[0, 8:16, 8:20].copy()
        frames[:] = 0
        frames[0, 8:16, :10] = art[:, 2:]
        frames[1, 8:16, 10:22] = art
        entries = [(0, 0, 8, 10, 8, entries[0][5][:, 2:].copy()),
                   (1, 10, 8, 12, 8, entries[1][5].copy())]
        legacy = [(0, 0, 8, 8, 8, np.ones((8, 8), bool)),
                  (1, 12, 8, 8, 8, np.ones((8, 8), bool))]
        result = self.validated_expansion(frames, entries, spots, legacy, max_wrong=0)
        self.assertEqual(result.refusals, [])
        self.assertTrue(result.states[0][1].all())
        self.assertEqual(result.states[0][1].shape, (8, 10))
        self.assertEqual(result.diagnostics[0]['source_origin'], [0, 8])
        self.assertEqual(result.diagnostics[0]['removed_alpha_pixels'], 0)
        report = result.diagnostics[0]['added_component_validation']
        self.assertEqual(report['rejected_pixels'], 16)
        self.assertEqual(report['accepted_pixels'], 16)
        rejected = next(row for row in report['components'] if not row['accepted'])
        self.assertEqual(rejected['reasons'], ['offscreen_support'])

    def test_false_flag_keeps_preexisting_additive_result_without_component_selection(self):
        frames, entries, spots, legacy = self.expanded_fixture()
        frames[1, 10, 11] = 65535 - frames[1, 10, 11]
        with patch('fixed_state_geometry.extract.union_over_hold', return_value=legacy), \
                patch('fixed_state_geometry.extract.home_of', return_value=0):
            implicit = self.run_fixed(frames, entries, spots, retain_prior_alpha=True)
            explicit = self.run_fixed(frames, entries, spots, retain_prior_alpha=True,
                                      validate_added_components=False)
        self.assertEqual(implicit.refusals, [])
        self.assertTrue(implicit.states[0][1].all())
        self.assertEqual(implicit.placements, explicit.placements)
        self.assertEqual(implicit.diagnostics, explicit.diagnostics)
        np.testing.assert_array_equal(implicit.states[0][0], explicit.states[0][0])
        np.testing.assert_array_equal(implicit.states[0][1], explicit.states[0][1])
        self.assertEqual(implicit.diagnostics[0]['added_component_validation'], {'enabled': False})

    def test_singleton_reports_no_component_proposals(self):
        frames, entries, spots = self.fixture([8])
        result = self.run_fixed(frames, entries, spots, retain_prior_alpha=True,
                                validate_added_components=True)
        report = result.diagnostics[0]['added_component_validation']
        self.assertTrue(report['enabled'])
        self.assertEqual(report['proposed_components'], 0)
        self.assertEqual(report['accepted_pixels'], 0)
        self.assertEqual(report['rejected_pixels'], 0)

    def test_source_error_exactly_at_threshold_is_accepted(self):
        frames, entries, spots, legacy = self.expanded_fixture()
        frames[0, 10, 8] = 100 * 257
        frames[1, 10, 11] = 130 * 257
        result = self.validated_expansion(frames, entries, spots, legacy, max_wrong=0)
        self.assertEqual(result.refusals, [])
        report = result.diagnostics[0]['added_component_validation']
        self.assertEqual(report['accepted_components'], 2)
        self.assertEqual(report['worst_source_error'], 30.)
        frames[1, 10, 11, 0] += 1
        result = self.validated_expansion(frames, entries, spots, legacy, max_wrong=0)
        report = result.diagnostics[0]['added_component_validation']
        self.assertEqual(report['rejected_components'], 1)
        self.assertEqual(report['rejected_pixels'], 16)

    def test_diagonally_connected_added_pixels_are_a_single_indivisible_component(self):
        frames = np.full((2, 8, 8, 3), 100 * 257, np.uint16)
        prior = np.zeros((4, 4), bool)
        prior[:, 2] = True
        proposed = prior.copy()
        proposed[0, 0] = proposed[1, 1] = True
        entries = [(i, 1, 1, 4, 4, proposed.copy()) for i in range(2)]
        legacy = [(i, 1, 1, 4, 4, prior.copy()) for i in range(2)]
        frames[1, 1, 1] = 140 * 257
        with patch('fixed_state_geometry.extract.union_over_hold', return_value=legacy), \
                patch('fixed_state_geometry.extract.home_of', return_value=0), \
                patch('fixed_state_geometry.extract.fit', return_value=(1, 1, 0.)):
            result = self.run_fixed(frames, entries, np.zeros((2, 2)), max_wrong=0,
                                    retain_prior_alpha=True, validate_added_components=True)
        self.assertEqual(result.refusals, [])
        report = result.diagnostics[0]['added_component_validation']
        self.assertEqual(report['proposed_components'], 1)
        self.assertEqual(report['rejected_components'], 1)
        self.assertEqual(report['rejected_pixels'], 2)
        np.testing.assert_array_equal(result.states[0][1], prior)


if __name__ == '__main__':
    unittest.main()
