"""Original-only full-footprint extraction and frozen-output controls."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from probes import validate_spatial_noise as study
from probes.joint_screen_gls import ScreenNoiseModel
from probes.probe_v15_multiscene import SourceOnlyCase
from probes.spatial_noise_diagnostic import OFFSETS
from probes.v15_scene_pipeline import observation_hash


def fixture(*, neighbor_occluded=False, covered_delta=0.):
    shape, local_shape = (300, 320), (32, 32)
    matrix = np.eye(3); matrix[:2, 2] = [240, 240]
    y, x = np.mgrid[:shape[0], :shape[1]]
    background = np.full((*shape, 3), 100, np.float32)

    def source(source_id):
        image = background+np.broadcast_to((.001*x+.002*y+.01*source_id)[..., None], background.shape).astype(np.float32)
        image[240:272, 240:272] += covered_delta
        visible = np.ones(shape, bool)
        if neighbor_occluded and source_id == 23:
            visible[56, 60] = False
        obs = CompositeObservation(source_id=source_id, time=source_id/24, drawing_id='a' if source_id < 25 else 'b',
            image=image, background=background, local_to_screen=matrix, unoccluded=visible)
        return SimpleNamespace(**vars(obs))

    facade = SourceOnlyCase(tuple(range(49)), ('a', 'b'), local_shape, shape, source,
        lambda i: 'a' if i < 25 else 'b')
    hashes = {str(i): observation_hash(source(i)) for i in range(49)}
    fit = dict(source_hashes=hashes, outside_known={'a': True, 'b': True})
    train = np.array([(x, y) for y in range(20, 93, 8) for x in range(20, 93, 8)], np.int64)
    valid = train+np.array([0, 140], np.int64)
    geometry = dict(training_xy=train, validation_xy=valid, source_ids=np.arange(49, dtype=np.int64),
        metadata={'minimum_axis_gap_pixels': 68})
    return facade, fit, geometry


class SourcePatchTests(unittest.TestCase):
    def test_full_stencil_remains_in_original_guarded_band(self):
        _, _, geometry = fixture()
        centers = geometry['training_xy']
        patches, rows = study.potential_patches(centers, (300, 320))
        np.testing.assert_array_equal(patches[:, 0], centers[rows])
        self.assertTrue(np.all(patches >= centers.min(0)))
        self.assertTrue(np.all(patches <= centers.max(0)))
        self.assertLess(len(patches), len(centers))
        with self.assertRaises(ValueError):
            study.potential_patches(np.array([[-1, 2]], np.int64), (300, 320))

    def test_actual_original_null_all13_sites_not_only_centers(self):
        facade, fit, geometry = fixture(neighbor_occluded=True)
        split, meta = study.certify_split(facade, fit, geometry)
        self.assertLess(meta['training']['complete_null_patches'], meta['training']['in_band_patches'])
        self.assertFalse(np.any(np.all(split['training_xy'] == [60, 56], axis=-1)))
        self.assertEqual(meta['validation']['complete_null_patches'], meta['validation']['in_band_patches'])
        self.assertEqual(meta['original_axis_gap_pixels'], 68)
        self.assertFalse(hasattr(facade, 'truth'))

    def test_original_wrapper_hashes_and_exact_null_pixel_extraction(self):
        facade, fit, geometry = fixture()
        split, _ = study.certify_split(facade, fit, geometry)
        values = study.sample_null_patches(facade, fit, split)
        for name, value in values.items():
            self.assertEqual(value.shape, (len(split[name+'_xy']), 13, 49, 3))
            self.assertEqual(value.dtype, np.float32)
            xy = split[name+'_xy']
            for source_id in (0, 23, 48):
                source = facade.source_observation(source_id)
                np.testing.assert_array_equal(value[:, :, source_id],
                    source.image[xy[..., 1], xy[..., 0]]-source.background[xy[..., 1], xy[..., 0]])

    def test_covered_rgb_does_not_enter_sampled_residuals(self):
        left, left_fit, geometry = fixture()
        right, right_fit, _ = fixture(covered_delta=50.)
        split, _ = study.certify_split(left, left_fit, geometry)
        first = study.sample_null_patches(left, left_fit, split)
        second = study.sample_null_patches(right, right_fit, split)
        self.assertNotEqual(left_fit['source_hashes'], right_fit['source_hashes'])
        for name in first:
            np.testing.assert_array_equal(first[name], second[name])

    def test_archive_center_contradiction_missing_null_contract_and_bad_hash_fail(self):
        facade, fit, geometry = fixture()
        for failure in ('center', 'outside', 'hash'):
            with self.subTest(failure=failure):
                bad = dict(fit)
                other = dict(geometry)
                if failure == 'center':
                    other['training_xy'] = np.vstack((geometry['training_xy'], [250, 250]))
                elif failure == 'outside':
                    bad['outside_known'] = {'a': False, 'b': True}
                else:
                    bad['source_hashes'] = dict(fit['source_hashes'], **{'0': '0'*64})
                with self.assertRaises(ValueError):
                    study.certify_split(facade, bad, other)

    def test_newly_occluded_frozen_patch_is_not_silently_dropped(self):
        facade, fit, geometry = fixture()
        split, _ = study.certify_split(facade, fit, geometry)
        changed, changed_fit, _ = fixture(neighbor_occluded=True)
        with self.assertRaisesRegex(ValueError, 'visibility'):
            study.sample_null_patches(changed, changed_fit, split)

    def test_geometry_selection_caps_are_fixed_before_residual_values(self):
        facade, fit, geometry = fixture()
        policy = dict(study.POLICY, maximum_training_patches=5, maximum_validation_patches=3)
        with patch.object(study, 'POLICY', policy):
            split, meta = study.certify_split(facade, fit, geometry)
        self.assertEqual(len(split['training_xy']), 5)
        self.assertEqual(len(split['validation_xy']), 3)
        potential, rows = study.potential_patches(geometry['training_xy'], facade.screen_shape)
        expected = np.linspace(0, len(potential)-1, 5).astype(np.int64)
        np.testing.assert_array_equal(split['training_archived_rows'], rows[expected])
        self.assertEqual(meta['training']['selected_patches'], 5)


class ScoreRegistryTests(unittest.TestCase):
    def test_all59_masks_and_fixed_modes_without_model_selection(self):
        training = np.zeros((3, 13, 49, 3), np.float32)
        validation = np.zeros((2, 13, 49, 3), np.float32)
        xy = np.array([[30, 30], [200, 200]], np.int64)[:, None]+OFFSETS
        previous = ScreenNoiseModel(np.zeros(147), .0625*np.eye(147))
        parameters, scores, summary = study.score_case(training, validation, xy, previous)
        self.assertEqual(set(parameters), {'radius1', 'radius4', 'radius16', 'matched_temporal'})
        self.assertEqual(len(summary['patterns']), 59)
        self.assertEqual(len(scores), 14*4)
        self.assertTrue(summary['wrong_location_control_available'])
        self.assertFalse(summary['full_time_holdout_claim_for_observed_neighbors'])
        for name, value in scores.items():
            self.assertEqual(value.shape, (59, 2))
            if name.endswith('_mse'):
                np.testing.assert_array_equal(value, 0)
        for group in summary['groups'].values():
            self.assertEqual(len(group), 14)

    def test_output_registry_detects_late_tampering_and_missing_bindings(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            folder = output/'case'; folder.mkdir()
            archive = folder/'split.npz'; np.savez_compressed(archive, source_ids=np.arange(49))
            path = folder/'report.json'
            study.write(path, dict(case='case', status='unavailable', files={'split.npz': study.sha(archive)}))
            reports = {'case': dict(path='case/report.json', sha256=study.sha(path), status='unavailable', groups=None)}
            self.assertEqual(len(study.verify_outputs(output, reports)), 2)
            np.savez_compressed(archive, source_ids=np.arange(48))
            with self.assertRaisesRegex(ValueError, 'binding'):
                study.verify_outputs(output, reports)


if __name__ == '__main__':
    unittest.main()
