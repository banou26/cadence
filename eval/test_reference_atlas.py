"""Original-atlas donor alternatives preserve support and never average colors."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from probes.render_battle_layers import direct_background, load_reference_atlas, translation


def arrays(shape=(12, 16)):
    winner = np.zeros(shape, np.int16)
    winner[:, 8:] = 1
    candidates = np.ones((3, *shape), bool)
    candidates[0, :, 8:] = False
    candidates[1, :, :8] = False
    return dict(reference=np.eye(3), donor=winner, source_indices=np.arange(3), candidate_known=candidates)


class ReferenceAtlasSamplingTests(unittest.TestCase):
    def inputs(self):
        shape = (12, 16)
        images = {index:np.full((*shape, 3), color, np.float32) for index, color in enumerate((30, 210, 75))}
        camera = np.repeat(np.eye(3)[None], 3, axis=0)
        known = {index:np.ones(shape, bool) for index in images}
        atlas = arrays(shape)
        args = (images, camera, translation([.5, 0]), 0, np.ones(shape, np.float32),
                np.ones(shape, bool), atlas['donor'], known)
        return args, atlas

    def test_alternative_original_donor_fills_winner_boundary_without_averaging(self):
        args, atlas = self.inputs()
        legacy, legacy_known, _ = direct_background(*args)
        actual, known, counts = direct_background(*args, reference_atlas=atlas)
        self.assertFalse(legacy_known[:, 8].any())
        self.assertTrue(known[:, 8].all())
        np.testing.assert_array_equal(actual[:, 8], np.full((12, 3), 75))
        np.testing.assert_array_equal(actual[:, 2], np.full((12, 3), 30))
        np.testing.assert_array_equal(actual[:, 12], np.full((12, 3), 210))
        self.assertEqual(set(counts), {0, 1, 2})
        self.assertFalse((actual[known] == 120).any())
        np.testing.assert_array_equal(actual[legacy_known], legacy[legacy_known])

    def test_missing_alternative_keeps_boundary_unknown(self):
        args, atlas = self.inputs()
        atlas['candidate_known'][2] = False
        actual, known, _ = direct_background(*args, reference_atlas=atlas)
        self.assertFalse(known[:, 8].any())
        self.assertFalse(actual[:, 8].any())

    def test_alternative_still_needs_complete_native_donor_footprint(self):
        args, atlas = self.inputs()
        args[-1][2][:, 7] = False
        actual, known, _ = direct_background(*args, reference_atlas=atlas)
        self.assertFalse(known[:, 8].any())
        self.assertFalse(actual[:, 8].any())

    def test_preferred_supported_donor_beats_earlier_candidate(self):
        args, atlas = self.inputs()
        atlas['donor'][:] = 1
        atlas['candidate_known'][:] = True
        actual, known, counts = direct_background(*args, reference_atlas=atlas)
        self.assertEqual(set(counts), {1})
        self.assertTrue((actual[known] == 210).all())

    def test_fallback_tie_uses_first_supported_original_without_cross_donor_blend(self):
        args, atlas = self.inputs()
        atlas['donor'][:] = 2
        atlas['candidate_known'][:] = True
        args[-1][2][:] = False
        actual, known, counts = direct_background(*args, reference_atlas=atlas)
        self.assertEqual(set(counts), {0})
        self.assertTrue((actual[known] == 30).all())


class ReferenceAtlasProvenanceTests(unittest.TestCase):
    def fixture(self, directory, mutate=None, change_report=None):
        path = Path(directory) / 'reference-support.npz'
        atlas = arrays()
        camera = np.repeat(np.eye(3)[None], 3, axis=0)
        data = dict(reference=atlas['reference'], camera=camera.copy(), donor=atlas['donor'],
                    candidate_support=atlas['candidate_known'].astype(np.uint16) * 2,
                    source_indices=atlas['source_indices'])
        if mutate is not None:
            mutate(data)
        np.savez_compressed(path, **data)
        manifest = [dict(name=f'f{index:05d}.png', shape=[12, 16, 3], dtype='uint16', pixel_sha256=str(index))
                    for index in range(3)]
        control = dict(source_manifest=manifest, camera=dict(matrices=camera.tolist()))
        report = dict(status='complete', source_manifest=manifest, camera_report_sha256='control-sha',
                      camera_matrices_sha256=hashlib.sha256(camera.tobytes()).hexdigest(),
                      parameters=dict(minimum_support=2),
                      artifact_sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest()})
        if change_report is not None:
            change_report(report)
        path.with_name('report.json').write_text(json.dumps(report))
        return path, control

    def test_source_bound_candidate_counts_are_loaded_as_boolean_support(self):
        with tempfile.TemporaryDirectory() as directory:
            path, control = self.fixture(directory)
            atlas = load_reference_atlas(path, control, 'control-sha')
            self.assertEqual(atlas['candidate_known'].dtype, bool)
            np.testing.assert_array_equal(atlas['candidate_known'], arrays()['candidate_known'])
            self.assertEqual(atlas['minimum_support'], 2)

    def test_failed_or_mismatched_provenance_is_rejected(self):
        changes = [lambda report:report.update(status='failed'),
                   lambda report:report.update(source_manifest=[]),
                   lambda report:report.update(camera_report_sha256='different'),
                   lambda report:report.update(artifact_sha256={'reference-support.npz':'different'})]
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                path, control = self.fixture(directory, change_report=change)
                with self.assertRaises(ValueError):
                    load_reference_atlas(path, control, 'control-sha')

    def test_rebound_wrong_camera_or_malformed_geometry_still_fails(self):
        changes = [lambda data:data['camera'].__setitem__((0, 0, 2), 4),
                   lambda data:data['source_indices'].__setitem__(1, 0),
                   lambda data:data['reference'].__setitem__((0, 1), .4),
                   lambda data:data['candidate_support'].__setitem__((2, 3, 4), 1),
                   lambda data:data['candidate_support'].__setitem__((0, 3, 4), 0)]
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                path, control = self.fixture(directory, mutate=change)
                with self.assertRaises(ValueError):
                    load_reference_atlas(path, control, 'control-sha')


if __name__ == '__main__':
    unittest.main()
