import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from compare_layers import digest
from source_ownership_controls import (FLAT_REGIONS_SHA256, frozen_witnesses, manifest_alpha,
                                      place_alpha, population_of, regression_witnesses,
                                      run_current, score_population)


class OwnershipControlTests(unittest.TestCase):
    def test_positive_population_is_whole_region_not_candidate_coverage(self):
        regions = np.array([[0, 2, 2], [0, 2, 1]], np.int32)
        control = dict(region=2, region_pixels=3, population='whole_region')
        population = population_of(regions, control, [1, 0, 1, 1])
        self.assertEqual(int(population.sum()), 3)
        alpha = np.zeros(regions.shape, np.uint16)
        alpha[0, 1], alpha[0, 2] = 65535, 30000
        row = score_population(alpha, population, 'foreground')
        self.assertEqual(row['foreground_seen'], 2)
        self.assertEqual(row['foreground_missing'], 1)
        self.assertEqual(row['opaque_pixels'], 1)

    def test_background_population_clips_to_frozen_box_and_counts_wrong_foreground(self):
        regions = np.full((5, 6), 3, np.int32)
        control = dict(region=3, region_pixels=30, population='guarded_source_box', evaluated_pixels=6)
        population = population_of(regions, control, [2, 1, 3, 2])
        self.assertEqual(int(population.sum()), 6)
        alpha = np.full(regions.shape, 65535, np.uint16)
        alpha[1, 2] = 0
        self.assertEqual(score_population(alpha, population, 'background')['background_wrong'], 5)

    def test_changed_reviewed_region_or_point_is_refused(self):
        regions = np.ones((3, 3), np.int32)
        with self.assertRaisesRegex(ValueError, 'region changed'):
            population_of(regions, dict(region=1, region_pixels=8, population='whole_region'), [0, 0, 3, 3])
        with self.assertRaisesRegex(ValueError, 'point'):
            population_of(regions, dict(population='point', point=[4, 0]), [0, 0, 3, 3])

    def test_point_control_does_not_select_any_other_pixels(self):
        population = population_of(np.zeros((3, 4), np.int32),
                                   dict(population='point', point=[2, 1]), [0, 0, 4, 3])
        self.assertEqual(int(population.sum()), 1)
        self.assertTrue(population[1, 2])

    def test_projection_clips_without_wrapping_negative_coordinates(self):
        output = np.zeros((3, 4), np.uint16)
        place_alpha(output, np.full((2, 3), 65535, np.uint16), -1, 1)
        np.testing.assert_array_equal(output[:, 2:], 0)
        np.testing.assert_array_equal(output[1:, :2], 65535)

    def test_manifest_evaluates_only_requested_layer_at_declared_placement(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            state = np.zeros((2, 2, 4), np.uint16)
            state[..., 3] = 65535
            cv2.imwrite(str(root/'state.png'), state)
            manifest = dict(size=[5, 4], frames=3, layers=[dict(layer=3, states=1, files=['state.png'],
                placements=[dict(frame=1, state=0, x=2, y=1)]),
                dict(layer=4, states=1, files=['not-read.png'], placements=[])])
            path = root/'candidate.json'
            path.write_text(json.dumps(manifest))
            alpha, bindings = manifest_alpha(path, 1, 3, (4, 5))
            self.assertEqual(int((alpha>0).sum()), 4)
            self.assertTrue(np.all(alpha[1:3, 2:4] == 65535))
            self.assertIn(str(root/'state.png'), bindings)
            self.assertNotIn(str(root/'not-read.png'), bindings)
            absent, _ = manifest_alpha(path, 2, 3, (4, 5))
            self.assertFalse(absent.any())

    def current_fixture(self, root):
        diagnostics, aligned, shot = root/'diagnostics', root/'aligned', root/'market-pan'
        diagnostics.mkdir(); aligned.mkdir(); shot.mkdir()
        source = np.full((3, 4, 3), 20000, np.uint16)
        source_path = shot/'f00000.png'
        cv2.imwrite(str(source_path), source)
        control = dict(name='frozen-point', frame=0, layer=1, state=0, expected='foreground',
                       population='point', point=[1, 1])
        witness = dict(status='complete_sparse_source_ownership_evaluation',
            source_sha256={'0': digest(source_path)}, flat_region_producer_sha256=FLAT_REGIONS_SHA256,
            input_bindings={str(root/'deleted-guarded.png'): 'historical-unavailable'},
            evaluations=[dict(control, guarded_source_box=[1, 0, 2, 2],
                              scores={'guarded': {'foreground_missing': 1}})])
        witness_path = diagnostics/'source-ownership-controls.json'
        witness_path.write_text(json.dumps(witness))
        state = np.dstack((source[:2, :2], np.full((2, 2), 65535, np.uint16)))
        cv2.imwrite(str(aligned/'state.png'), state)
        manifest = dict(shot='market-pan', frames=1, size=[4, 3], layers=[dict(
            layer=1, states=1, files=['state.png'], placements=[dict(frame=0, state=0, x=0, y=0)])])
        (aligned/'layers.json').write_text(json.dumps(manifest))
        constants = dict(CONTROLS=(control,), SOURCE_SHA256={0: digest(source_path)},
                         FROZEN_RECEIPT_SHA256=digest(witness_path))
        return shot, witness_path, constants

    def test_frozen_definition_keeps_exact_box_and_drops_historical_scores(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, path, constants = self.current_fixture(root)
            with patch.multiple('source_ownership_controls', **constants):
                rows, _ = frozen_witnesses(path)
            self.assertEqual(rows[0]['frozen_source_box'], [1, 0, 2, 2])
            self.assertNotIn('scores', rows[0])

    def test_tampered_frozen_receipt_is_refused(self):
        with TemporaryDirectory() as temporary:
            _, path, constants = self.current_fixture(Path(temporary))
            path.write_text(path.read_text()+' ')
            with patch.multiple('source_ownership_controls', **constants):
                with self.assertRaisesRegex(ValueError, 'receipt changed'):
                    frozen_witnesses(path)

    def test_authenticated_receipt_cannot_change_reviewed_definition(self):
        with TemporaryDirectory() as temporary:
            _, path, constants = self.current_fixture(Path(temporary))
            receipt = json.loads(path.read_text())
            receipt['evaluations'][0]['point'] = [0, 1]
            path.write_text(json.dumps(receipt))
            constants['FROZEN_RECEIPT_SHA256'] = digest(path)
            with patch.multiple('source_ownership_controls', **constants):
                with self.assertRaisesRegex(ValueError, 'definition changed'):
                    frozen_witnesses(path)

    def test_current_evaluation_needs_no_deleted_ancestry_or_inference(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            shot, witness_path, constants = self.current_fixture(root)
            old_receipt = witness_path.read_bytes()
            flat = (1, np.zeros((3, 4), np.int32), np.zeros((3, 4), bool))
            with patch.multiple('source_ownership_controls', **constants), \
                    patch('source_ownership_controls.reconstruct.flat_regions', return_value=flat):
                report = run_current(shot, root, include_regression=False)
            self.assertEqual(report['summaries']['layers']['original-six']['foreground_present'], 1)
            self.assertFalse(report['provenance']['historical_ancestry_reverified'])
            self.assertEqual(report['provenance']['missing_historical_inputs'],
                             [str(root/'deleted-guarded.png')])
            self.assertFalse(report['scope']['inference_executed'])
            self.assertEqual(witness_path.read_bytes(), old_receipt)
            self.assertFalse((root/'guarded-layers.json').exists())
            self.assertTrue((root/'diagnostics/current-source-ownership-controls.json').is_file())

    def test_current_evaluation_rejects_changed_source(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            shot, _, constants = self.current_fixture(root)
            cv2.imwrite(str(shot/'f00000.png'), np.zeros((3, 4, 3), np.uint16))
            with patch.multiple('source_ownership_controls', **constants):
                with self.assertRaisesRegex(ValueError, 'source original differs'):
                    run_current(shot, root, include_regression=False)
            self.assertFalse((root/'diagnostics/current-source-ownership-controls.json').exists())

    def test_reviewed_foreground_edge_remains_a_positive_point_not_a_region(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'review.json'
            control = dict(name='edge', frame=99, layer=1, state=43, expected='foreground',
                           population='point', point=[275, 874], reviewed_ownership='foreground_edge')
            review = dict(status='complete_frame99_regression_diagnostic', frame=99,
                          regions=[dict(source_xy=[275, 874], expected_witness_ownership='foreground_edge')])
            path.write_text(json.dumps(review))
            with patch.multiple('source_ownership_controls', REGRESSION_CONTROLS=(control,),
                                REGRESSION_RECEIPT_SHA256=digest(path)):
                rows = regression_witnesses(path)
            self.assertEqual(rows[0]['expected'], 'foreground')
            self.assertEqual(rows[0]['population'], 'point')
            self.assertIsNone(rows[0]['frozen_source_box'])


if __name__ == '__main__':
    unittest.main()
