"""Full-input information ablation contracts; no fictitious held-out success."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from cadence.covariance_integer_drawing import fit_covariance_integer_drawing
from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_v8_full_input_covariance import FullInputObservations, run_case


class FullInputCovarianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.out = Path(cls.temporary.name) / 'clean'
        cls.case = make_hd_entry_case(screen_shape=(216, 384), noise_sigma=0.)
        cls.consumed = []
        cls.oracle_calls = []
        original_render = cls.case.truth.render

        def observed_fit(observations, shape, **kwargs):
            ids = []
            cls.consumed.append(ids)

            def recorded():
                for observation in observations:
                    ids.append(observation.source_id)
                    if observation.known_opaque.any() or observation.known_transparent.any():
                        raise AssertionError('fixture opacity labels entered the full-input fit')
                    yield observation

            return fit_covariance_integer_drawing(recorded(), shape, **kwargs)

        def checked_render(time):
            frozen = json.loads((cls.out / 'fit-frozen.json').read_text())
            if frozen['fit_source_ids'] != list(range(49)):
                raise AssertionError('oracle accessed before all-source fitting froze')
            if not all((cls.out / value['path']).is_file() for value in frozen['fitted_files'].values()):
                raise AssertionError('oracle accessed before fitted arrays were saved')
            cls.oracle_calls.append(time)
            return original_render(time)

        with redirect_stdout(io.StringIO()), \
                mock.patch('probes.probe_hd_covariance_recovery.fit_covariance_integer_drawing', side_effect=observed_fit), \
                mock.patch.object(cls.case.truth, 'render', side_effect=checked_render):
            cls.report = run_case(cls.case, cls.out)
        cls.frozen = json.loads((cls.out / 'fit-frozen.json').read_text())

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_fitter_consumes_all49_sources_including_previously_heldout29(self):
        ids = [source_id for group in self.consumed for source_id in group]
        self.assertEqual(sorted(ids), list(range(49)))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn(29, ids)
        self.assertEqual(self.frozen['calibration']['diagnostics']['source_ids'], list(range(49)))
        self.assertEqual(self.frozen['calibration']['diagnostics']['config']['tile_size'], 32)
        self.assertEqual(set(map(int, self.frozen['source_sha256'])), set(range(49)))
        self.assertEqual(self.frozen['covariance_config']['noise_floor_sigma'], .25)

    def test_original_partition_and_scene_metadata_are_unchanged(self):
        self.assertEqual(len(self.case.training_source_ids), 37)
        self.assertEqual(len(self.case.heldout_source_ids), 12)
        self.assertEqual(self.frozen['original_fixture_training_source_ids'], list(self.case.training_source_ids))
        self.assertEqual(self.frozen['original_fixture_heldout_source_ids'], list(self.case.heldout_source_ids))
        self.assertEqual(self.report['case_name'], self.case.name)
        self.assertEqual(self.report['native_shape'], list(self.case.screen_shape))
        self.assertEqual(self.report['local_shape'], list(self.case.local_shape))
        self.assertEqual(self.report['exposure_rule'], self.case.exposure_rule)
        self.assertEqual(self.report['motion'][0]['translation'][0], -self.case.local_shape[1])

    def test_adapter_exposes_only_original_source_observations_not_oracle_or_noise_scalar(self):
        inputs = FullInputObservations(self.case)
        self.assertEqual(inputs.training_source_ids, self.case.source_ids)
        self.assertEqual(inputs.heldout_source_ids, ())
        self.assertFalse(hasattr(inputs, 'truth'))
        self.assertFalse(hasattr(inputs, 'noise_sigma'))
        self.assertEqual(sorted(obs.source_id for identity in inputs.drawing_ids
                                for obs in inputs.input_observations(identity)), list(range(49)))
        with self.assertRaises(ValueError):
            list(inputs.input_observations('missing'))

    def test_empty_heldout_is_explicitly_not_applicable_not_a_passing_score(self):
        heldout = self.report['partitions']['heldout']
        self.assertEqual(heldout['status'], 'not_applicable_full_input_refit')
        self.assertEqual(heldout['source_ids'], [])
        self.assertIsNone(heldout['clean_summary'])
        self.assertIsNone(heldout['measurement_summary'])
        self.assertIsNone(heldout['foreground_summary'])
        self.assertFalse(self.report['heldout_validation_performed'])
        self.assertEqual(self.report['partitions']['input']['clean_summary']['frames'], 49)
        self.assertEqual(self.report['output_summary']['frames'], 121)
        self.assertTrue(self.report['conditional_full_input_reconstruction_accepted'])
        self.assertNotIn('conditional_recovery_accepted', self.report)

    def test_all_oracle_checks_happen_after_fitted_artifacts_freeze(self):
        self.assertEqual(len(self.oracle_calls), 49 + 121)
        self.assertEqual(self.report['status'], 'complete')
        self.assertFalse(self.report['video_generated'])
        self.assertFalse(self.report['supplied_layer_crop_used'])
        self.assertFalse(list(self.out.glob('*.mp4')))
        for identity, drawing in self.frozen['drawings'].items():
            expected = [i for i in range(49) if self.case.drawing_id_at_source(i) == identity]
            self.assertEqual(drawing['source_ids'], expected)
            self.assertEqual(drawing['supplied_opacity_equations'], 0)


if __name__ == '__main__':
    unittest.main()
