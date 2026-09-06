"""Actual reduced-size covariance run, with no mocked fitting or video codecs."""
from contextlib import redirect_stdout
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from eval.hd_drawing_fixture import make_hd_drawing_case
from eval.hd_entry_fixture import HDEntryCase, make_hd_entry_case
from probes.probe_hd_covariance_recovery import fixture_metadata, main, run_case


class HDCovarianceRecoveryProbeTests(unittest.TestCase):
    def test_default_metrics_run_keeps_partition_regions_and_no_video(self):
        case = make_hd_drawing_case(screen_shape=(216, 384), noise_sigma=0.)
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            out = Path(temporary) / 'clean'
            report = run_case(case, out)
            frozen = json.loads((out / 'training-frozen.json').read_text())
            self.assertEqual(report, json.loads((out / 'report.json').read_text()))
            self.assertEqual(report['status'], 'complete')
            self.assertEqual(report['fixture'], 'original')
            self.assertFalse(report['supplied_layer_crop_used'])
            self.assertFalse(report['video_generated'])
            self.assertFalse(list(out.glob('*.mp4')))
            self.assertEqual(len(report['source_manifest']), 49)
            self.assertEqual(report['partitions']['training']['source_ids'], list(case.training_source_ids))
            self.assertEqual(report['partitions']['heldout']['source_ids'], list(case.heldout_source_ids))
            self.assertEqual(set(map(int, frozen['training_sha256'])), set(case.training_source_ids))
            self.assertEqual(frozen['calibration']['diagnostics']['config']['tile_size'], 32)
            self.assertEqual(frozen['calibration']['diagnostics']['source_ids'], list(case.training_source_ids))
            self.assertEqual(report['output_summary']['frames'], 121)
            self.assertEqual(report['output_summary']['unknown_pixels'], 0)
            self.assertTrue(report['conditional_recovery_accepted'])
            for identity in case.drawing_ids:
                self.assertEqual(set(report['canonical'][identity]),
                    {'all', 'transparent', 'fractional', 'opaque', 'thin', 'never_observed_foreground'})
                self.assertGreater(report['canonical'][identity]['all']['unknown'], 0)
                self.assertFalse(frozen['drawings'][identity]['covariance_metric']['active'])
                self.assertTrue((out / report['fitted_files'][identity]['path']).is_file())

    def test_entry_run_uses_rgb_and_never_compares_original_scene_archives(self):
        case = make_hd_entry_case(screen_shape=(216, 384), noise_sigma=0.)
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), \
                mock.patch.object(HDEntryCase, 'source_layer_crop', side_effect=AssertionError('RGBA crop used')), \
                mock.patch('probes.probe_hd_covariance_recovery.archived_comparisons',
                           side_effect=AssertionError('original-scene archives used')):
            report = run_case(case, Path(temporary) / 'clean', compare_archives=True)
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(report['fixture'], 'entry')
        self.assertIn('Offscreen-entry', report['scope'])
        self.assertFalse(report['supplied_layer_crop_used'])
        self.assertNotIn('archived_comparisons', report)
        self.assertIn('different source placement', report['archived_comparisons_skipped'])
        self.assertEqual(len(report['source_manifest']), 49)
        self.assertEqual(report['output_summary']['frames'], 121)
        self.assertEqual(report['motion'][0]['translation'][0], -case.local_shape[1])

    def test_labels_follow_actual_case_type_and_default_labels_are_unchanged(self):
        original = fixture_metadata(make_hd_drawing_case(screen_shape=(216, 384)))
        entry = fixture_metadata(make_hd_entry_case(screen_shape=(216, 384)))
        self.assertEqual(original['source_label'], 'Source: 24 fps | original HD fixture')
        self.assertEqual(original['result_label'],
                         'Covariance fit: 60 fps | whole-pixel positions | grain not restored | unknown red')
        self.assertIn('offscreen-entry HD fixture', entry['source_label'])
        self.assertIn('offscreen entry', entry['result_label'])
        self.assertNotIn('original', entry['source_label'])
        self.assertFalse(entry['supplied_layer_crop_used'])

    def test_cli_routes_default_original_and_explicit_entry_with_both_cases(self):
        fake_report = dict(output_summary={}, foreground_summary={},
                           partitions={'heldout': {'clean_summary': {}}},
                           conditional_recovery_accepted=False)
        for fixture in ('original', 'entry'):
            with self.subTest(fixture=fixture), tempfile.TemporaryDirectory() as temporary, \
                    redirect_stdout(io.StringIO()), \
                    mock.patch('probes.probe_hd_covariance_recovery.make_hd_drawing_case') as original, \
                    mock.patch('probes.probe_hd_covariance_recovery.make_hd_entry_case') as entry, \
                    mock.patch('probes.probe_hd_covariance_recovery.run_case', return_value=fake_report) as run:
                out = Path(temporary) / 'review'
                args = ['--out', str(out), '--video']
                if fixture == 'entry':
                    args += ['--fixture', 'entry']
                main(args)
                selected, unused = (entry, original) if fixture == 'entry' else (original, entry)
                self.assertEqual(selected.call_args_list, [mock.call(noise_sigma=0.), mock.call(noise_sigma=1.7)])
                unused.assert_not_called()
                self.assertEqual(run.call_count, 2)
                for name, call in zip(('clean', 'grain'), run.call_args_list):
                    self.assertIs(call.args[0], selected.return_value)
                    self.assertEqual(call.args[1], out / name)
                    self.assertEqual(call.kwargs, dict(video=True, compare_archives=fixture == 'original'))
                report = json.loads((out / 'report.json').read_text())
                self.assertEqual(report['status'], 'complete')
                self.assertEqual(report['fixture'], fixture)
                self.assertEqual(set(report['cases']), {'clean', 'grain'})
                self.assertIn('eval/hd_entry_fixture.py', report['code_sha256'])
                self.assertTrue((out / 'producers/eval/hd_entry_fixture.py').is_file())

    def test_cli_rejects_unknown_fixture_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stderr(io.StringIO()):
            out = Path(temporary) / 'review'
            with self.assertRaises(SystemExit) as error:
                main(['--out', str(out), '--fixture', 'unrecognized'])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
