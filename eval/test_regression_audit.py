from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from cadence.contextual_composite import fit_contextual_composite
from probes import audit_regression as audit


class RegressionAuditTests(unittest.TestCase):
    def test_six_distinct_scenes_require_all_twelve_case_freezes(self):
        self.assertEqual(len(audit.SCENES), 6)
        self.assertEqual(len(audit.CASE_KEYS), 12)
        audit.require_complete_pack(dict(status='complete', cases={k: {} for k in audit.CASE_KEYS}, all_candidates_fixed_before_any_oracle_scoring=True))
        for keys in (set(list(audit.CASE_KEYS)[:6]), audit.CASE_KEYS-{'coast-grain'}):
            with self.assertRaises(ValueError):
                audit.require_complete_pack(dict(status='complete', cases={k: {} for k in keys}, all_candidates_fixed_before_any_oracle_scoring=True))
        with self.assertRaises(ValueError):
            audit.require_complete_pack(dict(status='running', cases={k: {} for k in audit.CASE_KEYS}, all_candidates_fixed_before_any_oracle_scoring=True))

    def test_incomplete_pack_never_dispatches_or_creates_output(self):
        with TemporaryDirectory() as temporary:
            args = SimpleNamespace(run=Path(temporary)/'run', out=Path(temporary)/'out', reference=None, video=False, workers=1)
            with patch.object(audit, 'sha', return_value='test-only'), patch.object(audit, 'read', return_value={'cases': {}}), patch.object(audit, 'worker') as worker:
                with self.assertRaises(ValueError):
                    audit.run(args)
                worker.assert_not_called()
                self.assertFalse(args.out.exists())

    def test_unknown_and_gained_support_are_not_old_successes(self):
        error = np.array([[9., 9., 20., 0., 0.]], np.float32)
        old = np.array([[0., 100., 100., 0., 0.]], np.float32)
        known = np.array([[True, True, False, False, True]])
        previous = np.array([[True, False, False, True, False]])
        counts = audit.pair_counts(error, old, known, previous)
        self.assertEqual(counts['common_newly_bad'], 1)
        self.assertEqual(counts['newly_supported_bad'], 1)
        self.assertEqual(counts['support_gained'], 2)
        self.assertEqual(counts['support_lost'], 1)
        self.assertEqual(counts['current_unknown'], 2)
        self.assertEqual(counts['unknown_current_over4'], 1)
        self.assertEqual(counts['common_resolved'], 0)
        self.assertEqual(audit.regression_status(counts)['regression_reasons'],
                         ['common_newly_bad', 'newly_supported_bad', 'support_lost'])

    def test_reference_nan_or_negative_error_cannot_count_as_correct(self):
        known = np.ones((1, 1), bool)
        for value in (np.nan, np.inf, -1.):
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit.pair_counts(np.zeros((1, 1)), np.array([[value]]), known, known)

    def test_duplicate_binding_conflict_is_rejected_even_if_file_changes_between_reads(self):
        checked = {}
        with patch.object(audit, 'sha', side_effect=['first', 'second']):
            audit.bind_hash(checked, Path('/tmp/one-binding'), 'first')
            with self.assertRaisesRegex(ValueError, 'conflicting duplicate'):
                audit.bind_hash(checked, Path('/tmp/one-binding'), 'second')

    def test_signed_zero_is_not_reported_byte_exact(self):
        old = dict(premultiplied=np.zeros((1, 1, 3), np.float32), alpha=np.zeros((1, 1), np.float32),
            supported=np.ones((1, 1), bool), observation_count=np.ones((1, 1), np.int64), information_ratio=np.ones((1, 1), np.float32))
        current = {key: value.copy() for key, value in old.items()}
        current['alpha'][0, 0] = -0.
        state = np.full((1, 1), 3, np.int8)
        result = audit.array_comparison(current, old, state, state)
        self.assertFalse(result['fields']['alpha']['byte_exact'])
        self.assertFalse(result['protected_state3_exact'])

    def test_failed_case_exit_preserves_completed_report(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            report = dict(status='complete', cases_with_regressions=['coast-grain'])
            with self.assertRaisesRegex(RuntimeError, 'coast-grain'):
                audit.write_completion(directory, report)
            self.assertEqual(audit.read(directory/'report.json'), report)

    def test_case_regression_is_not_hidden_by_larger_improvement_elsewhere(self):
        known = np.ones((1, 100), bool)
        good = audit.pair_counts(np.zeros((1, 100)), np.ones((1, 100))*10, known, known)
        bad_error = np.zeros((1, 100)); bad_error[0, 0] = 5
        bad = audit.pair_counts(bad_error, np.zeros((1, 100)), known, known)
        self.assertEqual(good['common_resolved'], 100)
        self.assertFalse(audit.regression_status(good)['regression_detected'])
        self.assertTrue(audit.regression_status(bad)['regression_detected'])

    def test_already_bad_amplification_uses_fixed_numerical_allowance(self):
        allowance = audit.AMPLIFICATION_ALLOWANCE
        previous = np.array([[5., 5., 5., 5., 100.]])
        current = np.array([[100., 5.+0.5*allowance, 5.+2*allowance, 5., 4.]])
        known = np.ones(current.shape, bool)
        counts = audit.pair_counts(current, previous, known, known)
        self.assertEqual(counts['common_already_bad_amplified'], 2)
        self.assertEqual(counts['common_newly_bad'], 0)
        self.assertEqual(counts['common_resolved'], 1)
        self.assertEqual(audit.regression_status(counts)['regression_reasons'], ['common_already_bad_amplified'])
        self.assertEqual(audit.REGRESSION_POLICY['common_already_bad_amplification_allowance'], 1e-4)

    def test_amplification_never_uses_unknown_previous_or_current_pixels(self):
        current, previous = np.full((1, 3), 100.), np.full((1, 3), 5.)
        known = np.array([[True, True, False]])
        old_known = np.array([[False, False, True]])
        counts = audit.pair_counts(current, previous, known, old_known)
        self.assertEqual(counts['common_already_bad_amplified'], 0)
        self.assertEqual(counts['newly_supported_bad'], 2)
        self.assertEqual(counts['support_lost'], 1)

    def test_both_baselines_gate_independently(self):
        known = np.ones((1, 1), bool)
        for baseline, previous, current, failing, reason in (
                (0., 100., 100., 'baseline', 'common_newly_bad'),
                (100., 10., 50., 'reference', 'common_already_bad_amplified'),
                (5., 100., 50., 'baseline', 'common_already_bad_amplified')):
            with self.subTest(baseline=baseline, previous=previous, current=current):
                first = audit.pair_counts(np.array([[current]]), np.array([[baseline]]), known, known)
                second = audit.pair_counts(np.array([[current]]), np.array([[previous]]), known, known)
                status = audit.combined_regression_status(first, second)
                self.assertTrue(status['regression_detected'])
                self.assertTrue(status[failing+'_status']['regression_detected'])
                self.assertEqual(status['regression_reasons'], [failing+':'+reason])
                self.assertFalse(status['complete_within_error_threshold'])

    def test_unchanged_old_errors_remain_nonregression_but_not_quality_success(self):
        error, known = np.array([[10.]]), np.ones((1, 1), bool)
        counts = audit.pair_counts(error, error, known, known)
        status = audit.combined_regression_status(counts, counts)
        self.assertFalse(status['regression_detected'])
        self.assertFalse(status['baseline_status']['regression_detected'])
        self.assertFalse(status['reference_status']['regression_detected'])
        self.assertFalse(status['complete_within_error_threshold'])
        self.assertIsNone(audit.combined_regression_status(counts)['reference_status'])

    def test_nonregression_is_not_complete_artifact_free_with_unknowns(self):
        known = np.array([[True, False]])
        counts = audit.pair_counts(np.zeros((1, 2)), np.zeros((1, 2)), known, known)
        status = audit.regression_status(counts)
        self.assertFalse(status['regression_detected'])
        self.assertFalse(status['complete_within_error_threshold'])

    def test_source_anchor_restoration_is_exact_without_a_source_index_bypass(self):
        rng = np.random.default_rng(3)
        source = rng.uniform(0, 255, (7, 9, 3)).astype(np.float32)
        prediction = rng.uniform(0, 255, source.shape).astype(np.float32)
        np.testing.assert_array_equal(audit.restore_frame(prediction, prediction, source), source)
        self.assertFalse(np.array_equal(audit.restore_frame(prediction+1, prediction, source), source))

    def test_reference_cannot_change_fixture_sources_or_clock(self):
        fit = dict(scene_id='entry', condition='clean', fixture_kwargs={'scene_id': 'entry', 'noise_sigma': 0},
                   source_hashes={str(i): str(i) for i in range(49)})
        report = dict(**fit, clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121),
            frames=[dict(output_index=i, source_id=i*24//60, drawing_id='a') for i in range(121)])
        audit.validate_reference_metadata(report, fit)
        for field, replacement in (('source_hashes', {}), ('fixture_kwargs', {}), ('clock', {}), ('frames', report['frames'][:-1])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.validate_reference_metadata(dict(report, **{field: replacement}), fit)

    def test_reference_map_tampering_is_rejected_before_scoring(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fit = dict(scene_id='entry', condition='clean', fixture_kwargs={'scene_id': 'entry', 'noise_sigma': 0},
                       source_hashes={str(i): str(i) for i in range(49)})
            image = directory/'map.npz'
            np.savez_compressed(image, error=np.zeros((1, 1), np.float32), known=np.ones((1, 1), bool))
            frames = [dict(output_index=i, source_id=i*24//60, drawing_id='a',
                error_map=dict(path='map.npz', sha256=audit.sha(image))) for i in range(121)]
            report = dict(**fit, clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121), frames=frames,
                canonical_files={i: dict(path='map.npz', sha256=audit.sha(image)) for i in ('a', 'b')})
            audit.write(directory/'case.json', report)
            audit.write(directory/'report.json', dict(status='complete', corpus_sha256='original corpus', cases={key: dict(report_path='case.json',
                report_sha256=audit.sha(directory/'case.json')) for key in audit.CASE_KEYS}))
            cases = {'entry-clean': (Path('/unused'), fit)}
            with self.assertRaisesRegex(ValueError, 'query corpus fingerprint differs'):
                audit.verify_reference(directory, cases, corpus_sha256='changed query renderer')
            audit.verify_reference(directory, cases, corpus_sha256='original corpus')
            image.write_bytes(b'changed archive')
            with self.assertRaisesRegex(ValueError, 'frozen binding changed'):
                audit.verify_reference(directory, cases, corpus_sha256='original corpus')

    def test_tiny_context_support_gain_and_saved_reference_replay(self):
        # Renderer-only supplied controls, never one of the six evaluation scenes.
        class TinyCase:
            source_ids = range(49)
            source_fps = 24
            local_shape = (2, 2)
            screen_shape = (4, 6)
            def __init__(self):
                self.truth = self
                self.alpha = {i: np.ones((2, 2), np.float32) for i in ('a', 'b')}
                self.premultiplied = {i: np.full((2, 2, 3), value, np.float32) for i, value in (('a', 100), ('b', 120))}
                self.thin_appendage = {i: np.zeros((2, 2), bool) for i in ('a', 'b')}
                self._occluder = np.zeros((4, 6, 3), np.float32), np.zeros((4, 6), np.float32)
            def drawing_id_at_source(self, i):
                return 'a' if (i//6) % 2 == 0 else 'b'
            def source_local_to_screen(self, i):
                return np.eye(3)
            def background_at(self, time):
                return np.full((4, 6, 3), 80, np.float32)
            def render(self, time):
                image = self.background_at(time)
                identity = self.drawing_id_at_source(min(48, int(np.floor(time*24+1e-9))))
                image[:2, :2] = self.premultiplied[identity]
                return image
            def source_observation(self, i):
                time = i/24
                return CompositeObservation(i, self.drawing_id_at_source(i), time, self.render(time),
                    self.background_at(time), np.eye(3), np.ones((4, 6), bool))
        case = TinyCase()
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fit = dict(scene_id='entry', condition='clean', role='regression', fixture_kwargs={'scene_id': 'entry', 'noise_sigma': 0},
                source_hashes={str(i): audit._observation_hash(case.source_observation(i)) for i in range(49)},
                outside_known={'a': True, 'b': True}, files={}, contextual_reports={})
            for stage in ('baseline', 'current'):
                for identity in ('a', 'b'):
                    name = stage+'-'+identity
                    path = directory/(name+'.npz')
                    support = np.zeros((2, 2), bool); support[0, 0] = True
                    p = np.zeros((2, 2, 3), np.float32); p[0, 0] = case.premultiplied[identity][0, 0]
                    a = support.astype(np.float32)
                    np.savez(path, premultiplied=p, alpha=a, supported=support,
                        observation_count=np.full((2, 2), sum(case.drawing_id_at_source(i) == identity for i in range(49)), np.int32),
                        information_ratio=np.zeros((2, 2), np.float32))
                    fit['files'][name] = {'path': path.name}
                    name = stage+'-diagnostics-'+identity
                    path = directory/(name+'.npz')
                    np.savez(path, state=np.where(support, 1, -1).astype(np.int8))
                    fit['files'][name] = {'path': path.name}
            for identity in ('a', 'b'):
                observations = [case.source_observation(i) for i in range(49) if case.drawing_id_at_source(i) == identity]
                evidence = fit_contextual_composite(observations, case.local_shape, zero_noise_confirmed=False)
                path = directory/('contextual-'+identity+'.npz')
                np.savez(path, **evidence.to_arrays())
                fit['files']['contextual-'+identity] = {'path': path.name}
                fit['contextual_reports'][identity] = evidence.summary()
            with patch('eval.regression_fixture.make_regression_case', return_value=case), patch('eval.regression_fixture.regression_case_spec', return_value={'scope': 'tiny renderer-only test'}):
                first = audit.audit_case('tiny', directory/'fit.json', fit, directory/'first', video=False)
                self.assertFalse(first['complete_within_error_threshold'])
                self.assertEqual(first['baseline_comparison']['current_unknown'], 3*121)
                for metadata in fit['contextual_reports'].values():
                    metadata['zero_noise_confirmed'] = True
                    metadata['zero_noise_provenance'] = 'independent clean analytic control'
                second = audit.audit_case('tiny', directory/'fit.json', fit, directory/'second', video=False,
                    reference=(directory/'first'/'report.json', first))
                changed_path = directory/fit['files']['contextual-a']['path']
                with np.load(changed_path, allow_pickle=False) as archive:
                    changed = {key: archive[key] for key in archive.files}
                changed['first_image'][0, 1] += 1
                np.savez(changed_path, **changed)
                with self.assertRaisesRegex(ValueError, 'contextual source evidence did not reproduce'):
                    audit.audit_case('tiny', directory/'fit.json', fit, directory/'corrupt', video=False)
                self.assertFalse((directory/'corrupt').exists())
            self.assertEqual(second['reference_comparison']['support_gained'], 3*121)
            self.assertEqual(second['reference_comparison']['newly_supported_bad'], 0)
            self.assertEqual(second['reference_comparison']['support_lost'], 0)
            self.assertTrue(second['complete_within_error_threshold'])
            self.assertFalse(second['regression_detected'])
            self.assertFalse(second['baseline_status']['regression_detected'])
            self.assertFalse(second['reference_status']['regression_detected'])
            self.assertEqual(second['regression_policy'], audit.REGRESSION_POLICY)
            self.assertEqual(second['baseline_comparison']['current_bad'], 0)
            self.assertEqual(len(second['source_anchors']), 49)
            self.assertTrue(all(row['original_exact'] for row in second['source_anchors']))
            self.assertEqual(len(second['frames']), 121)
            for row in second['frames']:
                path = directory/'second'/row['error_map']['path']
                self.assertEqual(audit.sha(path), row['error_map']['sha256'])
                with np.load(path, allow_pickle=False) as archive:
                    self.assertTrue(archive['known'].all())
                    self.assertTrue((archive['error'] == 0).all())


if __name__ == '__main__':
    unittest.main()
