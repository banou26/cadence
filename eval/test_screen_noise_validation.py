"""Controls for the prospective spatially held-out source-null study."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from probes import validate_screen_noise as study


def packet():
    xy = np.array([[3, 11], [3, 1], [7, 7], [0, 10], [0, 0]], np.int64)
    values = np.arange(49*5*3, dtype=np.float32).reshape(49, 5, 3)
    values[:, 2] = np.nan
    known = np.full(5, (1 << 49)-1, np.uint64)
    known[2] = 0
    return dict(screen_xy=xy, source_ids=np.arange(49, dtype=np.int64), known_bits=known,
        training_xy=xy[[4, 1]], validation_xy=xy[[3, 0]], null_residuals=values)


def evidence(directory, *, wrong_split=False):
    top = dict(status='complete', cases={})
    for scene in study.SCENES:
        for condition in ('clean', 'grain'):
            key = scene+'-'+condition
            value = packet()
            if wrong_split and key == 'entry-grain':
                value['validation_xy'] = value['validation_xy'][::-1]
            archive = directory/(key+'.npz')
            np.savez_compressed(archive, **value, mean=np.array([object()], dtype=object),
                covariance=np.array([object()], dtype=object), precision=np.array([object()], dtype=object))
            report = dict(status='complete', case=key, all_originals_verified=49,
                source_residuals_read_only_at_certified_null=True, covered_source_residuals_read=False,
                query_truth_or_output_access=False, source_hashes={str(i): 'a'*64 for i in range(49)},
                compact_null_evidence=dict(path=archive.name, sha256=study.sha(archive)))
            report_path = directory/(key+'.json')
            study.write(report_path, report)
            top['cases'][key] = dict(path=report_path.name, sha256=study.sha(report_path))
    study.write(directory/'report.json', top)
    study.write(directory/'protocol.json', dict(source_only=True))


class FrozenSplitTests(unittest.TestCase):
    def test_explicit_original_fields_never_load_archived_covariance(self):
        class Archive:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __getitem__(self, key):
                self.assert_allowed(key)
                return packet()[key]

            @staticmethod
            def assert_allowed(key):
                if key not in study.INPUT_FIELDS:
                    raise AssertionError('old fitted field accessed')

        with patch.object(study.np, 'load', return_value=Archive()):
            result = study.load_input_packet('unused')
        self.assertEqual(set(result), set(study.INPUT_FIELDS))
        with patch.object(study.np, 'load', return_value=Archive()):
            geometry = study.load_input_packet('unused', include_residuals=False)
        self.assertNotIn('null_residuals', geometry)

    def test_geometry_does_not_access_any_rgb(self):
        value = packet()
        del value['null_residuals']
        result = study.prepare_geometry(value)
        np.testing.assert_array_equal(result['training_rows'], [4, 1])
        np.testing.assert_array_equal(result['validation_rows'], [3, 0])
        self.assertEqual(result['metadata']['minimum_axis_gap_pixels'], 9)
        self.assertEqual(result['metadata']['training_source_counts_sha256'],
            study.array_hash(np.array([49, 49], np.int64)))

    def test_reads_only_complete_selected_trajectories(self):
        value = packet()
        result = study.prepare_split(value)
        expected = value['null_residuals'][:, [4, 1]].transpose(1, 0, 2)
        np.testing.assert_array_equal(result['training'], expected)
        self.assertTrue(np.isfinite(result['validation']).all())
        self.assertEqual(result['metadata']['training_source_occurrences'], 98)

    def test_rejects_shared_missing_incomplete_or_close_split(self):
        for mutation in ('shared', 'missing', 'incomplete', 'gap'):
            with self.subTest(mutation=mutation):
                value = packet()
                if mutation == 'shared':
                    value['validation_xy'][0] = value['training_xy'][0]
                elif mutation == 'missing':
                    value['validation_xy'][0] = [999, 999]
                elif mutation == 'incomplete':
                    value['known_bits'][4] ^= np.uint64(1 << 17)
                else:
                    value['validation_xy'][0] = [0, 2]
                    value['screen_xy'][3] = [0, 2]
                with self.assertRaises(ValueError):
                    study.prepare_split(value)

    def test_strict_source_masks_coordinates_and_rgb_schema(self):
        invalid = {
            'source_ids': np.arange(1, 50, dtype=np.int64),
            'known_bits': np.full(5, 1 << 49, np.uint64),
            'screen_xy': packet()['screen_xy'].astype(np.float64),
            'training_xy': np.array([[0, 0], [0, 0]], np.int64),
            'null_residuals': packet()['null_residuals'].astype(np.float64),
        }
        for key, changed in invalid.items():
            with self.subTest(field=key):
                value = packet(); value[key] = changed
                with self.assertRaises(ValueError):
                    study.prepare_split(value)
        value = packet(); value['null_residuals'][0, 4, 1] = np.inf
        with self.assertRaises(ValueError):
            study.prepare_split(value)


class FreshCovarianceTests(unittest.TestCase):
    def test_train_only_population_moments_and_fixed_shrinkage(self):
        rng = np.random.default_rng(550)
        training = rng.normal(size=(40, 4, 3))
        training[:, 1] += training[:, 0]
        models, parameters = study.fit_covariances(training)
        values = training.reshape(40, 12)
        mean = values.mean(0)
        covariance = (values-mean).T@(values-mean)/40
        block = np.zeros((12, 12))
        for t in range(4):
            block[3*t:3*t+3, 3*t:3*t+3] = covariance[3*t:3*t+3, 3*t:3*t+3]
        np.testing.assert_allclose(parameters['mean'], mean, rtol=0, atol=0)
        np.testing.assert_allclose(parameters['empirical_covariance'], covariance, rtol=0, atol=1e-15)
        np.testing.assert_allclose(models['full'].covariance, .95*covariance+.05*block+.0625*np.eye(12))
        np.testing.assert_allclose(models['block'].covariance, block+.0625*np.eye(12))
        np.testing.assert_array_equal(models['full'].mean, models['block'].mean)

    def test_zero_training_uses_same_fixed_ridge_without_scene_switch(self):
        models, parameters = study.fit_covariances(np.zeros((8, 3, 3)))
        for model in models.values():
            np.testing.assert_array_equal(model.covariance, .0625*np.eye(9))
            np.testing.assert_array_equal(model.mean, np.zeros(9))
        np.testing.assert_array_equal(parameters['empirical_covariance'], np.zeros((9, 9)))

    def test_invalid_training_data(self):
        for value in (np.zeros((1, 3, 3)), np.zeros((2, 1, 3)), np.zeros((2, 3, 2)),
                np.zeros((2, 3, 3), complex), np.ones((2, 3, 3), bool),
                np.full((2, 3, 3), np.inf)):
            with self.assertRaises(ValueError):
                study.fit_covariances(value)


class ConditionalScoringTests(unittest.TestCase):
    def test_all59_fixed_patterns_partition49_source_times(self):
        patterns = study.fixed_patterns(np.arange(49, dtype=np.int64))
        self.assertEqual(len(patterns), 59)
        self.assertEqual(sum(row['group'] == 'leave_one' for row in patterns), 49)
        self.assertEqual(sum(row['group'] == 'contiguous' for row in patterns), 7)
        for row in patterns:
            q, o = row['query_times'], row['observed_times']
            self.assertEqual(len(np.intersect1d(q, o)), 0)
            np.testing.assert_array_equal(np.sort(np.r_[q, o]), np.arange(49))
        with self.assertRaises(ValueError):
            study.fixed_patterns(np.arange(-1, 48, dtype=np.int64))

    def test_all_conditional_scores_match_independent_gaussian_equations(self):
        rng = np.random.default_rng(810)
        models, _ = study.fit_covariances(rng.normal(size=(50, 4, 3)))
        validation = rng.normal(size=(7, 4, 3))
        patterns = study.fixed_patterns(np.arange(4, dtype=np.int64))
        scores, rows = study.score_validation(models, validation, patterns)
        data = validation.reshape(7, 12)
        for name, model in models.items():
            for p, pattern in enumerate(patterns):
                q = np.array([3*t+c for t in pattern['query_times'] for c in range(3)])
                o = np.array([3*t+c for t in pattern['observed_times'] for c in range(3)], np.int64)
                covariance, mean = model.covariance, model.mean
                qo, oo = covariance[np.ix_(q, o)], covariance[np.ix_(o, o)]
                prediction = mean[q]+(qo@np.linalg.solve(oo, (data[:, o]-mean[o]).T)).T
                conditional = covariance[np.ix_(q, q)]-qo@np.linalg.solve(oo, covariance[np.ix_(o, q)])
                residual = data[:, q]-prediction
                quadratic = np.sum(residual.T*np.linalg.solve(conditional, residual.T), axis=0)
                logdet = np.linalg.slogdet(conditional)[1]
                expected = .5*(len(q)*np.log(2*np.pi)+logdet+quadratic)/len(q)
                np.testing.assert_allclose(scores[name+'_nll'][p], expected, rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(scores[name+'_mse'][p], np.mean(residual**2, axis=1), atol=1e-13)
                np.testing.assert_allclose(scores[name+'_mahalanobis_per_scalar'][p], quadratic/len(q), atol=1e-13)
        self.assertTrue(all(set(row['models']) == {'full', 'block'} for row in rows))
        self.assertTrue(all('winner' not in row for row in rows))

    def test_held_evaluation_changes_scores_not_train_only_coefficients(self):
        rng = np.random.default_rng(534)
        models, parameters = study.fit_covariances(rng.normal(size=(30, 3, 3)))
        frozen = {name: value.tobytes() for name, value in parameters.items()}
        patterns = [study.fixed_patterns(np.arange(3, dtype=np.int64))[1]]
        values = rng.normal(size=(5, 3, 3))
        before, _ = study.score_validation(models, values, patterns)
        values[:, 0] += 10
        after, _ = study.score_validation(models, values, patterns)
        self.assertGreater(float(after['full_mse'].mean()), float(before['full_mse'].mean()))
        self.assertEqual(frozen, {name: value.tobytes() for name, value in parameters.items()})

    def test_nonreal_nonfinite_and_incomplete_model_set_fail(self):
        models, _ = study.fit_covariances(np.zeros((5, 3, 3)))
        patterns = study.fixed_patterns(np.arange(3, dtype=np.int64))
        for values in (np.zeros((2, 3, 3), complex), np.ones((2, 3, 3), bool),
                np.full((2, 3, 3), np.nan), np.zeros((0, 3, 3))):
            with self.assertRaises(ValueError):
                study.score_validation(models, values, patterns)
        with self.assertRaises(ValueError):
            study.score_validation({'full': models['full']}, np.zeros((2, 3, 3)), patterns)


class StudyPreflightTests(unittest.TestCase):
    def test_completion_rechecks_outputs_even_when_local_report_hash_is_refreshed(self):
        for refresh_local_report in (False, True):
            with self.subTest(refresh_local_report=refresh_local_report), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary); directory = output/'test'; directory.mkdir()
                split = directory/'split.npz'
                np.savez_compressed(split, coordinates=np.array([[1, 2]], np.int64))
                summary = dict(case='test', status='unavailable', files={'split.npz': study.sha(split)})
                path = directory/'report.json'; study.write(path, summary)
                registry = dict(test=dict(path='test/report.json', sha256=study.sha(path),
                    status='unavailable', groups=None))
                self.assertEqual(len(study.verify_output_bindings(output, registry)), 2)
                np.savez_compressed(split, coordinates=np.array([[1, 3]], np.int64))
                if refresh_local_report:
                    summary['files']['split.npz'] = study.sha(split)
                    path.unlink(); study.write(path, summary)
                with self.assertRaisesRegex(ValueError, 'input binding'):
                    study.verify_output_bindings(output, registry)

    def test_output_report_cannot_escape_study_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/'study'; output.mkdir()
            registry = dict(test=dict(path='../report.json', sha256='a'*64, status='unavailable'))
            with self.assertRaisesRegex(ValueError, 'escapes'):
                study.verify_output_bindings(output, registry)

    def test_twelve_input_and_split_bindings_precede_fit_and_small_splits_abstain(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root/'evidence'; source.mkdir()
            evidence(source)
            args = type('Args', (), dict(evidence=source, out=root/'out'))()
            with patch.object(study, 'PRODUCERS', ()), patch.object(study, 'fit_covariances') as fit:
                with contextlib.redirect_stdout(io.StringIO()):
                    study.run(args)
            fit.assert_not_called()
            frozen = study.read(args.out/'protocol-frozen.json')
            report = study.read(args.out/'report.json')
            self.assertTrue(frozen['all_twelve_splits_validated_before_any_new_fit'])
            self.assertEqual(len(frozen['split_metadata']), 12)
            self.assertEqual(len(frozen['source_hashes']), 12)
            self.assertEqual(len(frozen['input_files']), 26)
            self.assertEqual(report['completed_cases'], 0)
            self.assertEqual(len(report['verified_output_bindings']), 24)
            self.assertTrue(all(row['status'] == 'unavailable' for row in report['cases'].values()))
            self.assertFalse(frozen['old_covariance_read'])
            self.assertFalse(frozen['native_candidate'])

    def test_clean_grain_registry_mismatch_fails_before_fitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root/'evidence'; source.mkdir()
            evidence(source, wrong_split=True)
            args = type('Args', (), dict(evidence=source, out=root/'out'))()
            with patch.object(study, 'PRODUCERS', ()), patch.object(study, 'fit_covariances') as fit:
                with self.assertRaisesRegex(ValueError, 'clean/grain'):
                    study.run(args)
            fit.assert_not_called()
            self.assertFalse(args.out.exists())

    def test_changed_original_archive_fails_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root/'evidence'; source.mkdir()
            evidence(source)
            np.savez_compressed(source/'entry-clean.npz', **packet())
            args = type('Args', (), dict(evidence=source, out=root/'out'))()
            with patch.object(study, 'PRODUCERS', ()), patch.object(study, 'fit_covariances') as fit:
                with self.assertRaisesRegex(ValueError, 'input binding'):
                    study.run(args)
            fit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
