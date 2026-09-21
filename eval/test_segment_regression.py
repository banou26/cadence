"""Source-only archive and global-freeze controls for the native segment trial."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_segment_source_packets import inputs
from probes.regression_profile_stage import read, sha
from probes.run_regression import FIELDS, ROOT, atomic_json, specs
from probes.run_segment_regression import (BUCKET_POLICY, COMPILER_SETTINGS, NEW_PRODUCERS, POLICY,
    SOLVE_SETTINGS, SOURCE_SETTINGS, fit_case, load_inputs, load_noise_study,
    load_clean_context, merge_bindings, read_case_noise, verify_suite)
from probes.audit_regression import REGRESSION_POLICY
from probes.segment_screen_gls import SegmentQuadratic
from probes.validate_screen_noise import POLICY as NOISE_POLICY, PRODUCERS as NOISE_PRODUCERS, verify_output_bindings


def fixture_files(directory, *, clean=False):
    case, _, kwargs = inputs()
    case.drawing_id_at_source = lambda index: case.source_observation(index).drawing_id
    for rows in (kwargs['base'], kwargs['proposal']):
        for row in rows.values():
            row['observation_count'] = np.full(case.local_shape, 3, np.int32)
            row['information_ratio'] = np.full(case.local_shape, .75, np.float32)
    if clean:
        for identity in case.drawing_ids:
            kwargs['selected'][identity][:] = False
            kwargs['proposal'][identity] = {name: value.copy() for name, value in kwargs['base'][identity].items()}
    common = dict(key='tiny-clean' if clean else 'tiny-grain', condition='clean' if clean else 'grain',
        fixture_kwargs={}, source_hashes=kwargs['expected_hashes'], outside_known=kwargs['outside_known'],
        local_shape=list(case.local_shape), screen_shape=list(case.screen_shape))
    base, raw = dict(common, files={}), dict(common, files={}, profile_recovery=dict(enabled=True, inputs={}))
    for directory_name, fit, rows in (('base', base, kwargs['base']), ('raw', raw, kwargs['proposal'])):
        folder = directory/directory_name
        folder.mkdir()
        for identity, values in rows.items():
            path = folder/('current-'+identity+'.npz')
            np.savez_compressed(path, **values)
            fit['files']['current-'+identity] = dict(path=path.name, sha256=sha(path))
            if directory_name == 'raw':
                incoming = folder/('incoming-'+identity+'.npz')
                np.savez_compressed(incoming, **kwargs['base'][identity])
                fit['files']['incoming-'+identity] = dict(path=incoming.name, sha256=sha(incoming))
                fit['profile_recovery']['inputs'][identity] = dict(current='incoming-'+identity)
                selected = folder/('profile-result-'+identity+'.npz')
                np.savez_compressed(selected, selected=kwargs['selected'][identity])
                fit['files']['profile-result-'+identity] = dict(path=selected.name, sha256=sha(selected))
        atomic_json(folder/'fit-frozen.json', fit)
    folder = directory/'noise'
    folder.mkdir()
    archive = folder/'fresh-models.npz'
    np.savez_compressed(archive, mean=np.zeros(3*len(case.source_ids)),
        full_covariance=np.eye(3*len(case.source_ids)), block_covariance=2*np.eye(3*len(case.source_ids)))
    report_path = folder/'report.json'
    atomic_json(report_path, dict(status='complete', source_hashes=kwargs['expected_hashes'],
        files={'fresh-models.npz': sha(archive)}))
    noise = dict(path=str(archive), sha256=sha(archive), report_path=str(report_path),
        report_sha256=sha(report_path), fields=['mean', 'full_covariance'], source_hashes=kwargs['expected_hashes'])
    task = (common['key'], directory/'base/fit-frozen.json', base,
        directory/'raw/fit-frozen.json', raw, noise, directory/'candidate')
    return case, kwargs, task


def noise_study_fixture(directory):
    producers = {name: sha(ROOT/name) for name in NOISE_PRODUCERS}
    inputs = {str((ROOT/name).resolve()): digest for name, digest in producers.items()}
    sources = {str(i): str(i).zfill(64) for i in range(49)}
    cases, reports, splits = {}, {}, {}
    for spec in specs():
        key = spec['key']
        cases[key] = (directory/(key+'-base.json'), dict(source_hashes=sources))
        folder = directory/key
        folder.mkdir()
        np.savez_compressed(folder/'split.npz', source_ids=np.arange(49))
        np.savez_compressed(folder/'fresh-models.npz', mean=np.zeros(147), full_covariance=np.eye(147))
        np.savez_compressed(folder/'validation-scores.npz', placeholder=np.zeros(1))
        splits[key] = dict(source_count=49, test_metadata=True)
        files = {path.name: sha(path) for path in folder.iterdir()}
        meta = dict(case=key, status='complete', source_hashes=sources, split=splits[key],
            model_selection=False, archived_covariance_used=False, groups={}, files=files)
        atomic_json(folder/'report.json', meta)
        reports[key] = dict(path=key+'/report.json', sha256=sha(folder/'report.json'), status='complete', groups={})
    protocol = dict(policy=NOISE_POLICY, producers=producers, input_files=inputs,
        source_hashes={key: sources for key in cases}, split_metadata=splits,
        all_twelve_inputs_bound_before_any_new_fit=True, all_twelve_splits_validated_before_any_new_fit=True,
        source_only=True, native_candidate=False, old_covariance_read=False)
    atomic_json(directory/'protocol-frozen.json', protocol)
    report = dict(status='complete', completed_cases=12, cases=reports, policy=NOISE_POLICY,
        protocol_sha256=sha(directory/'protocol-frozen.json'), input_and_producer_bindings=inputs,
        verified_output_bindings=verify_output_bindings(directory, reports), original_sources_bound=588,
        archived_covariance_used=False)
    atomic_json(directory/'report.json', report)
    return cases, protocol, report


def clean_context_fixture(directory):
    case, kwargs, task = fixture_files(directory)
    key, base_path, base_fit = task[:3]
    bucket = directory/'bucket'
    review = bucket/'review'
    report_path = review/key/'report.json'
    report_path.parent.mkdir(parents=True)
    bucket_fit = bucket/'fit.json'
    meta = dict(source_hashes=base_fit['source_hashes'], fixture_kwargs=base_fit['fixture_kwargs'])
    atomic_json(bucket_fit, meta)
    suite_bindings = {str(bucket_fit): sha(bucket_fit)}
    canonical = {}
    for identity, values in kwargs['base'].items():
        path = report_path.parent/('current-'+identity+'.npz')
        np.savez_compressed(path, **values, state=np.zeros(case.local_shape, np.int8))
        canonical[identity] = dict(path=path.name, sha256=sha(path))
    counts = {name: 0 for name in REGRESSION_POLICY['failures']}
    counts.update(current_bad=0, current_unknown=0)
    report = dict(canonical_coefficients_unchanged=True, accepted_supported_output_exact=True,
        grain_pixels_and_support_unchanged=True, all49_original_sources_verified=True,
        all_bucket_fields_reproduced_from_original_sources=True, policy=BUCKET_POLICY,
        regression_policy=REGRESSION_POLICY, regression_detected=False, regression_reasons=[],
        baseline_comparison=counts, reference_comparison=counts, canonical_files=canonical,
        exports={}, previews={})
    for group in ('exports', 'previews'):
        for name in ('original', 'result', 'comparison'):
            path = report_path.parent/(group+'-'+name+'.mp4')
            path.write_bytes(b'synthetic bounded archive')
            report[group][name] = dict(path=str(path), file_sha256=sha(path))
    atomic_json(report_path, report)
    audit = dict(files=suite_bindings, reference_files={}, policy=BUCKET_POLICY, producers={},
        regression_policy=REGRESSION_POLICY, all_twelve_fits_bound_before_oracle=True,
        candidate=str(bucket), reference=str(base_path.parent/'review'))
    atomic_json(review/'audit-inputs-frozen.json', audit)
    top = dict(status='complete', policy=BUCKET_POLICY, regression_policy=REGRESSION_POLICY,
        cases_with_regressions=[], candidate=str(bucket), reference=str(base_path.parent/'review'),
        audit_inputs_sha256=sha(review/'audit-inputs-frozen.json'), cases={key:{
            name: report[name] for name in ('baseline_comparison', 'reference_comparison',
                                           'regression_detected', 'regression_reasons')}})
    atomic_json(review/'report.json', top)
    original = {key: (base_path, base_fit)}
    bucket_result = (dict(producers={}), dict(base=str(base_path.parent), corpus_sha256='corpus'),
        {key: (bucket_fit, meta, base_path, base_fit)}, suite_bindings)
    references = ({key:(report_path, report)}, {str(review/'report.json'):sha(review/'report.json'),
        str(report_path):sha(report_path)})
    return bucket, base_path.parent, original, bucket_result, references


class SegmentRegressionTests(unittest.TestCase):
    def test_direct_cli_from_another_directory_has_explicit_clean_reference_flag(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run([sys.executable, str(ROOT/'probes/run_segment_regression.py'), '--help'],
                cwd=temporary, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--clean-context-run', result.stdout)
        self.assertIn('--fit-only', result.stdout)

    def test_complete_source_fit_archives_packet_sparse_solve_and_five_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            case, kwargs, task = fixture_files(directory)
            with patch('eval.regression_fixture.make_regression_case', return_value=case), \
                    patch('probes.run_segment_regression.load_clean_context',
                          side_effect=AssertionError('accepted clean output must never enter source fitting')):
                key, binding = fit_case(task)
            self.assertEqual(key, 'tiny-grain')
            path = Path(binding['fit_path'])
            self.assertEqual(sha(path), binding['fit_sha256'])
            meta = read(path)
            self.assertEqual(meta['policy'], POLICY)
            self.assertEqual(meta['source_settings'], SOURCE_SETTINGS)
            self.assertEqual(set(meta['files']), {'a', 'b'})
            self.assertEqual(meta['packet_report']['original_sources_verified_twice'], 6)
            packet = np.load(path.parent/meta['evidence']['source-packet']['path'])
            self.assertEqual(packet['original'].shape, (4, 6, 3))
            self.assertTrue((packet['visible'] & ~packet['known_null'] & (packet['variable_ids'] < 0)).any())
            solve = read(path.parent/meta['evidence']['solve']['path'])
            self.assertEqual(solve['solver_settings'], SOLVE_SETTINGS)
            self.assertEqual(solve['compiler_settings'], COMPILER_SETTINGS)
            self.assertEqual(solve['status'], 'numerical_gap')
            quadratic = np.load(path.parent/meta['evidence']['quadratic']['path'])
            self.assertEqual(quadratic['shape'].dtype, np.int64)
            self.assertEqual(quadratic['constant'].shape, ())
            for identity, artifact in meta['files'].items():
                with np.load(path.parent/artifact['path']) as candidate:
                    self.assertEqual(set(candidate.files), set(FIELDS))
                    for field in FIELDS:
                        if field not in ('premultiplied', 'alpha'):
                            self.assertEqual(candidate[field].tobytes(), kwargs['base'][identity][field].tobytes())
                        else:
                            mask = kwargs['selected'][identity]
                            self.assertEqual(candidate[field][~mask].tobytes(), kwargs['base'][identity][field][~mask].tobytes())

    def test_empty_clean_case_preserves_every_array_and_still_replays_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            case, kwargs, task = fixture_files(Path(temporary), clean=True)
            with patch('eval.regression_fixture.make_regression_case', return_value=case):
                _, binding = fit_case(task)
            path = Path(binding['fit_path'])
            meta = read(path)
            self.assertEqual(meta['solve_summary']['status'], 'no_variables')
            self.assertEqual(meta['packet_report']['original_sources_verified_twice'], 6)
            self.assertEqual(meta['packet_report']['selected_variables'], 0)
            for identity, artifact in meta['files'].items():
                with np.load(path.parent/artifact['path']) as candidate:
                    for name in FIELDS:
                        self.assertEqual(candidate[name].tobytes(), kwargs['base'][identity][name].tobytes())

    def test_unresolved_solver_preserves_diagnostics_but_cannot_freeze_candidate(self):
        with tempfile.TemporaryDirectory() as temporary:
            case, _, task = fixture_files(Path(temporary))
            result = dict(status='numerically_unresolved', point=np.zeros(2), numerical_gap=1.,
                iterations=1, reduced_objective=0., exact_solver_or_quality_certificate=False)
            with patch('eval.regression_fixture.make_regression_case', return_value=case), \
                    patch.object(SegmentQuadratic, 'solve', return_value=result), \
                    self.assertRaisesRegex(ValueError, 'unresolved'):
                fit_case(task)
            self.assertTrue((task[-1]/'solve.json').exists())
            self.assertFalse((task[-1]/'fit-frozen.json').exists())
            self.assertFalse((task[-1]/'candidate-a.npz').exists())

    def test_incoming_byte_change_fails_even_with_updated_artifact_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, task = fixture_files(Path(temporary))
            raw = task[4]
            item = raw['files']['incoming-a']
            path = task[3].parent/item['path']
            with np.load(path) as archive:
                values = {name: archive[name] for name in archive.files}
            values['premultiplied'][0, 1, 0] += 1
            np.savez_compressed(path, **values)
            item['sha256'] = sha(path)
            with self.assertRaisesRegex(ValueError, 'incoming'):
                load_inputs(task[1], task[2], task[3], raw)

    def test_v18_context_filtered_archive_cannot_masquerade_as_raw_v17(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, task = fixture_files(Path(temporary))
            filtered = dict(task[4], profile_context=dict(enabled=True))
            with self.assertRaisesRegex(ValueError, 'raw V17'):
                load_inputs(task[1], task[2], task[3], filtered)

    def test_current_support_change_cannot_be_hidden_as_a_proposal(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, task = fixture_files(Path(temporary))
            raw = task[4]
            item = raw['files']['current-a']
            path = task[3].parent/item['path']
            with np.load(path) as archive:
                values = {name: archive[name] for name in archive.files}
            values['observation_count'][0, 1] += 1
            np.savez_compressed(path, **values)
            item['sha256'] = sha(path)
            with self.assertRaisesRegex(ValueError, 'metadata'):
                load_inputs(task[1], task[2], task[3], raw)

    def test_noise_field_selection_and_changed_model_bytes_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, task = fixture_files(Path(temporary))
            info = task[5]
            with self.assertRaisesRegex(ValueError, 'uniform'):
                read_case_noise(info | dict(fields=['mean', 'block_covariance']))
            np.testing.assert_array_equal(read_case_noise(info).covariance, np.eye(18))
            with Path(info['path']).open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'bound file changed'):
                read_case_noise(info)

    def test_completed_noise_study_binds_machine_protocol_not_human_document(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            cases, _, report = noise_study_fixture(folder)
            models, bindings = load_noise_study(folder, cases)
            self.assertEqual(len(models), 12)
            self.assertEqual(bindings[str(folder/'protocol-frozen.json')], report['protocol_sha256'])
            np.testing.assert_array_equal(read_case_noise(models['entry-grain']).covariance, np.eye(147))
            for item in models.values():
                self.assertEqual(item['fields'], ['mean', 'full_covariance'])

    def test_noise_protocol_split_change_is_rejected_even_with_updated_protocol_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            cases, protocol, report = noise_study_fixture(folder)
            protocol['split_metadata']['entry-grain']['source_count'] = 48
            atomic_json(folder/'protocol-frozen.json', protocol)
            report['protocol_sha256'] = sha(folder/'protocol-frozen.json')
            atomic_json(folder/'report.json', report)
            with self.assertRaisesRegex(ValueError, 'same original sources'):
                load_noise_study(folder, cases)

    def test_incomplete_pack_rejected_before_oracle_or_case_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            atomic_json(folder/'all-fits-frozen.json', dict(status='complete', cases={'entry-clean': {}}))
            atomic_json(folder/'suite-design.json', dict(cases=['entry-clean']))
            with self.assertRaisesRegex(ValueError, 'all six'):
                verify_suite(folder)

    def test_joint_manifest_omission_cannot_remove_required_new_producer(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            keys = [row['key'] for row in specs()]
            producers = {name: '0'*64 for name in NEW_PRODUCERS if name != 'probes/segment_trial_protocol.md'}
            design = dict(cases=keys, policy=POLICY, producers=producers,
                base=str(folder/'base'), proposal=str(folder/'raw'), noise_study=str(folder/'noise'),
                clean_context_run=str(folder/'clean'))
            atomic_json(folder/'suite-design.json', design)
            atomic_json(folder/'all-fits-frozen.json', dict(status='complete', cases={key: {} for key in keys},
                policy=POLICY, producers=producers, all_candidates_fixed_before_any_oracle_scoring=True,
                suite_design_sha256=sha(folder/'suite-design.json')))
            with patch('probes.run_segment_regression._frozen_suite', return_value=(dict(producers={}), {}, {})), \
                    patch('probes.run_segment_regression.load_noise_study', return_value=({}, {})), \
                    patch('probes.run_segment_regression.load_clean_context', return_value=({}, {})), \
                    self.assertRaisesRegex(ValueError, 'required original'):
                verify_suite(folder)

    def test_joint_manifest_cannot_replace_the_complete_accepted_input_closure(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            keys = [row['key'] for row in specs()]
            producers = {name: '0'*64 for name in NEW_PRODUCERS}
            design = dict(cases=keys, policy=POLICY, producers=producers, base_files={}, proposal_files={},
                base=str(folder/'base'), proposal=str(folder/'raw'), noise_study=str(folder/'noise'),
                clean_context_run=str(folder/'clean'))
            atomic_json(folder/'suite-design.json', design)
            atomic_json(folder/'all-fits-frozen.json', dict(status='complete', cases={key: {} for key in keys},
                policy=POLICY, producers=producers, all_candidates_fixed_before_any_oracle_scoring=True,
                suite_design_sha256=sha(folder/'suite-design.json')))
            with patch('probes.run_segment_regression._frozen_suite',
                    return_value=(dict(producers={}), {}, {'mandatory-original': '0'*64})), \
                    patch('probes.run_segment_regression.load_noise_study', return_value=({}, {})), \
                    patch('probes.run_segment_regression.load_clean_context', return_value=({}, {})), \
                    self.assertRaisesRegex(ValueError, 'archive or corpus closure'):
                verify_suite(folder)

    def test_required_new_dependencies_and_fixed_protocol_are_bound(self):
        for name in ('probes/segment_trial_protocol.md', 'probes/segment_source_packets.py',
                'probes/fit_segment_packets.py', 'probes/segment_screen_gls.py', 'probes/joint_screen_gls.py',
                'probes/validate_screen_noise.py', 'eval/test_screen_noise_validation.py',
                'probes/audit_segment_regression.py', 'eval/test_segment_regression_audit.py'):
            self.assertIn(name, NEW_PRODUCERS)
        self.assertEqual(SOLVE_SETTINGS, dict(max_iterations=2000, maximum_polish_sweeps=100, gap_tolerance=1e-7))
        self.assertFalse(POLICY['validation_based_model_selection'])

    def test_accepted_clean_context_binds_same_v16_canonical_and_all_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            bucket, base, cases, bucket_result, references = clean_context_fixture(Path(temporary))
            with patch('probes.run_segment_regression.verify_bucket_suite', return_value=bucket_result), \
                    patch('probes.run_segment_regression.verify_reference', return_value=references):
                fits, bindings = load_clean_context(bucket, base, dict(corpus_sha256='corpus'), cases)
            self.assertEqual(set(fits), set(cases))
            self.assertIn(str(bucket/'review/audit-inputs-frozen.json'), bindings)
            for group in ('exports', 'previews'):
                for name in ('original', 'result', 'comparison'):
                    self.assertIn(str(bucket/'review/tiny-grain'/(group+'-'+name+'.mp4')), bindings)

    def test_clean_context_canonical_change_rejected_despite_updated_local_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            bucket, base, cases, bucket_result, references = clean_context_fixture(Path(temporary))
            path, report = references[0]['tiny-grain']
            artifact = report['canonical_files']['a']
            canonical = path.parent/artifact['path']
            with np.load(canonical) as arrays:
                values = {name: arrays[name] for name in arrays.files}
            values['premultiplied'][0, 1, 0] += 1
            np.savez_compressed(canonical, **values)
            artifact['sha256'] = sha(canonical)
            with patch('probes.run_segment_regression.verify_bucket_suite', return_value=bucket_result), \
                    patch('probes.run_segment_regression.verify_reference', return_value=references), \
                    self.assertRaisesRegex(ValueError, 'changed V16 canonical'):
                load_clean_context(bucket, base, dict(corpus_sha256='corpus'), cases)

    def test_clean_context_wrong_base_is_rejected_before_review_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            bucket, base, cases, bucket_result, references = clean_context_fixture(Path(temporary))
            with patch('probes.run_segment_regression.verify_bucket_suite', return_value=bucket_result), \
                    patch('probes.run_segment_regression.verify_reference', side_effect=AssertionError), \
                    self.assertRaisesRegex(ValueError, 'same V16 base'):
                load_clean_context(bucket, base/'different', dict(corpus_sha256='corpus'), cases)

    def test_conflicting_same_path_bindings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            merge_bindings({'relative': 'a'}, {'relative': 'b'})


if __name__ == '__main__':
    unittest.main()
