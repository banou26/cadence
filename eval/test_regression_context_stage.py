"""Optional context-filter archive, original-source replay and pre-oracle guards."""
from copy import deepcopy
import hashlib
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from eval.test_regression_profile_stage import candidate_inputs, make_archive
from probes import audit_regression as audit
from probes import regression_context_stage as stage
from probes import regression_profile_stage as profile
from probes import run_regression as runner
from probes.source_context_diagnostic import analyze_source_contexts
from probes.v15_scene_pipeline import observation_hash


def make_study(root, directory, fit):
    """Archive tiny source-only controls using the diagnostic's actual schema."""
    root = Path(root)/'study'
    root.mkdir()
    source = root/'raw-inputs'
    source.mkdir()
    cases = {}
    for key in sorted(stage.GRAIN_CASES):
        folder = root/key
        folder.mkdir()
        input_bindings, arrays, decisions = {}, {}, {}
        for identity in ('a', 'b'):
            names = fit['profile_recovery']['inputs'][identity]
            roles = dict(selected='profile-result-'+identity, raw_current='current-'+identity,
                raw_current_diagnostics='current-diagnostics-'+identity, incoming=names['current'],
                incoming_diagnostics=names['current_diagnostics'], independent=names['independent'])
            bound = {}
            for role, name in roles.items():
                item = fit['files'][name]
                target = source/(identity+'-'+role+'.npz')
                shutil.copyfile(directory/item['path'], target)
                bound[role] = dict(path=str(target), sha256=runner.sha(target))
            selected = profile._arrays(bound['selected']['path'])['selected']
            incoming = profile._arrays(bound['raw_current']['path'])
            independent = profile._arrays(bound['independent']['path'])
            y, x = np.nonzero(selected)
            n = len(x)
            background = np.zeros((n, 49, 3), np.float64)
            image = background.copy()
            visible = np.zeros((n, 49), bool)
            visible[:, :12] = True
            for point in range(n):
                colors = np.array([100.]+[140.]*3+[180.]*8)
                background[point, :12] = (100. if point == 1 else colors[:, None])
                image[point, :12] = (80. if point == 2 else
                    48.+.4*background[point, :12])
            sequences = dict(canonical_xy=np.column_stack((x, y)), drawing_id=np.asarray(identity),
                source_ids=np.arange(49, dtype=np.int64), precision=np.eye(3),
                background=background, original=image, corrected=image,
                visible=visible, conditioning_available=np.zeros_like(visible),
                archived_count=incoming['observation_count'][selected],
                archived_profile_alpha=independent['alpha'][selected],
                archived_profile_premultiplied=independent['premultiplied'][selected])
            item = runner.put_arrays(folder, identity+'-source-sequences', sequences)
            arrays[item['path']] = item['sha256']
            result = analyze_source_contexts(background, image, visible, np.eye(3))
            flags = {name: np.asarray([point[name] for point in result['points']], bool)
                for name in ('all_contexts_informative', 'all_contexts_prefer_profile')}
            decisions[identity] = runner.put_arrays(folder, identity+'-context-decisions',
                dict(canonical_xy=np.column_stack((x, y)), **flags))
            input_bindings[identity] = dict(files=bound, selected_mask=dict(dtype=str(selected.dtype),
                shape=list(selected.shape), sha256=hashlib.sha256(selected.tobytes()).hexdigest()))
        report = dict(status='complete', case=key, scene_id=key[:-6], condition='grain',
            source_hashes=fit['source_hashes'], local_shape=fit['local_shape'], screen_shape=fit['screen_shape'],
            query_truth_access=False, candidate_arrays_changed=False, input_bindings=input_bindings,
            source_arrays=arrays, decisions=decisions)
        path = folder/'report.json'
        runner.atomic_json(path, report)
        cases[key] = dict(path=str(path.relative_to(root)), sha256=runner.sha(path))
    repo = Path(__file__).resolve().parents[1]
    producers = [repo/'probes/source_context_diagnostic.py', repo/'probes/diagnose_profile_contexts.py',
        repo/'work/decomposition-v15/source-preservation-audit/audit.py']
    runner.atomic_json(root/'report.json', dict(status='complete', cases=cases,
        query_truth_access=False, candidate_arrays_changed=False, original_source_hashes_verified=294,
        bound_files={str(path): runner.sha(path) for path in producers}))
    return stage.study_design(root)


class RegressionContextStageTests(unittest.TestCase):
    def prepared(self, root, clean=False):
        spec, cache = make_archive(root, clean=clean, real_core=True)
        directory, fit = candidate_inputs(root, spec, cache)
        fit['files'], fit['profile_recovery'] = profile.archive_profile_stage(directory, fit['files'], cache, spec=spec)
        design = make_study(root, directory, fit)
        return directory, fit, design

    def archive(self, directory, fit, design):
        fit['files'], fit['profile_context'], fit['imported_files'] = stage.archive_context_stage(
            directory, fit, design, source_factory=lambda: iter(()))

    def source_check(self):
        return patch.object(stage, 'verify_sequence_sources', return_value=dict(original_sources_verified=49,
            selected_original_and_conditioned_sequences_byte_exact=True))

    def test_filter_restores_rejected_coefficients_and_state_exactly(self):
        with tempfile.TemporaryDirectory() as root, self.source_check():
            directory, fit, design = self.prepared(root)
            prior = deepcopy(fit['imported_files'])
            self.archive(directory, fit, design)
            replay = stage.replay_context_stage(directory, fit, source_factory=lambda: iter(()))
            self.assertTrue(replay['performed_before_oracle_scoring'])
            for identity in ('a', 'b'):
                self.assertEqual(replay['drawings'][identity]['raw_selected'], 3)
                self.assertEqual(replay['drawings'][identity]['retained'], 1)
                current = stage._load(directory, fit['files'], 'current-'+identity)
                raw = stage._load(directory, fit['files'], 'context-raw-current-'+identity)
                incoming = stage._load(directory, fit['files'], 'profile-input-current-'+identity)
                diagnostic = stage._load(directory, fit['files'], 'current-diagnostics-'+identity)
                rejected = diagnostic['profile_context__rejected']
                kept = diagnostic['profile_context__retained']
                for field in ('alpha', 'premultiplied'):
                    self.assertTrue(profile._equal(current[field][rejected], incoming[field][rejected]))
                    self.assertTrue(profile._equal(current[field][kept], raw[field][kept]))
                for field in profile.FIELDS[2:]:
                    self.assertTrue(profile._equal(current[field], incoming[field]))
                self.assertEqual(int(diagnostic['state'][1, 1]), 3)
            runner.check_files(prior)

    def test_clean_and_disabled_are_identity_without_original_replay(self):
        with tempfile.TemporaryDirectory() as root:
            directory, fit, design = self.prepared(root, clean=True)
            self.assertIsNone(stage.replay_context_stage(directory, fit, source_factory=None))
            self.archive(directory, fit, design)
            replay = stage.replay_context_stage(directory, fit, source_factory=None)
            self.assertEqual(replay['original_sources_verified'], 0)
            for identity in ('a', 'b'):
                stage._same_arrays(stage._load(directory, fit['files'], 'current-'+identity),
                    stage._load(directory, fit['files'], 'profile-input-current-'+identity), 'clean pixels differ')

    def test_replay_rejects_output_tamper_with_updated_local_hash(self):
        with tempfile.TemporaryDirectory() as root, self.source_check():
            directory, fit, design = self.prepared(root)
            self.archive(directory, fit, design)
            arrays = dict(stage._load(directory, fit['files'], 'current-a'))
            arrays['alpha'] = arrays['alpha'].copy()
            arrays['alpha'][0, 0] = .3
            fit['files']['current-a'] = runner.put_arrays(directory, 'current-a', arrays)
            with self.assertRaisesRegex(ValueError, 'final context filter replay arrays'):
                stage.replay_context_stage(directory, fit, source_factory=lambda: iter(()))

    def test_restored_color_and_state_cannot_change_with_refreshed_local_hashes(self):
        for key, field, at in (('current-a', 'premultiplied', (0, 1, 0)),
                ('current-diagnostics-a', 'state', (0, 1))):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as root, self.source_check():
                directory, fit, design = self.prepared(root)
                self.archive(directory, fit, design)
                values = dict(stage._load(directory, fit['files'], key))
                values[field] = values[field].copy()
                values[field][at] += 1
                fit['files'][key] = runner.put_arrays(directory, key, values)
                with self.assertRaisesRegex(ValueError, 'final context filter replay arrays'):
                    stage.replay_context_stage(directory, fit, source_factory=lambda: iter(()))

    def test_missing_provenance_study_or_policy_is_rejected(self):
        with tempfile.TemporaryDirectory() as root, self.source_check():
            directory, fit, design = self.prepared(root)
            self.archive(directory, fit, design)
            metadata = fit['profile_context']
            paths = [metadata['case_report']['path'], metadata['mapping_helper']['path'],
                metadata['input_bindings']['a']['files']['raw_current']['path']]
            for path in paths:
                changed = deepcopy(fit)
                del changed['imported_files'][path]
                with self.subTest(path=path), self.assertRaises(ValueError):
                    stage.verify_context_bindings(directory, changed)
            changed = deepcopy(design)
            changed['policy']['predicate'] = 'any fold'
            with self.assertRaises(ValueError):
                stage.verify_context_bindings(directory, fit, design=changed)
            changed = deepcopy(fit)
            changed['profile_context']['zero_noise_confirmed'] = True
            with self.assertRaises(ValueError):
                stage.verify_context_bindings(directory, changed)

    def test_changed_decision_archive_cannot_replace_replayed_context_predicate(self):
        with tempfile.TemporaryDirectory() as root, self.source_check():
            directory, fit, design = self.prepared(root)
            self.archive(directory, fit, design)
            # The archive hash binding catches this before decisions can be used.
            item = fit['files']['context-decisions-a']
            values = dict(profile._arrays(directory/item['path']))
            values['all_contexts_prefer_profile'] = np.ones(3, bool)
            fit['files']['context-decisions-a'] = runner.put_arrays(directory, 'context-decisions-a', values)
            with self.assertRaisesRegex(ValueError, 'evidence differs'):
                stage.replay_context_stage(directory, fit, source_factory=lambda: iter(()))

    def test_context_filter_requires_profile_and_does_not_change_upstream_identity(self):
        self.assertFalse(stage.PRODUCERS.intersection(runner.UPSTREAM_PRODUCERS))
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(out=Path(root)/'out', cache=Path(root)/'cache', baseline=Path(root)/'baseline',
                profile_recovery=False, profile_context_study=Path(root)/'study')
            with self.assertRaisesRegex(ValueError, 'requires --profile-recovery'):
                runner.run(args)
            self.assertFalse(args.out.exists())

    def test_auditor_context_replay_failure_precedes_truth(self):
        class NoTruthCase:
            source_ids, source_fps, local_shape = range(49), 24, (2, 3)
            def drawing_id_at_source(self, sid):
                return 'a' if sid % 2 == 0 else 'b'
            def source_local_to_screen(self, sid):
                return np.eye(3)
            @property
            def truth(self):
                raise AssertionError('truth accessed before context replay')
        case = NoTruthCase()
        fit = dict(fixture_kwargs={}, condition='grain', profile_context={},
            source_hashes={str(i): str(i) for i in range(49)})
        contexts = {}
        for identity in ('a', 'b'):
            ids = [i for i in range(49) if case.drawing_id_at_source(i) == identity]
            contexts[identity] = SimpleNamespace(drawing_id=identity, source_ids=ids,
                source_fingerprints=[str(i) for i in ids], zero_noise_confirmed=False)
        drawings = {s: {i: {'alpha': np.ones((2, 3))} for i in ('a', 'b')} for s in ('baseline', 'current')}
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)/'out'
            with patch('eval.regression_fixture.make_regression_case', return_value=case), \
                    patch.object(audit, 'load_arrays', return_value=(drawings, {})), \
                    patch.object(audit, 'load_context', return_value=contexts), \
                    patch.object(audit, 'replay_context_sources'), \
                    patch.object(stage, 'replay_context_stage', side_effect=ValueError('context replay failed')):
                with self.assertRaisesRegex(ValueError, 'context replay failed'):
                    audit.audit_case('test', Path(root)/'fit.json', fit, output, video=False)
            self.assertFalse(output.exists())

    def test_original_sequence_replay_checks_grain_prediction_and_all_sources(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            observed = []
            shape = (4, 6)
            predictions = np.zeros((49, *shape, 3), np.float32)
            for sid in range(49):
                predictions[sid] = sid/10
                observed.append(CompositeObservation(sid, 'a' if sid % 2 == 0 else 'b', sid/24,
                    np.full((*shape, 3), 100+sid, np.float32), np.full((*shape, 3), 50+sid, np.float32),
                    np.eye(3), np.ones(shape, bool)))
            model_path = directory/'grain-model.npz'
            np.savez(model_path, predictions=predictions, pattern_ids=np.zeros(shape, np.uint16),
                available_by_pattern=np.ones((1, 49), bool))
            report_path = directory/'grain-model-report.json'
            runner.atomic_json(report_path, dict(source_ids=list(range(49))))
            pipeline_path = directory/'fit-frozen.json'
            files = {name: dict(path=path.name, sha256=runner.sha(path)) for name, path in
                (('grain-model', model_path), ('grain-model-report', report_path))}
            runner.atomic_json(pipeline_path, dict(files=files))
            helper = Path(__file__).resolve().parents[1]/'work/decomposition-v15/source-preservation-audit/audit.py'
            fit = dict(profile_recovery=dict(pipeline_path=str(pipeline_path)),
                profile_context=dict(mapping_helper=dict(path=str(helper), sha256=runner.sha(helper))),
                imported_files={str(path): runner.sha(path) for path in (model_path, report_path)},
                source_hashes={str(obs.source_id): observation_hash(obs) for obs in observed}, screen_shape=list(shape))
            sequences = {}
            for identity in ('a', 'b'):
                value = dict(canonical_xy=np.array([[0, 0]], np.int64),
                    background=np.zeros((1, 49, 3)), original=np.zeros((1, 49, 3)), corrected=np.zeros((1, 49, 3)),
                    visible=np.zeros((1, 49), bool), conditioning_available=np.zeros((1, 49), bool))
                for obs in observed:
                    if obs.drawing_id != identity:
                        continue
                    sid = obs.source_id
                    value['background'][0, sid] = obs.background[0, 0]
                    value['original'][0, sid] = obs.image[0, 0]
                    value['corrected'][0, sid] = obs.image[0, 0].astype(float)-predictions[sid, 0, 0].astype(float)
                    value['visible'][0, sid] = value['conditioning_available'][0, sid] = True
                sequences[identity] = value
            self.assertEqual(stage.verify_sequence_sources(fit, sequences, lambda: iter(observed))['original_sources_verified'], 49)
            for field in ('background', 'original', 'corrected', 'visible', 'conditioning_available'):
                changed = deepcopy(sequences)
                if changed['a'][field].dtype == bool:
                    changed['a'][field][0, 0] = False
                else:
                    changed['a'][field][0, 0, 0] += 1
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'actual original sources'):
                    stage.verify_sequence_sources(fit, changed, lambda: iter(observed))
            with self.assertRaisesRegex(ValueError, 'all49'):
                stage.verify_sequence_sources(fit, sequences, lambda: iter(observed[:-1]))


if __name__ == '__main__':
    unittest.main()
