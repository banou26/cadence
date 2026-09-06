"""Source-only archive/replay controls; no fixture or target construction."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes import regression_profile_stage as stage
from probes import run_regression as runner
from probes import audit_regression as audit


def fake_recovery(current, independent, complexity, diagnostics, current_state, *, precision,
                  zero_noise_confirmed=False, zero_noise_provenance=None):
    selected = (current.alpha == 1) & (current_state == 1)
    alpha, pixels, state = current.alpha.copy(), current.premultiplied.copy(), current_state.copy()
    alpha[selected] = independent.alpha[selected]
    pixels[selected] = independent.premultiplied[selected]
    state[selected] = 4
    return SimpleNamespace(drawing=replace(current, alpha=alpha, premultiplied=pixels), state=state,
        diagnostics=dict(selected=selected, state=state),
        report=dict(changed_pixels=int(selected.sum()), precision=np.asarray(precision).tolist()))


def make_archive(root, *, imported=False, clean=False, real_core=False):
    """Small complete source-bound cache using the actual native metadata schema."""
    root = Path(root)
    cache = root/'cache'
    pipeline = (root/'old-v15/cases/platform-grain/pipeline') if imported else cache/'pipeline'
    pipeline.mkdir(parents=True)
    cache.mkdir(exist_ok=True)
    scene, condition = ('platform', 'clean' if clean else 'grain')
    spec = dict(key=scene+'-'+condition, scene_id=scene, condition=condition, role='regression',
        fixture_kwargs=dict(scene_id=scene, noise_sigma=0. if clean else 1.7, screen_shape=[4, 6]))
    sources = {str(i): 'bound-source-'+str(i) for i in range(49)}
    source_arrays = dict(premultiplied=np.full((2, 3, 3), 80, np.float32),
        alpha=np.ones((2, 3), np.float32), supported=np.ones((2, 3), bool),
        observation_count=np.full((2, 3), 12, np.int32), information_ratio=np.full((2, 3), .2, np.float32))
    source_arrays['supported'][1, 2] = False
    source_arrays['alpha'][0, 2] = 0
    source_arrays['premultiplied'][0, 2] = 0
    state = np.ones((2, 3), np.int8)
    state[0, 2], state[1, 2], state[1, 1] = 0, -1, 3
    if clean:
        state[state == 1] = 2
    cfiles, pfiles, outside = {}, {}, dict(a=True, b=True)
    for identity in ('a', 'b'):
        cfiles['drawing-'+identity] = runner.put_arrays(cache, 'drawing-'+identity, source_arrays)
        cfiles['diagnostics-'+identity] = runner.put_arrays(cache, 'diagnostics-'+identity, dict(state=state, history=np.arange(6).reshape(2, 3)))
        independent = deepcopy(source_arrays)
        independent['alpha'][state == 1] = .6
        independent['premultiplied'][state == 1] = 48
        old_state = state.copy()
        old_state[old_state == 3] = 2
        complexity_diagnostics = dict(state=old_state)
        if real_core and not clean:
            complexity_diagnostics.update(penalized_endpoint_sse=np.full((2, 3, 2), 10.),
                penalized_continuous_sse=np.ones((2, 3)), continuous_sse=np.ones((2, 3)),
                noise_energy_sum=np.full((2, 3), 4.), arithmetic_allowance=np.full((2, 3), 1e-9),
                horizontal_weight=np.zeros((2, 2)), vertical_weight=np.zeros((1, 3)))
        for name, values in (('conditioned-independent-', independent), ('complexity-', source_arrays),
                ('complexity-diagnostics-', complexity_diagnostics)):
            pfiles[name+identity] = runner.put_arrays(pipeline, name+identity, values)
        report_path = pipeline/('original-report-'+identity+'.json')
        runner.atomic_json(report_path, dict(drawing_id=identity, covariance_metric=dict(precision=np.eye(3).tolist())))
        pfiles['original-report-'+identity] = dict(path=report_path.name, sha256=runner.sha(report_path))
    calibration_path = cache/'calibration.json'
    runner.atomic_json(calibration_path, dict(reliable=True,
        status='measured_zero_centered_variance' if clean else 'calibrated',
        pooled_sigma=0. if clean else 1.7, bgr_covariance=(np.zeros((3, 3)) if clean else np.eye(3)).tolist()))
    cfiles['calibration'] = dict(path=calibration_path.name, sha256=runner.sha(calibration_path))
    pipeline_path = pipeline/'fit-frozen.json'
    runner.atomic_json(pipeline_path, dict(status='scene_prefix_frozen_before_any_target_scoring',
        scene_id=spec['key'], source_hashes=sources, source_ids=list(range(49)), drawing_ids=['a', 'b'],
        local_shape=[2, 3], screen_shape=[4, 6], fixture_or_noise_truth_access=False,
        config=runner.PIPELINE_SETTINGS, files=pfiles))
    imported_files = {str(p.resolve()): runner.sha(p) for p in pipeline.iterdir()}
    cache_path = cache/'fit-frozen.json'
    runner.atomic_json(cache_path, dict(status='complete', fingerprint='test', files=cfiles,
        imported_files=imported_files, scene_id=scene, condition=condition, source_hashes=sources,
        local_shape=[2, 3], screen_shape=[4, 6], outside_known=outside,
        pipeline_settings=runner.PIPELINE_SETTINGS, null_settings=runner.NULL_SETTINGS,
        upstream_producers={}, origin='verified_same_scene_v15_cache' if imported else 'fresh_source_fit'))
    return spec, cache_path


def candidate_inputs(root, spec, cache_path):
    directory = Path(root)/'case'
    directory.mkdir()
    cache, bound = runner.checked_cache(cache_path)
    files = {}
    for prefix in ('baseline', 'current'):
        for identity in ('a', 'b'):
            for label, source in ((prefix+'-', 'drawing-'), (prefix+'-diagnostics-', 'diagnostics-')):
                name = label+identity
                files[name] = runner.put_file(cache_path.parent/cache['files'][source+identity]['path'], directory, name+'.npz')
    fit = dict(spec, files=files, imported_files=bound, source_hashes=cache['source_hashes'],
        outside_known=cache['outside_known'], local_shape=[2, 3], screen_shape=[4, 6],
        upstream_cache=dict(current=str(cache_path.resolve())))
    return directory, fit


class RegressionProfileStageTests(unittest.TestCase):
    def core(self):
        return patch.dict(sys.modules, {'cadence.profile_recovery': SimpleNamespace(recover_continuous_profile=fake_recovery)})

    def test_fresh_and_imported_archive_replay_preserve_originals(self):
        for imported in (False, True):
            with self.subTest(imported=imported), tempfile.TemporaryDirectory() as root, self.core():
                spec, cache = make_archive(root, imported=imported)
                directory, fit = candidate_inputs(root, spec, cache)
                bound = deepcopy(fit['imported_files'])
                baseline = {k: v.copy() for k, v in fit['files'].items() if k.startswith('baseline')}
                fit['files'], fit['profile_recovery'] = stage.archive_profile_stage(directory, fit['files'], cache, spec=spec)
                runner.check_files(bound)
                self.assertTrue(stage.replay_profile_stage(directory, fit)['performed_before_oracle_scoring'])
                for name, item in baseline.items():
                    self.assertEqual(item, fit['files'][name])
                    self.assertEqual(runner.sha(directory/item['path']), item['sha256'])
                incoming = stage._arrays(directory/fit['files']['profile-input-current-a']['path'])
                current = stage._arrays(directory/fit['files']['current-a']['path'])
                for field in stage.FIELDS[2:]:
                    self.assertTrue(stage._equal(current[field], incoming[field]))
                state = stage._arrays(directory/fit['files']['current-diagnostics-a']['path'])['state']
                self.assertEqual(int(state[1, 1]), 3)
                self.assertEqual(float(current['alpha'][0, 2]), 0)
                self.assertEqual(float(current['alpha'][1, 2]), 1)

    def test_bad_sources_scene_geometry_config_and_ambiguous_pipeline_rejected(self):
        for changed in ({'source_hashes': {'0': 'other'}}, {'scene_id': 'desk-grain'},
                {'screen_shape': [5, 6]}, {'config': {}}, {'fixture_or_noise_truth_access': True}):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as root:
                spec, cache_path = make_archive(root)
                cache = runner.read(cache_path)
                pipeline_path = next(Path(p) for p in cache['imported_files'] if p.endswith('/fit-frozen.json'))
                runner.atomic_json(pipeline_path, dict(runner.read(pipeline_path), **changed))
                cache['imported_files'][str(pipeline_path)] = runner.sha(pipeline_path)
                runner.atomic_json(cache_path, cache)
                with self.assertRaises(ValueError):
                    stage.resolve_pipeline(cache_path, spec=spec)
        with tempfile.TemporaryDirectory() as root:
            spec, cache_path = make_archive(root)
            cache = runner.read(cache_path)
            cache['imported_files'][str(Path(root)/'another/pipeline/fit-frozen.json')] = 'not accepted'
            runner.atomic_json(cache_path, cache)
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                stage.resolve_pipeline(cache_path, spec=spec)

    def test_replay_rejects_output_tamper_even_with_updated_file_hash(self):
        with tempfile.TemporaryDirectory() as root, self.core():
            spec, cache = make_archive(root)
            directory, fit = candidate_inputs(root, spec, cache)
            fit['files'], fit['profile_recovery'] = stage.archive_profile_stage(directory, fit['files'], cache, spec=spec)
            arrays = dict(stage._arrays(directory/fit['files']['current-a']['path']))
            arrays['alpha'] = arrays['alpha'].copy()
            arrays['alpha'][0, 0] = .3
            fit['files']['current-a'] = runner.put_arrays(directory, 'current-a', arrays)
            with self.assertRaisesRegex(ValueError, 'replay arrays'):
                stage.replay_profile_stage(directory, fit)

    def test_origin_precision_and_report_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as root, self.core():
            spec, cache = make_archive(root)
            directory, fit = candidate_inputs(root, spec, cache)
            fit['files'], fit['profile_recovery'] = stage.archive_profile_stage(directory, fit['files'], cache, spec=spec)
            for field in ('precision', 'input_origins', 'reports'):
                changed = deepcopy(fit)
                if field == 'precision':
                    changed['profile_recovery'][field]['a'][0][0] = 2
                elif field == 'input_origins':
                    changed['profile_recovery'][field]['profile-input-current-a']['path'] = str(cache)
                else:
                    changed['profile_recovery'][field]['a']['changed_pixels'] += 1
                with self.subTest(field=field), self.assertRaises(ValueError):
                    stage.replay_profile_stage(directory, changed)

    def test_clean_and_disabled_stages_are_identity(self):
        with tempfile.TemporaryDirectory() as root, self.core():
            spec, cache = make_archive(root, clean=True)
            directory, fit = candidate_inputs(root, spec, cache)
            self.assertIsNone(stage.replay_profile_stage(directory, fit))
            fit['files'], fit['profile_recovery'] = stage.archive_profile_stage(directory, fit['files'], cache, spec=spec)
            for identity in ('a', 'b'):
                before = stage._arrays(directory/fit['files']['profile-input-current-'+identity]['path'])
                after = stage._arrays(directory/fit['files']['current-'+identity]['path'])
                self.assertTrue(all(stage._equal(before[name], after[name]) for name in stage.FIELDS))
            stage.replay_profile_stage(directory, fit)

    def test_profile_producers_do_not_invalidate_upstream_cache(self):
        self.assertFalse(stage.PRODUCERS.intersection(runner.UPSTREAM_PRODUCERS))

    def test_real_core_noisy_and_state_only_clean_archive_smoke(self):
        for clean in (True, False):
            with self.subTest(clean=clean), tempfile.TemporaryDirectory() as root:
                spec, cache = make_archive(root, clean=clean, real_core=True)
                directory, fit = candidate_inputs(root, spec, cache)
                fit['files'], fit['profile_recovery'] = stage.archive_profile_stage(directory, fit['files'], cache, spec=spec)
                self.assertTrue(stage.replay_profile_stage(directory, fit)['replayed'])
                selected = stage._arrays(directory/fit['files']['profile-result-a']['path'])['selected']
                self.assertEqual(int(selected.sum()), 0 if clean else 3)

    def test_zero_noise_claim_cannot_be_inferred_from_missing_cost_fields(self):
        with tempfile.TemporaryDirectory() as root, self.core():
            spec, cache = make_archive(root)
            directory, fit = candidate_inputs(root, spec, cache)
            fit['files'], fit['profile_recovery'] = stage.archive_profile_stage(directory, fit['files'], cache, spec=spec)
            self.assertFalse(fit['profile_recovery']['zero_noise_confirmed'])
            fit['profile_recovery']['zero_noise_confirmed'] = True
            with self.assertRaisesRegex(ValueError, 'zero-noise contract'):
                stage.replay_profile_stage(directory, fit)

    def test_auditor_replay_failure_stops_before_any_truth_access(self):
        class NoTruthCase:
            source_ids, source_fps, local_shape = range(49), 24, (2, 3)
            def drawing_id_at_source(self, source_id):
                return 'a' if source_id % 2 == 0 else 'b'
            def source_local_to_screen(self, source_id):
                return np.eye(3)
            @property
            def truth(self):
                raise AssertionError('oracle accessed before profile replay')
        case = NoTruthCase()
        fit = dict(fixture_kwargs={}, condition='grain', source_hashes={str(i): str(i) for i in range(49)})
        contexts = {}
        for identity in ('a', 'b'):
            ids = [i for i in range(49) if case.drawing_id_at_source(i) == identity]
            contexts[identity] = SimpleNamespace(drawing_id=identity, source_ids=ids,
                source_fingerprints=[str(i) for i in ids], zero_noise_confirmed=False)
        drawings = {name: {i: {'alpha': np.ones((2, 3))} for i in ('a', 'b')} for name in ('baseline', 'current')}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/'audit'
            with patch('eval.regression_fixture.make_regression_case', return_value=case), \
                    patch.object(audit, 'load_arrays', return_value=(drawings, {})), \
                    patch.object(audit, 'load_context', return_value=contexts), \
                    patch.object(audit, 'replay_context_sources'), \
                    patch.object(stage, 'replay_profile_stage', side_effect=ValueError('profile replay failed')):
                with self.assertRaisesRegex(ValueError, 'profile replay failed'):
                    audit.audit_case('test', Path(temporary)/'fit.json', fit, output, video=False)
            self.assertFalse(output.exists())

    def test_runner_default_off_does_not_enter_optional_stage(self):
        class FakeStream:
            def __init__(self, case):
                self.expected = {i: 'bound-source-'+str(i) for i in range(49)}
            def freeze(self):
                pass
            def verify(self):
                pass
            def __call__(self, identity):
                return iter(())
        class NoTruthCase:
            drawing_ids, local_shape, screen_shape = ('a', 'b'), (2, 3), (4, 6)
            @property
            def truth(self):
                raise AssertionError('source stage cannot inspect target artwork')
        with tempfile.TemporaryDirectory() as root:
            spec, cache = make_archive(root)
            evidence = SimpleNamespace(summary=lambda: {}, to_arrays=lambda: {'stub': np.array([1])})
            with patch.object(runner, 'make_regression_case', return_value=NoTruthCase()), \
                    patch.object(runner, 'source_only', side_effect=lambda value: value), \
                    patch.object(runner, 'SceneStream', FakeStream), \
                    patch.object(runner, 'ensure_fit', return_value=cache), \
                    patch('cadence.contextual_composite.fit_contextual_composite', return_value=evidence), \
                    patch.object(stage, 'archive_profile_stage', side_effect=AssertionError('default must stay off')):
                for suffix in ('first', 'second'):
                    runner.run_case(spec, Path(root)/suffix, None, None, None, None)
            fits = [runner.read(Path(root)/suffix/'cases'/spec['key']/'fit-frozen.json') for suffix in ('first', 'second')]
            self.assertNotIn('profile_recovery', fits[0])
            self.assertEqual(fits[0]['files'], fits[1]['files'])


if __name__ == '__main__':
    unittest.main()
