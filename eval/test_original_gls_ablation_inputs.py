"""Tiny archive-only controls; no accepted loader, source images or targets."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from probes import original_gls_ablation_inputs as loader
from probes.regression_profile_stage import read, sha
from probes.run_regression import specs


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False))


def arrays():
    return dict(premultiplied=np.full((2, 3, 3), 60, np.float32),
        alpha=np.full((2, 3), .5, np.float32), supported=np.ones((2, 3), bool),
        observation_count=np.full((2, 3), 5, np.int64),
        information_ratio=np.full((2, 3), .2, np.float64))


def archive(root):
    result = dict(cases={}, bindings={}, producers={}, references={'v26': {}},
        corpus_sha256='0'*64)
    roster = {str(i): ('a' if i < 25 else 'b') for i in range(49)}
    sources = {str(i): hashlib.sha256(str(i).encode()).hexdigest() for i in range(49)}
    for spec in specs(screen_shape=(4, 6)):
        key = spec['key']
        directory = Path(root)/key
        pipeline = directory/'imported-old'/'pipeline'
        pipeline.mkdir(parents=True)
        files = {}
        for art in ('a', 'b'):
            path = pipeline/('original-'+art+'.npz')
            np.savez(path, **arrays())
            files['original-'+art] = dict(path=path.name, sha256=sha(path))
            path = pipeline/('original-report-'+art+'.json')
            report = dict(drawing_id=art, source_ids=[i for i in range(49) if roster[str(i)] == art],
                shape=[2, 3], solver=dict(converged=True),
                covariance_metric=dict(precision=np.eye(3).tolist()),
                supported_pixels=6, never_observed_pixels=0, locally_ambiguous_pixels=0)
            write_json(path, report)
            files['original-report-'+art] = dict(path=path.name, sha256=sha(path))
            # Identical bytes can legitimately occur in clean stages. The role
            # and provenance, not inequality to conditioned bytes, distinguish them.
            other = pipeline/('conditioned-independent-'+art+'.npz')
            other.write_bytes((pipeline/('original-'+art+'.npz')).read_bytes())
            files['conditioned-independent-'+art] = dict(path=other.name, sha256=sha(other))
        pipeline_path = pipeline/'fit-frozen.json'
        write_json(pipeline_path, dict(status='scene_prefix_frozen_before_any_target_scoring',
            scene_id=key, source_hashes=sources, source_ids=list(range(49)), drawing_ids=['a', 'b'],
            local_shape=[2, 3], screen_shape=[4, 6], fixture_or_noise_truth_access=False,
            config={'fixed': True}, files=files))
        imported = {str(p): sha(p) for p in pipeline.iterdir()}
        cache_path = directory/'cache.json'
        write_json(cache_path, dict(status='complete', scene_id=spec['scene_id'], condition=spec['condition'],
            source_hashes=sources, local_shape=[2, 3], screen_shape=[4, 6],
            outside_known={'a': True, 'b': False}, imported_files=imported,
            pipeline_settings={'fixed': True}))
        fit_path = directory/'fit-frozen.json'
        fit = dict(spec, source_hashes=sources, local_shape=[2, 3], screen_shape=[4, 6],
            outside_known={'a': True, 'b': False}, upstream_cache={'current': str(cache_path)})
        write_json(fit_path, fit)
        result['cases'][key] = (None, {'source_roster': dict(roster)}, None, None, None, None, fit_path, fit)
        result['references']['v26'][key] = ('bound-v26-reference', {})
        result['bindings'].update(imported)
        result['bindings'].update({str(cache_path): sha(cache_path), str(fit_path): sha(fit_path)})
    return result


def paths(inputs, key='coast-clean'):
    fit_path = inputs['cases'][key][6]
    cache_path = Path(inputs['cases'][key][7]['upstream_cache']['current'])
    pipeline = fit_path.parent/'imported-old'/'pipeline'
    return fit_path, cache_path, pipeline


def refresh(inputs, key='coast-clean'):
    """Rebind a deliberately changed synthetic graph, not any real archive."""
    fit_path, cache_path, pipeline = paths(inputs, key)
    meta = read(pipeline/'fit-frozen.json')
    for item in meta['files'].values():
        target = pipeline/item['path']
        if target.is_file():
            item['sha256'] = sha(target)
    write_json(pipeline/'fit-frozen.json', meta)
    cache = read(cache_path)
    cache['imported_files'] = {str(p): sha(p) for p in pipeline.iterdir() if p.is_file()}
    write_json(cache_path, cache)
    write_json(fit_path, inputs['cases'][key][7])
    inputs['bindings'].update(cache['imported_files'])
    inputs['bindings'].update({str(cache_path): sha(cache_path), str(fit_path): sha(fit_path)})


class OriginalGLSAblationInputTests(unittest.TestCase):
    def test_all12_original_stage_immutable_and_inputs_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            inputs = archive(root)
            before = deepcopy(inputs)
            result = loader.extract_original_gls_inputs(inputs)
            self.assertEqual(inputs, before)
            self.assertEqual(set(result['original_gls_cases']), set(inputs['cases']))
            self.assertIs(result['cases'], inputs['cases'])
            self.assertTrue(loader.NEW_PRODUCERS <= set(result['producers']))
            for key, case in result['original_gls_cases'].items():
                self.assertEqual(case['key'], key)
                self.assertEqual(case['stage'], 'original_gls')
                self.assertEqual(case['source_ids'], tuple(range(49)))
                self.assertEqual(case['local_shape'], (2, 3))
                self.assertEqual(case['screen_shape'], (4, 6))
                self.assertIs(case['outside_known']['a'], True)
                self.assertIs(case['outside_known']['b'], False)
                self.assertEqual(case['reports']['a']['source_ids'], tuple(range(25)))
                self.assertTrue(set(case['bindings']) <= set(result['bindings']))
                with self.assertRaises(TypeError):
                    case['reports']['a']['solver']['converged'] = False
                with self.assertRaises(TypeError):
                    case['drawings']['a']['alpha'] = np.zeros((2, 3))
                for art in ('a', 'b'):
                    for field, value in case['drawings'][art].items():
                        np.testing.assert_array_equal(value, arrays()[field])
                        with self.assertRaises(ValueError):
                            value.setflags(write=True)
            with self.assertRaises(TypeError):
                result['original_gls_cases']['other'] = {}

    def test_wrapper_calls_accepted_loader_once(self):
        with patch('probes.accepted_identity_inputs.load_trial_inputs', return_value={'sentinel': True}) as accepted:
            with patch.object(loader, 'extract_original_gls_inputs', return_value='result') as extract:
                self.assertEqual(loader.load_inputs(), 'result')
        accepted.assert_called_once_with()
        extract.assert_called_once_with({'sentinel': True})

    def test_complete_all12_and_v26_required(self):
        for which in ('case', 'reference', 'v26'):
            with self.subTest(which=which), tempfile.TemporaryDirectory() as root:
                inputs = archive(root)
                if which == 'case':
                    del inputs['cases']['coast-clean']
                elif which == 'reference':
                    del inputs['references']['v26']['coast-clean']
                else:
                    del inputs['references']['v26']
                with self.assertRaises(ValueError):
                    loader.extract_original_gls_inputs(inputs)

    def test_missing_original_not_replaced_by_conditioned(self):
        with tempfile.TemporaryDirectory() as root:
            inputs = archive(root)
            _, _, pipeline = paths(inputs)
            meta = read(pipeline/'fit-frozen.json')
            del meta['files']['original-a']
            write_json(pipeline/'fit-frozen.json', meta)
            refresh(inputs)
            with self.assertRaisesRegex(ValueError, 'missing original GLS'):
                loader.extract_original_gls_inputs(inputs)

    def test_conditioned_and_profile_input_substitutions_rejected(self):
        for role in ('conditioned-independent-a', 'profile-input-independent-a'):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as root:
                inputs = archive(root)
                _, _, pipeline = paths(inputs)
                (pipeline/(role+'.npz')).write_bytes((pipeline/'original-a.npz').read_bytes())
                meta = read(pipeline/'fit-frozen.json')
                meta['files']['original-a']['path'] = role+'.npz'
                write_json(pipeline/'fit-frozen.json', meta)
                refresh(inputs)
                with self.assertRaisesRegex(ValueError, 'role/path'):
                    loader.extract_original_gls_inputs(inputs)

    def test_cache_and_accepted_binding_omissions_rejected(self):
        for source in ('cache', 'accepted', 'manifest'):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as root:
                inputs = archive(root)
                _, cache_path, pipeline = paths(inputs)
                target = str(pipeline/'original-report-a.json')
                if source == 'cache':
                    cache = read(cache_path)
                    del cache['imported_files'][target]
                    write_json(cache_path, cache)
                    inputs['bindings'][str(cache_path)] = sha(cache_path)
                elif source == 'accepted':
                    del inputs['bindings'][target]
                else:
                    meta = read(pipeline/'fit-frozen.json')
                    meta['files']['original-report-a']['sha256'] = 'f'*64
                    write_json(pipeline/'fit-frozen.json', meta)
                    cache = read(cache_path)
                    cache['imported_files'][str(pipeline/'fit-frozen.json')] = sha(pipeline/'fit-frozen.json')
                    write_json(cache_path, cache)
                    inputs['bindings'][str(cache_path)] = sha(cache_path)
                    inputs['bindings'][str(pipeline/'fit-frozen.json')] = sha(pipeline/'fit-frozen.json')
                with self.assertRaises(ValueError):
                    loader.extract_original_gls_inputs(inputs)

    def test_original_filename_symlink_to_conditioned_stage_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            inputs = archive(root)
            _, cache_path, pipeline = paths(inputs)
            original = pipeline/'original-a.npz'
            conditioned = pipeline/'conditioned-independent-a.npz'
            original.unlink()
            original.symlink_to(conditioned.name)
            # Both resolved destinations are authenticated; the original role
            # must still not resolve to the later conditioned-stage filename.
            cache = read(cache_path)
            cache['imported_files'][str(conditioned)] = sha(conditioned)
            write_json(cache_path, cache)
            inputs['bindings'][str(cache_path)] = sha(cache_path)
            with self.assertRaisesRegex(ValueError, 'role/path'):
                loader.extract_original_gls_inputs(inputs)

    def test_bytes_mutation_without_rebinding_rejected(self):
        for filename in ('original-a.npz', 'original-report-a.json', 'fit-frozen.json'):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as root:
                inputs = archive(root)
                _, _, pipeline = paths(inputs)
                path = pipeline/filename
                path.write_bytes(path.read_bytes()+b' ')
                with self.assertRaises(ValueError):
                    loader.extract_original_gls_inputs(inputs)

    def test_report_identity_roster_shape_stage_and_counts_rejected(self):
        changes = ({'drawing_id': 'b'}, {'source_ids': list(range(24))}, {'shape': [3, 2]},
            {'solver': {'converged': False}}, {'supported_pixels': 5},
            {'never_observed_pixels': 1}, {'locally_ambiguous_pixels': 1},
            {'original_data_solver': {'converged': True}})
        for changed in changes:
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as root:
                inputs = archive(root)
                _, _, pipeline = paths(inputs)
                path = pipeline/'original-report-a.json'
                write_json(path, dict(read(path), **changed))
                refresh(inputs)
                with self.assertRaises(ValueError):
                    loader.extract_original_gls_inputs(inputs)

    def test_array_shape_fields_dtype_physical_and_metadata_rejected(self):
        def changed_values(kind):
            value = arrays()
            if kind == 'shape':
                value = {name: a[:, :2] for name, a in value.items()}
            elif kind == 'missing':
                del value['alpha']
            elif kind == 'extra':
                value['conditioned'] = np.ones((2, 3))
            elif kind == 'dtype':
                value['alpha'] = value['alpha'].astype(np.float64)
            elif kind == 'physical':
                value['premultiplied'][0, 0] = 200
            elif kind == 'nan':
                value['alpha'][0, 0] = np.nan
            elif kind == 'support':
                value['supported'] = value['supported'].astype(np.uint8)
            elif kind == 'count':
                value['observation_count'][0, 0] = 0
            else:
                value['information_ratio'][0, 0] = -1
            return value
        for kind in ('shape', 'missing', 'extra', 'dtype', 'physical', 'nan', 'support', 'count', 'information'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as root:
                inputs = archive(root)
                _, _, pipeline = paths(inputs)
                np.savez(pipeline/'original-a.npz', **changed_values(kind))
                refresh(inputs)
                with self.assertRaises(ValueError):
                    loader.extract_original_gls_inputs(inputs)

    def test_source_shape_exterior_case_mismatch_rejected(self):
        changes = ({'local_shape': [3, 2]}, {'screen_shape': [6, 4]},
            {'outside_known': {'a': False, 'b': False}}, {'key': 'other'},
            {'source_hashes': {str(i): '1'*64 for i in range(49)}})
        for changed in changes:
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as root:
                inputs = archive(root)
                inputs['cases']['coast-clean'][7].update(changed)
                refresh(inputs)
                with self.assertRaises(ValueError):
                    loader.extract_original_gls_inputs(inputs)

    def test_late_original_mutation_detected_at_final_rehash(self):
        with tempfile.TemporaryDirectory() as root:
            inputs = archive(root)
            real = loader._arrays
            mutated = False

            def read_then_mutate(path):
                nonlocal mutated
                result = real(path)
                if not mutated:
                    path = Path(path)
                    path.write_bytes(path.read_bytes()+b'late mutation')
                    mutated = True
                return result

            with patch.object(loader, '_arrays', side_effect=read_then_mutate):
                with self.assertRaises(ValueError):
                    loader.extract_original_gls_inputs(inputs)

    def test_inherited_producer_conflict_refused(self):
        with tempfile.TemporaryDirectory() as root:
            inputs = archive(root)
            inputs['producers']['probes/regression_profile_stage.py'] = 'f'*64
            with self.assertRaises(ValueError):
                loader.extract_original_gls_inputs(inputs)


if __name__ == '__main__':
    unittest.main()
