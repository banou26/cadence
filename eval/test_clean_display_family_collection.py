import argparse
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.contextual_buckets import fit_contextual_buckets
from cadence.inverse_drawing import CompositeObservation
from eval.test_clean_opaque_component_collection import (ImmediatePool, PROVENANCE,
    SCENES, contract, fixture)
from probes import collect_clean_display_families as collection
from probes.regression_profile_stage import sha


def tiny_case(clean=True):
    case, originals, calls, old = fixture(49, clean=clean)
    canonical = old['canonical']
    for values in canonical.values():
        values['state'] = np.zeros(case.local_shape, np.int8)
    spec = dict(key='platform-clean' if clean else 'platform-grain',
        local_shape=list(case.local_shape), screen_shape=list(case.screen_shape),
        source_hashes=old['expected_hashes'],
        source_roster={str(i): art for i, art in old['expected_roster'].items()},
        clean_confirmed=clean, clean_provenance=PROVENANCE if clean else None)
    return case, originals, calls, canonical, spec


def archived(sources, canonical, art, clean):
    return fit_contextual_buckets((CompositeObservation(**vars(value))
        for value in sources if value.drawing_id == art), canonical[art]['supported'].shape,
        candidate_mask=~canonical[art]['supported'], zero_noise_confirmed=clean,
        zero_noise_provenance=PROVENANCE if clean else None)


def input_pack(root):
    accepted, buckets = root/'accepted', root/'buckets'
    independent = root/'independent.json'
    bindings, outputs, cases, registry, preflights = {}, {}, {}, {}, {}

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        bindings[str(path)] = sha(path)
        return path

    for scene in SCENES:
        for mode in ('clean', 'grain'):
            key = scene+'-'+mode
            case, originals, calls, canonical, spec = tiny_case(mode == 'clean')
            cases[key] = (case, originals, calls)
            directory = buckets/'cases'/key
            calibration = save(directory/'calibration.json', dict(clean=mode == 'clean'))
            cache = save(directory/'cache.json', dict(files={'calibration':
                dict(path=calibration.name, sha256=sha(calibration))}))
            fit = dict(key=key, condition=mode, fixture_kwargs=dict(scene_id=scene, condition=mode),
                source_hashes=spec['source_hashes'], local_shape=spec['local_shape'],
                screen_shape=spec['screen_shape'], upstream_cache={'current': str(cache)})
            base = save(directory/'base-fit.json', fit)
            reports, files = {}, {}
            for art in ('a', 'b'):
                value = archived(originals, canonical, art, mode == 'clean')
                path = directory/('buckets-'+art+'.npz')
                np.savez_compressed(path, **value.to_arrays())
                bindings[str(path)] = sha(path)
                files[art] = dict(path=path.name, sha256=sha(path))
                reports[art] = value.summary()
                path = accepted/'review'/key/('current-'+art+'.npz')
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **canonical[art])
                bindings[str(path)] = outputs[str(path)] = sha(path)
            meta = dict(key=key, source_hashes=spec['source_hashes'], fixture_kwargs=fit['fixture_kwargs'],
                base_fit_path=str(base), base_fit_sha256=sha(base),
                independent_clean_confirmed=mode == 'clean', files=files, reports=reports)
            path = save(directory/'fit-frozen.json', meta)
            registry[key] = dict(fit_path=str(path), fit_sha256=sha(path))
            pre = dict(status='complete_source_only_replay', key=key, source_hashes=spec['source_hashes'],
                source_roster=spec['source_roster'], query_target_access=False, original_frames_per_pass=49)
            path = save(accepted/'source-preflight'/(key+'.json'), pre)
            preflights[key] = dict(path=str(path), sha256=sha(path), report=pre)
    path = save(buckets/'suite-design.json', {})
    save(buckets/'all-fits-frozen.json', dict(status='complete', cases=registry, suite_design_sha256=sha(path)))
    save(accepted/'suite-design.json', dict(cases=sorted(cases), corpus_sha256='corpus', producers={}))
    save(accepted/'all-sources-replayed.json', dict(status='complete_before_any_query', cases=preflights))
    path = save(accepted/'review/audit-inputs-frozen.json', dict(all_twelve_sources_replayed=True))
    native = save(accepted/'review/report.json', dict(status='complete', cases={k: {} for k in cases},
        corpus_sha256='corpus', audit_inputs_sha256=sha(path), verified_output_bindings=outputs,
        cases_with_regressions=[], cases_with_nonexact_additions=[]))
    independent.write_text(json.dumps(dict(status='complete', cases={k: {} for k in cases},
        review=str(accepted/'review'), quality_passed=True, all_added_support_exact=True,
        all_bound_files_unchanged=True, bindings=bindings)))
    pins = {str(native): sha(native), str(independent): sha(independent)}
    return accepted, independent, buckets, pins, cases


def load(pack):
    accepted, independent, buckets, pins, _ = pack
    with patch.object(collection, 'case_contract', side_effect=contract):
        return collection.load_inputs(accepted, independent, buckets, pins=pins)


class CleanDisplayFamilyCollectionTests(unittest.TestCase):
    def test_all49_originals_replayed_three_times_and_canonical_unchanged(self):
        case, _, calls, canonical, spec = tiny_case()
        before = {art: {k: v.tobytes() for k, v in row.items()} for art, row in canonical.items()}
        result = collection.collect_sources(case, spec, canonical)
        self.assertEqual(calls, {i: 3 for i in range(49)})
        self.assertEqual(before, {art: {k: v.tobytes() for k, v in row.items()} for art, row in canonical.items()})
        self.assertEqual(set(result), {'a', 'b'})
        self.assertTrue(all(v.report['all_expected_originals_verified'] for v in result.values()))

    def test_grain_replays_complete_sources_but_equations_disabled(self):
        case, _, calls, canonical, spec = tiny_case(False)
        result = collection.collect_sources(case, spec, canonical)
        self.assertEqual(calls, {i: 3 for i in range(49)})
        for value in result.values():
            self.assertEqual(value.report['families'], 0)
            self.assertTrue((value.to_arrays()['source_equation_ids'] == -1).all())

    def test_missing_source_or_query_facade_refused_before_original_access(self):
        for failure in ('missing', 'query', 'wrong_art'):
            case, _, calls, canonical, spec = tiny_case()
            if failure == 'missing':
                case.source_ids = case.source_ids[:-1]
            elif failure == 'query':
                case.truth = object()
            else:
                spec['source_roster']['0'] = 'b'
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                collection.collect_sources(case, spec, canonical)
            self.assertFalse(calls)

    def test_source_changed_on_any_replay_pass_refuses(self):
        for changed_pass in (1, 2, 3):
            case, originals, calls, canonical, spec = tiny_case()
            def changed(index):
                calls[index] += 1
                row = originals[index]
                if calls[index] == changed_pass:
                    return SimpleNamespace(**dict(vars(row), image=row.image+1))
                return row
            case.source_observation = changed
            with self.subTest(pass_number=changed_pass), self.assertRaises(ValueError):
                collection.collect_sources(case, spec, canonical)

    def test_canonical_mutation_during_collection_refuses(self):
        case, originals, calls, canonical, spec = tiny_case()
        def changed(index):
            calls[index] += 1
            if index == 48 and calls[index] == 3:
                canonical['a']['alpha'][0, 0] = .5
            return originals[index]
        case.source_observation = changed
        with self.assertRaisesRegex(ValueError, 'canonical arrays changed'):
            collection.collect_sources(case, spec, canonical)

    def test_exact_archive_equations_equal_and_same_count_bit_changes_refuse(self):
        case, sources, _, canonical, spec = tiny_case()
        result = collection.collect_sources(case, spec, canonical)
        arrays = dict(archived(sources, canonical, 'a', True).to_arrays())
        report = collection.compare_archive_equations(result['a'], arrays, clean_confirmed=True)
        self.assertGreater(report['compared_pixel_equations'], 0)
        for name in ('background', 'image', 'pixel_index'):
            bad = {k: v.copy() for k, v in arrays.items()}
            if name == 'pixel_index':
                bad[name][0] = 0
            else:
                bad[name].view(np.uint32).flat[0] ^= 1
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'equation sets differ'):
                collection.compare_archive_equations(result['a'], bad, clean_confirmed=True)

    def test_inconsistent_bucket_and_grain_source_equations_refuse(self):
        case, sources, _, canonical, spec = tiny_case()
        result = collection.collect_sources(case, spec, canonical)
        arrays = {k: v.copy() for k, v in archived(sources, canonical, 'a', True).to_arrays().items()}
        arrays['same_image'][0] = False
        with self.assertRaisesRegex(ValueError, 'inconsistent archive'):
            collection.compare_archive_equations(result['a'], arrays, clean_confirmed=True)
        with self.assertRaisesRegex(ValueError, 'grain must remain'):
            collection.compare_archive_equations(result['a'], arrays, clean_confirmed=False)

    def test_metadata_only_all12_with_forbidden_fixture(self):
        with tempfile.TemporaryDirectory() as temp:
            pack = input_pack(Path(temp))
            with patch('eval.regression_fixture.make_regression_case', side_effect=AssertionError('no originals')):
                inputs = load(pack)
            self.assertEqual(len(inputs['cases']), 12)
            self.assertTrue(all(not calls for _, _, calls in pack[-1].values()))
            self.assertEqual(sum(s['clean_confirmed'] for s in inputs['cases'].values()), 6)

    def test_changed_calibration_canonical_source_receipt_or_pin_fails_metadata_only(self):
        with tempfile.TemporaryDirectory() as temp:
            pack = input_pack(Path(temp))
            accepted, independent, buckets, _, _ = pack
            paths = [buckets/'cases/coast-clean/calibration.json',
                accepted/'review/coast-clean/current-a.npz',
                accepted/'source-preflight/coast-clean.json', independent]
            for path in paths:
                previous = path.read_bytes()
                path.write_bytes(previous+b' ')
                with self.subTest(path=path.name), self.assertRaises(ValueError):
                    load(pack)
                path.write_bytes(previous)

    def test_missing_source_dependency_refuses_metadata_preflight(self):
        with tempfile.TemporaryDirectory() as temp:
            pack = input_pack(Path(temp))
            path = pack[2]/'cases/coast-clean/calibration.json'
            path.rename(path.with_suffix('.preserved'))
            with self.assertRaises((ValueError, FileNotFoundError)):
                load(pack)

    def test_all12_freeze_precedes_sources_and_complete_arrays_survive_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack = input_pack(root/'input')
            inputs = load(pack)
            output = root/'out'
            def source(spec):
                frozen = json.loads((output/'suite-design.json').read_text())
                self.assertEqual(set(frozen['cases']), set(inputs['cases']))
                self.assertTrue(all(len(v['source_hashes']) == 49 for v in frozen['cases'].values()))
                return pack[-1][spec['key']][0]
            with patch.object(collection, 'load_inputs', return_value=inputs), \
                    patch.object(collection, '_source_case', side_effect=source), \
                    patch.object(collection, 'ProcessPoolExecutor', ImmediatePool):
                report = collection.run(argparse.Namespace(out=output, workers=1))
            self.assertEqual(report['status'], 'complete_source_only_census')
            self.assertEqual(len(report['cases']), 12)
            self.assertFalse(report['query_access'])
            self.assertFalse(report['renderer_invoked'])
            for key, item in report['cases'].items():
                self.assertEqual(pack[-1][key][2], {i: 3 for i in range(49)})
                self.assertEqual(len(collection.verify_case_outputs(item, inputs['cases'][key])), 7)
                for art in ('a', 'b'):
                    original = Path(inputs['cases'][key]['canonical_inputs'][art]['path'])
                    copied = output/'cases'/key/('canonical-input-'+art+'.npz')
                    self.assertEqual(copied.read_bytes(), original.read_bytes())
                    self.assertNotEqual(copied.stat().st_ino, original.stat().st_ino)
            self.assertFalse(list(output.rglob('*.mp4')))
            self.assertFalse(list(output.rglob('*.png')))

    def test_all12_completion_required_and_partial_outputs_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            keep = output/'partial.npz'; keep.write_bytes(b'partial')
            with self.assertRaises(ValueError):
                collection.finish(output, {'cases': {}}, 'unused', {}, time.monotonic())
            self.assertEqual(keep.read_bytes(), b'partial')
            self.assertFalse((output/'report.json').exists())
            with patch.object(collection, 'load_inputs', side_effect=AssertionError('must not load')):
                with self.assertRaisesRegex(ValueError, 'fresh source census'):
                    collection.run(argparse.Namespace(out=output, workers=1))

    def test_worker_failure_preserves_completed_cases_without_global_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pack = input_pack(root/'input')
            inputs, output = load(pack), root/'out'
            def source(spec):
                if spec['key'] == 'coast-grain':
                    raise ValueError('simulated original replay interruption')
                return pack[-1][spec['key']][0]
            with patch.object(collection, 'load_inputs', return_value=inputs), \
                    patch.object(collection, '_source_case', side_effect=source), \
                    patch.object(collection, 'ProcessPoolExecutor', ImmediatePool):
                with self.assertRaisesRegex(ValueError, 'simulated original'):
                    collection.run(argparse.Namespace(out=output, workers=1))
            self.assertTrue((output/'suite-design.json').exists())
            self.assertTrue((output/'cases/coast-clean/report.json').exists())
            self.assertFalse((output/'report.json').exists())

    def test_final_binding_or_design_mutation_prevents_global_receipt(self):
        for mutation in ('dependency', 'design'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                dependency = root/'source.json'; dependency.write_text('{}')
                design = dict(cases={scene+'-'+mode: {} for scene in SCENES for mode in ('clean', 'grain')},
                    source_dependency_bindings={str(dependency): sha(dependency)}, producers={})
                path = root/'suite-design.json'; path.write_text(json.dumps(design))
                design_sha = sha(path)
                (dependency if mutation == 'dependency' else path).write_text('{"changed": true}')
                with patch.object(collection, 'verify_case_outputs', return_value={}), \
                        patch.object(collection, 'verify_producers'):
                    with self.assertRaises(ValueError):
                        collection.finish(root, design, design_sha, {key: {} for key in design['cases']}, time.monotonic())
                self.assertFalse((root/'report.json').exists())

    def test_new_imported_geometry_dependency_is_in_producer_freeze(self):
        self.assertIn('cadence/observed_context_means.py', collection.NEW_PRODUCERS)
        self.assertIn('cadence/clean_display_families.py', collection.NEW_PRODUCERS)

    def test_missing_metadata_case_prevents_any_original_or_output_freeze(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = dict(cases={}, bindings={}, producers={})
            with patch.object(collection, '_source_case', side_effect=AssertionError('no original access')):
                with self.assertRaises(ValueError):
                    collection.freeze_design(inputs, root/'out')
            self.assertFalse((root/'out').exists())


if __name__ == '__main__':
    unittest.main()
