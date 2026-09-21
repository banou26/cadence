import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_clean_display_demand_collection import source_pack
from eval.test_clean_opaque_component_collection import ImmediatePool
from probes import collect_clean_display_demands as demand
from probes import score_clean_display_demands as score
from probes.clean_display_envelope import CleanDisplayFamily
from probes.regression_profile_stage import read, sha
from probes.run_null_component_regression import merge_bindings, producer_bindings


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))
    return sha(path)


def toy(root, *, clean=True):
    root.mkdir(parents=True, exist_ok=True)
    source = np.zeros((3, 6), np.float32)
    source[0, 3:] = 80
    source[2, 3:] = np.nextafter(np.float32(0), np.float32(1))
    families = dict(equation_bits=source.view(np.uint32), family_offsets=np.array([0, 1, 3], np.int64),
        family_equation_ids=np.arange(3, dtype=np.int32))
    requests = dict(request_family_id=np.array([0, 0, 1], np.int32),
        request_background_bits=np.array([[0, 0, 0], [16, 16, 16], [0, 0, 0]], np.float32).view(np.uint32),
        request_occurrences=np.array([5, 7, 11], np.int64), request_anchor_occurrences=np.array([2, 1, 0], np.int64))
    if not clean:
        families = dict(equation_bits=np.empty((0, 6), np.uint32), family_offsets=np.array([0], np.int64),
            family_equation_ids=np.empty(0, np.int32))
        requests = {k: v[:0] for k, v in requests.items()}
    family_path, request_path = root/'families.npz', root/'demands.npz'
    np.savez_compressed(family_path, **families)
    np.savez_compressed(request_path, **requests)
    roles = dict(family=dict(path=str(family_path), sha256=sha(family_path)),
        demand=dict(path=str(request_path), sha256=sha(request_path)))
    spec = dict(key='coast-clean' if clean else 'coast-grain', clean_confirmed=clean,
        clean_provenance='independent zero-noise test calibration' if clean else None,
        arts={'a': deepcopy(roles), 'b': deepcopy(roles)},
        source_case_report='source-receipt', source_case_report_sha256='bound-source-receipt')
    return spec, families, requests


def complete_pack(root):
    source, options = source_pack(root)
    inputs = demand.load_inputs(source, **options)
    directory = root/'demands'
    provider = SimpleNamespace(visibility=lambda i: np.ones((4, 5), bool),
        background=lambda i: np.full((4, 5, 3), 64., np.float32))
    with patch.object(demand, 'load_inputs', return_value=inputs), \
            patch.object(demand, '_query_provider', return_value=provider), \
            patch.object(demand, 'ProcessPoolExecutor', ImmediatePool):
        report = demand.run(argparse.Namespace(out=directory, workers=1))
    design = read(directory/'suite-design.json')
    pins = {str(directory/name): sha(directory/name) for name in ('report.json', 'suite-design.json')}
    review = root/'context-review/report.json'
    review.parent.mkdir()
    bound = merge_bindings(inputs['bindings'], report['output_bindings'], pins,
        producer_bindings(directory, design['producers']))
    policy = dict(schema='independent_clean_display_demand_context_review_v1')
    freeze = review.parent/'inputs-frozen.json'
    save(freeze, dict(status='bound_before_any_independent_source_or_context_replay',
        demand=str(directory), source=str(source), policy=policy, bindings=bound, reviewer_snapshots={}))
    case_receipts = {}
    for key, item in report['cases'].items():
        case = read(item['report_path'])
        arrays = {}
        for art, role in case['files'].items():
            with np.load(Path(item['report_path']).parent/role['path'], allow_pickle=False) as archive:
                arrays[art] = {field: demand._array_sha(archive[field]) for field in archive.files}
        frame_keys = ('output_index', 'unknown_count', 'requested_count', 'background_sha256', 'visibility_sha256')
        clean = case['contract']['source_spec']['clean_confirmed']
        receipt = dict(status='exact_independent_source_and_context_replay', key=key,
            original_fingerprints_verified=49, original_geometry_verified=49, masks_verified=121,
            all_occurrence_arrays_exact=True, array_hashes=arrays,
            frames=[dict(reasons_equal=True, **{k: frame[k] for k in frame_keys}) for frame in case['frames']],
            **{k: case[k] for k in ('unique_requests', 'requested_occurrences', 'unknown_occurrences')},
            visibility_calls=120 if clean else 0, background_calls=120 if clean else 0,
            grain_query_context_calls=None if clean else 0,
            target_render_access=False, error_array_access=False, lp_access=False)
        target = review.parent/(key+'.json')
        case_receipts[key] = dict(path=target.name, sha256=save(target, receipt))
    bound = merge_bindings(bound, {str(freeze): sha(freeze)},
        {str(review.parent/row['path']): row['sha256'] for row in case_receipts.values()})
    save(review, dict(status='complete_independent_clean_display_demand_review', policy=policy,
        demand=str(directory), source=str(source), bindings=bound, cases=case_receipts,
        demand_report_sha256=sha(directory/'report.json'), demand_design_sha256=sha(directory/'suite-design.json'),
        source_report_sha256=sha(source/'report.json'), source_design_sha256=sha(source/'suite-design.json'),
        inputs_frozen_sha256=sha(freeze), all_twelve_cases_checked=True,
        all49_originals_per_case_replayed=True, all121_masks_per_case_verified=True,
        exact_clean_query_contexts_verified=True, all_bound_files_unchanged=True,
        grain_query_context_calls=0, error_array_access=False, target_render_access=False, lp_access=False))
    return directory, review, dict(pins=pins, review_pins={str(review): sha(review), str(freeze): sha(freeze)})


class CleanDemandScoringTests(unittest.TestCase):
    def test_every_request_cached_exact_bounds_and_separate_occurrence_masses(self):
        with tempfile.TemporaryDirectory() as temp:
            spec, source, requests = toy(Path(temp))
            before = {v['path']: Path(v['path']).read_bytes() for v in spec['arts']['a'].values()}
            with patch.object(score, '_make_family', wraps=score._make_family) as constructor:
                arrays, detail = score.score_art(spec, 'a')
            self.assertEqual(constructor.call_count, 2)
            np.testing.assert_array_equal(arrays['outcome'], [4, 3, 0])
            self.assertEqual(detail['totals']['rgb8_singleton'],
                dict(requests=1, occurrences=5, original_occurrences=2, intermediate_occurrences=3))
            self.assertEqual(detail['totals']['empty_outer_family']['intermediate_occurrences'], 11)
            self.assertFalse(arrays['stored_native_feasibility_verified'].any())
            self.assertTrue(arrays['continuous_outer_nonempty'][:2].all())
            for index, row in enumerate(detail['records']):
                identity = int(requests['request_family_id'][index])
                start, stop = source['family_offsets'][identity:identity+2]
                values = source['equation_bits'][source['family_equation_ids'][start:stop]].view(np.float32)
                direct = CleanDisplayFamily(values[:, :3], values[:, 3:], True, spec['clean_provenance']).query(
                    requests['request_background_bits'][index].view(np.float32))
                self.assertEqual(row['envelope'], score._json(direct))
                for name, value in score._result(direct).items():
                    self.assertEqual(np.asarray(arrays[name][index]).tobytes(),
                        np.asarray(value, dtype=arrays[name].dtype).tobytes())
            self.assertEqual(before, {path: Path(path).read_bytes() for path in before})

    def test_solver_failure_keeps_all_request_ids_and_no_fake_bounds(self):
        with tempfile.TemporaryDirectory() as temp:
            spec, _, _ = toy(Path(temp))
            with patch('probes.contrast_linear_bounds.linprog', side_effect=RuntimeError('test failure')):
                arrays, detail = score.score_art(spec, 'a')
            np.testing.assert_array_equal(arrays['outcome'], [1, 1, 0])
            self.assertEqual([r['request_id'] for r in detail['records']], [0, 1, 2])
            self.assertFalse(arrays['finite_bounds'].any())
            self.assertFalse(arrays['display_singleton'].any())
            self.assertEqual(detail['totals']['solver_failure']['occurrences'], 12)
            self.assertIn('test failure', json.dumps(detail))

    def test_signed_zero_and_one_bit_query_keys_survive_without_merging(self):
        with tempfile.TemporaryDirectory() as temp:
            spec, _, requests = toy(Path(temp))
            requests['request_family_id'][:] = 0
            requests['request_background_bits'][:] = [[0, 0, 0], [1, 0, 0], [1 << 31, 0, 0]]
            row = spec['arts']['a']['demand']
            np.savez_compressed(row['path'], **requests)
            row['sha256'] = sha(row['path'])
            queried = []
            construct = score._make_family
            def observing(background, image, config):
                family = construct(background, image, config)
                def query(value):
                    queried.append(value.view(np.uint32).copy())
                    return family.query(value)
                return SimpleNamespace(query=query)
            with patch.object(score, '_make_family', side_effect=observing) as created:
                arrays, detail = score.score_art(spec, 'a')
            self.assertEqual(created.call_count, 1)
            self.assertEqual(detail['requests'], 3)
            self.assertEqual(np.asarray(queried).tobytes(), requests['request_background_bits'].tobytes())
            self.assertEqual(arrays['background_bits'].tobytes(), requests['request_background_bits'].tobytes())

    def test_exact_ties_to_even_and_clipped_endpoint_scope(self):
        for values, expected in (([.5, 1.5, 254.5], [0, 2, 254]), ([0, 255, 128], [0, 255, 128])):
            result = CleanDisplayFamily(np.zeros((1, 3), np.float32), np.array([values], np.float32),
                True, 'independent clean test').query(np.zeros(3, np.float32))
            decoded = score._result(result)
            self.assertTrue(decoded['display_singleton'])
            np.testing.assert_array_equal(decoded['rgb8'], expected)
            self.assertFalse(decoded['stored_native_feasibility_verified'])
            serialized = score._result(score._json(result), serialized=True)
            self.assertEqual(serialized['lower'].tobytes(), decoded['lower'].tobytes())
            self.assertEqual(serialized['upper'].tobytes(), decoded['upper'].tobytes())

    def test_grain_empty_no_constructor_or_query_and_invalid_placeholders(self):
        with tempfile.TemporaryDirectory() as temp:
            spec, _, _ = toy(Path(temp), clean=False)
            with patch.object(score, '_make_family', side_effect=AssertionError('grain has no equations')):
                arrays, detail = score.score_art(spec, 'a')
            self.assertEqual(arrays['lower'].shape, (0, 3))
            self.assertEqual(detail['requests'], 0)
            self.assertEqual(detail['families_constructed'], 0)

    def test_nonfinite_diagnostics_are_retained_with_explicit_json_tags(self):
        family = CleanDisplayFamily(np.zeros((1, 3), np.float32), np.full((1, 3), 80, np.float32), True, 'test')
        result = family.query(np.zeros(3, np.float32))
        result.update(lower=None, upper=None, rgb8=None, display_singleton=False, maximum_native_width=None)
        result['family_bounds'].update(finite_interval=False, lower=np.array([-np.inf, np.nan, 0.]),
            upper=np.array([np.inf, 255., 1.]))
        decoded = score._result(result)
        self.assertEqual(decoded['outcome'], score.OUTCOMES.index('nonfinite_envelope'))
        encoded = score._json(result)
        json.dumps(encoded, allow_nan=False)
        self.assertEqual(encoded['family_bounds']['lower'][1], {'nonfinite_float': 'nan'})
        self.assertEqual(score._result(encoded, serialized=True)['outcome'], decoded['outcome'])

    def test_inconsistent_helper_certificates_are_refused(self):
        base = CleanDisplayFamily(np.zeros((1, 3), np.float32), np.full((1, 3), 80, np.float32), True, 'test').query(
            np.zeros(3, np.float32))
        for mutation in ('upper', 'singleton', 'native', 'outer', 'rgb8', 'finite', 'width'):
            result = deepcopy(base)
            if mutation == 'upper': result['upper'] = None
            elif mutation == 'singleton': result['display_singleton'] = False
            elif mutation == 'native': result['stored_native_feasibility_verified'] = True
            elif mutation == 'outer': result['continuous_outer_nonempty_verified'] = False
            elif mutation == 'rgb8': result['rgb8'] = np.array([0, 0, 0], np.uint8)
            elif mutation == 'finite': result['family_bounds']['finite_interval'] = False
            else: result['maximum_native_width'] = 123.
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                score._result(result)

    def test_invalid_source_or_request_artifacts_fail_before_constructor(self):
        with tempfile.TemporaryDirectory() as temp:
            for mutation in ('missing', 'changed', 'bad_family', 'counts', 'anchors', 'duplicate', 'dtype', 'nan', 'source_nan', 'calibration'):
                root = Path(temp)/mutation
                spec, source, requests = toy(root)
                if mutation == 'missing': Path(spec['arts']['a']['family']['path']).unlink()
                elif mutation == 'changed': Path(spec['arts']['a']['family']['path']).write_bytes(b'changed')
                elif mutation == 'calibration': spec['clean_provenance'] = ''
                else:
                    if mutation == 'bad_family': requests['request_family_id'][0] = 12
                    elif mutation == 'counts': requests['request_occurrences'][0] = 0
                    elif mutation == 'anchors': requests['request_anchor_occurrences'][0] = 100
                    elif mutation == 'duplicate': requests['request_background_bits'][1] = requests['request_background_bits'][0]
                    elif mutation == 'dtype': requests['request_family_id'] = requests['request_family_id'].astype(np.int64)
                    elif mutation == 'nan': requests['request_background_bits'][0, 0] = np.float32(np.nan).view(np.uint32)
                    else: source['equation_bits'][0, 0] = np.float32(np.nan).view(np.uint32)
                    for role, arrays in (('family', source), ('demand', requests)):
                        row = spec['arts']['a'][role]
                        np.savez_compressed(row['path'], **arrays)
                        row['sha256'] = sha(row['path'])
                with self.subTest(mutation=mutation), patch.object(score, '_make_family', side_effect=AssertionError('no solver')), \
                        self.assertRaises((ValueError, FileNotFoundError)):
                    score.score_art(spec, 'a')

    def test_persisted_results_reject_rebound_identity_summary_or_certificate(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            spec, _, _ = toy(root/'inputs')
            item = score.score_case(spec['key'], spec, root/'scores')
            score.verify_outputs(item, spec)
            path = Path(item['path'])
            original = read(path)
            detail_path = path.parent/'scores-a.json'
            detail = read(detail_path)
            array_path = path.parent/'scores-a.npz'
            with np.load(array_path, allow_pickle=False) as archive:
                arrays = {k: archive[k] for k in archive.files}
            for mutation in ('family', 'record_mass', 'summary', 'array_status', 'certificate', 'dtype', 'placeholder'):
                report, changed, data = deepcopy(original), deepcopy(detail), {k: v.copy() for k, v in arrays.items()}
                if mutation == 'family': changed['records'][0]['family_id'] += 1
                elif mutation == 'record_mass': changed['records'][0]['original_occurrences'] += 1
                elif mutation == 'summary': changed['totals']['rgb8_singleton']['occurrences'] += 1
                elif mutation == 'array_status': data['outcome'][0] = 3
                elif mutation == 'certificate': changed['records'][0]['envelope']['stored_native_feasibility_verified'] = True
                elif mutation == 'dtype': data['request_id'] = data['request_id'].astype(np.int64)
                else: data['lower'][2] = 1.
                np.savez_compressed(array_path, **data)
                report['files']['a']['arrays']['sha256'] = sha(array_path)
                report['files']['a']['report']['sha256'] = save(detail_path, changed)
                rebound = dict(item, sha256=save(path, report))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    score.verify_outputs(rebound, spec)

    def test_complete_all12_review_required_no_native_reads_and_freeze_precedes_scoring(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            directory, review, options = complete_pack(root)
            actual_load = np.load
            def only_new_arrays(path, *args, **kwargs):
                self.assertNotIn('/maps/', str(path))
                self.assertNotIn('current-', str(path))
                self.assertNotIn('buckets-', str(path))
                return actual_load(path, *args, **kwargs)
            with patch.object(score.np, 'load', side_effect=only_new_arrays), \
                    patch('eval.regression_fixture.make_regression_case', side_effect=AssertionError('no fixture')), \
                    patch.object(demand, 'known_only', side_effect=AssertionError('no masks')):
                inputs = score.load_inputs(directory, review, **options)
            self.assertEqual(len(inputs['cases']), 12)
            output = root/'scores'
            construct = score._make_family
            def after_freeze(background, image, spec):
                frozen = read(output/'suite-design.json')
                self.assertEqual(len(frozen['cases']), 12)
                self.assertEqual(frozen['status'], 'all12_scoring_inputs_frozen_before_any_envelope')
                self.assertTrue(review.exists())
                return construct(background, image, spec)
            with patch.object(score, 'load_inputs', return_value=inputs), patch.object(score, '_make_family', side_effect=after_freeze):
                report = score.run(argparse.Namespace(out=output))
            self.assertEqual(len(report['cases']), 12)
            self.assertTrue(report['all_requests_scored'])
            self.assertFalse(report['native_admission'])
            requested = read(directory/'report.json')['cases']
            expected = sum(read(v['report_path'])['unique_requests'] for v in requested.values())
            self.assertEqual(sum(v['requests'] for v in report['totals'].values()), expected)
            for row in report['totals'].values():
                self.assertEqual(row['occurrences'], row['original_occurrences']+row['intermediate_occurrences'])

    def test_missing_rebound_or_incomplete_independent_receipt_fails_without_envelope(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            directory, review, options = complete_pack(Path(temp))
            original = read(review)
            frozen_path = review.parent/'inputs-frozen.json'
            frozen = read(frozen_path)
            with patch.object(score, '_make_family', side_effect=AssertionError('no envelope')):
                for mutation in ('missing_pin', 'changed', 'missing_case', 'bad_frame', 'missing_binding', 'stale_source', 'false_replay'):
                    checked, freeze = deepcopy(original), deepcopy(frozen)
                    current = deepcopy(options)
                    case_path = review.parent/'coast-clean.json'
                    old_case = case_path.read_bytes()
                    if mutation == 'missing_pin': current['review_pins'] = {}
                    elif mutation == 'missing_case': del checked['cases']['coast-clean']
                    elif mutation == 'stale_source': checked['source_report_sha256'] = 'stale'
                    elif mutation == 'false_replay': checked['all49_originals_per_case_replayed'] = False
                    elif mutation == 'bad_frame':
                        case = read(case_path); case['frames'][1]['requested_count'] += 1
                        digest = save(case_path, case)
                        checked['cases']['coast-clean']['sha256'] = digest
                        checked['bindings'][str(case_path)] = digest
                    elif mutation == 'missing_binding':
                        omitted = next(path for path in freeze['bindings'] if path.endswith('.npz'))
                        del freeze['bindings'][omitted]; del checked['bindings'][omitted]
                        checked['inputs_frozen_sha256'] = save(frozen_path, freeze)
                        checked['bindings'][str(frozen_path)] = sha(frozen_path)
                        current['review_pins'][str(frozen_path)] = sha(frozen_path)
                    save(review, checked)
                    if mutation not in ('missing_pin', 'changed'):
                        current['review_pins'][str(review)] = sha(review)
                    else: review.write_text(review.read_text()+' ')
                    with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                        score.load_inputs(directory, review, **current)
                    case_path.write_bytes(old_case)
                    save(frozen_path, frozen)

    def test_partial_directory_preserved_and_final_binding_change_prevents_completion(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            marker = root/'partial'/'keep'; marker.parent.mkdir(); marker.write_bytes(b'keep')
            with patch.object(score, 'load_inputs', side_effect=AssertionError('no inputs')), \
                    self.assertRaises(ValueError):
                score.run(argparse.Namespace(out=marker.parent))
            self.assertEqual(marker.read_bytes(), b'keep')
            directory, review, options = complete_pack(root/'pack')
            inputs = score.load_inputs(directory, review, **options)
            output, original_score = root/'scores', score.score_case
            def changed_after_last_case(key, spec, target):
                result = original_score(key, spec, target)
                if key == sorted(inputs['cases'])[-1]:
                    review.write_text(review.read_text()+' ')
                return result
            with patch.object(score, 'load_inputs', return_value=inputs), \
                    patch.object(score, 'score_case', side_effect=changed_after_last_case), self.assertRaises(ValueError):
                score.run(argparse.Namespace(out=output))
            self.assertFalse((output/'report.json').exists())
            self.assertTrue((output/'suite-design.json').exists())
            self.assertEqual(len(list((output/'cases').glob('*/report.json'))), 12)


if __name__ == '__main__':
    unittest.main()
