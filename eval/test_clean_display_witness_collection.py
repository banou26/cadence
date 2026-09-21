import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_clean_display_demand_scoring import complete_pack, save
from eval.test_painted_display_demand_rescoring import applicability_fixture
from probes import collect_clean_display_witnesses as collection
from probes.regression_profile_stage import read, sha


def toy(root, clean=True):
    root.mkdir(parents=True, exist_ok=True)
    equations = np.array([[64, 64, 64, 80, 80, 80], [0, 0, 0, 30, 30, 30],
        [0, 0, 0, 64, 64, 64], [0, 0, 0, 65, 65, 65]], np.float32)
    source = dict(equation_bits=equations.view(np.uint32), family_offsets=np.array([0, 1, 2, 4], np.int64),
        family_equation_ids=np.arange(4, dtype=np.int32))
    requests = dict(request_family_id=np.array([0, 0, 2], np.int32),
        request_background_bits=np.array([[64, 64, 64], [128, 128, 128], [0, 0, 0]], np.float32).view(np.uint32),
        request_occurrences=np.array([5, 7, 11], np.int64), request_anchor_occurrences=np.array([2, 1, 0], np.int64))
    if not clean:
        source = dict(equation_bits=np.empty((0, 6), np.uint32), family_offsets=np.array([0], np.int64),
            family_equation_ids=np.empty(0, np.int32))
        requests = {key: value[:0] for key, value in requests.items()}
    roles = {}
    for role, arrays in (('family', source), ('demand', requests)):
        path = root/(role+'.npz'); np.savez_compressed(path, **arrays)
        roles[role] = dict(path=str(path), sha256=sha(path))
    spec = dict(key='coast-clean' if clean else 'coast-grain', clean_confirmed=clean,
        clean_provenance='independent clean synthetic sources' if clean else None,
        arts={'a': deepcopy(roles), 'b': deepcopy(roles)}, source_case_report='source-case', source_case_report_sha256='source-case-sha')
    return spec


def helper_review_fixture(root):
    path = root/'helper-review/report.json'; path.parent.mkdir(parents=True)
    names = ('probes/clean_display_witnesses.py', 'eval/test_clean_display_witnesses.py',
        'probes/clean_display_witnesses_protocol.md', 'probes/clean_display_envelope.py',
        'eval/hd_drawing_fixture.py', 'eval/multiscene_fixture.py')
    bindings = {str(collection.ROOT/name): sha(collection.ROOT/name) for name in names}
    report = dict(status='complete_bounded_independent_single_paint_witness_review', findings=[], bindings=bindings)
    for key in ('resolved_signed_zero_initial_paint_gap', 'all_retained_synthetic_witnesses_replayed_against_all_raw_equations',
            'all_reported_synthetic_pairs_independently_replayed', 'actual_painter_operations_compared_on_synthetic_masks',
            'off_grid_subnormal_feasibility_counterexample_verified', 'finite_search_is_not_completeness'):
        report[key] = True
    for key in ('population_access', 'native_render_access', 'target_artwork_access', 'native_error_access', 'native_admission'):
        report[key] = False
    save(path, report)
    return path


def input_pack(root):
    directory, review, options = complete_pack(root/'source-demand')
    source_inputs = collection.inputs_api.load_inputs(directory, review, **options)
    applicability, helper_review = applicability_fixture(root), helper_review_fixture(root)
    options = dict(source_inputs=source_inputs, applicability=applicability, helper_review=helper_review,
        pins={str(applicability): sha(applicability), str(helper_review): sha(helper_review)})
    return collection.load_inputs(**options), options


class CleanWitnessCollectionTests(unittest.TestCase):
    def test_all_source_families_include_unrequested_and_empty_families_without_queries(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = toy(Path(temp))
            with patch.object(collection.CleanPaintWitnesses, 'query', side_effect=AssertionError('no source-stage query')), \
                    patch.object(collection, 'find_witnesses', wraps=collection.find_witnesses) as search:
                arrays, report = collection.collect_source_art(spec, 'a')
                collection.validate_source_art(spec, 'a', arrays, report)
            self.assertEqual(search.call_count, 3)
            self.assertEqual(arrays['family_id'].tolist(), [0, 1, 2])
            self.assertGreater(np.diff(arrays['witness_offsets'])[1], 0)
            self.assertEqual(np.diff(arrays['witness_offsets'])[2], 0)
            self.assertEqual(report['zero_witness_families'], 1)
            self.assertFalse(report['finite_search_complete'])

    def test_queries_keep_every_raw_paint_display_and_exact_differing_pair(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = toy(Path(temp))
            witnesses, source_report = collection.collect_source_art(spec, 'a')
            source = collection.validate_source_art(spec, 'a', witnesses, source_report)
            arrays, report = collection.collect_query_art(spec, 'a', witnesses, source)
            self.assertEqual(arrays['outcome'].tolist(), [1, 2, 0])
            self.assertEqual(report['totals']['different_display_pair'],
                dict(requests=1, occurrences=7, original_occurrences=1, intermediate_occurrences=6))
            self.assertEqual(report['totals']['one_display_inconclusive']['original_occurrences'], 2)
            self.assertEqual(report['totals']['no_witness']['occurrences'], 11)
            start, stop = arrays['witness_offsets'][1:3]
            pair = arrays['pair_indices'][1]
            self.assertFalse(np.array_equal(arrays['rgb8'][start+pair[0]], arrays['rgb8'][start+pair[1]]))
            np.testing.assert_array_equal(arrays['rgb8'][start:stop], np.rint(np.clip(arrays['raw'][start:stop], 0, 255)).astype(np.uint8))
            self.assertFalse(report['whole_image_ambiguity_claim'])
            self.assertFalse(report['uniqueness_claim'])

    def test_grain_no_source_search_or_query_and_zero_length_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = toy(Path(temp), False)
            with patch.object(collection, 'find_witnesses', side_effect=AssertionError('no grain search')), \
                    patch.object(collection.CleanPaintWitnesses, 'query', side_effect=AssertionError('no grain query')):
                arrays, report = collection.collect_source_art(spec, 'a')
                source = collection.validate_source_art(spec, 'a', arrays, report)
                queries, detail = collection.collect_query_art(spec, 'a', arrays, source)
            self.assertEqual(report['status'], 'grain_disabled')
            self.assertEqual(arrays['witness_offsets'].tolist(), [0])
            self.assertEqual(queries['raw'].shape, (0, 3))
            self.assertEqual(detail['requests'], 0)

    def test_changed_alpha_color_source_association_or_family_report_refuses(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = toy(Path(temp))
            original, report = collection.collect_source_art(spec, 'a')
            for mutation in ('alpha', 'color', 'family', 'report'):
                arrays, detail = {key: value.copy() for key, value in original.items()}, deepcopy(report)
                if mutation == 'alpha': arrays['alphas'][0] = np.nextafter(arrays['alphas'][0], np.float32(1))
                elif mutation == 'color': arrays['colors'][0] = 0
                elif mutation == 'family': arrays['family_id'][1] = 0
                else: detail['records'][1]['witnesses'] += 1
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    collection.validate_source_art(spec, 'a', arrays, detail)

    def test_caps_fail_without_truncating_source_families_or_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = toy(Path(temp))
            with patch.object(collection, 'MAX_PAINTS_PER_ART', 1), self.assertRaisesRegex(ValueError, 'no family truncation'):
                collection.collect_source_art(spec, 'a')
            witnesses, report = collection.collect_source_art(spec, 'a')
            source = collection.validate_source_art(spec, 'a', witnesses, report)
            with patch.object(collection, 'MAX_PAINTS_PER_ART', 1), self.assertRaisesRegex(ValueError, 'no request truncation'):
                collection.collect_query_art(spec, 'a', witnesses, source)

    def test_all12_source_freeze_precedes_every_query_and_complete_results_verify(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            inputs, _ = input_pack(root)
            output, calls = root/'witnesses', []
            query = collection.CleanPaintWitnesses.query
            def after_complete_freeze(model, background):
                frozen = read(output/'all-witnesses-frozen.json')
                self.assertEqual(len(frozen['cases']), 12)
                self.assertTrue(frozen['all_raw_source_equations_replayed'])
                self.assertFalse(frozen['query_access'])
                calls.append(1)
                return query(model, background)
            with patch.object(collection, 'load_inputs', return_value=inputs), \
                    patch.object(collection.CleanPaintWitnesses, 'query', new=after_complete_freeze), \
                    patch('probes.contrast_linear_bounds.linprog', side_effect=AssertionError('no LP')), \
                    patch.object(collection.inputs_api, 'score_art', side_effect=AssertionError('no old scores')):
                report = collection.run(argparse.Namespace(out=output))
            self.assertEqual(len(report['cases']), 12)
            self.assertEqual(len(report['source_cases']), 12)
            self.assertGreater(report['source_totals']['families'], 0)
            self.assertEqual(len(calls), 2*sum(v['requests'] for v in report['query_totals'].values()))
            self.assertTrue(report['all_source_families_retained'])
            self.assertTrue(report['all_frozen_requests_retained'])
            self.assertFalse(report['native_admission'])
            item = report['cases']['coast-clean']
            spec = inputs['cases']['coast-clean']
            path = Path(item['path']); original = read(path)
            artifact = path.parent/'queries-a.npz'
            with np.load(artifact, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            arrays['raw'].view(np.uint32)[0, 0] ^= 1
            np.savez_compressed(artifact, **arrays)
            original['files']['a']['arrays']['sha256'] = sha(artifact)
            rebound = dict(item, sha256=save(path, original))
            with self.assertRaises(ValueError):
                collection.verify_queries(rebound, spec, report['source_freeze'])

    def test_missing_global_source_case_or_changed_closure_prevents_any_query(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            inputs, _ = input_pack(root)
            output = root/'witnesses'
            with patch.object(collection, 'load_inputs', return_value=inputs):
                result = collection.run(argparse.Namespace(out=output))
            freeze_path = Path(result['source_freeze']['path'])
            original = read(freeze_path)
            for mutation in ('missing_case', 'wrong_totals', 'missing_binding'):
                changed = deepcopy(original)
                if mutation == 'missing_case': del changed['cases']['desk-grain']
                elif mutation == 'wrong_totals': changed['totals']['families'] += 1
                else: del changed['output_bindings'][next(iter(changed['output_bindings']))]
                rebound = dict(result['source_freeze'], sha256=save(freeze_path, changed))
                with self.subTest(mutation=mutation), patch.object(collection.CleanPaintWitnesses, 'query',
                        side_effect=AssertionError('no query before full freeze')), self.assertRaises(ValueError):
                    collection.collect_query_case('coast-clean', inputs['cases']['coast-clean'], rebound, root/('query-'+mutation))

    def test_metadata_only_binding_refuses_missing_changed_or_incomplete_helper_review(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            inputs, options = input_pack(Path(temp))
            with patch('eval.regression_fixture.make_regression_case', side_effect=AssertionError('no fixture')), \
                    patch.object(collection.inputs_api.demand, 'known_only', side_effect=AssertionError('no masks')), \
                    patch.object(collection, 'find_witnesses', side_effect=AssertionError('no search yet')):
                loaded = collection.load_inputs(**options)
            self.assertEqual(loaded['bindings'], inputs['bindings'])
            path = options['helper_review']; original = read(path)
            for mutation in ('missing_pin', 'changed', 'missing_dependency', 'false_replay'):
                current, changed = deepcopy(options), deepcopy(original)
                if mutation == 'missing_pin': del current['pins'][str(path)]
                elif mutation == 'missing_dependency': del changed['bindings'][str(collection.ROOT/'probes/clean_display_witnesses.py')]
                elif mutation == 'false_replay': changed['all_retained_synthetic_witnesses_replayed_against_all_raw_equations'] = False
                digest = save(path, changed)
                if mutation not in ('missing_pin', 'changed'): current['pins'][str(path)] = digest
                if mutation == 'changed': path.write_text(path.read_text()+' ')
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    collection.load_inputs(**current)

    def test_changed_new_producer_snapshot_refuses_before_global_freeze_or_queries(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            inputs, _ = input_pack(root/'pack')
            output, collect = root/'witnesses', collection.collect_source_case
            def changed_at_end(key, spec, target):
                result = collect(key, spec, target)
                if key == sorted(inputs['cases'])[-1]:
                    path = output/'producers/probes/collect_clean_display_witnesses.py'
                    path.write_bytes(path.read_bytes()+b' ')
                return result
            with patch.object(collection, 'load_inputs', return_value=inputs), \
                    patch.object(collection, 'collect_source_case', side_effect=changed_at_end), \
                    patch.object(collection.CleanPaintWitnesses, 'query', side_effect=AssertionError('no query')), \
                    self.assertRaisesRegex(ValueError, 'bound file changed'):
                collection.run(argparse.Namespace(out=output))
            self.assertFalse((output/'all-witnesses-frozen.json').exists())
            self.assertFalse((output/'queries').exists())
            self.assertFalse((output/'report.json').exists())
            self.assertEqual(len(list((output/'families').glob('*/report.json'))), 12)

    def test_partial_files_and_final_input_mutation_never_publish_completion(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            keep = root/'partial/keep'; keep.parent.mkdir(); keep.write_bytes(b'preserve')
            with patch.object(collection, 'load_inputs', side_effect=AssertionError('no read')), self.assertRaises(ValueError):
                collection.run(argparse.Namespace(out=keep.parent))
            self.assertEqual(keep.read_bytes(), b'preserve')
            inputs, options = input_pack(root/'pack')
            output, collect = root/'witnesses', collection.collect_query_case
            def changed_at_end(key, spec, frozen, target):
                result = collect(key, spec, frozen, target)
                if key == sorted(inputs['cases'])[-1]:
                    path = options['helper_review']; path.write_text(path.read_text()+' ')
                return result
            with patch.object(collection, 'load_inputs', return_value=inputs), \
                    patch.object(collection, 'collect_query_case', side_effect=changed_at_end), self.assertRaises(ValueError):
                collection.run(argparse.Namespace(out=output))
            self.assertFalse((output/'report.json').exists())
            self.assertTrue((output/'all-witnesses-frozen.json').exists())
            self.assertEqual(len(list((output/'queries').glob('*/report.json'))), 12)


if __name__ == '__main__':
    unittest.main()
