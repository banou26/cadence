import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_clean_display_family_collection import input_pack as base_pack, load as base_load, tiny_case
from eval.test_painted_display_demand_rescoring import applicability_fixture
from probes import collect_source_color_seeds as collection
from probes.regression_profile_stage import read, sha
from probes.v15_scene_pipeline import observation_hash


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))
    return sha(path)


def helper_receipt(root):
    math = root/'math.json'; save(math, dict(status='synthetic_review'))
    names = ('probes/source_effective_color.py', 'eval/test_source_effective_color.py',
        'probes/source_effective_color_protocol.md', 'probes/painted_display_envelope.py',
        'probes/clean_display_envelope.py', 'probes/contrast_linear_bounds.py')
    report = dict(status='complete_bounded_independent_source_effective_color_review', findings=[],
        math_review=dict(path=str(math), sha256=sha(math)), bindings={str(collection.ROOT/name): sha(collection.ROOT/name) for name in names})
    report['bindings'][str(math)] = sha(math)
    for name in ('complete_source_inequality_rows_independently_rebuilt', 'exact_nonempty_source_witness_checked',
            'exact_source_beta_dual_certificates_independently_replayed', 'exact_color_dual_certificates_independently_replayed',
            'downward_transform_coefficients_and_upward_t_bound_checked', 'exact_mapped_witness_and_all_compiled_rows_checked',
            'float64_outward_color_intervals_preserved'):
        report[name] = True
    for name in ('population_access', 'actual_source_render_access', 'actual_query_access', 'target_array_access',
            'native_error_access', 'native_admission', 'local_basis_completeness_established'):
        report[name] = False
    path = root/'helper-review.json'; save(path, report)
    return path


def pack(root):
    base = base_pack(root/'base'); source = base_load(base)
    app, review = applicability_fixture(root), helper_receipt(root)
    options = dict(source_inputs=source, applicability=app, review=review,
        pins={str(app): sha(app), str(review): sha(review)})
    return collection.load_inputs(**options), options, base[-1]


def tiny(clean=True):
    case, originals, calls, canonical, spec = tiny_case(clean)
    spec['paint_applicability_sha256'] = 'synthetic-bound-applicability'
    return case, originals, calls, canonical, spec


def rebind(spec, originals):
    spec['source_hashes'] = {str(row.source_id): observation_hash(row) for row in originals}


class SourceColorSeedCollectionTests(unittest.TestCase):
    def test_fixed_four_neighbor_enumeration_keeps_every_target_and_diagonal_abstention(self):
        _, _, _, canonical, _ = tiny()
        result = collection.layout(canonical['a'])
        self.assertEqual(result['target_flat'].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(result['seed_flat'].tolist(), [0])
        self.assertEqual((result['neighbor_seed_index'] >= 0).sum(), 2)
        self.assertTrue(np.all(result['neighbor_seed_index'][3] == -1))
        self.assertEqual(int(result['candidate_mask'].sum()), 6)
        canonical['a']['alpha'][0, 0] = .5
        self.assertEqual(len(collection.layout(canonical['a'])['seed_flat']), 0)

    def test_all49_sources_three_passes_eligible_seed_and_source_only_color(self):
        case, _, calls, canonical, spec = tiny()
        before = {art: {key: value.tobytes() for key, value in row.items()} for art, row in canonical.items()}
        with patch.object(collection.SourceEffectiveColor, 'effective_color', side_effect=AssertionError('no LP during sources')):
            sources = collection.collect_sources(case, spec, canonical)
        self.assertEqual(calls, {i: 3 for i in range(49)})
        self.assertEqual(before, {art: {key: value.tobytes() for key, value in row.items()} for art, row in canonical.items()})
        for art, color in (('a', 64), ('b', 96)):
            families, _, neighbors = sources[art]
            self.assertEqual(neighbors['seed_reason'].tolist(), [5])
            self.assertEqual((neighbors['relation_reason'] == 6).sum(), 2)
            arrays, report = collection.color_art(families, neighbors, spec)
            self.assertEqual(report['target_ready_neighbor_histogram'], [3, 2, 0, 0, 0])
            self.assertTrue(np.all(arrays['rgb8'][arrays['display_singleton']] == color))
            self.assertFalse(report['local_basis_completeness_verified'])

    def test_all_source_seed_failures_are_retained_and_not_promoted(self):
        for failure, code in (('unseen', 1), ('one_view', 2), ('varying', 3), ('accepted_mismatch', 4)):
            case, originals, _, canonical, spec = tiny()
            if failure == 'accepted_mismatch': canonical['a']['premultiplied'][0, 0] += 1
            for row in originals:
                if row.drawing_id != 'a': continue
                if failure == 'unseen' or failure == 'one_view' and row.source_id != 0:
                    row.unoccluded[1, 1] = False
                if failure == 'varying' and row.source_id == 4: row.image[1, 1] += 1
            rebind(spec, originals)
            families, _, neighbors = collection.collect_sources(case, spec, canonical)['a']
            self.assertEqual(neighbors['seed_reason'].tolist(), [code])
            with patch.object(collection.SourceEffectiveColor, 'effective_color', side_effect=AssertionError('ineligible seed')):
                _, report = collection.color_art(families, neighbors, spec)
            self.assertEqual(report['eligible_seed_families'], 0)
            self.assertEqual(len(report['records']), len(families['family_offsets'])-1)
            self.assertEqual(report['target_count'], 5)

    def test_joint_visibility_is_not_marginal_source_count(self):
        case, originals, _, canonical, spec = tiny()
        for row in originals:
            if row.drawing_id != 'a': continue
            row.unoccluded[1, 1] = row.source_id in (0, 2)
            row.unoccluded[1, 2] = row.source_id in (4, 6)
        rebind(spec, originals)
        _, _, neighbors = collection.collect_sources(case, spec, canonical)['a']
        self.assertEqual(neighbors['seed_reason'].tolist(), [5])
        self.assertEqual(neighbors['relation_joint_count'][0, 0], 0)
        self.assertEqual(neighbors['relation_reason'][0, 0], 5)

    def test_camouflaged_seed_is_source_eligible_but_color_undefined(self):
        case, originals, _, canonical, spec = tiny()
        for row in originals:
            if row.drawing_id == 'a': row.background[1, 1] = 64
        rebind(spec, originals)
        families, _, neighbors = collection.collect_sources(case, spec, canonical)['a']
        self.assertEqual(neighbors['seed_reason'].tolist(), [5])
        arrays, report = collection.color_art(families, neighbors, spec)
        self.assertEqual(report['family_states']['effective_color_undefined'], 1)
        self.assertFalse(arrays['display_singleton'].any())
        self.assertEqual(report['target_ready_neighbor_histogram'], [5, 0, 0, 0, 0])
        self.assertGreater(report['family_states']['not_eligible'], 0)

    def test_unseen_targets_and_grain_disabled_controls_remain_explicit(self):
        case, originals, _, canonical, spec = tiny()
        for row in originals: row.unoccluded[2, 3] = False
        rebind(spec, originals)
        _, _, neighbors = collection.collect_sources(case, spec, canonical)['a']
        self.assertEqual(neighbors['target_reason'][-1], 1)
        case, _, calls, canonical, spec = tiny(False)
        with patch.object(collection.SourceEffectiveColor, 'effective_color', side_effect=AssertionError('no grain LP')):
            sources = collection.collect_sources(case, spec, canonical)
            for families, _, neighbors in sources.values():
                _, detail = collection.color_art(families, neighbors, spec)
                self.assertEqual(detail['records'], [])
                self.assertTrue(np.all(neighbors['seed_reason'] == 0))
                self.assertTrue(np.all(neighbors['target_reason'] == 0))
        self.assertEqual(calls, {i: 3 for i in range(49)})

    def test_roster_mutations_and_caps_refuse_without_sampling(self):
        for failure in ('missing', 'query', 'changed_source', 'canonical', 'cap'):
            case, originals, _, canonical, spec = tiny()
            if failure == 'missing': case.source_ids = case.source_ids[:-1]
            if failure == 'query': case.truth = object()
            if failure == 'changed_source': originals[0].image[1, 1] += 1
            if failure == 'canonical': canonical['a']['alpha'] = canonical['a']['alpha'].astype(np.float64)
            with self.subTest(failure=failure), patch.object(collection, 'MAX_FAMILIES', 0 if failure == 'cap' else collection.MAX_FAMILIES), \
                    self.assertRaises(ValueError):
                collection.collect_sources(case, spec, canonical)

    def test_saved_source_membership_equations_family_and_neighbor_corruption_refuse(self):
        case, _, _, canonical, spec = tiny()
        families, detail, neighbors = collection.collect_sources(case, spec, canonical)['a']
        for key in ('source_membership_bits', 'observation_count', 'family_equation_ids', 'equation_bits'):
            arrays = {name: value.copy() for name, value in families.items()}
            if key == 'equation_bits': arrays[key][0, 0] = np.float32(np.nan).view(np.uint32)
            else: arrays[key].flat[0] ^= 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                collection.validate_family_arrays(arrays, detail, spec, 'a', collection.layout(canonical['a'])['candidate_mask'])
        changed = {key: value.copy() for key, value in neighbors.items()}
        changed['relation_joint_count'][0, 0] -= 1
        with self.assertRaises(ValueError): collection._equal_arrays(changed, neighbors)

    def test_all12_original_freeze_precedes_lp_and_complete_outputs_verify_without_queries(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp); inputs, _, fixtures = pack(root)
            output = root/'census'; calls = []
            method = collection.SourceEffectiveColor.effective_color
            def scored(model):
                marker = read(output/'all-source-seeds-frozen.json')
                self.assertEqual(len(marker['cases']), 12)
                self.assertFalse(marker['lp_access'])
                self.assertTrue(all(value[2] == {i: 3 for i in range(49)} for value in fixtures.values()))
                calls.append(1)
                return method(model)
            with patch.object(collection, 'load_inputs', return_value=inputs), \
                    patch.object(collection.sources, '_source_case', side_effect=lambda spec: fixtures[spec['key']][0]), \
                    patch.object(collection.SourceEffectiveColor, 'effective_color', new=scored), \
                    patch('probes.collect_clean_display_demands._query_provider', side_effect=AssertionError('no query')):
                report = collection.run(argparse.Namespace(out=output))
            self.assertEqual(len(report['cases']), 12); self.assertEqual(len(calls), 12)
            self.assertFalse(report['query_access'])
            for key, item in report['cases'].items(): collection.verify_color_case(item, inputs['cases'][key], report['source_freeze'])
            source_item = report['source_cases']['coast-clean']
            path = Path(source_item['path']).parent/'families-a.npz'
            original = path.read_bytes(); path.write_bytes(original+b' ')
            with self.assertRaises(ValueError): collection.verify_source_case(source_item, inputs['cases']['coast-clean'])
            path.write_bytes(original)
            marker = Path(report['source_freeze']['path']); changed = read(marker)
            del changed['cases']['desk-grain']
            rebound = dict(path=str(marker), sha256=save(marker, changed))
            with patch.object(collection.SourceEffectiveColor, 'effective_color', side_effect=AssertionError('no LP')), self.assertRaises(ValueError):
                collection.score_case('coast-clean', inputs['cases']['coast-clean'], rebound, root/'bad')

    def test_empty_target_population_still_checks_every_original_without_lp(self):
        case, _, calls, canonical, spec = tiny()
        for value in canonical.values(): value['supported'][:] = True
        with patch.object(collection.SourceEffectiveColor, 'effective_color', side_effect=AssertionError('no seed LP')):
            sources = collection.collect_sources(case, spec, canonical)
            for families, _, neighbors in sources.values():
                self.assertEqual(len(neighbors['target_flat']), 0)
                self.assertEqual(collection.color_art(families, neighbors, spec)[1]['target_count'], 0)
        self.assertEqual(calls, {i: 3 for i in range(49)})

    def test_final_input_change_preserves_partial_results_without_completion(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp); inputs, options, fixtures = pack(root/'pack')
            output, score = root/'census', collection.score_case
            def changed(key, spec, marker, target):
                result = score(key, spec, marker, target)
                if key == sorted(inputs['cases'])[-1]:
                    options['review'].write_text(options['review'].read_text()+' ')
                return result
            with patch.object(collection, 'load_inputs', return_value=inputs), \
                    patch.object(collection.sources, '_source_case', side_effect=lambda spec: fixtures[spec['key']][0]), \
                    patch.object(collection, 'score_case', side_effect=changed), self.assertRaises(ValueError):
                collection.run(argparse.Namespace(out=output))
            self.assertFalse((output/'report.json').exists())
            self.assertTrue((output/'all-source-seeds-frozen.json').exists())
            self.assertEqual(len(list((output/'colors').glob('*/report.json'))), 12)

    def test_metadata_only_review_binding_and_missing_changed_prerequisite_refusals(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            inputs, options, _ = pack(Path(temp))
            with patch.object(collection.sources, '_source_case', side_effect=AssertionError('no source')), \
                    patch.object(collection.SourceEffectiveColor, 'effective_color', side_effect=AssertionError('no LP')):
                loaded = collection.load_inputs(**options)
            self.assertEqual(loaded['bindings'], inputs['bindings'])
            original = read(options['review'])
            for failure in ('missing_pin', 'changed_bytes', 'missing_producer', 'false_review'):
                args, bad = deepcopy(options), deepcopy(original)
                if failure == 'missing_pin': del args['pins'][str(options['review'])]
                if failure == 'missing_producer': del bad['bindings'][str(collection.ROOT/'probes/source_effective_color.py')]
                if failure == 'false_review': bad['exact_color_dual_certificates_independently_replayed'] = False
                digest = save(options['review'], bad)
                if failure not in ('missing_pin', 'changed_bytes'): args['pins'][str(options['review'])] = digest
                if failure == 'changed_bytes': options['review'].write_text(options['review'].read_text()+' ')
                with self.subTest(failure=failure), self.assertRaises(ValueError): collection.load_inputs(**args)

    def test_phase_producer_change_and_partial_directory_cannot_publish_completion(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp); existing = root/'partial'; existing.mkdir(); keep = existing/'keep'; keep.write_bytes(b'keep')
            with patch.object(collection, 'load_inputs', side_effect=AssertionError('no inputs')), self.assertRaises(ValueError):
                collection.run(argparse.Namespace(out=existing))
            self.assertEqual(keep.read_bytes(), b'keep')
            inputs, _, fixtures = pack(root/'pack'); output = root/'census'; collect = collection.collect_case
            def changed(key, spec, target):
                item = collect(key, spec, target)
                if key == sorted(inputs['cases'])[-1]:
                    file = output/'producers/probes/collect_source_color_seeds.py'; file.write_bytes(file.read_bytes()+b' ')
                return item
            with patch.object(collection, 'load_inputs', return_value=inputs), \
                    patch.object(collection.sources, '_source_case', side_effect=lambda spec: fixtures[spec['key']][0]), \
                    patch.object(collection, 'collect_case', side_effect=changed), \
                    patch.object(collection.SourceEffectiveColor, 'effective_color', side_effect=AssertionError('no LP')), self.assertRaises(ValueError):
                collection.run(argparse.Namespace(out=output))
            self.assertFalse((output/'all-source-seeds-frozen.json').exists())
            self.assertFalse((output/'colors').exists()); self.assertFalse((output/'report.json').exists())


if __name__ == '__main__':
    unittest.main()
