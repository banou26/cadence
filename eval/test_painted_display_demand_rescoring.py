import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_clean_display_demand_scoring import complete_pack, save, toy
from probes import rescore_painted_display_demands as rescore
from probes import score_clean_display_demands as previous
from probes.regression_profile_stage import read, sha
from probes.run_null_component_regression import merge_bindings, producer_bindings


def toy_scores(root, *, clean=True):
    spec, _, _ = toy(root/'inputs', clean=clean)
    item = previous.score_case(spec['key'], spec, root/'previous')
    report = read(item['path'])
    roles = {art: {role: dict(path=str(Path(item['path']).parent/row['path']), sha256=row['sha256'])
        for role, row in values.items()} for art, values in report['files'].items()}
    return dict(spec, previous=roles, previous_case=item, paint_provenance='independent synthetic recurrence receipt')


def applicability_fixture(root):
    path = root/'applicability/report.json'
    path.parent.mkdir(parents=True)
    bindings = {}
    names = ('probes/painted_display_envelope.py', 'eval/test_painted_display_envelope.py',
        'probes/painted_display_envelope_protocol.md', 'eval/hd_drawing_fixture.py', 'eval/hd_entry_fixture.py',
        'eval/multiscene_fixture.py', 'eval/regression_fixture.py', 'eval/inverse_drawing_fixture.py',
        'probes/clean_display_envelope.py', 'probes/contrast_linear_bounds.py')
    for name in names:
        bindings[str(rescore.ROOT/name)] = sha(rescore.ROOT/name)
    for name in ('test_review.py', 'README.md'):
        target = path.parent/name
        target.write_text('synthetic unit-test independent receipt fixture\n')
        bindings[str(target)] = sha(target)
    report = dict(status='complete_independent_painted_envelope_applicability_review',
        helper=str(rescore.ROOT/names[0]), helper_sha256=bindings[str(rescore.ROOT/names[0])],
        test_sha256=bindings[str(rescore.ROOT/names[1])], protocol_sha256=bindings[str(rescore.ROOT/names[2])],
        bindings=bindings, findings=[], uniform_paint_depth=128, helper_maximum_paint_depth=4096,
        paint_step_error_exact=str(rescore.PAINT_STEP_ERROR),
        static_depths=dict(_artwork=64, _platform_art=42, _desk_art=35, _coast_art=23, _forest_art=45, _courtyard_art=34),
        static_palette_maxima=dict(_artwork=248, _platform_art=229, _desk_art=226, _coast_art=224, _forest_art=239, _courtyard_art=224))
    for name in ('all_bound_files_unchanged', 'recurrence_rounding_bound_independently_verified',
            'actual_painter_operations_compared_on_synthetic_masks',
            'widened_premultiplied_box_and_clipped_zero_background_verified', 'exact_witness_actual_box_verified',
            'operation_error_budgets_preserved_through_maximum_depth', 'clean_and_recurrence_provenance_refusal_verified',
            'static_depth_and_palette_independently_reviewed', 'old_p255_box_valid_for_bound_current_target_code',
            'palette_cap_is_applicability_only'):
        report[name] = True
    for name in ('general_helper_palette_prior', 'actual_target_array_access', 'actual_source_render_access',
            'actual_population_lp_access', 'native_admission', 'artifact_free_claim'):
        report[name] = False
    save(path, report)
    return path


def score_pack(root):
    directory, context_review, options = complete_pack(root/'pack')
    inputs = previous.load_inputs(directory, context_review, **options)
    scores = root/'scores'
    with patch.object(previous, 'load_inputs', return_value=inputs):
        report = previous.run(argparse.Namespace(out=scores))
    design = read(scores/'suite-design.json')
    pins = {str(scores/name): sha(scores/name) for name in ('report.json', 'suite-design.json')}
    proof = root/'proof/report.json'
    proof.parent.mkdir()
    frozen_path = proof.parent/'inputs-frozen.json'
    policy = dict(schema='independent_clean_display_score_certificates_v1')
    bound = merge_bindings(inputs['bindings'], report['output_bindings'], pins,
        producer_bindings(scores, design['scoring_producers']))
    save(frozen_path, dict(status='all12_bound_before_any_independent_score_proof', policy=policy,
        scores=str(scores), score_report_sha256=sha(scores/'report.json'),
        score_design_sha256=sha(scores/'suite-design.json'), bindings=bound, reviewer_snapshots={}))
    cases = {}
    for key, item in report['cases'].items():
        detail = read(item['path'])
        target = proof.parent/(key+'.json')
        digest = save(target, dict(status='all_frozen_requests_independently_verified', key=key,
            summaries=detail['summaries'], source_inequalities_rebuilt=True, exact_witnesses_checked=True,
            exact_dual_objective_certificates_checked=True, native_endpoint_mapping_checked=True,
            all_failures_retained=True, lp_access=False, target_render_access=False, error_array_access=False))
        cases[key] = dict(path=target.name, sha256=digest)
    bound = merge_bindings(bound, {str(frozen_path): sha(frozen_path)},
        {str(proof.parent/row['path']): row['sha256'] for row in cases.values()})
    save(proof, dict(status='complete_independent_clean_display_score_review', policy=policy,
        scores=str(scores), score_report_sha256=sha(scores/'report.json'),
        score_design_sha256=sha(scores/'suite-design.json'), inputs_frozen_sha256=sha(frozen_path),
        bindings=bound, cases=cases, totals=report['totals'], all_twelve_cases_checked=True,
        all_frozen_requests_checked=True, all_bound_files_unchanged=True,
        lp_access=False, target_render_access=False, error_array_access=False, native_admission=False))
    applicability = applicability_fixture(root)
    return scores, proof, applicability, dict(score_pins=pins,
        proof_pins={str(proof): sha(proof), str(frozen_path): sha(frozen_path)},
        applicability_pins={str(applicability): sha(applicability)}, source_inputs=inputs)


class PaintedDemandRescoringTests(unittest.TestCase):
    def test_all_exact_requests_old_bits_uniform_depth_and_weighted_comparisons(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            spec = toy_scores(Path(temp))
            with patch.object(rescore, 'PaintedCleanDisplayFamily', wraps=rescore.PaintedCleanDisplayFamily) as constructor:
                arrays, detail = rescore.score_art(spec, 'a')
            self.assertEqual(constructor.call_count, 2)
            self.assertTrue(all(call.args[4] == 128 for call in constructor.call_args_list))
            self.assertEqual(detail['requests'], 3)
            with np.load(spec['previous']['a']['arrays']['path'], allow_pickle=False) as old:
                for key in rescore.PREVIOUS_FIELDS:
                    self.assertEqual(arrays['previous_'+key].tobytes(), old[key].tobytes())
            self.assertEqual(sum(v['occurrences'] for v in detail['comparisons'].values()), 23)
            self.assertEqual(sum(v['original_occurrences'] for v in detail['comparisons'].values()), 3)
            self.assertEqual(detail['comparisons']['singleton_preserved']['occurrences'], 5)
            self.assertFalse(arrays['stored_native_feasibility_verified'].any())
            self.assertTrue(all(row['envelope']['paint_depth'] == 128 for row in detail['records']))

    def test_empty_and_solver_failures_are_retained_not_filtered_by_old_success(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            spec = toy_scores(Path(temp))
            with patch('probes.contrast_linear_bounds.linprog', side_effect=RuntimeError('test unavailable solve')):
                arrays, detail = rescore.score_art(spec, 'a')
            np.testing.assert_array_equal(arrays['outcome'], [1, 1, 0])
            self.assertEqual(detail['requests'], 3)
            self.assertEqual(detail['totals']['solver_failure']['occurrences'], 12)
            self.assertEqual(detail['comparisons']['singleton_lost']['occurrences'], 5)
            self.assertFalse(arrays['finite_bounds'].any())

    def test_grain_and_empty_art_have_no_new_family_construction(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            spec = toy_scores(Path(temp), clean=False)
            with patch.object(rescore, 'PaintedCleanDisplayFamily', side_effect=AssertionError('no grain solve')):
                arrays, detail = rescore.score_art(spec, 'a')
            self.assertEqual(arrays['lower'].shape, (0, 3))
            self.assertEqual(detail['families_constructed'], 0)

    def test_all_comparison_and_interval_categories_are_explicit(self):
        def record(lo, hi, singleton=False, color=20, finite=True):
            return dict(lower=np.full(3, lo, np.float32), upper=np.full(3, hi, np.float32),
                finite_bounds=finite, display_singleton=singleton, rgb8=np.full(3, color, np.uint8))
        old = record(10, 30)
        cases = ((record(10, 30), 'equal'), (record(11, 29), 'new_inside_old'),
            (record(9, 31), 'old_inside_new'), (record(0, 20), 'overlap'),
            (record(31, 40), 'disjoint'), (record(0, 0, finite=False), 'unavailable'))
        for new, relation in cases:
            self.assertEqual(rescore.INTERVALS[rescore._comparison(old, new)['interval_relation']], relation)
        single = record(20, 20, True)
        for before, after, name in ((old, old, 'neither_singleton'), (old, single, 'singleton_gained'),
                (single, old, 'singleton_lost'), (single, single, 'singleton_preserved'),
                (single, record(21, 21, True, 21), 'singleton_conflict')):
            self.assertEqual(rescore.COMPARISONS[rescore._comparison(before, after)['comparison']], name)

    def test_old_identity_change_refuses_before_any_new_solve(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            spec = toy_scores(Path(temp))
            role = spec['previous']['a']['arrays']
            with np.load(role['path'], allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            arrays['background_bits'][0, 0] ^= 1
            np.savez_compressed(role['path'], **arrays)
            role['sha256'] = sha(role['path'])
            with patch.object(rescore, 'PaintedCleanDisplayFamily', side_effect=AssertionError('no solve')), self.assertRaises(ValueError):
                rescore.score_art(spec, 'a')

    def test_rebound_new_reports_comparison_mass_depth_and_old_bits_refuse(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            spec = toy_scores(root)
            item = rescore.score_case(spec['key'], spec, root/'new')
            rescore.verify_outputs(item, spec)
            path = Path(item['path'])
            original = read(path)
            detail_path, array_path = path.parent/'scores-a.json', path.parent/'scores-a.npz'
            detail = read(detail_path)
            with np.load(array_path, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in archive.files}
            for mutation in ('depth', 'palette', 'comparison', 'mass', 'previous_bits', 'placeholder', 'summary'):
                report, changed, data = deepcopy(original), deepcopy(detail), {k: v.copy() for k, v in arrays.items()}
                if mutation == 'depth': changed['records'][0]['envelope']['paint_depth'] = 64
                elif mutation == 'palette': changed['records'][0]['envelope']['palette_prior_assumed'] = True
                elif mutation == 'comparison': changed['records'][0]['comparison'] = 'singleton_gained'
                elif mutation == 'mass': changed['records'][0]['original_occurrences'] += 1
                elif mutation == 'previous_bits': data['previous_lower'].view(np.uint32)[0, 0] ^= 1
                elif mutation == 'placeholder': data['lower'][2] = 1
                else: changed['comparisons']['singleton_preserved']['occurrences'] += 1
                np.savez_compressed(array_path, **data)
                report['files']['a']['arrays']['sha256'] = sha(array_path)
                report['files']['a']['report']['sha256'] = save(detail_path, changed)
                rebound = dict(item, sha256=save(path, report))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    rescore.verify_outputs(rebound, spec)

    def test_all12_metadata_closure_no_native_reads_and_freeze_before_solving(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            scores, proof, applicability, options = score_pack(root)
            actual_load = np.load
            def only_analytic(path, *args, **kwargs):
                self.assertNotIn('/maps/', str(path))
                self.assertNotIn('current-', str(path))
                return actual_load(path, *args, **kwargs)
            with patch.object(rescore.np, 'load', side_effect=only_analytic), \
                    patch('eval.regression_fixture.make_regression_case', side_effect=AssertionError('no fixture')), \
                    patch.object(rescore, 'PaintedCleanDisplayFamily', side_effect=AssertionError('no new solve')):
                inputs = rescore.load_inputs(scores, proof, applicability, **options)
            output, construct = root/'rescore', rescore.PaintedCleanDisplayFamily
            def after_freeze(*args):
                frozen = read(output/'suite-design.json')
                self.assertEqual(len(frozen['cases']), 12)
                self.assertEqual(frozen['policy']['paint_depth'], 128)
                self.assertEqual(args[4], 128)
                return construct(*args)
            with patch.object(rescore, 'load_inputs', return_value=inputs), \
                    patch.object(rescore, 'PaintedCleanDisplayFamily', side_effect=after_freeze):
                report = rescore.run(argparse.Namespace(out=output))
            self.assertEqual(len(report['cases']), 12)
            self.assertEqual(report['previous_totals'], read(scores/'report.json')['totals'])
            self.assertEqual(sum(v['requests'] for v in report['totals'].values()),
                sum(v['requests'] for v in report['previous_totals'].values()))
            self.assertFalse(report['native_admission'])

    def test_missing_changed_or_rebound_independent_prerequisites_refuse(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            scores, proof, applicability, options = score_pack(root)
            original, original_proof = read(applicability), read(proof)
            for mutation in ('missing_pin', 'changed', 'wrong_depth', 'missing_code', 'palette_prior', 'source_access', 'old_proof'):
                current, app = deepcopy(options), deepcopy(original)
                save(proof, original_proof)
                if mutation == 'missing_pin': current['applicability_pins'] = {}
                elif mutation == 'wrong_depth': app['uniform_paint_depth'] = 64
                elif mutation == 'missing_code': del app['bindings'][str(rescore.ROOT/'eval/hd_entry_fixture.py')]
                elif mutation == 'palette_prior': app['general_helper_palette_prior'] = True
                elif mutation == 'source_access': app['actual_source_render_access'] = True
                elif mutation == 'old_proof':
                    changed = deepcopy(original_proof); changed['all_frozen_requests_checked'] = False
                    current['proof_pins'][str(proof)] = save(proof, changed)
                digest = save(applicability, app)
                if mutation not in ('changed', 'missing_pin'):
                    current['applicability_pins'][str(applicability)] = digest
                if mutation == 'changed': applicability.write_text(applicability.read_text()+' ')
                with self.subTest(mutation=mutation), patch.object(rescore, 'PaintedCleanDisplayFamily', side_effect=AssertionError('no solve')), \
                        self.assertRaises(ValueError):
                    rescore.load_inputs(scores, proof, applicability, **current)

    def test_partial_preservation_and_final_prerequisite_rehash(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            keep = root/'partial/keep'; keep.parent.mkdir(); keep.write_bytes(b'preserved')
            with patch.object(rescore, 'load_inputs', side_effect=AssertionError('no read')), self.assertRaises(ValueError):
                rescore.run(argparse.Namespace(out=keep.parent))
            self.assertEqual(keep.read_bytes(), b'preserved')
            scores, proof, applicability, options = score_pack(root/'pack')
            inputs = rescore.load_inputs(scores, proof, applicability, **options)
            output, score_case = root/'rescore', rescore.score_case
            def changed(key, spec, target):
                value = score_case(key, spec, target)
                if key == sorted(inputs['cases'])[-1]:
                    applicability.write_text(applicability.read_text()+' ')
                return value
            with patch.object(rescore, 'load_inputs', return_value=inputs), \
                    patch.object(rescore, 'score_case', side_effect=changed), self.assertRaises(ValueError):
                rescore.run(argparse.Namespace(out=output))
            self.assertFalse((output/'report.json').exists())
            self.assertEqual(len(list((output/'cases').glob('*/report.json'))), 12)


if __name__ == '__main__':
    unittest.main()
