"""Tiny all12 receipt graphs; no actual accepted/source/query loader runs."""
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
from pathlib import Path
import shutil
import unittest
from unittest.mock import Mock, patch

import numpy as np

from probes import paired_mean_trial_inputs as subject


SPEC = importlib.util.spec_from_file_location('_paired_original_fixture',
    subject.SOURCE_REVIEWER/'test_review.py')
fixture_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixture_module)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fixture_module.atomic_json(path, value)
    return subject.sha(path)


class PairedMeanTrialInputTests(unittest.TestCase):
    def setUp(self):
        self.source = fixture_module.OriginalMeanReviewTests()
        self.source.setUp()
        self.addCleanup(self.source.doCleanups)
        with redirect_stdout(io.StringIO()):
            self.source.build()
            self.source.run_review()
        self.root = self.source.root
        self.inputs = self.source.inputs
        self.v3 = self.root/'v3'
        self.independent = self.root/'v3-independent/report.json'
        self.calibration = self.root/'calibration/report.json'
        self.ready = self.root/'calibration-readiness/report.json'
        self.protocol = subject.ROOT/'work/fable/GRAIN_CALIBRATION_PROTOCOL.md'
        self.pins = {}
        self.setup_calibration()
        self.addCleanup(patch.stopall)
        patch.object(subject, 'V3_PINS', self.v3_pins).start()
        patch.object(subject, 'V3_INDEPENDENT', self.independent).start()
        self.add_role('source_pack', self.source.pack_out/'report.json')
        self.add_role('source_review', self.source.out/'report.json')
        self.add_role('source_readiness', self.source.readiness)
        self.add_role('calibration', self.calibration)
        self.add_role('calibration_freeze', self.calibration.parent/'inputs-frozen.json')
        self.add_role('calibration_readiness', self.ready)
        self.add_role('calibration_protocol', self.protocol)
        self.loader = Mock(return_value=self.inputs)

    def add_role(self, role, path):
        self.pins[role] = dict(path=str(path), sha256=subject.sha(path))

    def setup_calibration(self):
        leaf = self.v3/'source-proof.txt'
        leaf.parent.mkdir(); leaf.write_text('tiny source proof')
        base = {str(leaf): subject.sha(leaf)}
        population_cases, cases, outputs, frozen, calibration_cases = {}, {}, {}, {}, {}
        for key, row in sorted(self.inputs['cases'].items()):
            fit, roster = row[7], row[1]['source_roster']
            directory = self.v3/key
            directory.mkdir()
            geometry = directory/'geometry.npz'
            geometry.write_bytes(b'headers are not opened by this loader')
            population = dict(status='all_patterns_and_anchor_geometry_frozen', key=key,
                policy=subject.V3_POLICY, source_hashes=fit['source_hashes'],
                source_roster=[roster[str(i)] for i in range(49)],
                spec=dict(key=key, source_hashes=fit['source_hashes'],
                    fixture_kwargs=fit['fixture_kwargs'], condition=fit['condition'],
                    outside_known=fit['outside_known']),
                frames=[dict(output_index=i) for i in range(121)], groups=[dict(occurrences=3)],
                totals=dict(eligible=3), geometry=dict(path=geometry.name, sha256=subject.sha(geometry)))
            path = directory/'population.json'
            digest = write(path, population)
            frozen.update({str(path): digest, str(geometry): subject.sha(geometry)})
            population_cases[key] = dict(path=str(path), sha256=digest,
                geometry_path=str(geometry), geometry_sha256=subject.sha(geometry))
            validation = directory/'validation.json'
            validation.write_text('This is intentionally not JSON: do not parse the large score document.')
            outputs[str(validation)] = subject.sha(validation)
            cases[key] = dict(path=str(validation), sha256=subject.sha(validation))
            calibration_cases[key] = dict(case=key, frames=121, groups=1, population_groups=1,
                rows_bound=1, eligible=3, occurrences=3, training_moment_violations=0,
                feeds_threshold_selection=fit['condition'] == 'grain')
        report = dict(status='complete', policy=subject.V3_POLICY, cases=cases,
            population_cases=population_cases, bindings=base, frozen_files=frozen,
            output_files=outputs, execution_checkpoint_files=base,
            all12_patterns_frozen_before_any_contrasts=True, native_candidate_rendered=False,
            all_bound_files_unchanged=True)
        root_path = self.v3/'report.json'
        write(root_path, report)
        independent_bindings = subject.merge_bindings(base, frozen, outputs,
            {str(root_path): subject.sha(root_path)})
        independent = dict(status='complete', run=str(self.v3),
            all_bound_files_unchanged=True, all_contrasts_byte_exact=True,
            no_native_candidate_or_admission_threshold=True,
            cases={key: dict(group_count=1) for key in cases}, bindings=independent_bindings)
        write(self.independent, independent)
        self.v3_pins = dict(v3_report=subject.sha(root_path),
            independent_receipt=subject.sha(self.independent), protocol=subject.sha(self.protocol))
        producers = {str(subject.ROOT/name): subject.sha(subject.ROOT/name)
            for name in subject.calibration_driver.PRODUCERS}
        producers[str(self.protocol)] = subject.sha(self.protocol)
        graph = subject.merge_bindings(independent_bindings, producers,
            {str(self.independent): subject.sha(self.independent)})
        receipt = dict(sha256=subject.sha(self.independent), cases=12, status='complete',
            bindings=independent_bindings, binding_count=len(independent_bindings),
            all_bound_files_unchanged=True, all_contrasts_byte_exact=True)
        self.calibration_value = dict(schema='fable_grain_calibration_v2', status='complete',
            published=True, failed_controls=[], nonpublication_reason=None,
            protocol=str(self.protocol), pinned=self.v3_pins, dependency_graph=graph, recheck=graph,
            v3_independent_receipt=receipt, cases=calibration_cases, candidate_rendered=False,
            controls={name: True for name in ('all_cases_read', 'dependency_graph_unchanged',
                'receipt_unchanged', 'no_training_moment_violations', 'both_thresholds_found')},
            grid=list(subject.calibration_driver.GRID), pack_groups=6, pack_occurrences=18,
            selection_groups=6, held_out_groups=0,
            thresholds=dict(conservative=dict(threshold=.3, required_headroom=2.),
                permissive=dict(threshold=.4, required_headroom=1.)))
        self.frozen_value = dict(v3=str(self.v3), protocol=str(self.protocol), pinned=self.v3_pins,
            dependency_graph=graph, v3_independent_receipt=receipt)
        write(self.calibration, self.calibration_value)
        write(self.calibration.parent/'inputs-frozen.json', self.frozen_value)
        snapshot_root = self.ready.parent/'reviewed-producers'
        for name in producers:
            target = snapshot_root/Path(name).relative_to(subject.ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(name, target)
        own = {}
        for name in ('test_review.py', 'README.md'):
            target = self.ready.parent/name
            target.write_text('synthetic review producer')
            own[str(target)] = subject.sha(target)
        self.ready_value = dict(schema='opus_calibration_driver_independent_readiness_v2',
            status='complete', verdict='no_current_pinned_input_blocker',
            findings_blocking_current_pinned_run=[], actual_population_access=False,
            native_execution=False, actual_calibration_execution=False, original_or_query_execution=False,
            archived_error_array_access=False, producer_bindings=producers, review_bindings=own,
            snapshot_root=str(snapshot_root), declared_input_pins_checked_in_code_not_actual_population=self.v3_pins,
            controls={name: True for name in subject.READINESS_CONTROLS})
        write(self.ready, self.ready_value)

    def load(self):
        with redirect_stdout(io.StringIO()):
            return subject.load_trial_inputs(self.pins, accepted_loader=self.loader)

    def repin(self, role, value):
        path = Path(self.pins[role]['path'])
        write(path, value)
        self.add_role(role, path)

    def test_complete_graph_and_one_accepted_load_without_source_arrays_or_scores(self):
        original_read = subject.read
        def guarded(path):
            self.assertNotEqual(Path(path).name, 'validation.json')
            return original_read(path)
        with patch.object(subject, 'read', side_effect=guarded), patch.object(np, 'load', side_effect=AssertionError('no array decode')):
            result = self.load()
        self.loader.assert_called_once_with()
        self.assertEqual(set(result['source_cases']), set(self.inputs['cases']))
        self.assertEqual(set(result['populations']), set(self.inputs['cases']))
        self.assertEqual(set(result['validations']), set(self.inputs['cases']))
        self.assertEqual(result['policies'], dict(conservative=dict(threshold=.3), permissive=dict(threshold=.4)))
        self.assertIs(result['references'], self.inputs['references'])
        subject.verify_files(result['bindings'])
        self.assertTrue(subject.NEW_PRODUCERS <= set(result['producers']))

    def test_missing_invalid_aliased_or_wrong_pin_refuses_before_accepted(self):
        original = deepcopy(self.pins)
        bad = []
        value = deepcopy(original); del value['source_review']; bad.append(value)
        value = deepcopy(original); value['source_pack']['sha256'] = '0'*64; bad.append(value)
        value = deepcopy(original); value['source_pack']['path'] = 'relative.json'; bad.append(value)
        value = deepcopy(original); value['source_review'] = value['source_pack']; bad.append(value)
        for value in bad:
            self.pins = value
            with self.subTest(value=value), self.assertRaises(ValueError): self.load()
        self.loader.assert_not_called()

    def test_failed_calibration_readiness_cannot_be_a_bare_complete_receipt(self):
        original = deepcopy(self.ready_value)
        for field, value in (('verdict', 'blocked'), ('findings_blocking_current_pinned_run', ['F2']),
                ('producer_bindings', {}), ('controls', {}), ('actual_population_access', True)):
            changed = deepcopy(original); changed[field] = value
            self.repin('calibration_readiness', changed)
            with self.subTest(field=field), self.assertRaises(ValueError): self.load()
        self.loader.assert_not_called()

    def test_missing_or_changed_calibration_readiness_snapshot_refuses(self):
        path = Path(self.ready_value['snapshot_root'])/'probes/fable_grain_calibration.py'
        path.write_text('modified')
        with self.assertRaises(ValueError): self.load()
        self.loader.assert_not_called()

    def test_incomplete_original_review_refuses_before_any_new_source_access(self):
        original = subject.read(self.source.out/'report.json')
        for field, value in (('original_count', 587), ('all24_artwork_archives_verified', False),
                ('cases', {}), ('status', 'partial')):
            changed = deepcopy(original); changed[field] = value
            self.repin('source_review', changed)
            with self.subTest(field=field), self.assertRaises(ValueError): self.load()

    def test_source_archive_mutation_and_missing_source_snapshot_refuse(self):
        path = self.source.pack_out/'cases/coast-clean/a.npz'
        before = path.read_bytes(); path.write_bytes(b'changed')
        with self.assertRaises(ValueError): self.load()
        path.write_bytes(before)
        path = self.source.pack_out/'producers/probes/paired_mean_sources.py'
        path.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)): self.load()

    def test_independent_original_proof_full_graph_cannot_drop_a_case(self):
        value = subject.read(self.source.out/'report.json')
        del value['bindings'][str(self.source.out/'coast-clean.json')]
        self.repin('source_review', value)
        with self.assertRaises(ValueError): self.load()

    def test_work_reviewer_is_verified_before_compile_and_never_uses_bytecode_cache(self):
        import importlib.machinery
        with patch.object(importlib.machinery.SourceFileLoader, 'exec_module', side_effect=AssertionError('no cached code')):
            self.load()
        value = subject.read(self.source.out/'report.json')
        del value['bindings'][str(subject.SOURCE_REVIEWER/'review.py')]
        self.repin('source_review', value)
        with patch.object(subject.importlib.util, 'module_from_spec', side_effect=AssertionError('before verification')):
            with self.assertRaisesRegex(ValueError, 'reviewer producers'): self.load()

    def test_failed_unpublished_or_mutated_calibration_refuses(self):
        original = deepcopy(self.calibration_value)
        for field, value in (('published', False), ('status', 'complete_but_not_published'),
                ('candidate_rendered', True), ('failed_controls', ['failed']), ('cases', {})):
            changed = deepcopy(original); changed[field] = value
            self.repin('calibration', changed)
            with self.subTest(field=field), self.assertRaises(ValueError): self.load()

    def test_missing_independent_v3_leaf_cannot_be_rebound_into_a_complete_calibration(self):
        value = deepcopy(self.calibration_value)
        missing = str(self.v3/'source-proof.txt')
        del value['dependency_graph'][missing]
        value['recheck'] = deepcopy(value['dependency_graph'])
        self.repin('calibration', value)
        frozen = deepcopy(self.frozen_value); frozen['dependency_graph'] = value['dependency_graph']
        write(self.calibration.parent/'inputs-frozen.json', frozen)
        self.add_role('calibration_freeze', self.calibration.parent/'inputs-frozen.json')
        with self.assertRaisesRegex(ValueError, 'independent V3 leaf'): self.load()

    def test_group_counts_and_thresholds_are_not_selected_by_loader(self):
        original = deepcopy(self.calibration_value)
        changes = []
        value = deepcopy(original); value['cases']['coast-grain']['rows_bound'] = 0; changes.append(value)
        value = deepcopy(original); value['cases']['coast-clean']['feeds_threshold_selection'] = True; changes.append(value)
        value = deepcopy(original); value['thresholds']['permissive']['threshold'] = float('nan'); changes.append(value)
        value = deepcopy(original); value['thresholds']['conservative']['threshold'] = .4
        value['thresholds']['permissive']['threshold'] = .3; changes.append(value)
        value = deepcopy(original); value['thresholds']['permissive']['threshold'] = True; changes.append(value)
        value = deepcopy(original); value['thresholds']['permissive']['required_headroom'] = True; changes.append(value)
        value = deepcopy(original); value['grid'][value['grid'].index(1.)] = True; changes.append(value)
        for value in changes:
            if not np.isfinite(value['thresholds']['permissive']['threshold']):
                value['thresholds']['permissive']['threshold'] = -1
            self.repin('calibration', value)
            with self.subTest(value=value['thresholds']), self.assertRaises(ValueError): self.load()

    def test_independent_source_artwork_proof_cannot_be_rebound_to_different_arrays(self):
        path = self.source.out/'coast-clean.json'
        proof = subject.read(path)
        proof['artworks']['a']['array_hashes']['image'] = '0'*64
        digest = write(path, proof)
        report = subject.read(self.source.out/'report.json')
        report['bindings'][str(path)] = digest
        report['cases']['coast-clean']['sha256'] = digest
        self.repin('source_review', report)
        with self.assertRaisesRegex(ValueError, 'artwork/archive'): self.load()

    def test_calibration_freeze_is_not_discovered_or_rebound_from_current_bytes(self):
        value = dict(self.frozen_value, frozen_at=123)
        write(self.calibration.parent/'inputs-frozen.json', value)
        with self.assertRaises(ValueError): self.load()
        self.loader.assert_not_called()

    def test_final_closure_rechecks_early_input_mutation(self):
        original = subject._calibration
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            Path(next(iter(self.inputs['bindings']))).write_text('changed late')
            return result
        with patch.object(subject, '_calibration', side_effect=changed), self.assertRaises(ValueError): self.load()


if __name__ == '__main__':
    unittest.main()
