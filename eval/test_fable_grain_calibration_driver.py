"""Controls for the calibration driver's gates, all on a synthetic v3 tree.

One per finding in the driver readiness review, asserting the corrected
behaviour rather than reproducing the old one. No real case file, population
or receipt is read: the whole tree is built in a temporary directory and the
driver's pinned constants are redirected at it.
"""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probes.fable_grain_calibration as driver
from cadence.fable_grain_calibration import EXACT, INSUFFICIENT, MODES, SCORED

CASES = ('toy-clean', 'toy-grain')
GRAIN = ('toy-grain',)


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _scored(predicted, realized, *, samples=40, bad=0, maximum=1.):
    return dict(status=SCORED, predicted_rmse=[predicted]*3, validation_rmse=[realized]*3,
        samples=samples, training_samples=80, maximum_absolute_error=maximum, bad_over_four=bad,
        training_model=dict(second_moment=[predicted**2]*3, samples=80))


def _score_row(index, occurrences, predicted, realized, *, maximum=1., bad=0):
    entry = _scored(predicted, realized, maximum=maximum, bad=bad)
    return dict(group=index, occurrences=occurrences,
        modes={mode: dict(entry) for mode in MODES})


def _population_row(index, occurrences):
    return dict(output_index=index % 121, source_id=0, drawing_id='a', bits=[1 << index, 2],
        exterior=[False, False], occurrences=occurrences, query=[0, 0], held=[0, 0])


class Tree:
    """A minimal but structurally valid v3 tree the driver will accept."""

    def __init__(self, directory, *, rows=None, populations=None, totals=None,
                 receipt=None, protocol='rules\n', bindings=None, extra_leaf=None):
        self.root = Path(directory)
        self.v3 = self.root/'v3'
        self.independent = self.root/'independent'
        (self.v3).mkdir(parents=True)
        (self.independent).mkdir(parents=True)
        self.protocol = self.root/'PROTOCOL.md'
        self.protocol.write_text(protocol)
        rows = rows if rows is not None else [_score_row(index, 10, .3+.02*index, .3)
            for index in range(12)]
        populations = populations if populations is not None else [
            _population_row(index, row['occurrences']) for index, row in enumerate(rows)]
        cases = {}
        population_cases = {}
        for case in CASES:
            folder = self.v3/case
            folder.mkdir()
            # The real v3 tree carries score rows and a population for every
            # one of the twelve, clean included: the clean cases are the
            # zero-noise control, not empty records. An earlier version of this
            # fixture made them empty, which would have hidden a driver that
            # falsely refused the actual tree.
            case_rows = rows
            declared = totals if totals is not None else self._totals(case_rows)
            validation = dict(key=case, status='complete', scores=case_rows, totals=declared)
            (folder/'validation.json').write_text(json.dumps(validation))
            cases[case] = dict(path=str(folder/'validation.json'),
                sha256=_digest(folder/'validation.json'))
            population = dict(key=case, status='all_patterns_and_anchor_geometry_frozen',
                groups=populations, frames=[dict(output_index=index) for index in range(121)],
                totals=dict(eligible=sum(row['occurrences'] for row in populations)),
                spec=dict(key=case))
            (folder/'population.json').write_text(json.dumps(population))
            population_cases[case] = dict(path=str(folder/'population.json'),
                sha256=_digest(folder/'population.json'))
        report = dict(status='complete', cases=cases, population_cases=population_cases)
        (self.v3/'report.json').write_text(json.dumps(report))
        # The receipt binds every leaf the replay saw, which for this fixture is
        # the twelve validations, the twelve populations and one archived leaf
        # standing in for a source, null or contrast file.
        self.leaf = self.root/'archived-source.npz'
        self.leaf.write_bytes(b'archived source bytes')
        bound = {str(self.leaf): _digest(self.leaf)}
        for entry in list(cases.values())+list(population_cases.values()):
            bound[entry['path']] = entry['sha256']
        if extra_leaf is not None:
            bound.update(extra_leaf)
        if bindings is not None:
            bound = bindings
        value = receipt if receipt is not None else dict(status='complete',
            all_bound_files_unchanged=True, all_contrasts_byte_exact=True,
            no_native_candidate_or_admission_threshold=True, bindings=bound,
            cases={case: {} for case in CASES}, run=str(self.v3))
        (self.independent/'report.json').write_text(json.dumps(value))

    @staticmethod
    def _totals(rows):
        result = {}
        for mode in MODES:
            groups, masses = {}, {}
            for row in rows:
                status = row['modes'][mode]['status']
                groups[status] = groups.get(status, 0)+1
                masses[status] = masses.get(status, 0)+row['occurrences']
            result[mode] = dict(group_counts=groups, occurrence_counts=masses)
        return result

    def patches(self):
        return dict(V3=self.v3, INDEPENDENT=self.independent, PROTOCOL=self.protocol,
            CASES=CASES, GRAIN=GRAIN,
            PINNED=dict(v3_report=_digest(self.v3/'report.json'),
                independent_receipt=_digest(self.independent/'report.json'),
                protocol=_digest(self.protocol)),
            PRODUCERS=('probes/fable_grain_calibration.py',))


class DriverGateTests(unittest.TestCase):
    def _run(self, tree, out):
        with mock.patch.multiple(driver, **tree.patches()):
            import argparse
            code = driver.run(argparse.Namespace(out=str(out)))
        return code, json.loads((Path(out)/'report.json').read_text())

    def _tree(self, directory, **kwargs):
        return Tree(directory, **kwargs)

    def test_a_valid_tree_is_accepted_and_published(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            code, report = self._run(tree, Path(directory)/'out')
            self.assertEqual(code, 0, report.get('failed_controls'))
            self.assertTrue(report['published'])
            self.assertEqual(report['status'], 'complete')

    # Finding 1: pins.
    def test_an_unpinned_protocol_root_or_receipt_is_refused_before_reading(self):
        for target in ('protocol', 'v3_report', 'independent_receipt'):
            with tempfile.TemporaryDirectory() as directory:
                tree = self._tree(directory)
                patches = tree.patches()
                patches['PINNED'] = dict(patches['PINNED'], **{target: '0'*64})
                with mock.patch.multiple(driver, **patches):
                    import argparse
                    code = driver.run(argparse.Namespace(out=str(Path(directory)/'out')))
                report = json.loads((Path(directory)/'out'/'report.json').read_text())
                self.assertEqual(code, 1, target)
                self.assertEqual(report['status'], 'refused_before_reading', target)
                self.assertIn(target, report['reason'])
                self.assertFalse(report['published'])

    def test_a_bare_complete_receipt_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory, receipt=dict(status='complete'))
            code, report = self._run(tree, Path(directory)/'out')
            self.assertEqual(code, 1)
            self.assertEqual(report['status'], 'refused_before_reading')
            self.assertFalse(report['published'])

    def test_a_receipt_for_another_run_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            other = dict(status='complete', all_bound_files_unchanged=True,
                all_contrasts_byte_exact=True, no_native_candidate_or_admission_threshold=True,
                cases={case: {} for case in CASES}, run='/somewhere/else')
            (tree.independent/'report.json').write_text(json.dumps(other))
            patches = tree.patches()
            with mock.patch.multiple(driver, **patches):
                import argparse
                code = driver.run(argparse.Namespace(out=str(Path(directory)/'out')))
            self.assertEqual(code, 1)

    # Finding 2: closure and exact rosters.
    def test_an_unexpected_extra_case_is_refused_not_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            report = json.loads((tree.v3/'report.json').read_text())
            report['cases']['surprise-grain'] = dict(path='nowhere', sha256='0'*64)
            (tree.v3/'report.json').write_text(json.dumps(report))
            patches = tree.patches()
            patches['PINNED'] = dict(patches['PINNED'], v3_report=_digest(tree.v3/'report.json'))
            with mock.patch.multiple(driver, **patches):
                import argparse
                code = driver.run(argparse.Namespace(out=str(Path(directory)/'out')))
            saved = json.loads((Path(directory)/'out'/'report.json').read_text())
            self.assertEqual(code, 1)
            self.assertIn('roster', saved['reason'])

    def test_a_declared_producer_that_is_absent_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            patches = tree.patches()
            patches['PRODUCERS'] = ('probes/does_not_exist.py',)
            with mock.patch.multiple(driver, **patches):
                import argparse
                code = driver.run(argparse.Namespace(out=str(Path(directory)/'out')))
            self.assertEqual(code, 1)

    def test_the_closure_lists_the_imported_helpers(self):
        self.assertIn('cadence/fable_grain_keys.py', driver.PRODUCERS)
        self.assertIn('cadence/fable_grain_context.py', driver.PRODUCERS)
        self.assertIn('cadence/fable_grain_calibration.py', driver.PRODUCERS)

    # Finding 3: row binding.
    def test_duplicate_out_of_range_or_swapped_rows_are_refused(self):
        rows = [_score_row(index, 10+index, .3, .3) for index in range(6)]
        variants = dict(
            duplicate=[dict(row, group=0) for row in rows],
            out_of_range=[dict(row, group=99) for row in rows],
            swapped=[dict(row, occurrences=rows[-1-index]['occurrences'])
                for index, row in enumerate(rows)])
        for name, changed in variants.items():
            with tempfile.TemporaryDirectory() as directory:
                populations = [_population_row(index, row['occurrences'])
                    for index, row in enumerate(rows)]
                tree = self._tree(directory, rows=changed, populations=populations,
                    totals=Tree._totals(changed))
                code, report = self._run(tree, Path(directory)/'out')
                self.assertEqual(code, 1, name)
                self.assertFalse(report['published'], name)
                self.assertTrue(any('refused' in str(entry) for entry in report['cases'].values()),
                    name)

    def test_false_producer_status_totals_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [_score_row(index, 10, .3, .3) for index in range(6)]
            wrong = Tree._totals(rows)
            wrong['paired']['group_counts'][SCORED] = 99
            tree = self._tree(directory, rows=rows, totals=wrong)
            code, report = self._run(tree, Path(directory)/'out')
            self.assertEqual(code, 1)
            self.assertFalse(report['published'])

    def test_a_wrong_case_identity_inside_the_validation_file_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            path = tree.v3/'toy-grain'/'validation.json'
            value = json.loads(path.read_text())
            value['key'] = 'somewhere-else'
            path.write_text(json.dumps(value))
            report = json.loads((tree.v3/'report.json').read_text())
            report['cases']['toy-grain']['sha256'] = _digest(path)
            (tree.v3/'report.json').write_text(json.dumps(report))
            patches = tree.patches()
            patches['PINNED'] = dict(patches['PINNED'], v3_report=_digest(tree.v3/'report.json'))
            with mock.patch.multiple(driver, **patches):
                import argparse
                code = driver.run(argparse.Namespace(out=str(Path(directory)/'out')))
            self.assertEqual(code, 1)

    # Finding 4: no search on the held-out partition.
    def test_the_held_out_partition_is_evaluated_but_never_searched(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            _code, report = self._run(tree, Path(directory)/'out')
            self.assertIn('even parity', report['threshold_search'])
            for name, chosen in report['thresholds'].items():
                if chosen is None:
                    continue
                # The held-out cohort carries a tail at the chosen threshold and
                # no threshold of its own.
                self.assertNotIn('threshold', chosen['held_out'], name)
                self.assertNotIn('threshold', chosen['whole_pack'], name)
                self.assertIn('occurrences', chosen['held_out'], name)
        self.assertFalse(hasattr(driver, 'partition_report'))

    # Finding 5: separation is produced, not merely claimed.
    def test_separation_is_actually_recorded_per_case(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            _code, report = self._run(tree, Path(directory)/'out')
            grain = report['cases']['toy-grain']
            self.assertIn('separation', grain)
            for mode in ('fixed_screen', 'wrong_held_offset'):
                self.assertIn(mode, grain['separation'])
                self.assertIn('coincident_classes', grain['separation'][mode])
                self.assertIn('groups', grain['separation'][mode])

    def test_ineligible_and_exact_primary_target_populations_are_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [_score_row(index, 10, .3, .3) for index in range(4)]
            rows[1]['modes']['paired'] = dict(status=INSUFFICIENT, training=0, validation=1)
            rows[2]['modes']['fixed_screen'] = dict(status=EXACT, measured_samples=0,
                predicted_contrast=[0., 0., 0.],
                primary_target_validation=dict(samples=9, bad_over_four=2,
                    maximum_absolute_error=5., validation_rmse=[1., 1., 1.]))
            tree = self._tree(directory, rows=rows, totals=Tree._totals(rows))
            _code, report = self._run(tree, Path(directory)/'out')
            grain = report['cases']['toy-grain']
            self.assertEqual(grain['ineligible']['paired'], dict(groups=1, occurrences=10))
            self.assertEqual(grain['exact_primary_target']['fixed_screen'],
                dict(groups=1, samples=9, bad=2))

    # Finding 6: a failure names itself.
    def test_a_failed_control_names_itself_and_blames_nothing_else(self):
        with tempfile.TemporaryDirectory() as directory:
            # Every group breaches the gate, so no threshold can be chosen.
            rows = [_score_row(index, 10, .3, .3, maximum=5., bad=1) for index in range(6)]
            tree = self._tree(directory, rows=rows, totals=Tree._totals(rows))
            code, report = self._run(tree, Path(directory)/'out')
            self.assertEqual(code, 1)
            self.assertFalse(report['published'])
            self.assertEqual(report['status'], 'complete_but_not_published')
            self.assertTrue(report['failed_controls'])
            self.assertIn('both_thresholds_found', ' '.join(report['failed_controls']))
            # The receipt is complete, so nothing may suggest otherwise.
            self.assertEqual(report['v3_independent_receipt']['status'], 'complete')
            joined = ' '.join(report['limitations'])+' '+str(report['nonpublication_reason'])
            self.assertNotIn('receipt is not complete', joined)
            self.assertIn('failed', report['nonpublication_reason'])

    def test_a_receipt_with_every_flag_but_a_short_case_roster_is_refused(self):
        # Isolates the roster check: the bare-receipt test above is also caught
        # by the required-flags check, so on its own it cannot tell the two
        # apart. This receipt passes every flag and fails only on its roster.
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            short = dict(status='complete', all_bound_files_unchanged=True,
                all_contrasts_byte_exact=True, no_native_candidate_or_admission_threshold=True,
                cases={CASES[0]: {}}, run=str(tree.v3))
            (tree.independent/'report.json').write_text(json.dumps(short))
            patches = tree.patches()
            with mock.patch.multiple(driver, **patches):
                import argparse
                code = driver.run(argparse.Namespace(out=str(Path(directory)/'out')))
            report = json.loads((Path(directory)/'out'/'report.json').read_text())
            self.assertEqual(code, 1)
            self.assertEqual(report['status'], 'refused_before_reading')
            self.assertIn('roster', report['reason'])

    def test_the_threshold_comes_from_the_selection_half_not_the_other_one(self):
        # Isolates finding 4: the two partitions must disagree, or searching
        # the wrong one gives the same answer and nothing can tell.
        with tempfile.TemporaryDirectory() as directory:
            rows = []
            for index in range(12):
                predicted = round(.32+.06*index, 2)
                # Even groups stay well inside the gate at every width; odd
                # groups breach the conservative headroom above 0.5.
                maximum = 1. if index % 2 == 0 else (1. if predicted <= .5 else 3.5)
                rows.append(_score_row(index, 10, predicted, .3, maximum=maximum))
            tree = self._tree(directory, rows=rows, totals=Tree._totals(rows))
            code, report = self._run(tree, Path(directory)/'out')
            self.assertEqual(code, 0, report.get('failed_controls'))
            chosen = report['thresholds']['conservative']
            self.assertIsNotNone(chosen)
            # The even half tolerates the whole grid; the odd half would stop
            # at 0.5. Publishing the odd answer here would be the defect.
            self.assertGreater(chosen['threshold'], .5)
            self.assertEqual(chosen['selection']['maximum'], 1.)
            self.assertGreater(chosen['held_out']['maximum'], 2.)


    def test_all_twelve_populations_are_required_and_clean_cases_carry_rows(self):
        # Astra's 12:21 schema correction: v3 has a population for every case
        # and its clean cases are a zero-noise control with real score rows,
        # not empty records. A driver expecting six populations, or expecting
        # clean cases to be empty, refuses the actual tree.
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            code, report = self._run(tree, Path(directory)/'out')
            self.assertEqual(code, 0, report.get('failed_controls'))
            self.assertGreater(report['cases']['toy-clean']['groups'], 0)
            self.assertFalse(report['cases']['toy-clean']['feeds_threshold_selection'])
            self.assertTrue(report['cases']['toy-grain']['feeds_threshold_selection'])
            # Only the grain cohort reaches the pack.
            self.assertEqual(report['pack_groups'], report['cases']['toy-grain']['groups'])

    def test_a_missing_population_for_a_clean_case_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            value = json.loads((tree.v3/'report.json').read_text())
            del value['population_cases']['toy-clean']
            (tree.v3/'report.json').write_text(json.dumps(value))
            patches = tree.patches()
            patches['PINNED'] = dict(patches['PINNED'], v3_report=_digest(tree.v3/'report.json'))
            with mock.patch.multiple(driver, **patches):
                import argparse
                code = driver.run(argparse.Namespace(out=str(Path(directory)/'out')))
            saved = json.loads((Path(directory)/'out'/'report.json').read_text())
            self.assertEqual(code, 1)
            self.assertIn('population roster', saved['reason'])


    # Finding 2, remaining edge: the receipt's own bindings are the closure.
    def test_a_changed_bound_leaf_is_refused_before_any_score(self):
        # The leaf is a stand-in for a source, null, contrast or geometry file.
        # Hashing only the summaries left every one of these invisible.
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            tree.leaf.write_bytes(b'something else entirely')
            with mock.patch.multiple(driver, **tree.patches()):
                import argparse
                code = driver.run(argparse.Namespace(out=str(Path(directory)/'out')))
            report = json.loads((Path(directory)/'out'/'report.json').read_text())
            self.assertEqual(code, 1)
            self.assertEqual(report['status'], 'refused_before_reading')
            self.assertIn('changed since the independent replay', report['reason'])

    def test_an_absent_bound_leaf_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            tree.leaf.unlink()
            with mock.patch.multiple(driver, **tree.patches()):
                import argparse
                code = driver.run(argparse.Namespace(out=str(Path(directory)/'out')))
            report = json.loads((Path(directory)/'out'/'report.json').read_text())
            self.assertEqual(code, 1)
            self.assertIn('absent', report['reason'])

    def test_a_binding_that_conflicts_with_what_this_run_reads_is_refused(self):
        # The receipt claims one digest for a producer; the file on disk has
        # another. Merging silently would hide exactly that disagreement.
        with tempfile.TemporaryDirectory() as directory:
            producer = str(driver.ROOT/'probes/fable_grain_calibration.py')
            tree = self._tree(directory, extra_leaf={producer: '0'*64})
            with mock.patch.multiple(driver, **tree.patches()):
                import argparse
                code = driver.run(argparse.Namespace(out=str(Path(directory)/'out')))
            report = json.loads((Path(directory)/'out'/'report.json').read_text())
            self.assertEqual(code, 1)
            self.assertIn('changed since the independent replay', report['reason'])

    def test_a_summary_absent_from_the_receipt_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            value = json.loads((tree.independent/'report.json').read_text())
            dropped = [name for name in value['bindings'] if name.endswith('toy-grain/validation.json')]
            for name in dropped:
                del value['bindings'][name]
            (tree.independent/'report.json').write_text(json.dumps(value))
            patches = tree.patches()
            with mock.patch.multiple(driver, **patches):
                import argparse
                code = driver.run(argparse.Namespace(out=str(Path(directory)/'out')))
            report = json.loads((Path(directory)/'out'/'report.json').read_text())
            self.assertEqual(code, 1)
            self.assertIn('not in the independent receipt', report['reason'])

    def test_a_receipt_with_no_bindings_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory, bindings={})
            code, report = self._run(tree, Path(directory)/'out')
            self.assertEqual(code, 1)
            self.assertIn('no bindings', report['reason'])

    def test_the_closure_actually_contains_the_bound_leaves(self):
        with tempfile.TemporaryDirectory() as directory:
            tree = self._tree(directory)
            _code, report = self._run(tree, Path(directory)/'out')
            self.assertIn(str(tree.leaf), report['dependency_graph'])
            self.assertTrue(report['controls']['dependency_graph_unchanged'])
            self.assertGreater(len(report['dependency_graph']), len(CASES)*2)

    def test_the_driver_test_file_is_in_the_declared_producer_list(self):
        # Checked against the real constant: the fixture narrows PRODUCERS, so
        # asserting it through a synthetic run would prove nothing.
        self.assertIn('eval/test_fable_grain_calibration_driver.py', driver.PRODUCERS)

    def test_merge_refuses_a_conflicting_hash(self):
        # Exercised directly: the leaf verification runs first in a full run,
        # so this guard is unreachable there. It covers a file changing
        # between the receipt check and the merge.
        graph = {'/a': 'aa'*32}
        self.assertEqual(driver.merge(dict(graph), '/a', 'aa'*32)['/a'], 'aa'*32)
        driver.merge(graph, '/b', 'bb'*32)
        self.assertEqual(graph['/b'], 'bb'*32)
        with self.assertRaises(driver.Refused) as caught:
            driver.merge(graph, '/a', 'cc'*32)
        self.assertIn('conflicting hash', str(caught.exception))

if __name__ == '__main__':
    unittest.main()
