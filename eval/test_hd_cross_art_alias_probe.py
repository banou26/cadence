import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes.probe_hd_cross_art_alias import freeze_fits, run_case, verify_frozen


def drawing():
    shape = (2, 3)
    return SimpleNamespace(premultiplied=np.full((*shape, 3), 80, np.float32),
        alpha=np.ones(shape, np.float32), supported=np.ones(shape, bool),
        observation_count=np.full(shape, 3, np.int32), information_ratio=np.ones(shape, np.float32))


def treatments(*, clean=False):
    baseline = {'a': drawing(), 'b': drawing()}
    joint = None if clean else drawing()
    return {name: SimpleNamespace(baseline_drawings=baseline, joint_drawing=joint, drawings=baseline,
        alias_mask=np.zeros((2, 3), bool), diagnostics={'count': np.ones((2, 2, 3), np.int32)},
        report={'noise_energy_factor': budget}) for name, budget in (('budget-0.25', .25), ('budget-1', 1.))}


class CrossArtReviewProbeTests(unittest.TestCase):
    def test_freezes_both_budgets_and_all_candidate_arrays(self):
        inputs = SimpleNamespace(source_ids=(0, 1))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch('probes.probe_hd_cross_art_alias.fit_inputs', return_value=(treatments(), {0: 'x', 1: 'y'}, {})):
                _, frozen, digest = freeze_fits(inputs, out)
            self.assertEqual(frozen['budgets_predeclared'], [.25, 1.])
            self.assertEqual(set(frozen['candidate_files']), {'joint', 'independent-a', 'independent-b'})
            verify_frozen(out, frozen, digest)
            self.assertTrue((out/'budget-1'/'alias-diagnostics.npz').exists())
            self.assertFalse(frozen['truth_used_for_fitting_or_treatment_selection'])

    def test_clean_bypass_does_not_invent_joint_candidate(self):
        inputs = SimpleNamespace(source_ids=(0, 1))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch('probes.probe_hd_cross_art_alias.fit_inputs', return_value=(treatments(clean=True), {0: 'x', 1: 'y'}, {})):
                _, frozen, digest = freeze_fits(inputs, out)
            self.assertNotIn('joint', frozen['candidate_files'])
            verify_frozen(out, frozen, digest)

    def test_frozen_candidate_tampering_is_detected(self):
        inputs = SimpleNamespace(source_ids=(0, 1))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with patch('probes.probe_hd_cross_art_alias.fit_inputs', return_value=(treatments(), {0: 'x', 1: 'y'}, {})):
                _, frozen, digest = freeze_fits(inputs, out)
            (out/'budget-0.25'/'drawing-a.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'selected treatment changed'):
                verify_frozen(out, frozen, digest)

    def test_every_treatment_freezes_before_either_evaluation(self):
        class Case:
            source_ids, drawing_ids, local_shape, name = (0, 1), ('a', 'b'), (2, 3), 'guarded'

            def drawing_id_at_source(self, source):
                return self.drawing_ids[source]

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)/'review'
            evaluated = []

            def evaluate(case, result, manifest, treatment_out, budget, *, video):
                document = json.loads((out/'fits-frozen.json').read_text())
                self.assertEqual(len(document['treatments']), 2)
                self.assertTrue((out/'budget-0.25'/'drawing-a.npz').exists())
                self.assertTrue((out/'budget-1'/'drawing-b.npz').exists())
                self.assertEqual([row['source_id'] for row in manifest], [0, 1])
                evaluated.append(budget)
                return dict(output_summary={}, foreground_summary={}, changes_totals={}, canonical_alias_evaluation={})

            with patch('probes.probe_hd_cross_art_alias.fit_inputs', return_value=(treatments(), {0: 'x', 1: 'y'}, {})), \
                    patch('probes.probe_hd_cross_art_alias.evaluate', side_effect=evaluate):
                report = run_case(Case(), out)
            self.assertEqual(evaluated, [.25, 1.])
            self.assertEqual(report['status'], 'complete')


if __name__ == '__main__':
    unittest.main()
