"""No-codec orchestration checks for the native accepted-only palette experiment."""
from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.endpoint_complexity_prior import fit_endpoint_complexity_prior
from eval.test_local_color_segment import edge_control
from probes import probe_v12_color_segment as probe


class ColorProbeTests(unittest.TestCase):
    def test_actual_freeze_records_accepted_overlay_and_preserves_every_abstention(self):
        conditioned, _, _, _ = edge_control()
        incoming = fit_endpoint_complexity_prior(conditioned)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = SimpleNamespace(original=SimpleNamespace(seen={str(i): f'hash-{i}' for i in range(49)}),
                imported_files={}, conditioned_directory=root/'conditioned', reference_directory=root/'reference',
                supplied_context='analytic control with supplied background and registration', case=object())
            with patch.object(probe, 'import_reference', return_value=inputs), \
                    patch.object(probe, 'replay_reference', return_value={'a': incoming}), \
                    patch.object(probe, 'verify_inputs') as verify, redirect_stdout(io.StringIO()):
                case, drawings, frozen, digest = probe.freeze_case(root/'reference', root/'candidate')
            self.assertIs(case, inputs.case)
            verify.assert_called_once_with(inputs)
            self.assertEqual(digest, hashlib.sha256((root/'candidate/fit-frozen.json').read_bytes()).hexdigest())
            self.assertEqual(frozen['source_hashes'], inputs.original.seen)
            self.assertEqual(frozen['heldout_source_ids'], [])
            self.assertTrue(frozen['all49_fit_inputs'])
            self.assertFalse(frozen['artifact_free_claimed'])
            self.assertEqual(frozen['drawings']['a']['accepted_pixels'], 1)
            with np.load(root/'candidate/diagnostics-a.npz') as arrays:
                accepted = arrays['color_segment_accepted']
                self.assertTrue(np.all(arrays['color_segment_emitted_source_cost'][accepted]
                                       <= arrays['color_segment_source_ceiling'][accepted]))
            for key in ('alpha', 'premultiplied'):
                np.testing.assert_array_equal(getattr(drawings['a'], key)[~accepted],
                                              getattr(incoming.drawing, key)[~accepted])

    def test_freeze_rejects_any_support_change_before_export(self):
        conditioned, _, _, _ = edge_control()
        wrong_support = conditioned.drawing.supported.copy()
        wrong_support[0, 0] = ~wrong_support[0, 0]
        wrong = replace(conditioned, drawing=replace(conditioned.drawing, supported=wrong_support))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(probe, 'import_reference', return_value=object()), \
                    patch.object(probe, 'replay_reference', return_value={'a': conditioned}), \
                    patch.object(probe, 'fit_tiled_color_segment', return_value=wrong), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'measured support'):
                    probe.freeze_case(root/'reference', root/'candidate')
            self.assertFalse((root/'candidate/a.npz').exists())

    def _run_fixture(self, *, alter_candidate=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'producer.py').write_text('frozen test producer\n')
            events, render_bindings = [], []
            def freeze(reference, out):
                events.append('freeze-'+out.name)
                out.mkdir()
                candidate = out/'candidate.npz'
                candidate.write_bytes(('frozen-'+out.name).encode('ascii'))
                frozen = dict(imported_files={}, source_hashes={str(i): f'hash-{i}' for i in range(49)},
                    supplied_context='test fixture only', drawings={'a': dict(accepted_pixels=1, changed_pixels=1)},
                    files={'a': dict(path=candidate.name, sha256=hashlib.sha256(candidate.read_bytes()).hexdigest())})
                text = json.dumps(frozen)
                (out/'fit-frozen.json').write_text(text)
                return out.name, {}, frozen, hashlib.sha256(text.encode()).hexdigest()
            def render(case, drawings, binding, out, *, video):
                self.assertEqual(events[:2], ['freeze-clean', 'freeze-grain'])
                self.assertTrue((root/'output/all-fits-frozen.json').exists())
                events.append('render-'+case)
                render_bindings.append(binding)
                self.assertTrue(video)
                self.assertEqual(binding['heldout_source_ids'], [])
                self.assertEqual(binding['fitting_source_ids'], list(range(49)))
                self.assertEqual(binding['residual_source_ids'], list(range(49)))
                if alter_candidate:
                    (Path(binding['directory'])/'candidate.npz').write_bytes(b'changed after freeze')
                return dict(evaluation=dict(summaries={}, signal_leakage={}), totals={})
            with patch.object(probe, 'ROOT', root), patch.object(probe, 'PRODUCERS', ('producer.py',)), \
                    patch.object(probe, 'freeze_case', side_effect=freeze), \
                    patch.object(probe, 'render_case', side_effect=render), redirect_stdout(io.StringIO()):
                if alter_candidate:
                    with self.assertRaisesRegex(ValueError, 'frozen candidate'):
                        probe.run(root/'output', root/'reference', video=True)
                    self.assertFalse((root/'output/report.json').exists())
                else:
                    probe.run(root/'output', root/'reference', video=True)
                    self.assertEqual(events, ['freeze-clean', 'freeze-grain', 'render-clean', 'render-grain'])
                    result = json.loads((root/'output/report.json').read_text())
                    self.assertEqual(result['status'], 'complete')
                    self.assertTrue(result['all_candidates_fixed_before_oracle'])
                    self.assertFalse(result['automatic_decomposition'])

    def test_both_cases_freeze_before_any_render_or_target_scoring(self):
        self._run_fixture()

    def test_postfreeze_candidate_mutation_prevents_complete_report(self):
        self._run_fixture(alter_candidate=True)


if __name__ == '__main__':
    unittest.main()
