"""No-codec freeze ordering for the source-only derived color treatment."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from probes import probe_v12_endpoint_preserving_color as probe


class EndpointPreservingProbeTests(unittest.TestCase):
    def test_empty_clean_archive_reconstructs_only_declared_independent_bypass(self):
        drawing = dict(supported=np.array([[True, False]]))
        state = np.array([[2, -1]], np.int8)
        actual = probe.incoming_state(drawing, {}, dict(state=state), dict(active=False))
        np.testing.assert_array_equal(actual, state)
        for diagnostics, report in ((dict(state=state), dict(active=True)),
                (dict(state=np.ones_like(state)), dict(active=False)),
                (dict(state=state, color_segment_accepted=np.zeros_like(state, bool)), dict(active=False))):
            with self.assertRaises(ValueError):
                probe.incoming_state(drawing, {}, diagnostics, report)

    def test_archived_noisy_state_is_not_reinferred_from_alpha(self):
        state = np.array([[1, 0, 2, -1]], np.int8)
        self.assertIs(probe.incoming_state({}, dict(state=state), {}, {}), state)

    def check_run(self, corrupt):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('parent', 'reference'):
                (root/name).mkdir()
                (root/name/'all-fits-frozen.json').write_text('{}')
            (root/'producer.py').write_text('test producer\n')
            order = []
            def freeze(parent, reference, out, metadata, old_metadata, checked):
                order.append('freeze-'+out.name)
                out.mkdir()
                candidate = out/'a.npz'
                candidate.write_bytes(b'frozen proposal')
                frozen = dict(imported_files=dict(checked), source_hashes={'0': 'source-hash'},
                    files={'a': dict(path='a.npz', sha256=hashlib.sha256(candidate.read_bytes()).hexdigest())},
                    supplied_context='small fake freeze-order control',
                    drawings={'a': dict(accepted_pixels=1, changed_pixels=1)})
                text = json.dumps(frozen)
                (out/'fit-frozen.json').write_text(text)
                return out.name, {}, frozen, hashlib.sha256(text.encode()).hexdigest()
            def render(case, drawings, binding, out, video):
                self.assertEqual(order[:2], ['freeze-clean', 'freeze-grain'])
                marker = json.loads((root/'output/all-fits-frozen.json').read_text())
                self.assertEqual(set(marker['cases']), {'clean', 'grain'})
                self.assertTrue(marker['all_candidates_fixed_before_any_oracle_scoring'])
                self.assertTrue(video)
                order.append('render-'+case)
                if corrupt:
                    (Path(binding['directory'])/'a.npz').write_bytes(b'changed')
                return dict(evaluation=dict(summaries={}, signal_leakage={}), totals={})
            cases = dict(clean={}, grain={})
            with patch.object(probe, 'ROOT', root), patch.object(probe, 'PRODUCERS', ('producer.py',)), \
                    patch.object(probe, 'verify_pair', return_value=(cases, cases, {})), \
                    patch.object(probe, 'freeze_case', side_effect=freeze), \
                    patch.object(probe, 'render_case', side_effect=render), redirect_stdout(io.StringIO()):
                if corrupt:
                    with self.assertRaisesRegex(ValueError, 'candidate or imported'):
                        probe.run(root/'output', root/'parent', root/'reference', True)
                    self.assertFalse((root/'output/report.json').exists())
                else:
                    probe.run(root/'output', root/'parent', root/'reference', True)
                    self.assertEqual(order, ['freeze-clean', 'freeze-grain', 'render-clean', 'render-grain'])
                    self.assertEqual(json.loads((root/'output/report.json').read_text())['status'], 'complete')

    def test_both_derived_candidates_freeze_before_render(self):
        self.check_run(False)

    def test_postfreeze_mutation_prevents_completed_report(self):
        self.check_run(True)


if __name__ == '__main__':
    unittest.main()
