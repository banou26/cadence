"""Export-only normalization, frozen-field import and no-codec resume controls."""
from contextlib import redirect_stdout
from dataclasses import replace
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import InverseDrawing
from probes import resume_v12_candidate_export as probe


def sources():
    return {str(i): sha256(str(i).encode()).hexdigest() for i in range(49)}


class CandidateExportResumeTests(unittest.TestCase):
    def test_normalization_is_exact_complete_and_does_not_edit_json_mapping(self):
        original = sources()
        before = json.dumps(original)
        normalized = probe.source_ids_for_runtime(original)
        self.assertEqual(list(normalized), list(range(49)))
        self.assertEqual(normalized[0], original['0'])
        self.assertEqual(json.dumps(original), before)
        self.assertEqual(probe.source_ids_for_runtime(normalized), normalized)
        for key in ('00', '+0', '0.0', False, .5):
            changed = dict(original)
            changed[key] = changed.pop('0')
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe.source_ids_for_runtime(changed)
        collision = dict(original)
        collision[0] = original['0']
        with self.assertRaises(ValueError):
            probe.source_ids_for_runtime(collision)
        with self.assertRaises(ValueError):
            probe.source_ids_for_runtime({key: value for key, value in original.items() if key != '48'})

    def test_import_replaces_every_frozen_array_and_report_but_retains_identity_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = InverseDrawing('a', np.zeros((1, 2, 3), np.float32), np.zeros((1, 2), np.float32),
                np.ones((1, 2), bool), np.full((1, 2), 12, np.int64), np.full((1, 2), .1, np.float32),
                True, dict(original='metadata'))
            baselines = dict(a=base, b=replace(base, drawing_id='b'))
            metadata = dict(files={}, drawings={}, source_hashes=sources())
            for identity in baselines:
                values = {key: getattr(baselines[identity], key).copy() for key in probe.ARRAYS}
                values['alpha'][:] = .4
                values['premultiplied'][:] = [10, 20, 30]
                path = root/(identity+'.npz')
                np.savez_compressed(path, **values)
                metadata['files'][identity] = dict(path=path.name, sha256=probe._hash_file(path))
                metadata['drawings'][identity] = dict(drawing=dict(drawing_id=identity, shape=[1, 2], selected='frozen'))
            (root/'fit-frozen.json').write_text('{}')
            inputs = SimpleNamespace(baseline=baselines, binding=dict(source_hashes=sources()),
                case='case', imported_files={})
            with patch.object(probe, 'import_reference', return_value=inputs), patch.object(probe, 'verify_inputs'):
                case, actual, _, ids = probe.load_case(root, root/'reference', metadata, {})
            self.assertEqual(case, 'case')
            self.assertEqual(list(ids), list(range(49)))
            for identity, drawing in actual.items():
                self.assertEqual(drawing.drawing_id, identity)
                self.assertTrue(drawing.outside_known)
                self.assertEqual(drawing.report, metadata['drawings'][identity]['drawing'])
                self.assertIsNot(drawing.report, metadata['drawings'][identity]['drawing'])
                np.testing.assert_array_equal(drawing.alpha, np.float32(.4))
                np.testing.assert_array_equal(drawing.premultiplied[0, 0], [10, 20, 30])
                for key in ('supported', 'observation_count', 'information_ratio'):
                    np.testing.assert_array_equal(getattr(drawing, key), getattr(baselines[identity], key))
                self.assertFalse(drawing.alpha.flags.writeable)
                np.testing.assert_array_equal(baselines[identity].alpha, 0)

    def test_failed_review_is_preserved_without_overwriting_a_completed_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'review').mkdir()
            (root/'review/partial.bin').write_bytes(b'original failed bytes')
            report = probe.preserve_incomplete_review(root)
            self.assertFalse((root/'review').exists())
            self.assertEqual((root/'review-failed-source-id-import/partial.bin').read_bytes(), b'original failed bytes')
            self.assertEqual(report['deleted_files'], 0)
            (root/'review').mkdir()
            (root/'review/render-frozen.json').write_text('{}')
            with self.assertRaises(ValueError):
                probe.preserve_incomplete_review(root)

    def run_control(self, *, corrupt=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, reference = root/'run', root/'reference'
            run.mkdir()
            reference.mkdir()
            (root/'producer.py').write_text('original producer\n')
            marker = dict(producers={'producer.py': probe._hash_file(root/'producer.py')})
            (run/'all-fits-frozen.json').write_text(json.dumps(marker))
            (reference/'all-fits-frozen.json').write_text('{}')
            original_marker = (run/'all-fits-frozen.json').read_bytes()
            metadata = {}
            for name in ('clean', 'grain'):
                (run/name).mkdir()
                (run/name/'candidate.npz').write_bytes(b'original candidate')
                metadata[name] = dict(supplied_context='test', drawings={'a': dict(accepted_pixels=1, changed_pixels=1)})
            (run/'clean/review').mkdir()
            order = []
            def load(directory, reference, metadata, checked):
                order.append('load-'+directory.name)
                path = directory/'candidate.npz'
                files = dict(checked, **{str(path): probe._hash_file(path)})
                return directory.name, {}, files, probe.source_ids_for_runtime(sources())
            def render(case, drawings, binding, out, video):
                self.assertEqual(order[:2], ['load-clean', 'load-grain'])
                self.assertTrue((run/'export-frozen.json').exists())
                self.assertTrue((run/'clean/review-failed-source-id-import').is_dir())
                self.assertEqual(list(binding['source_hashes']), list(range(49)))
                self.assertTrue(video)
                self.assertEqual((run/'all-fits-frozen.json').read_bytes(), original_marker)
                order.append('render-'+case)
                out.mkdir()
                (out/'report.json').write_text('{}')
                if corrupt:
                    (out.parent/'candidate.npz').write_bytes(b'mutated')
                return dict(evaluation=dict(summaries={}, signal_leakage={}), totals={}, output_frames=121, output_rate=60)
            with patch.object(probe, 'ROOT', root), patch.object(probe, 'EXPORT_PRODUCERS', ()), \
                    patch.object(probe, 'verify_pair', return_value=(metadata, metadata, {})), \
                    patch.object(probe, 'load_case', side_effect=load), patch.object(probe, 'render_case', side_effect=render), \
                    redirect_stdout(io.StringIO()):
                if corrupt:
                    with self.assertRaisesRegex(ValueError, 'evidence changed'):
                        probe.run(run, reference)
                    self.assertFalse((run/'report.json').exists())
                else:
                    probe.run(run, reference)
                    report = json.loads((run/'report.json').read_text())
                    self.assertEqual(report['status'], 'complete')
                    self.assertEqual(report['producers'], marker['producers'])
                    self.assertFalse(report['candidate_arrays_rewritten'])
                    self.assertEqual(order, ['load-clean', 'load-grain', 'render-clean', 'render-grain'])
                self.assertEqual((run/'all-fits-frozen.json').read_bytes(), original_marker)

    def test_all_cases_and_export_dependencies_bind_before_render(self):
        self.run_control()

    def test_mutated_candidate_never_gets_completed_top_report(self):
        self.run_control(corrupt=True)


if __name__ == '__main__':
    unittest.main()
