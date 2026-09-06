import json
from pathlib import Path
import tempfile
import unittest

from eval.color_line_fixture import make_color_line_case
from probes.probe_contextual_color_transfer import run_case


class ContextualTransferProbeTests(unittest.TestCase):
    def test_truth_is_inaccessible_until_predictions_freeze(self):
        case = make_color_line_case(noise='shared_bgr', background='weak')
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'case'

            class GuardedCase:
                name, training, heldout = case.name, case.training, case.heldout

                @property
                def truth(self):
                    if not (out/'frozen.json').exists() or not (out/'predictions.npz').exists():
                        raise AssertionError('truth accessed before candidate freeze')
                    return case.truth

            report = run_case(GuardedCase(), out)
            frozen = json.loads((out/'frozen.json').read_text())
            self.assertEqual(frozen['fit']['training_source_ids'], list(case.training.source_ids))
            self.assertFalse(set(frozen['fit']['training_source_ids']) & set(case.heldout.source_ids))
            clean = report['summaries']['heldout']['context_gls_alpha']
            policy = report['same_donor_noise_summaries']['heldout']['context_gls_alpha']
            self.assertGreater(clean['maximum_error'], 4)
            self.assertLess(policy['maximum_error'], .01)
            self.assertEqual(clean['supported'], policy['supported'])
            self.assertEqual(clean['unknown'], policy['unknown'])

    def test_constant_context_coverage_is_not_recovered_alpha(self):
        case = make_color_line_case(noise='none', background='constant')
        with tempfile.TemporaryDirectory() as directory:
            report = run_case(case, Path(directory)/'case')
        held = report['summaries']['heldout']
        self.assertEqual(held['gls']['supported'], 0)
        self.assertEqual(held['context_gls_alpha']['maximum_error'], 0)
        self.assertEqual(held['context_gls_alpha']['unknown'], 0)
        novel = report['summaries']['novel']['context_gls_alpha']
        self.assertGreater(novel['maximum_error'], 80)
        self.assertEqual(novel['unknown'], 36)
        self.assertFalse(novel['within_tolerance'])

    def test_noise_reference_does_not_hide_novel_context_art_error(self):
        case = make_color_line_case(noise='shared_bgr', background='varying')
        with tempfile.TemporaryDirectory() as directory:
            report = run_case(case, Path(directory)/'case')
        score = report['same_donor_noise_summaries']['novel']['context_gls_alpha']
        self.assertGreater(score['maximum_error'], 100)
        self.assertGreater(score['pixels_over_tolerance'], 400)
        self.assertEqual(score['unknown'], 36)


if __name__ == '__main__':
    unittest.main()
