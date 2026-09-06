"""Independent heldout observations and phase-changing queries for inverse recovery."""
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import InverseConfig
from eval.inverse_drawing_fixture import make_inverse_drawing_suite
from probes.probe_inverse_drawing import evaluate_sample, fit_partition, run_case


class InverseProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = make_inverse_drawing_suite()[1]
        cls.drawings = fit_partition(cls.case.recovery_input, InverseConfig())

    def test_solver_receives_training_only_not_heldout_or_truth(self):
        captured = []

        def capture(observations, shape, **kwargs):
            captured.extend(obs.source_id for obs in observations)
            return None

        with patch('probes.probe_inverse_drawing.fit_drawing', side_effect=capture):
            fit_partition(self.case.recovery_input, InverseConfig())
        self.assertEqual(set(captured), set(self.case.recovery_input.source_ids))
        self.assertFalse(set(captured) & set(self.case.heldout.source_ids))

    def test_heldout_source_colors_reconstruct_without_target_color_input(self):
        total = 0
        for obs in self.case.heldout.observations:
            drawing = self.drawings[obs.drawing_id]
            sample = drawing.render(obs.local_to_screen, obs.image.shape[:2], require_complete=False)
            predicted = sample.premultiplied + (1 - sample.alpha[..., None]) * obs.background
            tested = sample.supported & obs.unoccluded
            self.assertGreater(int(tested.sum()), 100)
            self.assertLess(float(np.abs(predicted - obs.image)[tested].max()), .01)
            total += int(tested.sum())
        self.assertGreater(total, 10000)

    def test_unseen_fractional_sampling_phases_preserve_recovered_ink(self):
        for time in (.117, .283, .45, .817, 1.383, 1.717):
            context = self.case.truth.layers_at(time)
            drawing = self.drawings[context.drawing_id]
            candidate, supported = evaluate_sample(drawing, context)
            truth = self.case.truth.render(time)
            self.assertLess(float(np.abs(candidate - truth)[supported].max()), .01)

    def test_thin_and_translucent_art_are_recovered_not_discarded(self):
        for name, drawing in self.drawings.items():
            truth = self.case.truth
            for selected in (truth.thin_appendage[name], truth.translucent[name]):
                self.assertTrue(drawing.supported[selected].all())
                self.assertLess(float(np.abs(drawing.alpha - truth.alpha[name])[selected].max()), 1e-4)
                self.assertLess(float(np.abs(drawing.premultiplied - truth.premultiplied[name])[selected].max()), .01)
            self.assertFalse(drawing.supported[truth.never_observed_foreground[name]].any())

    def test_evaluation_target_pixels_cannot_affect_candidate_render(self):
        context = self.case.truth.layers_at(.45)
        drawing = self.drawings[context.drawing_id]
        original, known = evaluate_sample(drawing, context)
        poisoned = replace(context, target_premultiplied=np.full_like(context.target_premultiplied, 255),
                           target_alpha=np.zeros_like(context.target_alpha))
        candidate, candidate_known = evaluate_sample(drawing, poisoned)
        np.testing.assert_array_equal(candidate, original)
        np.testing.assert_array_equal(candidate_known, known)

    def _gate_report(self, *, converged=True, rank='full_rank'):
        # These are real fitted class instances, but status and score overrides
        # deliberately isolate acceptance logic, not reconstruction quality.
        drawings = {}
        for name, drawing in self.drawings.items():
            report = deepcopy(drawing.report)
            report['solver']['converged'] = True
            report['global_observability']['status'] = 'full_rank'
            drawings[name] = replace(drawing, report=report)
        first = next(iter(drawings))
        drawings[first].report['solver']['converged'] = converged
        drawings[first].report['global_observability']['status'] = rank

        def accepted_score(reference, candidate, known, *, tolerance):
            pixels = int(known.size)
            return dict(pixels=pixels, known_pixels=pixels, unknown_pixels=0,
                        maximum_known_error=0., mean_known_error=0., pixels_over_tolerance=0,
                        tolerance=tolerance, reconstruction_complete=True, within_declared_tolerance=True)

        config = InverseConfig()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with (patch('probes.probe_inverse_drawing.fit_partition', return_value=drawings) as fit,
                  patch('probes.probe_inverse_drawing.reconstruction_score', side_effect=accepted_score) as score,
                  patch('probes.probe_inverse_drawing._tile', return_value=np.zeros((4, 4, 3), np.uint8)),
                  patch('probes.probe_inverse_drawing._video') as video,
                  redirect_stdout(io.StringIO())):
                report, panels = run_case(self.case, out, config)
            fit.assert_called_once_with(self.case.recovery_input, config)
            video.assert_not_called()
            self.assertEqual(len(panels), 121)
            expected_scores = 2 * (len(self.case.recovery_input.observations) + len(self.case.heldout.observations)) + 121
            self.assertEqual(score.call_count, expected_scores)
            persisted = json.loads((out / 'report.json').read_text())
        self.assertTrue(report['output_summary']['all_frames_accepted'])
        for partition in report['partitions'].values():
            self.assertTrue(partition['measurement_summary']['all_frames_accepted'])
            self.assertTrue(partition['clean_reference_summary']['all_frames_accepted'])
        self.assertEqual(persisted['conditional_recovery_accepted'], report['conditional_recovery_accepted'])
        return report

    def test_gate_accepts_converged_full_rank_when_every_score_passes(self):
        report = self._gate_report()
        self.assertTrue(report['conditional_recovery_accepted'])

    def test_gate_rejects_one_rank_deficient_drawing_despite_passing_scores(self):
        report = self._gate_report(rank='rank_deficient')
        self.assertFalse(report['conditional_recovery_accepted'])

    def test_gate_rejects_one_unconverged_drawing_despite_passing_scores(self):
        report = self._gate_report(converged=False)
        self.assertFalse(report['conditional_recovery_accepted'])


if __name__ == '__main__':
    unittest.main()
