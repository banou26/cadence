import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes.accepted_context_stream import CandidateContextView
from probes.run_opaque_component_trial import completion_failures, opaque_candidate, run
from probes.audit_regression import CASE_KEYS


class OpaqueTrialTests(unittest.TestCase):
    def reports(self):
        return {key: dict(status='complete', regression_detected=False, added_exactness_failed=False,
            added_pixel_occurrences=7, added_nonzero_error=0,
            added_source_anchor_occurrences=2, added_intermediate_occurrences=5)
            for key in CASE_KEYS}

    def test_full_pack_and_exactness_are_separate(self):
        reports = self.reports()
        reports['platform-clean'].update(added_nonzero_error=1, added_exactness_failed=True)
        reports['coast-grain']['regression_detected'] = True
        self.assertEqual(completion_failures(reports), (['coast-grain'], ['platform-clean']))

    def test_missing_scene_rejected(self):
        reports = self.reports()
        del reports['entry-grain']
        with self.assertRaises(ValueError):
            completion_failures(reports)

    def test_exactness_flag_cannot_hide_nonzero(self):
        reports = self.reports()
        reports['desk-clean']['added_nonzero_error'] = 1
        with self.assertRaises(ValueError):
            completion_failures(reports)

    def test_anchor_mass_must_account_for_all_additions(self):
        reports = self.reports()
        reports['desk-clean']['added_intermediate_occurrences'] = 4
        with self.assertRaises(ValueError):
            completion_failures(reports)

    def fixture(self):
        a = SimpleNamespace(proposal=np.ones((1, 3), bool),
            source_rgb=np.full((1, 3, 3), 37, np.float32))
        b = SimpleNamespace(proposal=np.ones((1, 3), bool),
            source_rgb=np.full((1, 3, 3), 91, np.float32))
        view = CandidateContextView(1, 0, 'a', np.array([-1, 0]),
            np.zeros((1, 4, 3), np.float32), np.array([[False, True, False, False]]),
            np.zeros((1, 4, 3), np.float32), np.ones((1, 4), bool))
        return {'a': a, 'b': b}, view

    def test_offscreen_same_art_source_copy_after_accepted_support(self):
        proposals, view = self.fixture()
        result = opaque_candidate(proposals, clean_confirmed=True)(view)
        np.testing.assert_array_equal(result.applied, [[True, False, False, False]])
        np.testing.assert_array_equal(result.image[0, 0], [37, 37, 37])
        np.testing.assert_array_equal(result.image[0, 1:], 0)
        np.testing.assert_array_equal(view.image, 0)

    def test_grain_is_exact_noop(self):
        proposals, view = self.fixture()
        result = opaque_candidate(proposals, clean_confirmed=False)(view)
        self.assertIs(result.image, view.image)
        self.assertIs(result.supported, view.supported)
        self.assertFalse(result.applied.any())

    def test_incomplete_art_or_non_boolean_clean_rejected(self):
        proposals, _ = self.fixture()
        with self.assertRaises(ValueError):
            opaque_candidate({'a': proposals['a']}, clean_confirmed=True)
        with self.assertRaises(ValueError):
            opaque_candidate(proposals, clean_confirmed=1)

    def test_candidate_closure_has_no_referee_or_source_factory(self):
        proposals, view = self.fixture()
        render = opaque_candidate(proposals, clean_confirmed=True)
        self.assertEqual(set(render.__code__.co_freevars), {'proposals', 'clean_confirmed'})
        self.assertFalse(hasattr(view, 'oracle'))
        self.assertFalse(hasattr(view, 'original_rgb'))

    def test_existing_output_refused_before_loading_inputs(self):
        with tempfile.TemporaryDirectory() as directory, patch(
                'probes.run_opaque_component_trial.load_trial_inputs',
                side_effect=AssertionError('must not load or generate anything')):
            with self.assertRaises(ValueError):
                run(SimpleNamespace(out=Path(directory), workers=2))


if __name__ == '__main__':
    unittest.main()
