from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadence.contextual_buckets import fit_contextual_buckets
from cadence.inverse_drawing import CompositeObservation
from probes.audit_occupancy_graph import array_sha
from probes.audit_singleton_context_regression import completion_failures, verified_singleton_fill
from probes.regression_profile_stage import sha


class SingletonNativeAuditTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.image = np.full((2, 3, 3), 17, np.float32)
        self.background = np.full_like(self.image, 10)
        self.known = np.zeros((2, 3), bool)
        self.known[0, 0] = True
        self.error = np.zeros_like(self.known, dtype=np.float32)
        visible = np.ones_like(self.known)
        observation = CompositeObservation(0, 'a', 0., self.image,
            self.background, np.eye(3), visible)
        self.evidence = fit_contextual_buckets([observation], self.known.shape,
            candidate_mask=visible, zero_noise_confirmed=True,
            zero_noise_provenance='independent clean unit fixture', minimum_views=2)
        self.row = dict(output_index=0, source_id=0, drawing_id='a', query_translation=[0., 0.],
            current_sha256=array_sha(self.image), support_sha256=array_sha(self.known),
            baseline_sha256=array_sha(self.image), baseline_support_sha256=array_sha(self.known))
        target = self.directory/'map.npz'
        np.savez_compressed(target, error=self.error, known=self.known)
        self.row['error_map'] = dict(path=target.name, sha256=sha(target))

    def fill(self, **changes):
        args = dict(index=0, source_id=0, identity='a', position=np.zeros(2), accepted=self.image,
            accepted_known=self.known, baseline=self.image, baseline_known=self.known,
            reference_row=self.row, reference_path=self.directory/'report.json',
            accepted_error=self.error, buckets=self.evidence, background=self.background,
            visibility=np.ones_like(self.known), clean_confirmed=True,
            clean_provenance=self.evidence.zero_noise_provenance)
        args.update(changes)
        return verified_singleton_fill(**args)

    def test_singleton_fills_after_accepted_frame_and_map_verification(self):
        self.assertFalse(self.evidence.query(self.background, np.eye(3),
            unoccluded=np.ones_like(self.known)).supported.any())
        result = self.fill()
        self.assertTrue(result.supported.all())
        self.assertTrue(np.array_equal(result.applied, ~self.known))
        self.assertEqual(result.image.tobytes(), self.image.tobytes())
        self.assertEqual(self.evidence.minimum_views, 2)

    def test_changed_accepted_rgb_prevents_extra_query(self):
        changed = self.image.copy()
        changed[1, 1] += 1
        with patch('probes.audit_singleton_context_regression.overlay_singleton_context') as overlay:
            with self.assertRaisesRegex(ValueError, 'replay differs'):
                self.fill(accepted=changed)
            overlay.assert_not_called()

    def test_changed_accepted_map_prevents_extra_query(self):
        changed = self.error.copy()
        changed[1, 1] = 1
        with patch('probes.audit_singleton_context_regression.overlay_singleton_context') as overlay:
            with self.assertRaisesRegex(ValueError, 'full error/support map'):
                self.fill(accepted_error=changed)
            overlay.assert_not_called()

    def test_changed_source_art_or_geometry_prevents_extra_query(self):
        for changes in (dict(source_id=1), dict(identity='b'), dict(position=np.array([1., 0.]))):
            with self.subTest(changes=changes), patch(
                    'probes.audit_singleton_context_regression.overlay_singleton_context') as overlay:
                with self.assertRaisesRegex(ValueError, 'replay differs'):
                    self.fill(**changes)
                overlay.assert_not_called()

    def test_disabled_clean_contract_keeps_full_output_exact(self):
        result = self.fill(clean_confirmed=False, clean_provenance=None)
        self.assertFalse(result.applied.any())
        self.assertEqual(result.image.tobytes(), self.image.tobytes())
        self.assertEqual(result.supported.tobytes(), self.known.tobytes())

    def test_unseen_query_context_remains_unsupported(self):
        changed = np.nextafter(self.background, np.float32(np.inf))
        result = self.fill(background=changed)
        self.assertFalse(result.applied.any())
        self.assertEqual(result.supported.tobytes(), self.known.tobytes())

    def test_visibility_excludes_unresolved_pixel(self):
        visible = np.ones_like(self.known)
        visible[1, 1] = False
        result = self.fill(visibility=visible)
        self.assertFalse(result.supported[1, 1])
        self.assertFalse(result.applied[0, 0])
        self.assertEqual(result.image[0, 0].tobytes(), self.image[0, 0].tobytes())

    def test_no_nonzero_added_error_is_hidden_by_four_code_gate(self):
        reports = dict(clean=dict(regression_detected=False, context_exactness_failed=True,
            context_added_nonzero_error=1), grain=dict(regression_detected=False,
            context_exactness_failed=False, context_added_nonzero_error=0))
        self.assertEqual(completion_failures(reports), ([], ['clean']))
        reports['clean']['context_exactness_failed'] = False
        with self.assertRaisesRegex(ValueError, 'exactness status'):
            completion_failures(reports)

    def test_standing_regressions_remain_separate(self):
        self.assertEqual(completion_failures(dict(grain=dict(regression_detected=True,
            context_exactness_failed=False, context_added_nonzero_error=0))), (['grain'], []))


if __name__ == '__main__':
    unittest.main()
