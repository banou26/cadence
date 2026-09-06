"""Source-only selection controls for the optional SAM 2 video probe."""
import unittest

from probes.probe_semantic_track import select_sources, validate_seed_provenance


class SemanticTrackSourceTests(unittest.TestCase):
    def test_rejected_automatic_seed_retains_original_rejection(self):
        rejected=dict(selected=False,accepted=False,reason='unstable_model_contour',stability=.786)
        report=dict(selected_proposals=[0],proposals=[dict(selected=True,accepted=True),rejected])
        decision=validate_seed_provenance(report,'rejected_automatic_proposal_diagnostic',1)
        self.assertIs(decision,rejected)
        self.assertFalse(decision['selected'])
        self.assertEqual(report['selected_proposals'],[0])
        with self.assertRaisesRegex(ValueError,'not automatically selected'):
            validate_seed_provenance(report,'automatic_motion_selected',1)
        with self.assertRaisesRegex(ValueError,'unselected proposal'):
            validate_seed_provenance(report,'rejected_automatic_proposal_diagnostic',0)

    def test_automatic_provenance_requires_a_real_consistent_proposal_row(self):
        report=dict(selected_proposals=[0],proposals=[dict(selected=True,accepted=True)])
        self.assertEqual(validate_seed_provenance(report,'automatic_motion_selected',0),
                         report['proposals'][0])
        for index in (None,-1,1,True):
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError,'real proposal'):
                    validate_seed_provenance(report,'rejected_automatic_proposal_diagnostic',index)
        with self.assertRaisesRegex(ValueError,'real proposal'):
            validate_seed_provenance(dict(selected_proposals=[1]),'automatic_motion_selected',1)

    def test_native_window_accepts_automatic_observed_seed_context(self):
        self.assertEqual(select_sources(100, 80, 100, 1, 92, list(range(89, 96))), list(range(80, 100)))

    def test_holdout_rejects_seed_that_used_withheld_odd_frames(self):
        with self.assertRaisesRegex(ValueError, 'seed inference used'):
            select_sources(100, 80, 100, 2, 92, list(range(89, 96)))

    def test_stride_is_anchored_to_original_source_indices(self):
        self.assertEqual(select_sources(100, 81, 100, 2, 92, [88, 90, 92, 94, 96]),
                         list(range(82, 100, 2)))

    def test_seed_itself_must_be_in_the_observed_window(self):
        with self.assertRaisesRegex(ValueError, 'seed frame must'):
            select_sources(100, 80, 90, 1, 92, [92])

    def test_invalid_window_rejected(self):
        with self.assertRaisesRegex(ValueError, 'invalid source window'):
            select_sources(100, 80, 101, 1, 92, [92])


if __name__ == '__main__':
    unittest.main()
