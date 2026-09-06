from fractions import Fraction
import unittest

import numpy as np

from probes.audit_full_battle_export import check_ledger, expected_delta, identity_collapse_candidates
from probes.fill_instance_tracks import fill_masks


class FullBattleExportAuditTests(unittest.TestCase):
    def fixture(self):
        motion = dict(group_names=np.array(["actor"]), observed_position_xy=np.zeros((2,1,2)),
                      desired_position_xy=np.array([[[0.,0.]], [[-6.,0.]]]))
        producer = dict(status="complete", source_fps="24", output_fps="60", output_frames=5,
                        legacy_video_fallback=False, legacy_video_inputs=[], layer_names=["actor"], frame_ledger=[])
        for i in range(5):
            t = min(Fraction(i*24,60), Fraction(1))
            donor = int(t)
            producer["frame_ledger"].append(dict(output=i, source_time=str(t), source=donor,
                renderer="full_shot_layered", legacy_video_fallback=False, layer_active=[True],
                layer_donors=[donor], layer_translations_xy=[expected_delta(motion,0,t,donor).tolist()]))
        return producer,motion

    def test_complete_new_ledger_passes(self):
        producer,motion = self.fixture()
        self.assertEqual(check_ledger(producer,motion)["status"],"passed")

    def test_one_legacy_frame_fails(self):
        producer,motion = self.fixture()
        producer["frame_ledger"][3]["legacy_video_fallback"] = True
        self.assertEqual(check_ledger(producer,motion)["status"],"failed")

    def test_missing_last_frame_fails(self):
        producer,motion = self.fixture()
        producer["frame_ledger"].pop()
        self.assertEqual(check_ledger(producer,motion)["status"],"failed")

    def test_source_timestamp_reset_fails(self):
        producer,motion = self.fixture()
        producer["frame_ledger"][3]["layer_translations_xy"] = [[0.,0.]]
        self.assertEqual(check_ledger(producer,motion)["status"],"failed")

    def test_inactive_zero_is_explicit(self):
        producer,motion = self.fixture()
        producer["frame_ledger"][3].update(layer_active=[False],layer_translations_xy=[[0.,0.]])
        result = check_ledger(producer,motion)
        self.assertEqual(result["status"],"passed")
        self.assertEqual(result["inactive_layer_rows"],1)

    def test_foreign_donor_fails(self):
        producer,motion = self.fixture()
        producer["frame_ledger"][3]["layer_donors"] = [0]
        self.assertEqual(check_ledger(producer,motion)["status"],"failed")

    def test_nonfinite_expected_motion_fails(self):
        producer,motion = self.fixture()
        motion["desired_position_xy"][1,0,0] = np.nan
        self.assertEqual(check_ledger(producer,motion)["status"],"failed")

    def test_identity_raw_comparison_never_exempts_nonzero_layer_motion(self):
        producer,motion = self.fixture()
        for row in producer["frame_ledger"]:
            row["placement_collapsed_to_source_warp"] = True
        rows = identity_collapse_candidates(producer,np.repeat(np.eye(3)[None],2,axis=0))
        self.assertTrue(rows[0]["eligible_for_exact_source_comparison"])
        self.assertFalse(rows[1]["eligible_for_exact_source_comparison"])

    def test_fill_retains_original_and_respects_other_instance(self):
        masks=np.zeros((2,21,21),bool)
        masks[0,4:17,4:17]=True
        masks[0,8:13,8:13]=False
        masks[1,10,10]=True
        result=fill_masks(masks,3)
        self.assertTrue(np.all(result[masks]))
        self.assertTrue(result[0,9,9])
        self.assertFalse(result[0,10,10])

    def test_fill_does_not_invent_empty_instance(self):
        self.assertFalse(fill_masks(np.zeros((2,21,21),bool)).any())


if __name__ == "__main__":
    unittest.main()
