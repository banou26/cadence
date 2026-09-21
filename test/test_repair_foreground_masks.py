import unittest
from unittest.mock import patch

import numpy as np

import repair_foreground_masks as repair


class AttachedForegroundTests(unittest.TestCase):
    def arrays(self):
        shape = (8, 12)
        return np.zeros(shape, bool), np.ones(shape, bool), np.ones(shape, bool), np.ones(shape, bool)

    def test_attached_nonmatching_component_not_isolated_noise(self):
        raw, here, trusted, matches = self.arrays()
        raw[2:5, 2:5] = True
        matches[3, 5:8] = False
        matches[6, 10] = False
        result, added, candidates = repair.attached_mismatches(raw, here, trusted, matches)
        self.assertEqual(int(added.sum()), 3)
        self.assertEqual(int(candidates.sum()), 4)
        self.assertTrue(result[3, 7])
        self.assertFalse(result[6, 10])
        self.assertTrue(result[raw].all())

    def test_requires_local_mismatch_trust_and_contested_membership(self):
        for excluded in ('here', 'trusted', 'matches'):
            arrays = self.arrays()
            raw, here, trusted, matches = arrays
            raw[3, 3] = True
            matches[3, 4] = False
            {'here': here, 'trusted': trusted, 'matches': matches}[excluded][3, 4] = excluded == 'matches'
            result, added, _ = repair.attached_mismatches(*arrays)
            self.assertFalse(added.any())
            np.testing.assert_array_equal(result, raw)

    def test_no_foreground_seed_means_no_addition(self):
        raw, here, trusted, matches = self.arrays()
        matches[:] = False
        result, added, candidates = repair.attached_mismatches(raw, here, trusted, matches)
        self.assertFalse(result.any())
        self.assertFalse(added.any())
        self.assertTrue(candidates.all())

    def test_diagonal_is_eight_connected_but_matching_gap_blocks_growth(self):
        raw, here, trusted, matches = self.arrays()
        raw[2, 2] = True
        matches[3, 3] = False
        matches[3, 5] = False
        result, _, _ = repair.attached_mismatches(raw, here, trusted, matches)
        self.assertTrue(result[3, 3])
        self.assertFalse(result[3, 5])

    def test_inputs_unchanged_and_outputs_detached(self):
        arrays = self.arrays()
        arrays[0][3, 3] = True
        arrays[3][3, 4] = False
        before = [a.copy() for a in arrays]
        outputs = repair.attached_mismatches(*arrays)
        for output in outputs:
            output[:] = False
        for actual, expected in zip(arrays, before):
            np.testing.assert_array_equal(actual, expected)

    def test_invalid_contract(self):
        arrays = self.arrays()
        for replacement in (np.zeros((1, 1), bool), np.zeros((8, 12), np.uint8)):
            with self.assertRaises(ValueError):
                repair.attached_mismatches(arrays[0], replacement, arrays[2], arrays[3])
        arrays[0][0, 0] = True
        arrays[1][0, 0] = False
        with self.assertRaises(ValueError):
            repair.attached_mismatches(*arrays)

    def test_repair_uses_original_color_local_tolerance_and_existing_cleanup(self):
        raw, here, trusted, _ = self.arrays()
        raw[3, 3] = True
        frame = np.full((*raw.shape, 3), 100 * 257, np.uint16)
        window = frame.astype(np.float32)
        frame[3, 4] = 50 * 257
        frame[6, 10] = 50 * 257
        with patch.object(repair.reconstruct, 'tolerance_of', return_value=np.full(raw.shape, 5.)):
            with patch.object(repair.extract, 'cleaned', side_effect=lambda mask, here: mask.copy()) as cleanup:
                mark, corrected, added, candidates = repair.repair_frame(frame, window, raw, here, trusted)
        self.assertTrue(mark[3, 4])
        self.assertFalse(mark[6, 10])
        self.assertEqual(int(candidates.sum()), 2)
        np.testing.assert_array_equal(mark, corrected)
        cleanup.assert_called_once()
        self.assertEqual(int(added.sum()), 1)


if __name__ == '__main__':
    unittest.main()
