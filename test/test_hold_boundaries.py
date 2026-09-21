import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from hold_boundaries import BaselineTrack, constrain_holds, load_baseline_tracks


def entry(frame, x=0, y=0, width=4, height=4, mask=None):
    return (frame, x, y, width, height,
            np.ones((height, width), bool) if mask is None else mask)


def track(number, states, x=0, width=4):
    return BaselineTrack(number, {frame: entry(frame, x=x, width=width) for frame in states}, states)


class HoldBoundariesTests(unittest.TestCase):
    def test_original_changes_split_a_proposed_long_hold(self):
        baseline = track(7, {0: 0, 1: 0, 2: 1, 3: 1})
        runs, report = constrain_holds([entry(i) for i in range(4)], [[0, 1, 2, 3]], [baseline])
        self.assertEqual(runs, [[0, 1], [2, 3]])
        self.assertEqual(report['baseline_layer'], 7)
        self.assertEqual(report['status'], 'matched')

    def test_reordered_tracks_match_pixels_not_index_or_identifier(self):
        left = track(8, {0: 0, 1: 1})
        right = track(3, {0: 0, 1: 0}, x=20)
        for baselines in ([left, right], [right, left]):
            runs, report = constrain_holds([entry(0, x=20), entry(1, x=20)], [[0, 1]], baselines)
            self.assertEqual(runs, [[0, 1]])
            self.assertEqual(report['baseline_layer'], 3)

    def test_added_frame_cannot_bridge_previous_drawings(self):
        baseline = track(4, {14: 0, 16: 1})
        runs, report = constrain_holds([entry(i) for i in (14, 15, 16)], [[14, 15, 16]], [baseline])
        self.assertEqual(runs, [[14], [15], [16]])
        self.assertEqual(report['new_visibility_frames'], [15])

    def test_gap_separates_even_same_saved_state(self):
        baseline = track(1, {0: 0, 1: 0, 3: 0, 4: 0})
        runs, _ = constrain_holds([entry(i) for i in (0, 1, 3, 4)], [[0, 1, 3, 4]], [baseline])
        self.assertEqual(runs, [[0, 1], [3, 4]])

    def test_reused_state_cannot_skip_intervening_drawing(self):
        baseline = track(1, {0: 0, 1: 1, 2: 0})
        runs, _ = constrain_holds([entry(i) for i in (0, 2)], [[0, 2]], [baseline])
        self.assertEqual(runs, [[0], [2]])

    def test_existing_candidate_boundary_is_never_joined(self):
        baseline = track(1, {0: 0, 1: 0, 2: 0, 3: 0})
        runs, _ = constrain_holds([entry(i) for i in range(4)], [[0], [1, 2], [3]], [baseline])
        self.assertEqual(runs, [[0], [1, 2], [3]])

    def test_new_visibility_at_both_edges_remains_source_frame_local(self):
        baseline = track(1, {2: 0, 3: 0})
        runs, report = constrain_holds([entry(i) for i in range(6)], [list(range(6))], [baseline])
        self.assertEqual(runs, [[0], [1], [2, 3], [4], [5]])
        self.assertEqual(report['new_visibility_frames'], [0, 1, 4, 5])

    def test_touching_boxes_without_mask_overlap_do_not_match(self):
        first = np.zeros((4, 4), bool)
        first[:, :2] = True
        second = ~first
        baseline = BaselineTrack(1, {i: entry(i, mask=first) for i in range(2)}, {0: 0, 1: 0})
        runs, report = constrain_holds([entry(i, mask=second) for i in range(2)], [[0, 1]], [baseline])
        self.assertEqual(runs, [[0], [1]])
        self.assertEqual(report['status'], 'unmatched')

    def test_merged_characters_are_refused_even_when_one_is_smaller(self):
        large = track(1, {0: 0, 1: 0}, width=20)
        small = track(2, {0: 0, 1: 1}, x=20, width=2)
        runs, report = constrain_holds([entry(i, width=22) for i in range(2)], [[0, 1]], [large, small])
        self.assertEqual(runs, [[0], [1]])
        self.assertEqual(report['status'], 'ambiguous')
        self.assertIsNone(report['baseline_layer'])

    def test_identity_switch_across_time_is_ambiguous(self):
        first = track(1, {0: 0, 1: 0})
        second = track(2, {2: 0, 3: 0}, x=20)
        entries = [entry(0), entry(1), entry(2, x=20), entry(3, x=20)]
        runs, report = constrain_holds(entries, [[0, 1, 2, 3]], [first, second])
        self.assertEqual(runs, [[0], [1], [2], [3]])
        self.assertEqual(report['status'], 'ambiguous')

    def test_unrelated_character_boundary_is_not_imposed(self):
        own = track(4, {0: 0, 1: 0, 2: 0})
        unrelated = track(2, {0: 0, 1: 1, 2: 2}, x=40)
        runs, _ = constrain_holds([entry(i) for i in range(3)], [[0, 1, 2]], [unrelated, own])
        self.assertEqual(runs, [[0, 1, 2]])

    def test_partial_overlap_below_identity_threshold_falls_back(self):
        baseline = track(1, {0: 0, 1: 0}, width=20)
        runs, report = constrain_holds([entry(i, width=4) for i in range(2)], [[0, 1]], [baseline])
        self.assertEqual(runs, [[0], [1]])
        self.assertEqual(report['status'], 'unmatched')

    def test_no_reference_tracks_does_not_certify_holds(self):
        runs, report = constrain_holds([entry(0), entry(1)], [[0, 1]], [])
        self.assertEqual(runs, [[0], [1]])
        self.assertTrue(report['singleton_fallback'])
        json.dumps(report)

    def test_growing_mask_keeps_clear_identity(self):
        baseline = track(1, {0: 0, 1: 0})
        runs, report = constrain_holds([entry(i, width=5) for i in range(2)], [[0, 1]], [baseline])
        self.assertEqual(runs, [[0, 1]])
        self.assertEqual(report['status'], 'matched')

    def test_invalid_run_partitions_and_duplicate_entries_fail(self):
        entries = [entry(0), entry(1)]
        for runs in ([[0]], [[0, 0, 1]], [[1, 0]], [[0], [], [1]], [[0, 1, 2]], [[False, 1]]):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                constrain_holds(entries, runs, [])
        with self.assertRaisesRegex(ValueError, 'one entry'):
            constrain_holds([entry(0), entry(0)], [[0]], [])

    def test_duplicate_reference_identity_fails(self):
        baseline = track(1, {0: 0})
        with self.assertRaisesRegex(ValueError, 'unique'):
            constrain_holds([entry(0)], [[0]], [baseline, baseline])

    def test_input_masks_and_runs_are_not_modified(self):
        baseline = track(1, {0: 0, 1: 1})
        entries, proposed = [entry(0), entry(1)], [[0, 1]]
        copies = [e[5].copy() for e in entries]
        constrain_holds(entries, proposed, [baseline])
        self.assertEqual(proposed, [[0, 1]])
        for before, after in zip(copies, entries):
            np.testing.assert_array_equal(before, after[5])


class BaselineReaderTests(unittest.TestCase):
    def test_flat_rgba_states_are_placed_and_clipped(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            state = np.full((3, 4, 4), 65535, np.uint16)
            state[0, 0, 3] = 0
            self.assertTrue(cv2.imwrite(str(root / 'drawing.png'), state))
            manifest = dict(size=[5, 4], frames=3, layers=[dict(layer=9, states=1,
                files=['drawing.png'], placements=[dict(frame=0, state=0, x=1, y=1),
                                                  dict(frame=2, state=0, x=-2, y=0)])])
            (root / 'layers.json').write_text(json.dumps(manifest))
            loaded = load_baseline_tracks(root)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].layer, 9)
            self.assertEqual(loaded[0].states, {0: 0, 2: 0})
            self.assertEqual(loaded[0].entries[0][:5], (0, 1, 1, 4, 3))
            self.assertEqual(loaded[0].entries[2][:5], (2, 0, 0, 2, 3))
            self.assertEqual(int(loaded[0].entries[0][5].sum()), 11)
            self.assertEqual(int(loaded[0].entries[2][5].sum()), 6)

    def test_missing_alpha_is_rejected(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertTrue(cv2.imwrite(str(root / 'drawing.png'), np.zeros((3, 4, 3), np.uint8)))
            manifest = dict(size=[5, 4], frames=1, layers=[dict(layer=1, states=1,
                files=['drawing.png'], placements=[dict(frame=0, state=0, x=0, y=0)])])
            (root / 'layers.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'RGBA'):
                load_baseline_tracks(root)


if __name__ == '__main__':
    unittest.main()
