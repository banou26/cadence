import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.fable_grain_context import (ContextTable, classify_occurrences, collect_context_tables,
    extent, histogram, merge_counts, support_mask)
from probes.audit_v15_scenes import compose


def _observation(source_id, drawing_id, dx, dy, image, background, unoccluded=None):
    matrix = np.eye(3)
    matrix[:2, 2] = [dx, dy]
    unoccluded = np.ones(image.shape[:2], bool) if unoccluded is None else unoccluded
    return SimpleNamespace(source_id=source_id, drawing_id=drawing_id, time=source_id/24., image=image,
        background=background, local_to_screen=matrix, unoccluded=unoccluded)


def _screen(value, shape=(6, 6)):
    return np.full((*shape, 3), value, np.float32)


class ContextTableTests(unittest.TestCase):
    def setUp(self):
        # Canvas 2x2 placed at (1,1) then (2,1) on a 6x6 screen. Background is
        # 10 everywhere except one screen pixel (3,2) that reads 20 in the
        # second original, so texel (1,1) sees two contexts.
        b0, b1 = _screen(10), _screen(10)
        b1[2, 3] = 20
        i0, i1 = _screen(50), _screen(50)
        i1[1, 2] = [255, 50, 50]
        occluded = np.ones((6, 6), bool)
        occluded[1, 1] = False
        self.observations = [_observation(0, 'a', 1, 1, i0, b0, occluded), _observation(3, 'a', 2, 1, i1, b1)]
        self.table = collect_context_tables(self.observations, (2, 2))

    def test_visibility_and_values_land_in_canonical_space(self):
        self.assertEqual(self.table.source_ids, (0, 3))
        self.assertEqual(self.table.translations.tolist(), [[1, 1], [2, 1]])
        self.assertEqual(self.table.visible[0].tolist(), [[False, True], [True, True]])
        self.assertTrue(self.table.visible[1].all())
        self.assertEqual(self.table.background[1, 1, 1].tolist(), [20, 20, 20])
        self.assertEqual(self.table.background[0, 0, 0].tolist(), [0, 0, 0])
        self.assertEqual(self.table.censored.tolist(), [[[False, False], [False, False]],
                                                          [[True, False], [False, False]]])
        self.assertEqual(self.table.observed.tolist(), [[1, 2], [2, 2]])

    def test_count_matches_exact_background_per_texel(self):
        count, censored = self.table.count(_screen(10), (0, 0), unoccluded=np.ones((6, 6), bool))
        self.assertEqual(count[:2, :2].tolist(), [[1, 2], [2, 1]])
        self.assertEqual(int(count.sum()), 6)
        self.assertTrue(censored[0, 0] and not censored[0, 1])
        count, _ = self.table.count(_screen(20), (0, 0), unoccluded=np.ones((6, 6), bool))
        self.assertEqual(count[:2, :2].tolist(), [[0, 0], [0, 1]])

    def test_count_respects_query_visibility_and_extent(self):
        visible = np.ones((6, 6), bool)
        visible[0, 1] = False
        count, _ = self.table.count(_screen(10), (0, 0), unoccluded=visible)
        self.assertEqual(count[0, 1], 0)
        count, _ = self.table.count(_screen(10), (5, 5), unoccluded=np.ones((6, 6), bool))
        self.assertEqual(int(count.sum()), 1)
        count, _ = self.table.count(_screen(10), (9, 9), unoccluded=np.ones((6, 6), bool))
        self.assertEqual(int(count.sum()), 0)

    def test_digest_changes_with_any_stored_value(self):
        reference = self.table.digest()
        image = self.table.image.copy()
        image[1, 0, 0, 2] += 1
        other = ContextTable(self.table.drawing_id, self.table.source_ids, self.table.fingerprints,
            self.table.translations, self.table.visible, self.table.background, image)
        self.assertNotEqual(reference, other.digest())
        self.assertEqual(reference, collect_context_tables(self.observations, (2, 2)).digest())

    def test_refuses_mixed_drawings_and_non_translations(self):
        with self.assertRaises(ValueError):
            collect_context_tables([self.observations[0], _observation(5, 'b', 0, 0, _screen(1), _screen(1))], (2, 2))
        rotated = _observation(7, 'a', 0, 0, _screen(1), _screen(1))
        rotated.local_to_screen = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
        with self.assertRaises(ValueError):
            collect_context_tables([rotated], (2, 2))
        with self.assertRaises(ValueError):
            collect_context_tables([self.observations[1], self.observations[0]], (2, 2))


class SupportMaskTests(unittest.TestCase):
    def test_matches_auditor_compose_known_mask(self):
        rng = np.random.default_rng(3)
        for outside_known in (True, False):
            for translation in ((2, 1), (-1, 3), (7, 7), (-9, -9)):
                supported = rng.random((3, 4)) > .5
                drawing = dict(premultiplied=np.zeros((3, 4, 3), np.float32), alpha=np.zeros((3, 4), np.float32),
                    supported=supported)
                front_a = (rng.random((8, 8)) > .8).astype(np.float32)
                background = np.zeros((8, 8, 3), np.float32)
                _, expected = compose(drawing, translation, background, np.zeros((8, 8, 3), np.float32), front_a, outside_known)
                known, inside, fitted = support_mask(supported, translation, (8, 8), front_a, outside_known)
                self.assertTrue(np.array_equal(known, expected), (outside_known, translation))
                expected_fitted = np.zeros((8, 8), bool)
                selection = extent(translation, (3, 4), (8, 8))
                if selection is not None:
                    expected_fitted[selection[1]] = supported[selection[0]]
                self.assertTrue(np.array_equal(fitted, expected_fitted), (outside_known, translation))
                self.assertTrue(np.array_equal(inside, expected_fitted | inside))

    def test_extent_is_none_when_the_canvas_misses_the_screen(self):
        self.assertIsNone(extent((10, 0), (3, 3), (8, 8)))
        self.assertIsNone(extent((0, -3), (3, 3), (8, 8)))
        local, screen = extent((-1, 6), (3, 3), (8, 8))
        self.assertEqual((local, screen), (np.s_[0:2, 1:3], np.s_[6:8, 0:2]))


class ClassificationTests(unittest.TestCase):
    def test_classes_partition_unknown_pixels(self):
        known_q = np.array([[True, False, False, True]])
        known_s = np.array([[False, True, False, True]])
        query = dict(known=known_q, inside=np.ones((1, 4), bool), fitted=np.array([[True, False, False, True]]),
            count=np.array([[0, 3, 0, 0]], np.int32), censored=np.array([[False, True, False, False]]))
        source = dict(known=known_s, inside=np.array([[False, True, True, True]]), fitted=np.array([[False, True, False, True]]),
            count=np.array([[2, 0, 1, 0]], np.int32), censored=np.zeros((1, 4), bool))
        result = classify_occurrences(query, source)
        self.assertEqual(result['resolvable_no_fit_reliance'], 0)
        self.assertEqual(result['resolvable_fit_reliant_observed_context'], 0)
        self.assertEqual(result['resolvable_fit_reliant_novel_context'], 2)
        self.assertEqual(result['resolvable_uncensored_no_fit_reliance'], 0)
        query['count'] = np.array([[7, 3, 0, 0]], np.int32)
        again = classify_occurrences(query, source)
        self.assertEqual(again['resolvable_fit_reliant_observed_context'], 1)
        self.assertEqual(again['resolvable_fit_reliant_novel_context'], 1)
        source['fitted'] = np.zeros((1, 4), bool)
        self.assertEqual(classify_occurrences(query, source)['resolvable_no_fit_reliance'], 1)
        self.assertEqual(result['unknown'], 3)
        self.assertEqual((result['query_cause_only'], result['source_cause_only'], result['both_causes']), (1, 1, 1))
        self.assertEqual(result['resolvable'], 2)
        self.assertEqual(result['resolvable_uncensored'], 1)
        self.assertEqual(result['query_novel_context'], 1)
        self.assertEqual(result['query_outside_canvas_unknown'], 0)
        self.assertEqual(result['query_count_histogram']['0'], 1)
        self.assertEqual(result['query_count_histogram']['3-4'], 1)
        self.assertEqual(result['resolvable_minimum_count_histogram'], histogram(np.array([2, 3]), np.ones(2, bool)))
        total = merge_counts({}, result)
        merge_counts(total, result)
        self.assertEqual(total['unknown'], 6)
        self.assertEqual(total['query_count_histogram']['0'], 2)


if __name__ == '__main__':
    unittest.main()
