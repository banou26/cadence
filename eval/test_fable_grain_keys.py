import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.fable_grain_context import collect_context_tables
from cadence.fable_grain_keys import (available, context_bitsets, exterior_mask, group_rows, key_of)


def _observation(source_id, drawing_id, dx, dy, image, background, unoccluded=None):
    matrix = np.eye(3)
    matrix[:2, 2] = [dx, dy]
    unoccluded = np.ones(image.shape[:2], bool) if unoccluded is None else unoccluded
    return SimpleNamespace(source_id=source_id, drawing_id=drawing_id, time=source_id/24.,
        image=image, background=background, local_to_screen=matrix, unoccluded=unoccluded)


def _screen(value, shape=(6, 6)):
    return np.full((*shape, 3), value, np.float32)


class BitsetTests(unittest.TestCase):
    def setUp(self):
        # Two originals of drawing 'a' at (1,1) and (2,1), both over a flat
        # background of 10 except one pixel of the second at 20.
        b0, b1 = _screen(10), _screen(10)
        b1[2, 3] = 20
        i0, i1 = _screen(50), _screen(50)
        self.table = collect_context_tables(
            [_observation(0, 'a', 1, 1, i0, b0), _observation(3, 'a', 2, 1, i1, b1)], (2, 2))

    def test_bits_name_the_matching_source_ids(self):
        bits, censored = context_bitsets(self.table, _screen(10), (0, 0),
            unoccluded=np.ones((6, 6), bool))
        # Source 0 sits at (1,1) and source 3 at (2,1). At canonical texel
        # (0,0) both observed background 10, so both bits are set. At texel
        # (1,1) source 3 observed the pixel that reads 20, so it drops out:
        # the same texel under a different background is a different context.
        self.assertEqual(int(bits[0, 0]), (1 << 0) | (1 << 3))
        self.assertEqual(int(bits[1, 1]), 1 << 0)
        self.assertFalse(censored.any())
        self.assertEqual(int(bits[4, 4]), 0)

    def test_a_single_code_of_background_difference_drops_a_source(self):
        background = _screen(10)
        before = int(context_bitsets(self.table, background, (0, 0),
            unoccluded=np.ones((6, 6), bool))[0][0, 0])
        background[0, 0] = 11
        after = int(context_bitsets(self.table, background, (0, 0),
            unoccluded=np.ones((6, 6), bool))[0][0, 0])
        self.assertNotEqual(before, after)
        self.assertEqual(after, 0)

    def test_negative_zero_is_not_the_same_context_as_zero(self):
        # Exactness is the point: a float comparison would merge these two and
        # silently pool observations the producer keeps in separate groups.
        b = _screen(0.)
        table = collect_context_tables([_observation(0, 'a', 0, 0, _screen(50), b)], (2, 2))
        negative = _screen(0.)
        negative[0, 0] = np.float32(-0.)
        bits, _ = context_bitsets(table, negative, (0, 0), unoccluded=np.ones((6, 6), bool))
        self.assertEqual(int(bits[0, 0]), 0)
        self.assertEqual(int(bits[1, 1]), 1)

    def test_occluding_one_pixel_clears_only_that_pixel(self):
        unoccluded = np.ones((6, 6), bool)
        unoccluded[1, 1] = False
        bits, _ = context_bitsets(self.table, _screen(10), (0, 0), unoccluded=unoccluded)
        self.assertEqual(int(bits[1, 1]), 0)
        self.assertNotEqual(int(bits[0, 0]), 0)

    def test_a_translation_off_by_one_changes_the_field(self):
        first, _ = context_bitsets(self.table, _screen(10), (0, 0), unoccluded=np.ones((6, 6), bool))
        second, _ = context_bitsets(self.table, _screen(10), (1, 0), unoccluded=np.ones((6, 6), bool))
        self.assertFalse(np.array_equal(first, second))

    def test_a_canvas_off_the_screen_yields_nothing(self):
        bits, censored = context_bitsets(self.table, _screen(10), (99, 99),
            unoccluded=np.ones((6, 6), bool))
        self.assertEqual(int(bits.sum()), 0)
        self.assertFalse(censored.any())

    def test_censoring_is_reported_per_matching_source(self):
        image = _screen(50)
        image[1, 1] = [255, 50, 50]
        table = collect_context_tables([_observation(2, 'a', 1, 1, image, _screen(10))], (2, 2))
        bits, censored = context_bitsets(table, _screen(10), (1, 1), unoccluded=np.ones((6, 6), bool))
        self.assertEqual(int(bits[1, 1]), 1 << 2)
        self.assertTrue(censored[1, 1])
        self.assertFalse(censored[2, 2])

    def test_malformed_inputs_are_refused(self):
        for background, unoccluded in ((np.zeros((6, 6, 3)), np.ones((6, 6), bool)),
                (_screen(10), np.ones((6, 6))), (_screen(300), np.ones((6, 6), bool))):
            with self.assertRaises(ValueError):
                context_bitsets(self.table, background, (0, 0), unoccluded=unoccluded)


class ExteriorTests(unittest.TestCase):
    def test_exterior_is_outside_the_canvas_and_unoccluded(self):
        inside = np.zeros((3, 3), bool)
        inside[1, 1] = True
        unoccluded = np.ones((3, 3), bool)
        unoccluded[0, 0] = False
        result = exterior_mask(inside, unoccluded, True)
        self.assertFalse(result[1, 1])
        self.assertFalse(result[0, 0])
        self.assertTrue(result[2, 2])

    def test_no_exterior_at_all_without_the_contract(self):
        inside = np.zeros((3, 3), bool)
        self.assertFalse(exterior_mask(inside, np.ones((3, 3), bool), False).any())

    def test_shape_and_dtype_are_checked(self):
        with self.assertRaises(ValueError):
            exterior_mask(np.zeros((3, 3), bool), np.zeros((4, 4), bool), True)
        with self.assertRaises(ValueError):
            exterior_mask(np.zeros((3, 3)), np.zeros((3, 3), bool), True)


class GroupRowTests(unittest.TestCase):
    def _side(self, known, bits, censored, exterior):
        return dict(known=np.array(known), bits=np.array(bits, np.uint64),
            censored=np.array(censored), exterior=np.array(exterior))

    def test_availability_needs_exterior_or_an_uncensored_context(self):
        side = self._side([[True]*4], [[0, 5, 5, 0]], [[False, False, True, False]],
            [[False, False, False, True]])
        self.assertEqual(available(side).tolist(), [[False, True, False, True]])

    def test_keys_zero_the_bits_on_an_exterior_side(self):
        query = self._side([[False, False]], [[7, 7]], [[False, False]], [[True, False]])
        held = self._side([[False, False]], [[9, 9]], [[False, False]], [[False, False]])
        rows, masses, counts, unknown = group_rows(query, held, np.ones((1, 2), bool))
        keys = sorted(key_of(row) for row in rows)
        self.assertEqual(keys, [(0, 9, True, False), (7, 9, False, False)])
        self.assertEqual(sorted(masses.tolist()), [1, 1])
        self.assertEqual(counts['eligible'], 2)
        self.assertTrue(unknown.all())

    def test_known_pixels_and_occluded_pixels_are_not_eligible(self):
        query = self._side([[True, False]], [[7, 7]], [[False, False]], [[False, False]])
        held = self._side([[True, False]], [[9, 9]], [[False, False]], [[False, False]])
        visible = np.array([[True, False]])
        rows, _masses, counts, _unknown = group_rows(query, held, visible)
        self.assertEqual(len(rows), 0)
        self.assertEqual(counts['unknown'], 1)
        self.assertEqual(counts['eligible'], 0)
        self.assertEqual(counts['occluded_unknown'], 1)

    def test_missing_and_censored_contexts_are_counted_by_side(self):
        query = self._side([[False, False]], [[0, 3]], [[False, True]], [[False, False]])
        held = self._side([[False, False]], [[5, 0]], [[False, False]], [[False, False]])
        _rows, _masses, counts, _unknown = group_rows(query, held, np.ones((1, 2), bool))
        self.assertEqual(counts['query_missing_context'], 1)
        self.assertEqual(counts['held_missing_context'], 1)
        self.assertEqual(counts['query_censored'], 1)
        self.assertEqual(counts['eligible'], 0)


class PopulationShapeTests(unittest.TestCase):
    """The 11:46 review: a malformed population must not compare as a valid one."""

    def _population(self, frames, groups):
        return dict(frames=frames, groups=groups)

    def _frames(self, count=121):
        return [dict(output_index=index, query_bits_sha256='q', held_bits_sha256='h')
            for index in range(count)]

    def _group(self, index, bits=(1, 2), occurrences=5):
        return dict(output_index=index, source_id=0, drawing_id='a', bits=list(bits),
            exterior=[False, False], occurrences=occurrences)

    def test_a_well_formed_population_reads(self):
        from probes.fable_grain_key_reconciliation import read_population
        frames, groups = read_population(
            self._population(self._frames(), [self._group(0), self._group(1)]), 'toy')
        self.assertEqual(len(frames), 121)
        self.assertEqual(sum(groups.values()), 10)

    def test_a_hundred_and_twenty_two_frames_is_refused(self):
        # A dict comprehension kept the last row per index, so 122 frames
        # compared as 121 and the extra one vanished.
        from probes.fable_grain_key_reconciliation import read_population
        with self.assertRaises(ValueError):
            read_population(self._population(self._frames(122), []), 'toy')
        duplicated = self._frames()
        duplicated[7] = dict(duplicated[6])
        with self.assertRaises(ValueError):
            read_population(self._population(duplicated, []), 'toy')

    def test_duplicate_group_keys_are_refused_rather_than_summed(self):
        # A Counter added the masses together, so 242 groups compared as 121.
        from probes.fable_grain_key_reconciliation import read_population
        rows = [self._group(0), self._group(0)]
        with self.assertRaises(ValueError):
            read_population(self._population(self._frames(), rows), 'toy')

    def test_a_non_positive_mass_is_refused(self):
        from probes.fable_grain_key_reconciliation import read_population
        with self.assertRaises(ValueError):
            read_population(self._population(self._frames(), [self._group(0, occurrences=0)]), 'toy')

    def test_the_closure_covers_support_archives_and_producers(self):
        from probes.fable_grain_key_reconciliation import GRAIN, ROOT, dependency_graph
        v3 = dict(population_cases={case: dict(path=str(ROOT/'coms.md')) for case in GRAIN})
        specs = {case: dict(support_files=dict(a=str(ROOT/'coms.md'), b=str(ROOT/'coms.md')))
            for case in GRAIN}
        graph = dependency_graph(v3, specs)
        self.assertIn(str(ROOT/'cadence/fable_grain_keys.py'), graph)
        self.assertIn(str(ROOT/'cadence/fable_grain_context.py'), graph)
        self.assertIn(str(ROOT/'probes/fable_grain_key_reconciliation.py'), graph)
        self.assertIn(str(ROOT/'coms.md'), graph)


if __name__ == '__main__':
    unittest.main()
