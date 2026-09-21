"""Independent small full-screen checks of the original-pair population leaf."""
from collections import Counter
import unittest

import numpy as np

from probes import source_pair_population as population
from probes.source_pair_folds import build_source_pair_folds


def fixture(*, ids=(0, 2, 7, 63), arts=None, positions=None,
            screen=(5, 7), local=(3, 4), constant=False):
    arts = tuple('a' for _ in ids) if arts is None else tuple(arts)
    positions = ([(index, 1) for index in range(len(ids))]
                 if positions is None else positions)
    records = {art: [] for art in arts}
    for index, (sid, art, (dx, dy)) in enumerate(zip(ids, arts, positions)):
        colors = np.empty((*local, 3), np.float32)
        visible = np.zeros(local, bool)
        for y in range(local[0]):
            for x in range(local[1]):
                colors[y, x] = (20 if constant else 20 + 3 * (index % 3) + x + 2 * y)
                visible[y, x] = 0 <= x + dx < screen[1] and 0 <= y + dy < screen[0]
        records[art].append((sid, colors.view(np.uint32).copy(), visible, np.zeros(local, bool)))
    return dict(records=records, source_ids=tuple(ids), drawing_ids=arts,
                positions=np.asarray(positions, np.int64), screen_shape=screen)


def by_id(case):
    return {row[0]: (art, *row[1:]) for art, rows in case['records'].items() for row in rows}


def scalar_expected(case, query_index):
    ids, arts, poses = case['source_ids'], case['drawing_ids'], case['positions']
    sources = by_id(case)
    local = next(iter(sources.values()))[2].shape
    screen = case['screen_shape']
    qbits, hbits = np.zeros(screen, np.uint64), np.zeros(screen, np.uint64)
    flags = np.zeros(screen, np.uint8)
    allowed = sum(1 << sid for sid in ids)
    for y in range(screen[0]):
        for x in range(screen[1]):
            reasons = set()
            groups = []
            for label, index in (('query', query_index), ('held', query_index - 1)):
                sid = ids[index]
                art, own_b, own_v, _ = sources[sid]
                lx, ly = x - int(poses[index, 0]), y - int(poses[index, 1])
                group, censored = 0, False
                if not (0 <= lx < local[1] and 0 <= ly < local[0]):
                    reasons.add(label + '_outside_canvas')
                elif not own_v[ly, lx]:
                    reasons.add(label + '_endpoint_missing')
                else:
                    for other_sid in ids:
                        other_art, other_b, other_v, other_c = sources[other_sid]
                        if (art == other_art and other_v[ly, lx]
                                and all(int(other_b[ly, lx, c]) == int(own_b[ly, lx, c])
                                        for c in range(3))):
                            group |= 1 << other_sid
                            censored |= bool(other_c[ly, lx])
                    if censored:
                        reasons.add(label + '_context_censored')
                groups.append(group)
            if arts[query_index] != arts[query_index - 1]:
                reasons.add('artwork_change')
            if (groups[0] | groups[1]) == allowed:
                reasons.add('no_training_sources')
            qbits[y, x], hbits[y, x] = groups
            flags[y, x] = sum(population.FLAGS[reason] for reason in reasons)
    return qbits, hbits, flags


class SourcePairPopulationTests(unittest.TestCase):
    def assert_population_matches_scalar(self, case):
        rows = list(population.iter_original_pair_population(**case))
        self.assertEqual(len(rows), len(case['source_ids']) - 1)
        pixel_count = int(np.prod(case['screen_shape']))
        for index, row in enumerate(rows, 1):
            qbits, hbits, flags = scalar_expected(case, index)
            arrays, counts = row['arrays'], row['counts']
            np.testing.assert_array_equal(arrays['query_bits'], qbits)
            np.testing.assert_array_equal(arrays['held_bits'], hbits)
            np.testing.assert_array_equal(arrays['flags'], flags)
            expected = Counter(int(q | h) for q, h, f in
                               zip(qbits.flat, hbits.flat, flags.flat) if not f)
            self.assertEqual(list(map(int, arrays['fold_keys'])), sorted(expected))
            self.assertEqual(list(map(int, arrays['fold_counts'])), [expected[k] for k in sorted(expected)])
            self.assertEqual(counts['total_pixels'], pixel_count)
            self.assertEqual(counts['eligible'], int(np.count_nonzero(flags == 0)))
            self.assertEqual(counts['unavailable'], int(np.count_nonzero(flags)))
            self.assertEqual(sum(counts['partitions'].values()), pixel_count)
            self.assertEqual(int(arrays['fold_counts'].sum()), counts['eligible'])
            self.assertEqual(row['query_source_id'], case['source_ids'][index])
            self.assertEqual(row['held_source_id'], case['source_ids'][index - 1])
            for name, bit in population.FLAGS.items():
                self.assertEqual(counts['overlapping_flags'][name], int(np.count_nonzero(flags & bit)))
        return rows

    def test_every_pixel_matches_scalar_with_multiple_overlapping_reasons(self):
        case = fixture(arts=('a', 'a', 'b', 'b'), positions=((-2, 1), (0, 1), (2, -1), (5, 3)))
        sources = by_id(case)
        sources[2][2][1, 1] = False
        sources[7][3][1, 1] = True
        rows = self.assert_population_matches_scalar(case)
        self.assertTrue(np.any(rows[1]['arrays']['flags'] & population.FLAGS['artwork_change']))
        self.assertGreater(sum(rows[1]['counts']['overlapping_flags'].values()),
                           rows[1]['counts']['unavailable'])

    def test_every_interior_row_matches_existing_per_texel_fold_builder(self):
        case = fixture(positions=((-1, 1), (0, 1), (1, 0), (2, 1)))
        source = by_id(case)
        source[2][2][1, 1] = False
        source[0][3][2, 2] = True
        rows = self.assert_population_matches_scalar(case)
        ids, arts, poses = case['source_ids'], case['drawing_ids'], case['positions']
        local = source[ids[0]][2].shape
        for index, row in enumerate(rows, 1):
            points = []
            for y in range(case['screen_shape'][0]):
                for x in range(case['screen_shape'][1]):
                    coords = [(x - int(poses[t, 0]), y - int(poses[t, 1])) for t in (index, index - 1)]
                    if all(0 <= lx < local[1] and 0 <= ly < local[0] for lx, ly in coords):
                        points.append((x, y, coords))
            background = np.zeros((len(points), 2, len(ids), 3), np.uint32)
            visible = np.zeros(background.shape[:-1], bool)
            censored = np.zeros_like(visible)
            for n, (_, _, coords) in enumerate(points):
                for side, (lx, ly) in enumerate(coords):
                    for t, sid in enumerate(ids):
                        _, b, v, c = source[sid]
                        background[n, side, t], visible[n, side, t], censored[n, side, t] = (
                            b[ly, lx], v[ly, lx], c[ly, lx])
            reference = build_source_pair_folds(background, visible, censored,
                source_ids=ids, drawing_ids=arts,
                endpoint_indices=np.tile([index, index - 1], (len(points), 1)))
            for n, (x, y, _) in enumerate(points):
                self.assertEqual(list(reference['arrays']['context_bits'][n]),
                    [row['arrays']['query_bits'][y, x], row['arrays']['held_bits'][y, x]])
                self.assertEqual(reference['arrays']['eligible'][n], row['arrays']['flags'][y, x] == 0)
                for name, expected in reference['reasons'].items():
                    self.assertEqual(bool(expected[n]), bool(row['arrays']['flags'][y, x] & population.FLAGS[name]))
            np.testing.assert_array_equal(reference['arrays']['fold_keys'], row['arrays']['fold_keys'])
            np.testing.assert_array_equal(np.diff(reference['arrays']['fold_ptr']), row['arrays']['fold_counts'])

    def test_spawn_from_fully_offscreen_retains_every_pair_and_pixel(self):
        case = fixture(positions=((-8, 1), (-2, 1), (0, 1), (1, 1)))
        rows = self.assert_population_matches_scalar(case)
        first = rows[0]
        self.assertEqual(first['counts']['eligible'], 0)
        self.assertEqual(first['counts']['overlapping_flags']['held_outside_canvas'], 35)
        self.assertGreater(first['counts']['overlapping_flags']['query_outside_canvas'], 0)
        self.assertEqual(sum(row['counts']['total_pixels'] for row in rows), 3 * 35)

    def test_artwork_change_is_not_skipped_or_grouped_across_artwork(self):
        case = fixture(arts=('a', 'a', 'b', 'b'), positions=((0, 0),) * 4,
                       screen=(3, 4), constant=True)
        rows = self.assert_population_matches_scalar(case)
        boundary = rows[1]
        self.assertEqual(boundary['counts']['partitions']['artwork_change'], 12)
        self.assertEqual(boundary['counts']['eligible'], 0)
        np.testing.assert_array_equal(boundary['arrays']['held_bits'], (1 << 0) | (1 << 2))
        np.testing.assert_array_equal(boundary['arrays']['query_bits'], (1 << 7) | (1 << 63))

    def test_invisible_endpoint_has_missing_reason_not_zero_exclusion_fallback(self):
        case = fixture(positions=((0, 0),) * 4, screen=(3, 4))
        source = by_id(case)
        source[2][2][:] = False
        rows = self.assert_population_matches_scalar(case)
        self.assertTrue(np.all(rows[0]['arrays']['flags'] & population.FLAGS['query_endpoint_missing']))
        self.assertEqual(rows[0]['counts']['eligible'], 0)
        self.assertTrue(np.all(rows[1]['arrays']['flags'] & population.FLAGS['held_endpoint_missing']))

    def test_censored_matching_donor_is_retained_and_invalidates_whole_context(self):
        case = fixture(positions=((0, 0),) * 4, screen=(3, 4))
        source = by_id(case)
        source[63][3][1, 1] = True
        rows = self.assert_population_matches_scalar(case)
        first = rows[0]
        self.assertEqual(int(first['arrays']['held_bits'][1, 1]), (1 << 0) | (1 << 63))
        self.assertTrue(first['arrays']['flags'][1, 1] & population.FLAGS['held_context_censored'])
        self.assertEqual(first['counts']['eligible'], 11)

    def test_invisible_censor_and_invisible_background_do_not_establish_context(self):
        case = fixture(positions=((0, 0),) * 4, screen=(3, 4))
        source = by_id(case)
        source[63][2][:] = False
        source[63][3][:] = True
        rows = self.assert_population_matches_scalar(case)
        np.testing.assert_array_equal(rows[0]['arrays']['held_bits'], 1 << 0)
        self.assertEqual(rows[0]['counts']['overlapping_flags']['held_context_censored'], 0)

    def test_all_training_sources_excluded_remains_explicit(self):
        case = fixture(positions=((0, 0),) * 4, screen=(3, 4), constant=True)
        rows = self.assert_population_matches_scalar(case)
        for row in rows:
            self.assertEqual(row['counts']['eligible'], 0)
            self.assertEqual(row['counts']['partitions']['no_training_sources'], 12)
            self.assertEqual(len(row['arrays']['fold_keys']), 0)

    def test_signed_zero_subnormal_and_bit63_are_exact_not_numeric_contexts(self):
        case = fixture(ids=(1, 4, 9, 63), positions=((0, 0),) * 4, screen=(1, 1), local=(1, 1))
        source = by_id(case)
        for sid, word in zip(case['source_ids'], (0, 0x80000000, 1, 0)):
            source[sid][1][:] = 0
            source[sid][1][0, 0, 0] = np.uint32(word)
        rows = self.assert_population_matches_scalar(case)
        self.assertEqual(int(rows[0]['arrays']['query_bits'][0, 0]), 1 << 4)
        self.assertEqual(int(rows[0]['arrays']['held_bits'][0, 0]), (1 << 1) | (1 << 63))
        self.assertEqual(int(rows[1]['arrays']['query_bits'][0, 0]), 1 << 9)
        self.assertEqual(rows[0]['counts']['eligible'], 1)

    def test_minimum_two_sources_is_valid_but_has_no_training_for_visible_pair(self):
        case = fixture(ids=(0, 63), positions=((0, 0),) * 2, screen=(3, 4))
        rows = self.assert_population_matches_scalar(case)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['counts']['partitions']['no_training_sources'], 12)

    def test_output_arrays_are_private_immutable_and_stable_across_iteration(self):
        case = fixture()
        iterator = population.iter_original_pair_population(**case)
        first = next(iterator)
        snapshots = {name: value.tobytes() for name, value in first['arrays'].items()}
        list(iterator)
        for name, value in first['arrays'].items():
            self.assertFalse(value.flags.writeable)
            self.assertEqual(value.tobytes(), snapshots[name])
            with self.assertRaises(ValueError):
                value.setflags(write=True)
        by_id(case)[0][1][:] = 0
        by_id(case)[0][2][:] = False
        self.assertEqual(first['arrays']['held_bits'].tobytes(), snapshots['held_bits'])

    def test_extreme_integer_offscreen_positions_do_not_overflow(self):
        case = fixture(positions=((-2**63, 0), (2**63 - 1, 0), (0, -2**63), (0, 2**63 - 1)))
        rows = self.assert_population_matches_scalar(case)
        for row in rows:
            self.assertEqual(row['counts']['eligible'], 0)
            self.assertEqual(row['counts']['overlapping_flags']['query_outside_canvas'], 35)
            self.assertEqual(row['counts']['overlapping_flags']['held_outside_canvas'], 35)

    def test_malformed_source_ids_and_roster_are_rejected(self):
        changes = (
            dict(source_ids=(0, 2, 2, 63)), dict(source_ids=(2, 0, 7, 63)),
            dict(source_ids=(False, 2, 7, 63)), dict(source_ids=(0, 2, 7, 64)),
            dict(source_ids=(0,)), dict(drawing_ids=('a',) * 3),
            dict(drawing_ids=('a', 'a', 'a', 'missing')),
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(population.iter_original_pair_population(**(fixture() | change)))
        for mode in ('missing_row', 'reversed_rows', 'extra_artwork'):
            case = fixture()
            if mode == 'missing_row':
                case['records']['a'].pop()
            elif mode == 'reversed_rows':
                case['records']['a'].reverse()
            else:
                case['records']['extra'] = []
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                list(population.iter_original_pair_population(**case))

    def test_malformed_visibility_and_geometry_are_rejected(self):
        for positions in (np.zeros((4, 2), float), np.zeros((4, 3), np.int64),
                          np.zeros((4, 2), bool), np.full((4, 2), 2**63, np.uint64)):
            case = fixture()
            case['positions'] = positions
            with self.subTest(positions=positions), self.assertRaises(ValueError):
                list(population.iter_original_pair_population(**case))
        for shape in ((0, 7), (True, 7), (5,), (5., 7)):
            case = fixture()
            case['screen_shape'] = shape
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                list(population.iter_original_pair_population(**case))
        case = fixture(positions=((-1, 1), (0, 1), (1, 1), (2, 1)))
        by_id(case)[0][2][0, 0] = True
        with self.assertRaisesRegex(ValueError, 'visible lies offscreen'):
            list(population.iter_original_pair_population(**case))

    def test_malformed_archive_arrays_and_background_words_are_rejected(self):
        for field, value in ((1, np.zeros((3, 4, 3), np.float32)),
                             (2, np.ones((3, 4), np.uint8)),
                             (3, np.zeros((3, 4, 1), bool))):
            case = fixture()
            row = list(case['records']['a'][0])
            row[field] = value
            case['records']['a'][0] = tuple(row)
            with self.subTest(field=field), self.assertRaises(ValueError):
                list(population.iter_original_pair_population(**case))
        for value in (np.nan, np.inf, -1., 256.):
            case = fixture()
            by_id(case)[0][1][0, 0, 0] = np.float32(value).view(np.uint32)
            with self.subTest(value=value), self.assertRaises(ValueError):
                list(population.iter_original_pair_population(**case))
        case = fixture()
        sid, b, v, c = case['records']['a'][0]
        case['records']['a'][0] = (sid, b[:2], v[:2], c[:2])
        with self.assertRaisesRegex(ValueError, 'one canonical shape'):
            list(population.iter_original_pair_population(**case))


if __name__ == '__main__':
    unittest.main()
