"""Independent scalar controls for whole-context paired source exclusions."""
import unittest

import numpy as np

from probes.source_pair_folds import build_source_pair_folds


REASONS = ('query_endpoint_missing', 'held_endpoint_missing',
    'query_context_censored', 'held_context_censored', 'artwork_change', 'no_training_sources')


def packet(rows=1, *, source_ids=(2, 7, 13, 41), endpoints=None):
    times = len(source_ids)
    colors = np.broadcast_to(np.arange(times, dtype=np.float32)[None, None, :, None]*10+30,
        (rows, 2, times, 3)).copy()
    indices = np.tile([0, 1], (rows, 1)) if endpoints is None else np.asarray(endpoints, np.int64)
    return dict(background_bits=colors.view(np.uint32),
        visible=np.ones((rows, 2, times), bool), censored=np.zeros((rows, 2, times), bool),
        source_ids=np.asarray(source_ids, np.int64), drawing_ids=['a']*times,
        endpoint_indices=indices)


def scalar_expected(values):
    """Enumerate each source membership without production helpers or grouping."""
    bits, visible, censored = (values[name] for name in ('background_bits', 'visible', 'censored'))
    ids = [int(v) for v in values['source_ids']]
    identities = values['drawing_ids']
    count = len(bits)
    contexts = np.zeros((count, 2), np.uint64)
    endpoint_visible = np.zeros((count, 2), bool)
    group_censored = np.zeros((count, 2), bool)
    unions = np.zeros(count, np.uint64)
    reasons = {name: np.zeros(count, bool) for name in REASONS}
    all_bits = sum(1 << sid for sid in ids)
    for row in range(count):
        endpoints = [int(v) for v in values['endpoint_indices'][row]]
        for side, endpoint in enumerate(endpoints):
            endpoint_visible[row, side] = visible[row, side, endpoint]
            if not visible[row, side, endpoint]:
                continue
            membership = 0
            for source in range(len(ids)):
                if (visible[row, side, source] and identities[source] == identities[endpoint]
                        and all(int(bits[row, side, source, c]) == int(bits[row, side, endpoint, c])
                                for c in range(3))):
                    membership |= 1 << ids[source]
                    group_censored[row, side] |= censored[row, side, source]
            contexts[row, side] = membership
        unions[row] = int(contexts[row, 0]) | int(contexts[row, 1])
        reasons['query_endpoint_missing'][row] = not endpoint_visible[row, 0]
        reasons['held_endpoint_missing'][row] = not endpoint_visible[row, 1]
        reasons['query_context_censored'][row] = group_censored[row, 0]
        reasons['held_context_censored'][row] = group_censored[row, 1]
        reasons['artwork_change'][row] = identities[endpoints[0]] != identities[endpoints[1]]
        reasons['no_training_sources'][row] = int(unions[row]) == all_bits
    eligible = np.array([not any(reasons[key][row] for key in REASONS) for row in range(count)], bool)
    keys = sorted(set(int(unions[row]) for row in range(count) if eligible[row]))
    fold_id = np.full(count, -1, np.int64)
    pointers, members = [0], []
    for index, key in enumerate(keys):
        matches = [row for row in range(count) if eligible[row] and int(unions[row]) == key]
        fold_id[matches] = index
        members.extend(matches)
        pointers.append(len(members))
    return dict(context_bits=contexts, excluded_bits=unions, endpoint_visible=endpoint_visible,
        context_censored=group_censored, eligible=eligible, fold_id=fold_id,
        fold_keys=np.array(keys, np.uint64), fold_ptr=np.array(pointers, np.int64),
        fold_members=np.array(members, np.int64)), reasons


class SourcePairFoldTests(unittest.TestCase):
    def assert_matches_scalar(self, values):
        actual = build_source_pair_folds(**values)
        expected, reasons = scalar_expected(values)
        self.assertEqual(set(actual['arrays']), set(expected))
        self.assertEqual(set(actual['reasons']), set(REASONS))
        for name, array in expected.items():
            np.testing.assert_array_equal(actual['arrays'][name], array, err_msg=name)
            self.assertEqual(actual['arrays'][name].dtype, array.dtype, name)
        for name, array in reasons.items():
            np.testing.assert_array_equal(actual['reasons'][name], array, err_msg=name)
        counts = actual['counts']
        eligible = int(expected['eligible'].sum())
        self.assertEqual(counts['rows'], len(values['background_bits']))
        self.assertEqual(counts['eligible'], eligible)
        self.assertEqual(counts['unavailable'], len(values['background_bits'])-eligible)
        self.assertEqual(counts['folds'], len(expected['fold_keys']))
        self.assertEqual(counts['reasons'], {name: int(value.sum()) for name, value in reasons.items()})
        return actual

    def test_held_own_background_excludes_donor_missing_from_old_semantics(self):
        values = packet(source_ids=(10, 11, 12, 13), endpoints=[[1, 0]])
        colors = values['background_bits'].view(np.float32)
        colors[0, 0] = np.array([30, 40, 30, 50])[:, None]
        colors[0, 1] = np.array([70, 80, 70, 90])[:, None]
        actual = self.assert_matches_scalar(values)['arrays']
        self.assertEqual(int(actual['context_bits'][0, 0]), 1 << 11)
        self.assertEqual(int(actual['context_bits'][0, 1]), (1 << 10) | (1 << 12))
        self.assertEqual(int(actual['excluded_bits'][0]), (1 << 10) | (1 << 11) | (1 << 12))
        self.assertTrue(actual['eligible'][0])
        self.assertEqual(actual['fold_id'].tolist(), [0])

    def test_membership_uses_all_three_channels_and_same_art_only(self):
        values = packet()
        values['drawing_ids'] = ['a', 'a', 'b', 'a']
        colors = values['background_bits'].view(np.float32)
        colors[:] = 40
        colors[:, :, 3, 2] = 41
        actual = self.assert_matches_scalar(values)['arrays']
        expected = (1 << 2) | (1 << 7)
        self.assertEqual(actual['context_bits'].tolist(), [[expected, expected]])
        self.assertTrue(actual['eligible'][0])

    def test_matching_censored_members_are_retained_and_invalidate_context(self):
        values = packet()
        values['background_bits'][0, 0, 2] = values['background_bits'][0, 0, 0]
        values['censored'][0, 0, 2] = True
        actual = self.assert_matches_scalar(values)
        self.assertEqual(int(actual['arrays']['context_bits'][0, 0]), (1 << 2) | (1 << 13))
        self.assertTrue(actual['reasons']['query_context_censored'][0])
        self.assertFalse(actual['arrays']['eligible'][0])
        self.assertEqual(actual['arrays']['fold_id'].tolist(), [-1])
        self.assertEqual(actual['arrays']['fold_keys'].tolist(), [])
        self.assertEqual(actual['arrays']['fold_ptr'].tolist(), [0])

    def test_invisible_censor_is_not_an_observed_group_member(self):
        values = packet()
        values['background_bits'][0, 0, 2] = values['background_bits'][0, 0, 0]
        values['censored'][0, 0, 2] = True
        values['visible'][0, 0, 2] = False
        actual = self.assert_matches_scalar(values)
        self.assertTrue(actual['arrays']['eligible'][0])
        self.assertFalse(actual['arrays']['context_censored'].any())

    def test_bit_63_and_sparse_absolute_ids_are_not_compacted(self):
        values = packet(source_ids=(0, 5, 63), endpoints=[[0, 2]])
        actual = self.assert_matches_scalar(values)['arrays']
        self.assertEqual(actual['context_bits'].tolist(), [[1, 1 << 63]])
        self.assertEqual(actual['fold_keys'].tolist(), [1 | (1 << 63)])

    def test_complete_64_source_union_has_no_signed_overflow(self):
        values = packet(source_ids=tuple(range(64)))
        values['background_bits'].view(np.float32)[:] = 50
        actual = self.assert_matches_scalar(values)
        self.assertEqual(int(actual['arrays']['excluded_bits'][0]), (1 << 64)-1)
        self.assertTrue(actual['reasons']['no_training_sources'][0])
        self.assertFalse(actual['arrays']['eligible'][0])

    def test_positive_and_negative_zero_remain_distinct_background_words(self):
        values = packet()
        colors = values['background_bits'].view(np.float32)
        colors[0, 0] = [[0., 20., 30.], [-0., 20., 30.], [0., 20., 30.], [1., 20., 30.]]
        actual = self.assert_matches_scalar(values)['arrays']
        self.assertEqual(int(actual['context_bits'][0, 0]), (1 << 2) | (1 << 13))
        self.assertFalse(int(actual['context_bits'][0, 0]) & (1 << 7))

    def test_missing_endpoint_does_not_manufacture_a_zero_placeholder_fold(self):
        values = packet(rows=2)
        values['visible'][0, 0, 0] = False
        values['visible'][1] = False
        values['censored'][1] = True
        actual = self.assert_matches_scalar(values)
        self.assertEqual(actual['arrays']['context_bits'][1].tolist(), [0, 0])
        self.assertEqual(actual['arrays']['fold_keys'].tolist(), [])
        self.assertEqual(actual['counts']['eligible'], 0)
        self.assertEqual(actual['counts']['reasons']['query_endpoint_missing'], 2)
        self.assertEqual(actual['counts']['reasons']['held_endpoint_missing'], 1)

    def test_artwork_change_is_explicit_and_reason_counts_can_overlap(self):
        values = packet()
        values['drawing_ids'] = ['a', 'b', 'a', 'b']
        values['censored'][0, 0, 0] = True
        values['censored'][0, 1, 1] = True
        actual = self.assert_matches_scalar(values)
        self.assertTrue(actual['reasons']['artwork_change'][0])
        self.assertEqual(actual['counts']['unavailable'], 1)
        self.assertEqual(sum(actual['counts']['reasons'].values()), 3)

    def test_no_training_sources_and_one_global_training_source_are_distinct(self):
        unavailable = self.assert_matches_scalar(packet(source_ids=(3, 9)))
        self.assertTrue(unavailable['reasons']['no_training_sources'][0])
        self.assertEqual(unavailable['arrays']['fold_id'].tolist(), [-1])
        available = self.assert_matches_scalar(packet(source_ids=(3, 9, 17)))
        self.assertTrue(available['arrays']['eligible'][0])
        values = packet(source_ids=(3, 9, 17))
        values['drawing_ids'] = ['a', 'a', 'other']
        self.assertTrue(self.assert_matches_scalar(values)['arrays']['eligible'][0])

    def test_empty_rows_preserve_exact_array_shapes(self):
        actual = self.assert_matches_scalar(packet(rows=0, source_ids=(0, 2, 63)))
        self.assertEqual(actual['arrays']['context_bits'].shape, (0, 2))
        self.assertEqual(actual['arrays']['fold_members'].shape, (0,))
        self.assertEqual(actual['arrays']['fold_ptr'].tolist(), [0])

    def test_duplicate_folds_sorted_keys_stable_members_and_row_permutation(self):
        values = packet(rows=5, source_ids=(0, 2, 4, 6),
            endpoints=[[0, 1], [1, 2], [0, 1], [1, 2], [0, 2]])
        actual = self.assert_matches_scalar(values)['arrays']
        self.assertEqual(actual['fold_keys'].tolist(), [5, 17, 20])
        self.assertEqual(actual['fold_id'].tolist(), [0, 2, 0, 2, 1])
        self.assertEqual(actual['fold_ptr'].tolist(), [0, 2, 3, 5])
        self.assertEqual(actual['fold_members'].tolist(), [0, 2, 4, 1, 3])
        permutation = np.array([4, 3, 0, 2, 1])
        changed = dict(values)
        for key in ('background_bits', 'visible', 'censored', 'endpoint_indices'):
            changed[key] = values[key][permutation]
        moved = self.assert_matches_scalar(changed)['arrays']
        np.testing.assert_array_equal(moved['fold_keys'], actual['fold_keys'])
        np.testing.assert_array_equal(moved['fold_id'], actual['fold_id'][permutation])

    def test_random_small_packets_match_independent_scalar_membership(self):
        rng = np.random.default_rng(13703)
        for trial in range(30):
            times = int(rng.integers(2, 9))
            ids = tuple(sorted(rng.choice(64, times, replace=False).tolist()))
            endpoints = np.array([rng.choice(times, 2, replace=False) for _ in range(7)])
            values = packet(rows=7, source_ids=ids, endpoints=endpoints)
            values['background_bits'] = rng.integers(0, 3, (7, 2, times, 3)).astype(np.float32).view(np.uint32)
            values['visible'] = rng.random((7, 2, times)) > .2
            values['censored'] = rng.random((7, 2, times)) < .15
            values['drawing_ids'] = ['a' if index % 3 else 'b' for index in range(times)]
            with self.subTest(trial=trial):
                self.assert_matches_scalar(values)

    def test_inputs_unchanged_outputs_readonly_and_not_aliased(self):
        values = packet()
        originals = {key: (value.tobytes(), value.flags.writeable)
            for key, value in values.items() if isinstance(value, np.ndarray)}
        actual = self.assert_matches_scalar(values)
        for key, (raw, writable) in originals.items():
            self.assertEqual(values[key].tobytes(), raw)
            self.assertEqual(values[key].flags.writeable, writable)
        snapshots = {key: array.copy() for key, array in actual['arrays'].items()}
        for collection in (actual['arrays'], actual['reasons']):
            for key, array in collection.items():
                self.assertFalse(array.flags.writeable, key)
                if array.size:
                    with self.assertRaises(ValueError):
                        array.flat[0] = 0
        values['background_bits'][:] = 0
        values['visible'][:] = False
        values['censored'][:] = True
        values['endpoint_indices'][:] = 0
        for key, array in snapshots.items():
            np.testing.assert_array_equal(actual['arrays'][key], array)

    def test_noncontiguous_readonly_inputs_and_immutable_outputs(self):
        values = packet(rows=6)
        for key in ('background_bits', 'visible', 'censored', 'endpoint_indices'):
            values[key] = values[key][::2]
            values[key].setflags(write=False)
        self.assertFalse(values['background_bits'].flags.c_contiguous)
        actual = self.assert_matches_scalar(values)
        for collection in (actual['arrays'], actual['reasons']):
            for name, array in collection.items():
                with self.subTest(name=name), self.assertRaises(ValueError):
                    array.setflags(write=True)

    def test_bad_background_shape_dtype_range_and_finiteness_are_rejected(self):
        for mode in ('float_dtype', 'uint64', 'wrong_channels', 'nan', 'infinity', 'negative', 'above255'):
            values = packet()
            bits = values['background_bits']
            if mode == 'float_dtype':
                values['background_bits'] = bits.view(np.float32)
            elif mode == 'uint64':
                values['background_bits'] = bits.astype(np.uint64)
            elif mode == 'wrong_channels':
                values['background_bits'] = bits[..., :2]
            else:
                bits.view(np.float32)[0, 0, 0, 0] = dict(nan=np.nan, infinity=np.inf,
                    negative=-1., above255=256.)[mode]
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                build_source_pair_folds(**values)

    def test_bad_masks_ids_artwork_and_endpoint_indices_are_rejected(self):
        mutations = [
            ('visible', np.ones((1, 2, 4), np.uint8)),
            ('censored', np.zeros((1, 4), bool)),
            ('source_ids', [2, 7, 7, 41]),
            ('source_ids', [7, 2, 13, 41]),
            ('source_ids', [-1, 7, 13, 41]),
            ('source_ids', [2, 7, 13, 64]),
            ('source_ids', [2., 7., 13., 41.]),
            ('source_ids', [False, 7, 13, 41]),
            ('source_ids', [2, 7, 13]),
            ('drawing_ids', ['a', '', 'a', 'a']),
            ('drawing_ids', ['a', 4, 'a', 'a']),
            ('drawing_ids', ['a', 'a', 'a']),
            ('endpoint_indices', np.array([[0, 0]], np.int64)),
            ('endpoint_indices', np.array([[-1, 1]], np.int64)),
            ('endpoint_indices', np.array([[0, 4]], np.int64)),
            ('endpoint_indices', np.array([[0., 1.]], np.float64)),
            ('endpoint_indices', np.array([[False, True]], bool)),
            ('endpoint_indices', np.array([0, 1], np.int64)),
        ]
        for name, value in mutations:
            values = packet()
            values[name] = value
            with self.subTest(name=name, value=str(value)), self.assertRaises(ValueError):
                build_source_pair_folds(**values)
        with self.assertRaises(ValueError):
            build_source_pair_folds(**packet(rows=0, source_ids=(1,)))
        with self.assertRaises(ValueError):
            build_source_pair_folds(**packet(rows=0, source_ids=tuple(range(65))))


if __name__ == '__main__':
    unittest.main()
