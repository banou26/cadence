"""Real tiny fresh census frames plus independently rebound adverse archives."""
from copy import deepcopy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cadence.clean_opaque_components import _array_sha
from eval.test_supported_context_v26_case import fixture
from probes import supported_context_v26_case as census
from probes import supported_context_v26_frames as reader
from probes.regression_profile_stage import read, sha
from probes.run_regression import atomic_json
from probes.supported_context_population import REASONS, SIDE_STATES


class FrameGroupsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = TemporaryDirectory()
        cls.addClassCleanup(cls.shared.cleanup)
        root = Path(cls.shared.name)
        case, _, _, cls.original_spec, cls.original_source, provider, _ = fixture(root)
        item = census.collect_case(cls.original_spec, cls.original_source, root/'frames', rows=1,
            source_factory=lambda _: case, query_factory=lambda _: provider)
        cls.original_frames = read(item['path'])['frames']

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spec = deepcopy(self.original_spec)
        self.source = deepcopy(self.original_source)
        shutil.copytree(Path(self.source['path']).parent, self.root/'sources')
        self.source['path'] = str(self.root/'sources/source-report.json')
        self.source['arrays_path'] = str(self.root/'sources/source-contexts.npz')
        self.select_frame(1)

    def select_frame(self, index):
        self.frame = deepcopy(self.original_frames[index])
        path = self.root/f'{index:05d}.npz'
        shutil.copyfile(self.frame['arrays_path'], path)
        self.frame['arrays_path'] = str(path)
        self.frame['contract']['context_provenance'] = self.source['path']+'@'+self.source['sha256']
        with np.load(path, allow_pickle=False) as archive:
            self.arrays = {name: archive[name] for name in archive.files}

    def reseal(self):
        np.savez_compressed(self.frame['arrays_path'], **self.arrays)
        self.frame['arrays_sha256'] = sha(self.frame['arrays_path'])
        self.frame['array_hashes'] = {name: _array_sha(value) for name, value in self.arrays.items()}
        self.frame['logical_array_bytes'] = sum(value.nbytes for value in self.arrays.values())

    def own_mask(self):
        item = self.spec['masks'][self.frame['output_index']]
        path = self.root/'current.npz'
        if Path(item['path']) != path:
            shutil.copyfile(item['path'], path)
        item['path'] = str(path)
        self.frame['contract']['accepted_support_provenance'] = str(path)+'#known@'+item['sha256']
        return item

    def load(self, **kwargs):
        return reader.load_frame_groups(self.frame, self.spec, self.source, **kwargs)

    def test_real_active_frame_complete_recount_without_native_decode(self):
        before = deepcopy((self.frame, self.spec, self.source))
        actual_load = np.load
        native_paths = {item['path'] for item in self.spec['masks']}
        opened = []

        def guarded(path, *args, **kwargs):
            self.assertNotIn(str(path), native_paths, 'native NPZ must never be decoded')
            opened.append(str(path))
            return actual_load(path, *args, **kwargs)

        with patch.object(reader.np, 'load', side_effect=guarded):
            result = self.load(rows=1)
        self.assertEqual(set(opened), {self.source['arrays_path'], self.frame['arrays_path']})
        self.assertEqual((self.frame, self.spec, self.source), before)
        np.testing.assert_array_equal(result['group_keys'], self.arrays['group_keys'])
        np.testing.assert_array_equal(result['group_counts'], self.arrays['group_counts'])
        self.assertEqual(reader._json(result['counts']), reader._json(self.frame['counts']))
        self.assertEqual(reader._json(result['contract']), reader._json(self.frame['contract']))
        self.assertGreater(result['counts']['both_exterior_candidates'], 0)
        self.assertGreater(result['counts']['non_both_exterior_candidates'], 0)
        self.assertEqual(result['counts']['reasons']['unsupported'], 1)
        self.assertEqual(sum(result['counts']['reasons'].values()), np.prod(self.spec['screen_shape']))
        self.assertFalse(result['native_arrays_decoded'])
        self.assertFalse(result['original_context_memberships_reextracted'])
        for name in ('group_keys', 'group_counts'):
            self.assertFalse(result[name].flags.writeable)
            with self.assertRaises(ValueError):
                result[name].setflags(write=True)
        with self.assertRaises(TypeError):
            result['counts']['groups'] = 0
        with self.assertRaises(TypeError):
            result['contract']['source_ids'][0] = 5

    def test_row_strip_sizes_have_identical_recounts(self):
        first = self.load(rows=1)
        for rows in (2, 128, 256):
            result = self.load(rows=rows)
            np.testing.assert_array_equal(result['group_keys'], first['group_keys'])
            np.testing.assert_array_equal(result['group_counts'], first['group_counts'])
            self.assertEqual(reader._json(result['counts']), reader._json(first['counts']))

    def test_all_side_reason_pairs_and_valid_context_partitions(self):
        names = [
            ['both_occluded', 'query_occluded', 'query_occluded', 'query_occluded', 'query_occluded'],
            ['held_occluded', 'both_missing', 'query_missing_held_censored', 'query_missing', 'query_missing'],
            ['held_occluded', 'query_censored_held_missing', 'both_censored', 'query_censored', 'query_censored'],
            ['held_occluded', 'held_missing', 'held_censored', 'candidate', 'candidate'],
            ['held_occluded', 'held_missing', 'held_censored', 'candidate', 'candidate']]
        np.testing.assert_array_equal(reader._reason_table()[1:, 1:],
                                      [[REASONS[name] for name in row] for row in names])
        initial = deepcopy(self.arrays)
        support = initial['reason'] != REASONS['unsupported']
        pixel = tuple(np.argwhere(support & (initial['query_bits'] != 0) & (initial['held_bits'] != 0))[0])
        for qname in ('occluded', 'missing', 'censored', 'observed'):
            for hname in ('occluded', 'censored', 'observed'):
                with self.subTest(query=qname, held=hname):
                    sides = []
                    for offset, label, state in ((0, 'query', qname), (3, 'held', hname)):
                        flags = initial['packed_context_flags']
                        side = dict(bits=initial[label+'_bits'].copy(),
                            background_bits=initial[label+'_background_bits'].copy(),
                            censored=((flags >> offset) & 1).astype(bool),
                            exterior=((flags >> (offset+1)) & 1).astype(bool),
                            visible=((flags >> (offset+2)) & 1).astype(bool))
                        side['bits'][pixel] = 0 if state in ('occluded', 'missing') else side['bits'][pixel]
                        side['visible'][pixel] = state != 'occluded'
                        side['censored'][pixel] = state == 'censored'
                        sides.append(side)
                    contract = dict(self.frame['contract'])
                    contract.pop('screen_shape')
                    result = census.classify_frame(support, *sides, rows=1, **contract)
                    self.arrays, self.frame['counts'] = result['arrays'], result['counts']
                    self.reseal()
                    loaded = self.load(rows=1)
                    self.assertEqual(reader._json(loaded['counts']), reader._json(result['counts']))

    def test_real_anchor_keeps_disabled_and_full_current_support_mass(self):
        self.select_frame(0)
        result = self.load()
        self.assertEqual(result['group_keys'].shape, (0, 4))
        self.assertEqual(result['group_counts'].shape, (0,))
        self.assertEqual(result['counts']['reasons']['disabled_anchor'], np.prod(self.spec['screen_shape']))
        self.assertEqual(result['counts']['candidate_occurrences'], 0)
        self.assertEqual(result['counts']['query_states_on_supported']['not_evaluated'],
                         result['counts']['accepted_supported'])

    def test_clean_and_zero_support_contracts_keep_complete_mass(self):
        support = self.arrays['reason'] != REASONS['unsupported']
        for clean, anchor, supported in ((True, False, support), (True, True, support),
                                        (False, False, np.zeros_like(support))):
            with self.subTest(clean=clean, anchor=anchor):
                self.select_frame(0 if anchor else 1)
                self.spec['clean_confirmed'] = clean
                self.frame['contract']['clean'] = clean
                contract = dict(self.frame['contract'])
                contract.pop('screen_shape')
                result = census.classify_frame(supported, None, None, rows=1, **contract)
                self.arrays = result['arrays']
                self.frame['counts'] = result['counts']
                item = self.own_mask()
                np.savez_compressed(item['path'], known=supported, error=np.array([object()], object))
                item['sha256'] = sha(item['path'])
                item['expected_support_sha256'] = self.frame['supported_sha256'] = _array_sha(supported)
                self.frame['contract']['accepted_support_provenance'] = item['path']+'#known@'+item['sha256']
                self.reseal()
                actual = self.load()
                self.assertEqual(sum(actual['counts']['reasons'].values()), supported.size)
                self.assertEqual(actual['counts']['accepted_supported'], int(supported.sum()))
                self.assertEqual(actual['counts']['candidate_occurrences'], 0)

    def test_missing_or_extra_frame_fields_cannot_pass_rebound_hashes(self):
        original = deepcopy(self.arrays)
        for fault in ('missing_context', 'missing_base', 'extra_error'):
            with self.subTest(fault=fault):
                self.arrays = deepcopy(original)
                if fault == 'missing_context':
                    del self.arrays['query_background_bits']
                elif fault == 'missing_base':
                    del self.arrays['group_counts']
                else:
                    self.arrays['error'] = np.zeros((1,), np.float32)
                self.reseal()
                with self.assertRaisesRegex(ValueError, 'array fields'):
                    self.load()

    def test_every_array_hash_and_byte_count_required(self):
        for field in ('array_hashes', 'logical_array_bytes'):
            original = deepcopy(self.frame[field])
            if field == 'array_hashes':
                self.frame[field]['query_bits'] = '0'*64
            else:
                self.frame[field] += 1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'array hash'):
                self.load()
            self.frame[field] = original

    def test_wrong_counts_cannot_pass_even_when_container_is_unchanged(self):
        original = deepcopy(self.frame['counts'])
        for fault in ('total_pixels', 'groups', 'candidate_occurrences', 'both_exterior_candidates',
                      'held_self_missing_on_supported', 'reason', 'side_state', 'bool_count'):
            with self.subTest(fault=fault):
                self.frame['counts'] = deepcopy(original)
                if fault == 'reason':
                    self.frame['counts']['reasons']['candidate'] += 1
                elif fault == 'side_state':
                    self.frame['counts']['query_states_on_supported']['observed'] += 1
                elif fault == 'bool_count':
                    self.frame['counts']['held_self_missing_on_supported'] = False
                else:
                    self.frame['counts'][fault] += 1
                with self.assertRaisesRegex(ValueError, 'population counts'):
                    self.load()

    def test_current_mask_hash_cannot_be_replaced_by_incoming_or_changed_population(self):
        item = self.spec['masks'][1]
        item['expected_support_sha256'] = self.frame['supported_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'current V26 support mask'):
            self.load()
        self.select_frame(1)
        item['expected_support_sha256'] = self.frame['supported_sha256']
        self.arrays['reason'][0, 0] = REASONS['candidate']
        self.reseal()
        with self.assertRaisesRegex(ValueError, 'current V26 support mask'):
            self.load()

    def test_foreign_artwork_and_high_source_bits_refuse_rebound_archives(self):
        original = deepcopy(self.arrays)
        art = self.frame['contract']['drawing_id']
        foreign = next(i for i in range(49) if self.spec['source_roster'][str(i)] != art)
        for source_id in (foreign, 49, 63):
            with self.subTest(source_id=source_id):
                self.arrays = deepcopy(original)
                pixel = tuple(np.argwhere(self.arrays['query_bits'] != 0)[0])
                self.arrays['query_bits'][pixel] |= np.uint64(1) << np.uint64(source_id)
                self.reseal()
                with self.assertRaisesRegex(ValueError, 'same-art bits'):
                    self.load()

    def test_missing_held_self_cannot_be_relabelled_missing(self):
        sid = self.frame['contract']['held_source_id']
        pixel = tuple(np.argwhere(self.arrays['held_bits'] != 0)[0])
        self.arrays['held_bits'][pixel] &= ~np.uint64(1 << sid)
        self.reseal()
        with self.assertRaisesRegex(ValueError, 'held-self'):
            self.load()

    def test_invalid_packed_flags_and_states_refuse(self):
        original = deepcopy(self.arrays)
        for field, bit in (('packed_context_flags', 64), ('packed_context_flags', 128),
                           ('packed_states', 128), ('packed_states', 64), ('packed_states', 1)):
            with self.subTest(field=field, bit=bit):
                self.arrays = deepcopy(original)
                self.arrays[field][0, 0] ^= np.uint8(bit)
                self.reseal()
                with self.assertRaisesRegex(ValueError, 'state|flag'):
                    self.load()

    def test_exterior_is_not_an_empty_context_and_cannot_overlap_members(self):
        original = deepcopy(self.arrays)
        exterior = (original['packed_context_flags'] & 2) != 0
        observed = original['query_bits'] != 0
        for fault in ('unmarked_exterior', 'exterior_with_members', 'invisible_members', 'empty_censored'):
            with self.subTest(fault=fault):
                self.arrays = deepcopy(original)
                pixel = tuple(np.argwhere(exterior if fault in ('unmarked_exterior', 'empty_censored') else observed)[0])
                if fault == 'unmarked_exterior':
                    self.arrays['packed_context_flags'][pixel] &= np.uint8(253)
                elif fault == 'exterior_with_members':
                    self.arrays['packed_context_flags'][pixel] |= np.uint8(2)
                elif fault == 'invisible_members':
                    self.arrays['packed_context_flags'][pixel] &= np.uint8(251)
                else:
                    self.arrays['packed_context_flags'][pixel] |= np.uint8(1)
                self.reseal()
                with self.assertRaisesRegex(ValueError, 'flags|states|group'):
                    self.load()

    def test_changed_group_keys_counts_order_and_dtype_refuse_rebound_archives(self):
        original = deepcopy(self.arrays)
        self.assertGreater(len(original['group_keys']), 1)
        for fault in ('mass', 'zero_mass', 'duplicate', 'order', 'key', 'dtype', 'lost_group'):
            with self.subTest(fault=fault):
                self.arrays = deepcopy(original)
                if fault == 'mass':
                    self.arrays['group_counts'][0] += 1
                elif fault == 'zero_mass':
                    self.arrays['group_counts'][0] = 0
                elif fault == 'duplicate':
                    self.arrays['group_keys'][1] = self.arrays['group_keys'][0]
                elif fault == 'order':
                    self.arrays['group_keys'] = self.arrays['group_keys'][::-1].copy()
                elif fault == 'key':
                    self.arrays['group_keys'][-1, 0] ^= np.uint64(1 << 63)
                elif fault == 'dtype':
                    self.arrays['group_counts'] = self.arrays['group_counts'].astype(np.uint64)
                else:
                    self.arrays['group_keys'] = self.arrays['group_keys'][:-1]
                    self.arrays['group_counts'] = self.arrays['group_counts'][:-1]
                self.reseal()
                with self.assertRaises(ValueError):
                    self.load()

    def test_nonfinite_context_background_words_refuse(self):
        self.arrays['query_background_bits'][0, 0, 0] = np.array(np.nan, np.float32).view(np.uint32)
        self.reseal()
        with self.assertRaisesRegex(ValueError, 'finite float32 colors'):
            self.load()

    def test_frame_identity_geometry_and_source_roster_associations_refuse(self):
        original = deepcopy(self.frame)
        for field, value in (('source_ids', list(reversed(self.frame['contract']['source_ids']))),
                             ('query_position', [99, 99]), ('held_position', [99, 99]),
                             ('drawing_id', 'unknown'), ('held_source_id', True)):
            with self.subTest(field=field):
                self.frame = deepcopy(original)
                self.frame['contract'][field] = value
                with self.assertRaisesRegex(ValueError, 'provenance'):
                    self.load()
        self.frame = deepcopy(original)
        self.spec['source_roster'].pop('48')
        with self.assertRaisesRegex(ValueError, 'source receipt'):
            self.load()

    def test_rebound_source_geometry_mismatch_refuses(self):
        path = self.source['arrays_path']
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        arrays['translations'][0, 0] += 2
        np.savez_compressed(path, **arrays)
        self.source['arrays_sha256'] = sha(path)
        report = read(self.source['path'])
        report['context_archive']['sha256'] = self.source['arrays_sha256']
        report['array_hashes'] = {name: _array_sha(value) for name, value in arrays.items()}
        atomic_json(Path(self.source['path']), report)
        self.source['sha256'] = sha(self.source['path'])
        self.frame['contract']['context_provenance'] = self.source['path']+'@'+self.source['sha256']
        with self.assertRaisesRegex(ValueError, 'geometry'):
            self.load()

    def test_late_file_or_caller_metadata_mutation_refuses(self):
        actual_verify = reader.verify_files
        for fault in ('frame', 'source', 'current', 'metadata'):
            with self.subTest(fault=fault):
                target = (self.frame['arrays_path'] if fault == 'frame' else self.source['path']
                    if fault == 'source' else self.own_mask()['path'] if fault == 'current' else None)
                original_bytes = Path(target).read_bytes() if target else None
                original_counts = deepcopy(self.frame['counts'])
                calls = []

                def verify(bindings):
                    calls.append(True)
                    if len(calls) == 2:
                        if target:
                            Path(target).write_bytes(b'late corruption')
                        else:
                            self.frame['counts']['candidate_occurrences'] += 1
                    actual_verify(bindings)

                try:
                    if fault == 'metadata':
                        actual_source = reader._source_geometry

                        def mutate(*args):
                            result = actual_source(*args)
                            self.frame['counts']['candidate_occurrences'] += 1
                            return result

                        with patch.object(reader, '_source_geometry', side_effect=mutate):
                            with self.assertRaisesRegex(ValueError, 'metadata changed'):
                                self.load()
                    else:
                        with patch.object(reader, 'verify_files', side_effect=verify):
                            with self.assertRaises(ValueError):
                                self.load()
                finally:
                    if target:
                        Path(target).write_bytes(original_bytes)
                    self.frame['counts'] = original_counts


if __name__ == '__main__':
    unittest.main()
