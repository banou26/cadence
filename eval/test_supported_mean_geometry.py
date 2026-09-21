"""Tiny complete-clock geometry controls, not native interpolation evidence."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_chunked_context_scoring import ArrayProvider
from probes import chunked_context_scoring as scoring
from probes import moving_context_validation as reference
from probes import supported_mean_geometry as subject


def fixture():
    translations = np.column_stack((np.arange(49)*2, np.zeros(49))).astype(np.int64)
    identities = np.array(['a' if i % 2 == 0 else 'b' for i in range(49)], dtype='<U1')
    known = np.full((40, 200), (1 << 49)-1, np.uint64)
    contract = dict(case_id='coast-grain', output_index=1, drawing_id='a',
        held_source_id=0, source_ids=list(range(0, 49, 2)), query_position=[1, 0],
        held_position=[0, 0], local_shape=[4, 4], screen_shape=list(known.shape),
        clean=False, anchor=False, context_membership_confirmed=True,
        accepted_support_provenance='synthetic current V26 mask',
        context_provenance='synthetic complete original contexts',
        exterior_confirmed=True, exterior_provenance='synthetic independent exterior')
    both = (1 << 0) | (1 << 12) | (1 << 48)
    key = np.array([both, both, 0, 0], np.uint64)
    return translations, identities, known, contract, key


def prepared(t, ids, known, contract, key, count=19, group_id=0):
    geometry = subject.SupportedMeanGeometry(contract['case_id'], t, ids, known)
    return geometry, geometry.freeze_group(contract, key, count, group_id=group_id)


class SupportedMeanGeometryTests(unittest.TestCase):
    def assert_stencil(self, actual, expected):
        for name in ('source_ids', 'offsets', 'weights'):
            a, b = getattr(actual, name), getattr(expected, name)
            self.assertEqual((a.dtype, a.shape, a.tobytes()), (b.dtype, b.shape, b.tobytes()))

    def test_complete_sparse_absolute_paths_and_all_three_variants(self):
        t, ids, known, contract, key = fixture()
        geometry, (group, search, identity) = prepared(t, ids, known, contract, key)
        expected = reference.stencils(t, [1, 0], [0, 0], list(map(int, key[:2])))
        for actual, wanted in zip(group.stencils, expected): self.assert_stencil(actual, wanted)
        np.testing.assert_array_equal(group.stencils[0].source_ids, [0, 0, 12, 12, 48, 48])
        np.testing.assert_array_equal(group.stencils[0].offsets, [[-1, 0], [0, 0],
            [23, 0], [24, 0], [95, 0], [96, 0]])
        np.testing.assert_array_equal(group.stencils[0].weights, [1/3, -1/3]*3)
        self.assertEqual(len(group.stencils[1].weights), 0)
        self.assertEqual(len(group.stencils[2].weights), 0)
        self.assertEqual(identity['bits'], list(map(int, key[:2])))
        self.assertEqual(identity['source_ids'], list(range(0, 49, 2)))
        self.assertEqual(identity['source_geometry_hashes'], dict(geometry.hashes))
        self.assertFalse(identity['empty_noise_stencil_is_native_identity'])
        self.assertEqual((group.group_id, group.occurrences, search['axis']), (0, 19, 1))

    def test_search_anchor_order_and_control_masks_match_reference(self):
        t, ids, known, contract, key = fixture()
        key[:2] = [(1 << 0) | (1 << 12), (1 << 0) | (1 << 48)]
        _, (group, search, _) = prepared(t, ids, known, contract, key)
        tx, vx, meta = reference.select_anchors(known, t, group.stencils[0], **dict(subject.SEARCH))
        np.testing.assert_array_equal(group.anchors, np.concatenate((tx, vx)))
        self.assertEqual(group.training, len(tx))
        self.assertEqual(search['searched'], meta['searched'])
        self.assertEqual(search['found'], meta['found'])
        self.assertEqual(search['bands'], [list(b) for b in meta['bands']])
        for index, stencil in enumerate(group.stencils[1:], 1):
            expected = reference.footprint_available(known, group.anchors, stencil)
            expected &= np.concatenate([reference.footprint_in_band(xy, stencil, meta['axis'], band)
                for xy, band in zip((tx, vx), meta['bands'])])
            np.testing.assert_array_equal(group.available[:, index], expected)
        self.assertTrue(group.available[:, 0].all())
        self.assertLessEqual(group.training, 256)
        self.assertLessEqual(len(group.anchors)-group.training, 128)

    def test_control_certification_uses_same_primary_anchors(self):
        t, ids, known, contract, key = fixture()
        key[:2] = [(1 << 0) | (1 << 12), (1 << 0) | (1 << 48)]
        _, (before, _, _) = prepared(t, ids, known, contract, key)
        x, y = before.anchors[0]
        known[y, x] &= np.uint64(((1 << 64)-1) ^ (1 << 12))
        _, (group, _, _) = prepared(t, ids, known, contract, key)
        np.testing.assert_array_equal(group.anchors[0], [x, y])
        self.assertTrue(group.available[0, 0])
        self.assertFalse(group.available[0, 1])
        self.assertTrue(group.available[:, 1].any())

    def test_wrong_offset_control_must_stay_wholly_inside_primary_band(self):
        t, ids, known, contract, key = fixture()
        t[1] = [2, 16]
        t[12] = [24, 20]
        contract['query_position'] = [1, 6]
        key[:2] = [1 << 12, 1 << 0]
        _, (group, search, _) = prepared(t, ids, known, contract, key)
        self.assertGreater(len(group.anchors), 0)
        self.assertEqual(search['axis'], 1)
        self.assertTrue(group.available[:, 0].all())
        self.assertTrue(group.available[:, 1].all())
        self.assertFalse(group.available[:, 2].all())
        for xy, valid, band in zip((group.anchors[:group.training], group.anchors[group.training:]),
                (group.available[:group.training, 2], group.available[group.training:, 2]), group.bands):
            self.assertTrue(reference.footprint_in_band(xy[valid], group.stencils[2], group.axis, band).all())

    def test_cancelled_controls_still_report_nonzero_paired_target(self):
        t, ids, known, contract, key = fixture()
        _, (group, _, _) = prepared(t, ids, known, contract, key)
        y, x = np.indices(known.shape)
        common = np.sin(x/7)+np.cos(y/9)
        residuals = np.stack([(common*np.cos(i/5)+np.sin(x/3+y/4)*.01*i)[..., None]
            *np.array([1., .7, -.2]) for i in range(49)])
        result = scoring.score_chunk([group], known, ArrayProvider(residuals))
        modes = result['scores'][0]['modes']
        self.assertGreater(modes['paired']['maximum_absolute_error'], 0)
        for name in ('fixed_screen', 'wrong_held_offset'):
            self.assertEqual(modes[name]['status'], 'exact_algebraic_cancellation')
            self.assertGreater(modes[name]['primary_target_validation']['maximum_absolute_error'], 0)
            self.assertTrue(modes[name]['not_native_image_equality'])

    def test_both_exterior_and_actual_cancellation_preserve_occurrence_mass(self):
        t, ids, known, contract, key = fixture()
        key = np.array([0, 0, 1, 1], np.uint64)
        _, (group, search, identity) = prepared(t, ids, known, contract, key, count=999)
        self.assertEqual(group.occurrences, 999)
        self.assertEqual(len(group.anchors), 0)
        self.assertTrue(search['algebraic_cancellation'])
        self.assertEqual(identity['exterior'], [True, True])
        self.assertFalse(identity['empty_noise_stencil_is_native_identity'])
        for stencil in group.stencils: self.assertEqual(len(stencil.weights), 0)
        t[1] = t[0]
        contract['query_position'] = [0, 0]
        key = np.array([1, 1, 0, 0], np.uint64)
        _, (group, search, identity) = prepared(t, ids, known, contract, key)
        self.assertEqual(group.occurrences, 19)
        self.assertTrue(search['algebraic_cancellation'])
        self.assertEqual(identity['exterior'], [False, False])

    def test_one_exterior_side_is_not_dropped(self):
        t, ids, known, contract, _ = fixture()
        for key in (np.array([0, 1, 1, 0], np.uint64), np.array([1, 0, 0, 1], np.uint64)):
            _, (group, search, identity) = prepared(t, ids, known, contract, key)
            self.assertEqual(group.occurrences, 19)
            self.assertFalse(search['algebraic_cancellation'])
            self.assertEqual(len(group.stencils[0].weights), 1)
            self.assertEqual(identity['exterior'], list(map(bool, key[2:])))

    def test_zero_certification_retains_insufficient_group_without_scoring(self):
        t, ids, known, contract, key = fixture()
        known[:] = 0
        with patch.object(reference, 'score_case', side_effect=AssertionError('residual accessed')):
            _, (group, search, _) = prepared(t, ids, known, contract, key)
        self.assertEqual(group.occurrences, 19)
        self.assertEqual(len(group.anchors), 0)
        self.assertFalse(search['algebraic_cancellation'])
        self.assertEqual(search['found'], [0, 0])
        self.assertTrue(search['unavailable_is_bounded_search_only'])

    def test_unused_source_geometry_still_changes_search_axis(self):
        t, ids, known, contract, key = fixture()
        _, (old, before, identity_a) = prepared(t, ids, known, contract, key)
        t[47, 1] = 500
        _, (new, after, identity_b) = prepared(t, ids, known, contract, key)
        for a, b in zip(old.stencils, new.stencils): self.assert_stencil(a, b)
        self.assertEqual((before['axis'], after['axis']), (1, 0))
        self.assertNotEqual(identity_a['source_geometry_hashes'], identity_b['source_geometry_hashes'])

    def test_geometry_and_scoring_arrays_do_not_retain_writable_aliases(self):
        t, ids, known, contract, key = fixture()
        geometry, (group, search, identity) = prepared(t, ids, known, MappingProxyType(contract), key)
        expected = dict(geometry.hashes)
        t[:] = 9
        ids[:] = 'b'
        known[:] = 0
        contract['source_ids'].clear()
        key[:] = 0
        search['bands'][0][0] = 123
        identity['source_geometry_hashes']['known_bits'] = 'changed'
        self.assertEqual(dict(geometry.hashes), expected)
        self.assertEqual(group.bands[0][0], 0)
        for array in (geometry.translations, geometry.drawing_ids, geometry.known_bits,
                group.anchors, group.available, group.stencils[0].weights):
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError): array.setflags(write=True)
        with self.assertRaises(FrozenInstanceError): geometry.case_id = 'other'
        with self.assertRaises(TypeError): geometry.hashes['known_bits'] = 'other'

    def test_missing_uncertified_or_wrong_art_contexts_refuse(self):
        t, ids, known, contract, key = fixture()
        cases = [([0, 1, 0, 0], {}), ([1, 0, 0, 0], {}), ([1, 1, 1, 0], {}),
            ([2, 1, 0, 0], {}), ([1, 1 << 12, 0, 0], {}), ([1 << 49, 1, 0, 0], {}),
            ([1, 1, 2, 0], {}), ([0, 1, 1, 0], {'exterior_confirmed': False}),
            ([1, 0, 0, 1], {'exterior_provenance': None})]
        for values, changes in cases:
            with self.subTest(values=values, changes=changes), self.assertRaises(ValueError):
                prepared(t, ids, known, dict(contract, **changes), np.array(values, np.uint64))
        with self.assertRaises(ValueError): prepared(t, ids, known, contract, key.astype(np.int64))

    def test_wrong_clock_disabled_frames_roster_and_provenance_refuse(self):
        t, ids, known, contract, key = fixture()
        changes = [dict(output_index=5), dict(held_source_id=1), dict(query_position=[2, 0]),
            dict(held_position=[1, 0]), dict(drawing_id='b'), dict(source_ids=[0, 1, 2]),
            dict(source_ids=list(reversed(contract['source_ids']))), dict(clean=True), dict(anchor=True),
            dict(clean=0), dict(context_membership_confirmed=False), dict(screen_shape=[20, 200]),
            dict(accepted_support_provenance=''), dict(context_provenance=''), dict(query_position=[1., 0])]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                prepared(t, ids, known, dict(contract, **change), key)
        for count in (0, -1, True, 1.5, known.size+1):
            with self.subTest(count=count), self.assertRaises(ValueError):
                prepared(t, ids, known, contract, key, count=count)
        for group_id in (-1, True, 1.5):
            with self.subTest(group_id=group_id), self.assertRaises(ValueError):
                prepared(t, ids, known, contract, key, group_id=group_id)

    def test_incomplete_or_invalid_full_source_geometry_refuses(self):
        t, ids, known, _, _ = fixture()
        broken = known.copy(); broken[0, 0] |= np.uint64(1 << 49)
        for positions, roster, bits in ((t[:25], ids, known), (t.astype(np.float64), ids, known),
                (t, ids[:25], known), (t, ids.astype('<U2'), known), (t, ids, known.astype(np.int64)),
                (t, ids, broken), (t, ids, np.empty((0, 2), np.uint64))):
            with self.assertRaises(ValueError):
                subject.SupportedMeanGeometry('coast-grain', positions, roster, bits)
        t[48, 0] = (1 << 53)+1
        with self.assertRaises(ValueError): subject.SupportedMeanGeometry('coast-grain', t, ids, known)

    def test_arithmetic_overflow_is_refused_not_wrapped(self):
        t, ids, known, contract, key = fixture()
        t[0] = [-(1 << 62), 0]
        t[1] = t[0]
        t[48] = [1 << 62, 0]
        contract.update(held_position=list(map(int, t[0])), query_position=list(map(int, t[0])))
        with self.assertRaisesRegex(ValueError, 'offset exceeds int64'):
            prepared(t, ids, known, contract, key)

    def test_declared_producer_files_exist_and_no_calibration_claim(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(sorted(name for name in subject.NEW_PRODUCERS if not (root/name).is_file()), [])
        self.assertEqual(dict(subject.SEARCH), dict(search_cap=8192, train_cap=256, validation_cap=128, gap=8))
        for flag in ('original_residual_access', 'target_or_error_access', 'prior_scores_reused',
                'threshold_selected', 'artifact_bound_claimed', 'empty_stencil_is_native_identity'):
            self.assertFalse(subject.POLICY[flag])

    def test_actual_fresh_census_reader_to_geometry_all121_grain_and_clean_frames(self):
        from eval.test_supported_context_v26_case import fixture as source_fixture
        from probes import supported_context_v26_case as census
        from probes.supported_context_v26_frames import load_frame_groups
        from probes.regression_profile_stage import read
        for clean in (False, True):
            with self.subTest(clean=clean), TemporaryDirectory() as temp:
                root = Path(temp)
                case, _, _, spec, source, provider, _ = source_fixture(root, clean=clean)
                item = census.collect_case(spec, source, root/'frames', rows=1,
                    source_factory=lambda _: case, query_factory=lambda _: provider)
                report = read(item['path'])
                with np.load(source['arrays_path'], allow_pickle=False) as archive:
                    geometry = subject.SupportedMeanGeometry(spec['key'], archive['translations'],
                        archive['drawing_ids'], archive['known_bits'])
                total, exterior, next_id = 0, 0, 0
                for frame in report['frames']:
                    recounted = load_frame_groups(frame, spec, source, rows=1)
                    group_mass = 0
                    for key, count in zip(recounted['group_keys'], recounted['group_counts'], strict=True):
                        group, _, identity = geometry.freeze_group(recounted['contract'], key, count,
                            group_id=next_id)
                        next_id += 1
                        self.assertEqual(identity['output_index'], frame['output_index'])
                        self.assertEqual(group.occurrences, int(count))
                        group_mass += group.occurrences
                        if identity['exterior'] == [True, True]: exterior += group.occurrences
                    self.assertEqual(group_mass, recounted['counts']['candidate_occurrences'])
                    if clean or frame['output_index'] % 5 == 0: self.assertEqual(group_mass, 0)
                    total += group_mass
                self.assertEqual(total, report['counts']['candidate_occurrences'])
                self.assertEqual(exterior, report['counts']['both_exterior_candidates'])
                self.assertEqual(len(report['frames']), 121)
                if not clean:
                    self.assertGreater(total, 0)
                    self.assertGreater(exterior, 0)
                else: self.assertEqual(next_id, 0)


if __name__ == '__main__':
    unittest.main()
