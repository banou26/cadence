"""Source-only complete-screen extraction for the joint scalar-segment trial."""
from types import SimpleNamespace
import unittest

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from probes.segment_source_packets import extract_segment_sources
from probes.v15_scene_pipeline import observation_hash


def inputs():
    observations = []
    for i, dx in enumerate((-1, 0, 1, 2, 1, 0)):
        identity = 'a' if i < 3 else 'b'
        background = np.full((2, 5, 3), 20+i, np.float32)
        original = background+np.arange(10, dtype=np.float32).reshape(2, 5, 1)
        visible = np.ones((2, 5), bool)
        if i == 2:
            visible[0, 2] = False
        matrix = np.eye(3)
        matrix[0, 2] = dx
        observations.append(CompositeObservation(i, identity, i/24, original, background, matrix, visible))
    case = SimpleNamespace(source_ids=tuple(range(6)), drawing_ids=('a', 'b'),
        local_shape=(2, 3), screen_shape=(2, 5), source_observation=observations.__getitem__)
    base, proposal, selected = {}, {}, {}
    for identity in case.drawing_ids:
        support = np.ones((2, 3), bool)
        support[0, 0] = False
        base[identity] = dict(premultiplied=np.full((2, 3, 3), 40., np.float32),
            alpha=np.ones((2, 3), np.float32), supported=support)
        proposal[identity] = {key: value.copy() for key, value in base[identity].items()}
        proposal[identity]['premultiplied'][0, 1] = 41.
        proposal[identity]['alpha'][0, 1] = .5
        selected[identity] = np.zeros((2, 3), bool)
        selected[identity][0, 1] = True
    kwargs = dict(expected_hashes={str(i): observation_hash(obs) for i, obs in enumerate(observations)},
        base=base, proposal=proposal, selected=selected, outside_known={'a': True, 'b': True})
    return case, observations, kwargs


class SegmentSourcePacketTests(unittest.TestCase):
    def test_fixture_observation_wrapper_preserves_packets_and_fingerprints(self):
        from eval.inverse_drawing_fixture import InverseObservation
        case, originals, kwargs = inputs()
        expected = extract_segment_sources(case, **kwargs)
        wrappers = [InverseObservation(**vars(obs)) for obs in originals]
        case.source_observation = wrappers.__getitem__
        actual = extract_segment_sources(case, **kwargs)
        self.assertEqual(actual['report'], expected['report'])
        self.assertEqual(actual['variable_keys'], expected['variable_keys'])
        for name in actual['arrays']:
            self.assertEqual(actual['arrays'][name].tobytes(), expected['arrays'][name].tobytes())

    def test_actual_fixture_facade_replays_every_original_without_type_rejection(self):
        from eval.regression_fixture import make_regression_case
        from probes.probe_v15_multiscene import source_only
        from probes.v15_scene_pipeline import SceneStream
        case = source_only(make_regression_case('entry', screen_shape=(216, 384)))
        stream = SceneStream(case)
        stream.freeze()
        base = {identity: dict(premultiplied=np.zeros((*case.local_shape, 3), np.float32),
            alpha=np.zeros(case.local_shape, np.float32), supported=np.ones(case.local_shape, bool))
            for identity in case.drawing_ids}
        selected = {identity: np.zeros(case.local_shape, bool) for identity in case.drawing_ids}
        result = extract_segment_sources(case,
            expected_hashes={str(key): value for key, value in stream.expected.items()},
            base=base, proposal=base, selected=selected,
            outside_known={identity: True for identity in case.drawing_ids})
        self.assertEqual(result['report']['original_sources_verified_twice'], 49)
        self.assertEqual(result['arrays']['original'].shape, (0, 49, 3))

    def test_all_selected_occurrences_and_full_original_time_rows_are_retained(self):
        case, originals, kwargs = inputs()
        result = extract_segment_sources(case, **kwargs)
        arrays = result['arrays']
        self.assertEqual(result['variable_keys'], (('a', 0, 1), ('b', 0, 1)))
        np.testing.assert_array_equal(arrays['screen_xy'], [[0, 0], [1, 0], [2, 0], [3, 0]])
        np.testing.assert_array_equal(arrays['selected_counts'], [2, 3])
        x, y = arrays['screen_xy'].T
        for column, observation in enumerate(originals):
            np.testing.assert_array_equal(arrays['original'][:, column], observation.image[y, x])
            np.testing.assert_array_equal(arrays['background'][:, column], observation.background[y, x])
        self.assertEqual(result['drawing_ids'], ('a', 'a', 'a', 'b', 'b', 'b'))
        self.assertEqual(result['report']['original_sources_verified_twice'], 6)
        self.assertEqual(result['report']['retained_bytes'], sum(a.nbytes for a in arrays.values()))
        counts = result['report']['counts']
        self.assertEqual(sum(counts[name] for name in ('visible_covered', 'certified_null', 'unavailable')), 24)
        self.assertEqual(counts['selected_visible'], 5)

    def test_inactive_covered_and_unsupported_rows_are_not_known_grain(self):
        case, _, kwargs = inputs()
        result = extract_segment_sources(case, **kwargs)
        arrays = result['arrays']
        self.assertGreater(result['report']['counts']['frozen_unsupported_covered'], 0)
        inactive = arrays['visible'] & ~arrays['known_null'] & (arrays['variable_ids'] < 0)
        self.assertTrue(inactive.any())
        self.assertTrue((arrays['fixed_premultiplied'][inactive] == 40).all())
        self.assertFalse(arrays['delta_premultiplied'][inactive].any())
        self.assertFalse(arrays['delta_alpha'][inactive].any())
        self.assertFalse(arrays['fixed_premultiplied'][arrays['known_null']].any())
        self.assertTrue(result['report']['covered_frozen_estimates_are_not_known_grain'])

    def test_uncertified_exterior_is_unavailable_not_null(self):
        case, _, kwargs = inputs()
        kwargs['outside_known'] = {'a': False, 'b': False}
        result = extract_segment_sources(case, **kwargs)
        self.assertFalse(result['arrays']['known_null'].any())
        np.testing.assert_array_equal(result['arrays']['selected_counts'], [2, 3])

    def test_second_pass_rejects_changed_original_before_returning_packet(self):
        case, observations, kwargs = inputs()
        count = 0
        def source(index):
            nonlocal count
            count += 1
            obs = observations[index]
            if count > 6:
                return CompositeObservation(obs.source_id, obs.drawing_id, obs.time, obs.image+1,
                    obs.background, obs.local_to_screen, obs.unoccluded)
            return obs
        case.source_observation = source
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            extract_segment_sources(case, **kwargs)
        self.assertEqual(count, 7)

    def test_wrong_original_hash_and_fractional_transform_fail(self):
        case, observations, kwargs = inputs()
        kwargs['expected_hashes']['0'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            extract_segment_sources(case, **kwargs)
        obs = observations[0]
        matrix = obs.local_to_screen.copy()
        matrix[0, 2] = -.5
        observations[0] = CompositeObservation(0, 'a', 0, obs.image, obs.background, matrix, obs.unoccluded)
        kwargs['expected_hashes']['0'] = observation_hash(observations[0])
        with self.assertRaisesRegex(ValueError, 'whole-pixel'):
            extract_segment_sources(case, **kwargs)

    def test_proposal_cannot_change_unselected_coefficients_or_support(self):
        for change in ('premultiplied', 'supported'):
            case, _, kwargs = inputs()
            if change == 'premultiplied':
                kwargs['proposal']['a'][change][1, 1] += 1
            else:
                kwargs['proposal']['a'][change][1, 1] = False
            with self.assertRaisesRegex(ValueError, 'unselected|preserve original support'):
                extract_segment_sources(case, **kwargs)

    def test_selected_unknown_texels_and_wrong_masks_are_rejected(self):
        case, _, kwargs = inputs()
        kwargs['selected']['a'][0, 0] = True
        with self.assertRaisesRegex(ValueError, 'already be supported'):
            extract_segment_sources(case, **kwargs)
        kwargs['selected']['a'] = kwargs['selected']['a'].astype(np.uint8)
        with self.assertRaisesRegex(ValueError, 'already be supported'):
            extract_segment_sources(case, **kwargs)

    def test_memory_limit_never_subsamples_sources(self):
        case, _, kwargs = inputs()
        with self.assertRaisesRegex(ValueError, 'no subsampling'):
            extract_segment_sources(case, maximum_bytes=1, **kwargs)
        for limit in (True, 0, -1, 1.5):
            with self.assertRaisesRegex(ValueError, 'positive integer'):
                extract_segment_sources(case, maximum_bytes=limit, **kwargs)

    def test_empty_selection_still_verifies_all_originals_twice(self):
        case, _, kwargs = inputs()
        for identity in case.drawing_ids:
            kwargs['selected'][identity][:] = False
            kwargs['proposal'][identity] = kwargs['base'][identity]
        result = extract_segment_sources(case, **kwargs)
        self.assertEqual(result['arrays']['original'].shape, (0, 6, 3))
        self.assertEqual(result['variable_keys'], ())
        self.assertEqual(result['report']['original_sources_verified_twice'], 6)

    def test_double_differences_reduce_endpoint_cancellation_error(self):
        case, _, kwargs = inputs()
        kwargs['base']['a']['premultiplied'][0, 1] = np.float32(1e-7)
        result = extract_segment_sources(case, **kwargs)
        arrays = result['arrays']
        active = arrays['variable_ids'] == 0
        self.assertEqual(arrays['delta_premultiplied'].dtype, np.float64)
        endpoint = arrays['fixed_premultiplied'].astype(np.float64)+arrays['delta_premultiplied']
        np.testing.assert_array_equal(endpoint[active].astype(np.float32), np.full((2, 3), 41., np.float32))


if __name__ == '__main__':
    unittest.main()
