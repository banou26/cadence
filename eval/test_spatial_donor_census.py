"""Cardinal exterior eligibility and exact source-packet census controls."""
from types import SimpleNamespace
import unittest

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from probes import census_spatial_donors as census
from probes.probe_v15_multiscene import SourceOnlyCase
from probes.segment_source_packets import extract_segment_sources
from probes.v15_scene_pipeline import observation_hash


def fixture(*, empty=False):
    local, screen = (32, 32), (80, 80)

    def source(source_id):
        matrix = np.eye(3); matrix[:2, 2] = [source_id % 3-1, 10]
        visible = np.ones(screen, bool)
        if source_id == 2:
            visible[9, 1] = False
        if source_id == 5:
            visible[10, 1] = False
        observation = CompositeObservation(source_id=source_id, time=source_id/24,
            drawing_id='a' if source_id < 25 else 'b', local_to_screen=matrix,
            image=np.full((*screen, 3), 100, np.float32), background=np.full((*screen, 3), 100, np.float32),
            unoccluded=visible)
        return SimpleNamespace(**vars(observation))

    facade = SourceOnlyCase(tuple(range(49)), ('a', 'b'), local, screen, source,
        lambda i: 'a' if i < 25 else 'b')
    selected = {identity: np.zeros(local, bool) for identity in ('a', 'b')}
    if not empty:
        selected['a'][0, 0] = selected['a'][0, 8] = selected['a'][16, 16] = True
        selected['b'][31, 31] = True
    base = {identity: dict(premultiplied=np.full((*local, 3), 50, np.float32),
        alpha=np.full(local, .5, np.float32), supported=np.ones(local, bool)) for identity in ('a', 'b')}
    proposal = {identity: {name: value.copy() for name, value in item.items()} for identity, item in base.items()}
    meta = dict(source_hashes={str(i): observation_hash(source(i)) for i in range(49)},
        local_shape=list(local), screen_shape=list(screen), outside_known={'a': True, 'b': True})
    packet = extract_segment_sources(facade, expected_hashes=meta['source_hashes'], base=base,
        proposal=proposal, selected=selected, outside_known=meta['outside_known'])
    return facade, meta, packet


class CardinalDonorTests(unittest.TestCase):
    def test_canvas_exterior_not_estimated_silhouette(self):
        xy = np.array([[0, 0], [1, 1], [16, 16], [31, 31]], np.int64)
        donors, exterior = census.cardinal_exterior(xy, (32, 32), 1)
        np.testing.assert_array_equal(exterior, [[True, False, True, False],
            [False, False, False, False], [False, False, False, False], [False, True, False, True]])
        np.testing.assert_array_equal(donors[0], [[-1, 0], [1, 0], [0, -1], [0, 1]])
        y, x = np.mgrid[:32, :32]
        all_xy = np.column_stack((x.ravel(), y.ravel())).astype(np.int64)
        for radius in census.RADII:
            _, possible = census.cardinal_exterior(all_xy, (32, 32), radius)
            self.assertLessEqual(int(possible.sum(1).max()), 2)

    def test_crop_occlusion_and_explicit_exterior_contract(self):
        xy = np.array([[0, 0]], np.int64)
        visible = np.ones((64, 64), bool)
        np.testing.assert_array_equal(census.available_donors(xy, np.array([0, 0], np.int64), visible, (32, 32), 1, True),
            [[False, False, False, False]])
        np.testing.assert_array_equal(census.available_donors(xy, np.array([10, 10], np.int64), visible, (32, 32), 1, True),
            [[True, False, True, False]])
        visible[9, 10] = False
        np.testing.assert_array_equal(census.available_donors(xy, np.array([10, 10], np.int64), visible, (32, 32), 1, True),
            [[True, False, False, False]])
        self.assertFalse(census.available_donors(xy, np.array([10, 10], np.int64), visible, (32, 32), 1, False).any())

    def test_invalid_radius_and_inputs_fail_closed(self):
        for xy in (np.array([[-1, 0]], np.int64), np.array([[32, 1]], np.int64), np.array([[0, 0]], float)):
            with self.assertRaises(ValueError):
                census.cardinal_exterior(xy, (32, 32), 1)
        with self.assertRaises(ValueError):
            census.cardinal_exterior(np.array([[0, 0]], np.int64), (32, 32), True)
        with self.assertRaises(ValueError):
            census.available_donors(np.array([[0, 0]], np.int64), np.array([1, 1], float),
                np.ones((64, 64), bool), (32, 32), 1, True)


class SourceCensusTests(unittest.TestCase):
    def test_all49_originals_and_frozen_packet_geometry_replay(self):
        facade, meta, packet = fixture()
        arrays, report = census.census_case(facade, meta, packet['variable_keys'], packet['arrays'], packet['drawing_ids'])
        self.assertEqual(report['all']['selected_texels'], 4)
        np.testing.assert_array_equal(arrays['visible_counts'], packet['arrays']['selected_counts'])
        self.assertEqual(arrays['center_state'][0, 0], 1)
        self.assertEqual(arrays['center_state'][0, 5], 2)
        self.assertEqual(arrays['center_state'][0, 2], 3)
        self.assertEqual(arrays['center_state'][0, 25], 0)
        self.assertEqual(arrays['donor_bitmasks'][0, 2, 0], 1)
        self.assertEqual(arrays['donor_bitmasks'][0, 1, 0], 4)
        self.assertEqual(report['all']['visible_source_occurrences'], int(packet['arrays']['selected_counts'].sum()))
        for radius in census.RADII:
            row = report['all']['radii'][str(radius)]
            self.assertEqual(sum(row['visible_source_donor_count_histogram']), report['all']['visible_source_occurrences'])
            self.assertEqual(sum(row['unique_texel_max_donor_count_histogram']), 4)

    def test_empty_clean_registry_still_verifies_all49_sources(self):
        facade, meta, packet = fixture(empty=True)
        arrays, report = census.census_case(facade, meta, packet['variable_keys'], packet['arrays'], packet['drawing_ids'])
        self.assertEqual(arrays['center_state'].shape, (0, 49))
        self.assertEqual(report['all']['selected_texels'], 0)
        changed = dict(meta, source_hashes=dict(meta['source_hashes'], **{'48': '0'*64}))
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            census.census_case(facade, changed, packet['variable_keys'], packet['arrays'], packet['drawing_ids'])

    def test_does_not_read_fitted_coefficients_residual_rgb_or_weights(self):
        facade, meta, packet = fixture()
        arrays = {name: value for name, value in packet['arrays'].items() if name in census.PACKET_FIELDS}
        result, report = census.census_case(facade, meta, packet['variable_keys'], arrays, packet['drawing_ids'])
        self.assertEqual(report['all']['selected_texels'], 4)
        self.assertEqual(len(result['canonical_xy']), 4)

    def test_refreshed_packet_art_or_visibility_claim_cannot_change_counts(self):
        facade, meta, packet = fixture()
        for name in ('selected_counts', 'variable_ids', 'visible', 'known_null', 'translations'):
            with self.subTest(name=name):
                arrays = {field: value.copy() for field, value in packet['arrays'].items()}
                value = arrays[name]
                value.flat[0] = not value.flat[0] if value.dtype == bool else value.flat[0]+1
                with self.assertRaises(ValueError):
                    census.census_case(facade, meta, packet['variable_keys'], arrays, packet['drawing_ids'])
        drawings = list(packet['drawing_ids']); drawings[0] = 'b'
        with self.assertRaisesRegex(ValueError, 'artwork'):
            census.census_case(facade, meta, packet['variable_keys'], packet['arrays'], drawings)


if __name__ == '__main__':
    unittest.main()
