import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from probes.probe_paired_sources import (
    PRODUCERS, _score_control_batch, analyze_case, canvas_mask, extract_sources, integer_translation, load_registry,
    plan_case, save_arrays, select_witnesses, write,
)
from probes.v15_scene_pipeline import observation_hash


def matrix(x, y):
    value = np.eye(3)
    value[:2, 2] = [x, y]
    return value


class GeometryOnly:
    def __init__(self, source_id, translation, drawing_id='a'):
        self.source_id, self.drawing_id = source_id, drawing_id
        self.local_to_screen = matrix(*translation)
        self.unoccluded = np.ones((12, 20), bool)

    @property
    def image(self):
        raise AssertionError('geometry selection read artwork')

    @property
    def background(self):
        raise AssertionError('geometry selection read background color')


class TinySourceCase:
    source_ids = tuple(range(49))
    screen_shape, local_shape = (12, 20), (5, 7)

    @property
    def truth(self):
        raise AssertionError('source probe accessed target truth')

    def source_observation(self, i):
        m = matrix(i % 7-2, 3)
        background = np.full((*self.screen_shape, 3), 70+i/10)
        image = background+1
        image[canvas_mask(self.screen_shape, self.local_shape, m[:2, 2])] = 180
        visible = np.ones(self.screen_shape, bool)
        visible[6, :] = False
        return CompositeObservation(i, 'a' if i < 25 else 'b', i/24,
            image, background, m, visible)


class PairedSourceProbeTests(unittest.TestCase):
    def test_transitive_json_hash_and_import_helpers_are_frozen(self):
        self.assertIn('probes/regression_profile_stage.py', PRODUCERS)
        self.assertIn('tools/layered.py', PRODUCERS)
        self.assertEqual(len(PRODUCERS), len(set(PRODUCERS)))

    def test_geometry_selection_never_reads_artwork_or_background(self):
        previous, current = GeometryOnly(0, (-2, 3)), GeometryOnly(1, (1, 3))
        xy, population = select_witnesses(previous, current, (5, 7), maximum=4)
        expected_mask = canvas_mask((12, 20), (5, 7), (-2, 3)) & canvas_mask((12, 20), (5, 7), (1, 3))
        indices = np.flatnonzero(expected_mask)
        self.assertEqual(population, 20)
        expected = indices[np.linspace(0, 19, 4, dtype=np.int64)]
        np.testing.assert_array_equal(xy[:, 1]*20+xy[:, 0], expected)

    def test_redraw_stationary_and_invisible_pairs_have_no_witness(self):
        p = GeometryOnly(0, (2, 3))
        for q in (GeometryOnly(1, (2, 3)), GeometryOnly(1, (3, 3), 'b')):
            xy, count = select_witnesses(p, q, (5, 7))
            self.assertEqual((xy.shape, count), ((0, 2), 0))
        q = GeometryOnly(1, (3, 3))
        q.unoccluded[:] = False
        self.assertEqual(len(select_witnesses(p, q, (5, 7))[0]), 0)

    def test_nonadjacent_or_fractional_geometry_is_rejected(self):
        with self.assertRaises(ValueError):
            select_witnesses(GeometryOnly(0, (0, 0)), GeometryOnly(2, (1, 0)), (4, 4))
        with self.assertRaises(ValueError):
            integer_translation(matrix(.1, 0))
        with self.assertRaises(ValueError):
            select_witnesses(GeometryOnly(0, (0, 0)), GeometryOnly(1, (1, 0)), (4, 4), maximum=True)

    def test_registry_replays_to_same_screen_at_distinct_canonical_texels(self):
        case = TinySourceCase()
        meta = dict(key='tiny', source_hashes={str(i): observation_hash(case.source_observation(i)) for i in case.source_ids})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            plan = plan_case(case, meta, path)
            arrays = load_registry(path, plan)
            canonical, translations = arrays['canonical_xy'], arrays['translations']
            np.testing.assert_array_equal(canonical[:, 0]+translations[arrays['target_indices']], arrays['screen_xy'])
            np.testing.assert_array_equal(canonical[:, 1]+translations[arrays['source_indices']], arrays['screen_xy'])
            self.assertTrue(np.all(np.any(canonical[:, 0] != canonical[:, 1], axis=1)))
            self.assertEqual(plan['source_hashes'], meta['source_hashes'])
            self.assertFalse(plan['selection_uses_artwork_or_quality'])

    def test_packet_excludes_other_art_occlusion_and_covered_grain(self):
        case = TinySourceCase()
        meta = dict(key='tiny', source_hashes={str(i): observation_hash(case.source_observation(i)) for i in case.source_ids})
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            registry = load_registry(directory, plan_case(case, meta, directory))
            packet = extract_sources(case, meta, registry)
        for t in case.source_ids:
            obs = case.source_observation(t)
            known = obs.unoccluded & ~canvas_mask(case.screen_shape, case.local_shape,
                integer_translation(obs.local_to_screen))
            np.testing.assert_array_equal((packet['known_bits'] & (np.uint64(1) << t)) != 0, known)
            np.testing.assert_array_equal(packet['null_residuals'][t, ~known], 0)
            np.testing.assert_allclose(packet['null_residuals'][t, known], obs.image[known]-obs.background[known])
            for row in range(len(registry['source_indices'])):
                if registry['drawing_ids'][registry['target_indices'][row]] != obs.drawing_id:
                    self.assertFalse(packet['visible'][row, :, t].any())
        self.assertTrue(np.all(packet['original'][~packet['visible']] == 0))
        self.assertTrue(np.all(packet['background'][~packet['visible']] == 0))

    def test_source_or_registry_mutation_is_not_accepted(self):
        case = TinySourceCase()
        meta = dict(key='tiny', source_hashes={str(i): observation_hash(case.source_observation(i)) for i in case.source_ids})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            plan = plan_case(case, meta, path)
            registry = load_registry(path, plan)
            meta['source_hashes']['0'] = 'not the original'
            with self.assertRaises(ValueError):
                extract_sources(case, meta, registry)
            plan['registry']['sha256'] = 'changed'
            with self.assertRaises(ValueError):
                load_registry(path, plan)

    def test_diagnostic_writes_never_replace_prior_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            save_arrays(path/'test.npz', a=np.arange(4))
            with self.assertRaises(FileExistsError):
                save_arrays(path/'test.npz', a=np.zeros(4))
            write(path/'test.json', dict(status='preserved'))
            with self.assertRaises(FileExistsError):
                write(path/'test.json', dict(status='overwritten'))
            self.assertEqual(json.loads((path/'test.json').read_text())['status'], 'preserved')

    def test_complete_probe_keeps_unavailable_conditioning_separate_from_raw(self):
        case = TinySourceCase()
        meta = dict(key='tiny', condition='grain', source_hashes={str(i): observation_hash(case.source_observation(i)) for i in case.source_ids})
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            registry = load_registry(directory, plan_case(case, meta, directory))
            with patch('probes.probe_paired_sources.metric_and_clean',
                    return_value=(np.eye(3), False, dict(status='test_source_calibration'))):
                report = analyze_case(case, meta, directory, registry, {})
            self.assertEqual(report['status'], 'complete')
            self.assertGreater(report['raw']['available'], 0)
            self.assertEqual(report['conditioned']['available'], 0)
            self.assertEqual(report['matched_controls'], 0)
            self.assertFalse(report['source_truth_or_error_map_access'])
            self.assertEqual(report['original_sources_verified'], 49)
            self.assertFalse(report['output_modified'])
            with np.load(directory/'fold-corrections.npz', allow_pickle=False) as corrections:
                self.assertFalse(corrections['available'].any())

    def test_control_batch_uses_original_background_and_conditions_joint_noise(self):
        from probes.paired_source_diagnostic import compute_held_exclusion
        b = np.broadcast_to(np.array([[30., 80., 110., 150., 180., 210., 50.],
            [40., 90., 120., 160., 190., 220., 60.]])[None, ..., None], (1, 2, 7, 3)).copy()
        visible = np.ones(b.shape[:-1], bool)
        registry = dict(source_ids=np.arange(7), drawing_ids=['a']*7,
            source_indices=np.array([0]), target_indices=np.array([1]))
        excluded = compute_held_exclusion(b, visible, **registry)['held_excluded']
        noise = np.zeros((2, 2, 7, 3))
        noise[1] = np.arange(7)[None, :, None]-3.
        available = np.ones(noise.shape[:-1], bool)
        scored, summary = _score_control_batch(registry, b, visible, excluded, np.eye(3),
            np.array([0, 0]), noise, noise, available)
        self.assertTrue(scored['available'].all())
        np.testing.assert_allclose(scored['profile_alpha'][0, 1], 1., atol=1e-12, rtol=0)
        np.testing.assert_allclose(scored['profile_alpha'][1, 1], .5, atol=1e-12, rtol=0)
        np.testing.assert_allclose(scored['losses'][:, 1, :, 3], 0., atol=1e-18, rtol=0)
        self.assertTrue(np.all(scored['losses'][1, 1, :, 0] > 1.))
        self.assertEqual(summary['fractional-conditioned']['available'], 2)
        available[1, 0, 1] = False
        scored, summary = _score_control_batch(registry, b, visible, excluded, np.eye(3),
            np.array([0, 0]), noise, noise, available)
        self.assertTrue(scored['available'][:, 0].all())
        self.assertFalse(scored['available'][:, 1, 1].any())
        self.assertEqual(summary['opaque-conditioned']['unavailable'], 1)


if __name__ == '__main__':
    unittest.main()
