"""Exact frozen-output replay and separation of training from verification."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from cadence import motion_discovery
from cadence.camera import _errors
from cadence.proposal_pool_replay import (AUDITED_CAMERA_SHA256, AUDITED_MOTION_DISCOVERY_SHA256, replay_training_pool,
                                         verify_and_expand)


SHAPE = (640, 960)
CONFIG = dict(min_inliers=16, max_motions=4, ransac_threshold=1.5, validation_block_size=24)


def fixture(config=None):
    config = CONFIG if config is None else config
    p = np.random.default_rng(831).uniform([80, 80], [760, 480], (240, 2))
    q = p + np.where((p[:, 0] > 420)[:, None], [5., 1.], [-3., 0.])
    q += np.random.default_rng(19).normal(0, .15, p.shape)
    return motion_discovery.discover_correspondence_motions(p, q, SHAPE, **config, seed=73).to_dict()


def pool(d, config=None, digest=AUDITED_MOTION_DISCOVERY_SHA256):
    return replay_training_pool(d, SHAPE, CONFIG if config is None else config, archived_producer_sha256=digest,
                                archived_camera_sha256=AUDITED_CAMERA_SHA256)


def verify(d, frozen, config=None):
    return verify_and_expand(d, frozen, SHAPE, CONFIG if config is None else config,
                             archived_producer_sha256=AUDITED_MOTION_DISCOVERY_SHA256,
                             archived_camera_sha256=AUDITED_CAMERA_SHA256)


class ProposalPoolReplayTests(unittest.TestCase):
    def test_real_generator_reproduces_every_original_field(self):
        d = fixture()
        before = deepcopy(d)
        result = verify(d, pool(d))
        self.assertTrue(result['original_discovery_exact'])
        self.assertEqual(result['expanded_discovery'], d)
        self.assertEqual(d, before)
        self.assertFalse(result['original_historical_flags_invented'])

    def test_training_pool_is_invariant_to_holdout_targets_and_old_flags(self):
        d = fixture()
        frozen = pool(d)
        changed = deepcopy(d)
        for row in d['diagnostics']['test_indices']:
            changed['target_points'][row][0] += 2.
        for h in changed['hypotheses']:
            h['validated'] = not h['validated']
        self.assertEqual(pool(changed), frozen)
        with self.assertRaisesRegex(ValueError, 'does not exactly reproduce'):
            verify(changed, frozen)

    def test_pool_generation_does_not_read_reserved_targets(self):
        class Reserved:
            def __float__(self):
                raise AssertionError('reserved target was read during training replay')
        d = fixture()
        expected = pool(d)
        for row in d['diagnostics']['test_indices']:
            d['target_points'][row] = Reserved()
        self.assertEqual(pool(d), expected)

    def test_truncated_pool_keeps_missing_historical_flags_unknown(self):
        config = dict(CONFIG, max_motions=1)
        calls = []
        def fixed_pool(source, target, threshold, minimum_training, maximum, seed):
            calls.append((len(source), maximum, seed))
            results = []
            for dx, dy in ((-3., 0.), (5., 1.)):
                m = np.eye(3)
                m[:2, 2] = dx, dy
                errors = _errors(source, target, m)
                results.append(dict(model='translation', matrix=m, error=errors,
                    score=float(np.maximum(0, 1 - (errors / threshold)**2).sum() - 1),
                    family='instrumented_test_pool', peel_threshold=.5))
            return results
        with patch.object(motion_discovery, '_proposal_pool', side_effect=fixed_pool):
            d = fixture(config)
            self.assertEqual(len(d['hypotheses']), 1)
            self.assertEqual(d['diagnostics']['candidate_pool_size'], 2)
            result = verify(d, pool(d, config), config)
        expanded = result['expanded_discovery']
        self.assertEqual(result['regenerated_hypotheses'], 1)
        self.assertEqual(expanded['hypotheses'][0], d['hypotheses'][0])
        self.assertIsNone(expanded['hypotheses'][1]['validated'])
        self.assertIsNone(expanded['hypotheses'][1]['original_validated'])
        self.assertTrue(all(maximum == 1 and seed == 73 for _, maximum, seed in calls))
        self.assertTrue(all(count == len(d['diagnostics']['training_indices']) for count, _, _ in calls))

    def test_refuses_changed_producer_prefix_pool_and_original_validation(self):
        d = fixture()
        frozen = pool(d)
        with self.assertRaises(ValueError):
            pool(d, digest='0' * 64)
        changed = deepcopy(d)
        changed['hypotheses'].reverse()
        with self.assertRaisesRegex(ValueError, 'prefix/order/matrix'):
            pool(changed)
        changed_pool = deepcopy(frozen)
        changed_pool['proposals'][0]['matrix'][0][2] += .001
        with self.assertRaisesRegex(ValueError, 'frozen training pool changed'):
            verify(d, changed_pool)
        changed = deepcopy(d)
        changed['hypotheses'][0]['validated'] = not changed['hypotheses'][0]['validated']
        with self.assertRaisesRegex(ValueError, 'hypotheses does not exactly reproduce'):
            verify(changed, frozen)

    def test_recorded_fold_order_and_configuration_must_reproduce(self):
        d = fixture()
        changed = deepcopy(d)
        changed['diagnostics']['test_indices'].reverse()
        with self.assertRaisesRegex(ValueError, 'diagnostics do not exactly reproduce'):
            verify(changed, pool(changed))
        with self.assertRaises(ValueError):
            pool(d, dict(CONFIG, ransac_threshold=2.))
        with self.assertRaises(ValueError):
            pool(d, dict(CONFIG, min_inliers=18))

    def test_camera_dependency_requires_both_original_binding_and_current_match(self):
        d = fixture()
        with self.assertRaisesRegex(ValueError, 'camera fitting dependency'):
            replay_training_pool(d, SHAPE, CONFIG, archived_producer_sha256=AUDITED_MOTION_DISCOVERY_SHA256,
                                 archived_camera_sha256='0' * 64)
        from cadence import camera
        from pathlib import Path
        original_read = Path.read_bytes
        def changed_camera(path):
            return b'changed camera dependency' if path == Path(camera.__file__) else original_read(path)
        with patch.object(Path, 'read_bytes', changed_camera):
            with self.assertRaisesRegex(ValueError, 'camera fitting dependency'):
                pool(d)


if __name__ == '__main__':
    unittest.main()
