"""Experimental center-connected aggregation of raw candidate matching costs.

This is a bounded adaptation of adaptive/geodesic support aggregation, not a
paper reproduction, object segmentation, ownership inference, or compositing
mask. Target-only supports are identical for every candidate. Neither images
nor candidate geometry are changed. In particular, newly disoccluded flat
background may still fit a wrong transform: connectivity cannot prove ownership.
"""
from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import maximum_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.motion_evidence import _frames


@dataclass(frozen=True)
class ConnectedCosts:
    costs: np.ndarray
    support_mass: np.ndarray
    support_count: np.ndarray
    valid: np.ndarray


def _channels(image):
    b, g, r = cv2.split(image)
    return np.stack((b, g, r, (b - r) / 2, g - (b + r) / 2), axis=2)


def _finish(costs, mass, count, valid):
    for value in (costs, mass, count, valid):
        value.setflags(write=False)
    return ConnectedCosts(costs, mass, count, valid)


def connected_costs(first, second, evidence, radius=4, range_limit=4.):
    """Return normalized raw costs on identical target-selected supports.

    ``evidence`` supplies matrices, profiles, source_band_sigma and calibrated
    fields from GrainMotionEvidence. The target range predicate is the maximum
    absolute difference in five raw channels, divided by max(target sigma,.5).
    Every included offset must connect to the CENTER by at most ``radius``
    eight-neighbor steps whose vertices satisfy that same center-range predicate.
    It is not neighbor-to-neighbor color chaining, residual selection, or a
    candidate-specific support. Radius is limited to 0..16 for this probe.

    Matching costs average the maximum five-channel normalized absolute raw
    difference, using max(source sigma + target sigma,.5). Uniform positive
    weights make support_mass equal support_count; neither is an independent
    sample count and neither reduces the noise scale by sqrt(N). Every selected
    source sample must have a complete bilinear warp footprint; missing support
    makes that candidate invalid rather than changing its normalization.

    Computation uses bounded tiles. Returned arrays plus estimated working
    storage are limited to 512 MiB. Unreliable target calibration returns empty
    support; an uncalibrated candidate remains invalid. No labels are emitted.
    """
    if (isinstance(radius, (bool, np.bool_)) or not isinstance(radius, (int, np.integer))
            or not 0 <= radius <= 16):
        raise ValueError('radius must be an integer in 0..16')
    if not np.isfinite(range_limit) or range_limit <= 0:
        raise ValueError('range_limit must be positive and finite')
    first, second = _frames(first, second)
    matrices = np.asarray(evidence.matrices, np.float64)
    if matrices.size == 0:
        matrices = np.empty((0, 3, 3), np.float64)
    if matrices.ndim != 3 or matrices.shape[1:] != (3, 3) or not np.isfinite(matrices).all():
        raise ValueError('finite candidate matrices with shape K,3,3 are required')
    if (not np.allclose(matrices[:, 2], [0, 0, 1], rtol=0, atol=1e-12)
            or np.any(np.abs(np.linalg.det(matrices)) < 1e-12)):
        raise ValueError('nonsingular affine candidate matrices are required')
    k = len(matrices)
    h, w = first.shape[:2]
    # Output costs/valid/count/mass, two image copies, source validity, and tiles.
    if h * w * (5 * k + 36) + (64 << 20) > (512 << 20):
        raise ValueError('requested output and working arrays exceed the 512 MiB probe budget')
    target_profile = evidence.profiles[1]
    target_sigma = np.asarray(target_profile.band_sigma, np.float32)[0]
    source_sigmas = np.asarray(evidence.source_band_sigma, np.float32)
    calibrated = np.asarray(evidence.calibrated)
    if (target_sigma.shape != (5,) or source_sigmas.shape != (k, 6, 5)
            or calibrated.shape != (k,) or calibrated.dtype != np.bool_):
        raise ValueError('five-channel grain calibration must match every candidate')
    if np.any(target_sigma < 0) or np.any(source_sigmas < 0):
        raise ValueError('grain scales must be nonnegative')
    costs = np.full((k, h, w), np.inf, np.float32)
    count = np.zeros((h, w), np.int32)
    mass = np.zeros((h, w), np.float32)
    valid = np.zeros((k, h, w), bool)
    if not target_profile.reliable or not np.isfinite(target_sigma).all():
        return _finish(costs, mass, count, valid)
    range_scale = np.maximum(target_sigma, .5)
    source_validity = np.ones((h, w), np.float32)
    inverse_matrices = [cv2.invertAffineTransform(matrix[:2]) for matrix in matrices]
    diameter = 2 * radius + 1
    offsets = [(dy, dx) for dy in range(-radius, radius + 1)
               for dx in range(-radius, radius + 1)]
    # Four offset-volume booleans fit within 32 MiB even at the largest radius.
    side = max(1, min(128, int(np.sqrt((32 << 20) / (4 * diameter ** 2)))))
    for y in range(0, h, side):
        for x in range(0, w, side):
            th, tw = min(side, h - y), min(side, w - x)
            ph, pw = th + 2 * radius, tw + 2 * radius
            target_patch = np.zeros((ph, pw, 3), np.float32)
            observed_target = np.zeros((ph, pw), bool)
            y0, x0, y1, x1 = max(0, y - radius), max(0, x - radius), min(h, y + th + radius), min(w, x + tw + radius)
            py, px = y0 - y + radius, x0 - x + radius
            target_patch[py:py + y1 - y0, px:px + x1 - x0] = second[y0:y1, x0:x1]
            observed_target[py:py + y1 - y0, px:px + x1 - x0] = True
            target_channels = _channels(target_patch)
            center = target_channels[radius:radius + th, radius:radius + tw]
            eligible = np.zeros((diameter, diameter, th, tw), bool)
            for dy, dx in offsets:
                oy, ox = radius + dy, radius + dx
                neighbor = target_channels[oy:oy + th, ox:ox + tw]
                eligible[oy, ox] = (np.max(np.abs(neighbor - center) / range_scale, axis=2) <= range_limit)
                eligible[oy, ox] &= observed_target[oy:oy + th, ox:ox + tw]
            reached = np.zeros_like(eligible)
            reached[radius, radius] = True
            for _ in range(radius):
                reached = maximum_filter(reached, size=(3, 3, 1, 1), mode='constant', cval=False) & eligible
            support_count = reached.sum(axis=(0, 1), dtype=np.int32)
            count[y:y + th, x:x + tw] = support_count
            mass[y:y + th, x:x + tw] = support_count
            for index, inverse in enumerate(inverse_matrices):
                raw_source_sigma = source_sigmas[index, 0]
                if not calibrated[index] or not np.isfinite(raw_source_sigma).all():
                    continue
                # Absolute target coordinates keep sampling independent of tile origins.
                xx = np.arange(x - radius, x + tw + radius, dtype=np.float64)[None, :]
                yy = np.arange(y - radius, y + th + radius, dtype=np.float64)[:, None]
                map_x = (inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]).astype(np.float32)
                map_y = (inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]).astype(np.float32)
                warped = cv2.remap(first, map_x, map_y, cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                observed_source = cv2.remap(source_validity, map_x, map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0) == 1
                scale = np.maximum(raw_source_sigma + target_sigma, .5)
                raw_error = np.max(np.abs(_channels(warped) - target_channels) / scale, axis=2)
                total = np.zeros((th, tw), np.float32)
                complete = np.ones((th, tw), bool)
                for dy, dx in offsets:
                    oy, ox = radius + dy, radius + dx
                    included = reached[oy, ox]
                    total += np.where(included, raw_error[oy:oy + th, ox:ox + tw], 0)
                    complete &= ~included | observed_source[oy:oy + th, ox:ox + tw]
                tile_costs = costs[index, y:y + th, x:x + tw]
                tile_costs[complete] = total[complete] / support_count[complete]
                valid[index, y:y + th, x:x + tw] = complete
    return _finish(costs, mass, count, valid)


def _self_test():
    import unittest
    from types import SimpleNamespace

    def evidence(matrices, sigma=1.):
        matrices = np.asarray(matrices, np.float64).reshape(-1, 3, 3)
        profile = SimpleNamespace(band_sigma=np.full((6, 5), sigma, np.float32), reliable=True)
        return SimpleNamespace(matrices=matrices, profiles=(profile, profile),
            source_band_sigma=np.full((len(matrices), 6, 5), sigma, np.float32),
            calibrated=np.ones(len(matrices), bool))

    class Controls(unittest.TestCase):
        def test_one_pixel_translating_line(self):
            first = np.full((64, 64, 3), 100, np.float32)
            second = first.copy()
            first[:, 31] = 0
            second[:, 32] = 0
            motion = np.eye(3)
            motion[0, 2] = 1
            result = connected_costs(first, second, evidence([np.eye(3), motion]))
            self.assertEqual(result.support_count[32, 32], 9)
            self.assertEqual(result.costs[1, 32, 32], 0)
            self.assertEqual(result.costs[0, 32, 32], 50)
            self.assertEqual(result.support_mass[32, 32], 9)

        def test_disconnected_same_color_cannot_jump_wall(self):
            target = np.full((64, 64, 3), 100, np.float32)
            target[:, 33] = 200
            source = target.copy()
            source[:, 34:] = 150
            result = connected_costs(source, target, evidence([np.eye(3)]))
            self.assertEqual(result.support_count[32, 32], 45)
            self.assertEqual(result.costs[0, 32, 32], 0)

        def test_missing_source_support_is_not_renormalized(self):
            frame = np.full((64, 64, 3), 100, np.float32)
            motion = np.eye(3)
            motion[0, 2] = .5
            result = connected_costs(frame, frame, evidence([np.eye(3), motion]))
            self.assertTrue(result.valid[0, 32, 2])
            self.assertFalse(result.valid[1, 32, 2])
            self.assertTrue(np.isinf(result.costs[1, 32, 2]))
            self.assertEqual(result.support_count[32, 2], 63)

        def test_support_does_not_create_sqrt_n_confidence(self):
            frame = np.full((64, 64, 3), 100, np.float32)
            info = evidence([np.eye(3)])
            for radius in (0, 1, 4):
                result = connected_costs(frame, frame + 2, info, radius=radius)
                self.assertEqual(result.costs[0, 32, 32], 1)
                self.assertEqual(result.support_count[32, 32], (2 * radius + 1) ** 2)

        def test_center_range_not_neighbor_color_chaining(self):
            ramp = np.broadcast_to(np.arange(64, dtype=np.float32)[None, :, None] * 3, (64, 64, 3)).copy()
            result = connected_costs(ramp, ramp, evidence([np.eye(3)]))
            self.assertEqual(result.support_count[32, 32], 27)
            self.assertEqual(result.costs[0, 32, 32], 0)

        def test_diagonal_line_and_empty_candidates(self):
            frame = np.full((64, 64, 3), 100, np.float32)
            frame[np.arange(64), np.arange(64)] = 0
            result = connected_costs(frame, frame, evidence([np.eye(3)]))
            self.assertEqual(result.support_count[32, 32], 9)
            self.assertEqual(result.costs[0, 32, 32], 0)
            empty = connected_costs(frame, frame, evidence([]))
            self.assertEqual(empty.costs.shape, (0, 64, 64))
            self.assertEqual(empty.support_count[32, 32], 9)

        def test_calibration_and_input_guardrails(self):
            frame = np.full((64, 64, 3), 100, np.float32)
            info = evidence([np.eye(3)])
            info.calibrated[0] = False
            result = connected_costs(frame, frame, info)
            self.assertFalse(result.valid.any())
            self.assertTrue(np.isinf(result.costs).all())
            info.profiles[1].reliable = False
            self.assertFalse(connected_costs(frame, frame, info).support_count.any())
            for radius in (-1, 17, 1.5, True):
                with self.assertRaises(ValueError):
                    connected_costs(frame, frame, info, radius=radius)

        def test_tiled_zero_radius_matches_full_coordinate_remap(self):
            rng = np.random.default_rng(67)
            first = rng.uniform(20, 220, (176, 273, 3)).astype(np.float32)
            second = rng.uniform(20, 220, first.shape).astype(np.float32)
            matrix = np.eye(3)
            matrix[:2] = cv2.getRotationMatrix2D((136, 88), 2.3, .985)
            matrix[:2, 2] += [1.625, -.75]
            result = connected_costs(first, second, evidence([matrix]), radius=0)
            inverse = cv2.invertAffineTransform(matrix[:2])
            yy, xx = np.indices(first.shape[:2], dtype=np.float64)
            map_x = (inverse[0, 0] * xx + inverse[0, 1] * yy + inverse[0, 2]).astype(np.float32)
            map_y = (inverse[1, 0] * xx + inverse[1, 1] * yy + inverse[1, 2]).astype(np.float32)
            warped = cv2.remap(first, map_x, map_y, cv2.INTER_LINEAR)
            valid = cv2.remap(np.ones(first.shape[:2], np.float32), map_x, map_y, cv2.INTER_LINEAR) == 1
            expected = np.max(np.abs(_channels(warped) - _channels(second)) / 2, axis=2)
            np.testing.assert_array_equal(result.valid[0], valid)
            np.testing.assert_array_equal(result.costs[0, valid], expected[valid])

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if not args.self_test:
        parser.error('use --self-test; native callers import connected_costs')
    _self_test()
