"""Controls for a diagnostic compositor, including required failure cases."""
import numpy as np
import unittest

from probes.probe_temporal_plate import (
    local_transport, synthetic_fixture, transport_differences,
)


def additive_differences_reconstruct_known_motion_without_moving_glow():
    frames, shifts, observed, _ = synthetic_fixture()
    target = shifts[1] * .4
    candidate, _, report = transport_differences(frames, shifts, target)
    assert np.abs(candidate - observed(target)).mean() < .001
    linear = .6 * frames[0] + .4 * frames[1]
    assert np.abs(linear - observed(target)).mean() > 8
    assert report['maximum_noise_gain'] > 10


def source_anchor_is_exact_even_with_regularization_and_padding():
    frames, shifts, _, _ = synthetic_fixture(noise=.5)
    candidate, _, report = transport_differences(frames, shifts, [0, 0], pad=16)
    assert np.array_equal(candidate, frames[0])
    assert report['exact_anchor'] is True


def zero_residual_does_not_prove_unobserved_frequencies_correct():
    _, x = np.mgrid[:32, :128]
    frame = np.repeat((80 + 30 * np.cos(2 * np.pi * x / 8))[..., None], 3, axis=2).astype(np.float32)
    candidate, residual, report = transport_differences(
        np.stack([frame] * 3), [[0, 0], [-8, 0], [-16, 0]], [-4, 0])
    assert np.array_equal(candidate, frame)
    assert not residual.any()
    assert report['target_needed_low_observability_bins'] > 0
    assert np.abs(candidate - (160 - frame)).mean() > 30


def localization_reduces_but_does_not_solve_opaque_leakage():
    frames, shifts, observed, transmission = synthetic_fixture(opaque=True)
    target = shifts[1] * .4
    truth = observed(target)
    global_candidate, _, _ = transport_differences(frames, shifts, target)
    local_candidate, gated, confidence, _ = local_transport(frames, shifts, target)
    opaque = transmission == 0
    assert np.abs(global_candidate - truth).mean() > 8
    assert np.abs(local_candidate - truth).mean() < 3
    assert np.abs(gated - truth)[opaque].mean() < np.abs(local_candidate - truth)[opaque].mean()
    assert np.abs(gated - truth).mean() > np.abs(local_candidate - truth).mean()
    assert (confidence < .5).any()


def local_zero_motion_covers_non_tile_multiple_geometry():
    rng = np.random.default_rng(290)
    frames = rng.uniform(0, 255, (3, 51, 73, 3)).astype(np.float32)
    _, gated, confidence, report = local_transport(
        frames, [[0, 0], [-2, 0], [-4, 0]], [0, 0], tile=32, stride=16)
    assert np.array_equal(gated, frames[0])
    assert confidence.shape == frames.shape[1:3]
    assert np.isfinite(confidence).all()
    assert report['tiles'] > 0


def invalid_solver_parameters_are_rejected():
    frames = np.zeros((3, 16, 16, 3), np.float32)
    for kwargs in [{'regularization': 0}, {'pad': -1}]:
        with unittest.TestCase().assertRaises(ValueError):
            transport_differences(frames, [[0, 0], [-1, 0], [-2, 0]], [-.4, 0], **kwargs)


def local_gate_requires_redundant_observations():
    frames = np.zeros((2, 16, 16, 3), np.float32)
    with unittest.TestCase().assertRaisesRegex(ValueError, 'three frames'):
        local_transport(frames, [[0, 0], [-1, 0]], [-.4, 0])


class TemporalPlateTests(unittest.TestCase):
    test_additive = staticmethod(additive_differences_reconstruct_known_motion_without_moving_glow)
    test_exact_anchor = staticmethod(source_anchor_is_exact_even_with_regularization_and_padding)
    test_unobservable_frequencies = staticmethod(zero_residual_does_not_prove_unobserved_frequencies_correct)
    test_local_opaque_leakage = staticmethod(localization_reduces_but_does_not_solve_opaque_leakage)
    test_local_coverage = staticmethod(local_zero_motion_covers_non_tile_multiple_geometry)
    test_invalid_parameters = staticmethod(invalid_solver_parameters_are_rejected)
    test_gate_observations = staticmethod(local_gate_requires_redundant_observations)


if __name__ == '__main__':
    unittest.main()
