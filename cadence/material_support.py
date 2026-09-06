"""Training-only material evidence and explicitly inferred transparency proposals.

Low residual plus exterior connectivity is an inductive prior, not proof of
absence. A sufficiently low-contrast disconnected object can be removed by this
proposal. Do not promote these masks to supplied or measured opacity labels.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .integer_drawing import _translation
from .inverse_drawing import CompositeObservation, _readonly


@dataclass(frozen=True)
class MaterialSupportConfig:
    evidence_sigma: float = 6.
    guard_pixels: int = 2
    minimum_views: int = 2
    covariance_floor_fraction: float = .05
    absolute_noise_floor: float = .02
    calibration_stride: int = 17


@dataclass(frozen=True)
class MaterialSupport:
    material_evidence: np.ndarray
    inferred_transparent: np.ndarray
    unknown: np.ndarray
    observation_count: np.ndarray
    maximum_whitened_residual: np.ndarray
    report: dict


def infer_material_support(observations, local_shape, *, config=None, noise_covariance=None):
    """Use training observations only; optional covariance must be training-derived.

    Default calibration assumes a majority of sampled eligible canonical pixels
    agree with the supplied background. It estimates a robust RGB covariance,
    without assuming independent channels or knowing a fixture noise parameter.
    The spatial proposal is separate from color/alpha fitting.
    """
    config = MaterialSupportConfig() if config is None else config
    if (len(local_shape) != 2 or any(not isinstance(v, int) or v <= 0 for v in local_shape)
            or config.evidence_sigma <= 0 or config.guard_pixels < 0 or config.minimum_views < 1
            or config.calibration_stride < 1 or config.absolute_noise_floor <= 0
            or config.covariance_floor_fraction <= 0):
        raise ValueError('valid positive shape and support settings required')
    records, samples, source_ids, identity = [], [], set(), None
    count = np.zeros(local_shape, np.int32)
    for obs in observations:
        if not isinstance(obs, CompositeObservation):
            raise ValueError('CompositeObservation required')
        if obs.source_id in source_ids or (identity is not None and identity != obs.drawing_id):
            raise ValueError('distinct source IDs and one drawing required')
        source_ids.add(obs.source_id)
        identity = obs.drawing_id
        dx, dy = _translation(obs.local_to_screen)
        h, w = obs.image.shape[:2]
        x0, x1, y0, y1 = max(0, -dx), min(local_shape[1], w-dx), max(0, -dy), min(local_shape[0], h-dy)
        if x1 <= x0 or y1 <= y0:
            continue
        screen = np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
        yy, xx = np.nonzero(obs.unoccluded[screen])
        delta = (obs.image[screen][yy, xx] - obs.background[screen][yy, xx]).astype(np.float32)
        indices = (yy+y0)*local_shape[1]+xx+x0
        count.ravel()[indices] += 1
        records.append((indices, delta))
        samples.append(delta[::config.calibration_stride])
    if not records or not any(len(sample) for sample in samples):
        raise ValueError('visible training observations required')
    sample = np.concatenate(samples).astype(np.float64)
    center = np.median(sample, axis=0)
    scales = np.maximum(1.4826*np.median(np.abs(sample-center), axis=0), config.absolute_noise_floor)
    selected = np.all(np.abs(sample-center) <= 3*scales, axis=1)
    if noise_covariance is None:
        if selected.sum() < 4:
            raise ValueError('insufficient robust calibration samples')
        covariance = np.cov(sample[selected], rowvar=False)
        provenance = 'robust covariance from pooled training residuals; background-majority assumption'
    else:
        covariance = np.asarray(noise_covariance, np.float64)
        provenance = 'externally supplied training-only covariance'
    if covariance.shape != (3, 3) or not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T):
        raise ValueError('finite symmetric RGB covariance required')
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if eigenvalues.min() < -1e-8:
        raise ValueError('positive semidefinite noise covariance required')
    floor = max(config.absolute_noise_floor, config.covariance_floor_fraction*float(scales.max()))**2
    inverse = (eigenvectors * (1/np.maximum(eigenvalues, floor))) @ eigenvectors.T
    maximum = np.zeros(local_shape, np.float32)
    for indices, delta in records:
        # The transparency null is exactly I=B; calibration center is not
        # subtracted from the source residual and cannot erase a systematic tint.
        squared = np.einsum('ij,jk,ik->i', delta, inverse, delta)
        maximum.ravel()[indices] = np.maximum(maximum.ravel()[indices], np.sqrt(np.maximum(squared, 0)))
    material = maximum > config.evidence_sigma
    guard = ndimage.binary_dilation(material, iterations=config.guard_pixels) if config.guard_pixels else material
    eligible = (count >= config.minimum_views) & ~guard
    labels, _ = ndimage.label(eligible)
    exterior_labels = np.unique(np.concatenate((labels[0], labels[-1], labels[:,0], labels[:,-1])))
    exterior_labels = exterior_labels[exterior_labels != 0]
    transparent = np.isin(labels, exterior_labels) & eligible
    unknown = ~(material | transparent)
    report = dict(drawing_id=identity, source_ids=sorted(source_ids), settings=vars(config),
        calibration_provenance=provenance, calibration_samples=len(sample), retained_calibration_samples=int(selected.sum()),
        residual_median=center.tolist(), marginal_mad_sigma=scales.tolist(), covariance=covariance.tolist(),
        covariance_eigenvalues=eigenvalues.tolist(), covariance_eigenvalue_floor=floor,
        material_pixels=int(material.sum()), inferred_transparent_pixels=int(transparent.sum()), unknown_pixels=int(unknown.sum()),
        guarantee=False, limitations=['Exterior connectivity is a prior, not proof of transparency.',
            'Weak disconnected foreground can be mistaken for background.',
            'Transparent enclosed holes remain unknown, not forced opaque.',
            'Noise calibration requires a background-majority residual population unless supplied separately.',
            'Thresholds are fixed diagnostic settings, not calibrated confidence guarantees under correlated noise.'])
    return MaterialSupport(*[_readonly(array) for array in (material, transparent, unknown, count, maximum)], report)
