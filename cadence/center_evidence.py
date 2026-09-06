"""Veto patch motion claims using the actual center sample, never mask erosion.

A competing motion's neighborhood can fail across an occlusion boundary while
its center sample still fits. That failure cannot establish center ownership.
This restriction only withholds existing claims; it never selects a new motion.
"""
from dataclasses import dataclass, fields

import cv2
import numpy as np

from cadence.grain import grain_bands, transported_band_sigma
from cadence.motion_evidence import AMBIGUOUS, GrainMotionEvidence, _frames


@dataclass(frozen=True)
class CenterMotionEvidence(GrainMotionEvidence):
    patch_labels: np.ndarray
    center_z: np.ndarray
    center_valid: np.ndarray
    center_compatible: np.ndarray
    center_limit: float

    def summary(self):
        result = super().summary()
        previous = self.patch_labels >= 0
        result.update(noise_model='correlated bands with center-sample veto',
                      center_limit=self.center_limit,
                      patch_unique_pixels=int(previous.sum()),
                      center_withheld_pixels=int((previous & (self.labels < 0)).sum()),
                      center_compatible_pixels=[int(value.sum()) for value in self.center_compatible],
                      center_observed_pixels=[int(value.sum()) for value in self.center_valid],
                      center_policy='any plausible center alternative vetoes, regardless of its patch score',
                      center_claims_are_subset=True, compositing_ownership_inferred=False)
        return result


def restrict_motion_centers(first, second, evidence, *, limit=None):
    """Require unique raw-center compatibility for an already assigned motion.

    ``evidence`` must have been computed from these same frames. Calibration is
    reused unchanged; raw BGR and opponent-color scales are transported source
    scales plus target scales. Their sum does not assume independent grain.
    Neither input is denoised, and no neighborhood or morphological operation
    is applied to the output labels. Unavailable alternatives cannot certify a
    unique center motion. A surviving label still does not certify opacity,
    occlusion, a complete cel, or the absence of an undiscovered motion.
    """
    if not isinstance(evidence, GrainMotionEvidence) or isinstance(evidence, CenterMotionEvidence):
        raise ValueError('original correlated-grain evidence is required')
    first, second = _frames(first, second)
    h, w = first.shape[:2]
    limit = evidence.fine_limit if limit is None else float(limit)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError('positive finite center limit is required')
    n = len(evidence.matrices)
    if (evidence.labels.shape != (h, w) or evidence.source_band_sigma.shape != (n, 6, 5)
            or evidence.calibrated.shape != (n,)):
        raise ValueError('grain evidence must match the input raster and candidates')
    center_z = np.full((n, h, w), np.inf, np.float32)
    valid = np.zeros((n, h, w), bool)
    for index, matrix in enumerate(evidence.matrices):
        footprint = cv2.warpAffine(np.ones((h, w), np.float32), matrix[:2], (w, h),
                                   flags=cv2.INTER_LINEAR)
        if not evidence.calibrated[index]:
            continue
        valid[index] = footprint == 1
        warped = cv2.warpAffine(first, matrix[:2], (w, h), flags=cv2.INTER_LINEAR)
        raw = next(grain_bands(warped - second))
        scale = np.maximum(evidence.source_band_sigma[index, 0] + evidence.profiles[1].band_sigma[0], .5)
        error = (np.abs(raw) / scale).max(axis=2)
        center_z[index, valid[index]] = error[valid[index]]
    compatible = valid & (center_z <= limit)
    labels = evidence.labels.copy()
    if n:
        selected = labels >= 0
        own = np.take_along_axis(compatible, np.maximum(labels, 0)[None], axis=0)[0]
        keep = valid.all(axis=0) & own & (compatible.sum(axis=0) == 1)
        labels[selected & ~keep] = AMBIGUOUS
    for value in (labels, center_z, valid, compatible):
        value.setflags(write=False)
    values = {field.name: getattr(evidence, field.name) for field in fields(GrainMotionEvidence)}
    values['labels'] = labels
    return CenterMotionEvidence(**values, patch_labels=evidence.labels, center_z=center_z,
                                center_valid=valid, center_compatible=compatible, center_limit=limit)


@dataclass(frozen=True)
class ReciprocalMotionEvidence(CenterMotionEvidence):
    center_labels: np.ndarray
    reciprocal_counts: np.ndarray
    reciprocal_known: np.ndarray
    reciprocal_limit: float

    def summary(self):
        result = super().summary()
        centers = self.center_labels >= 0
        result.update(noise_model='correlated bands with reciprocal center veto',
                      center_withheld_pixels=int(((self.patch_labels >= 0) & ~centers).sum()),
                      reciprocal_withheld_pixels=int((centers & (self.labels < 0)).sum()),
                      reciprocal_limit=self.reciprocal_limit,
                      reciprocal_tested_pixels=int(centers.sum()),
                      reciprocal_known_pixels=int(self.reciprocal_known.sum()),
                      reciprocal_policy='same source sample must not fit a competing target placement',
                      reciprocal_uncomputed_count=-1, source_visibility_inferred=False)
        return result


def restrict_reciprocal_centers(first, second, evidence, *, limit=None):
    """Veto a target claim if its observed source sample has another plausible match.

    For claimed motion i at target p, q = inverse(M_i) p is fixed. Each competing
    motion j predicts target sample M_j q. Sampling the next frame with OpenCV's
    inverse warp therefore uses matrix M_i inverse(M_j), not its reverse order.
    Costs never choose a motion, infer occlusion, or fill a missing observation.
    Only already assigned centers are evaluated; other counts remain -1.
    """
    if not isinstance(evidence, CenterMotionEvidence) or isinstance(evidence, ReciprocalMotionEvidence):
        raise ValueError('original center-restricted evidence is required')
    first, second = _frames(first, second)
    h, w = first.shape[:2]
    if evidence.labels.shape != (h, w):
        raise ValueError('center evidence must match the input raster')
    limit = evidence.center_limit if limit is None else float(limit)
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError('positive finite reciprocal limit is required')
    n = len(evidence.matrices)
    counts = np.full((n, h, w), -1, np.int16)
    known = np.zeros((n, h, w), bool)
    labels = evidence.labels.copy()
    for index, matrix in enumerate(evidence.matrices):
        selected = evidence.labels == index
        if not selected.any():
            continue
        source = cv2.warpAffine(first, matrix[:2], (w, h), flags=cv2.INTER_LINEAR)
        count = np.zeros((h, w), np.int16)
        observed = evidence.center_valid[index].copy()
        own_fit = np.zeros((h, w), bool)
        for other, competitor in enumerate(evidence.matrices):
            transport = np.eye(3) if index == other else matrix @ np.linalg.inv(competitor)
            sigma, calibrated = transported_band_sigma(evidence.profiles[1], transport, raw_only=True)
            if not calibrated:
                observed[:] = False
                continue
            footprint = cv2.warpAffine(np.ones((h, w), np.float32), transport[:2], (w, h),
                                       flags=cv2.INTER_LINEAR) == 1
            observed &= footprint
            target = cv2.warpAffine(second, transport[:2], (w, h), flags=cv2.INTER_LINEAR)
            raw = next(grain_bands(source - target))
            scale = np.maximum(evidence.source_band_sigma[index, 0] + sigma[0], .5)
            fit = footprint & ((np.abs(raw) / scale).max(axis=2) <= limit)
            count += fit
            if other == index:
                own_fit = fit
        known[index, selected] = observed[selected]
        counts[index, selected & observed] = count[selected & observed]
        labels[selected & ~(observed & own_fit & (count == 1))] = AMBIGUOUS
    for value in (labels, counts, known):
        value.setflags(write=False)
    values = {field.name: getattr(evidence, field.name) for field in fields(CenterMotionEvidence)}
    values['labels'] = labels
    return ReciprocalMotionEvidence(**values, center_labels=evidence.labels, reciprocal_counts=counts,
                                    reciprocal_known=known, reciprocal_limit=limit)
