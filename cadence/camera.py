"""Robust single-background camera motion, with competing motions kept as evidence.

Frames use BGR float values on the 0..255 scale. Transforms map coordinates in
frame zero to screen coordinates. This module estimates translation or similarity
motion, not depth, projective motion, scene cuts, or character identity. A broad
foreground can be indistinguishable from the background; diagnostics expose that
ambiguity rather than claiming semantic segmentation from optical flow.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence
import warnings

import cv2
import numpy as np


@dataclass
class MotionHypothesis:
    """One source-to-next-frame motion and its spatial and geometric evidence.

    Residual is the median feature reprojection error in pixels. Support is the
    fraction of a fixed spatial grid covered by inliers, with each cell capped.
    Score ranks background candidates; it is not a calibrated probability.
    """

    matrix: np.ndarray
    inliers: int
    residual: float
    support: float
    border_support: float
    score: float

    def to_dict(self):
        """Return JSON-compatible diagnostics, including the complete transform."""
        return dict(matrix=self.matrix.tolist(), inliers=self.inliers,
                    residual=self.residual, support=self.support,
                    border_support=self.border_support, score=self.score)


@dataclass
class PairMotion:
    """Evidence for one adjacent pair; confidence is heuristic, not probability.

    `selected` indexes `hypotheses`, or is -1 if no transform was measured.
    Failed pairs have zero confidence and are explicitly marked. `ambiguous`
    means another spatially broad motion fits nearly as well as the selected one.
    """

    source: int
    tracks: int
    status: str
    confidence: float
    residual: Optional[float]
    selected: int
    hypotheses: list = field(default_factory=list)

    @property
    def inliers(self):
        """Number of tracks supporting the selected fit, or zero on failure."""
        return self.hypotheses[self.selected].inliers if self.selected >= 0 else 0

    def to_dict(self):
        """Return JSON-compatible diagnostics; missing measurements use null."""
        return dict(source=self.source, tracks=self.tracks, status=self.status,
                    confidence=self.confidence, residual=self.residual,
                    inliers=self.inliers, selected=self.selected,
                    hypotheses=[hypothesis.to_dict() for hypothesis in self.hypotheses])


class CameraEstimationError(RuntimeError):
    """Raised by strict estimation when a pair lacks a reliable background fit."""


class CameraPath:
    """Source-frame camera transforms with continuous similarity interpolation.

    `at(t)` takes time in source-frame units and refuses extrapolation. Integer
    times reproduce the supplied matrices exactly. Translation is linear, angle
    follows the shortest unwrapped path, and positive scale is log-linear.
    Only orientation-preserving similarities are accepted; shear is unsupported.
    """

    def __init__(self, matrices, diagnostics=()):
        matrices = np.array(matrices, dtype=np.float64, copy=True)
        if matrices.ndim != 3 or matrices.shape[1:] != (3, 3) or len(matrices) == 0:
            raise ValueError('camera matrices must have nonempty shape (N, 3, 3)')
        if not np.isfinite(matrices).all():
            raise ValueError('camera matrices must be finite')
        if not np.allclose(matrices[:, 2], [0, 0, 1], atol=1e-8, rtol=0):
            raise ValueError('projective camera matrices are unsupported')
        linear = matrices[:, :2, :2]
        if not (np.allclose(linear[:, 0, 0], linear[:, 1, 1], atol=1e-8, rtol=1e-7)
                and np.allclose(linear[:, 0, 1], -linear[:, 1, 0], atol=1e-8, rtol=1e-7)):
            raise ValueError('camera matrices must be similarities without shear or reflection')
        scales = np.hypot(linear[:, 0, 0], linear[:, 1, 0])
        if np.any(scales <= 1e-12):
            raise ValueError('camera scale must be positive')
        matrices.setflags(write=False)
        self.matrices = matrices
        self.diagnostics = list(diagnostics)
        self._angle = np.unwrap(np.arctan2(linear[:, 1, 0], linear[:, 0, 0]))
        self._log_scale = np.log(scales)

    def __len__(self):
        return len(self.matrices)

    @classmethod
    def from_matrices(cls, matrices):
        """Construct a path from known reference-to-screen similarity matrices."""
        return cls(matrices)

    @classmethod
    def from_positions(cls, positions):
        """Construct a pure-translation path from known (x, y) screen offsets."""
        positions = np.asarray(positions, dtype=np.float64)
        if positions.ndim != 2 or positions.shape[1] != 2 or len(positions) == 0:
            raise ValueError('positions must have nonempty shape (N, 2)')
        matrices = np.repeat(np.eye(3)[None], len(positions), axis=0)
        matrices[:, :2, 2] = positions
        return cls(matrices)

    def at(self, t):
        """Return the reference-to-screen transform at source-frame time `t`."""
        t = float(t)
        if not np.isfinite(t) or t < 0 or t > len(self) - 1:
            raise ValueError('camera time is outside the source frame range')
        first = int(np.floor(t))
        fraction = t - first
        if fraction == 0:
            return self.matrices[first].copy()
        angle = (1 - fraction) * self._angle[first] + fraction * self._angle[first + 1]
        scale = np.exp((1 - fraction) * self._log_scale[first]
                       + fraction * self._log_scale[first + 1])
        a, b = scale * np.cos(angle), scale * np.sin(angle)
        matrix = np.array([[a, -b, 0], [b, a, 0], [0, 0, 1]], np.float64)
        matrix[:2, 2] = ((1 - fraction) * self.matrices[first, :2, 2]
                         + fraction * self.matrices[first + 1, :2, 2])
        return matrix

    def to_dict(self):
        """Return matrices and pair evidence in JSON-compatible form."""
        return dict(matrices=self.matrices.tolist(),
                    diagnostics=[pair.to_dict() for pair in self.diagnostics])


def _gray(frame):
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 32:
        raise ValueError('camera frames must be BGR images at least 32 by 32 pixels')
    if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 255:
        raise ValueError('camera frames must have finite values on the 0..255 scale')
    gray = cv2.cvtColor(frame.astype(np.float32), cv2.COLOR_BGR2GRAY)
    return np.clip(cv2.GaussianBlur(gray, (0, 0), 0.8), 0, 255).astype(np.uint8)


def _tracks(first, second, max_features):
    height, width = first.shape
    grid_x, grid_y = 8, 6
    per_cell = max(4, max_features // (grid_x * grid_y))
    points = []
    # A dense textured character must not receive more votes merely because the
    # painting behind it has fewer corners. Every cell has the same feature budget.
    strength = cv2.cornerMinEigenVal(first, blockSize=5, ksize=3)
    for row in range(grid_y):
        for column in range(grid_x):
            x0, x1 = column * width // grid_x, (column + 1) * width // grid_x
            y0, y1 = row * height // grid_y, (row + 1) * height // grid_y
            found = cv2.goodFeaturesToTrack(first[y0:y1, x0:x1], per_cell,
                                           0.015, 5, blockSize=5)
            if found is not None:
                found = found[:, 0] + np.array([x0, y0], np.float32)
                indices = np.rint(found).astype(int)
                found = found[strength[indices[:, 1], indices[:, 0]] > 4e-5]
                points.extend(found)
    if len(points) < 8:
        return np.empty((0, 2)), np.empty((0, 2))
    source = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    options = dict(winSize=(25, 25), maxLevel=4,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.001))
    target, valid_forward, error = cv2.calcOpticalFlowPyrLK(first, second, source, None, **options)
    if target is None:
        return np.empty((0, 2)), np.empty((0, 2))
    returned, valid_back, _ = cv2.calcOpticalFlowPyrLK(second, first, target, None, **options)
    if returned is None:
        return np.empty((0, 2)), np.empty((0, 2))
    source, target, returned = source[:, 0], target[:, 0], returned[:, 0]
    valid = ((valid_forward[:, 0] != 0) & (valid_back[:, 0] != 0)
             & (np.linalg.norm(source - returned, axis=1) < 0.75)
             & (error[:, 0] < 25) & np.isfinite(target).all(axis=1)
             & (target[:, 0] >= 3) & (target[:, 0] < width - 3)
             & (target[:, 1] >= 3) & (target[:, 1] < height - 3))
    return source[valid].astype(np.float64), target[valid].astype(np.float64)


def _fit(source, target, model, threshold):
    affine, mask = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=threshold,
        maxIters=4000, confidence=0.999, refineIters=15)
    if affine is None or mask is None:
        return None
    matrix = np.eye(3)
    matrix[:2] = affine
    if model == 'translation':
        matrix[:2, :2] = np.eye(2)
        matrix[:2, 2] = np.median((target - source)[mask[:, 0] != 0], axis=0)
    return matrix


def _errors(source, target, matrix):
    return np.linalg.norm(source @ matrix[:2, :2].T + matrix[:2, 2] - target, axis=1)


def _refine(source, target, matrix, model, threshold):
    for _ in range(3):
        errors = _errors(source, target, matrix)
        keep = errors < threshold
        if keep.sum() < 8:
            break
        selected_source, selected_target = source[keep], target[keep]
        fit_errors = errors[keep]
        deviation = np.median(np.abs(fit_errors - np.median(fit_errors)))
        cutoff = min(threshold, max(0.12, 4.685 * 1.4826 * deviation))
        weights = np.maximum(0, 1 - (fit_errors / cutoff) ** 2)
        if np.count_nonzero(weights) < 8:
            break
        if model == 'translation':
            matrix[:2, 2] = np.average(selected_target - selected_source,
                                       weights=weights ** 2, axis=0)
        else:
            x, y = selected_source.T
            design = np.empty((2 * len(x), 4))
            design[0::2] = np.column_stack([x, -y, np.ones(len(x)), np.zeros(len(x))])
            design[1::2] = np.column_stack([y, x, np.zeros(len(x)), np.ones(len(x))])
            weight_rows = np.repeat(weights, 2)
            a, b, tx, ty = np.linalg.lstsq(design * weight_rows[:, None],
                                          selected_target.ravel() * weight_rows, rcond=None)[0]
            matrix[:2] = [[a, -b, tx], [b, a, ty]]
    return matrix


def _hypotheses(source, target, shape, model, threshold, max_hypotheses):
    height, width = shape
    remaining = np.ones(len(source), bool)
    hypotheses = []
    for _ in range(max_hypotheses):
        if remaining.sum() < 12:
            break
        matrix = _fit(source[remaining], target[remaining], model, threshold)
        if matrix is None:
            break
        matrix = _refine(source, target, matrix, model, threshold)
        errors = _errors(source, target, matrix)
        inliers = errors < threshold
        count = int(inliers.sum())
        if count < 12 or (remaining & inliers).sum() < 8:
            break
        remaining[inliers] = False
        scale = np.hypot(matrix[0, 0], matrix[1, 0])
        if not 0.75 < scale < 1.333:
            continue
        points = source[inliers]
        cells_x = np.clip((points[:, 0] * 8 / width).astype(int), 0, 7)
        cells_y = np.clip((points[:, 1] * 6 / height).astype(int), 0, 5)
        counts = np.bincount(cells_y * 8 + cells_x, minlength=48).reshape(6, 8)
        occupied = np.minimum(counts / 3, 1)
        border = np.ones((6, 8), bool)
        border[1:-1, 1:-1] = False
        support = float(occupied.mean())
        border_support = float(occupied[border].mean())
        hull = cv2.convexHull(points.astype(np.float32))
        area = cv2.contourArea(hull) / (width * height)
        residual = float(np.median(errors[inliers]))
        score = (0.45 * support + 0.30 * border_support + 0.25 * area)
        score *= 1 / (1 + 0.2 * residual / threshold)
        hypotheses.append(MotionHypothesis(matrix, count, residual, support,
                                            border_support, float(score)))
    hypotheses.sort(key=lambda hypothesis: hypothesis.score, reverse=True)
    return hypotheses


def _select_path(diagnostics, shape, threshold, temporal_weight):
    height, width = shape
    probes = np.array([[0, 0, 1], [width, 0, 1], [0, height, 1],
                       [width, height, 1], [width / 2, height / 2, 1]])
    scores, parents, previous_motion = [], [], None
    # Dynamic programming chooses measured transforms; it never smooths their
    # values. Redraws often eliminate the static foreground fit, so the complete
    # sequence can identify a consistent pan even on intervening held pairs.
    for pair in diagnostics:
        hypotheses = pair.hypotheses
        matrices = [hypothesis.matrix for hypothesis in hypotheses] or [np.eye(3)]
        motions = np.array([probes @ matrix[:2].T - probes[:, :2] for matrix in matrices])
        local = np.array([hypothesis.score for hypothesis in hypotheses] or [0.0])
        if previous_motion is None:
            scores.append(local)
            parents.append(np.zeros(len(local), int))
        else:
            difference = np.linalg.norm(motions[:, None] - previous_motion[None], axis=-1).mean(-1)
            speed = (np.linalg.norm(motions, axis=-1).mean(-1)[:, None]
                     + np.linalg.norm(previous_motion, axis=-1).mean(-1)[None]) / 2
            penalty = temporal_weight * np.minimum(difference / np.maximum(threshold, speed * 0.1), 4)
            if pair.selected < 0 or diagnostics[len(scores) - 1].selected < 0:
                penalty[:] = 0
            cumulative = scores[-1][None] - penalty
            parent = cumulative.argmax(axis=1)
            scores.append(local + cumulative[np.arange(len(local)), parent])
            parents.append(parent)
        previous_motion = motions
    if not diagnostics:
        return
    selected = int(scores[-1].argmax())
    for index in range(len(diagnostics) - 1, -1, -1):
        pair = diagnostics[index]
        if pair.hypotheses:
            pair.selected = selected
            chosen = pair.hypotheses[selected]
            pair.residual = chosen.residual
            pair.confidence = (min(1, chosen.inliers / 60) * min(1, chosen.support / 0.5)
                               * float(np.exp(-chosen.residual / threshold)))
            pair.status = 'ok' if chosen.support >= 0.15 and chosen.inliers >= 20 else 'low_support'
            competitors = [hypothesis.score for i, hypothesis in enumerate(pair.hypotheses)
                           if i != selected]
            if competitors and max(competitors) > chosen.score * 0.85:
                pair.status = 'ambiguous'
                pair.confidence *= 0.5
        selected = int(parents[index][selected])


def estimate_camera(frames: Sequence[np.ndarray], *, model='similarity', max_features=2400,
                    ransac_threshold=1.0, max_hypotheses=4, strict=False,
                    temporal_weight=0.35,
                    progress: Optional[Callable[[int, int], None]] = None):
    """Estimate a reference-to-screen path from adjacent, spatially balanced tracks.

    `model` is `similarity` (uniform zoom, rotation, translation) or `translation`.
    Repeated OpenCV RANSAC fits retain multiple independently supported motions.
    Selection favors broad image and border support, not raw feature count. A
    whole-shot dynamic program discourages brief switches to a held foreground;
    `temporal_weight=0` selects every pair independently. Selected transforms
    remain measured values, preserving genuine camera holds and source timing.

    Fits with weak support or competing broad motions are reported in diagnostics.
    A failed fit holds the previous camera position, emits a warning, and has zero
    confidence; `strict=True` raises instead for failed, weak, or ambiguous fits.
    No frame pixels are modified. Call `progress(completed_pairs, total_pairs)` to
    observe long estimates without coupling this module to a particular CLI.
    """
    if model not in ('translation', 'similarity'):
        raise ValueError('camera model must be translation or similarity')
    if max_features < 48 or ransac_threshold <= 0 or max_hypotheses < 1 or temporal_weight < 0:
        raise ValueError('invalid camera estimation limits')
    if len(frames) == 0:
        raise ValueError('at least one source frame is required')
    first = _gray(frames[0])
    diagnostics = []
    for index in range(len(frames) - 1):
        second = _gray(frames[index + 1])
        if first.shape != second.shape:
            raise ValueError('camera frames must all have the same dimensions')
        source, target = _tracks(first, second, max_features)
        hypotheses = _hypotheses(source, target, first.shape, model,
                                  ransac_threshold, max_hypotheses)
        if not hypotheses:
            pair = PairMotion(index, len(source), 'insufficient_texture' if len(source) < 12
                              else 'fit_failed', 0.0, None, -1)
        else:
            best = hypotheses[0]
            confidence = min(1, best.inliers / 60) * min(1, best.support / 0.5)
            confidence *= float(np.exp(-best.residual / ransac_threshold))
            status = 'ok' if best.support >= 0.15 and best.inliers >= 20 else 'low_support'
            if len(hypotheses) > 1 and hypotheses[1].score > 0.85 * best.score:
                status = 'ambiguous'
                confidence *= 0.5
            pair = PairMotion(index, len(source), status, float(confidence), best.residual,
                              0, hypotheses)
        diagnostics.append(pair)
        first = second
        if progress is not None:
            progress(index + 1, len(frames) - 1)
    _select_path(diagnostics, first.shape, ransac_threshold, temporal_weight)
    matrices = [np.eye(3)]
    for pair in diagnostics:
        if strict and pair.status != 'ok':
            raise CameraEstimationError('camera pair %d: %s' % (pair.source, pair.status))
        if pair.selected < 0:
            warnings.warn('camera pair %d: %s; holding the previous transform'
                          % (pair.source, pair.status), RuntimeWarning, stacklevel=2)
            relative = np.eye(3)
        else:
            relative = pair.hypotheses[pair.selected].matrix
        matrices.append(relative @ matrices[-1])
    return CameraPath(matrices, diagnostics)
