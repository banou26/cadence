"""Source-only multi-motion geometry, without masks or camera/figure labels.

Supported correspondences can belong to a rigid part, several similarly moving
objects, or a background region. They are not segmentation masks or complete
instances. Unexplained drawing changes remain unexplained, not fixed-screen.
"""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from cadence.camera import _errors, _fit, _gray, _refine


@dataclass
class GeometricHypothesis:
    model: str
    matrix: np.ndarray
    validated: bool
    support_indices: np.ndarray
    training_indices: np.ndarray
    validation_indices: np.ndarray
    source_coverage: dict
    target_coverage: dict
    median_residual: float
    p90_residual: float
    validation: dict

    def to_dict(self):
        return dict(model=self.model, matrix=self.matrix.tolist(), validated=self.validated,
                    support_indices=self.support_indices.tolist(), training_indices=self.training_indices.tolist(),
                    validation_indices=self.validation_indices.tolist(), source_coverage=self.source_coverage,
                    target_coverage=self.target_coverage, median_residual=self.median_residual,
                    p90_residual=self.p90_residual, validation=self.validation)


@dataclass
class MotionDiscovery:
    source_points: np.ndarray
    target_points: np.ndarray
    match_distances: np.ndarray
    hypotheses: list[GeometricHypothesis] = field(default_factory=list)
    unassigned_indices: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    status: str = 'insufficient_correspondences'
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self):
        return dict(source_points=self.source_points.tolist(), target_points=self.target_points.tolist(),
                    match_distances=self.match_distances.tolist(),
                    hypotheses=[hypothesis.to_dict() for hypothesis in self.hypotheses],
                    unassigned_indices=self.unassigned_indices.tolist(), status=self.status,
                    diagnostics=self.diagnostics)


def _coverage(points, shape, block_size):
    if not len(points):
        return dict(points=0, occupied_cells=0, hull_area=0., hull_fraction=0., span_xy=[0., 0.])
    cells = np.floor(points / block_size).astype(np.int64)
    hull = cv2.convexHull(points.astype(np.float32))
    area = float(cv2.contourArea(hull)) if len(points) >= 3 else 0.
    return dict(points=len(points), occupied_cells=len(set(map(tuple, cells))), hull_area=area,
                hull_fraction=area / (shape[0] * shape[1]), span_xy=np.ptp(points, axis=0).tolist())


def _spatial_validation_scope(training_points, test_points, margin):
    """Fix test location eligibility from training positions, not test residuals."""
    if len(training_points) < 3:
        return np.zeros(len(test_points), bool)
    hull = cv2.convexHull(training_points.astype(np.float32))
    return np.asarray([cv2.pointPolygonTest(hull, (float(p[0]), float(p[1])), True) >= -margin
                       for p in test_points], bool)


def _simplify(source, target, similarity, threshold):
    """Prefer fewer parameters only when the training fit loses little precision."""
    errors = _errors(source, target, similarity)
    inside = errors <= threshold
    if not inside.any():
        return 'similarity', similarity
    translation = np.eye(3)
    translation[:2, 2] = np.median((target - source)[inside], axis=0)
    candidates = [('identity', np.eye(3)), ('translation', translation), ('similarity', similarity)]
    best_median, best_p90 = np.median(errors[inside]), np.percentile(errors[inside], 90)
    for name, matrix in candidates:
        candidate_errors = _errors(source, target, matrix)
        candidate_inside = candidate_errors <= threshold
        if (candidate_inside.sum() >= .95 * inside.sum()
                and np.median(candidate_errors[inside]) <= best_median + .1
                and np.percentile(candidate_errors[inside], 90) <= best_p90 + .2):
            return name, matrix
    return 'similarity', similarity


def _proposal(source, target, threshold, seed, family='mixed'):
    """Compare robust model families without rewarding a loose blended fit."""
    candidates = [('identity', np.eye(3))]
    for iteration, tolerance in enumerate((threshold / 2, threshold)):
        cv2.setRNGSeed((int(seed) + iteration * 19) % (2**31-1))
        if family == 'mixed':
            matrix = _fit(source, target, 'similarity', tolerance)
            if matrix is not None:
                matrix = _refine(source, target, matrix, 'similarity', tolerance)
                candidates.append(_simplify(source, target, matrix, tolerance))
        padded_source = np.column_stack((source, np.zeros(len(source))))
        padded_target = np.column_stack((target, np.zeros(len(target))))
        cv2.setRNGSeed((int(seed) + iteration * 19 + 7) % (2**31-1))
        found, offset, _ = cv2.estimateTranslation3D(padded_source, padded_target,
            ransacThreshold=tolerance, confidence=.999)
        if found:
            matrix = np.eye(3)
            matrix[:2, 2] = np.asarray(offset).ravel()[:2]
            matrix = _refine(source, target, matrix, 'translation', tolerance)
            candidates.append(('translation', matrix))
    best = None
    for model, matrix in candidates:
        error = _errors(source, target, matrix)
        weights = np.maximum(0, 1 - (error / threshold)**2)**2
        parameters = {'identity':0, 'translation':2, 'similarity':4}[model]
        score = float(weights.sum() - .5 * parameters)
        if best is None or score > best[0]:
            best = (score, model, matrix)
    return best[1], best[2]


def _proposal_pool(source, target, threshold, minimum_training, max_motions, seed):
    """Independent model-family passes preserve alternatives to a blended fit."""
    pool = []
    for branch, family in enumerate(('mixed', 'translation')):
        remaining = np.ones(len(source), bool)
        for iteration in range(max_motions):
            if remaining.sum() < minimum_training:
                break
            model, matrix = _proposal(source[remaining], target[remaining], threshold,
                                       seed + branch * 1009 + iteration * 101, family)
            error = _errors(source, target, matrix)
            novel = (error <= threshold) & remaining
            if novel.sum() < minimum_training:
                break
            residual = error[novel]
            center = np.median(residual)
            deviation = 1.4826 * np.median(np.abs(residual - center))
            peel_threshold = min(threshold, max(.5, center + 3 * deviation))
            remaining[error <= peel_threshold] = False
            scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
            if np.isfinite(matrix).all() and .1 <= scale <= 10:
                score = float(np.maximum(0, 1 - (error/threshold)**2).sum())
                score -= .5 * {'identity':0, 'translation':2, 'similarity':4}[model]
                pool.append(dict(model=model, matrix=matrix, error=error, score=score,
                                 family=family, peel_threshold=peel_threshold))
    distinct = []
    for proposal in sorted(pool, key=lambda item:-item['score']):
        inside = proposal['error'] <= threshold
        duplicate = False
        for previous in distinct:
            old_inside = previous['error'] <= threshold
            overlap = (inside & old_inside).sum() / max(1, min(inside.sum(), old_inside.sum()))
            union = inside | old_inside
            difference = np.linalg.norm(source[union] @ (proposal['matrix'][:2,:2]-previous['matrix'][:2,:2]).T
                + proposal['matrix'][:2,2]-previous['matrix'][:2,2], axis=1)
            if overlap >= .8 and np.percentile(difference,90) <= .5:
                duplicate = True
                break
        if not duplicate:
            distinct.append(proposal)
    return distinct


def discover_correspondence_motions(source_points, target_points, shape, *, match_distances=None,
                                    ransac_threshold=2., min_inliers=12, max_motions=8,
                                    validation_block_size=32, seed=73):
    """Discover fixed transforms on one spatial fold, validate on the other.

Coordinates are observed, mutually matched native image points. Test coordinates
never fit, simplify, or rank a transform. Validation counts fixed-threshold
support inside a training-derived spatial footprint; reported inlier residuals
are conditional on that threshold, not independent whole-object accuracy.

All hypotheses are retained, including unvalidated ones for diagnosis. Consumers
requiring supported motion must check ``hypothesis.validated``. Correspondences
may support multiple compatible hypotheses; no exclusive ownership is inferred.
"""
    source, target = np.asarray(source_points, np.float64), np.asarray(target_points, np.float64)
    if (source.ndim != 2 or source.shape[1:] != (2,) or target.shape != source.shape
            or not np.isfinite(source).all() or not np.isfinite(target).all()):
        raise ValueError('matching finite (N,2) source/target coordinates are required')
    if (len(shape) != 2 or any(not isinstance(v, (int, np.integer)) or v < 16 for v in shape)
            or not np.isfinite(ransac_threshold) or ransac_threshold <= 0
            or not isinstance(min_inliers, (int, np.integer)) or min_inliers < 8
            or not isinstance(max_motions, (int, np.integer)) or max_motions < 1
            or not isinstance(validation_block_size, (int, np.integer)) or validation_block_size < 4
            or not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 2**31-1):
        raise ValueError('invalid discovery geometry or limits')
    if len(source) and (min(source.min(), target.min()) < 0
            or (source[:, 0] >= shape[1]).any() or (target[:, 0] >= shape[1]).any()
            or (source[:, 1] >= shape[0]).any() or (target[:, 1] >= shape[0]).any()):
        raise ValueError('observed points must be inside both images')
    distances = (np.zeros(len(source), np.float64) if match_distances is None
                 else np.asarray(match_distances, np.float64))
    if distances.shape != (len(source),) or not np.isfinite(distances).all() or (distances < 0).any():
        raise ValueError('match distances must be finite nonnegative per-correspondence values')
    result = MotionDiscovery(source.copy(), target.copy(), distances.copy(),
                             unassigned_indices=np.arange(len(source), dtype=np.int64))
    cells = np.floor(source / validation_block_size).astype(np.int64)
    train = cells.sum(axis=1) % 2 == 0
    train_indices, test_indices = np.flatnonzero(train), np.flatnonzero(~train)
    minimum_training = max(4, math.ceil(min_inliers / 2))
    minimum_validation = max(3, math.ceil(min_inliers / 4))
    result.diagnostics = dict(training_indices=train_indices.tolist(), test_indices=test_indices.tolist(),
        minimum_training_inliers=minimum_training, minimum_validation_inliers=minimum_validation,
        ransac_threshold=ransac_threshold, validation_block_size=validation_block_size, seed=seed,
        selection_uses_validation_points=False, object_instances_inferred=False,
        model_comparison_margin=.25, minimum_distinct_support_fraction=.5,
        minimum_holdout_to_training_density_ratio=.5, proposal_families=['mixed', 'translation'],
        supplied_masks=False, supplied_camera=False, validation_kind='blocked feature geometry only',
        limitations=['Spatially overlapping descriptor footprints can correlate neighboring feature errors.',
                     'A held-out correspondence residual does not validate artwork identity or a full instance.',
                     'Changes without repeatable visual features may remain entirely unexplained.'])
    if len(source) < min_inliers or len(train_indices) < minimum_training:
        return result
    proposals = _proposal_pool(source[train_indices], target[train_indices], ransac_threshold,
                               minimum_training, max_motions, seed)
    result.diagnostics['candidate_pool_size'] = len(proposals)
    for proposal_index, proposal in enumerate(proposals):
        competing = [item['error'] for index,item in enumerate(proposals) if index != proposal_index]
        other = np.minimum.reduce(competing) if competing else np.full(len(train_indices), np.inf)
        proposal['distinct_training'] = (proposal['error'] <= ransac_threshold) & (proposal['error'] + .25 < other)
        proposal['distinct_score'] = float(np.maximum(0,1-(proposal['error'][proposal['distinct_training']]/ransac_threshold)**2).sum())
    # Proposal ranking and the bounded output budget use training evidence only.
    ranked = sorted(proposals, key=lambda item:(-item['distinct_score'], -item['score']))[:max_motions]
    for proposal in ranked:
        matrix, model = proposal['matrix'], proposal['model']
        errors = _errors(source,target,matrix)
        competing = [_errors(source,target,item['matrix']) for item in proposals if item is not proposal]
        competing_errors = np.minimum.reduce(competing) if competing else np.full(len(source),np.inf)
        distinct = errors + .25 < competing_errors
        training_inside = errors[train_indices] <= ransac_threshold
        fitted_indices = train_indices[proposal['distinct_training']]
        training_distinct_fraction = len(fitted_indices) / max(1,int(training_inside.sum()))
        scope = _spatial_validation_scope(source[fitted_indices], source[test_indices],
                                           validation_block_size / 2)
        train_scope = _spatial_validation_scope(source[fitted_indices], source[train_indices],
                                                 validation_block_size / 2)
        training_density = len(fitted_indices) / max(1, int(train_scope.sum()))
        eligible_indices = test_indices[scope]
        validation_inside = errors[eligible_indices] <= ransac_threshold
        validation_unique = validation_inside & distinct[eligible_indices]
        validation_indices = eligible_indices[validation_unique]
        validation_distinct_fraction = len(validation_indices) / max(1, int(validation_inside.sum()))
        support_indices = np.flatnonzero(errors <= ransac_threshold)
        source_coverage = _coverage(source[fitted_indices], shape, validation_block_size)
        target_coverage = _coverage(target[fitted_indices], shape, validation_block_size)
        validation_source_coverage = _coverage(source[validation_indices], shape, validation_block_size)
        validation_target_coverage = _coverage(target[validation_indices], shape, validation_block_size)
        spatial = all(coverage['occupied_cells'] >= 2 and coverage['hull_area'] >= max(64, 9*ransac_threshold**2)
                      and min(coverage['span_xy']) >= 4*ransac_threshold
                      for coverage in (source_coverage, target_coverage))
        validation_spatial = all(coverage['occupied_cells'] >= 2
                                 for coverage in (validation_source_coverage, validation_target_coverage))
        fraction = float(validation_unique.mean()) if len(validation_unique) else 0.
        density_consistent = fraction >= .5 * training_density
        distinct_supported = min(training_distinct_fraction, validation_distinct_fraction) >= .5
        valid = (len(fitted_indices) >= minimum_training and len(support_indices) >= min_inliers
                 and len(validation_indices) >= minimum_validation and density_consistent and spatial
                 and validation_spatial and distinct_supported)
        reason = ('supported_by_spatial_holdout' if valid else
                  'insufficient_training_spatial_extent' if not spatial else
                  'not_distinct_from_competing_trained_motion' if not distinct_supported else
                  'insufficient_heldout_support' if len(validation_indices) < minimum_validation else
                  'insufficient_heldout_spatial_extent' if not validation_spatial else
                  'heldout_geometric_disagreement')
        validation = dict(reason=reason, tested_indices=eligible_indices.tolist(),
            tested_count=len(eligible_indices), supporting_count=len(validation_indices), fit_fraction=fraction,
            median_error=float(np.median(errors[eligible_indices])) if len(eligible_indices) else None,
            p90_error=float(np.percentile(errors[eligible_indices], 90)) if len(eligible_indices) else None,
            inlier_median_error=float(np.median(errors[validation_indices])) if len(validation_indices) else None,
            spatial_extent_supported=spatial and validation_spatial, training_inliers=len(fitted_indices),
            training_spatial_extent_supported=spatial, heldout_spatial_extent_supported=validation_spatial,
            source_coverage=validation_source_coverage, target_coverage=validation_target_coverage,
            training_spatial_density=training_density, minimum_test_density=.5 * training_density,
            training_distinct_fraction=training_distinct_fraction,
            validation_distinct_fraction=validation_distinct_fraction,
            compatible_test_count=int(validation_inside.sum()), peel_threshold=proposal['peel_threshold'],
            proposal_family=proposal['family'],
            target_values_used_to_define_test_scope=False, fitted_on_training_only=True)
        hypothesis = GeometricHypothesis(model, matrix, bool(valid), support_indices, fitted_indices,
            validation_indices, source_coverage, target_coverage,
            float(np.median(errors[train_indices[training_inside]])),
            float(np.percentile(errors[train_indices[training_inside]], 90)), validation)
        result.hypotheses.append(hypothesis)
    assigned = np.zeros(len(source), bool)
    for hypothesis in result.hypotheses:
        if hypothesis.validated:
            assigned[hypothesis.support_indices] = True
    result.unassigned_indices = np.flatnonzero(~assigned)
    result.status = 'supported_motions' if assigned.any() else 'no_validated_motion'
    return result


def _sift_features(gray, max_features):
    sift = cv2.SIFT_create(nfeatures=max_features*2, contrastThreshold=.01, edgeThreshold=15)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0,2), np.float64), np.empty((0,128), np.float32)
    height, width = gray.shape
    quota = max(1, math.ceil(max_features / 48))
    occupied, selected = {}, []
    for index in sorted(range(len(keypoints)), key=lambda i: -keypoints[i].response):
        key = keypoints[index]
        x, y = key.pt
        radius = math.ceil(5.5 * key.size) + 2
        if min(x, y, width-1-x, height-1-y) < radius:
            continue
        cell = (min(7, int(x * 8 / width)), min(5, int(y * 6 / height)))
        if occupied.get(cell, 0) >= quota:
            continue
        occupied[cell] = occupied.get(cell, 0) + 1
        selected.append(index)
        if len(selected) == max_features:
            break
    return (np.asarray([keypoints[index].pt for index in selected], np.float64).reshape(-1,2),
            descriptors[selected])


def discover_pair_motions(first, second, *, max_features=12000, ransac_threshold=2.,
                          min_inliers=12, max_motions=8, descriptor_ratio=.75,
                          validation_block_size=32, seed=73):
    """Discover distinct supported native transforms from two source BGR frames.

Only finite 0..255 images are accepted. No masks, known transforms, scheduling
metadata, or initial camera choices enter this API. OpenCV's thread budget is
left to the caller; a native probe can call ``cv2.setNumThreads(4)`` beforehand.
Identity is a measured hypothesis, not an error fallback. Use only hypotheses
with ``validated`` true for downstream geometric evidence.
"""
    if (not isinstance(max_features, (int, np.integer)) or max_features < 48
            or not np.isfinite(descriptor_ratio) or not 0 < descriptor_ratio < 1):
        raise ValueError('invalid feature budget or descriptor ratio')
    a, b = _gray(first), _gray(second)
    if a.shape != b.shape:
        raise ValueError('source images must share geometry')
    p, first_desc = _sift_features(a, max_features)
    q, second_desc = _sift_features(b, max_features)
    source, target, distances = [], [], []
    if min(len(p), len(q)) >= 2:
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        forward = matcher.knnMatch(first_desc, second_desc, k=2)
        backward = matcher.knnMatch(second_desc, first_desc, k=2)
        reverse = {(pair[0].trainIdx, pair[0].queryIdx) for pair in backward
                   if len(pair) == 2 and pair[0].distance < descriptor_ratio*pair[1].distance}
        matches = [pair[0] for pair in forward if len(pair) == 2
                   and pair[0].distance < descriptor_ratio*pair[1].distance
                   and (pair[0].queryIdx, pair[0].trainIdx) in reverse]
        source_seen, target_seen = set(), set()
        for match in sorted(matches, key=lambda match: match.distance):
            source_key = tuple(np.rint(p[match.queryIdx]).astype(int))
            target_key = tuple(np.rint(q[match.trainIdx]).astype(int))
            if source_key in source_seen or target_key in target_seen:
                continue
            source_seen.add(source_key)
            target_seen.add(target_key)
            source.append(p[match.queryIdx])
            target.append(q[match.trainIdx])
            distances.append(match.distance)
    result = discover_correspondence_motions(np.asarray(source).reshape(-1,2),
        np.asarray(target).reshape(-1,2), a.shape, match_distances=np.asarray(distances),
        ransac_threshold=ransac_threshold, min_inliers=min_inliers, max_motions=max_motions,
        validation_block_size=validation_block_size, seed=seed)
    result.diagnostics.update(source_features=len(p), target_features=len(q), matched_features=len(source),
                              max_features=max_features, descriptor_ratio=descriptor_ratio,
                              feature_method='whole-frame grid-budgeted mutual SIFT',
                              native_shape=list(a.shape))
    return result
