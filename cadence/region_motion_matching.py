"""Bounded region-shape correspondences, not layer ownership or artwork identity.

Color and displacement restrict descriptor competitors before either ratio
test. Region centroids never enter the position estimates. Shape descriptors
within a region share segmentation evidence, so spatial point checks cannot
be promoted to independent validation of that region or a whole layer.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from types import MappingProxyType

import cv2
import numpy as np

from cadence.motion_discovery import discover_correspondence_motions
from cadence.region_motion_features import RegionFeatures


@dataclass(frozen=True)
class RegionMatchConfig:
    """Fixed proposal gates in input-image pixels, BGR levels and SIFT L2 units."""

    max_color_distance: float = 30.
    ratio: float = .75
    max_descriptor_distance: float = 300.
    max_displacement: float = 192.
    min_region_pair_matches: int = 2
    query_block_size: int = 64

    def __post_init__(self):
        for name in ('max_color_distance', 'ratio', 'max_descriptor_distance', 'max_displacement'):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value) or value <= 0 or name == 'ratio' and value >= 1):
                raise ValueError('positive finite matching gates and a ratio strictly below one required')
            object.__setattr__(self, name, float(value))
        for name in ('min_region_pair_matches', 'query_block_size'):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                    or value < 1 or name == 'query_block_size' and value > 1024):
                raise ValueError('positive integer counts and query blocks at most 1024 required')
            object.__setattr__(self, name, int(value))


def _readonly(values, dtype, shape=None):
    array = np.asarray(values, dtype=dtype)
    if shape is not None:
        array = array.reshape(shape)
    return np.frombuffer(np.ascontiguousarray(array).tobytes(), dtype=array.dtype).reshape(array.shape)


def _directional(query, train, config):
    decisions = []
    matcher = cv2.BFMatcher.create(cv2.NORM_L2, crossCheck=False)
    train_points = train.points.astype(np.float64)
    train_colors = train.colors.astype(np.float64)
    for start in range(0, len(query.points), config.query_block_size):
        stop = min(start + config.query_block_size, len(query.points))
        delta = query.points[start:stop].astype(np.float64)[:, None] - train_points[None]
        near = np.linalg.norm(delta, axis=2) <= config.max_displacement
        color_delta = query.colors[start:stop].astype(np.float64)[:, None] - train_colors[None]
        feasible = near & (np.linalg.norm(color_delta, axis=2) <= config.max_color_distance)
        counts = feasible.sum(axis=1)
        neighbors = ([()] * (stop - start) if not len(train.points) else matcher.knnMatch(
            query.descriptors[start:stop], train.descriptors, k=2,
            mask=np.ascontiguousarray(feasible, dtype=np.uint8), compactResult=False))
        if len(neighbors) != stop - start:
            raise RuntimeError('descriptor matcher omitted directional query rows')
        for local, matches in enumerate(neighbors):
            matches = sorted(matches, key=lambda match: (match.distance, match.trainIdx))
            row = dict(feature_index=start + local, feasible_candidates=int(counts[local]),
                       best_index=None, best_distance=None, second_distance=None,
                       ratio_pass=False, status='insufficient_competitors')
            if matches:
                row.update(best_index=int(matches[0].trainIdx), best_distance=float(matches[0].distance))
            if len(matches) >= 2:
                first, second = matches[:2]
                passed = first.distance < config.ratio * second.distance
                row.update(second_distance=float(second.distance), ratio_pass=bool(passed),
                           status='ambiguous_descriptor')
                if passed:
                    row['status'] = ('directional_match' if first.distance <= config.max_descriptor_distance
                                     else 'descriptor_distance_limit')
            decisions.append(row)
    return decisions


def match_region_features(first, second, *, config=None):
    """Return mutual shape-feature matches and every directional decision.

Both inputs must be image-only ``RegionFeatures`` in the same input geometry.
Singleton competitors and duplicate descriptor ties are left unexplained.
The absolute descriptor limit applies to the winning distance only, after
finding the two nearest color/displacement-feasible competitors. Complete
region-pair counts are retained even when their minimum witness gate fails.

Returned coordinate/index arrays are immutable detached snapshots. Records
are immutable mappings; this function does not output masks, drawing IDs,
confidence probabilities, missing-time fills or certified layer transforms.
"""
    config = RegionMatchConfig() if config is None else config
    if (not isinstance(first, RegionFeatures) or not isinstance(second, RegionFeatures)
            or not isinstance(config, RegionMatchConfig)):
        raise ValueError('two RegionFeatures and a RegionMatchConfig are required')
    if first.image_shape != second.image_shape:
        raise ValueError('matching input image geometries required')
    forward, backward = _directional(first, second, config), _directional(second, first, config)
    mutual = []
    for row in forward:
        if row['status'] != 'directional_match':
            continue
        source, target = row['feature_index'], row['best_index']
        reverse = backward[target]
        if reverse['status'] != 'directional_match' or reverse['best_index'] != source:
            row['status'] = 'not_mutual'
            continue
        mutual.append((source, target, row['best_distance']))
    counts = Counter((int(first.region_ids[source]), int(second.region_ids[target]))
                     for source, target, _ in mutual)
    accepted = []
    for source, target, distance in mutual:
        pair = (int(first.region_ids[source]), int(second.region_ids[target]))
        keep = counts[pair] >= config.min_region_pair_matches
        forward[source]['status'] = backward[target]['status'] = (
            'proposed_correspondence' if keep else 'insufficient_region_pair_matches')
        if keep:
            accepted.append((source, target, distance))
    for row in backward:
        if row['status'] == 'directional_match':
            row['status'] = 'not_mutual'
    indices = np.asarray([(source, target) for source, target, _ in accepted], np.int64).reshape(-1, 2)
    source_indices, target_indices = indices[:, 0], indices[:, 1]
    return dict(
        scope='region_shape_correspondence_proposals',
        source_points=_readonly(first.points[source_indices], np.float64, (-1, 2)),
        target_points=_readonly(second.points[target_indices], np.float64, (-1, 2)),
        source_feature_indices=_readonly(source_indices, np.int64),
        target_feature_indices=_readonly(target_indices, np.int64),
        source_region_ids=_readonly(first.region_ids[source_indices], np.int64),
        target_region_ids=_readonly(second.region_ids[target_indices], np.int64),
        descriptor_distances=_readonly([distance for _, _, distance in accepted], np.float64),
        source_decisions=tuple(MappingProxyType(row) for row in forward),
        target_decisions=tuple(MappingProxyType(row) for row in backward),
        candidate_records=tuple(MappingProxyType(dict(source_region_id=pair[0], target_region_id=pair[1],
            mutual_matches=count, retained=count >= config.min_region_pair_matches,
            status=('proposed_region_pair' if count >= config.min_region_pair_matches
                    else 'insufficient_region_pair_matches'))) for pair, count in sorted(counts.items())),
        config=MappingProxyType(asdict(config)), image_shape=first.image_shape,
        source_pixel_sha256=first.source_pixel_sha256, target_pixel_sha256=second.source_pixel_sha256,
        independently_validated=False, layer_instances_inferred=False, drawing_ids_inferred=False,
        source_images_modified=False, zero_motion_fallback=False,
        correlation_scope='Feature descriptors share segmented shape evidence within and between adjacent regions.')


def propose_region_motions(first, second, *, match_config=None, motion_options=None):
    """Wrap existing robust geometry as proposals, never independent region proof.

The original spatial-fold geometry diagnostics remain available. Their pass
flag does not become layer validation: one segmented shape can produce many
correlated features on both sides of that split. Region identities are local
to their own image, not tracked objects, even when a fitted motion agrees.
"""
    matches = match_region_features(first, second, config=match_config)
    options = {} if motion_options is None else dict(motion_options)
    if 'match_distances' in options:
        raise ValueError('descriptor distances are owned by the frozen matches')
    discovered = discover_correspondence_motions(matches['source_points'], matches['target_points'],
        first.image_shape, match_distances=matches['descriptor_distances'], **options)
    motions = []
    for hypothesis in discovered.hypotheses:
        pairs = sorted({(int(matches['source_region_ids'][index]), int(matches['target_region_ids'][index]))
                        for index in hypothesis.support_indices})
        motions.append(dict(model=hypothesis.model, matrix=hypothesis.matrix.tolist(),
            spatial_geometry_check_passed=bool(hypothesis.validated), region_pairs=pairs,
            source_feature_indices=matches['source_feature_indices'][hypothesis.support_indices].tolist(),
            target_feature_indices=matches['target_feature_indices'][hypothesis.support_indices].tolist(),
            spatial_geometry_diagnostics=hypothesis.to_dict(), status='proposal_only',
            independently_validated=False, layer_identity=None))
    return dict(correspondence=matches, motions=motions, geometric_status=discovered.status,
        spatial_geometry_diagnostics=discovered.diagnostics, independently_validated=False,
        unassigned_correspondence_indices=_readonly(discovered.unassigned_indices, np.int64),
        unassigned_source_feature_indices=_readonly(
            matches['source_feature_indices'][discovered.unassigned_indices], np.int64),
        unassigned_target_feature_indices=_readonly(
            matches['target_feature_indices'][discovered.unassigned_indices], np.int64),
        layer_instances_inferred=False, drawing_ids_inferred=False, zero_motion_fallback=False)
