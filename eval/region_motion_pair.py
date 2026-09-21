"""Join one already-frozen proposal pair to evaluation-only fixture truth.

The whole-pack driver must authenticate all twelve source and RGB baseline
cases before calling this function. It does not perform file authentication
or establish that descriptors belong to the fixture's three compositing slots.
"""
from collections.abc import Mapping

import numpy as np

from eval.region_motion_metrics import (
    native_motion_matrix, score_center_correspondences, score_motion_proposals,
    transform_points,
)


def _indices(value, count):
    array = np.asarray(value)
    if array.size == 0 and array.shape == (0,):
        return np.empty(0, np.int64)
    if (array.dtype.kind not in 'iu' or array.ndim != 1 or np.any(array < 0)
            or np.any(array >= count) or len(np.unique(array)) != len(array)):
        raise ValueError('distinct in-range correspondence indices required')
    return array.astype(np.int64)


def _resize(row, owners):
    resize = row['resize']
    original, analysis = resize['original_shape'], resize['analysis_shape']
    if (len(original) != 3 or len(analysis) != 3 or original[2] != 3 or analysis[2] != 3
            or any(type(value) is not int or value < 1 for value in (*original, *analysis))
            or tuple(original[:2]) != owners.shape or resize['coordinate_convention'] != 'pixel_centers'):
        raise ValueError('exact native/analysis BGR dimensions and pixel-center convention required')
    sx, sy = analysis[1] / original[1], analysis[0] / original[0]
    expected = np.array([[1/sx, 0, (1/sx-1)/2], [0, 1/sy, (1/sy-1)/2], [0, 0, 1.]])
    forward = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1.]])
    if (not np.array_equal(expected, resize['analysis_to_original'])
            or not np.array_equal(forward, resize['original_to_analysis'])):
        raise ValueError('archived resize differs from the exact pixel-center geometry')
    return expected


def _numeric_keys(value):
    if isinstance(value, Mapping):
        return {str(key): _numeric_keys(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_numeric_keys(item) for item in value]
    return value


def evaluate_frozen_pair(proposal, source_record, target_record, truth, *, threshold=1.):
    """Score unchanged region or RGB proposals in the same native coordinates.

    Models are checked over the source-coordinate union of BOTH endpoint
    contribution hulls, not just inlier centers or opaque pixels. This keeps
    newly entering and entirely translucent slots in the geometry denominator.
    The expected placement is defined across redraws but is not pointwise
    artwork correspondence. All hypotheses and unassigned matches are retained.
    """
    if not isinstance(proposal, Mapping) or any(proposal.get(name) is not False for name in (
            'independently_validated', 'layer_instances_inferred', 'drawing_ids_inferred')):
        raise ValueError('unmodified proposal-only evidence required')
    source_id, target_id = source_record['source_id'], target_record['source_id']
    metadata = truth['metadata']
    if (type(source_id) is not int or type(target_id) is not int or source_id == target_id
            or source_id != metadata['source_id'] or target_id != metadata['target_id']):
        raise ValueError('truth and archived proposal endpoint IDs differ')
    correspondence = proposal['correspondence']
    if (correspondence['source_pixel_sha256'] != source_record['analysis_pixel_sha256']
            or correspondence['target_pixel_sha256'] != target_record['analysis_pixel_sha256']):
        raise ValueError('proposal and archived analysis image hashes differ')
    source_resize = _resize(source_record, truth['source_owners'])
    target_resize = _resize(target_record, truth['target_owners'])
    source = transform_points(correspondence['source_points'], source_resize)
    target = transform_points(correspondence['target_points'], target_resize)
    if source.shape != target.shape:
        raise ValueError('source and target match populations differ')
    for row, points in ((source_record, correspondence['source_points']),
                        (target_record, correspondence['target_points'])):
        points = np.asarray(points)
        h, w = row['resize']['analysis_shape'][:2]
        if np.any(points < 0) or np.any(points[:, 0] >= w) or np.any(points[:, 1] >= h):
            raise ValueError('proposal feature centers must be in the archived analysis viewport')
    models = truth['transforms']
    if (set(models) != set(truth['source_contributing_hulls'])
            or set(models) != set(truth['target_contributing_hulls'])):
        raise ValueError('both endpoint hulls for every authored slot required')
    hulls = {}
    for slot, matrix in models.items():
        source_hull = transform_points(truth['source_contributing_hulls'][slot], np.eye(3))
        target_in_source = transform_points(truth['target_contributing_hulls'][slot], np.linalg.inv(matrix))
        hulls[slot] = np.concatenate((source_hull, target_in_source))
    motions, assigned = [], np.zeros(len(source), bool)
    for motion in proposal['motions']:
        if (motion.get('independently_validated') is not False or motion.get('layer_identity') is not None
                or motion.get('status') != 'proposal_only'
                or type(motion.get('spatial_geometry_check_passed')) is not bool):
            raise ValueError('every hypothesis must retain uncertified proposal status')
        support = (motion['support_indices'] if 'support_indices' in motion
                   else motion['spatial_geometry_diagnostics']['support_indices'])
        indices = _indices(support, len(source))
        if motion['spatial_geometry_check_passed']:
            assigned[indices] = True
        motions.append(dict(matrix=native_motion_matrix(motion['matrix'], source_resize, target_resize),
            spatial_geometry_check_passed=motion['spatial_geometry_check_passed']))
    unassigned = _indices(proposal['unassigned_correspondence_indices'], len(source))
    if not np.array_equal(unassigned, np.flatnonzero(~assigned)):
        raise ValueError('unassigned population differs from complete spatially checked support')
    return dict(scope='evaluation_only_frozen_pair_geometry', source_id=source_id, target_id=target_id,
        correspondence_count=len(source), proposal_count=len(motions),
        unassigned_correspondence_indices=unassigned, native_source_points=source, native_target_points=target,
        centers=score_center_correspondences(source, target, truth['source_owners'], truth['target_owners'],
            models, truth['artwork_changed'], threshold=threshold),
        motion_geometry=score_motion_proposals(motions, hulls, models, threshold=threshold),
        geometry_domain='union of source and inverse-mapped target positive-contribution pixel-center hulls',
        native_proposal_matrices=[motion['matrix'] for motion in motions],
        expected_slot_matrices={str(slot): matrix for slot, matrix in models.items()},
        slot_geometry_vertices={str(slot): points for slot, points in hulls.items()},
        source_counts=_numeric_keys(truth['source_counts']), target_counts=_numeric_keys(truth['target_counts']),
        truth_metadata=_numeric_keys(metadata), input_authentication_performed_here=False,
        layer_identity_certified=False, proposals_changed=False, artifact_free_claim=False)
