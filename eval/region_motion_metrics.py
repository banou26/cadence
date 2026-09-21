"""Evaluation-only geometry diagnostics for frozen source-image proposals.

Pixel-center labels do not identify the layer that generated a descriptor.
Shape features may lie outside their binary region, and opacity mixes layers.
These metrics never select, repair, certify or feed a transform to rendering.
"""
from collections import Counter
from collections.abc import Mapping
import math

import cv2
import numpy as np


OUTSIDE = -2
AMBIGUOUS = -1


def _points(value):
    array = np.asarray(value)
    if (array.dtype.kind not in 'fiu' or array.ndim != 2 or array.shape[1:] != (2,)
            or not np.isfinite(array).all()):
        raise ValueError('finite numeric (N,2) pixel-center coordinates required')
    return array.astype(np.float64, copy=False)


def _affine(value):
    array = np.asarray(value)
    if (array.dtype.kind not in 'fiu' or array.shape != (3, 3)
            or not np.isfinite(array).all() or not np.array_equal(array[2], [0, 0, 1])):
        raise ValueError('finite affine 3x3 matrix with last row [0,0,1] required')
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(np.linalg.det(array[:2, :2])) or np.linalg.det(array[:2, :2]) == 0:
        raise ValueError('nonsingular affine matrix required')
    return array


def _frozen(value):
    array = np.ascontiguousarray(value)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _threshold(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.floating, np.integer))
            or not np.isfinite(value) or value <= 0):
        raise ValueError('positive finite native-pixel error threshold required')
    return float(value)


def _models(transforms):
    if (not isinstance(transforms, Mapping) or not transforms
            or any(type(key) is not int or key < 0 for key in transforms)):
        raise ValueError('nonnegative integer render-slot IDs and affine transforms required')
    return {key: _affine(transforms[key]) for key in sorted(transforms)}


def _owners(value, slots):
    array = np.asarray(value)
    if (array.dtype.kind != 'i' or array.ndim != 2 or min(array.shape) < 1
            or not set(np.unique(array)).issubset({AMBIGUOUS, *slots})):
        raise ValueError('signed categorical owner image: -1 ambiguity or a declared render slot')
    return array


def transform_points(points, matrix):
    """Map finite pixel centers by an invertible affine; reject nonfinite output."""
    points, matrix = _points(points), _affine(matrix)
    with np.errstate(over='raise', invalid='raise'):
        try:
            result = points @ matrix[:2, :2].T + matrix[:2, 2]
        except FloatingPointError as error:
            raise ValueError('affine coordinate arithmetic overflow') from error
    if not np.isfinite(result).all():
        raise ValueError('nonfinite mapped pixel coordinates')
    return _frozen(result)


def native_motion_matrix(matrix, source_analysis_to_native, target_analysis_to_native):
    """Conjugate source-to-target geometry using both exact pixel-center resizes."""
    matrix = _affine(matrix)
    source, target = _affine(source_analysis_to_native), _affine(target_analysis_to_native)
    with np.errstate(over='raise', invalid='raise'):
        try:
            native = target @ matrix @ np.linalg.inv(source)
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            raise ValueError('invalid resize-conjugation arithmetic') from error
    return _frozen(_affine(native))


def sample_center_owners(points, owners):
    """Label a subpixel center only when its floor/ceil pixel labels all agree.

    OUTSIDE includes centers beyond [0,W-1] x [0,H-1]. AMBIGUOUS includes mixed
    alpha or categorical boundaries. Even an unambiguous result says nothing
    about the descriptor footprint or the layer that generated its shape.
    """
    points = _points(points)
    owners = np.asarray(owners)
    if (owners.dtype.kind != 'i' or owners.ndim != 2 or min(owners.shape) < 1
            or np.any(owners < AMBIGUOUS)):
        raise ValueError('signed owner image with -1 as the only ambiguity label required')
    height, width = owners.shape
    result = np.full(len(points), OUTSIDE, np.int64)
    inside = ((points[:, 0] >= 0) & (points[:, 0] <= width - 1)
              & (points[:, 1] >= 0) & (points[:, 1] <= height - 1))
    indices = np.flatnonzero(inside)
    low, high = np.floor(points[inside]).astype(np.int64), np.ceil(points[inside]).astype(np.int64)
    labels = np.column_stack([owners[y, x] for x, y in (
        (low[:, 0], low[:, 1]), (low[:, 0], high[:, 1]),
        (high[:, 0], low[:, 1]), (high[:, 0], high[:, 1]))])
    same = (labels >= 0).all(axis=1) & (labels == labels[:, :1]).all(axis=1)
    result[indices] = AMBIGUOUS
    result[indices[same]] = labels[same, 0]
    return _frozen(result)


def _summary(errors, threshold):
    if not len(errors):
        return dict(count=0, median=None, p90=None, maximum=None, above_threshold=0)
    return dict(count=len(errors), median=float(np.median(errors)),
        p90=float(np.percentile(errors, 90)), maximum=float(np.max(errors)),
        above_threshold=int(np.count_nonzero(errors > threshold)))


def _error_norm(vectors):
    errors = np.hypot(vectors[:, 0], vectors[:, 1])
    if not np.isfinite(errors).all():
        raise ValueError('nonfinite displacement error')
    return errors


def _correspondence_error(points, target, matrix):
    # Accurate summation handles either translation/target or linear/offset
    # cancellation without depending on one favorable addition order.
    linear = points[:, None, :] * matrix[None, :2, :2]
    try:
        residual = np.fromiter((math.fsum((linear[i, axis, 0], linear[i, axis, 1],
            matrix[axis, 2], -target[i, axis])) for i in range(len(points)) for axis in (0, 1)),
            dtype=np.float64, count=2*len(points)).reshape(-1, 2)
    except (OverflowError, ValueError) as error:
        raise ValueError('nonfinite correspondence displacement arithmetic') from error
    return _error_norm(residual)


def score_center_correspondences(source_points, target_points, source_owners,
                                 target_owners, transforms, artwork_changed, *, threshold=1.):
    """Retain all matches and their geometric errors against every true slot.

    Inputs are frozen native-space correspondences and evaluation-only truth.
    Center-label disagreement is NOT called a wrong-object match. Every match
    is also tested against every slot transform independently of its center;
    multiple compatible slots remain ambiguous, even with zero motion error.
    Endpoint redraw and expected center visibility are separate diagnostics.
    """
    source, target = _points(source_points), _points(target_points)
    if target.shape != source.shape:
        raise ValueError('equal source and target correspondence populations required')
    models, threshold = _models(transforms), _threshold(threshold)
    if (not isinstance(artwork_changed, Mapping) or set(artwork_changed) != set(models)
            or any(type(value) is not bool for value in artwork_changed.values())):
        raise ValueError('explicit boolean endpoint-artwork changes for every render slot required')
    source_map, target_map = _owners(source_owners, models), _owners(target_owners, models)
    source_labels, target_labels = sample_center_owners(source, source_map), sample_center_owners(target, target_map)
    categories = np.full(len(source), 'different_center_slots', dtype='<U32')
    known = (source_labels >= 0) & (target_labels >= 0)
    same = known & (source_labels == target_labels)
    changed = np.asarray([artwork_changed.get(int(slot), False) for slot in source_labels], bool)
    categories[same & ~changed] = 'same_center_slot_held_art'
    categories[same & changed] = 'same_center_slot_redraw'
    categories[target_labels == AMBIGUOUS] = 'target_center_ambiguous'
    categories[target_labels == OUTSIDE] = 'target_center_outside'
    categories[source_labels == AMBIGUOUS] = 'source_center_ambiguous'
    categories[source_labels == OUTSIDE] = 'source_center_outside'
    errors, expected_owners, slot_summaries = [], [], {}
    center_error = [None] * len(source)
    for slot, matrix in models.items():
        expected = transform_points(source, matrix)
        error = _correspondence_error(source, target, matrix)
        expected_label = sample_center_owners(expected, target_map)
        selected = source_labels == slot
        for index in np.flatnonzero(selected):
            center_error[index] = float(error[index])
        slot_summaries[str(slot)] = dict(
            all_match_geometry=_summary(error, threshold),
            source_center_labelled_geometry=_summary(error[selected], threshold),
            same_center_slot_geometry=_summary(error[same & selected], threshold),
            source_center_matches=int(selected.sum()),
            expected_center_same_slot=int(np.count_nonzero(selected & (expected_label == slot))),
            expected_center_other_slot=int(np.count_nonzero(selected & (expected_label >= 0) & (expected_label != slot))),
            expected_center_ambiguous=int(np.count_nonzero(selected & (expected_label == AMBIGUOUS))),
            expected_center_outside=int(np.count_nonzero(selected & (expected_label == OUTSIDE))),
            endpoint_artwork_changed=artwork_changed[slot],
            source_uniquely_owned_pixels=int(np.count_nonzero(source_map == slot)),
            target_uniquely_owned_pixels=int(np.count_nonzero(target_map == slot)))
        errors.append(error)
        expected_owners.append(expected_label)
    error_table = np.column_stack(errors)
    compatible = error_table <= threshold
    counts = compatible.sum(axis=1)
    return dict(scope='evaluation_only_center_labels_and_geometry', native_pixel_threshold=threshold,
        correspondence_count=len(source), slot_order=list(models), category_counts=dict(Counter(categories.tolist())),
        categories=_frozen(categories), source_center_owners=source_labels, target_center_owners=target_labels,
        source_center_displacement_error=center_error,
        per_slot_displacement_errors=_frozen(error_table),
        per_slot_expected_target_center_owners=_frozen(np.column_stack(expected_owners)),
        compatible_slot_count=_frozen(counts), slots=slot_summaries,
        no_compatible_motion=int(np.count_nonzero(counts == 0)),
        one_compatible_motion=int(np.count_nonzero(counts == 1)),
        multiple_compatible_motions=int(np.count_nonzero(counts > 1)),
        known_center_label_disagreements=int(np.count_nonzero(known & ~same)),
        descriptor_layer_ownership_inferred=False, persistent_identity_evaluated=False,
        proposals_changed=False, artifact_free_claim=False)


def mask_support_hull(mask):
    """Exact convex hull of every true mask pixel center, including thin islands.

    For two affine maps, displacement-error norm is convex in position. Its
    maximum over these vertices equals its maximum over all mask pixel centers;
    it is not a sampled mean or a claim about excluded/mixed-alpha pixels.
    """
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.ndim != 2 or min(mask.shape) < 1:
        raise ValueError('nonempty two-dimensional boolean support image required')
    if max(mask.shape) > 2**24:
        raise ValueError('mask pixel centers must be exactly representable in float32')
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return _frozen(np.empty((0, 2), np.float64))
    points = np.column_stack((xx, yy)).astype(np.float32)
    return _frozen(cv2.convexHull(points).reshape(-1, 2).astype(np.float64))


def score_motion_proposals(motions, support_hulls, transforms, *, threshold=1.):
    """Compare EVERY native affine proposal against EVERY slot's support hull.

    ``support_hulls`` must be evaluation-only full-domain hulls, not selected
    inlier locations. No oracle-best matrix is returned for rendering. Equal
    true motion for different slots cannot establish their separate identity.
    Spatial-check flags are reported, never upgraded to layer validation.
    """
    models, threshold = _models(transforms), _threshold(threshold)
    if not isinstance(support_hulls, Mapping) or set(support_hulls) != set(models):
        raise ValueError('a support hull, including explicit empty hulls, for every slot required')
    hulls = {slot: _points(support_hulls[slot]) for slot in models}
    proposals = list(motions)
    reports, compatible, checked_compatible = [], {slot: [] for slot in models}, {slot: [] for slot in models}
    for index, motion in enumerate(proposals):
        if (not isinstance(motion, Mapping)
                or type(motion.get('spatial_geometry_check_passed')) is not bool):
            raise ValueError('motion records require explicit spatial geometry check flags')
        matrix = _affine(motion['matrix'])
        slots = {}
        for slot in models:
            points = hulls[slot]
            difference = matrix[:2] - models[slot][:2]
            error = _error_norm(points @ difference[:, :2].T + difference[:, 2])
            maximum = float(error.max()) if len(error) else None
            matches = maximum is not None and maximum <= threshold
            slots[str(slot)] = dict(support_hull_vertices=len(points),
                maximum_displacement_error=maximum, geometrically_compatible=matches,
                empty_support_geometry=not len(points))
            if matches:
                compatible[slot].append(index)
                if motion['spatial_geometry_check_passed']:
                    checked_compatible[slot].append(index)
        reports.append(dict(proposal_index=index, slots=slots,
            spatial_geometry_check_passed=motion['spatial_geometry_check_passed'],
            layer_identity_certified=False))
    return dict(scope='evaluation_only_full_support_affine_maximum', native_pixel_threshold=threshold,
        proposal_count=len(proposals), proposals=reports,
        slots={str(slot): dict(support_hull_vertices=len(hulls[slot]),
            empty_support_geometry=not len(hulls[slot]), compatible_proposal_indices=compatible[slot],
            spatially_checked_compatible_proposal_indices=checked_compatible[slot]) for slot in models},
        nonempty_slots_without_compatible_proposal=[slot for slot in models if len(hulls[slot]) and not compatible[slot]],
        nonempty_slots_without_checked_compatible_proposal=[slot for slot in models if len(hulls[slot]) and not checked_compatible[slot]],
        layer_identity_certified=False, proposals_changed=False, artifact_free_claim=False)
