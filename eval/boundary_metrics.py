"""Post-inference layer-boundary accounting without oracle-guided assignments."""
import cv2
import numpy as np

from cadence.motion_evidence import AMBIGUOUS, UNEXPLAINED, UNOBSERVED
from eval.grain_metrics import _statistics, _target_error


def _mask(mapping, name, shape):
    if mapping is None or name not in mapping:
        return None
    value = np.asarray(mapping[name])
    if value.shape != shape or value.dtype != bool:
        raise ValueError('truth masks must be boolean and match the inference raster')
    return value


def _validated_candidates(inference):
    evidence = inference.evidence
    labels, matrices = np.asarray(evidence.labels), np.asarray(evidence.matrices)
    indices, hypotheses = inference.candidate_indices, inference.discovery.hypotheses
    measured = np.asarray(evidence.measured)
    if (labels.ndim != 2 or labels.dtype.kind not in 'iu'
            or matrices.shape != (len(indices), 3, 3) or not np.isfinite(matrices).all()
            or measured.shape != (len(indices),) or measured.dtype != bool
            or np.any(~np.isin(labels, [AMBIGUOUS, UNEXPLAINED, UNOBSERVED, *range(len(indices))]))):
        raise ValueError('inference labels and mapped candidate matrices must have matching geometry')
    validated = np.zeros(len(indices), bool)
    for index, hypothesis_index in enumerate(indices):
        if hypothesis_index is None:
            continue
        if (not isinstance(hypothesis_index, (int, np.integer))
                or not 0 <= hypothesis_index < len(hypotheses)
                or not np.allclose(matrices[index], hypotheses[hypothesis_index].matrix, rtol=0, atol=1e-10)):
            raise ValueError('evidence candidate mapping differs from discovered geometry')
        validated[index] = bool(measured[index] and hypotheses[hypothesis_index].validated)
    return labels, matrices, validated


def _score(mask, labels, supported, assigned_error):
    if mask is None:
        return dict(status='unavailable', eligible_pixels=None)
    count = int(mask.sum())
    assigned = mask & (labels >= 0)
    return dict(
        status='available', eligible_pixels=count, assigned_pixels=int(assigned.sum()),
        assignment_fraction=float(assigned.sum() / count) if count else None,
        unique_correct_pixels=int((assigned & supported & (assigned_error <= 1)).sum()),
        unique_wrong_pixels=int((assigned & supported & (assigned_error > 1)).sum()),
        unique_unsupported_pixels=int((assigned & ~supported).sum()),
        ambiguous_pixels=int((mask & (labels == AMBIGUOUS)).sum()),
        unexplained_pixels=int((mask & (labels == UNEXPLAINED)).sum()),
        unobserved_pixels=int((mask & (labels == UNOBSERVED)).sum()),
        target_geometry_error=_statistics(assigned_error[assigned]))


def evaluate_boundary_pair(inference, truth, *, source_opaque=None, target_opaque=None):
    """Score fixed labels with full per-layer target-space denominators.

    Explicit opaque masks are evaluation-only maps keyed by layer name. Rich
    boundary truth supplies them by default; ordinary visible masks never imply
    opacity. Missing optional maps yield unavailable scopes, not empty successes.
    Mutually opaque samples require a complete bilinear source-opaque footprint
    under the true transform, using the compositor's OpenCV INTER_LINEAR raster.
    The source-hidden complement includes mixtures and out-of-frame samples.

    On older truth without identifiability metadata, correctness is geometric
    only. Explicitly unidentifiable layers cannot earn a supported unique label.
    Actual thin-detail support in BoundaryPairTruth uses the inherited faint_ink
    field; no missing thin detail is inferred from an edge detector here.
    """
    labels, matrices, validated = _validated_candidates(inference)
    if source_opaque is None:
        source_opaque = getattr(truth, 'fully_opaque_masks', None)
    if target_opaque is None:
        target_opaque = getattr(truth, 'target_fully_opaque_masks', None)
    optional_maps = dict(
        unchanged_visible='target_masks', faint_ink='faint_ink_masks', redraw='redraw_masks',
        raw_support='target_raw_support_masks', occluded='target_occluded_masks',
        boundary_band='target_boundary_band_masks')
    identifiable_map = getattr(truth, 'clean_motion_identifiable', {})
    layers = {}
    for name, matrix in truth.transforms.items():
        matrix = np.asarray(matrix, dtype=np.float64)
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.array_equal(matrix[2], [0, 0, 1])
                or abs(np.linalg.det(matrix[:2, :2])) < 1e-12):
            raise ValueError('truth transforms must be finite invertible affine matrices')
        visible = _mask(truth.target_visible_masks, name, labels.shape)
        if visible is None:
            raise ValueError('every truth layer needs a target-visible denominator')
        source_full = _mask(source_opaque, name, labels.shape)
        target_full = _mask(target_opaque, name, labels.shape)
        source_visible = _mask(getattr(truth, 'visible_masks', None), name, labels.shape)
        if ((source_full is not None and source_visible is not None and np.any(source_full & ~source_visible))
                or (target_full is not None and np.any(target_full & ~visible))):
            raise ValueError('fully opaque support must be a subset of visible support')
        mixed = _mask(getattr(truth, 'target_alpha_mixture_masks', None), name, labels.shape)
        if target_full is not None:
            expected_mixed = visible & ~target_full
            if mixed is not None and not np.array_equal(mixed, expected_mixed):
                raise ValueError('opaque and mixture masks must partition target visible support')
            mixed = expected_mixed
        elif mixed is not None and np.any(mixed & ~visible):
            raise ValueError('mixture support must be a subset of visible support')
        mutual = hidden = None
        if source_full is not None and target_full is not None:
            transported = cv2.warpAffine(
                source_full.astype(np.float32), matrix[:2], (labels.shape[1], labels.shape[0]),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mutual = target_full & (transported == 1)
            hidden = target_full & ~mutual
        masks = dict(all_visible=visible, opaque=target_full, mixed=mixed,
                     mutually_opaque=mutual, target_opaque_source_hidden=hidden)
        masks.update({scope: _mask(getattr(truth, field, None), name, labels.shape)
                      for scope, field in optional_maps.items()})
        raw, occluded = masks['raw_support'], masks['occluded']
        if raw is not None and occluded is not None:
            if np.any(visible & occluded) or not np.array_equal(raw, visible | occluded):
                raise ValueError('visible and occluded masks must partition raw support')
        identifiable = bool(identifiable_map[name]) if name in identifiable_map else None
        assigned_error = np.full(labels.shape, np.nan)
        supported = np.zeros(labels.shape, bool)
        for index, candidate in enumerate(matrices):
            take = labels == index
            error = _target_error(candidate, matrix, labels.shape)
            assigned_error[take] = error[take]
            supported[take] = identifiable is not False and validated[index]
        layers[name] = dict(
            clean_motion_identifiable=identifiable, drawing_same=bool(truth.drawing_same[name]),
            opacity_source_available=source_full is not None, opacity_target_available=target_full is not None,
            scopes={scope: _score(mask, labels, supported, assigned_error) for scope, mask in masks.items()})
    return dict(
        layers=layers, geometry_limit_target_pixels=1., evaluation_uses_truth_only_after_inference=True,
        drawing_identity_inferred=False, source_opacity_transport='OpenCV INTER_LINEAR equals 1; constant-zero border',
        caveats=[
            'All supplied target scope pixels remain in denominators, including abstentions and occlusion.',
            'Unavailable opacity is not inferred from boolean visible support.',
            'Source-hidden means source footprint not entirely opaque: hidden, mixed, or outside the raster.',
            'Missing identifiability metadata is null; supported correctness then means geometry agreement only.',
            'Unidentifiable-layer unique labels are unsupported even when oracle geometry matches.',
            'Mixed and fully occluded scopes describe contributions, not exclusive recoverable pixel ownership.',
            'Faint-ink means supplied actual detail support; the boundary fixture uses it for thin wand and hair.',
            'Scopes overlap; do not sum them. Geometry agreement does not establish unchanged artwork.'])
