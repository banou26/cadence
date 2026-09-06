"""Post-inference grain evaluation; oracle truth never chooses an inference label."""
import numpy as np

from cadence.motion_evidence import AMBIGUOUS, UNEXPLAINED, UNOBSERVED


def _statistics(values):
    if not np.isfinite(values).all():
        raise ValueError('evaluated geometric errors must be finite')
    return dict(samples=int(values.size), mean=float(values.mean()) if values.size else None,
                p90=float(np.percentile(values, 90)) if values.size else None,
                maximum=float(values.max()) if values.size else None)


def _project(points, matrix):
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def _target_error(matrix, truth_matrix, shape):
    y, x = np.indices(shape)
    points = np.column_stack((x.ravel(), y.ravel()))
    return np.linalg.norm(_project(points, matrix @ np.linalg.inv(truth_matrix)) - points,
                          axis=1).reshape(shape)


def evaluate_grain_pair(inference, truth):
    """Score fixed inference against clean layer truth with complete denominators.

    Unique labels on clean-motion-unidentifiable layers are unsupported even if
    they happen to match an arbitrary latent oracle transform. A posthoc best
    validated candidate within one target pixel (p90 on unchanged source support)
    can expose fine residual diagnostics, but never changes inferred labels.
    Fine support additionally requires observed/calibrated samples and local
    geometric agreement. A below-limit fine residual does not establish a hold.
    """
    evidence = inference.evidence
    labels, matrices = np.asarray(evidence.labels), np.asarray(evidence.matrices)
    indices = inference.candidate_indices
    hypotheses = inference.discovery.hypotheses
    if (labels.ndim != 2 or labels.dtype.kind not in 'iu' or matrices.shape != (len(indices), 3, 3)
            or not np.isfinite(matrices).all() or np.asarray(evidence.measured).shape != (len(indices),)
            or np.any(~np.isin(labels, [AMBIGUOUS, UNEXPLAINED, UNOBSERVED, *range(len(indices))]))):
        raise ValueError('inference labels and mapped candidate matrices must have matching geometry')
    validated = np.zeros(len(indices), bool)
    for index, hypothesis_index in enumerate(indices):
        if hypothesis_index is None:
            continue
        if (not isinstance(hypothesis_index, (int, np.integer)) or not 0 <= hypothesis_index < len(hypotheses)
                or not np.allclose(matrices[index], hypotheses[hypothesis_index].matrix, rtol=0, atol=1e-10)):
            raise ValueError('evidence candidate mapping differs from discovered geometry')
        validated[index] = bool(evidence.measured[index] and hypotheses[hypothesis_index].validated)
    scope_maps = dict(all_visible=truth.target_visible_masks, unchanged_visible=truth.target_masks,
                       redraw=truth.redraw_masks, faint_ink=truth.faint_ink_masks)
    layers = {}
    for name, true_matrix in truth.transforms.items():
        true_matrix = np.asarray(true_matrix)
        source_mask = np.asarray(truth.feature_masks[name])
        masks = {scope: np.asarray(mapping[name]) for scope, mapping in scope_maps.items()}
        if (true_matrix.shape != (3, 3) or not np.isfinite(true_matrix).all()
                or source_mask.shape != labels.shape or source_mask.dtype != bool
                or any(mask.shape != labels.shape or mask.dtype != bool for mask in masks.values())):
            raise ValueError('truth geometry and boolean masks must match the inference raster')
        identifiable = bool(truth.clean_motion_identifiable[name])
        y, x = np.nonzero(source_mask)
        points = np.column_stack((x, y)).astype(np.float64)[::4]
        best = None
        if identifiable and len(points):
            projected = _project(points, true_matrix)
            for index, hypothesis in enumerate(hypotheses):
                if not hypothesis.validated:
                    continue
                error = _statistics(np.linalg.norm(_project(points, hypothesis.matrix) - projected, axis=1))
                if error['p90'] <= 1 and (best is None or error['p90'] < best['geometry_error']['p90']):
                    mapped = [i for i, value in enumerate(indices) if value == index and validated[i]]
                    best = dict(discovery_index=int(index), evidence_index=int(mapped[0]) if mapped else None,
                                geometry_error=error)
        geometry_errors = [_target_error(matrix, true_matrix, labels.shape) for matrix in matrices]
        assigned_error = np.full(labels.shape, np.nan)
        supported = np.zeros(labels.shape, bool)
        for index, error in enumerate(geometry_errors):
            take = labels == index
            assigned_error[take] = error[take]
            supported[take] = identifiable and validated[index]
        fine_observed, fine_disagreement = np.zeros(labels.shape, bool), np.zeros(labels.shape, bool)
        fine_geometry_excluded = np.zeros(labels.shape, bool)
        fine_status = 'no validated true-motion candidate'
        if not identifiable:
            fine_status = 'clean motion is not identifiable'
        elif best is not None:
            index = best['evidence_index']
            if index is None:
                fine_status = 'best true-motion candidate has no measured evidence slot'
            elif not all(hasattr(evidence, key) for key in ('fine_z', 'fine_limit', 'calibrated', 'valid')):
                fine_status = 'fine residual diagnostics are absent'
            else:
                z, valid, calibrated = map(np.asarray, (evidence.fine_z, evidence.valid, evidence.calibrated))
                if (z.shape != (len(matrices), *labels.shape) or valid.shape != z.shape or valid.dtype != bool
                        or calibrated.shape != (len(matrices),) or calibrated.dtype != bool
                        or not np.isfinite(evidence.fine_limit) or evidence.fine_limit <= 0):
                    raise ValueError('fine diagnostics must match the candidate raster and calibration flags')
                if not calibrated[index]:
                    fine_status = 'best true-motion candidate is uncalibrated'
                else:
                    observed = valid[index] & np.isfinite(z[index]) & (z[index] >= 0)
                    correct_geometry = geometry_errors[index] <= 1
                    fine_geometry_excluded = observed & ~correct_geometry
                    fine_observed = observed & correct_geometry
                    fine_disagreement = fine_observed & (z[index] > evidence.fine_limit)
                    fine_status = 'available for posthoc evaluation only'
        scopes = {}
        for scope_name, mask in masks.items():
            count = int(mask.sum())
            assigned = mask & (labels >= 0)
            observed = int((mask & fine_observed).sum())
            disagree = int((mask & fine_disagreement).sum())
            scopes[scope_name] = dict(
                eligible_pixels=count, assigned_pixels=int(assigned.sum()),
                assignment_fraction=float(assigned.sum() / count) if count else None,
                unique_correct_pixels=int((assigned & supported & (assigned_error <= 1)).sum()),
                unique_wrong_pixels=int((assigned & supported & (assigned_error > 1)).sum()),
                unique_unsupported_pixels=int((assigned & ~supported).sum()),
                ambiguous_pixels=int((mask & (labels == AMBIGUOUS)).sum()),
                unexplained_pixels=int((mask & (labels == UNEXPLAINED)).sum()),
                unobserved_pixels=int((mask & (labels == UNOBSERVED)).sum()),
                target_geometry_error=_statistics(assigned_error[assigned]),
                fine_observed_pixels=observed, fine_unobserved_pixels=count - observed,
                fine_geometry_excluded_pixels=int((mask & fine_geometry_excluded).sum()),
                fine_disagreement_pixels=disagree, fine_below_limit_pixels=observed - disagree,
                fine_disagreement_fraction_of_scope=disagree / count if count and observed else None,
                fine_disagreement_fraction_of_observed=disagree / observed if observed else None)
        layers[name] = dict(clean_motion_identifiable=identifiable, drawing_same=bool(truth.drawing_same[name]),
                            best_validated_true_motion=best, fine_status=fine_status, scopes=scopes)
    return dict(layers=layers, geometry_limit_target_pixels=1., candidate_geometry_quantile=.9,
                evaluation_uses_truth_only_after_inference=True, drawing_identity_inferred=False,
                caveats=['All supplied scope pixels remain in denominators, including abstentions.',
                         'Unidentifiable-layer unique labels are unsupported, not correct geometry recovery.',
                         'Fine-below-limit pixels are not evidence that artwork is unchanged.',
                         'Posthoc true-motion selection never chooses or alters inference labels.',
                         'Visible, unchanged, redraw and faint-ink scopes can overlap; do not sum them.'])
