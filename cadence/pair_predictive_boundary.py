"""Bidirectional source-pair prediction control, not a safe-detail certificate.

Only existing positive Potts bonds between two null-admissible nodes may be
strengthened, never beyond their unchanged original maximum. Endpoint domains
and unaries are not altered. A supplied paired-loss margin is a caller contract,
not a confidence bound inferred from temporally correlated observations.
"""
from dataclasses import asdict, dataclass
import hashlib
from numbers import Real

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from .inverse_drawing import _readonly


@dataclass(frozen=True)
class PairPredictiveConfig:
    minimum_fold_views: int = 3
    maximum_pairs: int = 256
    stationarity_tolerance: float = 1e-8

    def __post_init__(self):
        for name in ('minimum_fold_views', 'maximum_pairs'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError('positive integer coverage and work limits required')
            object.__setattr__(self, name, int(value))
        value = self.stationarity_tolerance
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
            raise ValueError('positive finite solver tolerance required')
        object.__setattr__(self, 'stationarity_tolerance', float(value))


@dataclass(frozen=True)
class PairBoundaryResult:
    weights: np.ndarray
    diagnostics: dict
    report: dict


def _fit_shared(background, difference, precision):
    b = background[:, 0]-background[:, 1]
    d = difference[:, 0]-difference[:, 1]
    curvature = float(np.einsum('ni,ij,nj->', b, precision, b))
    alpha = np.clip(-float(np.einsum('ni,ij,nj->', b, precision, d))/curvature, 0, 1) if curvature > 0 else 0.
    return float(alpha)


def _separate_design(background):
    b = background/255
    design = np.zeros((len(b), 3, 5))
    design[:, :, :3] = np.eye(3)
    design[:, :, 3], design[:, :, 4] = -b[:, 0], b[:, 1]
    return design


def _prediction_identifiable(training, validation):
    """Conservative linear-design check, without reading held-out residuals."""
    shared = lambda value: ((value[:, 0]-value[:, 1])/255).reshape(-1, 1)
    designs = [(shared(training), shared(validation)),
        (_separate_design(training).reshape(-1, 5), _separate_design(validation).reshape(-1, 5))]
    leakage, tolerance = [], []
    for fit, query in designs:
        _, singular, vh = np.linalg.svd(fit, full_matrices=True)
        rank_threshold = 64*np.finfo(float).eps*max(fit.shape)*max(float(singular.max(initial=0)), 1.)
        nullspace = vh[np.count_nonzero(singular > rank_threshold):].T
        leakage.append(float(np.max(np.abs(query@nullspace), initial=0)))
        tolerance.append(64*np.finfo(float).eps*max(*fit.shape, *query.shape)
            *max(float(np.linalg.norm(query, 2)), 1.))
    return np.asarray(leakage), np.asarray(tolerance)


def _fit_separate(background, difference, precision, initial_alpha, tolerance):
    count = len(background)
    d = (difference[:, 0]-difference[:, 1])/255
    design = _separate_design(background)
    hessian = np.einsum('nci,cd,ndj->ij', design, precision, design)
    linear = -np.einsum('nci,cd,nd->i', design, precision, d)
    def objective(z):
        residual = np.einsum('nci,i->nc', design, z)-d
        return float(np.einsum('ni,ij,nj->', residual, precision, residual))
    # Difference color has exactly the feasible bounds -alpha_j <= deltaP <= alpha_i.
    constraint = np.zeros((6, 5))
    constraint[:3, :3], constraint[:3, 3] = np.eye(3), -1
    constraint[3:, :3], constraint[3:, 4] = -np.eye(3), -1
    solution = minimize(objective, [0., 0., 0., initial_alpha, initial_alpha],
        jac=lambda z: 2*(hessian@z+linear), method='SLSQP',
        bounds=[(-1, 1)]*3+[(0, 1)]*2, constraints=LinearConstraint(constraint, -np.inf, 0),
        options=dict(ftol=1e-14, maxiter=200))
    z = np.asarray(solution.x, float).copy()
    z[3:] = np.clip(z[3:], 0, 1)
    z[:3] = np.clip(z[:3], -z[4], z[3])
    gradient = 2*(hessian@z+linear)
    minimum_vertex = min(0., gradient[3]+np.minimum(gradient[:3], 0).sum())
    minimum_vertex += min(0., gradient[4]-np.maximum(gradient[:3], 0).sum())
    gap = max(0., float(gradient@z-minimum_vertex))/max(1, count)
    return z, gap, bool(np.isfinite(gap) and gap <= tolerance)


def _losses(background, difference, precision, shared, separate):
    actual = difference[:, 0]-difference[:, 1]
    common = -shared*(background[:, 0]-background[:, 1])
    split = 255*separate[:3]-separate[3]*background[:, 0]+separate[4]*background[:, 1]
    return tuple(float(np.einsum('ni,ij,nj->', predicted-actual, precision, predicted-actual))
                 for predicted in (common, split))


def _hash(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(repr((value.shape, value.dtype.str)).encode('ascii')+value.tobytes()).hexdigest()


def validate_pair_boundaries(background, difference, observed, folds, admissible, weights,
                             maximum_weights, precision, *, loss_margin=None, config=None):
    """Validate supplied registered T x pair x endpoint x BGR source samples.

`folds` is a caller-fixed binary temporal partition. Both pixels of each pair
are held out together. `loss_margin[pair, validation_fold]` must be supplied in
full W-weighted code-SSE units; absent margins leave all bonds unchanged. Zero
is an explicit deterministic test, not a noise-calibrated statistical decision.
Upstream nuisance means can have been learned from all times: this holds out the
pair fit only, not the complete conditioning pipeline or correlated noise.
"""
    settings = PairPredictiveConfig() if config is None else config
    if not isinstance(settings, PairPredictiveConfig):
        raise ValueError('PairPredictiveConfig required')
    b, d, seen, fold, allowed = map(np.asarray, (background, difference, observed, folds, admissible))
    old, maximum, w = map(np.asarray, (weights, maximum_weights, precision))
    if (b.ndim != 4 or b.shape[-2:] != (2, 3) or d.shape != b.shape
            or seen.shape != b.shape[:-1] or seen.dtype != bool
            or fold.shape != b.shape[:1] or fold.dtype.kind not in 'iu' or not np.isin(fold, [0, 1]).all()
            or allowed.shape != (b.shape[1], 2, 2) or allowed.dtype != bool
            or b.shape[1] > settings.maximum_pairs or old.shape != b.shape[1:2] or maximum.shape != old.shape
            or w.shape != (3, 3) or any(value.dtype.kind not in 'iuf' for value in (b, d, old, maximum, w))
            or not np.isfinite(b[seen]).all() or not np.isfinite(d[seen]).all()
            or not all(np.isfinite(value).all() for value in (old, maximum, w))
            or (old < 0).any() or (maximum < old).any() or not np.allclose(w, w.T, atol=1e-12, rtol=1e-12)
            or np.linalg.eigvalsh(w/2+w.T/2).min() <= 0):
        raise ValueError('finite compatible pair arrays, fixed folds, unchanged domains and bounded weights required')
    original_precision = w
    # The antisymmetric part contributes zero to every quadratic loss. Its
    # removal makes gradients exact without changing the supplied metric.
    w = w/2+w.T/2
    n = b.shape[1]
    margin = np.full((n, 2), np.nan) if loss_margin is None else np.asarray(loss_margin)
    if loss_margin is not None and (margin.shape != (n, 2) or margin.dtype.kind not in 'iuf'
            or not np.isfinite(margin).all() or (margin < 0).any()):
        raise ValueError('explicit finite nonnegative per-fold paired-loss margins required')
    margin = margin.astype(float)
    new = old.astype(float).copy()
    common, split, gaps = (np.full((n, 2), np.nan) for _ in range(3))
    leakage, leakage_tolerance = (np.full((n, 2, 2), np.nan) for _ in range(2))
    joint_observed = seen.all(axis=2)
    counts = np.stack([np.sum(joint_observed & (fold[:, None] == side), axis=0)
        for side in (0, 1)], axis=1).astype(np.int64)
    codes = dict(ineligible_domain=0, no_existing_bond=1, missing_margin=2,
        insufficient_fold_coverage=3, unresolved_separate_fit=4, not_bidirectionally_better=5,
        strengthened=6, already_at_maximum=7, unidentifiable_heldout_prediction=8)
    reasons = np.zeros(n, np.uint8)
    for i in range(n):
        if not allowed[i, :, 0].all():
            continue
        if old[i] == 0:
            reasons[i] = codes['no_existing_bond']; continue
        if loss_margin is None:
            reasons[i] = codes['missing_margin']; continue
        joint = joint_observed[:, i]
        partitions = [np.flatnonzero(joint & (fold == side)) for side in (0, 1)]
        if min(counts[i]) < settings.minimum_fold_views:
            reasons[i] = codes['insufficient_fold_coverage']; continue
        converged = True
        identifiable = True
        for held in (0, 1):
            training, validation = partitions[1-held], partitions[held]
            leakage[i, held], leakage_tolerance[i, held] = _prediction_identifiable(
                b[training, i].astype(float), b[validation, i].astype(float))
            identifiable &= np.all(leakage[i, held] <= leakage_tolerance[i, held])
            shared = _fit_shared(b[training, i].astype(float), d[training, i].astype(float), w)
            separate, gap, valid = _fit_separate(b[training, i].astype(float), d[training, i].astype(float),
                                               w, shared, settings.stationarity_tolerance)
            gaps[i, held] = gap
            converged &= valid
            common[i, held], split[i, held] = _losses(b[validation, i].astype(float), d[validation, i].astype(float),
                                                    w, shared, separate)
        if not identifiable:
            reasons[i] = codes['unidentifiable_heldout_prediction']; continue
        if not converged:
            reasons[i] = codes['unresolved_separate_fit']; continue
        arithmetic = 256*np.finfo(float).eps*np.maximum(1, np.maximum(common[i], split[i]))
        if not np.all(split[i]-common[i] > margin[i]+arithmetic):
            reasons[i] = codes['not_bidirectionally_better']; continue
        new[i] = maximum[i]
        reasons[i] = codes['strengthened'] if new[i] > old[i] else codes['already_at_maximum']
    if np.any(new < old) or np.any(new > maximum):
        raise RuntimeError('pair control exceeded frozen boundary-weight range')
    fingerprints = {name: _hash(value) for name, value in dict(background=b, difference=d,
        observed=seen, folds=fold, admissible=allowed, weights=old, maximum_weights=maximum,
        precision=original_precision, loss_margin=margin).items()}
    report = dict(config=asdict(settings), input_sha256=fingerprints, pair_count=n, reason_codes=codes,
        reason_counts={name: int(np.count_nonzero(reasons == code)) for name, code in codes.items()},
        models={'shared_material': 'deltaD = -alpha * deltaB, shared P and alpha',
                'separate_material': 'deltaD = deltaP - alpha_i * B_i + alpha_j * B_j'},
        precision_antisymmetric_maximum=float(np.abs(original_precision-original_precision.T).max()),
        precision_symmetric_part_used=True,
        endpoint_domains_changed=False, endpoint_unaries_changed=False, maximum_weights_changed=False,
        statistical_confidence_claimed=False, source_null_margin_calibrated_here=False,
        upstream_conditioner_cross_fitted=False, independent_observations_assumed=False,
        native_promoted=False, limitations=[
            'Only existing positive bonds between two already-null-admissible nodes are candidates.',
            'This cannot rescue pixels whose transparent endpoint is forbidden or both endpoints are inactive.',
            'A caller-supplied margin is not validated here against noise or material alternatives.',
            'Held-out predictions must annihilate both training-design nullspaces; constraint-identified cases can conservatively abstain.',
            'Upstream nuisance means may use all-source null donors; only the pair artwork fit is held out.',
            'Fold separation does not imply temporally or spatially independent residuals.',
            'Stable correlated noise can predict like real artwork; weak real detail plus noise can predict like a null pair.',
            'Source-identical artwork/noise explanations cannot be distinguished; this is not a no-erasure guarantee.'])
    diagnostics = dict(reason=reasons, joint_fold_views=counts, shared_heldout_sse=common,
        separate_heldout_sse=split, paired_loss_advantage=split-common,
        separate_normalized_vertex_gap=gaps, supplied_loss_margin=margin,
        training_null_prediction_leakage=leakage, training_null_prediction_tolerance=leakage_tolerance,
        strengthened=new > old)
    return PairBoundaryResult(_readonly(new), {key: _readonly(value) for key, value in diagnostics.items()}, report)
