"""Physical integer drawing fit with explicitly calibrated BGR residual weights.

Channel covariance changes the data metric, not the support or the observation
model. Spatial/temporal correlation is not converted into independent samples.
No source filtering, spatial color prior, opacity seeds or grain restoration is
introduced. Clean backgrounds, visibility, registration and identity are inputs.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np

from .drawing_recovery import _shape
from .integer_drawing import _translation, fit_integer_drawing
from .inverse_drawing import CompositeObservation, InverseConfig, _readonly
from .noise_calibration import NoiseCalibration


@dataclass(frozen=True)
class CovarianceIntegerConfig:
    """An explicit positive model-error floor, not measured noise certainty.

    ``noise_floor_sigma`` is in 0..255 code values. It regularizes every covariance
    direction even when calibration reports exactly shared-channel residuals.
    ``stationarity_tolerance`` bounds per-view convex optimality gap before
    float32 storage; it is not a reconstruction-quality tolerance.
    """

    noise_floor_sigma: float = .25
    stationarity_tolerance: float = 1e-8

    def __post_init__(self):
        for value in (self.noise_floor_sigma, self.stationarity_tolerance):
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
                raise ValueError('positive finite covariance floor and stationarity tolerance required')


def _precision(calibration, settings):
    if not isinstance(calibration, NoiseCalibration) or not calibration.reliable:
        raise ValueError('a reliable training-only NoiseCalibration is required')
    covariance = np.asarray(calibration.bgr_covariance, np.float64)
    if (covariance.shape != (3, 3) or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, atol=1e-10, rtol=1e-10)):
        raise ValueError('finite symmetric BGR covariance required')
    eigenvalues, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
    if eigenvalues.min() < -1e-10 * max(1., float(np.abs(eigenvalues).max())):
        raise ValueError('BGR covariance must be positive semidefinite')
    effective = np.maximum(eigenvalues, 0) + settings.noise_floor_sigma ** 2
    inverse = 1 / effective
    inverse *= 3 / inverse.sum()
    precision = (vectors * inverse) @ vectors.T
    return precision, dict(config=asdict(settings), calibration=calibration.summary(),
        empirical_eigenvalues_code_squared=eigenvalues.tolist(),
        regularized_eigenvalues_code_squared=effective.tolist(), precision=precision.tolist(),
        precision_normalization='trace(W)=3; W proportional to inverse(C + noise_floor_sigma^2 I)',
        floor_role='explicit isotropic model-error allowance, not a measured independent-noise component',
        source_filtering=False, spatial_prior=False, grain_restored=False,
        data_support_unchanged=True, independent_sample_count=None)


def _quadratic(vector, matrix):
    return np.einsum('ni,ij,nj->n', vector, matrix, vector)


def _solve_blocks(count, mean_b, mean_d, variance_b, variance_d, covariance,
                  label_weight, opaque_weight, precision):
    """Enumerate 27 physical color faces and minimize each feasible alpha line.

    Each channel is fixed to zero, free, or fixed to alpha. Eliminating free
    colors with the full SPD metric leaves a scalar convex quadratic. Its
    feasible interval includes the coupled color bounds and alpha in [0,1].
    The minimum over these faces covers the original four-variable polytope.
    """
    size = len(count)
    best = np.full(size, np.inf)
    chosen_alpha, chosen_colors = np.zeros(size), np.zeros((size, 3))
    for pattern in product((0, 1, 2), repeat=3):
        free = np.flatnonzero(np.array(pattern) == 1)
        bound = (np.array(pattern) == 2).astype(np.float64)
        offset = bound - mean_b
        intercept, slope = np.zeros((size, 3)), np.broadcast_to(bound, (size, 3)).copy()
        projection = precision.copy()
        if len(free):
            elimination = np.linalg.solve(precision[np.ix_(free, free)], precision[free, :])
            intercept[:, free] = mean_d @ elimination.T
            slope[:, free] = -offset @ elimination.T
            projection -= precision[:, free] @ elimination
            projection = (projection + projection.T) / 2
        low, high, feasible = np.zeros(size), np.ones(size), np.ones(size, bool)
        # Every free color obeys intercept + slope*alpha >= 0 and <= alpha.
        for channel in free:
            for constant, coefficient in ((intercept[:, channel], slope[:, channel]),
                                           (-intercept[:, channel], 1 - slope[:, channel])):
                positive, negative = coefficient > 1e-14, coefficient < -1e-14
                crossing = np.zeros(size)
                np.divide(-constant, coefficient, out=crossing, where=positive | negative)
                low = np.where(positive, np.maximum(low, crossing), low)
                high = np.where(negative, np.minimum(high, crossing), high)
                feasible &= positive | negative | (constant >= -1e-12)
        feasible &= low <= high + 1e-12
        low, high = np.clip(low, 0, 1), np.clip(high, 0, 1)
        curvature = np.maximum(count * _quadratic(offset, projection) + variance_b + label_weight, 0)
        linear = (-count * np.einsum('ni,ij,nj->n', offset, projection, mean_d)
                  + covariance - opaque_weight)
        alpha = np.where(linear < 0, high, low)
        nonzero = curvature > 1e-18
        np.divide(-linear, curvature, out=alpha, where=nonzero)
        alpha = np.minimum(np.maximum(alpha, low), high)
        colors = intercept + slope * alpha[:, None]
        feasible &= np.all((colors >= -1e-10) & (colors <= alpha[:, None] + 1e-10), axis=1)
        colors = np.clip(colors, 0, alpha[:, None])
        residual = colors - alpha[:, None] * mean_b - mean_d
        loss = (count * _quadratic(residual, precision) + alpha ** 2 * variance_b
                + 2 * alpha * covariance + variance_d
                + label_weight * alpha ** 2 - 2 * opaque_weight * alpha + opaque_weight)
        update = feasible & (loss < best)
        best[update], chosen_alpha[update], chosen_colors[update] = loss[update], alpha[update], colors[update]
    if not np.isfinite(best).all():
        raise RuntimeError('physical block enumeration found no finite feasible solution')
    return chosen_alpha, chosen_colors, np.maximum(best, 0)


def fit_covariance_integer_drawing(observations, shape, *, noise_calibration, config=None,
                                    covariance_config=None, outside_known=False):
    """Fit joint P/alpha with calibrated channel covariance and physical bounds.

    The data objective is sum(r.T W r), r=P-alpha*B-(I-B), plus unchanged supplied
    opacity equations. Off-diagonal W couples the colors; channelwise clipping
    of the unconstrained color is NOT its constrained solution. Images stream
    once through weighted sufficient statistics and the original baseline fit.

    Baseline support/count/information and its unweighted rank diagnostic remain
    unchanged, not a GLS conditioning or uncertainty certificate.
    Isotropic W returns the exact baseline arrays and numerical certificate.
    Empirical covariance correctness and physical reconstruction are external
    assumptions even when the convex optimization gap is small.
    """
    try:
        shape = _shape(shape)
    except TypeError as error:
        raise ValueError('positive integer canvas shape required') from error
    config = InverseConfig() if config is None else config
    settings = CovarianceIntegerConfig() if covariance_config is None else covariance_config
    if not isinstance(config, InverseConfig) or not isinstance(settings, CovarianceIntegerConfig):
        raise ValueError('invalid inverse or covariance configuration')
    precision, metric = _precision(noise_calibration, settings)
    size = int(np.prod(shape))
    count = np.zeros(size, np.int64)
    mean_b, mean_d = np.zeros((size, 3)), np.zeros((size, 3))
    variance_b, variance_d, covariance = np.zeros(size), np.zeros(size), np.zeros(size)
    labels, opaque = np.zeros(size), np.zeros(size)

    def accumulated():
        for obs in observations:
            if not isinstance(obs, CompositeObservation):
                raise ValueError('CompositeObservation inputs required')
            dx, dy = _translation(obs.local_to_screen)
            sh, sw = obs.image.shape[:2]
            x0, x1, y0, y1 = max(0, -dx), min(shape[1], sw-dx), max(0, -dy), min(shape[0], sh-dy)
            if x0 < x1 and y0 < y1:
                screen = np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
                visible = obs.unoccluded[screen]
                yy, xx = np.nonzero(visible)
                indices = (yy+y0)*shape[1]+xx+x0
                below = obs.background[screen][visible].astype(np.float64)/255
                delta = obs.image[screen][visible].astype(np.float64)/255-below
                next_count = count[indices]+1
                db, dd = below-mean_b[indices], delta-mean_d[indices]
                next_b, next_d = mean_b[indices]+db/next_count[:, None], mean_d[indices]+dd/next_count[:, None]
                variance_b[indices] += np.einsum('ni,ij,nj->n', db, precision, below-next_b)
                variance_d[indices] += np.einsum('ni,ij,nj->n', dd, precision, delta-next_d)
                covariance[indices] += np.einsum('ni,ij,nj->n', db, precision, delta-next_d)
                count[indices], mean_b[indices], mean_d[indices] = next_count, next_b, next_d
                labels[indices] += obs.known_opaque[screen][visible] | obs.known_transparent[screen][visible]
                opaque[indices] += obs.known_opaque[screen][visible]
            yield obs
            del obs

    baseline = fit_integer_drawing(accumulated(), shape, config=config, outside_known=outside_known)
    report = deepcopy(baseline.report)
    report['covariance_metric'] = metric
    report['data_only_solver'] = deepcopy(baseline.report['solver'])
    report['limitations'] += [
        'Channel covariance is conditional on background-null calibration and may not describe every material.',
        'The positive covariance floor is a declared model allowance, not evidence of exact chroma measurements.',
        'Spatial and temporal correlations are not whitened and no independent-sample confidence is claimed.',
        'Support, information ratios and block spectrum retain the original unweighted diagnostics, not GLS conditioning.',
        'Constant or nearly grey background changes can remain alpha/color ambiguous despite channel weighting.']
    if np.allclose(precision, np.eye(3), atol=1e-12, rtol=0):
        report['covariance_metric']['active'] = False
        report['covariance_metric']['reason'] = 'isotropic residual metric: original arrays and certificate reused exactly'
        return replace(baseline, report=report)
    variance_b, variance_d = np.maximum(variance_b, 0), np.maximum(variance_d, 0)
    label_weight, opaque_weight = config.opacity_weight**2*labels, config.opacity_weight**2*opaque
    alpha, colors, loss = _solve_blocks(count, mean_b, mean_d, variance_b, variance_d, covariance,
                                        label_weight, opaque_weight, precision)
    # For a feasible convex solution, the gradient gap to the best of the nine
    # polytope vertices is an independent upper bound on suboptimality.
    residual = colors-alpha[:, None]*mean_b-mean_d
    color_gradient = count[:, None]*(residual @ precision)
    alpha_gradient = (-np.sum(color_gradient*mean_b, axis=1) + alpha*variance_b
                       + covariance + label_weight*alpha-opaque_weight)
    vertex_min = np.minimum(0, alpha_gradient+np.minimum(color_gradient, 0).sum(axis=1))
    gap = np.maximum(np.sum(color_gradient*colors, axis=1)+alpha_gradient*alpha-vertex_min, 0)
    normalized_gap = gap/np.maximum(count+label_weight, 1)
    maximum_gap = float(normalized_gap.max())
    report['covariance_metric']['active'] = True
    report['solver'] = dict(method='27 color-face enumerations; SPD color elimination and feasible scalar alpha quadratics',
        converged=maximum_gap <= settings.stationarity_tolerance, iterations=27,
        stationarity_method='Frank-Wolfe convex optimality gap / max(view count + label weight, 1)',
        stationarity_maximum=maximum_gap, stationarity_tolerance=settings.stationarity_tolerance,
        global_optimality_gap_bound=float(gap.sum()), certificate_objective='half weighted equation squared error',
        certificate_before_float32_storage=True,
        equation_squared_error=float(loss.sum()), equation_rms=float(np.sqrt(loss.sum()/report['equations'])),
        equation_maximum=None, equation_units='normalized 0..1 BGR residuals with trace-three SPD metric plus opacity equations',
        retained_source_images=0, final_spatial_regularization=0.,
        unused_config_fields=['iterations', 'cg_iterations', 'rho', 'tolerance'])
    return replace(baseline, premultiplied=_readonly((255*colors).reshape(*shape, 3), np.float32),
                   alpha=_readonly(alpha.reshape(shape), np.float32), report=report)
