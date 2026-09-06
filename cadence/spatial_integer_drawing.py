"""Experimental alpha-only Huber-TV prior over exact integer drawing equations.

The spatial prior is an explicit assumption, not new measured information.
It neither smooths source pixels nor increases data-only support or rank. It can
erase thin or partially transparent artwork even at its converged optimum.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import math

import numpy as np
import scipy
from scipy.optimize import minimize

from .drawing_recovery import _shape
from .integer_drawing import _derivative, _translation, fit_integer_drawing
from .inverse_drawing import CompositeObservation, InverseConfig, _readonly
from .noise_calibration import NoiseCalibration


@dataclass(frozen=True)
class SpatialIntegerConfig:
    prior_factor: float = .25
    huber_delta: float = 1 / 255
    maximum_iterations: int = 250
    gradient_tolerance: float = 1e-7

    def __post_init__(self):
        if (not np.isfinite(self.prior_factor) or self.prior_factor < 0
                or not np.isfinite(self.huber_delta) or self.huber_delta <= 0
                or not np.isfinite(self.gradient_tolerance) or self.gradient_tolerance <= 0
                or not isinstance(self.maximum_iterations, int)
                or isinstance(self.maximum_iterations, bool) or self.maximum_iterations < 1):
            raise ValueError('invalid spatial prior or optimization settings')


def _huber_tv(alpha, observed, shape, delta):
    field, valid = alpha.reshape(shape), observed.reshape(shape)
    gradient = np.zeros(shape, np.float64)
    value, edges = 0., 0
    for axis in (0, 1):
        first = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        second = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        eligible = valid[first] & valid[second]
        difference = field[second] - field[first]
        absolute = np.abs(difference)
        value += float(np.where(absolute <= delta, difference ** 2 / (2 * delta),
                                absolute - delta / 2)[eligible].sum())
        derivative = np.clip(difference / delta, -1, 1) * eligible
        gradient[first] -= derivative
        gradient[second] += derivative
        edges += int(eligible.sum())
    return value, gradient.ravel(), edges


def fit_spatial_integer_drawing(observations, shape, *, config=None, spatial_config=None,
                                noise_calibration=None, outside_known=False):
    """Fit physical P/alpha with a training-calibrated alpha-only spatial prior.

    ``config`` is the existing InverseConfig for the unchanged independent fit.
    ``noise_calibration`` may be a reliable NoiseCalibration computed from a
    separate training-only pass. Its pooled variance sets prior strength; the
    unweighted BGR data objective is unchanged, not whitened using a possibly
    singular shared-channel covariance. Absent a reliable calibration, a robust
    fitted-residual nuisance proxy is used and explicitly labeled as such.

    The convex objective is half the original normalized equation SSE plus
    lambda times four-neighbor Huber-TV(alpha), lambda=prior_factor times median
    observed view count times calibrated normalized variance. The channels are
    analytically minimized independently at every alpha under 0<=P<=alpha.
    Only edges between two observed texels exist; missing texels stay zero and
    unsupported. No truth, holdout, foreground seed or support proposal is read.
    """
    try:
        shape = _shape(shape)
    except TypeError as error:
        raise ValueError('shape must be positive integer (height, width)') from error
    config = InverseConfig() if config is None else config
    spatial_config = SpatialIntegerConfig() if spatial_config is None else spatial_config
    if (not isinstance(config, InverseConfig) or not isinstance(spatial_config, SpatialIntegerConfig)
            or (noise_calibration is not None and not isinstance(noise_calibration, NoiseCalibration))):
        raise ValueError('invalid fitter configuration or noise calibration')
    size = int(np.prod(shape))
    count = np.zeros(size, np.int64)
    mean_b, mean_d = np.zeros((size, 3)), np.zeros((size, 3))
    variance_b, variance_d, covariance = np.zeros(size), np.zeros(size), np.zeros(size)
    labels, opaque = np.zeros(size), np.zeros(size)

    def accumulated():
        for obs in observations:
            if not isinstance(obs, CompositeObservation):
                raise ValueError('observations must be CompositeObservation instances')
            dx, dy = _translation(obs.local_to_screen)
            sh, sw = obs.image.shape[:2]
            x0, x1 = max(0, -dx), min(shape[1], sw - dx)
            y0, y1 = max(0, -dy), min(shape[0], sh - dy)
            if x0 < x1 and y0 < y1:
                screen = (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx))
                eligible = obs.unoccluded[screen]
                yy, xx = np.nonzero(eligible)
                indices = (yy + y0) * shape[1] + xx + x0
                below = obs.background[screen][eligible].astype(np.float64) / 255
                delta = obs.image[screen][eligible].astype(np.float64) / 255 - below
                next_count = count[indices] + 1
                db, dd = below - mean_b[indices], delta - mean_d[indices]
                next_b = mean_b[indices] + db / next_count[:, None]
                next_d = mean_d[indices] + dd / next_count[:, None]
                variance_b[indices] += np.sum(db * (below - next_b), axis=1)
                variance_d[indices] += np.sum(dd * (delta - next_d), axis=1)
                covariance[indices] += np.sum(db * (delta - next_d), axis=1)
                count[indices], mean_b[indices], mean_d[indices] = next_count, next_b, next_d
                labels[indices] += obs.known_opaque[screen][eligible] | obs.known_transparent[screen][eligible]
                opaque[indices] += obs.known_opaque[screen][eligible]
            yield obs
            del obs

    baseline = fit_integer_drawing(accumulated(), shape, config=config, outside_known=outside_known)
    variance_b, variance_d = np.maximum(variance_b, 0), np.maximum(variance_d, 0)
    label_weight, opaque_weight = config.opacity_weight ** 2 * labels, config.opacity_weight ** 2 * opaque
    information = variance_b + label_weight
    observed = count > 0

    def data_terms(alpha):
        colors = np.clip(mean_d + mean_b * alpha[:, None], 0, alpha[:, None])
        error = colors - mean_b * alpha[:, None] - mean_d
        rgb = (count * np.sum(error ** 2, axis=1) + alpha ** 2 * variance_b
               + 2 * alpha * covariance + variance_d)
        label = label_weight * alpha ** 2 - 2 * opaque_weight * alpha + opaque_weight
        return colors, np.maximum(rgb, 0), label

    initial = baseline.alpha.ravel().astype(np.float64)
    _, initial_rgb, _ = data_terms(initial)
    calibration = noise_calibration.summary() if noise_calibration is not None else None
    if noise_calibration is not None and noise_calibration.reliable:
        sigma = float(noise_calibration.pooled_sigma) / 255
        noise_source = 'supplied reliable training-only background-null calibration'
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError('reliable calibration must have finite nonnegative pooled_sigma')
    else:
        candidates = count >= 3
        sigma = (math.sqrt(float(np.median(initial_rgb[candidates] / (3 * count[candidates] - 4))))
                 if candidates.any() else 0.)
        noise_source = ('fitted-residual nuisance proxy; not pure grain or independent-sample uncertainty'
                        if candidates.any() else 'uncalibrated: fewer than three views; spatial prior disabled')
    strength = spatial_config.prior_factor * float(np.median(count[observed])) * sigma ** 2
    prior = dict(
        explicit_prior=True, type='four-neighbor anisotropic alpha-only Huber-TV',
        config=asdict(spatial_config), strength=strength, noise_source=noise_source,
        nuisance_sigma_code_values=sigma * 255, noise_calibration=calibration,
        strength_rule='prior_factor * median(observed view counts) * (nuisance_sigma / 255)^2',
        covariance_role='pooled scale only; unchanged unweighted BGR LS, no independent-channel assumption',
        data_support_unchanged=True, never_observed_excluded=True, alpha_seeds=False,
        color_spatial_regularization=0., source_pixel_filtering=False,
        limitations=['A spatial prior can erode thin or partially transparent artwork at its exact optimum.',
                     'Data-only support and numerical rank are not improved by prior-imputed structure.',
                     'Training calibration assumes selected null tiles are genuinely background-only.',
                     'Covariance scale is descriptive; correlated samples do not become independent.',
                     'Held-out reconstruction, background novelty and thin-detail evaluation are external.'])
    if strength == 0:
        # Preserve the solve certificate before float32 output quantization.
        # Re-eliminating colors or testing its rounded alpha is a different fit.
        report = deepcopy(baseline.report)
        report['data_only_solver'] = deepcopy(report['solver'])
        tv, _, edges = _huber_tv(initial, observed, shape, spatial_config.huber_delta)
        original_objective = .5 * report['solver']['equation_squared_error']
        report['spatial_prior'] = dict(prior, active=False, edges=edges, final_tv=tv,
            initial_objective=original_objective, final_objective=original_objective,
            disabled_reason='zero prior strength: original baseline arrays and solver certificate unchanged',
            objective_provenance='original data-only solver sufficient-statistics objective before output quantization')
        report['limitations'] += prior['limitations']
        return replace(baseline, report=report)

    def objective(alpha):
        _, rgb, label = data_terms(alpha)
        tv, tv_gradient, _ = _huber_tv(alpha, observed, shape, spatial_config.huber_delta)
        gradient = _derivative(alpha, mean_b, mean_d, count, information, covariance, opaque_weight)
        return .5 * float((rgb + label).sum()) + strength * tv, gradient + strength * tv_gradient

    initial_objective, _ = objective(initial)
    result = minimize(objective, initial, method='L-BFGS-B', jac=True,
                      bounds=list(zip(np.zeros(size), observed.astype(np.float64))),
                      options=dict(maxiter=spatial_config.maximum_iterations, maxfun=10000,
                                   ftol=0., gtol=spatial_config.gradient_tolerance, maxls=30))
    alpha, iterations, scipy_success, message = result.x, int(result.nit), bool(result.success), str(result.message)
    final_objective, gradient = objective(alpha)
    projected = alpha - np.clip(alpha - gradient, 0, observed.astype(np.float64))
    stationarity = float(np.abs(projected).max())
    colors, rgb, label = data_terms(alpha)
    sse = float((rgb + label).sum())
    tv, _, edge_count = _huber_tv(alpha, observed, shape, spatial_config.huber_delta)
    report = deepcopy(baseline.report)
    report['data_only_solver'] = report['solver']
    report['solver'] = dict(
        method='scipy L-BFGS-B; exact physical color elimination; alpha-only Huber-TV',
        converged=bool(scipy_success and stationarity <= spatial_config.gradient_tolerance),
        scipy_success=scipy_success, message=message, iterations=iterations,
        stationarity_maximum=stationarity, stationarity_rms=float(np.sqrt(np.mean(projected ** 2))),
        stationarity_tolerance=spatial_config.gradient_tolerance,
        equation_squared_error=sse, equation_rms=math.sqrt(sse / report['equations']),
        equation_maximum=None, equation_units=report['data_only_solver']['equation_units'],
        final_spatial_regularization=strength, retained_source_images=0,
        objective_initial=initial_objective, objective_final=final_objective,
        scipy_version=scipy.__version__,
        provenance='https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html')
    report['spatial_prior'] = dict(prior, active=True, edges=edge_count, final_tv=tv,
                                  initial_objective=initial_objective, final_objective=final_objective)
    report['limitations'] += report['spatial_prior']['limitations']
    return replace(baseline, premultiplied=_readonly((255 * colors).reshape(*shape, 3), np.float32),
                   alpha=_readonly(alpha.reshape(shape), np.float32), report=report)
