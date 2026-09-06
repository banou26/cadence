"""Optimizer-only variant of the frozen physical-LS plus alpha Huber-TV model.

Static diagonal variable scaling changes neither the data equations nor the
spatial prior. Data support/rank and original-coordinate convergence remain
independent diagnostics. All model inputs must come from training observations.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import math

import numpy as np
import scipy
from scipy.optimize import Bounds, minimize

from .drawing_recovery import _shape
from .integer_drawing import _derivative, _translation, fit_integer_drawing
from .inverse_drawing import CompositeObservation, InverseConfig, _readonly
from .noise_calibration import NoiseCalibration
from .spatial_integer_drawing import SpatialIntegerConfig, _huber_tv, fit_spatial_integer_drawing


@dataclass(frozen=True)
class PreconditionedSolverConfig:
    maximum_iterations: int = 3000
    gradient_tolerance: float = 1e-7

    def __post_init__(self):
        if (not isinstance(self.maximum_iterations, int) or isinstance(self.maximum_iterations, bool)
                or self.maximum_iterations < 1 or not np.isfinite(self.gradient_tolerance)
                or self.gradient_tolerance <= 0):
            raise ValueError('invalid preconditioned optimization settings')


def _scaled_solve(objective, initial, upper, diagonal, settings):
    """Static diagonal scaling; convergence is always checked in alpha units."""
    scale = np.sqrt(np.maximum(diagonal, 1e-12))
    scale[upper == 0] = 1.
    # Both a free gradient and a bound-limited projected step must meet the
    # original-coordinate tolerance, not merely a convenient scaled tolerance.
    scaled_tolerance = settings.gradient_tolerance * min(float(scale.min()), 1 / float(scale.max()))

    def scaled_objective(value):
        loss, gradient = objective(value / scale)
        return loss, gradient / scale

    result = minimize(scaled_objective, initial * scale, jac=True, method='L-BFGS-B',
        bounds=Bounds(np.zeros(len(initial)), upper * scale),
        options=dict(maxiter=settings.maximum_iterations, maxfun=60000, ftol=0.,
                     gtol=scaled_tolerance, maxls=40))
    alpha = np.clip(result.x / scale, 0, upper)
    value, gradient = objective(alpha)
    projected = alpha - np.clip(alpha - gradient, 0, upper)
    stationarity = float(np.abs(projected).max())
    return alpha, dict(converged=bool(result.success and stationarity <= settings.gradient_tolerance),
        scipy_success=bool(result.success), message=str(result.message), iterations=int(result.nit),
        function_evaluations=int(result.nfev), objective_final=float(value),
        stationarity_maximum=stationarity, stationarity_rms=float(np.sqrt(np.mean(projected ** 2))),
        stationarity_tolerance=settings.gradient_tolerance, scaled_gradient_tolerance=scaled_tolerance,
        scale_minimum=float(scale.min()), scale_maximum=float(scale.max()))


def fit_preconditioned_integer_drawing(observations, shape, *, config=None, spatial_config=None,
                                      noise_calibration=None, outside_known=False, solver_config=None):
    """Fit the unchanged Huber-TV objective with scaled variables and more steps.

    The API uses the same supplied inputs and training-only calibration as
    fit_spatial_integer_drawing. SpatialIntegerConfig retains its prior settings;
    its optimization limits are superseded by PreconditionedSolverConfig. The
    original-coordinate stationarity target defaults to the same 1e-7. A zero
    strength delegates to the frozen exact baseline-preserving bypass.
    """
    try:
        shape = _shape(shape)
    except TypeError as error:
        raise ValueError('shape must be positive integer (height, width)') from error
    config = InverseConfig() if config is None else config
    spatial_config = SpatialIntegerConfig() if spatial_config is None else spatial_config
    settings = PreconditionedSolverConfig() if solver_config is None else solver_config
    if (not isinstance(config, InverseConfig) or not isinstance(spatial_config, SpatialIntegerConfig)
            or not isinstance(settings, PreconditionedSolverConfig)
            or (noise_calibration is not None and not isinstance(noise_calibration, NoiseCalibration))):
        raise ValueError('invalid fitter configuration or calibration')
    if (spatial_config.prior_factor == 0 or (noise_calibration is not None
            and noise_calibration.reliable and noise_calibration.pooled_sigma == 0)):
        return fit_spatial_integer_drawing(observations, shape, config=config, spatial_config=spatial_config,
                                           noise_calibration=noise_calibration, outside_known=outside_known)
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
    information, observed = variance_b + label_weight, count > 0

    def data_terms(alpha):
        colors = np.clip(mean_d + mean_b * alpha[:, None], 0, alpha[:, None])
        error = colors - mean_b * alpha[:, None] - mean_d
        rgb = np.maximum(count * np.sum(error ** 2, axis=1) + alpha ** 2 * variance_b
                         + 2 * alpha * covariance + variance_d, 0)
        label = label_weight * alpha ** 2 - 2 * opaque_weight * alpha + opaque_weight
        return colors, rgb, label

    initial = baseline.alpha.ravel().astype(np.float64)
    if noise_calibration is not None and noise_calibration.reliable:
        sigma = float(noise_calibration.pooled_sigma) / 255
        noise_source = 'supplied reliable training-only background-null calibration'
        if not np.isfinite(sigma) or sigma < 0:
            raise ValueError('reliable calibration must have finite nonnegative pooled_sigma')
    else:
        _, initial_rgb, _ = data_terms(initial)
        candidates = count >= 3
        sigma = (math.sqrt(float(np.median(initial_rgb[candidates] / (3 * count[candidates] - 4))))
                 if candidates.any() else 0.)
        noise_source = ('fitted-residual nuisance proxy; not pure grain or independent-sample uncertainty'
                        if candidates.any() else 'uncalibrated: fewer than three views; spatial prior disabled')
    strength = spatial_config.prior_factor * float(np.median(count[observed])) * sigma ** 2

    def objective(alpha):
        _, rgb, label = data_terms(alpha)
        tv, tv_gradient, _ = _huber_tv(alpha, observed, shape, spatial_config.huber_delta)
        gradient = _derivative(alpha, mean_b, mean_d, count, information, covariance, opaque_weight)
        return .5 * float((rgb + label).sum()) + strength * tv, gradient + strength * tv_gradient

    report = deepcopy(baseline.report)
    report['data_only_solver'] = deepcopy(report['solver'])
    if strength == 0:
        report['spatial_prior'] = dict(active=False, strength=0., noise_source=noise_source,
            disabled_reason='zero prior strength: original baseline arrays and solver certificate unchanged')
        return replace(baseline, report=report)
    lower, upper = -mean_b * initial[:, None], (1 - mean_b) * initial[:, None]
    slope = np.where(mean_d < lower, -mean_b, np.where(mean_d > upper, 1 - mean_b, 0))
    diagonal = information + count * np.sum(slope ** 2, axis=1)
    valid, degree = observed.reshape(shape), np.zeros(shape)
    horizontal, vertical = valid[:, :-1] & valid[:, 1:], valid[:-1] & valid[1:]
    degree[:, :-1] += horizontal
    degree[:, 1:] += horizontal
    degree[:-1] += vertical
    degree[1:] += vertical
    diagonal += strength / spatial_config.huber_delta * degree.ravel()
    initial_objective, _ = objective(initial)
    alpha, solver = _scaled_solve(objective, initial, observed.astype(np.float64), diagonal, settings)
    colors, rgb, label = data_terms(alpha)
    sse = float((rgb + label).sum())
    tv, _, edges = _huber_tv(alpha, observed, shape, spatial_config.huber_delta)
    report['solver'] = dict(solver,
        method='diagonally scaled scipy L-BFGS-B; unchanged physical-LS plus alpha Huber-TV',
        equation_squared_error=sse, equation_rms=math.sqrt(sse / report['equations']),
        equation_maximum=None, equation_units=baseline.report['solver']['equation_units'],
        final_spatial_regularization=strength, retained_source_images=0, objective_initial=initial_objective,
        config=asdict(settings), superseded_spatial_config_fields=['maximum_iterations', 'gradient_tolerance'],
        diagonal_rule='initial physical-profile curvature plus maximum Huber edge diagonal; floor1e-12',
        diagonal_is_objective_regularization=False, scipy_version=scipy.__version__,
        provenance='https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html')
    report['spatial_prior'] = dict(active=True, explicit_prior=True,
        type='four-neighbor anisotropic alpha-only Huber-TV', config=asdict(spatial_config), strength=strength,
        noise_source=noise_source, nuisance_sigma_code_values=sigma * 255,
        noise_calibration=noise_calibration.summary() if noise_calibration is not None else None,
        strength_rule='prior_factor * median(observed view counts) * (nuisance_sigma / 255)^2',
        covariance_role='pooled scale only; unchanged unweighted BGR LS, no independent-channel assumption',
        edges=edges, final_tv=tv, initial_objective=initial_objective, final_objective=solver['objective_final'],
        data_support_unchanged=True, never_observed_excluded=True, alpha_seeds=False,
        color_spatial_regularization=0., source_pixel_filtering=False,
        limitations=['Convergence does not validate the spatial prior; thin or partial-alpha art may be eroded.',
                     'Prior-derived structure does not increase data support or numerical rank.',
                     'Correlated training grain is not an independent-observation posterior.',
                     'Held-out quality and original-grain restoration remain external.'])
    report['limitations'] += report['spatial_prior']['limitations']
    return replace(baseline, premultiplied=_readonly((255 * colors).reshape(*shape, 3), np.float32),
                   alpha=_readonly(alpha.reshape(shape), np.float32), report=report)
