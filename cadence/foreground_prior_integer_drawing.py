"""Experimental spatial foreground-color prior, with opacity profiled exactly.

Unlike an alpha smoothness prior, this penalizes background texture leaking into
unpremultiplied paint. It is a nonconvex model assumption, not new observations.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace

import numpy as np
import scipy
from scipy.optimize import minimize

from .color_line_integer_drawing import _Statistics
from .drawing_recovery import _shape
from .integer_drawing import fit_integer_drawing
from .inverse_drawing import CompositeObservation, InverseConfig, _readonly


@dataclass(frozen=True)
class ForegroundPriorConfig:
    """Fixed small-canvas controls; no settings are selected from evaluation."""

    prior_factor: float = .25
    strength_override: float | None = None
    huber_sigma_factor: float = 1.
    minimum_huber_delta: float = 1e-5
    minimum_noise_sigma: float = 1e-6
    maximum_iterations: int = 5000
    gradient_tolerance: float = 1e-7
    maximum_pixels: int = 16384

    def __post_init__(self):
        for name in ('maximum_iterations', 'maximum_pixels'):
            value = getattr(self, name)
            if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
                    or value < 1):
                raise ValueError('positive integer iteration and pixel limits required')
            object.__setattr__(self, name, int(value))
        for name in ('prior_factor', 'strength_override', 'huber_sigma_factor',
                     'minimum_huber_delta', 'minimum_noise_sigma', 'gradient_tolerance'):
            value = getattr(self, name)
            if value is None and name == 'strength_override':
                continue
            positive = name in ('huber_sigma_factor', 'minimum_huber_delta', 'gradient_tolerance')
            if (not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_)) or not np.isfinite(value)
                    or value < 0 or (positive and value == 0)):
                raise ValueError('finite nonnegative settings and positive scale/tolerance required')
            object.__setattr__(self, name, float(value))


def _profile_opacity(foreground, stats, opacity_weight):
    """Exact opacity minimum and an active-branch gradient, not always unique."""
    offset = foreground - stats.mean_b
    vb, vd = np.maximum(stats.variance_b, 0), np.maximum(stats.variance_d, 0)
    label_weight = opacity_weight ** 2 * stats.labels
    opaque_weight = opacity_weight ** 2 * stats.opaque
    curvature = stats.count * np.sum(offset ** 2, axis=1) + vb + label_weight
    target = stats.count * np.sum(offset * stats.mean_d, axis=1) - stats.covariance + opaque_weight
    alpha = np.zeros(len(curvature))
    np.divide(target, curvature, out=alpha, where=curvature > 0)
    alpha = np.clip(alpha, 0., 1.)
    alpha[(curvature == 0) & (stats.count > 0)] = 1.
    residual = alpha[:, None] * offset - stats.mean_d
    losses = (stats.count * np.sum(residual ** 2, axis=1) + alpha ** 2 * vb
              + 2 * alpha * stats.covariance + vd
              + label_weight * alpha ** 2 - 2 * opaque_weight * alpha + opaque_weight)
    gradient = (stats.count * alpha)[:, None] * residual
    alpha_gradient = curvature * alpha - target
    return alpha, float(np.maximum(losses, 0).sum()), gradient, alpha_gradient


def _foreground_edges(observed, shape):
    grid = np.arange(np.prod(shape)).reshape(shape)
    mask = observed.reshape(shape)
    first, second = [], []
    for a, b, valid in ((grid[:, :-1], grid[:, 1:], mask[:, :-1] & mask[:, 1:]),
                        (grid[:-1], grid[1:], mask[:-1] & mask[1:])):
        first.append(a[valid])
        second.append(b[valid])
    return np.concatenate(first), np.concatenate(second)


def _color_tv(foreground, edges, delta):
    """Vector pseudo-Huber total variation over observed four-neighbor edges."""
    first, second = edges
    differences = foreground[first] - foreground[second]
    radius = np.sqrt(np.sum(differences ** 2, axis=1) + delta ** 2)
    energy = float((radius - delta).sum())
    gradient = np.zeros_like(foreground)
    derivatives = differences / radius[:, None]
    np.add.at(gradient, first, derivatives)
    np.add.at(gradient, second, -derivatives)
    return energy, gradient


def _singular_profiles(foreground, stats, opacity_weight):
    return ((stats.count > 0) & np.all(foreground == stats.mean_b, axis=1)
            & (stats.variance_b <= 0) & (opacity_weight ** 2 * stats.labels == 0))


def _foreground_objective(foreground, stats, edges, delta, strength, opacity_weight):
    """Return a valid descent branch, checking both endpoints at singular ties.

    A zero-curvature opacity profile is nonsmooth in F. Its endpoint branch
    gradients are h and h-n*mean_D, where h is the foreground-prior gradient.
    Choosing the larger feasible projected norm prevents either endpoint from
    falsely certifying the other endpoint's available descent as stationary.
    """
    _, sse, data_gradient, _ = _profile_opacity(foreground, stats, opacity_weight)
    energy, prior_gradient = _color_tv(foreground, edges, delta)
    prior_gradient *= strength
    gradient = data_gradient + prior_gradient
    ties = _singular_profiles(foreground, stats, opacity_weight)
    if ties.any():
        pg_one = foreground - np.clip(foreground - gradient, 0, 1)
        pg_zero = foreground - np.clip(foreground - prior_gradient, 0, 1)
        use_zero = ties & (np.abs(pg_zero).max(axis=1) > np.abs(pg_one).max(axis=1))
        gradient[use_zero] = prior_gradient[use_zero]
    return .5 * sse + strength * energy, gradient


def fit_foreground_prior_integer_drawing(observations, shape, *, noise_sigma,
                                         config=None, foreground_config=None,
                                         outside_known=False):
    """Fit supplied-layer RGB with a foreground-color, not opacity, spatial prior.

    The objective is half original BGR SSE plus lambda*vector pseudo-Huber TV(F).
    For each F, alpha is minimized exactly in [0,1]; F is bounded to [0,1].
    Lambda uses the same training-noise/count rule as the color-line controls.
    Two fixed training-derived starts are compared by training objective alone.
    This nonconvex solve reports first-order branch stationarity, not a global
    optimum. Singular opacity profiles check both endpoint descent branches.

    No source pixels, opacity labels, data-only support or rank are changed.
    Unseen canonical pixels and edges incident to them are excluded. F where
    alpha is zero is a latent regularization variable, not recovered paint.
    Clean/zero-strength cases preserve the original arrays and certificate.
    """
    shape = _shape(shape)
    config = InverseConfig() if config is None else config
    settings = ForegroundPriorConfig() if foreground_config is None else foreground_config
    if (not isinstance(config, InverseConfig) or not isinstance(settings, ForegroundPriorConfig)
            or not isinstance(outside_known, bool)
            or not isinstance(noise_sigma, (int, float, np.integer, np.floating))
            or isinstance(noise_sigma, (bool, np.bool_)) or not np.isfinite(noise_sigma) or noise_sigma < 0):
        raise ValueError('valid configs, nonnegative training noise sigma and boolean outside_known required')
    if np.prod(shape) > settings.maximum_pixels:
        raise ValueError('canonical canvas exceeds this bounded foreground-prior prototype limit')
    stats = _Statistics(shape)

    def accumulated():
        for observation in observations:
            if not isinstance(observation, CompositeObservation):
                raise ValueError('CompositeObservation training inputs required')
            stats.add(observation)
            yield observation

    baseline = fit_integer_drawing(accumulated(), shape, config=config, outside_known=outside_known)
    observed = stats.count > 0
    strength = (settings.strength_override if settings.strength_override is not None else
                settings.prior_factor * float(np.median(stats.count[observed])) * (noise_sigma / 255) ** 2
                if noise_sigma > settings.minimum_noise_sigma else 0.)
    delta = max(settings.minimum_huber_delta, settings.huber_sigma_factor * noise_sigma / 255)
    report = deepcopy(baseline.report)
    report['data_only_solver'] = deepcopy(report['solver'])
    prior = dict(explicit_prior=True, type='vector pseudo-Huber TV on unpremultiplied foreground F',
        config=asdict(settings), strength=strength, huber_delta=delta,
        nuisance_sigma_code_values=float(noise_sigma),
        noise_source='explicit caller-supplied training calibration; caller binds pixel hashes',
        objective='0.5*original normalized BGR equation SSE + lambda*sum(sqrt(||F_i-F_j||^2+delta^2)-delta)',
        alpha_profile='exact independent box quadratics for fixed F; supplied opacity equations retained',
        singular_profile_rule='observed zero-curvature alpha defaults to one; gradient tests both endpoint branches',
        singular_profile_is_opacity_evidence=False,
        data_metric='original unweighted BGR least squares', alpha_spatial_regularization=0.,
        source_pixel_filtering=False, data_support_unchanged=True, data_rank_unchanged=True,
        never_observed_excluded=True, source_images_retained=0,
        limitations=[
            'Foreground-color smoothness is a prior; it can bias texture, isolated art, colors and opacity.',
            'The profiled objective is nonconvex; finite multi-start local convergence is not global recovery.',
            'Foreground colors at zero alpha are undefined latent variables, not measured paint.',
            'Source grain remains in the data; no grain extraction or restoration is performed.',
            'This bounded prototype is not automatic anime decomposition or an HD implementation.'])
    report['limitations'] += prior['limitations']
    if strength == 0:
        report['foreground_color_prior'] = dict(prior, active=False, starts=[],
            disabled_reason='zero/near-zero strength; original arrays and solver certificate preserved')
        return replace(baseline, report=report)
    edges = _foreground_edges(observed, shape)
    upper = np.repeat(observed.astype(float), 3)

    def objective(value):
        foreground = value.reshape(-1, 3)
        value, gradient = _foreground_objective(foreground, stats, edges, delta, strength, config.opacity_weight)
        return value, gradient.ravel()

    mean_composite = np.clip(stats.mean_b + stats.mean_d, 0, 1)
    baseline_foreground = mean_composite.copy()
    alpha = baseline.alpha.ravel().astype(float)
    np.divide(baseline.premultiplied.reshape(-1, 3).astype(float) / 255,
              alpha[:, None], out=baseline_foreground, where=alpha[:, None] > 0)
    starts = (('data-fit foreground; mean composite at zero alpha', baseline_foreground),
              ('registered mean composite', mean_composite))
    runs, best = [], None
    for name, initial in starts:
        initial = np.clip(initial, 0, 1)
        initial[~observed] = 0
        initial_value, _ = objective(initial.ravel())
        result = minimize(objective, initial.ravel(), method='L-BFGS-B', jac=True,
            bounds=list(zip(np.zeros_like(upper), upper)),
            options=dict(maxiter=settings.maximum_iterations, maxfun=settings.maximum_iterations * 30,
                         ftol=0., gtol=settings.gradient_tolerance, maxls=50, maxcor=20))
        final_value, gradient = objective(result.x)
        if not np.isfinite(final_value) or not np.isfinite(result.x).all() or not np.isfinite(gradient).all():
            raise RuntimeError('nonfinite foreground-prior optimization')
        projected = result.x - np.clip(result.x - gradient, 0, upper)
        stationarity = float(np.abs(projected).max())
        runs.append(dict(start=name, initial_objective=initial_value, final_objective=final_value,
            iterations=int(result.nit), optimizer_success=bool(result.success), message=str(result.message),
            stationarity_maximum=stationarity,
            converged=bool(result.success and stationarity <= settings.gradient_tolerance)))
        if best is None or final_value < best[0]:
            best = final_value, result.x.copy(), len(runs) - 1
    value, solution, selected = best
    foreground = solution.reshape(-1, 3)
    alpha, sse, _, alpha_gradient = _profile_opacity(foreground, stats, config.opacity_weight)
    alpha_stationarity = float(np.abs(alpha - np.clip(alpha - alpha_gradient, 0, observed.astype(float))).max())
    chosen = runs[selected]
    report['solver'] = dict(method='scipy L-BFGS-B on F; exact box alpha elimination; fixed two-start training-objective selection',
        converged=bool(chosen['converged'] and alpha_stationarity <= settings.gradient_tolerance),
        convergence_scope='first-order box branch stationarity in normalized F and alpha; both endpoints at singular profiles',
        unique_profile_differentiability_claimed=False,
        singular_opacity_profiles=int(_singular_profiles(foreground, stats, config.opacity_weight).sum()),
        global_optimum_certified=False, iterations=chosen['iterations'], message=chosen['message'],
        stationarity_maximum=max(chosen['stationarity_maximum'], alpha_stationarity),
        foreground_stationarity_maximum=chosen['stationarity_maximum'],
        alpha_stationarity_maximum=alpha_stationarity, stationarity_tolerance=settings.gradient_tolerance,
        objective_initial=chosen['initial_objective'], objective_final=value,
        equation_squared_error=sse, equation_rms=float(np.sqrt(sse / report['equations'])),
        equation_units=report['data_only_solver']['equation_units'], scipy_version=scipy.__version__,
        retained_source_images=0)
    report['foreground_color_prior'] = dict(prior, active=True, edges=len(edges[0]),
        selected_start=selected, starts=runs, final_tv=_color_tv(foreground, edges, delta)[0])
    return replace(baseline, alpha=_readonly(alpha.reshape(shape), np.float32),
        premultiplied=_readonly((255 * alpha[:, None] * foreground).reshape(*shape, 3), np.float32), report=report)
