"""Small experimental color-line alpha prior for integer registered composites.

The local matting Laplacian is derived from training composite colors, not
foreground truth or clean-art estimates. It is an explicit local color-line
assumption, not extra observations. Data-only support and rank remain intact.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
from importlib.metadata import version
import inspect
import math
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.ndimage import minimum_filter
from scipy.optimize import minimize

from .drawing_recovery import _shape
from .integer_drawing import _derivative, _translation, fit_integer_drawing
from .inverse_drawing import CompositeObservation, InverseConfig, _readonly


@dataclass(frozen=True)
class ColorLineIntegerConfig:
    """Fixed prior/optimizer controls; strength override is an explicit treatment."""

    radius: int = 1
    epsilon: float = 1e-7
    prior_factor: float = .25
    maximum_iterations: int = 500
    gradient_tolerance: float = 1e-7
    minimum_noise_sigma: float = 1e-6
    strength_override: float | None = None
    maximum_pixels: int = 16384
    optimizer: str = 'lbfgs'

    def __post_init__(self):
        for name in ('radius', 'maximum_iterations', 'maximum_pixels'):
            value = getattr(self, name)
            if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
                    or value < 1):
                raise ValueError('window radius, iteration and prototype pixel limits must be positive integers')
            object.__setattr__(self, name, int(value))
        if self.radius > 2:
            raise ValueError('this bounded prototype supports window radius 1 or 2')
        if self.optimizer not in ('lbfgs', 'newton'):
            raise ValueError('optimizer must be lbfgs or newton')
        for name in ('epsilon', 'prior_factor', 'gradient_tolerance', 'minimum_noise_sigma', 'strength_override'):
            value = getattr(self, name)
            if name == 'strength_override' and value is None:
                continue
            if (not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_)) or not np.isfinite(value)
                    or value < 0 or (name in ('epsilon', 'gradient_tolerance') and value == 0)):
                raise ValueError('finite nonnegative prior settings and positive epsilon/tolerance required')
            object.__setattr__(self, name, float(value))


def _center_rectangles(centers):
    """Partition true window centers into disjoint rectangles of equal row runs."""
    active = {}
    for y in range(centers.shape[0] + 1):
        row = centers[y] if y < centers.shape[0] else np.zeros(centers.shape[1], bool)
        edges = np.flatnonzero(np.diff(np.pad(row.astype(np.int8), (1, 1))))
        runs = set(zip(edges[::2].tolist(), edges[1::2].tolist()))
        for run in sorted(active.keys() - runs):
            yield active.pop(run), y, run[0], run[1]
        for run in sorted(runs - active.keys()):
            active[run] = y


def _window_laplacian(image, valid, *, radius, epsilon):
    """Sum exactly the full-valid window terms using unmasked PyMatting blocks.

    A rectangle of valid window centers has a fully valid radius-expanded
    image block. PyMatting on that block contributes precisely those centers;
    neighboring blocks can overlap in pixels but never duplicate a window.
    ``is_known`` is never used as a missing-data exclusion mechanism.
    """
    from pymatting import cf_laplacian

    shape = valid.shape
    size = int(np.prod(shape))
    centers = minimum_filter(valid.astype(np.uint8), size=2 * radius + 1,
                             mode='constant', cval=0).astype(bool)
    result = sparse.csr_matrix((size, size), dtype=np.float64)
    blocks = 0
    for y0, y1, x0, x1 in _center_rectangles(centers):
        py0, py1, px0, px1 = y0 - radius, y1 + radius, x0 - radius, x1 + radius
        if not valid[py0:py1, px0:px1].all():
            raise RuntimeError('invalid pixel entered a supposedly complete color-line block')
        patch = np.ascontiguousarray(image[py0:py1, px0:px1], np.float64)
        block = cf_laplacian(patch, epsilon=epsilon, radius=radius).tocsr()
        block.eliminate_zeros()
        block = block.tocoo()
        yy, xx = np.indices(patch.shape[:2])
        indices = ((yy + py0) * shape[1] + xx + px0).ravel()
        result += sparse.csr_matrix((block.data, (indices[block.row], indices[block.col])),
                                     shape=(size, size))
        blocks += 1
    return result, dict(eligible_windows=int(centers.sum()), valid_blocks=blocks,
                        possible_canonical_windows=max(0, shape[0] - 2 * radius)
                            * max(0, shape[1] - 2 * radius))


def _validated_guide_transform(value):
    if value is None:
        return None
    array = np.asarray(value)
    if (array.shape != (3, 3) or not np.issubdtype(array.dtype, np.number)
            or np.iscomplexobj(array) or not np.isfinite(array).all()):
        raise ValueError('guide_transform must be a finite real 3x3 matrix')
    return _readonly(array, np.float64)


def _source_laplacian(observation, shape, *, radius, epsilon, guide_transform=None):
    """Register source samples by integer copying and exclude all missing pixels."""
    dx, dy = _translation(observation.local_to_screen)
    sh, sw = observation.image.shape[:2]
    x0, x1 = max(0, -dx), min(shape[1], sw - dx)
    y0, y1 = max(0, -dy), min(shape[0], sh - dy)
    image = np.zeros((*shape, 3), np.float64)
    valid = np.zeros(shape, bool)
    if x0 < x1 and y0 < y1:
        screen = np.s_[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        image[y0:y1, x0:x1] = observation.image[screen].astype(np.float64) / 255
        valid[y0:y1, x0:x1] = observation.unoccluded[screen]
    transform = _validated_guide_transform(guide_transform)
    if transform is not None:
        image = image @ transform
    matrix, metadata = _window_laplacian(image, valid, radius=radius, epsilon=epsilon)
    return matrix, dict(metadata, source_id=int(observation.source_id),
                         observed_canonical_pixels=int(valid.sum()))


class _Statistics:
    def __init__(self, shape):
        self.shape = shape
        size = int(np.prod(shape))
        self.count = np.zeros(size, np.int64)
        self.mean_b, self.mean_d = np.zeros((size, 3)), np.zeros((size, 3))
        self.variance_b, self.variance_d, self.covariance = (np.zeros(size) for _ in range(3))
        self.labels, self.opaque = np.zeros(size), np.zeros(size)

    def add(self, obs):
        dx, dy = _translation(obs.local_to_screen)
        sh, sw = obs.image.shape[:2]
        x0, x1 = max(0, -dx), min(self.shape[1], sw - dx)
        y0, y1 = max(0, -dy), min(self.shape[0], sh - dy)
        if x0 >= x1 or y0 >= y1:
            return
        screen = np.s_[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        eligible = obs.unoccluded[screen]
        yy, xx = np.nonzero(eligible)
        indices = (yy + y0) * self.shape[1] + xx + x0
        below = obs.background[screen][eligible].astype(np.float64) / 255
        delta = obs.image[screen][eligible].astype(np.float64) / 255 - below
        count = self.count[indices] + 1
        db, dd = below - self.mean_b[indices], delta - self.mean_d[indices]
        next_b = self.mean_b[indices] + db / count[:, None]
        next_d = self.mean_d[indices] + dd / count[:, None]
        self.variance_b[indices] += np.sum(db * (below - next_b), axis=1)
        self.variance_d[indices] += np.sum(dd * (delta - next_d), axis=1)
        self.covariance[indices] += np.sum(db * (delta - next_d), axis=1)
        self.count[indices], self.mean_b[indices], self.mean_d[indices] = count, next_b, next_d
        self.labels[indices] += obs.known_opaque[screen][eligible] | obs.known_transparent[screen][eligible]
        self.opaque[indices] += obs.known_opaque[screen][eligible]

    def profiled(self, alpha, opacity_weight):
        colors = np.clip(self.mean_d + self.mean_b * alpha[:, None], 0, alpha[:, None])
        residual = colors - self.mean_b * alpha[:, None] - self.mean_d
        vb, vd = np.maximum(self.variance_b, 0), np.maximum(self.variance_d, 0)
        label_weight, opaque_weight = opacity_weight ** 2 * self.labels, opacity_weight ** 2 * self.opaque
        rgb = (self.count * np.sum(residual ** 2, axis=1) + alpha ** 2 * vb
               + 2 * alpha * self.covariance + vd)
        labels = label_weight * alpha ** 2 - 2 * opaque_weight * alpha + opaque_weight
        sse = float((np.maximum(rgb, 0) + labels).sum())
        gradient = _derivative(alpha, self.mean_b, self.mean_d, self.count, vb + label_weight,
                               self.covariance, opaque_weight)
        return colors, sse, gradient

    def hessian_diagonal(self, alpha, opacity_weight):
        """Exact diagonal curvature between changes of the active color bounds."""
        lower, upper = -self.mean_b * alpha[:, None], (1 - self.mean_b) * alpha[:, None]
        slope = np.where(self.mean_d < lower, -self.mean_b,
                         np.where(self.mean_d > upper, 1 - self.mean_b, 0))
        return (np.maximum(self.variance_b, 0) + opacity_weight ** 2 * self.labels
                + self.count * np.sum(slope ** 2, axis=1))


def fit_color_line_integer_drawing(observations, shape, *, noise_sigma, config=None,
                                    color_line_config=None, outside_known=False, guide_transform=None):
    """Fit joint physical color/alpha with a training-composite matting prior.

    ``noise_sigma`` is an explicitly supplied training-derived nuisance scale
    in 0..255 code values; this function never estimates it from holdouts or
    fixture truth. The data term remains unweighted BGR LS, not a covariance
    whitening or independent-sample uncertainty model.

    An optional 3x3 ``guide_transform`` changes only the analysis color
    coordinates used by the Laplacian. It never changes data observations,
    validity, or the color/alpha data metric. Transformed guides are not clipped.

    The objective is 0.5*SSE + 0.5*lambda*alpha.T*mean_L*alpha. ``mean_L`` is the
    arithmetic mean of per-source full-valid-window Laplacians, including
    sources with zero eligible windows in the denominator. Default lambda is
    prior_factor*median(observed counts)*(noise_sigma/255)^2; near-zero noise
    disables it unless a positive strength_override is explicitly supplied.

    P is analytically minimized subject to 0<=P<=alpha in normalized units.
    Alpha has bounds 0..1; never-observed variables stay zero. The original
    data-only support/count/information/rank are never promoted by this prior.
    Only sufficient statistics and a sparse local matrix are retained; source
    frames are consumed once. This prototype rejects canvases over its explicit
    pixel limit and is not a native-HD treatment.
    """
    try:
        shape = _shape(shape)
    except TypeError as error:
        raise ValueError('shape must be positive integer (height, width)') from error
    config = InverseConfig() if config is None else config
    settings = ColorLineIntegerConfig() if color_line_config is None else color_line_config
    if (not isinstance(config, InverseConfig) or not isinstance(settings, ColorLineIntegerConfig)
            or not isinstance(outside_known, bool)
            or not isinstance(noise_sigma, (int, float, np.integer, np.floating))
            or isinstance(noise_sigma, (bool, np.bool_)) or not np.isfinite(noise_sigma) or noise_sigma < 0):
        raise ValueError('valid configs, explicit finite nonnegative noise sigma and boolean outside_known required')
    noise_sigma = float(noise_sigma)
    guide_transform = _validated_guide_transform(guide_transform)
    size = int(np.prod(shape))
    if size > settings.maximum_pixels:
        raise ValueError('canonical canvas exceeds this bounded color-line prototype pixel limit')
    potential = (settings.strength_override > 0 if settings.strength_override is not None
                 else settings.prior_factor > 0 and noise_sigma > settings.minimum_noise_sigma)
    stats = _Statistics(shape)
    laplacian = sparse.csr_matrix((size, size), dtype=np.float64)
    source_windows = []

    def accumulated():
        nonlocal laplacian
        for observation in observations:
            if not isinstance(observation, CompositeObservation):
                raise ValueError('observations must be CompositeObservation instances')
            stats.add(observation)
            if potential:
                matrix, metadata = _source_laplacian(observation, shape, radius=settings.radius,
                                                      epsilon=settings.epsilon,
                                                      guide_transform=guide_transform)
                laplacian += matrix
                source_windows.append(metadata)
            yield observation
            del observation

    baseline = fit_integer_drawing(accumulated(), shape, config=config, outside_known=outside_known)
    observed = stats.count > 0
    strength = (settings.strength_override if settings.strength_override is not None else
                settings.prior_factor * float(np.median(stats.count[observed])) * (noise_sigma / 255) ** 2
                if potential else 0.)
    report = deepcopy(baseline.report)
    report['data_only_solver'] = deepcopy(report['solver'])
    prior = dict(
        explicit_prior=True, type='training-composite closed-form matting Laplacian on alpha',
        config=asdict(settings), strength=strength, nuisance_sigma_code_values=noise_sigma,
        noise_source='explicit caller-supplied training nuisance scale; provenance must be bound by caller',
        strength_rule='override or prior_factor * median(observed counts) * (noise_sigma/255)^2',
        objective='0.5*original normalized equation SSE + 0.5*lambda*alpha.T*mean_L*alpha',
        laplacian_normalization='arithmetic mean over every supplied training observation, including zero-window sources',
        data_support_unchanged=True, data_rank_unchanged=True, never_observed_excluded=True,
        windows_require='every pixel inside canonical canvas, source viewport and unoccluded support',
        is_known_used_for_exclusion=False, alpha_seeds=False, source_pixel_filtering=False,
        analysis_guide_transform=None if guide_transform is None else guide_transform.tolist(),
        analysis_guide_clipping=False, data_color_coordinates_unchanged=True,
        color_spatial_regularization=0., covariance_role='scale only; BGR LS is unchanged and unweighted',
        limitations=['Local foreground/background color-line structure is an assumption and can fail for texture or translucency.',
                     'Training grain is present in the color windows and can bias the prior; it is not extracted or restored.',
                     'Averaging correlated source Laplacians does not create independent observations.',
                     'Prior estimates never increase data-only support or rank and can damage isolated/thin features.',
                     'Held-out and material-specific quality checks must be performed separately.',
                     'This bounded small-canvas prototype is not a tested HD implementation.'])
    report['limitations'] += prior['limitations']
    if not potential or strength == 0:
        value = .5 * report['solver']['equation_squared_error']
        report['color_line_prior'] = dict(prior, active=False, source_windows=[], eligible_windows=0,
            disabled_reason='zero/near-zero automatic prior strength; baseline arrays and solver certificate unchanged',
            initial_objective=value, final_objective=value,
            objective_provenance='baseline sufficient-statistics solve before float32 output quantization')
        return replace(baseline, report=report)

    laplacian /= len(baseline.report['source_ids'])
    asymmetry = laplacian - laplacian.T
    maximum_asymmetry = float(np.abs(asymmetry.data).max()) if asymmetry.nnz else 0.
    laplacian = ((laplacian + laplacian.T) * .5).tocsr()
    laplacian.eliminate_zeros()
    if not np.isfinite(laplacian.data).all():
        raise RuntimeError('nonfinite closed-form Laplacian')
    if laplacian[~observed].nnz or laplacian[:, ~observed].nnz:
        raise RuntimeError('color-line prior unexpectedly touches never-observed variables')
    total_windows = sum(item['eligible_windows'] for item in source_windows)
    from pymatting import cf_laplacian
    source_file = Path(inspect.getsourcefile(cf_laplacian))
    prior.update(source_windows=source_windows, eligible_windows=total_windows,
                 source_count=len(baseline.report['source_ids']), matrix_nonzeros=int(laplacian.nnz),
                 matrix_maximum_asymmetry_before_symmetrization=maximum_asymmetry,
                 matrix_maximum_absolute_row_sum=float(np.abs(laplacian.sum(axis=1)).max()),
                 matrix_symmetrization='(L+L.T)/2; preserves the quadratic objective; no ridge or PSD clipping',
                 pymatting_version=version('pymatting'), pymatting_cf_source_sha256=hashlib.sha256(source_file.read_bytes()).hexdigest(),
                 pymatting_provenance='https://github.com/pymatting/pymatting/blob/master/pymatting/laplacian/cf_laplacian.py')
    if not total_windows:
        value = .5 * report['solver']['equation_squared_error']
        report['color_line_prior'] = dict(prior, active=False,
            disabled_reason='no complete observed/unoccluded windows; baseline arrays and solver certificate unchanged',
            initial_objective=value, final_objective=value)
        return replace(baseline, report=report)

    def objective(alpha):
        _, sse, gradient = stats.profiled(alpha, config.opacity_weight)
        product = laplacian @ alpha
        return .5 * sse + .5 * strength * float(alpha @ product), gradient + strength * product

    initial = baseline.alpha.ravel().astype(np.float64)
    initial_objective, _ = objective(initial)
    if settings.optimizer == 'lbfgs':
        result = minimize(objective, initial, method='L-BFGS-B', jac=True,
                          bounds=list(zip(np.zeros(size), observed.astype(np.float64))),
                          options=dict(maxiter=settings.maximum_iterations, maxfun=max(10000, settings.maximum_iterations * 30),
                                       ftol=0., gtol=settings.gradient_tolerance, maxls=40))
    else:
        from .profiled_box_newton import BoxNewtonConfig, minimize_profiled_box

        def hessian(alpha):
            return sparse.diags(stats.hessian_diagonal(alpha, config.opacity_weight)) + strength * laplacian

        result = minimize_profiled_box(objective, hessian, initial, upper=observed.astype(np.float64),
                                        config=BoxNewtonConfig(maximum_iterations=settings.maximum_iterations,
                                                               gradient_tolerance=settings.gradient_tolerance))
    alpha = np.asarray(result.x, np.float64)
    final_objective, gradient = objective(alpha)
    if not np.isfinite(alpha).all() or not np.isfinite(final_objective) or not np.isfinite(gradient).all():
        raise RuntimeError('nonfinite color-line optimization result')
    projected = alpha - np.clip(alpha - gradient, 0, observed.astype(np.float64))
    stationarity = float(np.abs(projected).max())
    colors, sse, _ = stats.profiled(alpha, config.opacity_weight)
    energy = float(alpha @ (laplacian @ alpha))
    report['solver'] = dict(
        method=('scipy L-BFGS-B' if settings.optimizer == 'lbfgs' else 'projected Newton-CG with projected Armijo')
            + '; exact physical color elimination; training-composite CF alpha quadratic',
        converged=bool(result.success and stationarity <= settings.gradient_tolerance),
        scipy_success=bool(result.success) if settings.optimizer == 'lbfgs' else None,
        optimizer_success=bool(result.success), optimizer=settings.optimizer,
        message=str(result.message), iterations=int(result.nit),
        stationarity_maximum=stationarity, stationarity_rms=float(np.sqrt(np.mean(projected ** 2))),
        stationarity_tolerance=settings.gradient_tolerance,
        stationarity_scope='unscaled alpha-box projected gradient before float32 output quantization',
        equation_squared_error=sse, equation_rms=math.sqrt(sse / report['equations']),
        equation_maximum=None, equation_units=report['data_only_solver']['equation_units'],
        final_spatial_regularization=strength, retained_source_images=0,
        objective_initial=initial_objective, objective_final=final_objective, scipy_version=scipy.__version__)
    if settings.optimizer == 'newton':
        report['solver']['newton'] = result.diagnostics
    report['color_line_prior'] = dict(prior, active=True, final_quadratic_energy=energy,
                                      initial_objective=initial_objective, final_objective=final_objective)
    return replace(baseline, premultiplied=_readonly((255 * colors).reshape(*shape, 3), np.float32),
                   alpha=_readonly(alpha.reshape(shape), np.float32), report=report)
