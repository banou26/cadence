"""Fit one canonical premultiplied drawing to registered composite observations.

The inverse model is I = W(P) + (1 - W(alpha)) * B, with supplied background,
visibility, drawing identity and geometry. It fits the forward sampling model;
it does not re-warp observed foreground pixels into an intermediate color atlas.
No spatial smoothing, inpainting, motion fitting or grain synthesis is performed.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg

from .drawing_recovery import _affine, _shape
from .inverse_observability import assess_normal
from .sampling_operator import bilinear_operator


def _readonly(array, dtype=None):
    array = np.ascontiguousarray(array, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class CompositeObservation:
    """One immutable composite and supplied clean below-layer, in BGR 0..255.

    ``unoccluded`` excludes pixels covered even partially by higher layers.
    Fractional target alpha remains included. Optional known opacity labels are
    extra supplied measurements, not inferred from color or used to erase edges.
    Background, visibility and geometry must be obtained independently of the
    unknown target artwork; passing an evaluation target here would invalidate
    recovery evidence.
    """

    source_id: int
    drawing_id: str
    time: float
    image: np.ndarray
    background: np.ndarray
    local_to_screen: np.ndarray
    unoccluded: np.ndarray
    known_opaque: np.ndarray | None = None
    known_transparent: np.ndarray | None = None

    def __post_init__(self):
        image, background = np.asarray(self.image), np.asarray(self.background)
        visible = np.asarray(self.unoccluded)
        if (not isinstance(self.source_id, (int, np.integer)) or isinstance(self.source_id, bool)
                or self.source_id < 0 or not isinstance(self.drawing_id, str) or not self.drawing_id
                or not np.isfinite(self.time) or image.ndim != 3 or image.shape[2] != 3
                or min(image.shape[:2]) < 1 or background.shape != image.shape
                or visible.shape != image.shape[:2] or visible.dtype != bool
                or any(not np.isfinite(a).all() or a.min() < 0 or a.max() > 255
                       for a in (image, background))):
            raise ValueError('finite matching BGR observations, visibility and source identity required')
        masks = []
        for mask in (self.known_opaque, self.known_transparent):
            mask = np.zeros(visible.shape, bool) if mask is None else np.asarray(mask)
            if mask.shape != visible.shape or mask.dtype != bool or np.any(mask & ~visible):
                raise ValueError('opacity labels must be boolean and within unoccluded support')
            masks.append(mask)
        if np.any(masks[0] & masks[1]):
            raise ValueError('opaque and transparent labels cannot overlap')
        for name, value, dtype in (('image', image, np.float32), ('background', background, np.float32),
                                   ('unoccluded', visible, bool), ('known_opaque', masks[0], bool),
                                   ('known_transparent', masks[1], bool)):
            object.__setattr__(self, name, _readonly(value, dtype))
        object.__setattr__(self, 'local_to_screen', _readonly(_affine(self.local_to_screen)))


@dataclass(frozen=True)
class InverseConfig:
    """Numerical solve settings; tolerances are not perceptual acceptance limits."""

    iterations: int = 1000
    cg_iterations: int = 200
    tolerance: float = 1e-7
    rho: float = .1
    minimum_views: int = 2
    local_information_ratio: float = 1e-5
    opacity_weight: float = 1.

    def __post_init__(self):
        for name in ('iterations', 'cg_iterations', 'minimum_views'):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
                raise ValueError('iteration and view counts must be positive integers')
        for name in ('tolerance', 'rho', 'opacity_weight'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError('solver tolerances and weights must be positive and finite')
        if not np.isfinite(self.local_information_ratio) or not 0 < self.local_information_ratio < 1:
            raise ValueError('local information ratio must be in (0,1)')


@dataclass(frozen=True)
class InverseSample:
    """Estimated signal and conditional observed support; original grain is not added."""

    premultiplied: np.ndarray
    alpha: np.ndarray
    supported: np.ndarray


@dataclass(frozen=True)
class InverseDrawing:
    """Canonical signal estimate, observation support and independently checkable fit.

    Local information rejects missing coverage and color/opacity ambiguity at a
    texel; a separate global numerical rank check assesses observed variables.
    Neither establishes unique original artwork under an incorrect image model.
    A held-out forward-render check remains necessary even when support is full.
    """

    drawing_id: str
    premultiplied: np.ndarray
    alpha: np.ndarray
    supported: np.ndarray
    observation_count: np.ndarray
    information_ratio: np.ndarray
    outside_known: bool
    report: dict

    def render(self, local_to_output, shape, *, require_complete=True):
        """Render canonical color and alpha once with the same supplied transform."""
        matrix, shape = _affine(local_to_output), _shape(shape)
        options = dict(M=matrix[:2], dsize=shape[::-1], flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        pixels = cv2.warpAffine(self.premultiplied, **options)
        alpha = cv2.warpAffine(self.alpha, **options)
        options['borderValue'] = int(self.outside_known)
        supported = cv2.warpAffine(self.supported.astype(np.float32), **options) >= 1 - 1e-6
        if require_complete and (not supported.all() or not self.report['solver']['converged']
                                 or self.report['global_observability']['status'] != 'full_rank'):
            raise ValueError('drawing has unsupported output, unresolved rank or an unfinished numerical solve')
        return InverseSample(pixels, alpha, supported)


def _project(values, diagonal, center):
    """Weighted projection onto 0<=alpha<=1 and 0<=P<=alpha in centered coordinates."""
    values, diagonal = values.reshape(4, -1), diagonal.reshape(4, -1)
    colors, opacity = values[:3], values[3]
    low, high = np.zeros_like(opacity), np.ones_like(opacity)
    for _ in range(32):
        alpha = (low + high) / 2
        lower, upper = -center[:, None] * alpha, (1 - center[:, None]) * alpha
        slope = np.where(colors < lower, -center[:, None],
                         np.where(colors > upper, 1 - center[:, None], 0))
        derivative = diagonal[3] * (alpha - opacity)
        derivative += np.sum(diagonal[:3] * (np.clip(colors, lower, upper) - colors) * slope, axis=0)
        low = np.where(derivative < 0, alpha, low)
        high = np.where(derivative < 0, high, alpha)
    alpha = (low + high) / 2
    projected = np.empty_like(values)
    projected[:3] = np.clip(colors, -center[:, None] * alpha, (1 - center[:, None]) * alpha)
    projected[3] = alpha
    return projected.ravel()


def _solve(matrix, target, center, config, observed_columns):
    # Column scaling and centering the supplied background reduce color/opacity
    # correlation without adding an artwork prior or smoothing term.
    diagonal = np.asarray(matrix.power(2).sum(axis=0)).ravel()
    scales = np.sqrt(np.where(diagonal > 1e-14, diagonal, 1.))
    normalized = matrix @ sparse.diags(1 / scales)
    normal = (normalized.T @ normalized).tocsr()
    observability = assess_normal(normal, observed_columns)
    rhs = np.asarray(normalized.T @ target).ravel()
    identity = sparse.eye(normal.shape[0], format='csr')
    warm, warm_info = cg(normal + 1e-10 * identity, rhs, rtol=1e-9, atol=0,
                         maxiter=config.cg_iterations * 3)
    weights = scales ** 2
    z = scales * _project(warm / scales, weights, center)
    dual = np.zeros_like(z)
    augmented = normal + config.rho * identity
    primal, dual_error = np.inf, np.inf
    cg_limits = 0
    x = warm
    for iteration in range(config.iterations):
        x, info = cg(augmented, rhs + config.rho * (z - dual), x0=x,
                     rtol=1e-9, atol=0, maxiter=config.cg_iterations)
        if info < 0 or not np.isfinite(x).all():
            raise RuntimeError('inverse drawing linear solve failed')
        cg_limits += int(info > 0)
        previous = z
        z = scales * _project((x + dual) / scales, weights, center)
        dual += x - z
        primal = float(np.linalg.norm(x - z) / np.sqrt(len(z)))
        dual_error = float(config.rho * np.linalg.norm(z - previous) / np.sqrt(len(z)))
        if max(primal, dual_error) <= config.tolerance:
            break
    solution = z / scales
    residual = np.asarray(matrix @ solution - target)
    return solution, dict(method='column-scaled constrained quadratic solve (ADMM/CG)',
                          iterations=iteration + 1, warm_start_cg_status=int(warm_info),
                          cg_iteration_limits=cg_limits, primal_rms=primal, dual_rms=dual_error,
                          converged=bool(max(primal, dual_error) <= config.tolerance),
                          equation_rms=float(np.sqrt(np.mean(residual ** 2))),
                          equation_maximum=float(np.abs(residual).max()),
                          warm_start_diagonal=1e-10, final_spatial_regularization=0.), observability


def fit_drawing(observations, shape, *, config=None, outside_known=False):
    """Fit P and alpha jointly from training observations of exactly one drawing.

    Held-out frames, their backgrounds, masks, and pixels must not be supplied.
    Support is derived from the original equation system, never fitted residuals;
    no source pixel is removed for disagreeing with the current estimate.
    """
    observations, shape = tuple(observations), _shape(shape)
    config = InverseConfig() if config is None else config
    if (not observations or not all(isinstance(o, CompositeObservation) for o in observations)
            or len({o.drawing_id for o in observations}) != 1
            or len({o.source_id for o in observations}) != len(observations)
            or not isinstance(config, InverseConfig) or not isinstance(outside_known, bool)):
        raise ValueError('distinct observations of one drawing and explicit valid settings required')
    operators, backgrounds, images, counts = [], [], [], np.zeros(np.prod(shape), np.int32)
    metadata = []
    for obs in observations:
        operator = bilinear_operator(shape, obs.local_to_screen, obs.image.shape[:2],
                                     screen_mask=obs.unoccluded, source_dtype=np.float32)
        active = (operator.row_support > 0 if outside_known
                  else operator.row_support >= 1 - 1e-8)
        sampler = operator.matrix[active]
        indices = operator.screen_indices[active]
        operators.append((sampler, indices))
        backgrounds.append(obs.background.reshape(-1, 3)[indices].astype(np.float64) / 255.)
        images.append(obs.image.reshape(-1, 3)[indices].astype(np.float64) / 255.)
        counts += np.asarray(sampler.power(2).sum(axis=0)).ravel() > 1e-14
        metadata.append(dict(source_id=int(obs.source_id), visible_pixels=int(obs.unoccluded.sum()),
                             fitted_pixels=len(indices), excluded_partial_exterior_pixels=int(
                                 ((operator.row_support > 0) & ~active).sum()),
                             sampling=operator.summary()))
    if not any(len(values) for values in images):
        raise ValueError('no unoccluded observations intersect the canonical canvas')
    center = np.median(np.concatenate(backgrounds), axis=0)
    size = int(np.prod(shape))
    pieces, targets, alpha_priors = [], [], 0
    for obs, (sampler, indices), below, image in zip(observations, operators, backgrounds, images):
        empty = sparse.csr_matrix(sampler.shape)
        for channel in range(3):
            blocks = [sampler if c == channel else empty for c in range(3)]
            blocks.append(sampler.multiply((center[channel] - below[:, channel])[:, None]))
            pieces.append(sparse.hstack(blocks, format='csr'))
            targets.append(image[:, channel] - below[:, channel])
        labels = (obs.known_opaque | obs.known_transparent).ravel()[indices]
        if labels.any():
            opacity_sampler = sampler[labels] * config.opacity_weight
            empty = sparse.csr_matrix(opacity_sampler.shape)
            pieces.append(sparse.hstack([empty, empty, empty, opacity_sampler], format='csr'))
            targets.append(obs.known_opaque.ravel()[indices][labels].astype(float) * config.opacity_weight)
            alpha_priors += int(labels.sum())
    matrix = sparse.vstack(pieces, format='csr')
    target = np.concatenate(targets)
    diagonal = np.asarray(matrix.power(2).sum(axis=0)).ravel().reshape(4, size)
    information = diagonal[3].copy()
    alpha_columns = matrix[:, 3 * size:]
    for channel in range(3):
        cross = np.asarray(matrix[:, channel * size:(channel + 1) * size].multiply(alpha_columns).sum(axis=0)).ravel()
        information -= cross ** 2 / np.maximum(diagonal[channel], 1e-30)
    ratio = np.maximum(information, 0) / np.maximum(diagonal[3], 1e-30)
    supported = ((counts >= config.minimum_views) & (diagonal[:3].min(axis=0) > 1e-14)
                 & (information > 1e-12) & (ratio >= config.local_information_ratio))
    solution, solver, observability = _solve(matrix, target, center, config,
                                            np.flatnonzero(np.tile(counts > 0, 4)))
    solution = solution.reshape(4, *shape)
    alpha = solution[3]
    colors = np.moveaxis(solution[:3], 0, -1) + center * alpha[..., None]
    colors = np.clip(colors, 0, alpha[..., None]) * 255.
    report = dict(drawing_id=observations[0].drawing_id, source_ids=[int(o.source_id) for o in observations],
                  shape=list(shape), equations=matrix.shape[0], unknowns=matrix.shape[1],
                  supplied_opacity_equations=alpha_priors, observations=metadata, solver=solver,
                  global_observability=observability,
                  supported_pixels=int(supported.sum()), never_observed_pixels=int((counts == 0).sum()),
                  locally_ambiguous_pixels=int(((counts > 0) & ~supported).sum()),
                  background_center=center.tolist(),
                  support_semantics='coverage and local color/opacity information, not global uniqueness',
                  noise_policy='signal estimate only; originals retained, no residual assumed pure grain',
                  limitations=['Background, geometry, visibility and drawing identities are supplied.',
                               'Ordinary alpha over only; no additive/colored transmission model.',
                               'Global rank is a numerical supplied-model diagnostic, not an art or probability guarantee.',
                               'Numerical convergence does not replace independent held-out reconstruction.',
                               'No automatic grain transport or restoration is performed.'])
    return InverseDrawing(observations[0].drawing_id, _readonly(colors, np.float32),
                          _readonly(alpha, np.float32), _readonly(supported.reshape(shape)),
                          _readonly(counts.reshape(shape)), _readonly(ratio.reshape(shape)),
                          outside_known, report)
