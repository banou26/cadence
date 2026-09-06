"""Bounded physical P/alpha fit with full source-time/BGR covariance.

This kernel is not a native drawing selector. Its covariance and optional mean
must come from separately validated, matching background-null trajectories.
In particular, fixed-screen covariance is not moving-texel covariance. A low
convex optimization gap says nothing about covariance transport or opacity
identifiability. No endpoint prior, spatial smoothing, or RGB clipping is used.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import solve_triangular


@dataclass(frozen=True)
class TrajectoryPixelFit:
    alpha: float
    premultiplied: np.ndarray
    source_cost: float
    transparent_cost: float
    opaque_cost: float
    opaque_color: np.ndarray
    optimality_gap: float
    opaque_optimality_gap: float
    covariance_eigenvalues: np.ndarray
    model_floor_sigma: float


def _faces(design, target, fixed_alpha=None):
    best = None
    # A color is at zero, free, or at 255*alpha. Free-color elimination
    # leaves an exact scalar quadratic and a feasible interval for alpha.
    for pattern in product((0, 1, 2), repeat=3):
        free = np.flatnonzero(np.array(pattern) == 1)
        bound = 255. * (np.array(pattern) == 2)
        intercept, slope = np.zeros(3), bound.copy()
        direction = design[:, 0] + design[:, 1:] @ bound
        if len(free):
            columns = design[:, 1 + free]
            gram = columns.T @ columns
            intercept[free] = np.linalg.solve(gram, columns.T @ target)
            slope[free] = -np.linalg.solve(gram, columns.T @ direction)
        low, high = (0., 1.) if fixed_alpha is None else (fixed_alpha, fixed_alpha)
        feasible = True
        for channel in free:
            for constant, coefficient in ((intercept[channel], slope[channel]),
                                           (-intercept[channel], 255. - slope[channel])):
                if coefficient > 1e-12:
                    low = max(low, -constant / coefficient)
                elif coefficient < -1e-12:
                    high = min(high, -constant / coefficient)
                elif constant < -1e-9:
                    feasible = False
        if not feasible or low > high + 1e-12 or low > 1 + 1e-12 or high < -1e-12:
            continue
        low, high = np.clip([low, high], 0., 1.)
        residual_intercept = design[:, 1:] @ intercept - target
        residual_slope = design[:, 0] + design[:, 1:] @ slope
        curvature = float(residual_slope @ residual_slope)
        linear = float(residual_slope @ residual_intercept)
        alpha = float(np.clip(-linear / curvature, low, high)) if curvature > 1e-24 else float(low)
        color = intercept + slope * alpha
        if np.any(color < -1e-8) or np.any(color > 255. * alpha + 1e-8):
            continue
        color = np.clip(color, 0., 255. * alpha)
        vector = np.r_[alpha, color]
        residual = design @ vector - target
        cost = float(residual @ residual)
        if best is None or cost < best[0]:
            best = cost, vector, residual
    if best is None:
        raise RuntimeError('no feasible physical face')
    cost, vector, residual = best
    gradient = 2 * design.T @ residual
    vertices = np.array([[1., *color] for color in product((0., 255.), repeat=3)])
    if fixed_alpha is None:
        vertices = np.vstack((np.zeros(4), vertices))
    gap = max(0., float(gradient @ vector - np.min(vertices @ gradient)))
    return vector, cost, gap


def fit_trajectory_pixel(images, backgrounds, covariance, *, residual_mean=None,
                         model_floor_sigma=.25, maximum_sources=64):
    """Fit one texel to I_t = P + (1-alpha)*B_t + nuisance_t.

    Arrays are source x BGR, covariance is flattened (source,BGR) squared code
    units. The positive isotropic floor is an explicit model-error assumption,
    not a measured independent component. Input images may be signed after
    source-only conditioning. Returned P is in 0..255 premultiplied code units.

    Both continuous and opaque optima enumerate all 27 physical color faces;
    the transparent cost is evaluated without fitting any color. Costs are
    whitened squared residuals, NOT interchangeable with old trace-normalized
    channel-only costs or their endpoint admissibility thresholds.
    """
    if (isinstance(maximum_sources, (bool, np.bool_))
            or not isinstance(maximum_sources, (int, np.integer)) or maximum_sources < 2
            or isinstance(model_floor_sigma, (bool, np.bool_))
            or not np.isfinite(model_floor_sigma) or model_floor_sigma <= 0):
        raise ValueError('positive finite floor and integer source bound required')
    image, background = np.asarray(images, float), np.asarray(backgrounds, float)
    if (image.ndim != 2 or image.shape[1:] != (3,) or image.shape != background.shape
            or not 2 <= len(image) <= maximum_sources or not np.isfinite(image).all()
            or not np.isfinite(background).all() or (background < 0).any() or (background > 255).any()):
        raise ValueError('bounded finite source x BGR observations and code-range backgrounds required')
    count = len(image)
    covariance = np.asarray(covariance, float)
    if (covariance.shape != (3 * count, 3 * count) or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-10)):
        raise ValueError('finite symmetric full source-time/BGR covariance required')
    eigenvalues, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
    if eigenvalues.min() < -1e-10 * max(1., float(np.abs(eigenvalues).max())):
        raise ValueError('positive semidefinite covariance required')
    mean = np.zeros_like(image) if residual_mean is None else np.asarray(residual_mean, float)
    if mean.shape != image.shape or not np.isfinite(mean).all():
        raise ValueError('finite matching source x BGR residual mean required')
    effective = (vectors * (np.maximum(eigenvalues, 0.) + model_floor_sigma**2)) @ vectors.T
    cholesky = np.linalg.cholesky((effective + effective.T) / 2)
    design = np.column_stack((-background.ravel(), np.tile(np.eye(3), (count, 1))))
    target = (image - background - mean).ravel()
    design = solve_triangular(cholesky, design, lower=True)
    target = solve_triangular(cholesky, target, lower=True)
    continuous, cost, gap = _faces(design, target)
    opaque, opaque_cost, opaque_gap = _faces(design, target, fixed_alpha=1.)
    return TrajectoryPixelFit(float(continuous[0]), continuous[1:].copy(), cost,
        float(target @ target), opaque_cost, opaque[1:].copy(), gap, opaque_gap,
        eigenvalues.copy(), float(model_floor_sigma))
