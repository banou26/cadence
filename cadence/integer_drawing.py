"""Streaming joint drawing recovery for exact integer translations only.

This is a block-independent specialization of inverse_drawing's unregularized
physical least-squares model, not an approximate warp or a support heuristic.
No image is rounded, resampled, filtered, or retained by the fitter. Supplied
background, visibility, drawing identity, and translations remain prerequisites.
"""
import math

import numpy as np

from .drawing_recovery import _shape
from .inverse_drawing import CompositeObservation, InverseConfig, InverseDrawing, _readonly


def _translation(matrix):
    if (not np.array_equal(matrix[:2, :2], np.eye(2))
            or not np.array_equal(matrix[2], [0, 0, 1])
            or not all(float(value).is_integer() for value in matrix[:2, 2])):
        raise ValueError('exact integer translation required; fractional or other affine transforms are unsupported')
    return tuple(int(value) for value in matrix[:2, 2])


def _derivative(alpha, mean_b, mean_d, count, information, covariance, opaque_weight):
    lower, upper = -mean_b * alpha[:, None], (1 - mean_b) * alpha[:, None]
    clipped = np.clip(mean_d, lower, upper)
    slope = np.where(mean_d < lower, -mean_b, np.where(mean_d > upper, 1 - mean_b, 0))
    return (information * alpha + covariance - opaque_weight
            + count * np.sum((clipped - mean_d) * slope, axis=1))


def _block_observability(count, mean_b, variance_b, label_weight, center):
    """Spectrum of every column-normalized 4x4 block, retaining zero alpha columns."""
    observed = count > 0
    n = count[observed].astype(np.float64)
    offset = center - mean_b[observed]
    information = variance_b[observed] + label_weight[observed]
    cross_squared = n * np.sum(offset ** 2, axis=1)
    alpha_diagonal = information + cross_squared
    scale_squared = np.where(alpha_diagonal > 1e-14, alpha_diagonal, 1.)
    d, c_squared = alpha_diagonal / scale_squared, cross_squared / scale_squared
    # Two eigenvalues are exactly one. The other two come from a 2x2
    # restriction along the color/alpha coupling; use its determinant to
    # avoid cancellation when computing the small eigenvalue near nullspace.
    largest = (1 + d + np.sqrt((1 - d) ** 2 + 4 * c_squared)) / 2
    smallest = (information / scale_squared) / largest
    minimum, maximum = float(smallest.min()), float(max(1., largest.max()))
    rank_threshold, conditioning_threshold = 1e-10, 1e-6
    rank = int(2 * len(n) + np.count_nonzero(largest > rank_threshold * maximum)
               + np.count_nonzero(smallest > rank_threshold * maximum))
    ratio = minimum / maximum
    if ratio <= rank_threshold:
        status, reason = 'rank_deficient', 'an observed block has an unresolved alpha/color direction'
    elif ratio <= conditioning_threshold:
        status, reason = 'ill_conditioned', 'global block spectrum is below the conditioning threshold'
    else:
        status, reason = 'full_rank', 'every observed independent block is numerically resolved'
    local_ratio = np.zeros(len(count), np.float64)
    local_ratio[observed] = information / np.maximum(alpha_diagonal, 1e-30)
    report = dict(
        status=status, reason=reason, method='analytic spectrum of independent normalized 4x4 blocks',
        full_size=4 * len(count), active_size=4 * len(n), inactive_size=4 * int((~observed).sum()),
        numerical_rank=rank, minimum_eigenvalue=minimum, maximum_eigenvalue=maximum,
        eigenvalue_ratio=ratio, design_singular_value_ratio=math.sqrt(max(ratio, 0)),
        rank_ratio_threshold=rank_threshold, conditioning_ratio_threshold=conditioning_threshold,
        converged=True, residuals_accepted=None, minimum_solver_shift=0.,
        supplied_model_only=True, zero_alpha_columns_retained=True,
        background_centering='global mean of eligible training background samples',
        limitations=['Floating-point block spectra are numerical diagnostics, not formal rank proofs.',
                     'Centering uses a streaming mean, not the general solver median; threshold classifications can differ near cutoffs.',
                     'Never-observed variables are excluded from rank and remain separately unsupported.',
                     'No image, support, column, or equation is removed based on the rank result.'])
    return report, local_ratio


def fit_integer_drawing(observations, shape, *, config=None, outside_known=False):
    """Consume CompositeObservation objects once and fit the same joint P/alpha LS.

    ``minimum_views``, ``local_information_ratio`` and ``opacity_weight`` have
    the same roles as InverseConfig. ``iterations`` bounds scalar bisection and
    ``tolerance`` bounds its remaining alpha interval (capped at 1e-10 for float32
    output accuracy). ADMM-specific ``rho``/``cg_iterations`` are unused. The
    bisection has a 52-step floating-point limit; insufficient iterations remain
    explicitly unconverged. Nonunique minima are not declared recovered artwork.

    Original images are not retained: only O(canvas pixels) sufficient statistics
    and O(source count) IDs/metadata remain. The supplied drawing canvas exterior
    is unknown unless outside_known=True. Exact integer shifts have no partial
    exterior sampling rows, so that flag changes rendering support, not fitting.
    """
    try:
        shape = _shape(shape)
    except TypeError as error:
        raise ValueError('shape must be positive integer (height, width)') from error
    config = InverseConfig() if config is None else config
    if not isinstance(config, InverseConfig) or not isinstance(outside_known, bool):
        raise ValueError('valid InverseConfig and explicit boolean outside_known required')
    size = int(np.prod(shape))
    count = np.zeros(size, np.int64)
    mean_b, mean_d = np.zeros((size, 3)), np.zeros((size, 3))
    variance_b, variance_d, covariance = np.zeros(size), np.zeros(size), np.zeros(size)
    label_count, opaque_count = np.zeros(size, np.int64), np.zeros(size, np.int64)
    source_ids, metadata, identity = set(), [], None
    for obs in observations:
        if not isinstance(obs, CompositeObservation):
            raise ValueError('observations must be CompositeObservation instances')
        if obs.source_id in source_ids or (identity is not None and obs.drawing_id != identity):
            raise ValueError('distinct source IDs and exactly one drawing identity are required')
        source_ids.add(obs.source_id)
        identity = obs.drawing_id
        dx, dy = _translation(obs.local_to_screen)
        sh, sw = obs.image.shape[:2]
        x0, x1 = max(0, -dx), min(shape[1], sw - dx)
        y0, y1 = max(0, -dy), min(shape[0], sh - dy)
        fitted = 0
        if x0 < x1 and y0 < y1:
            screen = (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx))
            eligible = obs.unoccluded[screen]
            yy, xx = np.nonzero(eligible)
            indices = (yy + y0) * shape[1] + xx + x0
            fitted = len(indices)
            if fitted:
                below = obs.background[screen][eligible].astype(np.float64) / 255.
                delta = obs.image[screen][eligible].astype(np.float64) / 255. - below
                next_count = count[indices] + 1
                db, dd = below - mean_b[indices], delta - mean_d[indices]
                next_b = mean_b[indices] + db / next_count[:, None]
                next_d = mean_d[indices] + dd / next_count[:, None]
                variance_b[indices] += np.sum(db * (below - next_b), axis=1)
                variance_d[indices] += np.sum(dd * (delta - next_d), axis=1)
                covariance[indices] += np.sum(db * (delta - next_d), axis=1)
                count[indices], mean_b[indices], mean_d[indices] = next_count, next_b, next_d
                opaque = obs.known_opaque[screen][eligible]
                transparent = obs.known_transparent[screen][eligible]
                label_count[indices] += opaque | transparent
                opaque_count[indices] += opaque
        metadata.append(dict(source_id=int(obs.source_id), visible_pixels=int(obs.unoccluded.sum()),
                             fitted_pixels=fitted, excluded_partial_exterior_pixels=0,
                             sampling=dict(method='exact integer translation indexing',
                                           translation_xy=[dx, dy], local_shape=list(shape),
                                           screen_shape=[sh, sw], border='constant_zero', source_dtype='float32')))
        del obs
    if not source_ids or not count.any():
        raise ValueError('no unoccluded observations intersect the canonical canvas')

    variance_b = np.maximum(variance_b, 0)
    variance_d = np.maximum(variance_d, 0)
    weight = float(config.opacity_weight) ** 2
    label_weight, opaque_weight = weight * label_count, weight * opaque_count
    information = variance_b + label_weight
    center = np.sum(count[:, None] * mean_b, axis=0) / count.sum()
    observability, ratio = _block_observability(count, mean_b, variance_b, label_weight, center)
    supported = ((count >= config.minimum_views) & (information > 1e-12)
                 & (ratio >= config.local_information_ratio))

    zero, one = np.zeros(size), np.ones(size)
    g0 = _derivative(zero, mean_b, mean_d, count, information, covariance, opaque_weight)
    g1 = _derivative(one, mean_b, mean_d, count, information, covariance, opaque_weight)
    alpha = np.where((g0 < 0) & (g1 <= 0), 1., 0.)
    interior = np.flatnonzero((g0 < 0) & (g1 > 0))
    low, high = np.zeros(len(interior)), np.ones(len(interior))
    args = (mean_b[interior], mean_d[interior], count[interior], information[interior],
            covariance[interior], opaque_weight[interior])
    target_width, iterations = min(float(config.tolerance), 1e-10), 0
    for _ in range(min(int(config.iterations), 52)):
        if not len(interior) or float((high - low).max()) <= target_width:
            break
        middle = (low + high) / 2
        gradient = _derivative(middle, *args)
        low = np.where(gradient < 0, middle, low)
        high = np.where(gradient >= 0, middle, high)
        iterations += 1
    alpha[interior] = (low + high) / 2
    interval = float((high - low).max()) if len(interior) else 0.
    colors = np.clip(mean_d + mean_b * alpha[:, None], 0, alpha[:, None])
    centered_color = colors - mean_b * alpha[:, None]
    sse_per_pixel = (count * np.sum((centered_color - mean_d) ** 2, axis=1)
                     + alpha ** 2 * variance_b + 2 * alpha * covariance + variance_d
                     + label_weight * alpha ** 2 - 2 * opaque_weight * alpha + opaque_weight)
    equations = int(3 * count.sum() + label_count.sum())
    sse = float(np.maximum(sse_per_pixel, 0).sum())
    gradient = _derivative(alpha, mean_b, mean_d, count, information, covariance, opaque_weight)
    kkt = np.where(alpha == 0, np.minimum(gradient, 0),
                   np.where(alpha == 1, np.maximum(gradient, 0), gradient))
    kkt /= np.maximum(count + label_weight, 1)
    solver = dict(
        method='streaming sufficient statistics; exact color elimination and scalar alpha bisection',
        iterations=iterations, converged=interval <= target_width,
        alpha_interval_maximum=interval, alpha_interval_tolerance=target_width,
        stationarity_rms=float(np.sqrt(np.mean(kkt ** 2))),
        stationarity_maximum=float(np.abs(kkt).max()),
        equation_rms=math.sqrt(sse / equations), equation_squared_error=sse, equation_maximum=None,
        equation_units='normalized 0..1 BGR equations plus weighted opacity equations',
        residual_scope='SSE from sufficient statistics; individual maximum requires replay and is unavailable',
        final_spatial_regularization=0., warm_start_diagonal=0.,
        unused_config_fields=['rho', 'cg_iterations'],
        retained_source_images=0,
        sufficient_statistics_bytes=int(count.nbytes + mean_b.nbytes + mean_d.nbytes
                                        + variance_b.nbytes + variance_d.nbytes + covariance.nbytes
                                        + label_count.nbytes + opaque_count.nbytes))
    report = dict(
        drawing_id=identity, source_ids=[item['source_id'] for item in metadata], shape=list(shape),
        equations=equations, unknowns=4 * size, supplied_opacity_equations=int(label_count.sum()),
        observations=metadata, solver=solver, global_observability=observability,
        supported_pixels=int(supported.sum()), never_observed_pixels=int((count == 0).sum()),
        locally_ambiguous_pixels=int(((count > 0) & ~supported).sum()), background_center=center.tolist(),
        support_semantics='coverage and local color/opacity information; global independent-block rank checked separately',
        noise_policy='signal estimate only; input grain is not treated as known clean artwork or restored',
        limitations=['Background, visibility, drawing identities and exact integer translations are supplied.',
                     'Only ordinary alpha-over composition is modeled; no additive or colored transmission.',
                     'Fractional translations, rotation, scale, shear and near-integer transforms are rejected.',
                     'Global mean centering replaces the general solver median for bounded streaming memory.',
                     'Block rank and numerical minimization do not establish source-model correctness.',
                     'Independent held-out reconstruction and eventual grain restoration remain necessary.'])
    return InverseDrawing(identity, _readonly((colors * 255).reshape(*shape, 3), np.float32),
                          _readonly(alpha.reshape(shape), np.float32), _readonly(supported.reshape(shape)),
                          _readonly(count.reshape(shape)), _readonly(ratio.reshape(shape)), outside_known, report)
