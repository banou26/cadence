"""Training-only local constant-foreground-color proposals over a GLS baseline.

The deterministic cost allowance is a modeling prior, not a statistical
confidence interval. Donor selection, color clustering and recipient membership
use only the supplied training equations. No raw composite-color affinity,
opacity seeds, support expansion, source filtering or grain restoration is used.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace

import numpy as np

from .covariance_integer_drawing import (CovarianceIntegerConfig, _precision,
    _solve_blocks, fit_covariance_integer_drawing)
from .drawing_recovery import _shape
from .foreground_cohort_clustering import clusters as _clusters
from .integer_drawing import _translation
from .inverse_drawing import CompositeObservation, InverseConfig, _readonly


@dataclass(frozen=True)
class ForegroundCohortConfig:
    radius: int = 8
    minimum_views: int = 4
    minimum_donors: int = 3
    allowance_factor: float = .25
    donor_alpha_lower_bound: float = .5
    maximum_color_radius: float = 8.
    maximum_cluster_diameter: float = 8.
    minimum_noise_sigma: float = 1e-6
    maximum_pixels: int = 16384

    def __post_init__(self):
        for name in ('radius', 'minimum_views', 'minimum_donors', 'maximum_pixels'):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 1:
                raise ValueError('cohort integer limits must be positive')
            object.__setattr__(self, name, int(value))
        for name in ('allowance_factor', 'maximum_color_radius', 'maximum_cluster_diameter', 'minimum_noise_sigma'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
                raise ValueError('cohort cost and color limits must be positive finite values')
            object.__setattr__(self, name, float(value))
        if (isinstance(self.donor_alpha_lower_bound, (bool, np.bool_))
                or not np.isfinite(self.donor_alpha_lower_bound) or not 0 < self.donor_alpha_lower_bound < 1):
            raise ValueError('donor alpha lower bound must be between zero and one')
        object.__setattr__(self, 'donor_alpha_lower_bound', float(self.donor_alpha_lower_bound))


def _cost(alpha, color, count, mean_b, mean_d, variance_b, variance_d, covariance, precision):
    residual = color - alpha[..., None] * mean_b - mean_d
    return np.maximum(count * np.einsum('...i,ij,...j->...', residual, precision, residual)
        + alpha ** 2 * variance_b + 2 * alpha * covariance + variance_d, 0)


def _profile_color(color, count, mean_b, mean_d, variance_b, variance_d, covariance, precision):
    """Exact independent alpha minima for a fixed physical foreground BGR."""
    difference = color - mean_b
    curvature = count * np.einsum('...i,ij,...j->...', difference, precision, difference) + variance_b
    numerator = count * np.einsum('...i,ij,...j->...', difference, precision, mean_d) - covariance
    alpha = np.clip(np.divide(numerator, curvature, out=np.zeros_like(curvature), where=curvature > 0), 0, 1)
    loss = _cost(alpha, alpha[..., None] * color, count, mean_b, mean_d,
                 variance_b, variance_d, covariance, precision)
    return alpha, loss, curvature


def _half_sse_gap(alpha, color, count, mean_b, mean_d, variance_b, covariance, precision):
    """Frank-Wolfe half-SSE gap over 0<=P<=255*alpha, 0<=alpha<=1."""
    residual = color - alpha[:, None] * mean_b - mean_d
    gp = count[:, None] * (residual @ precision)
    ga = -(gp * mean_b).sum(axis=1) + alpha * variance_b + covariance
    minimum_vertex = np.minimum(0, ga + 255 * np.minimum(gp, 0).sum(axis=1))
    return np.maximum((gp * color).sum(axis=1) + ga * alpha - minimum_vertex, 0)


def _cost_roundoff_scale(alpha, color, count, mean_b, mean_d, variance_b, variance_d, covariance, precision):
    """A scale-aware floating arithmetic allowance, separate from model cost."""
    magnitude = np.abs(color) + abs(alpha) * np.abs(mean_b) + np.abs(mean_d)
    scale = count * np.einsum('i,ij,j->', magnitude, np.abs(precision), magnitude)
    scale += alpha ** 2 * variance_b + 2 * abs(alpha * covariance) + variance_d
    return float(64 * np.finfo(np.float64).eps * float(scale))


def _color_envelopes(alpha, color, count, mean_b, variance_b, precision, allowance):
    """Conservative ratio bounds from the original convex P/alpha quadratic.

    For any feasible cost increase <=tau, |delta alpha|<=sqrt(tau/V_B).
    The linear numerator delta P_c-F_c*delta alpha has squared radius
    tau*(W^-1_cc/n+(mean B_c-F_c)^2/V_B). Division by the positive lower
    alpha gives a color bound. This is a deterministic model allowance, not
    a probability statement about the original artwork or correlated noise.
    """
    alpha_radius = np.full_like(alpha, np.inf)
    np.sqrt(np.divide(allowance, variance_b, out=np.full_like(alpha, np.inf), where=variance_b > 1e-12),
            out=alpha_radius)
    lower = alpha - alpha_radius
    inverse_diagonal = np.diag(np.linalg.inv(precision))
    numerator = np.full_like(mean_b, np.inf)
    measured = (count > 0) & (variance_b > 1e-12)
    numerator[measured] = allowance[measured, None] * (inverse_diagonal / count[measured, None]
        + (mean_b[measured] - color[measured]) ** 2 / variance_b[measured, None])
    radius = np.divide(np.sqrt(numerator), lower[:, None], out=np.full_like(mean_b, np.inf),
                       where=lower[:, None] > 0)
    return lower, radius


def _clusters_reference(indices, colors, radii, settings):
    """Seed every donor; do not discard valid overlapping color hypotheses.

    This is a declared finite hypothesis pool, not enumeration of every possible
    constant foreground color. Combined clusters merge only if their entire
    donor set still satisfies the complete-link bounds and common envelope.
    """
    def description(members):
        values, radius = colors[members], radii[members]
        low, high = values.min(axis=0), values.max(axis=0)
        lower, upper = (values - radius).max(axis=0), (values + radius).min(axis=0)
        if np.any(high - low > settings.maximum_cluster_diameter) or np.any(lower > upper):
            return None
        return dict(members=members, lower=lower, upper=upper)
    if len(indices) < settings.minimum_donors:
        return []
    combined = description(list(map(int, indices)))
    if combined is not None:
        clusters = [combined]
    else:
        clusters, seen = [], set()
        all_colors, all_radii = colors[indices], radii[indices]
        for seed in indices:
            pairwise = (np.all(np.abs(all_colors - colors[seed]) <= settings.maximum_cluster_diameter, axis=1)
                & np.all(np.maximum(all_colors - all_radii, colors[seed] - radii[seed])
                         <= np.minimum(all_colors + all_radii, colors[seed] + radii[seed]), axis=1))
            possible = indices[pairwise]
            if len(possible) < settings.minimum_donors:
                continue
            if description(list(map(int, possible))) is not None:
                members = list(map(int, possible))
            else:
                members = [int(seed)]
                for index in possible:
                    if index != seed and description(members + [int(index)]) is not None:
                        members.append(int(index))
            members.sort()
            key = tuple(members)
            if len(members) < settings.minimum_donors or key in seen:
                continue
            seen.add(key)
            candidate = description(members)
            for position, cluster in enumerate(clusters):
                merged = description(sorted(set(members) | set(cluster['members'])))
                if merged is not None:
                    clusters[position] = merged
                    break
            else:
                clusters.append(candidate)
    return [dict(color=np.clip(np.median(colors[cluster['members']], axis=0),
                               np.maximum(cluster['lower'], 0), np.minimum(cluster['upper'], 255)),
                 members=cluster['members']) for cluster in clusters]


def fit_foreground_cohort_integer_drawing(observations, shape, *, noise_calibration,
                                         config=None, cohort_config=None, outside_known=False):
    """Apply uniquely supported local donor-color hypotheses to a GLS baseline.

    The source objective is sum((P-alpha*B-(I-B)).T W (...)), in code-value
    units. W is the existing trace-three calibrated covariance precision. Each
    pixel's cost allowance is factor*n*trace(W*C), with measured C and no
    effective-independent-sample interpretation. Candidate F is a donor-cluster
    median, not a jointly optimized or ground-truth foreground color.
    """
    try:
        shape = _shape(shape)
    except TypeError as error:
        raise ValueError('positive integer canvas shape required') from error
    settings = ForegroundCohortConfig() if cohort_config is None else cohort_config
    config = InverseConfig() if config is None else config
    if not isinstance(settings, ForegroundCohortConfig) or not isinstance(config, InverseConfig):
        raise ValueError('valid cohort and inverse configuration required')
    size = int(np.prod(shape))
    if size > settings.maximum_pixels:
        raise ValueError('foreground cohort prototype exceeds maximum_pixels')
    covariance_config = CovarianceIntegerConfig()
    precision, _ = _precision(noise_calibration, covariance_config)
    calibration_ids = tuple(noise_calibration.diagnostics.get('source_ids', ()))
    count = np.zeros(size, np.int64)
    mean_b, mean_d = np.zeros((size, 3)), np.zeros((size, 3))
    variance_b, variance_d, covariance = np.zeros(size), np.zeros(size), np.zeros(size)
    consumed = []

    def accumulated():
        for observation in observations:
            if not isinstance(observation, CompositeObservation):
                raise ValueError('CompositeObservation inputs required')
            if (observation.source_id not in calibration_ids
                    or (consumed and observation.source_id <= consumed[-1])):
                raise ValueError('chronological source IDs must belong to the calibration training partition')
            if observation.known_opaque.any() or observation.known_transparent.any():
                raise ValueError('foreground cohort prototype does not accept supplied opacity seeds')
            consumed.append(int(observation.source_id))
            dx, dy = _translation(observation.local_to_screen)
            sh, sw = observation.image.shape[:2]
            x0, x1, y0, y1 = max(0, -dx), min(shape[1], sw - dx), max(0, -dy), min(shape[0], sh - dy)
            if x0 < x1 and y0 < y1:
                screen = np.s_[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
                visible = observation.unoccluded[screen]
                yy, xx = np.nonzero(visible)
                indices = (yy + y0) * shape[1] + xx + x0
                b = observation.background[screen][visible].astype(float)
                d = observation.image[screen][visible].astype(float) - b
                next_count = count[indices] + 1
                db, dd = b - mean_b[indices], d - mean_d[indices]
                next_b, next_d = mean_b[indices] + db / next_count[:, None], mean_d[indices] + dd / next_count[:, None]
                variance_b[indices] += np.einsum('ni,ij,nj->n', db, precision, b - next_b)
                variance_d[indices] += np.einsum('ni,ij,nj->n', dd, precision, d - next_d)
                covariance[indices] += np.einsum('ni,ij,nj->n', db, precision, d - next_d)
                count[indices], mean_b[indices], mean_d[indices] = next_count, next_b, next_d
            yield observation

    baseline = fit_covariance_integer_drawing(accumulated(), shape, noise_calibration=noise_calibration,
        config=config, covariance_config=covariance_config, outside_known=outside_known)
    report = deepcopy(baseline.report)
    prior = dict(config=asdict(settings), covariance_config=asdict(covariance_config),
        source_ids=consumed, input_provenance='training-only original RGB/B/visibility/identity/integer geometry',
        explicit_prior=True, data_metric='unchanged calibrated covariance GLS baseline',
        allowance='tau=.25*n*trace(W*C) at defaults, code-value SSE; deterministic model allowance, not confidence',
        donor_envelope='original convex P/alpha quadratic-cost ratio bound; not a normalized-rank certificate',
        candidate='median nearby donor F with overlapping envelopes and bounded full per-channel (L-infinity) color diameter',
        membership='unique generated donor-color hypothesis satisfying original per-pixel profiled-alpha SSE allowance',
        source_filtering=False, support_expansion=False, independent_sample_count=None,
        target_truth_used=False, opacity_seeds_used=False, grain_restored=False,
        donor_count=0, modified_pixels=0, reason_counts={}, active=False)
    report['foreground_cohort_prior'] = prior
    report['cohort_baseline_solver'] = deepcopy(baseline.report['solver'])
    report['limitations'] += [
        'The shared foreground-color cohort is an explicit prior, not measured target artwork.',
        'Cost allowances do not supply statistical confidence for correlated noise.',
        'Unique low-contrast or background-matching details can remain indistinguishable; no universal retention guarantee.',
        'No candidate or ambiguous colors retain singleton GLS estimates, including their existing errors.',
        'Unknown support and the original unweighted rank diagnostic remain unchanged.']
    if noise_calibration.pooled_sigma < settings.minimum_noise_sigma:
        prior['reason'] = 'near-zero calibrated noise: baseline arrays and solver certificate reused exactly'
        return replace(baseline, report=report)
    if not baseline.report['solver']['converged']:
        prior['reason'] = 'unconverged baseline: no cohort proposals applied'
        return replace(baseline, report=report)

    variance_b, variance_d = np.maximum(variance_b, 0), np.maximum(variance_d, 0)
    zeros = np.zeros(size)
    alpha, colors, normalized_loss = _solve_blocks(count, mean_b / 255., mean_d / 255.,
        variance_b / 255. ** 2, variance_d / 255. ** 2, covariance / 255. ** 2, zeros, zeros, precision)
    p = colors * 255.
    base_loss = normalized_loss * 255. ** 2
    foreground = np.divide(p, alpha[:, None], out=np.zeros_like(p), where=alpha[:, None] > 0)
    noise_energy = max(float(np.trace(precision @ noise_calibration.bgr_covariance)), 0)
    allowance = settings.allowance_factor * count * noise_energy
    gaps = _half_sse_gap(alpha, p, count, mean_b, mean_d, variance_b, covariance, precision)
    lower, radii = _color_envelopes(alpha, foreground, count, mean_b, variance_b, precision, allowance + 2 * gaps)
    supported = baseline.supported.ravel()
    donor = (supported & (count >= settings.minimum_views) & (lower > settings.donor_alpha_lower_bound)
             & np.all(radii <= settings.maximum_color_radius, axis=1))
    prior.update(donor_count=int(donor.sum()), noise_energy_per_view=noise_energy,
        donor_indices=np.flatnonzero(donor).tolist(),
        finite_center_half_sse_gap_maximum=float(gaps.max()),
        donor_envelope_numerics='tau+2*half-SSE Frank-Wolfe gap; recipient model budget remains tau',
        cost_roundoff_rule='64*float64_epsilon*absolute source-quadratic evaluation scale, code-SSE units',
        candidate_pool_scope='deterministic every-donor-seeded hypotheses; not all continuous foreground colors')
    output_alpha, output_p = baseline.alpha.ravel().copy(), baseline.premultiplied.reshape(-1, 3).copy()
    codes = dict(unsupported=0, insufficient_information=1, no_candidate=2, rejected_cost=3, ambiguous=4,
                 passed_cost=5, rejected_quantized_cost=6)
    reasons = np.zeros(size, np.uint8)
    log, maximum_stationarity = [], 0.
    donor_map = donor.reshape(shape)
    for index in np.flatnonzero(supported):
        if count[index] < settings.minimum_views:
            reasons[index] = codes['insufficient_information']
            continue
        y, x = divmod(int(index), shape[1])
        y0, y1, x0, x1 = max(0, y - settings.radius), min(shape[0], y + settings.radius + 1), max(0, x - settings.radius), min(shape[1], x + settings.radius + 1)
        yy, xx = np.nonzero(donor_map[y0:y1, x0:x1])
        indices = (yy + y0) * shape[1] + xx + x0
        candidates = _clusters(indices, foreground, radii, settings)
        if not candidates:
            reasons[index] = codes['no_candidate']
            continue
        compatible = []
        for candidate in candidates:
            candidate_alpha, loss, curvature = _profile_color(candidate['color'], count[index:index + 1],
                mean_b[index:index + 1], mean_d[index:index + 1], variance_b[index:index + 1],
                variance_d[index:index + 1], covariance[index:index + 1], precision)
            increase = float(loss[0] - base_loss[index])
            roundoff = _cost_roundoff_scale(float(candidate_alpha[0]), candidate_alpha[0] * candidate['color'],
                count[index], mean_b[index], mean_d[index], variance_b[index], variance_d[index], covariance[index], precision)
            if curvature[0] > 0 and increase <= allowance[index] + roundoff:
                compatible.append(dict(color=candidate['color'], alpha=float(candidate_alpha[0]),
                    cost=float(loss[0]), increase=increase, members=candidate['members'], roundoff=roundoff,
                    curvature=float(curvature[0])))
        if len(compatible) != 1:
            reasons[index] = codes['ambiguous' if compatible else 'rejected_cost']
            continue
        candidate = compatible[0]
        stored_alpha = np.float32(candidate['alpha'])
        stored_p = np.asarray(candidate['alpha'] * candidate['color'], np.float32)
        emitted_cost = float(_cost(np.asarray(float(stored_alpha)), stored_p.astype(float), count[index],
            mean_b[index], mean_d[index], variance_b[index], variance_d[index], covariance[index], precision))
        if emitted_cost - base_loss[index] > allowance[index] + candidate['roundoff']:
            reasons[index] = codes['rejected_quantized_cost']
            continue
        output_alpha[index], output_p[index] = stored_alpha, stored_p
        difference = candidate['color'] - mean_b[index]
        numerator = count[index] * difference @ precision @ mean_d[index] - covariance[index]
        gradient = candidate['curvature'] * candidate['alpha'] - numerator
        projected = (min(gradient, 0) if candidate['alpha'] == 0 else
                     max(gradient, 0) if candidate['alpha'] == 1 else gradient)
        maximum_stationarity = max(maximum_stationarity, abs(float(projected)) / (max(count[index], 1) * 255. ** 2))
        reasons[index] = codes['passed_cost']
        log.append(dict(index=int(index), donor_indices=candidate['members'], foreground=candidate['color'].tolist(),
            baseline_alpha=float(alpha[index]), proposed_alpha=candidate['alpha'],
            baseline_cost=float(base_loss[index]), proposed_cost=candidate['cost'],
            emitted_cost=emitted_cost, emitted_cost_increase=float(emitted_cost - base_loss[index]),
            cost_increase=candidate['increase'], allowance=float(allowance[index]),
            numerical_cost_allowance=candidate['roundoff']))
    changed = ((output_alpha != baseline.alpha.ravel())
               | np.any(output_p != baseline.premultiplied.reshape(-1, 3), axis=1))
    prior.update(active=bool(changed.any()), modified_pixels=int(changed.sum()),
        reason_codes=codes, reason_map=reasons.reshape(shape).tolist(),
        reason_counts={name: int((reasons == code).sum()) for name, code in codes.items()}, recipients=log,
        maximum_reported_cost_increase=max((item['cost_increase'] for item in log), default=0.))
    if not changed.any():
        prior['reason'] = 'no uniquely accepted changed proposal: baseline arrays and solver reused'
        return replace(baseline, report=report)
    final_loss = _cost(output_alpha.astype(float), output_p.astype(float), count, mean_b, mean_d,
                       variance_b, variance_d, covariance, precision)
    report['solver'] = dict(method='deterministic donor-cohort proposals; exact fixed-F independent alpha profiles',
        converged=bool(maximum_stationarity <= covariance_config.stationarity_tolerance),
        iterations=1, global_joint_optimum_claimed=False,
        stationarity_maximum=float(maximum_stationarity), stationarity_tolerance=float(covariance_config.stationarity_tolerance),
        stationarity_scope='normalized projected half-SSE alpha gradient for fixed candidate F, before float32 storage',
        convergence_scope='analytic scalar alpha minima for fixed donor-color proposals; no global cohort optimum claimed',
        equation_squared_error=float(final_loss.sum() / 255. ** 2),
        equation_rms=float(np.sqrt(final_loss.sum() / (255. ** 2 * report['equations']))),
        equation_units='normalized BGR covariance-weighted source residuals',
        equation_maximum=None, retained_source_images=0)
    return replace(baseline, alpha=_readonly(output_alpha.reshape(shape)),
        premultiplied=_readonly(output_p.reshape(*shape, 3)), report=report)
