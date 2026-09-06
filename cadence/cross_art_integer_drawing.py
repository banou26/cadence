"""Experimental per-texel alias prior across two supplied drawing identities.

Independent physical GLS fits remain the baseline. A shared P/alpha candidate
uses all original equations, but only replaces texels whose separate source
costs pass a declared budget. Passing does NOT establish unchanged artwork:
camouflaged redraws can satisfy the same observations and fail in new contexts.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json

import numpy as np

from .covariance_integer_drawing import CovarianceIntegerConfig, _precision, fit_covariance_integer_drawing
from .drawing_recovery import _shape
from .integer_drawing import _translation
from .inverse_drawing import CompositeObservation, InverseConfig, _readonly


@dataclass(frozen=True)
class CrossArtAliasConfig:
    minimum_views: int = 3
    noise_energy_factor: float = .25

    def __post_init__(self):
        if (not isinstance(self.minimum_views, (int, np.integer)) or isinstance(self.minimum_views, bool)
                or self.minimum_views < 3 or isinstance(self.noise_energy_factor, (bool, np.bool_))
                or not np.isfinite(self.noise_energy_factor) or self.noise_energy_factor < 0):
            raise ValueError('at least three views and a finite nonnegative noise-energy factor required')
        object.__setattr__(self, 'minimum_views', int(self.minimum_views))
        object.__setattr__(self, 'noise_energy_factor', float(self.noise_energy_factor))


@dataclass(frozen=True)
class CrossArtDrawings:
    drawings: dict
    alias_mask: np.ndarray
    diagnostics: dict
    report: dict
    baseline_drawings: dict
    joint_drawing: object


REASONS = dict(insufficient_per_drawing_views=1, unsupported_independent=2,
               unsupported_joint=4, first_drawing_cost=8, second_drawing_cost=16,
               unconverged_candidate=32, zero_noise_bypass=64)


def _fingerprint(observation):
    metadata = dict(source_id=int(observation.source_id), drawing_id=observation.drawing_id,
                    time=float(observation.time))
    h = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    for name in ('image', 'background', 'local_to_screen', 'unoccluded', 'known_opaque', 'known_transparent'):
        array = getattr(observation, name)
        h.update(name.encode())
        h.update(str(array.dtype).encode())
        h.update(np.asarray(array.shape, np.int64).tobytes())
        h.update(array.tobytes())
    return h.hexdigest()


class _Statistics:
    def __init__(self, shape, identities, precision):
        self.shape, self.identities, self.precision = shape, identities, precision
        self.count = np.zeros((2, *shape), np.int64)
        self.mean_b = np.zeros((2, *shape, 3))
        self.mean_d = np.zeros_like(self.mean_b)
        self.variance_b = np.zeros((2, *shape))
        self.variance_d = np.zeros_like(self.variance_b)
        self.covariance = np.zeros_like(self.variance_b)

    def add(self, observation):
        identity = self.identities.index(observation.drawing_id)
        dx, dy = _translation(observation.local_to_screen)
        sh, sw = observation.image.shape[:2]
        h, w = self.shape
        x0, x1, y0, y1 = max(0, -dx), min(w, sw-dx), max(0, -dy), min(h, sh-dy)
        if x0 >= x1 or y0 >= y1:
            return
        screen = np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
        visible = observation.unoccluded[screen]
        yy, xx = np.nonzero(visible)
        selected = identity, yy+y0, xx+x0
        below = observation.background[screen][visible].astype(np.float64)
        delta = observation.image[screen][visible].astype(np.float64)-below
        count = self.count[selected]+1
        db, dd = below-self.mean_b[selected], delta-self.mean_d[selected]
        mean_b, mean_d = self.mean_b[selected]+db/count[:, None], self.mean_d[selected]+dd/count[:, None]
        self.variance_b[selected] += np.einsum('ni,ij,nj->n', db, self.precision, below-mean_b)
        self.variance_d[selected] += np.einsum('ni,ij,nj->n', dd, self.precision, delta-mean_d)
        self.covariance[selected] += np.einsum('ni,ij,nj->n', db, self.precision, delta-mean_d)
        self.count[selected], self.mean_b[selected], self.mean_d[selected] = count, mean_b, mean_d

    def cost(self, drawing, identity):
        p, a = drawing.premultiplied.astype(np.float64), drawing.alpha.astype(np.float64)
        count, mb, md = self.count[identity], self.mean_b[identity], self.mean_d[identity]
        residual = p-a[..., None]*mb-md
        first = count*np.einsum('...i,ij,...j->...', residual, self.precision, residual)
        second = a*a*self.variance_b[identity]
        third = 2*a*self.covariance[identity]
        fourth = self.variance_d[identity]
        cost = first+second+third+fourth
        # Bound arithmetic cancellation at the input/color scale, separately from
        # the empirical noise budget. This is not float32 source uncertainty.
        magnitude = np.abs(p)+np.abs(a[..., None]*mb)+np.abs(md)
        scale = (count*np.einsum('...i,ij,...j->...', magnitude, np.abs(self.precision), magnitude)
                 + np.abs(second)+np.abs(third)+np.abs(fourth))
        roundoff = 128*np.finfo(np.float64).eps*np.maximum(count, 1)*scale
        if np.any(cost < -roundoff):
            raise RuntimeError('negative centered GLS cost exceeds roundoff allowance')
        return np.maximum(cost, 0), roundoff


def _select(baselines, joint, diagnostics, base_report, settings):
    shape = next(iter(baselines.values())).alpha.shape
    identities = tuple(baselines)
    report = deepcopy(base_report)
    report['config'] = asdict(settings)
    report['reason_bits'] = REASONS
    count = diagnostics['count']
    if joint is None:
        reasons = np.full(shape, REASONS['zero_noise_bypass'], np.uint8)
        report.update(aliased_pixels=0, zero_noise_bypass=True, per_drawing={},
                      reason_pixel_counts={'zero_noise_bypass': int(np.prod(shape))})
        return CrossArtDrawings(dict(baselines), _readonly(np.zeros(shape, bool)),
            dict(diagnostics, reason_code=_readonly(reasons)), report, baselines, None)
    reasons = np.zeros(shape, np.uint8)
    reasons[np.any(count < settings.minimum_views, axis=0)] |= REASONS['insufficient_per_drawing_views']
    reasons[~np.logical_and.reduce([baselines[key].supported for key in identities])] |= REASONS['unsupported_independent']
    reasons[~joint.supported] |= REASONS['unsupported_joint']
    if not (joint.report['solver']['converged'] and all(d.report['solver']['converged'] for d in baselines.values())):
        reasons |= REASONS['unconverged_candidate']
    budget = settings.noise_energy_factor*diagnostics['noise_energy']
    increase = diagnostics['joint_sse']-diagnostics['independent_sse']
    for index, reason in enumerate(('first_drawing_cost', 'second_drawing_cost')):
        reasons[increase[index] > budget[index]+diagnostics['roundoff'][index]] |= REASONS[reason]
    alias = reasons == 0
    drawings, summaries = {}, {}
    for index, identity in enumerate(identities):
        original = baselines[identity]
        changed_p = original.premultiplied.copy()
        changed_a = original.alpha.copy()
        changed_p[alias], changed_a[alias] = joint.premultiplied[alias], joint.alpha[alias]
        selected_cost = np.where(alias, diagnostics['joint_sse'][index], diagnostics['independent_sse'][index])
        accepted_increase = increase[index][alias]
        summaries[identity] = dict(aliased_pixels=int(alias.sum()),
            accepted_cost_increase_sum=float(accepted_increase.sum()),
            accepted_cost_increase_maximum=float(accepted_increase.max()) if alias.any() else None,
            accepted_noise_budget_sum=float(budget[index][alias].sum()),
            accepted_roundoff_sum=float(diagnostics['roundoff'][index][alias].sum()),
            independent_sse_code_squared=float(diagnostics['independent_sse'][index].sum()),
            selected_sse_code_squared=float(selected_cost.sum()),
            cost_rejected_pixels=int(np.count_nonzero(increase[index] > budget[index]+diagnostics['roundoff'][index])))
        own_report = deepcopy(original.report)
        own_report['independent_solver'] = deepcopy(original.report['solver'])
        own_report['solver'] = dict(method='declared per-texel selection of independent and shared constrained GLS candidates',
            converged=bool(original.report['solver']['converged'] and joint.report['solver']['converged']),
            candidate_optimization_converged=bool(original.report['solver']['converged'] and joint.report['solver']['converged']),
            is_original_per_drawing_objective_minimizer=False,
            stationarity_maximum=None, stationarity_tolerance=None,
            equation_squared_error=float(selected_cost.sum()/255**2),
            equation_units='normalized full weighted BGR SSE, not half SSE',
            warning='candidate convergence does not certify the alias prior or selected per-art optimality')
        own_report['cross_art_alias'] = dict(config=asdict(settings), identities=list(identities),
            shared_canonical_frame='supplied same canonical canvas/pixel coordinates across redraws; not inferred',
            observed_support_promoted=False, source_cost_is_identity_certificate=False,
            **summaries[identity])
        own_report['limitations'] += report['limitations']
        drawings[identity] = replace(original, premultiplied=_readonly(changed_p), alpha=_readonly(changed_a), report=own_report)
    report.update(aliased_pixels=int(alias.sum()), zero_noise_bypass=False, per_drawing=summaries,
        reason_pixel_counts={name: int(np.count_nonzero(reasons & code)) for name, code in REASONS.items()},
        joint_solver_converged=bool(joint.report['solver']['converged']))
    return CrossArtDrawings(drawings, _readonly(alias), dict(diagnostics, reason_code=_readonly(reasons),
        budget=_readonly(budget), increase=_readonly(increase)), report, baselines, joint)


def with_alias_budget(result, *, noise_energy_factor):
    """Re-evaluate a declared budget using the identical fitted candidates/costs."""
    if not isinstance(result, CrossArtDrawings):
        raise ValueError('CrossArtDrawings result required')
    settings = CrossArtAliasConfig(result.report['config']['minimum_views'], noise_energy_factor)
    return _select(result.baseline_drawings, result.joint_drawing, result.diagnostics, result.report, settings)


def fit_cross_art_integer_drawings(observation_factory, shape, *, drawing_ids=('a', 'b'),
        noise_calibration, config=None, covariance_config=None, alias_config=None, outside_known=False):
    """Fit two original IDs and an explicit same-canonical-pixel alias hypothesis.

    The callable must replay the same chronological CompositeObservation stream.
    Three bounded passes retain statistics/hashes, never source image sequences.
    Registration must be pure exact integer translation into a supplied common
    canonical canvas. The transform can vary with time; cross-art canonical
    correspondence is an external assumption, not validated by a low residual.
    No opacity seeds, temporal averaging, support promotion or redraw retiming.
    Calibration must declare a source-ID partition containing every replayed
    input. This validates partition membership, not the calibration's contents.
    """
    shape = _shape(shape)
    identities = tuple(drawing_ids)
    config = InverseConfig() if config is None else config
    covariance_config = CovarianceIntegerConfig() if covariance_config is None else covariance_config
    settings = CrossArtAliasConfig() if alias_config is None else alias_config
    if (not callable(observation_factory) or len(identities) != 2 or len(set(identities)) != 2
            or any(not isinstance(identity, str) or not identity for identity in identities)
            or not isinstance(config, InverseConfig) or not isinstance(covariance_config, CovarianceIntegerConfig)
            or not isinstance(settings, CrossArtAliasConfig) or not isinstance(outside_known, bool)):
        raise ValueError('repeatable stream, exactly two IDs and valid inverse/alias configuration required')
    precision, metric = _precision(noise_calibration, covariance_config)
    calibration_ids = (noise_calibration.diagnostics.get('source_ids')
                       if isinstance(noise_calibration.diagnostics, dict) else None)
    if (not isinstance(calibration_ids, (list, tuple)) or not calibration_ids
            or any(not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
                   or value < 0 for value in calibration_ids)):
        raise ValueError('calibration must declare a nonempty source_ids partition of nonnegative integers')
    calibration_ids = tuple(int(value) for value in calibration_ids)
    if len(set(calibration_ids)) != len(calibration_ids):
        raise ValueError('calibration source_ids partition must not contain duplicate IDs')
    calibration_id_set = set(calibration_ids)
    fingerprint = None
    pass_count = 0

    def checked_stream():
        nonlocal fingerprint, pass_count
        hashes, previous_id, previous_time, screen_shape = [], -1, -np.inf, None
        seen = set()
        for observation in observation_factory():
            if not isinstance(observation, CompositeObservation) or observation.drawing_id not in identities:
                raise ValueError('only declared CompositeObservation drawing IDs are accepted')
            if int(observation.source_id) not in calibration_id_set:
                raise ValueError('source ID is outside the declared calibration partition')
            if observation.source_id <= previous_id or observation.time <= previous_time:
                raise ValueError('source IDs and times must be distinct and chronological')
            _translation(observation.local_to_screen)
            if np.any(observation.known_opaque) or np.any(observation.known_transparent):
                raise ValueError('this alias experiment does not accept supplied opacity seeds')
            if screen_shape is not None and observation.image.shape[:2] != screen_shape:
                raise ValueError('screen geometry must have one shape across identities')
            screen_shape = observation.image.shape[:2]
            previous_id, previous_time = observation.source_id, observation.time
            seen.add(observation.drawing_id)
            row = dict(source_id=int(observation.source_id), drawing_id=observation.drawing_id,
                       sha256=_fingerprint(observation))
            if fingerprint is not None and (len(hashes) >= len(fingerprint) or row != fingerprint[len(hashes)]):
                raise ValueError('source image, identity, geometry or ordering changed between passes')
            hashes.append(row)
            yield observation
            del observation
        if seen != set(identities) or not hashes or (fingerprint is not None and hashes != fingerprint):
            raise ValueError('every replay must contain both IDs and exactly the same original observations')
        if fingerprint is None:
            fingerprint = hashes
        pass_count += 1

    baselines = {}
    for identity in identities:
        baselines[identity] = fit_covariance_integer_drawing(
            (observation for observation in checked_stream() if observation.drawing_id == identity), shape,
            noise_calibration=noise_calibration, config=config, covariance_config=covariance_config,
            outside_known=outside_known)
    base_report = dict(status='complete', method='experimental cross-art same-canonical-pixel hypothesis',
        identities=list(identities), canonical_shape=list(shape), input_source_fingerprints=fingerprint,
        calibration_source_ids=list(calibration_ids),
        calibration_binding='all replayed source IDs are contained in the declared calibration partition; calibration pixel provenance remains supplied',
        shared_canonical_frame='supplied identical canonical pixel coordinates across drawing IDs; correspondence is not inferred',
        unchanged_support=True, input_pixels_changed=False, drawing_exposure_timing_changed=False,
        independent_sample_count=None, statistical_identity_certificate=False,
        precision=precision.tolist(), covariance_metric=metric,
        cost_units='full GLS BGR squared error in 0..255 code values',
        budget_rule='each original ID: joint_SSE-independent_SSE <= factor*n_ID*trace(W*C) + separately reported float64 roundoff',
        roundoff_rule='sum of candidate128*eps64*max(n_ID,1)*absolute expanded quadratic scale',
        expected_noise_energy_role='deterministic sum of marginal covariance energies, not confidence or independent samples',
        limitations=[
            'Sharing P/alpha across redraw IDs is an explicit artwork alias prior, not measured identity.',
            'Low source-cost increase can accept a camouflaged real redraw and corrupt unseen contexts.',
            'Same canonical coordinates across drawings are supplied, not recovered from RGB or motion.',
            'No observations are excluded for residual disagreement, and no opacity seeds are supplied.',
            'Independent support/count/information/rank metadata remain unchanged; support is never promoted.',
            'Candidate solver convergence does not certify the selected per-art objective or the alias hypothesis.',
            'The known canonical exterior and clean background/occlusion inputs remain conditional assumptions.'])
    covariance = np.asarray(noise_calibration.bgr_covariance, np.float64)
    if np.array_equal(covariance, np.zeros((3, 3))):
        base_report['source_replay_passes'] = pass_count
        return _select(baselines, None, dict(count=_readonly(np.stack([baselines[key].observation_count for key in identities]))),
                       base_report, settings)
    statistics = _Statistics(shape, identities, precision)

    def shared_stream():
        for observation in checked_stream():
            statistics.add(observation)
            yield replace(observation, drawing_id='shared-art-alias-hypothesis')
            del observation

    joint = fit_covariance_integer_drawing(shared_stream(), shape, noise_calibration=noise_calibration,
        config=config, covariance_config=covariance_config, outside_known=outside_known)
    independent_cost, shared_cost, roundoff = [], [], []
    for index, identity in enumerate(identities):
        if not np.array_equal(statistics.count[index], baselines[identity].observation_count):
            raise RuntimeError('independent and replayed visibility counts disagree')
        baseline_value, baseline_roundoff = statistics.cost(baselines[identity], index)
        joint_value, joint_roundoff = statistics.cost(joint, index)
        independent_cost.append(baseline_value)
        shared_cost.append(joint_value)
        roundoff.append(baseline_roundoff+joint_roundoff)
    base_report.update(source_replay_passes=pass_count, retained_source_images=0,
        joint_drawing_id=joint.drawing_id,
        independent_candidate_convergence={key: bool(value.report['solver']['converged']) for key, value in baselines.items()})
    diagnostics = dict(count=_readonly(statistics.count), independent_sse=_readonly(np.stack(independent_cost)),
        joint_sse=_readonly(np.stack(shared_cost)), roundoff=_readonly(np.stack(roundoff)),
        noise_energy=_readonly(statistics.count*np.trace(precision @ covariance)))
    return _select(baselines, joint, diagnostics, base_report, settings)
