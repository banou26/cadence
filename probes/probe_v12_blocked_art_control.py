"""Bounded diagnostic of time-blocked art-fit prediction, not a drawing fitter.

The supplied conditioning and metric are frozen full-input preprocessing. This
is not untouched validation of conditioning, independent folds, an opacity
certificate, or permission to override the original source-cost constraints.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

from cadence.conditioned_drawing import ConditionedDrawingResult
from cadence.covariance_integer_drawing import _solve_blocks
from cadence.integer_drawing import _translation
from cadence.inverse_drawing import CompositeObservation, _readonly
from cadence.occupancy_graph import _fingerprint, _opaque_colors


@dataclass(frozen=True)
class BlockedProfileConfig:
    minimum_train_views: int = 4
    minimum_holdout_views: int = 2
    maximum_sources: int = 63
    maximum_pixels: int = 4096
    comparison_energy_factor: float = .05

    def __post_init__(self):
        for name in ('minimum_train_views', 'minimum_holdout_views', 'maximum_sources', 'maximum_pixels'):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(name+' must be a positive integer')
            object.__setattr__(self, name, int(value))
        value = self.comparison_energy_factor
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 0:
            raise ValueError('finite nonnegative comparison energy factor required')
        object.__setattr__(self, 'comparison_energy_factor', float(value))


@dataclass(frozen=True)
class BlockedProfileResult:
    diagnostics: dict
    report: dict


def _moments(b, d, visible, energy, indices, precision):
    b, d, visible, energy = b[indices], d[indices], visible[indices], energy[indices]
    count = visible.sum(axis=0)
    mean_b = (b*visible[..., None]).sum(axis=0)/np.maximum(count, 1)[..., None]
    mean_d = (d*visible[..., None]).sum(axis=0)/np.maximum(count, 1)[..., None]
    bc, dc = b-mean_b, d-mean_d
    q = lambda left, right: np.einsum('thi,ij,thj,th->h', left, precision, right, visible)
    return dict(count=count, mean_b=mean_b, mean_d=mean_d,
        variance_b=q(bc, bc), variance_d=q(dc, dc), covariance=q(bc, dc),
        noise_energy_sum=(energy*visible).sum(axis=0))


def _fit(stats, precision):
    n, b, d = (stats[key] for key in ('count', 'mean_b', 'mean_d'))
    vb, vd, bd = (stats[key] for key in ('variance_b', 'variance_d', 'covariance'))
    alpha, color, _ = _solve_blocks(n, b, d, vb, vd, bd, np.zeros_like(vb), np.zeros_like(vb), precision)
    residual = color-alpha[:, None]*b-d
    gp = n[:, None]*(residual@precision)
    ga = -(gp*b).sum(axis=1)+alpha*vb+bd
    minimum = np.minimum(0, ga+np.minimum(gp, 0).sum(axis=1))
    gap = np.maximum((gp*color).sum(axis=1)+ga*alpha-minimum, 0)/np.maximum(n, 1)
    return (np.stack((np.zeros_like(alpha), np.ones_like(alpha), alpha)),
            np.stack((np.zeros_like(color), _opaque_colors(b+d, precision), color)), gap)


def _score(stats, alpha, color, precision):
    residual = color-alpha[..., None]*stats['mean_b']-stats['mean_d']
    squared = np.einsum('mhi,ij,mhj->mh', residual, precision, residual)
    return np.maximum(stats['count']*squared+alpha**2*stats['variance_b']
        +2*alpha*stats['covariance']+stats['variance_d'], 0)*255**2


def _roundoff(stats, precision):
    q = lambda x: np.einsum('hi,ij,hj->h', x, precision, x)
    scale = 255**2*(stats['count']*(1+q(stats['mean_b'])+q(stats['mean_d']))
        +stats['variance_b']+stats['variance_d']+2*np.abs(stats['covariance']))
    return 256*np.finfo(float).eps*np.maximum(1, scale)


def validate_blocked_profiles(packet_factory, conditioned_result, config=None):
    """Compare null with training-only physical fits on three fixed time blocks.

    Inputs are original ``ConditionedDrawingResult`` packets, including their
    frozen mean, marginal energy and precision. No oracle arrays are accepted.
    Negative corrected code values remain signed. Results never contain an
    edited drawing, and null advantage is not automatically an admissible edit.
    """
    config = BlockedProfileConfig() if config is None else config
    if not isinstance(config, BlockedProfileConfig) or not callable(packet_factory):
        raise ValueError('configuration and callable packet factory required')
    if not isinstance(conditioned_result, ConditionedDrawingResult):
        raise ValueError('ConditionedDrawingResult required')
    baseline, reference = conditioned_result.baseline, conditioned_result.stats
    shape, pixels = baseline.alpha.shape, baseline.alpha.size
    ids = list(baseline.report['source_ids'])
    if pixels > config.maximum_pixels or len(ids) > config.maximum_sources or len(ids) < 3:
        raise ValueError('small control canvas and 3..maximum_sources inputs required')
    if len(set(ids)) != len(ids):
        raise ValueError('unique chronological source IDs required')
    precision = np.asarray(reference['precision'], dtype=float)
    if precision.shape != (3, 3) or not np.isfinite(precision).all() or not np.allclose(precision, precision.T):
        raise ValueError('finite symmetric precision required')
    try:
        np.linalg.cholesky(precision)
    except np.linalg.LinAlgError as error:
        raise ValueError('positive definite precision required') from error
    # The split is fixed globally before packet visibility, color or energy is read.
    folds = np.array_split(np.arange(len(ids)), 3)
    b, d = np.zeros((len(ids), pixels, 3)), np.zeros((len(ids), pixels, 3))
    visible = np.zeros((len(ids), pixels), bool)
    energy = np.zeros((len(ids), pixels))
    records, packet_records, previous_time = [], [], -np.inf
    for index, packet in enumerate(packet_factory()):
        obs = getattr(packet, 'original', None)
        if (not isinstance(obs, CompositeObservation) or index >= len(ids)
                or obs.source_id != ids[index] or obs.drawing_id != baseline.drawing_id
                or obs.time < previous_time):
            raise ValueError('matching chronological original drawing/source packets required')
        previous_time = obs.time
        if obs.image.shape[0]*obs.image.shape[1] > config.maximum_pixels:
            raise ValueError('control-only screen size bound exceeded')
        if obs.known_opaque.any() or obs.known_transparent.any():
            raise ValueError('supplied opacity labels are excluded')
        mean, marginal = np.asarray(packet.mean), np.asarray(packet.noise_energy)
        if (mean.shape != obs.image.shape or marginal.shape != obs.image.shape[:2]
                or not np.issubdtype(mean.dtype, np.number) or not np.issubdtype(marginal.dtype, np.number)
                or np.iscomplexobj(mean) or np.iscomplexobj(marginal)
                or not np.isfinite(mean).all() or not np.isfinite(marginal).all() or (marginal < 0).any()
                or not np.array_equal(np.asarray(getattr(packet, 'precision', None)), precision)):
            raise ValueError('finite correctly shaped conditioning packets bound to the original precision required')
        records.append(dict(source_id=int(obs.source_id), sha256=_fingerprint(obs)))
        digest = sha256()
        for array in (mean, marginal, precision):
            digest.update(str((array.shape, array.dtype.str)).encode('ascii'))
            digest.update(np.ascontiguousarray(array).tobytes())
        packet_records.append(dict(source_id=int(obs.source_id), conditioning_sha256=digest.hexdigest()))
        dx, dy = _translation(obs.local_to_screen)
        sh, sw = obs.image.shape[:2]
        x0, x1, y0, y1 = max(0, -dx), min(shape[1], sw-dx), max(0, -dy), min(shape[0], sh-dy)
        if x0 >= x1 or y0 >= y1:
            continue
        local = np.s_[y0:y1, x0:x1]
        screen = np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
        b[index].reshape(*shape, 3)[local] = obs.background[screen].astype(float)/255
        d[index].reshape(*shape, 3)[local] = ((obs.image[screen].astype(float)-mean[screen])/255
            -obs.background[screen].astype(float)/255)
        visible[index].reshape(shape)[local] = obs.unoccluded[screen]
        energy[index].reshape(shape)[local] = marginal[screen]
    if records != reference['sources']:
        raise ValueError('original source bytes do not match the frozen conditioned result')
    full = _moments(b, d, visible, energy, np.arange(len(ids)), precision)
    for key, actual in full.items():
        expected = np.asarray(reference[key]).reshape(actual.shape)
        if not np.allclose(actual, expected, rtol=2e-11, atol=2e-12):
            raise ValueError('replayed conditioning does not reproduce frozen '+key)
    scores, alphas, colors, gaps, votes, valid, margins, train_counts, held_counts, excitation = ([] for _ in range(10))
    tolerance = reference['settings'].stationarity_tolerance
    for hold_indices in folds:
        train_indices = np.setdiff1d(np.arange(len(ids)), hold_indices)
        train = _moments(b, d, visible, energy, train_indices, precision)
        held = _moments(b, d, visible, energy, hold_indices, precision)
        a, p, gap = _fit(train, precision)
        score = _score(held, a, p, precision)
        margin = config.comparison_energy_factor*held['noise_energy_sum']+_roundoff(held, precision)
        advantage = score[0]-np.minimum(score[1], score[2])
        eligible = ((train['count'] >= config.minimum_train_views)
            & (held['count'] >= config.minimum_holdout_views) & (train['variance_b'] > 1e-12)
            & (gap <= tolerance) & baseline.supported.ravel())
        vote = np.where(eligible, np.where(advantage > margin, 1, np.where(advantage < -margin, -1, 0)), 0)
        for target, value in zip((scores, alphas, colors, gaps, votes, valid, margins, train_counts, held_counts, excitation),
                (score, a, p, gap, vote, eligible, margin, train['count'], held['count'], train['variance_b']*255**2)):
            target.append(value)
    votes, valid = np.asarray(votes), np.asarray(valid)
    eligible = valid.all(axis=0)
    status = np.full(pixels, 4, np.int8)
    status[eligible & (votes == -1).all(axis=0)] = 1
    status[eligible & (votes == 1).all(axis=0)] = 2
    status[eligible & (votes == -1).any(axis=0) & (votes == 1).any(axis=0)] = 3
    status[~eligible] = 0
    a, p, _ = _fit(full, precision)
    full_sse = _score(full, a, p, precision)
    baseline_sse = _score(full, baseline.alpha.reshape(1, pixels),
        baseline.premultiplied.reshape(1, pixels, 3).astype(float)/255, precision)[0]
    cap = (baseline_sse+conditioned_result.report['config']['endpoint_energy_factor']
        *full['noise_energy_sum']+_roundoff(full, precision))
    names = dict(insufficient_evidence=0, null_predicts_better_all_folds=1,
        art_family_predicts_better_all_folds=2, fold_disagreement=3, inconclusive=4)
    model_advantage = np.asarray(scores)[:, :1]-np.asarray(scores)[:, 1:]
    model_margin = np.asarray(margins)[:, None]
    model_votes = np.where(valid[:, None], np.where(model_advantage > model_margin, 1,
        np.where(model_advantage < -model_margin, -1, 0)), 0)
    diagnostic = dict(status=status.reshape(shape), votes=votes.reshape(3, *shape),
        per_art_model_votes=model_votes.reshape(3, 2, *shape),
        fold_valid=valid.reshape(3, *shape), heldout_sse=np.asarray(scores).reshape(3, 3, *shape),
        training_alpha=np.asarray(alphas).reshape(3, 3, *shape),
        training_premultiplied=(255*np.asarray(colors)).reshape(3, 3, *shape, 3),
        training_gap=np.asarray(gaps).reshape(3, *shape), comparison_margin=np.asarray(margins).reshape(3, *shape),
        training_count=np.asarray(train_counts).reshape(3, *shape), holdout_count=np.asarray(held_counts).reshape(3, *shape),
        training_background_excitation=np.asarray(excitation).reshape(3, *shape),
        full_input_sse=full_sse.reshape(3, *shape), original_cap=cap.reshape(shape),
        full_input_original_cap_admissible=((full_sse <= cap) & baseline.supported.ravel()).reshape(3, *shape))
    report = dict(config=asdict(config), sources=records, conditioning_packets=packet_records,
        fold_source_ids=[[int(ids[i]) for i in fold] for fold in folds],
        model_order=['transparent_null', 'physical_opaque', 'physical_continuous'], status_codes=names,
        status_counts={name: int((status == code).sum()) for name, code in names.items()},
        pixels=int(pixels), sources_unchanged=True, drawing_modified=False, support_promoted=False,
        conditioning_replayed=True, conditioning_refitted_per_fold=False,
        whole_pipeline_heldout_validation=False, independent_folds=False,
        prediction_margin='fixed factor times held-block summed marginal energy plus float64 arithmetic allowance',
        source_cap_role='separate original conditioned endpoint budget; never overridden by cross-validation',
        source_cost_units='full weighted BGR code-value squared error, original precision',
        art_family_comparison='better of the two art models ON each holdout block; optimistic family diagnostic, not a preselected-model validation',
        original_cap_reference='stored independent baseline RGB/alpha cost plus original endpoint allowance and arithmetic allowance',
        limitations=['Frozen conditioning and calibration may use every source, including held-out times.',
            'No independent sample count, statistical confidence, measured opacity or safe automatic gate.',
            'Persistent temporal nuisance can predict across every block and mimic unchanged artwork.',
            'Unseen palettes and camouflaged physical explanations remain observationally ambiguous.',
            'All three global folds need coverage and training excitation; no per-pixel resplitting.',
            'Art-family advantage does not distinguish opaque from genuinely fractional artwork.',
            'Art-family aggregation can prefer different models on different blocks; separate model votes are retained.'])
    return BlockedProfileResult({key: _readonly(value) for key, value in diagnostic.items()}, report)
