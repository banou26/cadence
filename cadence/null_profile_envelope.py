"""Empirical null-path art-fit gains for each recipient's own background design.

Complete controls may share geometry, but their profiled gain depends on B.
An observed envelope is an explicit nuisance-plausibility prior, not a bound on
unseen noise or proof of transparency. No images or fitted drawings are edited.
"""
from dataclasses import dataclass

import numpy as np

from .covariance_integer_drawing import _solve_blocks


@dataclass(frozen=True)
class NullEnvelopeConfig:
    minimum_group_paths: int = 128
    maximum_controls: int = 4096
    maximum_sources: int = 63
    maximum_members: int = 512
    maximum_blocks: int = 4096

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError('positive integer sample and resource bounds required')
            object.__setattr__(self, name, int(value))
        if self.minimum_group_paths < 2 or self.maximum_controls < 2*self.minimum_group_paths:
            raise ValueError('two complete control groups required')


def null_profile_gains(backgrounds, residuals, precision, *, config=None):
    """Exact constrained null-versus-art gain, in original W-weighted code SSE.

    B has shape member x source x BGR; controls have path x source x BGR.
    The physical model is P-alpha*B=e with 0<=P<=255*alpha, alpha in [0,1].
    The sufficient-statistics solution is checked against directly constructed
    original-code residuals, including tiny gain clipping at numerical zero.
    """
    settings = NullEnvelopeConfig() if config is None else config
    if not isinstance(settings, NullEnvelopeConfig):
        raise ValueError('NullEnvelopeConfig required')
    raw = [np.asarray(value) for value in (backgrounds, residuals, precision)]
    if any(value.dtype.kind not in 'iuf' for value in raw):
        raise ValueError('real numeric original backgrounds, residuals and precision required')
    b, e, w = (value.astype(float) for value in raw)
    if (b.ndim != 3 or e.ndim != 3 or b.shape[-1] != 3 or e.shape[1:] != b.shape[1:]
            or not 1 <= len(b) <= settings.maximum_members or not 1 <= len(e) <= settings.maximum_controls
            or not 2 <= b.shape[1] <= settings.maximum_sources
            or not np.isfinite(b).all() or not np.isfinite(e).all() or (b < 0).any() or (b > 255).any()
            or w.shape != (3, 3) or not np.isfinite(w).all()
            or not np.allclose(w, w.T, rtol=0, atol=1e-12) or np.linalg.eigvalsh(w).min() <= 0):
        raise ValueError('bounded finite member backgrounds, full null paths and SPD metric required')
    members, times, _ = b.shape
    paths = len(e)
    bn, en = b/255., e/255.
    mb, me = bn.mean(axis=1), en.mean(axis=1)
    cb, ce = bn-mb[:, None], en-me[:, None]
    vb = np.einsum('mti,ij,mtj->m', cb, w, cb)
    ve = np.einsum('kti,ij,ktj->k', ce, w, ce)
    c0 = np.einsum('kti,ij,ktj->k', e, w, e)
    if not all(np.isfinite(value).all() for value in (mb, me, cb, ce, vb, ve, c0)):
        raise ValueError('nonfinite source-cost statistics; observation/metric scale exceeds numeric range')
    gains = np.empty((members, paths))
    maximum_cost_discrepancy = 0.
    for start in range(0, members*paths, settings.maximum_blocks):
        indices = np.arange(start, min(start+settings.maximum_blocks, members*paths))
        mi, ki = indices//paths, indices % paths
        cross = np.einsum('nti,ij,ntj->n', cb[mi], w, ce[ki])
        count = np.full(len(indices), times)
        zero = np.zeros(len(indices))
        alpha, p, loss = _solve_blocks(count, mb[mi], me[ki], vb[mi], ve[ki], cross, zero, zero, w)
        residual = 255*p[:, None]-alpha[:, None, None]*b[mi]-e[ki]
        direct = np.einsum('nti,ij,ntj->n', residual, w, residual)
        discrepancy = np.abs(direct-loss*255**2)
        if not all(np.isfinite(value).all() for value in (cross, alpha, p, loss, direct, discrepancy)):
            raise ValueError('nonfinite physical source profile')
        tolerance = 8192*np.finfo(float).eps*np.maximum(1., np.maximum(c0[ki], direct))
        if np.any(discrepancy > tolerance) or np.any(direct > c0[ki]+tolerance):
            raise RuntimeError('physical null profile failed direct source-cost check')
        maximum_cost_discrepancy = max(maximum_cost_discrepancy, float(discrepancy.max(initial=0)))
        gains[mi, ki] = np.maximum(c0[ki]-direct, 0.)
    if not np.isfinite(gains).all():
        raise ValueError('nonfinite null-profile gains')
    return gains, dict(maximum_direct_cost_discrepancy=maximum_cost_discrepancy,
        members=members, controls=paths, sources=times, background_designs_shared=False)


def fit_null_envelopes(backgrounds, residuals, groups, precision, *, config=None):
    """Fix each empirical maximum on group 0, describe group 1 without tuning."""
    settings = NullEnvelopeConfig() if config is None else config
    if not isinstance(settings, NullEnvelopeConfig):
        raise ValueError('NullEnvelopeConfig required')
    e, group = np.asarray(residuals), np.asarray(groups)
    if (e.ndim != 3 or group.shape != (len(e),) or group.dtype.kind not in 'iu'
            or not np.isin(group, [0, 1]).all()):
        raise ValueError('complete fixed binary control groups required')
    gains, check = null_profile_gains(backgrounds, residuals, precision, config=settings)
    counts = [int(np.count_nonzero(group == side)) for side in (0, 1)]
    if min(counts) < settings.minimum_group_paths:
        return None, dict(check, status='insufficient_profile_control_groups', group_counts=counts,
            minimum_group_paths=settings.minimum_group_paths, opacity_decision=None)
    training, validation = gains[:, group == 0], gains[:, group == 1]
    caps = training.max(axis=1)
    result = dict(caps=caps, training_gain_max=caps.copy(),
        validation_gain_max=validation.max(axis=1),
        validation_above_training_max=np.count_nonzero(validation > caps[:, None], axis=1),
        training_gain_mean=training.mean(axis=1), validation_gain_mean=validation.mean(axis=1))
    return result, dict(check, status='empirical_null_profile_prior', group_counts=counts,
        minimum_group_paths=settings.minimum_group_paths, threshold='maximum group-0 exact physical null gain per recipient B',
        group1_used_for_threshold=False, covariance_256_group_criterion_changed=False,
        independent_paths_claimed=False, opacity_decision=None, confidence_bound=False,
        limitations=['The observed maximum need not cover future or covered-region grain.',
            'Weak or camouflaged true artwork may fit inside the same nuisance envelope.',
            'Exterior-to-covered nuisance transportability remains an assumption.',
            'All control geometry and conditional donors must be matched before calling this kernel.'])
