"""Measure paired context-mean grain errors on certified original backgrounds.

These stencils retain absolute source times and both spatial paths. Their
empirical moments describe the supplied background samples, not a bound on
unobserved character pixels. No rendering or admission threshold lives here.
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


def _integers(value, shape, name):
    value = np.asarray(value)
    if (value.dtype.kind not in 'iu' or value.shape != shape
            or (value.dtype.kind == 'u' and np.any(value > np.iinfo(np.int64).max))):
        raise ValueError(name+' must have the required integer shape')
    return value.astype(np.int64, copy=True)


def _readonly(value):
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


@dataclass(frozen=True)
class MeanContrastStencil:
    """Combined source-time/offset weights for query mean minus held mean.

    Offsets are relative to one common output screen coordinate. Repeated
    samples must already be combined; zero weights must already be removed.
    An empty stencil means exact algebraic cancellation, not missing evidence.
    """
    source_ids: np.ndarray
    offsets: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        ids = np.asarray(self.source_ids)
        if ids.ndim != 1:
            raise ValueError('one-dimensional source IDs required')
        ids = _integers(ids, ids.shape, 'source IDs')
        offsets = _integers(self.offsets, (len(ids), 2), 'offsets')
        weights = np.asarray(self.weights)
        if (weights.dtype.kind not in 'fiu' or weights.shape != ids.shape
                or not np.isfinite(weights).all() or np.any(weights == 0)
                or np.any(ids < 0) or np.any(ids >= 64)):
            raise ValueError('finite nonzero weights and source IDs below64 required')
        keys = np.column_stack((ids, offsets))
        if len(np.unique(keys, axis=0)) != len(ids):
            raise ValueError('duplicate source-time/offset samples must be combined')
        object.__setattr__(self, 'source_ids', _readonly(ids))
        object.__setattr__(self, 'offsets', _readonly(offsets))
        object.__setattr__(self, 'weights', _readonly(weights.astype(np.float64, copy=True)))


def mean_contrast_stencil(translations, query_position, held_position,
                          query_ids, held_ids):
    """Build both moving paths with their actual source-time/spatial offsets.

    An empty side denotes a separately known exact background, not an
    unavailable context. Callers must establish that contract. IDs index the
    original translation array and must be unique within each side.
    """
    translations = np.asarray(translations)
    if translations.ndim != 2 or not 1 <= len(translations) <= 64:
        raise ValueError('one to64 original translations required')
    translations = _integers(translations, (len(translations), 2), 'translations')
    positions = [_integers(p, (2,), 'position') for p in (query_position, held_position)]
    combined = {}
    for selected, position, sign in zip((query_ids, held_ids), positions, (1, -1)):
        selected = np.asarray(selected)
        if selected.ndim != 1:
            raise ValueError('one-dimensional selected source IDs required')
        selected = _integers(selected, selected.shape, 'selected source IDs')
        if (np.any(selected < 0) or np.any(selected >= len(translations))
                or len(np.unique(selected)) != len(selected)):
            raise ValueError('distinct in-range source IDs required per side')
        if not len(selected):
            continue
        weight = Fraction(sign, len(selected))
        for source_id in selected:
            # Keep the two canonical offsets: temporal lag alone loses this term.
            offset = tuple(int(translations[source_id, axis])-int(position[axis]) for axis in range(2))
            key = (int(source_id), *offset)
            combined[key] = combined.get(key, Fraction())+weight
    rows = [(key, value) for key, value in sorted(combined.items()) if value]
    return MeanContrastStencil(np.array([key[0] for key, _ in rows], np.int64),
        np.array([key[1:] for key, _ in rows], np.int64).reshape(-1, 2),
        np.array([float(value) for _, value in rows], np.float64))


def sample_contrasts(null_residuals, known_bits, anchors, stencil):
    """Read only fully certified original-null stencil footprints.

    Every footprint is checked before residual values are gathered. The caller
    supplies genuine exterior/censoring certification, and must freeze a
    spatially guarded train/validation split before calling this function.
    """
    values, bits, anchors = map(np.asarray, (null_residuals, known_bits, anchors))
    if (not isinstance(stencil, MeanContrastStencil) or values.ndim != 4
            or values.shape[-1] != 3 or values.dtype.kind not in 'fiu'
            or not 1 <= len(values) <= 64 or bits.dtype != np.uint64
            or bits.shape != values.shape[1:3] or min(bits.shape) < 1
            or anchors.ndim != 2):
        raise ValueError('T,H,W,3 null values, uint64 certification and integer anchors required')
    anchors = _integers(anchors, (len(anchors), 2), 'anchors')
    if np.any(stencil.source_ids >= len(values)):
        raise ValueError('stencil source time is absent from null archive')
    if len(values) < 64 and np.any(bits >> np.uint64(len(values))):
        raise ValueError('null certification contains an absent source time')
    h, w = bits.shape
    if np.any(anchors < 0) or np.any(anchors >= [w, h]):
        raise ValueError('anchor outside screen')
    if not len(stencil.weights):
        return np.zeros((len(anchors), 3), np.float64)
    # Object arithmetic prevents a wrapped int64 offset becoming a valid index.
    exact = anchors.astype(object)[:, None]+stencil.offsets.astype(object)[None]
    if np.any(exact < 0) or np.any(exact >= [w, h]):
        raise ValueError('stencil footprint outside screen')
    xy = exact.astype(np.int64)
    flags = np.left_shift(np.uint64(1), stencil.source_ids.astype(np.uint64))
    if not np.all(bits[xy[..., 1], xy[..., 0]] & flags):
        raise ValueError('stencil contains uncertified source pixels')
    samples = values[stencil.source_ids[None], xy[..., 1], xy[..., 0]].astype(np.float64)
    if not np.isfinite(samples).all():
        raise ValueError('certified samples contain nonfinite residuals')
    result = np.einsum('knc,n->kc', samples, stencil.weights)
    if not np.isfinite(result).all():
        raise ValueError('contrast exceeded finite arithmetic')
    return result


def contrast_moments(training):
    """Fit population moments using training contrasts only, without a prior.

    The sample count is not an independent-sample count. Both mean bias and
    cross-channel covariance are retained. These are not artifact guarantees.
    """
    training = np.asarray(training)
    if (training.ndim != 2 or training.shape[1] != 3 or len(training) < 2
            or training.dtype.kind not in 'fiu' or not np.isfinite(training).all()):
        raise ValueError('at least two finite three-channel training contrasts required')
    training = training.astype(np.float64)
    mean = training.mean(0)
    centered = training-mean
    covariance = centered.T@centered/len(training)
    second = np.mean(training**2, axis=0)
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all() or not np.isfinite(second).all():
        raise ValueError('moments exceeded finite arithmetic')
    return dict(mean=mean, covariance=covariance, second_moment=second, samples=len(training))


def score_contrasts(model, validation):
    """Report held-out errors and training predictions without selecting a model.

    The four-code count is diagnostic only. No pixel is admitted or rejected,
    and validation samples cannot change the supplied training moments.
    """
    validation = np.asarray(validation)
    if (validation.ndim != 2 or validation.shape[1] != 3 or not len(validation)
            or validation.dtype.kind not in 'fiu' or not np.isfinite(validation).all()):
        raise ValueError('nonempty finite three-channel validation contrasts required')
    mean = np.asarray(model['mean'], dtype=np.float64)
    covariance = np.asarray(model['covariance'], dtype=np.float64)
    samples = model['samples']
    if (type(samples) is not int or samples < 2
            or mean.shape != (3,) or covariance.shape != (3, 3) or not np.isfinite(mean).all()
            or not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T)
            or np.linalg.eigvalsh(covariance).min() < -1e-10):
        raise ValueError('valid training count, finite mean and positive-semidefinite covariance required')
    validation = validation.astype(np.float64)
    maximum = np.abs(validation).max(1)
    with np.errstate(over='ignore', invalid='ignore'):
        validation_mean = validation.mean(0)
        predicted_rmse = np.sqrt(np.maximum(0, np.diag(covariance))+mean**2)
        validation_rmse = np.sqrt(np.mean(validation**2, axis=0))
    if not all(np.isfinite(value).all() for value in (validation_mean, predicted_rmse, validation_rmse)):
        raise ValueError('validation scores exceeded finite arithmetic')
    return dict(samples=len(validation), training_samples=samples,
        training_mean=mean.tolist(), validation_mean=validation_mean.tolist(),
        predicted_rmse=predicted_rmse.tolist(), validation_rmse=validation_rmse.tolist(),
        maximum_absolute_error=float(maximum.max()), bad_over_four=int((maximum > 4).sum()),
        p99_max_channel_error=float(np.quantile(maximum, .99)),
        artifact_bound_claimed=False, independent_sample_count_claimed=False)
