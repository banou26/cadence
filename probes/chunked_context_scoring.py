"""Unadmitted bounded scorer for frozen moving-context geometry.

This module does not collect contexts, choose anchors, replay originals, set an
admission threshold, or render pixels. Callers own those frozen input contracts.
"""
from dataclasses import dataclass

import numpy as np

from probes.context_mean_contrast import MeanContrastStencil, contrast_moments, score_contrasts
from probes.moving_context_validation_fast import footprint_available, footprint_in_band


MAX_GROUPS = 500
MAX_STENCIL_ROWS = 128
MAX_ROWS_PER_SOURCE = 2
NAMES = ('paired', 'fixed_screen', 'wrong_held_offset')


def _immutable(array):
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class FrozenContrastGroup:
    group_id: int
    occurrences: int
    anchors: np.ndarray
    training: int
    stencils: tuple
    available: np.ndarray
    axis: int
    bands: tuple

    def __post_init__(self):
        anchors, available = np.asarray(self.anchors), np.asarray(self.available)
        if (type(self.group_id) is not int or self.group_id < 0
                or type(self.occurrences) is not int or self.occurrences < 1
                or anchors.ndim != 2 or anchors.shape[1] != 2 or anchors.dtype != np.int64
                or type(self.training) is not int or not 0 <= self.training <= min(256, len(anchors))
                or len(anchors)-self.training > 128
                or available.shape != (len(anchors), 3) or available.dtype != bool
                or len(self.stencils) != 3
                or any(not isinstance(s, MeanContrastStencil) for s in self.stencils)
                or not available[:, 0].all()
                or (not len(self.stencils[0].weights) and len(anchors))):
            raise ValueError('fixed group identity, bounded anchors and three certified modes required')
        for stencil in self.stencils:
            if (len(stencil.source_ids) > MAX_STENCIL_ROWS
                    or np.any(np.bincount(stencil.source_ids, minlength=64) > MAX_ROWS_PER_SOURCE)):
                raise ValueError('paired-mean stencils require at most128 rows and two rows per source')
        if (type(self.axis) is not int or self.axis not in (0, 1) or len(self.bands) != 2
                or any(len(b) != 2 or any(type(v) is not int for v in b) for b in self.bands)):
            raise ValueError('two whole-pixel bands and a coordinate axis required')
        object.__setattr__(self, 'anchors', _immutable(anchors))
        object.__setattr__(self, 'available', _immutable(available))
        object.__setattr__(self, 'stencils', tuple(self.stencils))
        object.__setattr__(self, 'bands', tuple(tuple(b) for b in self.bands))


class ReadOnlyMemmapNullProvider:
    """Expose an externally frozen float64 residual map by explicit source ID.

    Only mode='r' NumPy memmaps are accepted. File provenance, complete original
    replay and before/after file hash checks remain the caller's responsibility.
    """
    def __init__(self, residuals, source_ids):
        if (not isinstance(residuals, np.memmap) or residuals.mode != 'r'
                or residuals.flags.writeable or residuals.dtype != np.float64
                or residuals.ndim != 4 or residuals.shape[-1] != 3
                or min(residuals.shape[:3]) < 1):
            raise ValueError('read-only T,H,W,3 float64 memmap required')
        ids = _source_ids(source_ids)
        if len(ids) != len(residuals):
            raise ValueError('explicit source IDs must match memmap time planes')
        self.source_ids = ids
        self.screen_shape = tuple(residuals.shape[1:3])
        self._source_index = {sid: index for index, sid in enumerate(ids)}
        self._residuals = residuals

    def read(self, source_id, xy):
        if source_id not in self._source_index:
            raise ValueError('requested source ID is absent from residual map')
        xy = np.asarray(xy)
        h, w = self.screen_shape
        if (xy.dtype != np.int64 or xy.ndim != 2 or xy.shape[1] != 2
                or np.any(xy < 0) or np.any(xy >= [w, h])):
            raise ValueError('in-range int64 source coordinates required')
        return np.asarray(self._residuals[self._source_index[source_id], xy[:, 1], xy[:, 0]])


def _source_ids(values):
    ids = tuple(values)
    if (not 1 <= len(ids) <= 64 or any(type(sid) is not int or not 0 <= sid < 64 for sid in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('distinct explicit original source IDs below64 required')
    return ids


def _prepare(groups, known_bits, source_ids, screen_shape):
    if not hasattr(groups, '__len__') or len(groups) > MAX_GROUPS:
        raise ValueError('at most500 explicitly bounded groups required')
    groups = tuple(groups)
    if any(not isinstance(g, FrozenContrastGroup) for g in groups):
        raise ValueError('immutable frozen group geometry required')
    if any(a.group_id >= b.group_id for a, b in zip(groups, groups[1:])):
        raise ValueError('original strictly increasing group order required')
    ids = _source_ids(source_ids)
    bits = np.asarray(known_bits)
    if (bits.ndim != 2 or bits.dtype != np.uint64 or min(bits.shape) < 1
            or tuple(screen_shape) != bits.shape):
        raise ValueError('uint64 null certification and matching provider screen shape required')
    # The provider cannot mutate geometry after certification by retaining aliases.
    bits = _immutable(bits)
    h, w = bits.shape
    for group in groups:
        if np.any(group.anchors < 0) or np.any(group.anchors >= [w, h]):
            raise ValueError('anchor outside the supplied screen')
        (a, b), (c, d) = group.bands
        if not 0 <= a <= b <= c <= d <= (w if group.axis == 0 else h):
            raise ValueError('ordered disjoint bands within the screen required')
        for mode, stencil in enumerate(group.stencils):
            if not set(stencil.source_ids.tolist()) <= set(ids):
                raise ValueError('stencil references an absent original source ID')
            selected = group.available[:, mode]
            anchors = group.anchors[selected]
            if not footprint_available(bits, anchors, stencil).all():
                raise ValueError('uncertified or offscreen complete stencil footprint')
            for xy, valid, band in zip((group.anchors[:group.training], group.anchors[group.training:]),
                    (selected[:group.training], selected[group.training:]), group.bands):
                if not footprint_in_band(xy[valid], stencil, group.axis, band).all():
                    raise ValueError('complete stencil footprint crossed its frozen band')
    return groups, bits, tuple(sorted(ids))


def _parts(groups, source_id):
    for index, group in enumerate(groups):
        for mode, stencil in enumerate(group.stencils):
            rows = stencil.source_ids == source_id
            if not rows.any():
                continue
            valid = group.available[:, mode]
            if not valid.any():
                continue
            yield index, mode, group.anchors[valid], stencil.offsets[rows], stencil.weights[rows], valid


def _needed(groups, ids, shape):
    h, w = shape
    for sid in ids:
        occupied = np.zeros(h*w, bool)
        for _, _, anchors, offsets, _, _ in _parts(groups, sid):
            coordinates = anchors[:, None]+offsets[None]
            occupied[(coordinates[..., 1]*w+coordinates[..., 0]).ravel()] = True
        flat = np.flatnonzero(occupied)
        if len(flat):
            yield sid, flat


def iter_needed_null(groups, known_bits, *, source_ids, screen_shape):
    """Yield exact sorted per-source null unions after all footprints validate.

    Each yield owns just one source's coordinate array. Callers must not retain
    every yielded array if they require bounded memory across the whole scene.
    """
    groups, bits, ids = _prepare(groups, known_bits, source_ids, screen_shape)
    w = bits.shape[1]
    for sid, flat in _needed(groups, ids, bits.shape):
        yield sid, _immutable(np.column_stack((flat % w, flat//w)))


def score_group_values(group, values):
    """The v1 mode/primary-target score construction, without pixel admission."""
    values = np.asarray(values)
    if (not isinstance(group, FrozenContrastGroup) or values.dtype != np.float64
            or values.shape != (3, len(group.anchors), 3) or not np.isfinite(values).all()):
        raise ValueError('finite float64 values matching frozen group geometry required')
    modes = {}
    for mode, name in enumerate(NAMES):
        valid = group.available[:, mode]
        ntrain = group.training
        training = values[mode, :ntrain][valid[:ntrain]]
        validation = values[mode, ntrain:][valid[ntrain:]]
        if not len(group.stencils[mode].weights):
            modes[name] = dict(status='exact_algebraic_cancellation', measured_samples=0,
                geometric_training_anchors=len(training), geometric_validation_anchors=len(validation),
                predicted_contrast=[0., 0., 0.], not_native_image_equality=True)
            if mode and len(validation):
                reference = values[0, ntrain:][valid[ntrain:]]
                maximum = np.abs(reference).max(1)
                modes[name]['primary_target_validation'] = dict(samples=len(reference),
                    predicted_rmse=[0., 0., 0.], validation_mean=reference.mean(0).tolist(),
                    validation_rmse=np.sqrt(np.mean(reference**2, axis=0)).tolist(),
                    maximum_absolute_error=float(maximum.max()), bad_over_four=int((maximum > 4).sum()))
        elif len(training) < 2 or len(validation) < 1:
            modes[name] = dict(status='insufficient_certified_anchors_in_bounded_search',
                training=len(training), validation=len(validation))
        else:
            model = contrast_moments(training)
            reference = values[0, ntrain:][valid[ntrain:]]
            modes[name] = dict(status='empirically_scored',
                target='primary paired contrast at matched certified validation anchors',
                training_model={key: value.tolist() if isinstance(value, np.ndarray) else value
                    for key, value in model.items()}, **score_contrasts(model, reference))
            if mode:
                modes[name]['own_control_validation'] = score_contrasts(model, validation)
    return dict(group=group.group_id, occurrences=group.occurrences, modes=modes)


def score_chunk(groups, known_bits, provider):
    """Accumulate <=500 groups in original source-time and einsum order.

    Providers expose source_ids, screen_shape and read(source_id, sorted_xy).
    The only read requests are exact unions of already-certified required null
    sites. Providers return the frozen float64(original)-float64(background),
    not newly sampled noise or fitted residuals.
    """
    groups, bits, ids = _prepare(groups, known_bits, provider.source_ids, provider.screen_shape)
    values = [np.zeros((3, len(g.anchors), 3), np.float64) for g in groups]
    requests = []
    w = bits.shape[1]
    for sid, flat in _needed(groups, ids, bits.shape):
        xy = _immutable(np.column_stack((flat % w, flat//w)))
        samples = np.asarray(provider.read(sid, xy))
        if (samples.dtype != np.float64 or samples.shape != (len(flat), 3)
                or not np.isfinite(samples).all() or np.any(np.abs(samples) > 255)):
            raise ValueError('finite bounded original-null float64 residuals required')
        samples = samples.copy()
        for index, mode, anchors, offsets, weights, valid in _parts(groups, sid):
            coordinates = anchors[:, None]+offsets[None]
            sought = coordinates[..., 1]*w+coordinates[..., 0]
            selected = np.searchsorted(flat, sought)
            if np.any(selected >= len(flat)) or not np.array_equal(flat[selected], sought):
                raise ValueError('required sample missing from exact null union')
            contribution = np.einsum('knc,n->kc', samples[selected], weights)
            values[index][mode, valid] += contribution
        requests.append(dict(source_id=sid, samples=len(flat)))
    scores, contrasts = [], {}
    for group, value in zip(groups, values):
        if not np.isfinite(value).all():
            raise ValueError('nonfinite time-ordered contrast accumulation')
        scores.append(score_group_values(group, value))
        for mode, name in enumerate(NAMES):
            contrasts[f'g{group.group_id}_{name}'] = value[mode]
    return dict(scores=scores, contrasts=contrasts, null_requests=requests,
        source_replay_or_native_admission_claimed=False)
