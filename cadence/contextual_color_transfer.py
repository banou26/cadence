"""Same-art RGB transfer using convex pairs of observed background contexts.

This does not extract a context-independent RGBA drawing. It limits the effect
of an uncertain alpha when the requested background resembles an observed one.
The two donors always belong to the same supplied drawing identity; blending
their registered measurements is noise averaging, not interpolation of poses.
"""
from dataclasses import dataclass

import numpy as np

from .drawing_recovery import _shape
from .integer_drawing import _translation
from .inverse_drawing import CompositeObservation, _readonly


@dataclass(frozen=True)
class ContextEvidence:
    drawing_id: str
    source_ids: tuple[int, ...]
    images: np.ndarray
    backgrounds: np.ndarray
    observed: np.ndarray

    def __post_init__(self):
        images, backgrounds, observed = map(np.asarray, (self.images, self.backgrounds, self.observed))
        ids = tuple(self.source_ids)
        if (not isinstance(self.drawing_id, str) or not self.drawing_id or not ids
                or any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_)) for i in ids)
                or any(i < 0 or i > np.iinfo(np.int64).max for i in ids)
                or any(b <= a for a, b in zip(ids, ids[1:]))
                or images.ndim != 4 or images.shape[0] != len(ids) or images.shape[-1] != 3
                or min(images.shape[1:3]) < 1 or backgrounds.shape != images.shape
                or observed.shape != images.shape[:-1] or observed.dtype != bool
                or any(not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 255)
                       for a in (images, backgrounds))):
            raise ValueError('chronological same-art bounded RGB/B measurements and boolean visibility required')
        object.__setattr__(self, 'source_ids', tuple(map(int, ids)))
        for name, value, dtype in (('images', images, np.float32),
                                   ('backgrounds', backgrounds, np.float32), ('observed', observed, bool)):
            object.__setattr__(self, name, _readonly(np.asarray(value, dtype=dtype)))


def register_context_observations(observations, shape):
    """Register original unoccluded integer samples, never fill missing art."""
    shape = _shape(shape)
    observations = tuple(observations)
    if not observations or not all(isinstance(o, CompositeObservation) for o in observations):
        raise ValueError('nonempty CompositeObservation stream required')
    identity = observations[0].drawing_id
    images, backgrounds, observed, ids = [], [], [], []
    for observation in observations:
        if observation.drawing_id != identity:
            raise ValueError('drawing changes must not share context evidence')
        dx, dy = _translation(observation.local_to_screen)
        sh, sw = observation.image.shape[:2]
        x0, x1 = max(0, -dx), min(shape[1], sw - dx)
        y0, y1 = max(0, -dy), min(shape[0], sh - dy)
        image, background, visible = np.zeros((*shape, 3), np.float32), np.zeros((*shape, 3), np.float32), np.zeros(shape, bool)
        if x0 < x1 and y0 < y1:
            local = np.s_[y0:y1, x0:x1]
            screen = np.s_[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            image[local], background[local], visible[local] = (
                observation.image[screen], observation.background[screen], observation.unoccluded[screen])
        images.append(image)
        backgrounds.append(background)
        observed.append(visible)
        ids.append(observation.source_id)
    return ContextEvidence(identity, tuple(ids), np.stack(images), np.stack(backgrounds), np.stack(observed))


def transfer_context(evidence, query_background, *, alpha=None):
    """Choose a closest background segment, then transport its convex RGB mix.

    C = w*I_i + (1-w)*I_j + (1-alpha_hat)*(B_query-B_mix).
    For exact shared artwork, error is
    (alpha_true-alpha_hat)*(B_query-B_mix) + convex donor noise.
    The reported alpha-only bound is deterministic and excludes noise, context,
    visibility and registration errors. It is not a confidence interval.

    All single donors and all pairs are considered in fixed source order.
    Euclidean BGR distance selects the segment; exact ties retain the earlier
    candidate. No source image colors or target truth select weights or donors.
    """
    if not isinstance(evidence, ContextEvidence):
        raise ValueError('registered same-art context evidence required')
    query = np.asarray(query_background, dtype=np.float64)
    shape = evidence.observed.shape[1:]
    if query.shape != (*shape, 3) or not np.isfinite(query).all() or np.any(query < 0) or np.any(query > 255):
        raise ValueError('finite bounded canonical query background required')
    opacity = np.full(shape, .5) if alpha is None else np.asarray(alpha, dtype=np.float64)
    if opacity.shape != shape or not np.isfinite(opacity).all() or np.any(opacity < 0) or np.any(opacity > 1):
        raise ValueError('alpha estimate must be finite, canonical and in0..1')
    images = evidence.images.astype(np.float64)
    backgrounds = evidence.backgrounds.astype(np.float64)
    best = np.full(shape, np.inf)
    mixture_i, mixture_b = np.zeros_like(query), np.zeros_like(query)
    first, second = np.full(shape, -1, np.int64), np.full(shape, -1, np.int64)
    weight = np.zeros(shape)
    for i, source_id in enumerate(evidence.source_ids):
        distance = np.sum((query - backgrounds[i]) ** 2, axis=2)
        update = evidence.observed[i] & (distance < best)
        best[update] = distance[update]
        mixture_i[update], mixture_b[update] = images[i][update], backgrounds[i][update]
        first[update] = second[update] = source_id
        weight[update] = 1.
    for i in range(len(evidence.source_ids)):
        for j in range(i + 1, len(evidence.source_ids)):
            segment = backgrounds[i] - backgrounds[j]
            length = np.sum(segment ** 2, axis=2)
            numerator = np.sum((query - backgrounds[j]) * segment, axis=2)
            w = np.clip(np.divide(numerator, length, out=np.zeros_like(length), where=length > 0), 0, 1)
            b = backgrounds[j] + w[..., None] * segment
            distance = np.sum((query - b) ** 2, axis=2)
            update = evidence.observed[i] & evidence.observed[j] & (distance < best)
            if not update.any():
                continue
            best[update] = distance[update]
            mixture_b[update] = b[update]
            mixture_i[update] = images[j][update] + w[update, None] * (images[i][update] - images[j][update])
            first[update], second[update], weight[update] = evidence.source_ids[i], evidence.source_ids[j], w[update]
    available = first >= 0
    difference = query - mixture_b
    raw = mixture_i + (1 - opacity[..., None]) * difference
    clipped = np.clip(raw, 0, 255)
    result = clipped.astype(np.float32)
    bound = np.max(np.abs(difference), axis=2) * np.maximum(opacity, 1 - opacity)
    rounding = np.max(np.abs(result.astype(np.float64) - clipped), axis=2)
    rounding += 64 * np.finfo(np.float64).eps * (1 + np.max(np.abs(mixture_i)
        + (1-opacity[..., None]) * (np.abs(query) + np.abs(mixture_b)), axis=2))
    result[~available] = 0
    bound[~available] = np.inf
    rounding[~available] = np.inf
    return dict(image=result, available=available, first_source=first, second_source=second,
                first_weight=weight, background_distance=np.sqrt(best), alpha_only_bound=bound,
                output_roundoff_bound=rounding,
                clipped_pixels=int((available & np.any((raw < 0) | (raw > 255), axis=2)).sum()),
                scope='same-art contextual prediction, not independent RGBA recovery',
                grain_policy='convex mixture of original donor noise; grain samples are not restored unchanged')
