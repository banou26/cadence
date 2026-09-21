"""Original-GLS supported-region ablation with unchanged held-screen residuals.

This fixed intervention neither adds support nor chooses a model using errors.
Canonical fits and supplied geometry/background/visibility are caller inputs.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .composite_identity import RESIDUAL_POLICY, _image, _mask
from .contextual_composite import ContextualCompositeResult, observation_fingerprint
from .inverse_drawing import CompositeObservation, _readonly
from .observed_context_means import _extent, _position, _translation


FIELDS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')


def _canonical(value):
    if not isinstance(value, Mapping) or set(value) != set(FIELDS):
        raise ValueError('all five original canonical fields are required')
    arrays = {name: np.asarray(value[name]) for name in FIELDS}
    p, a, known, count, info = (arrays[name] for name in FIELDS)
    if (a.ndim != 2 or min(a.shape) < 1 or a.dtype != np.float32
            or p.shape != (*a.shape, 3) or p.dtype != np.float32
            or known.shape != a.shape or known.dtype != bool
            or count.shape != a.shape or count.dtype.kind not in 'iu'
            or info.shape != a.shape or info.dtype.kind != 'f'
            or not np.isfinite(p).all() or not np.isfinite(a).all()
            or not np.isfinite(info).all() or np.any((a < 0) | (a > 1))
            or np.any((p < 0) | (p > 255)) or np.any(count < 0)
            or np.any((info < 0) | (info > 1))):
        raise ValueError('finite bounded canonical float32 P/alpha and matching support metadata required')
    return MappingProxyType({name: _readonly(array) for name, array in arrays.items()})


def _compose(drawing, position, background, outside_known):
    """Integer float32 alpha-over, including the zero-foreground arithmetic."""
    result = background.copy()
    known = np.full(background.shape[:2], outside_known, bool)
    placement = _extent(position, drawing['alpha'].shape, known.shape)
    if placement is not None:
        local, screen = placement
        result[screen] = (drawing['premultiplied'][local]
            + (1 - drawing['alpha'][local][..., None]) * background[screen])
        known[screen] = drawing['supported'][local]
    # Selected pixels are unoccluded, so the supplied upper layer is zero here.
    result = np.float32(0) + np.float32(1) * result
    return result, known


@dataclass(frozen=True, slots=True, init=False)
class OriginalGLSAblation:
    """Callable on an original-only identity packet, with private immutable fits.

    The packet exposes ``accepted`` (output/source IDs, drawing ID, integer
    position, image, support, background and unoccluded mask), ``source`` as a
    CompositeObservation and ``source_fingerprint``. No probe types are imported.
    The outer runner owns complete source/fit provenance and the accepted replay.

    The clock is zero-origin 24fps originals / 60fps output. Every fifth output
    is an exact original anchor, never a composed arithmetic round trip. Other
    frames replace exactly the intersection of accepted support, both original
    GLS projected supports, and both supplied unoccluded masks. Artwork remains
    floor-held, and the same rule applies to clean and grain-bearing sources.
    """

    drawings: Mapping
    outside_known: Mapping
    local_shape: tuple

    def __init__(self, drawings, *, outside_known):
        if (not isinstance(drawings, Mapping) or not drawings
                or not isinstance(outside_known, Mapping) or set(outside_known) != set(drawings)
                or any(not isinstance(art, str) or not art.strip() for art in drawings)
                or any(type(value) is not bool for value in outside_known.values())):
            raise ValueError('nonempty artwork maps and explicit matching exterior contracts required')
        copied = {art: _canonical(value) for art, value in drawings.items()}
        shapes = {value['alpha'].shape for value in copied.values()}
        if len(shapes) != 1:
            raise ValueError('one canonical shape is required for the scene')
        object.__setattr__(self, 'drawings', MappingProxyType(copied))
        object.__setattr__(self, 'outside_known', MappingProxyType(dict(outside_known)))
        object.__setattr__(self, 'local_shape', next(iter(shapes)))

    def __call__(self, packet):
        try:
            accepted, source, fingerprint = packet.accepted, packet.source, packet.source_fingerprint
            index, source_id, art = accepted.output_index, accepted.source_id, accepted.drawing_id
        except AttributeError as error:
            raise ValueError('an original-only identity packet is required') from error
        if (not isinstance(source, CompositeObservation) or type(index) is not int or index < 0
                or type(source_id) is not int or source_id != index * 24 // 60
                or source.source_id != source_id or source.time != source_id / 24
                or not isinstance(art, str) or art not in self.drawings or art != source.drawing_id
                or source.known_opaque.any() or source.known_transparent.any()
                or not isinstance(fingerprint, str) or len(fingerprint) != 64
                or observation_fingerprint(source) != fingerprint):
            raise ValueError('authenticated unseeded original, floor-held art and exact 24/60 clock required')
        shape = source.image.shape[:2]
        original = _image(source.image, shape)
        source_background = _image(source.background, shape)
        image, background = _image(accepted.image, shape), _image(accepted.background, shape)
        known = _mask(accepted.supported, shape)
        visible, held_visible = _mask(accepted.unoccluded, shape), _mask(source.unoccluded, shape)
        position, held_position = _position(accepted.position), _translation(source.local_to_screen)
        anchor = index % 5 == 0
        if anchor:
            if (not np.array_equal(position, held_position)
                    or background.tobytes() != source_background.tobytes()
                    or not np.array_equal(visible, held_visible)
                    or image.tobytes() != original.tobytes()):
                raise ValueError('coincident original context or accepted full-frame RGB changed')
            result = _readonly(original)
            applied = np.zeros(shape, bool)
        else:
            drawing = self.drawings[art]
            query_fit, query_known = _compose(drawing, position, background, self.outside_known[art])
            held_fit, held_known = _compose(drawing, held_position, source_background, self.outside_known[art])
            applied = known & query_known & held_known & visible & held_visible
            result = image.copy()
            if applied.any():
                residual = original[applied].astype(np.float64) - held_fit[applied].astype(np.float64)
                restored = np.clip(query_fit[applied].astype(np.float64) + residual, 0, 255).astype(np.float32)
                result[applied] = restored
            result = _readonly(result)
        changed = np.any(result.view(np.uint32) != image.view(np.uint32), axis=-1)
        if np.any(changed & ~applied):
            raise ValueError('ablation changed a pixel outside its fixed mask')
        return ContextualCompositeResult(result, _readonly(known), _readonly(applied),
            dict(schema='original_gls_supported_region_ablation_v1', output_index=index,
                source_id=source_id, drawing_id=art, coincident_original=anchor,
                applied_pixels=int(applied.sum()), changed_pixels=int(changed.sum()),
                changed_pixel_equality='float32 bit identity',
                accepted_supported_pixels=int(known.sum()), accepted_support_unchanged=True,
                outside_applied_rgb_unchanged=True, source_anchor_rgb_exact=anchor,
                source_anchor_arithmetic_used=False, canonical_coefficients_changed=False,
                residual_policy=RESIDUAL_POLICY, same_rule_for_clean_and_grain=True,
                source_fingerprint=fingerprint, source_only_candidate=True,
                fit_provenance_verified_here=False, supplied_context_correctness_verified=False,
                physical_premultiplication_verified_here=False,
                target_or_error_access=False, winner_selected=False, artifact_free_claimed=False))
