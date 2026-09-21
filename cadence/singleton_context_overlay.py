"""Opt-in exact clean composite lookup, including single original contexts.

The caller must hash-bind and replay the complete original bucket evidence.
An independent clean declaration, unchanged supplied artwork, exact geometry,
visibility and the same compositing arithmetic are prerequisites, not inferred
from a repeated or singleton sample. This module never recovers P or alpha.
"""
import numpy as np

from .contextual_buckets import ContextualBucketEvidence, _keys, _lookup
from .contextual_composite import ContextualCompositeResult, _settings, _slices
from .inverse_drawing import _readonly


def query_singleton_context(evidence, background, matrix, *, drawing_id,
                            unoccluded, clean_confirmed, clean_provenance,
                            singleton_enabled=False):
    """Copy observed composite bits on the same canonical texel/background.

    The archived evidence's two-view policy is preserved. This separate opt-in
    query uses all consistent buckets with at least one distinct original;
    same-background disagreement is never overridden. Visibility must exclude
    even fractional higher-layer coverage at both original and query times.
    """
    if not isinstance(evidence, ContextualBucketEvidence):
        raise ValueError('unchanged contextual bucket evidence required')
    if not isinstance(drawing_id, str) or drawing_id != evidence.drawing_id:
        raise ValueError('query must select the same supplied artwork identity')
    if type(clean_confirmed) is not bool or type(singleton_enabled) is not bool:
        raise ValueError('explicit boolean independent clean and singleton opt-in declarations required')
    _settings(clean_confirmed, clean_provenance, 1)
    if clean_confirmed and (not evidence.zero_noise_confirmed
            or clean_provenance != evidence.zero_noise_provenance):
        raise ValueError('independent clean provenance differs from archived source evidence')
    bg, visible = np.asarray(background), np.asarray(unoccluded)
    if (bg.ndim != 3 or bg.shape[-1] != 3 or min(bg.shape[:2]) < 1
            or bg.dtype != np.float32 or not np.isfinite(bg).all()
            or np.any((bg < 0) | (bg > 255))
            or visible.shape != bg.shape[:2] or visible.dtype != bool):
        raise ValueError('bounded float32 query background and independent boolean visibility required')
    selection = _slices(matrix, evidence.shape, visible.shape)
    image, supported = np.zeros_like(bg), np.zeros(visible.shape, bool)
    singletons = repeated = 0
    if clean_confirmed and singleton_enabled and len(evidence.pixel_index) and selection is not None:
        local, screen = selection
        y, x = np.nonzero(evidence.candidate_mask[local] & visible[screen])
        pixels = (y+local[0].start)*evidence.shape[1]+x+local[1].start
        sy, sx = y+screen[0].start, x+screen[1].start
        indices, found = _lookup(evidence._index, _keys(pixels, bg[sy, sx]))
        eligible = np.zeros(len(y), bool)
        eligible[found] = evidence.same_image[indices[found]] & (evidence.count[indices[found]] >= 1)
        rows = indices[eligible]
        image[sy[eligible], sx[eligible]] = evidence.image[rows]
        supported[sy[eligible], sx[eligible]] = True
        singletons = int(np.count_nonzero(evidence.count[rows] == 1))
        repeated = len(rows)-singletons
    mask = _readonly(supported)
    return ContextualCompositeResult(_readonly(image), mask, mask,
        dict(schema='opt_in_singleton_clean_context_v1', drawing_id=drawing_id,
            clean_confirmed=clean_confirmed, singleton_enabled=singleton_enabled,
            archived_minimum_views=evidence.minimum_views, query_minimum_views=1,
            supported_pixels=int(mask.sum()), singleton_pixels=singletons,
            repeated_context_pixels=repeated, reconstructed_alpha=False,
            inferred_transparency=False, copied_original_float32_bits=True,
            source_residual_added=False, original_source_replay_required_externally=True,
            scope='same-art exact clean contextual composite only, not context-independent RGBA',
            limitations=['Independent clean provenance is supplied, not proved by source constancy.',
                'Supplied artwork identity, pixel footprint, background and visibility must be correct.',
                'Equal inputs must use the same deterministic source/query compositing arithmetic.']))


def overlay_singleton_context(base_rgb, base_supported, evidence, background,
                              matrix, *, drawing_id, unoccluded,
                              clean_confirmed, clean_provenance,
                              singleton_enabled=False):
    """Apply exact contextual RGB after accepted source-residual restoration.

    Copy stored float32 values directly; do not restore another residual, infer
    alpha, or interpolate/average original colors at these clean query pixels.
    Already supported output and every disabled/unconfirmed output are intact.
    """
    image, known = np.asarray(base_rgb), np.asarray(base_supported)
    if (image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.float32
            or not np.isfinite(image).all() or min(image.shape[:2]) < 1
            or known.shape != image.shape[:2] or known.dtype != bool
            or np.asarray(background).shape != image.shape):
        raise ValueError('finite float32 accepted RGB and same-screen boolean support required')
    exact = query_singleton_context(evidence, background, matrix, drawing_id=drawing_id,
        unoccluded=unoccluded, clean_confirmed=clean_confirmed,
        clean_provenance=clean_provenance, singleton_enabled=singleton_enabled)
    applied = exact.supported & ~known
    report = dict(exact.report, applied_pixels=int(applied.sum()),
        accepted_supported_pixels_unchanged=True, input_arrays_modified=False,
        applied_after_accepted_residual_restoration=True)
    if not applied.any():
        return ContextualCompositeResult(image, known, _readonly(applied), report)
    result, supported = image.copy(), known.copy()
    result[applied], supported[applied] = exact.image[applied], True
    return ContextualCompositeResult(_readonly(result), _readonly(supported), _readonly(applied), report)
