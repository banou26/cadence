"""Opt-in clean spatial-prior filling after accepted native restoration.

The caller must verify the proposal's complete original evidence, artwork
identity, clean provenance and frozen policy. This is not alpha identification.
"""
import numpy as np

from .contextual_composite import ContextualCompositeResult, _slices
from .inverse_drawing import _readonly


def overlay_clean_null_prior(base_rgb, base_supported, proposal, background,
                             matrix, *, unoccluded, clean_confirmed,
                             shape_prior_enabled):
    """Fill unresolved visible query pixels with B, under a transparency prior.

    Unlike a noisy residual prediction, this branch requires an independent
    clean declaration and does not transport the held-source prediction error.
    Previously supported pixels and all disabled/noisy output stay untouched.
    The proposal is for one fixed drawing, not a mask shared across redraws.
    """
    if type(clean_confirmed) is not bool or type(shape_prior_enabled) is not bool:
        raise ValueError('explicit boolean clean and conditional shape-prior declarations required')
    image, known, mask, bg, visible = map(np.asarray,
        (base_rgb, base_supported, proposal, background, unoccluded))
    if (image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.float32
            or not np.isfinite(image).all() or min(image.shape[:2]) < 1
            or bg.shape != image.shape or bg.dtype != np.float32
            or not np.isfinite(bg).all() or np.any((bg < 0) | (bg > 255))
            or known.shape != image.shape[:2] or known.dtype != bool
            or visible.shape != known.shape or visible.dtype != bool
            or mask.ndim != 2 or mask.dtype != bool or min(mask.shape) < 1):
        raise ValueError('finite float32 image/background, screen masks and canonical boolean proposal required')
    selection = _slices(matrix, mask.shape, known.shape)
    applied = np.zeros_like(known)
    if clean_confirmed and shape_prior_enabled and selection is not None:
        local, screen = selection
        applied[screen] = mask[local] & visible[screen] & ~known[screen]
    report = dict(schema='conditional_clean_null_overlay_v1',
        clean_confirmed=clean_confirmed, shape_prior_enabled=shape_prior_enabled,
        prior_not_proven_transparency=True, applied_pixels=int(applied.sum()),
        originally_supported_pixels_untouched=True, original_base_arrays_edited=False,
        source_residual_handling='clean query background replaces only unresolved prior-covered output',
        limitation='Connected source-null opaque camouflage can be incorrectly erased by this shape prior.')
    if not applied.any():
        return ContextualCompositeResult(image, known, _readonly(applied), report)
    result, supported = image.copy(), known.copy()
    result[applied], supported[applied] = bg[applied], True
    return ContextualCompositeResult(_readonly(result), _readonly(supported), _readonly(applied), report)
