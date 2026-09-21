"""Opt-in clean opaque-material prior, applied after accepted restoration.

The caller must bind and replay the complete same-art source evidence, clean
provenance and proposal policy. Source color constancy does not prove opacity.
"""
import numpy as np

from .contextual_composite import ContextualCompositeResult, _slices
from .inverse_drawing import _readonly


def overlay_clean_opaque_prior(base_rgb, base_supported, proposal, source_rgb,
                               matrix, *, unoccluded, clean_confirmed,
                               material_prior_enabled):
    """Copy observed paint only into unsupported, unoccluded query pixels.

    ``proposal`` and ``source_rgb`` belong to one independently tracked drawing.
    Source colors are valid only under the proposal mask. The output support
    mask must include every already accepted overlay, not just canonical fits.
    No source residual, blending, inpainting or coefficient update is applied.
    """
    if type(clean_confirmed) is not bool or type(material_prior_enabled) is not bool:
        raise ValueError('explicit boolean clean and material-prior declarations required')
    image, known, mask, paint, visible = map(np.asarray,
        (base_rgb, base_supported, proposal, source_rgb, unoccluded))
    if (image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.float32
            or min(image.shape[:2]) < 1 or not np.isfinite(image).all()
            or known.shape != image.shape[:2] or known.dtype != bool
            or visible.shape != known.shape or visible.dtype != bool
            or mask.ndim != 2 or mask.dtype != bool or min(mask.shape) < 1
            or paint.shape != (*mask.shape, 3) or paint.dtype != np.float32
            or not np.isfinite(paint).all() or np.any((paint < 0) | (paint > 255))
            or np.any(paint[~mask] != 0)):
        raise ValueError('finite float32 RGB, screen masks and canonical proposal colors required')
    selection = _slices(matrix, mask.shape, known.shape)
    applied = np.zeros_like(known)
    if clean_confirmed and material_prior_enabled and selection is not None:
        local, screen = selection
        applied[screen] = mask[local] & visible[screen] & ~known[screen]
    report = dict(schema='conditional_clean_opaque_overlay_v1',
        clean_confirmed=clean_confirmed, material_prior_enabled=material_prior_enabled,
        prior_not_proven_opacity=True, applied_pixels=int(applied.sum()),
        accepted_supported_pixels_untouched=True, input_arrays_modified=False,
        copied_original_float32_bits=True, source_residual_added=False,
        limitation='Transparent or fractional same-color camouflage can be falsely painted at a new background.')
    if not applied.any():
        return ContextualCompositeResult(image, known, _readonly(applied), report)
    result, supported = image.copy(), known.copy()
    selected = applied[screen]
    result[screen][selected] = paint[local][selected]
    supported[applied] = True
    return ContextualCompositeResult(_readonly(result), _readonly(supported), _readonly(applied), report)
