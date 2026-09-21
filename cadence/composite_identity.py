"""Reuse a held original only where its complete composite context is identical.

This is output observation support, not identified canonical P/alpha. Between
original timestamps it requires supplied unchanged artwork, integer geometry,
exact backgrounds, visibility and held screen-space source residuals.
"""
import numpy as np

from .contextual_composite import ContextualCompositeResult, observation_fingerprint
from .inverse_drawing import CompositeObservation, _readonly
from .observed_context_means import _translation


RESIDUAL_POLICY = 'held_source_screen_residual'


def _image(value, shape):
    value = np.asarray(value)
    if (value.dtype != np.float32 or value.shape != (*shape, 3)
            or not np.isfinite(value).all() or np.any((value < 0) | (value > 255))):
        raise ValueError('finite matching float32 screen colors in [0,255] required')
    return value


def _mask(value, shape):
    value = np.asarray(value)
    if value.dtype != bool or value.shape != shape:
        raise ValueError('matching boolean screen mask required')
    return value


def overlay_composite_identity(base_rgb, base_supported, source, *, source_fingerprint,
        output_index, source_fps, output_fps, drawing_id, matrix, background,
        unoccluded, residual_policy, identity_enabled):
    """Copy exact original bits into previously unsupported output pixels only.

    The outer caller must authenticate the complete scene's original clock,
    source fingerprints and query contexts before using this helper. The clock
    starts at zero and uses positive integer frame rates with floor-held art.
    No source selection, movement estimate, color tolerance or opacity inference
    occurs here. Equal fitted predictions alone never establish this identity.
    """
    if (not isinstance(source, CompositeObservation) or type(identity_enabled) is not bool
            or residual_policy != RESIDUAL_POLICY
            or type(output_index) is not int or output_index < 0
            or type(source_fps) is not int or source_fps < 1
            or type(output_fps) is not int or output_fps < 1
            or not isinstance(drawing_id, str) or not drawing_id
            or not isinstance(source_fingerprint, str) or len(source_fingerprint) != 64
            or observation_fingerprint(source) != source_fingerprint):
        raise ValueError('bound original, integer clock and explicit held-residual policy required')
    source_id = int(source.source_id)
    if (output_index*source_fps//output_fps != source_id
            or source.time != source_id/source_fps):
        raise ValueError('original identity or time differs from the floor-held output clock')
    shape = source.image.shape[:2]
    image = _image(base_rgb, shape)
    bg = _image(background, shape)
    known, visible = _mask(base_supported, shape), _mask(unoccluded, shape)
    query_position = _translation(matrix)
    source_position = _translation(source.local_to_screen)
    same_mapping = drawing_id == source.drawing_id and np.array_equal(query_position, source_position)
    same_background = np.all(bg.view(np.uint32) == source.background.view(np.uint32), axis=-1)
    anchor = output_index*source_fps == source_id*output_fps
    if anchor:
        if (not same_mapping or not same_background.all()
                or not np.array_equal(visible, source.unoccluded)
                or image.tobytes() != source.image.tobytes()):
            raise ValueError('coincident original context or full-frame RGB changed')
        eligible = np.ones(shape, bool)
    else:
        eligible = (same_background & visible & source.unoccluded
            if same_mapping else np.zeros(shape, bool))
    applied = eligible & ~known & identity_enabled
    result, supported = image, known
    if applied.any():
        result, supported = image.copy(), known.copy()
        result[applied] = source.image[applied]
        supported[applied] = True
        result, supported = _readonly(result), _readonly(supported)
    count = int(applied.sum())
    return ContextualCompositeResult(result, supported, _readonly(applied),
        dict(schema='held_composite_identity_v1', source_id=int(source.source_id),
            source_fingerprint=source_fingerprint, output_index=output_index,
            coincident_original=anchor, identity_enabled=identity_enabled,
            eligible_pixels=int(eligible.sum()), applied_pixels=count,
            added_source_anchor_pixels=count if anchor else 0,
            added_intermediate_pixels=0 if anchor else count,
            copied_original_float32_bits=True, accepted_supported_pixels_untouched=True,
            canonical_support_changed=False, alpha_identified=False,
            source_residual_added=False, residual_policy=RESIDUAL_POLICY,
            supplied_context_correctness_verified=False))
