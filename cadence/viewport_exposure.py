"""Whole-layer exposure selection when motion reveals a clipped source drawing.

This is a geometric rendering policy, not a matte recovery or confidence test.
Both drawings must belong to the same layer and canonical coordinate system.
Their supplied support is respected; missing pixels are never filled or stitched
from different poses. Callers remain responsible for reconstruction quality.
"""
from dataclasses import dataclass

import numpy as np

from .drawing_recovery import _affine, _shape
from .integer_drawing import _translation
from .inverse_drawing import InverseDrawing


@dataclass(frozen=True)
class ExposureDecision:
    """Selected canonical drawing and explicit viewport/exposure diagnostics."""

    drawing: InverseDrawing
    used_following: bool
    art_advanced: bool
    reason: str
    crop_missing_pixels: int
    previous_unknown_pixels: int
    following_unknown_pixels: int | None

    def summary(self):
        """JSON-safe policy evidence, without duplicating canonical image arrays."""
        return dict(drawing_id=self.drawing.drawing_id, used_following=self.used_following,
                    art_advanced=self.art_advanced, reason=self.reason,
                    crop_missing_pixels=self.crop_missing_pixels,
                    previous_unknown_pixels=self.previous_unknown_pixels,
                    following_unknown_pixels=self.following_unknown_pixels)


def _validate_drawing(drawing):
    if not isinstance(drawing, InverseDrawing):
        raise ValueError('canonical InverseDrawing inputs required')
    shape = drawing.alpha.shape
    if (len(shape) != 2 or min(shape) < 1 or drawing.premultiplied.shape != (*shape, 3)
            or drawing.supported.shape != shape or drawing.supported.dtype != bool
            or drawing.observation_count.shape != shape
            or not np.issubdtype(drawing.observation_count.dtype, np.integer)
            or np.any(drawing.observation_count < 0)):
        raise ValueError('matching canonical arrays and nonnegative integer observation counts required')
    return shape


def _project(mask, translation, shape, *, outside=False):
    dx, dy = translation
    result = np.full(shape, outside, bool)
    x0, x1 = max(0, dx), min(shape[1], dx + mask.shape[1])
    y0, y1 = max(0, dy), min(shape[0], dy + mask.shape[0])
    if x0 < x1 and y0 < y1:
        result[y0:y1, x0:x1] = mask[y0-dy:y1-dy, x0-dx:x1-dx]
    return result


def select_viewport_exposure(previous, following, *, previous_transform, query_transform,
                             screen_shape, source_anchor=False, front_alpha=None,
                             prefer_following=False):
    """Keep held art unless a never-observed viewport strip becomes visible.

    Later observations already incorporated into ``previous`` need no fallback.
    Otherwise a following drawing may replace the whole layer only if it covers
    every unoccluded output pixel. Using later data of the same drawing is not an
    artwork advance. A different drawing advances exposure explicitly; original
    source anchors always retain their original drawing.

    Only exact integer translations are supported here. Completely opaque front
    pixels hide missing support; partially transparent occluders do not. Missing
    matte information inside the previous viewport is not a cropping trigger.

    ``prefer_following`` latches an earlier advance within the same source
    interval, preventing the art from switching back when an occluder covers the
    newly exposed strip. Reset it at every source interval. If that latched
    drawing later becomes incomplete, it stays selected but reports the unknown
    pixels. No error is concealed by enlarging support.
    """
    local_shape = _validate_drawing(previous)
    if following is not None and _validate_drawing(following) != local_shape:
        raise ValueError('both drawings must share the same canonical canvas')
    if not isinstance(source_anchor, bool) or not isinstance(prefer_following, bool):
        raise ValueError('source_anchor and prefer_following must be explicit booleans')
    screen_shape = _shape(screen_shape)
    old_xy = _translation(_affine(previous_transform))
    query_xy = _translation(_affine(query_transform))
    if source_anchor and old_xy != query_xy:
        raise ValueError('source anchor must use the exact source transform')
    if front_alpha is None:
        hidden = np.zeros(screen_shape, bool)
    else:
        front_alpha = np.asarray(front_alpha)
        if (front_alpha.shape != screen_shape or not np.isfinite(front_alpha).all()
                or np.any(front_alpha < 0) or np.any(front_alpha > 1)):
            raise ValueError('front alpha must be finite, matching and within [0,1]')
        hidden = front_alpha == 1

    previous_unknown = int((~_project(previous.supported, query_xy, screen_shape,
                                     outside=previous.outside_known) & ~hidden).sum())
    following_unknown = None if following is None else int((
        ~_project(following.supported, query_xy, screen_shape,
                  outside=following.outside_known) & ~hidden).sum())
    y, x = np.ogrid[:local_shape[0], :local_shape[1]]
    old_viewport = ((x + old_xy[0] >= 0) & (x + old_xy[0] < screen_shape[1])
                    & (y + old_xy[1] >= 0) & (y + old_xy[1] < screen_shape[0]))
    missing = (previous.observation_count == 0) & ~previous.supported & ~old_viewport
    crop_missing = int((_project(missing, query_xy, screen_shape) & ~hidden).sum())
    use_next = False
    if source_anchor:
        reason = 'original_source_anchor'
    elif prefer_following and following is not None:
        use_next = True
        reason = 'continued_following_exposure' if following_unknown == 0 else 'following_became_incomplete'
    elif crop_missing == 0:
        reason = 'held_complete' if previous_unknown == 0 else 'held_nonviewport_unknown'
    elif following is None:
        reason = 'no_following_drawing'
    elif following_unknown:
        reason = 'following_incomplete'
    else:
        use_next = True
        reason = ('later_same_drawing' if following.drawing_id == previous.drawing_id
                  else 'next_drawing_for_viewport_reveal')
    selected = following if use_next else previous
    return ExposureDecision(selected, use_next, use_next and selected.drawing_id != previous.drawing_id,
                            reason, crop_missing, previous_unknown, following_unknown)
