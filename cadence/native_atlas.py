"""Conditional, temporally supported background atlas for native review renders.

Foreground exclusions are supplied segmentation hypotheses, not ground truth.
The temporal median selects donors; output colors come from one observation.
Unobserved spatial completion is separate and is never marked observed.
"""
import warnings

import cv2
import numpy as np


def warp(image, matrix, shape, *, nearest=False, border=0):
    return cv2.warpAffine(image, np.asarray(matrix)[:2], shape[::-1],
        flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def select_consistent_donors(colors, valid, indices, *, tolerance=6., minimum_count=3, minimum_span=6):
    """Pick the earliest agreeing original, never return the median as RGB."""
    colors, valid, indices = np.asarray(colors), np.asarray(valid), np.asarray(indices)
    if (colors.ndim != 4 or colors.shape[-1] != 3 or valid.shape != colors.shape[:3]
            or valid.dtype != bool or indices.shape != (len(colors),) or indices.dtype.kind not in 'iu'
            or np.any(np.diff(indices) <= 0) or not np.isfinite(colors).all()
            or tolerance < 0 or minimum_count < 2 or minimum_span < 1):
        raise ValueError('ordered finite RGB observations and matching boolean support required')
    masked = np.where(valid[..., None], colors, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        center = np.nanmedian(masked, axis=0)
    agrees = valid & (np.max(np.abs(colors - center), axis=3) <= tolerance)
    count = agrees.sum(axis=0).astype(np.uint16)
    first = np.argmax(agrees, axis=0)
    last = len(indices) - 1 - np.argmax(agrees[::-1], axis=0)
    supported = (count >= minimum_count) & ((indices[last] - indices[first]) >= minimum_span)
    donor = np.where(supported, indices[first], -1).astype(np.int16)
    yy, xx = np.indices(donor.shape)
    rgb = np.where(supported[..., None], colors[first, yy, xx], 0).astype(np.float32)
    return rgb, donor, count, supported


def build_atlas(frames, masks, cameras, reference, shape, *, strip_height=48,
                tolerance=6., minimum_count=3, minimum_span=6, progress=None):
    frames, masks, cameras = np.asarray(frames), np.asarray(masks), np.asarray(cameras)
    if (frames.ndim != 4 or frames.shape[-1] != 3 or masks.shape != frames.shape[:3]
            or masks.dtype != bool or cameras.shape != (len(frames), 3, 3)
            or strip_height < 1 or len(frames) < minimum_count):
        raise ValueError('matching native source images, exclusions, cameras and sufficient observations required')
    clean = np.stack([cv2.erode((~mask).astype(np.uint8), np.ones((5, 5), np.uint8),
        borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0 for mask in masks])
    matrices = np.asarray(reference)[None] @ np.linalg.inv(cameras)
    rgb = np.zeros((*shape, 3), np.float32)
    donor = np.full(shape, -1, np.int16)
    support = np.zeros(shape, np.uint16)
    observed = np.zeros(shape, bool)
    for y in range(0, shape[0], strip_height):
        height = min(strip_height, shape[0] - y)
        shifted = matrices.copy()
        shifted[:, 1, 2] -= y
        colors = np.stack([warp(image, matrix, (height, shape[1])) for image, matrix in zip(frames, shifted)])
        valid = np.stack([warp(mask.astype(np.float32), matrix, (height, shape[1])) == 1
                          for mask, matrix in zip(clean, shifted)])
        result = select_consistent_donors(colors, valid, np.arange(len(frames)), tolerance=tolerance,
                                         minimum_count=minimum_count, minimum_span=minimum_span)
        for target, values in zip((rgb, donor, support, observed), result):
            target[y:y + height] = values
        if progress:
            progress(min(y + height, shape[0]), shape[0], int(observed[:y + height].sum()))
    if not observed.any():
        raise ValueError('no conditionally observed background; refusing all-inferred canvas')
    completed = rgb.copy()
    unknown = (~observed).astype(np.uint8)
    for channel in range(3):
        completed[..., channel] = cv2.inpaint(rgb[..., channel].copy(), unknown, 3, cv2.INPAINT_NS)
    return dict(rgb=rgb, completed_rgb=np.clip(completed, 0, 255), donor=donor, support=support,
                observed=observed, inferred=~observed, native_clean=clean, reference=np.asarray(reference),
                camera=cameras)


def render_atlas(frames, atlas, target_camera, shape):
    """Single raw-donor sampling on supported pixels; separate inferred remainder."""
    transform = target_camera @ np.linalg.inv(atlas['reference'])
    pixels = warp(atlas['completed_rgb'], transform, shape, border=(0, 0, 0))
    preferred = warp(atlas['donor'].astype(np.float32), transform, shape, nearest=True, border=-1).astype(np.int16)
    candidate = warp(atlas['observed'].astype(np.float32), transform, shape) == 1
    observed = np.zeros(shape, bool)
    for index in np.unique(preferred[candidate]):
        if index < 0:
            continue
        matrix = target_camera @ np.linalg.inv(atlas['camera'][index])
        complete = warp(atlas['native_clean'][index].astype(np.float32), matrix, shape) == 1
        take = candidate & (preferred == index) & complete
        if take.any():
            original = warp(frames[index], matrix, shape)
            pixels[take] = original[take]
            observed[take] = True
    return pixels, observed
