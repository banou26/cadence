"""Conventional foreground-color inference with unchanged supplied coverage.

This diagnostic does not recover opacity, instance ownership, or hidden plates.
Estimated colors are not evidence that a pixel has become known.
"""
import numpy as np


def estimate_foreground_colors(image, alpha, *, estimator=None):
    """Return premultiplied color candidates and separate inference support.

    Code-value BGR inputs and offsets use 0..255. The estimator operates on
    0..1 channel values; its channel-independent objective also accepts BGR.
    Its background is returned only for round-trip diagnostics, not rendering.
    """
    image, alpha = np.asarray(image), np.asarray(alpha)
    if (image.ndim != 3 or image.shape[2] != 3 or alpha.shape != image.shape[:2]
            or min(alpha.shape) < 2 or not np.isfinite(image).all()
            or not np.isfinite(alpha).all() or np.any(image < 0)
            or np.any(image > 255) or np.any(alpha < 0) or np.any(alpha > 1)):
        raise ValueError('finite bounded BGR image and matching alpha required')
    image = image.astype(np.float32)
    alpha = alpha.astype(np.float32)
    if estimator is None:
        from pymatting import estimate_foreground_ml
        estimator = estimate_foreground_ml
    foreground, background = estimator(image / 255, alpha, return_background=True)
    foreground, background = np.asarray(foreground), np.asarray(background)
    if foreground.shape != image.shape or background.shape != image.shape:
        raise ValueError('foreground estimator returned mismatched geometry')
    failed = ~(np.isfinite(foreground).all(axis=2) & np.isfinite(background).all(axis=2))
    failed |= np.any((foreground < 0) | (foreground > 1), axis=2)
    failed |= np.any((background < 0) | (background > 1), axis=2)
    foreground = np.where(failed[..., None], image / 255, foreground).astype(np.float32)
    background = np.where(failed[..., None], image / 255, background).astype(np.float32)
    naive = alpha[..., None] * image
    offset = alpha[..., None] * foreground * 255
    opaque, transparent = alpha == 1, alpha == 0
    offset[opaque] = image[opaque]
    offset[transparent] = 0
    inferred = ~opaque & ~transparent
    return dict(offset_ml=offset, offset_alpha_source=naive,
                fitted_background_diagnostic=background * 255,
                alpha=alpha.copy(), attenuation=1-alpha,
                inferred_support=inferred, failed_support=failed & inferred,
                source_exact_opaque=opaque)


def error_summary(reference, candidate, support):
    """Summarize actual code-value residuals only on a declared support set."""
    values = np.abs(np.asarray(candidate, np.float64) - reference)[support]
    if not values.size:
        return dict(pixels=0, mean=None, p95=None, max=None)
    return dict(pixels=int(np.count_nonzero(support)), mean=float(values.mean()),
                p95=float(np.percentile(values, 95)), max=float(values.max()))
