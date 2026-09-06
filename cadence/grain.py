"""Source-only, band-matched nuisance calibration for spatially correlated grain.

Low-structure tiles are selected without motion candidates or temporal residuals.
Their detrended variation may include authored texture: these are empirical
nuisance estimates, not proof of grain, clean artwork, or calibrated probabilities.
"""
from dataclasses import dataclass

import cv2
import numpy as np


FINE_KERNELS = (np.eye(9, dtype=np.float32) / 9,
                np.fliplr(np.eye(9, dtype=np.float32)) / 9,
                np.ones((1, 9), np.float32) / 9,
                np.ones((9, 1), np.float32) / 9)


def finite_summary(values):
    """Encode unknown calibration as null, not nonstandard JSON Infinity."""
    values = np.asarray(values)
    return np.where(np.isfinite(values), values, None).tolist()


def _channels(image):
    b, g, r = cv2.split(image)
    return np.stack((b, g, r, (b - r) / 2, g - (b + r) / 2), axis=2)


def _mad(values):
    return np.median(np.abs(values - np.median(values, axis=0)), axis=0) / .67448975


def grain_bands(image):
    """Finite target-space fine filters, including two opponent-color channels."""
    channels = _channels(image)
    high = channels - cv2.GaussianBlur(channels, (9, 9), 1.)
    yield channels
    yield high
    for kernel in FINE_KERNELS:
        yield cv2.filter2D(high, cv2.CV_32F, kernel)


def local_contrast(image):
    mean = cv2.boxFilter(image, cv2.CV_32F, (5, 5))
    square = cv2.boxFilter(image ** 2, cv2.CV_32F, (5, 5))
    return np.sqrt(np.maximum(square - mean ** 2, 0).mean(axis=2))


@dataclass(frozen=True)
class GrainProfile:
    residual: np.ndarray
    calibration: np.ndarray
    band_sigma: np.ndarray
    filtered_sigma: float
    contrast_floor: float
    reliable: bool
    selected_tiles: tuple
    candidate_tiles: int

    def summary(self):
        return dict(model='source-selected, detrended correlated-variation proxy',
                    reliable=self.reliable, candidate_tiles=self.candidate_tiles,
                    selected_tiles=len(self.selected_tiles), calibration_pixels=int(self.calibration.sum()),
                    band_sigma=finite_summary(self.band_sigma), filtered_sigma=finite_summary(self.filtered_sigma),
                    contrast_floor=finite_summary(self.contrast_floor), detrending_kernel=49, detrending_sigma=8.,
                    fine_filter_radius=8,
                    limitations=['Authored fine texture may contribute to these nuisance estimates.',
                                 'Variation broader than the detrending scale is not a grain estimate.',
                                 'No Gaussian tail probability or independent-pixel count is claimed.'])


def profile_grain(image):
    """Measure filtered amplitudes and texture envelopes on source-selected tiles."""
    image = np.asarray(image, np.float32)
    if (image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 16
            or not np.isfinite(image).all() or image.min() < 0 or image.max() > 255):
        raise ValueError('finite BGR image at least 16x16 in 0..255 is required')
    h, w = image.shape[:2]
    coarse = cv2.GaussianBlur(image, (49, 49), 8.)
    residual = image - coarse
    gradient = np.sqrt((cv2.Sobel(coarse, cv2.CV_32F, 1, 0) ** 2
                        + cv2.Sobel(coarse, cv2.CV_32F, 0, 1) ** 2).mean(axis=2)) / 8
    margin = 32
    size = 16 if min(h, w) < 128 else 32
    tiles = []
    for y in range(margin, h - margin - size + 1, size):
        for x in range(margin, w - margin - size + 1, size):
            score = float(np.percentile(gradient[y:y + size, x:x + size], 90))
            tiles.append((score, y, x))
    count = min(len(tiles), max(6, int(np.ceil(len(tiles) * .25))))
    selected = sorted(tiles)[:count]
    calibration = np.zeros((h, w), bool)
    for _, y, x in selected:
        calibration[y:y + size, x:x + size] = True
    filtered = cv2.GaussianBlur(residual, (9, 9), 1.)
    contrast = local_contrast(filtered)
    bands = []
    for band in grain_bands(residual):
        values = [_mad(band[y:y + size, x:x + size].reshape(-1, 5)) for _, y, x in selected]
        bands.append(np.median(values, axis=0) if values else np.full(5, np.inf))
    sigmas = [_mad(filtered[y:y + size, x:x + size].reshape(-1, 3)) for _, y, x in selected]
    filtered_sigma = float(np.median(sigmas, axis=0).max()) if sigmas else np.inf
    # Median tile quantiles avoid a single fine-ink tile setting the whole image's floor.
    contrast95 = [float(np.percentile(contrast[y:y + size, x:x + size], 95)) for _, y, x in selected]
    contrast_floor = 1.5 * float(np.median(contrast95)) if contrast95 else np.inf
    band_sigma = np.asarray(bands, np.float32)
    reliable = count >= 6 and calibration.sum() >= 1024
    for value in (residual, calibration, band_sigma):
        value.setflags(write=False)
    return GrainProfile(residual, calibration, band_sigma, filtered_sigma, contrast_floor,
                        bool(reliable), tuple((y, x, size) for _, y, x in selected), len(tiles))


def transported_band_sigma(profile, matrix, *, raw_only=False):
    """Transport measured source variation before applying the target fine filters.

    The calibration support is fixed before the transform. It is never selected
    from image agreement, a winning residual, target artwork, or accepted labels.
    ``raw_only`` skips the unused fine filters for center-sample comparisons.
    """
    h, w = profile.calibration.shape
    warped = cv2.warpAffine(profile.residual, matrix[:2], (w, h), flags=cv2.INTER_LINEAR)
    support = cv2.warpAffine(profile.calibration.astype(np.float32), matrix[:2], (w, h),
                             flags=cv2.INTER_LINEAR) == 1
    support = cv2.erode(support.astype(np.uint8), np.ones((17, 17), np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    if support.sum() < 128:
        return np.full((1 if raw_only else 6, 5), np.inf, np.float32), False
    bands = grain_bands(warped)
    values = np.asarray([_mad(next(bands)[support])] if raw_only
                        else [_mad(band[support]) for band in bands], np.float32)
    return values, bool(profile.reliable)
