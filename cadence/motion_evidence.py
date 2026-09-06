"""Dense compatibility with proposed geometry, never compositing ownership.

These labels describe observed pixel agreement conditional on supplied candidate
transforms. They do not prove object identity, complete silhouettes, alpha,
occlusion order, or the absence of a redraw. In particular, flat regions and
multiple compatible motions remain ambiguous instead of becoming mask holes.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from cadence.camera import CameraPath


AMBIGUOUS = -1
UNEXPLAINED = -2
UNOBSERVED = -3


@dataclass(frozen=True)
class MotionEvidence:
    matrices: np.ndarray
    measured: np.ndarray
    residuals: np.ndarray
    valid: np.ndarray
    compatible: np.ndarray
    labels: np.ndarray
    texture: np.ndarray
    noise_sigma: float
    fit_tolerance: float
    separation_margin: float

    def summary(self):
        return dict(scope='conditional pixel compatibility, not object masks or alpha',
                    noise_sigma=self.noise_sigma, fit_tolerance=self.fit_tolerance,
                    separation_margin=self.separation_margin,
                    measured_candidates=self.measured.tolist(),
                    unique_fraction=float((self.labels >= 0).mean()),
                    ambiguous_fraction=float((self.labels == AMBIGUOUS).mean()),
                    unexplained_fraction=float((self.labels == UNEXPLAINED).mean()),
                    unobserved_fraction=float((self.labels == UNOBSERVED).mean()),
                    candidate_unique_pixels=[int((self.labels == i).sum())
                                             for i in range(len(self.matrices))])


def _frames(first, second):
    first, second = np.asarray(first), np.asarray(second)
    if (first.shape != second.shape or first.ndim != 3 or first.shape[-1] != 3
            or min(first.shape[:2]) < 16):
        raise ValueError('matching BGR images at least 16x16 are required')
    if any(not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 255
           for frame in (first, second)):
        raise ValueError('finite BGR values in 0..255 are required')
    return first.astype(np.float32), second.astype(np.float32)


def spatial_noise(image):
    """Robust high-pass estimate on lower-gradient pixels, not a noise oracle."""
    low = cv2.GaussianBlur(image, (9, 9), 1.)
    gray = cv2.cvtColor(low, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    gradient = np.hypot(gx, gy)
    eligible = gradient <= np.percentile(gradient[2:-2, 2:-2], 35)
    eligible[:2] = eligible[-2:] = False
    eligible[:, :2] = eligible[:, -2:] = False
    if not eligible.any():
        return 0.
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    high = cv2.filter2D(image, cv2.CV_32F, kernel)
    return float(np.median(np.abs(high[eligible])) / (.67448975 * 6))


def compare_motion_pixels(first, second, matrices, *, minimum_tolerance=1.,
                          minimum_margin=1., noise_multiplier=2., measured=None):
    """Legacy IID-noise baseline on complete target patch footprints.

    The source warp precedes all filtering; smoothing and scale do not commute.
    Unique labels require texture, absolute fit, and separation from every other
    *observed* candidate. No invalid candidate footprint counts as disagreement.
    If even one alternative is unobserved at a pixel, uniqueness is withheld.
    Empty candidate lists yield UNOBSERVED, never implicit identity or background.
    Optional ``measured`` flags distinguish measured transforms from unfitted
    null competitors. A null can veto uniqueness but cannot receive a label.
    No input pixels are denoised or changed; filtered data are diagnostics only.
    """
    first, second = _frames(first, second)
    values = (minimum_tolerance, minimum_margin, noise_multiplier)
    if any(not np.isfinite(value) or value <= 0 for value in values):
        raise ValueError('positive finite evidence thresholds are required')
    matrices = np.asarray(matrices, np.float64)
    if matrices.size == 0:
        matrices = np.empty((0, 3, 3), np.float64)
    else:
        matrices = CameraPath(matrices).matrices.copy()
    measured = (np.ones(len(matrices), bool) if measured is None
                else np.array(measured, copy=True))
    if measured.dtype != np.bool_ or measured.shape != (len(matrices),):
        raise ValueError('measured flags must be boolean, one per candidate')
    h, w = first.shape[:2]
    noise = max(spatial_noise(first), spatial_noise(second))
    tolerance = max(float(minimum_tolerance), noise_multiplier * noise)
    margin = max(float(minimum_margin), .5 * noise)
    filtered_target = cv2.GaussianBlur(second, (9, 9), 1.)
    mean = cv2.boxFilter(filtered_target, cv2.CV_32F, (5, 5))
    square = cv2.boxFilter(filtered_target ** 2, cv2.CV_32F, (5, 5))
    texture = np.sqrt(np.maximum(square - mean ** 2, 0).mean(axis=2))
    residuals = np.full((len(matrices), h, w), np.inf, np.float32)
    valid = np.zeros((len(matrices), h, w), bool)
    for index, matrix in enumerate(matrices):
        warped = cv2.warpAffine(first, matrix[:2], (w, h), flags=cv2.INTER_LINEAR)
        footprint = cv2.warpAffine(np.ones((h, w), np.float32), matrix[:2], (w, h),
                                   flags=cv2.INTER_LINEAR)
        # Radius four for the target Gaussian plus radius two for patch error.
        complete = cv2.erode((footprint == 1).astype(np.uint8), np.ones((13, 13), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        difference = np.abs(cv2.GaussianBlur(warped, (9, 9), 1.) - filtered_target).mean(axis=2)
        error = cv2.boxFilter(difference, cv2.CV_32F, (5, 5))
        valid[index] = complete
        residuals[index, complete] = error[complete]
    compatible = valid & (residuals <= tolerance)
    labels = np.full((h, w), UNOBSERVED, np.int16)
    if len(matrices):
        observed = valid.any(axis=0)
        fits = compatible.any(axis=0)
        labels[observed] = UNEXPLAINED
        labels[fits] = AMBIGUOUS
        best = np.argmin(residuals, axis=0)
        sorted_error = np.sort(residuals, axis=0)
        separated = np.ones((h, w), bool)
        if len(matrices) > 1:
            both = np.isfinite(sorted_error[:2]).all(axis=0)
            separated[:] = False
            separated[both] = (sorted_error[1, both] - sorted_error[0, both]) > margin
        unique = (fits & (compatible.sum(axis=0) == 1) & valid.all(axis=0)
                  & measured[best] & separated & (texture > max(.75, .3 * noise)))
        labels[unique] = best[unique]
    for value in (matrices, measured, residuals, valid, compatible, labels, texture):
        value.setflags(write=False)
    return MotionEvidence(matrices, measured, residuals, valid, compatible, labels, texture,
                          noise, tolerance, margin)


@dataclass(frozen=True)
class GrainMotionEvidence(MotionEvidence):
    profiles: tuple
    structure_floor: float
    fine_z: np.ndarray
    source_band_sigma: np.ndarray
    fine_limit: float
    calibrated: np.ndarray

    def summary(self):
        from cadence.grain import finite_summary
        result = super().summary()
        result.update(noise_model='correlated source-selected bands',
                      profiles=[profile.summary() for profile in self.profiles],
                      structure_floor=finite_summary(self.structure_floor), fine_limit=self.fine_limit,
                      fine_disagreement_pixels=[int(((z > self.fine_limit) & valid).sum()) if calibrated else None
                          for z, valid, calibrated in zip(self.fine_z, self.valid, self.calibrated)],
                      source_band_sigma=finite_summary(self.source_band_sigma),
                      calibrated_candidates=self.calibrated.tolist(),
                      drawing_identity_inferred=False)
        for key in ('noise_sigma', 'fit_tolerance', 'separation_margin'):
            result[key] = finite_summary(result[key])
        return result


def compare_grain_motion_pixels(first, second, matrices, *, measured=None,
                                 minimum_tolerance=1., minimum_margin=1., fine_limit=4.):
    """Compare geometry with correlated-grain tolerance and a separate fine veto.

    Source pixels remain untouched. Structure and nuisance estimates are formed
    without choosing a motion or using agreement to select calibration patches.
    Filtered agreement never certifies unchanged artwork: the fine residual is
    retained separately, and ambiguous support is not a compositing mask.
    """
    from cadence.grain import grain_bands, local_contrast, profile_grain, transported_band_sigma

    if not np.isfinite(fine_limit) or fine_limit <= 0:
        raise ValueError('positive finite fine residual limit is required')
    first, second = _frames(first, second)
    base = compare_motion_pixels(first, second, matrices, measured=measured,
                                 minimum_tolerance=minimum_tolerance, minimum_margin=minimum_margin)
    profiles = (profile_grain(first), profile_grain(second))
    reliable = all(profile.reliable for profile in profiles)
    noise = float(max(profile.band_sigma[0, :3].max() for profile in profiles))
    tolerance = max(float(minimum_tolerance), 3 * max(profile.filtered_sigma for profile in profiles))
    margin = max(float(minimum_margin), max(profile.filtered_sigma for profile in profiles))
    structure_floor = max(.75, max(profile.contrast_floor for profile in profiles))
    texture = local_contrast(cv2.GaussianBlur(profiles[1].residual, (9, 9), 1.))
    texture[:30] = texture[-30:] = 0
    texture[:, :30] = texture[:, -30:] = 0
    h, w = first.shape[:2]
    valid = base.valid.copy()
    fine_z = np.full(base.residuals.shape, np.inf, np.float32)
    source_sigmas = []
    candidate_calibrated = []
    for index, matrix in enumerate(base.matrices):
        sigma, calibrated = transported_band_sigma(profiles[0], matrix)
        source_sigmas.append(sigma)
        candidate_calibrated.append(calibrated)
        support = cv2.warpAffine(np.ones((h, w), np.float32), matrix[:2], (w, h),
                                 flags=cv2.INTER_LINEAR) == 1
        valid[index] = cv2.erode(support.astype(np.uint8), np.ones((17, 17), np.uint8),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        warped = cv2.warpAffine(first, matrix[:2], (w, h), flags=cv2.INTER_LINEAR)
        z = np.zeros((h, w), np.float32)
        # The sum of marginal scales avoids assuming independent RGB or frames.
        for band, source_sigma, target_sigma in zip(grain_bands(warped - second), sigma, profiles[1].band_sigma):
            denominator = np.maximum(source_sigma + target_sigma, .5)
            z = np.maximum(z, (np.abs(band) / denominator).max(axis=2))
        if calibrated and reliable:
            fine_z[index, valid[index]] = z[valid[index]]
    source_sigmas = np.asarray(source_sigmas, np.float32).reshape(-1, 6, 5)
    calibrated = np.asarray(candidate_calibrated, bool) & reliable
    compatible = valid & (base.residuals <= tolerance) & (fine_z <= fine_limit)
    labels = np.full((h, w), UNOBSERVED, np.int16)
    if len(base.matrices):
        observed, fits = valid.any(axis=0), compatible.any(axis=0)
        labels[observed] = UNEXPLAINED
        labels[fits] = AMBIGUOUS
        best = base.residuals.argmin(axis=0)
        sorted_error = np.sort(base.residuals, axis=0)
        separated = np.ones((h, w), bool)
        if len(base.matrices) > 1:
            both = np.isfinite(sorted_error[:2]).all(axis=0)
            separated[:] = False
            separated[both] = sorted_error[1, both] - sorted_error[0, both] > margin
        selected_fits = np.take_along_axis(compatible, best[None], axis=0)[0]
        unique = (calibrated.all()
                  & selected_fits & (compatible.sum(axis=0) == 1) & valid.all(axis=0)
                  & base.measured[best] & separated & (texture > structure_floor))
        labels[unique] = best[unique]
        if not calibrated.all():
            labels[observed] = AMBIGUOUS
    for value in (valid, compatible, labels, texture, fine_z, source_sigmas, calibrated):
        value.setflags(write=False)
    return GrainMotionEvidence(base.matrices, base.measured, base.residuals, valid, compatible,
        labels, texture, noise, tolerance, margin, profiles, structure_floor, fine_z, source_sigmas, fine_limit, calibrated)
