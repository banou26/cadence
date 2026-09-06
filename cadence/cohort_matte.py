"""Observed-background matting of an aligned, held drawing cohort.

This experimental module does not infer drawing schedules, camera transforms,
or object instances. It estimates a shared scalar transmission in
``I_k = P + q * B_k`` from source RGB and genuinely observed backgrounds.
Unknown boundary coverage is never converted into an opaque foreground label.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CohortMatteConfig:
    source_sigma: float = 1.5
    background_sigma: float = 1.5
    maximum_q_sigma: float = .12
    maximum_standardized_residual: float = 3.
    maximum_loo_q_spread: float = .35
    opaque_q_upper: float = .15
    core_radius: int = 4
    search_radius: int = 32
    physical_tolerance_sigma: float = 3.


@dataclass
class CohortMatte:
    alpha: np.ndarray
    known: np.ndarray
    measured: np.ndarray
    opaque_core: np.ndarray
    unknown: np.ndarray
    search_domain: np.ndarray
    q_unconstrained: np.ndarray
    premultiplied_offset: np.ndarray
    transmission_fit_valid: np.ndarray
    physical_alpha_compatible: np.ndarray
    q_sigma: np.ndarray
    fit_residual: np.ndarray
    holdout_residual: np.ndarray
    holdout_q_spread: np.ndarray
    observed_background: np.ndarray
    state: np.ndarray
    report: dict


def _fit(images, backgrounds, config):
    image_mean = images.mean(axis=0)
    background_mean = backgrounds.mean(axis=0)
    di = images - image_mean
    db = backgrounds - background_mean
    excitation = np.sum(db * db, axis=(0, 3))
    cross = np.sum(di * db, axis=(0, 3))
    q = np.divide(cross, excitation, out=np.zeros_like(cross), where=excitation > 1e-8)
    noise = np.sqrt(config.source_sigma ** 2 +
                    np.clip(q, 0, 1) ** 2 * config.background_sigma ** 2)
    q_sigma = np.divide(noise, np.sqrt(excitation),
                        out=np.full_like(noise, np.inf), where=excitation > 1e-8)
    premultiplied = image_mean - q[..., None] * background_mean
    prediction = premultiplied[None] + q[None, ..., None] * backgrounds
    residual = np.max(np.abs(images - prediction), axis=(0, 3)) / noise
    return q, q_sigma, premultiplied, residual, image_mean, background_mean


def _validate(images, backgrounds, valid, masks, config):
    arrays = [np.asarray(value) for value in (images, backgrounds, valid, masks)]
    images, backgrounds, valid, masks = arrays
    if (images.ndim != 4 or images.shape[-1] != 3 or len(images) < 3 or
            min(images.shape[1:3]) < 2 or backgrounds.shape != images.shape or
            valid.shape != images.shape[:3] or valid.dtype != bool or
            masks.shape != valid.shape or masks.dtype != bool):
        raise ValueError('need at least three aligned RGB images, matching backgrounds and boolean masks')
    if (not np.isfinite(images).all() or not np.isfinite(backgrounds).all() or
            images.min() < 0 or images.max() > 255 or
            backgrounds.min() < 0 or backgrounds.max() > 255):
        raise ValueError('source and observed background RGB must be finite on a 0..255 scale')
    if (not all(np.isfinite(value) for value in vars(config).values()) or
            config.source_sigma <= 0 or config.background_sigma < 0 or
            not 0 < config.maximum_q_sigma < 1 or
            config.maximum_standardized_residual <= 0 or
            config.maximum_loo_q_spread <= 0 or not 0 < config.opaque_q_upper < 1 or
            config.core_radius < 1 or config.search_radius < config.core_radius or
            config.physical_tolerance_sigma < 0):
        raise ValueError('invalid cohort matte settings')
    return images.astype(np.float32), backgrounds.astype(np.float32), valid, masks


def fit_cohort_matte(images, backgrounds, background_valid, coarse_masks, *,
                     config=CohortMatteConfig()):
    """Fit an aligned held cohort without creating RGB or filling background.

    ``alpha`` is NaN wherever ``known`` is false. Prior opaque cores are marked
    separately from physically measured alpha. They are the stable intersection
    of coarse interiors, not a claim of independently verified opacity.

    Exterior alpha requires all backgrounds to be observed, an identifiable
    regression, leave-one-source-out agreement, physical RGB feasibility, and a
    connected path to a prior core through accepted alpha. Spatial search
    dilation only defines where to test evidence; it is never the final mask.
    """
    images, backgrounds, valid, masks = _validate(
        images, backgrounds, background_valid, coarse_masks, config)
    count, height, width, _ = images.shape
    prior = np.all(masks, axis=0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
        (2 * config.core_radius + 1, 2 * config.core_radius + 1))
    core = cv2.erode(prior.astype(np.uint8), kernel,
                    borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    hold_noise = config.source_sigma * np.sqrt(2.)
    raw_hold = np.max(images.max(axis=0) - images.min(axis=0), axis=2)
    core &= raw_hold <= config.maximum_standardized_residual * hold_noise
    union = np.any(masks, axis=0)
    distance = cv2.distanceTransform((~union).astype(np.uint8), cv2.DIST_L2, 5)
    domain = union | (distance <= config.search_radius)
    observed = np.all(valid, axis=0)
    q, q_sigma, premultiplied, residual, _, _ = _fit(images, backgrounds, config)
    q_loo, holdout_errors = [], []
    for heldout in range(count):
        train = np.arange(count) != heldout
        local_q, local_sigma, local_p, _, _, background_mean = _fit(
            images[train], backgrounds[train], config)
        prediction = local_p + local_q[..., None] * backgrounds[heldout]
        # The uncertainty gate below prevents weakly excited fits from gaining
        # acceptance through a large prediction-uncertainty denominator.
        delta_background = backgrounds[heldout] - background_mean
        base_variance = (config.source_sigma ** 2 + np.clip(local_q, 0, 1) ** 2 *
                         config.background_sigma ** 2) * (1 + 1 / (count - 1))
        finite_sigma = np.isfinite(local_sigma)
        safe_sigma = np.where(finite_sigma, local_sigma, 0)
        denominator = np.sqrt(base_variance[..., None] +
                              safe_sigma[..., None] ** 2 * delta_background ** 2)
        error = np.divide(np.abs(images[heldout] - prediction), denominator,
                          out=np.full_like(prediction, np.inf),
                          where=finite_sigma[..., None] & (denominator > 0))
        holdout_errors.append(error.max(axis=2))
        q_loo.append(local_q)
    q_loo = np.stack(q_loo)
    holdout = np.max(holdout_errors, axis=0)
    spread = np.max(np.abs(q_loo - q[None]), axis=0)
    sigma = np.sqrt(config.source_sigma ** 2 +
                    np.clip(q, 0, 1) ** 2 * config.background_sigma ** 2)
    tolerance = config.physical_tolerance_sigma * sigma
    physical = ((premultiplied.min(axis=2) >= -tolerance) &
                (premultiplied.max(axis=2) <= 255 * (1 - np.clip(q, 0, 1)) + tolerance))
    transmission_valid = (domain & observed & (q_sigma <= config.maximum_q_sigma) &
                (residual <= config.maximum_standardized_residual) &
                (holdout <= config.maximum_standardized_residual) &
                (spread <= config.maximum_loo_q_spread) &
                (q >= -2 * q_sigma) & (q <= 1 + 2 * q_sigma))
    measured = transmission_valid & physical
    clipped_q = np.clip(q, 0, 1)
    # Exact opacity needs both near-zero transmission and direct same-art
    # agreement. The coarse prior alone only creates separately flagged cores.
    opaque = measured & (q + 2 * q_sigma <= config.opaque_q_upper) & (
        raw_hold <= config.maximum_standardized_residual * hold_noise)
    measured_alpha = 1 - clipped_q
    measured_alpha[opaque] = 1
    background_error = np.max(np.abs(images - backgrounds), axis=(0, 3))
    background = (domain & observed &
        (background_error <= config.maximum_standardized_residual *
         np.sqrt(config.source_sigma ** 2 + config.background_sigma ** 2)))
    # A tested foreground extension must be connected to the coherent prior.
    # No minimum-area filter: one-pixel-wide artwork remains eligible.
    fg = core | (measured & (measured_alpha > .01))
    _, labels = cv2.connectedComponents(fg.astype(np.uint8), connectivity=8)
    seed_labels = np.unique(labels[core])
    connected = fg & np.isin(labels, seed_labels[seed_labels != 0])
    measured &= connected | background
    # Background evidence is an explicit competitor, not a default label.
    measured &= ~(background & (measured_alpha > .15))
    alpha = np.full((height, width), np.nan, np.float32)
    alpha[measured] = measured_alpha[measured]
    alpha[background & ~core] = 0
    alpha[core] = 1
    known = np.isfinite(alpha)
    state = np.zeros((height, width), np.uint8)
    state[background & ~core] = 4
    state[measured] = 3
    state[opaque & measured] = 2
    state[core] = 1
    unknown = domain & ~known
    extension = known & (~union) & (np.nan_to_num(alpha) > .01)
    report = dict(source_count=count, pixels=height * width,
        prior_union_pixels=int(union.sum()), opaque_prior_core_pixels=int(core.sum()),
        search_domain_pixels=int(domain.sum()), complete_background_pixels=int(observed.sum()),
        complete_background_in_domain=int((observed & domain).sum()),
        measured_alpha_pixels=int(measured.sum()), observed_background_pixels=int(background.sum()),
        valid_transmission_fit_pixels=int(transmission_valid.sum()),
        valid_transmission_not_alpha_compatible_pixels=int((transmission_valid & ~physical).sum()),
        unknown_domain_pixels=int(unknown.sum()), exterior_extension_pixels=int(extension.sum()),
        exterior_opaque_extension_pixels=int((extension & (alpha == 1)).sum()),
        independent_ground_truth_available=False, source_rgb_modified=False,
        physical_opacity_of_prior_core_verified=False,
        state_codes={'unknown': 0, 'prior_opaque_core': 1, 'measured_opaque': 2,
                     'measured_coverage': 3, 'observed_background': 4},
        limitations=['Aligned common drawing schedule is supplied, not inferred.',
                     'Coarse interior constraints are explicit priors, not observed opacity truth.',
                     'Prediction is leave-one-source-out, but not independent object/alpha truth.',
                     'No missing plate fill or unknown-coverage fallback is provided.'])
    return CohortMatte(alpha, known, measured, core, unknown, domain, q, premultiplied,
                       transmission_valid, physical, q_sigma,
                       residual, holdout, spread, background, state, report)
