"""Source-anchored rendering of camera motion and screen-held drawings.

Frames are float32 BGR in 0..255. Drawing identity is piecewise constant;
only the fitted camera transform is interpolated. A screen-held layer uses
premultiplied color and an alpha matte, including the old background's removal
from mixed edge pixels. Missing background observations are reported explicitly.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
from scipy.sparse.linalg import spsolve


def warp_image(image, transform, shape=None, *, nearest=False, border=0):
    """Resample using a source-to-destination transform; borders are constant."""
    h, w = image.shape[:2] if shape is None else shape
    return cv2.warpAffine(
        image, np.asarray(transform, np.float64)[:2], (w, h),
        flags=cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=border,
    )


def warp_validity(valid, transform, shape=None):
    """Conservatively mark destinations with a fully valid cubic footprint.

    Cubic interpolation may use four source samples on each axis, including
    negative weights. Warping an all-ones image cannot measure this support:
    partial support can round to one or overshoot above one. A two-pixel source
    erosion followed by nearest sampling accepts only complete neighborhoods.
    """
    interior = cv2.erode(np.asarray(valid, np.uint8), np.ones((5, 5), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return warp_image(interior, transform, shape, nearest=True) > 0


def refine_alpha(image, mask, radius=3):
    """Solve the closed-form matting Laplacian in a narrow uncertain band.

    The local color-line model is Levin, Lischinski and Weiss (CVPR 2006).
    Only windows touching unknown pixels enter the solve; definite interior and
    exterior values remain fixed. This refines a silhouette, not its semantics.
    """
    mask = np.asarray(mask, bool)
    if not mask.any() or mask.all():
        return mask.astype(np.float32)
    core = binary_erosion(mask, iterations=radius, border_value=1)
    outer = binary_dilation(mask, iterations=radius)
    # Thin structures can lack an eroded core. Keep their medial pixels as
    # constraints so the color-line solve cannot erase an entire appendage.
    dist = distance_transform_edt(mask)
    ridge = (dist >= cv2.dilate(dist.astype(np.float32), np.ones((3, 3), np.uint8)))
    core |= ridge & mask & (dist >= 1.0)
    unknown = outer & ~core
    h, w = mask.shape
    yy, xx = np.nonzero(binary_dilation(unknown))
    valid = (yy > 0) & (yy < h - 1) & (xx > 0) & (xx < w - 1)
    yy, xx = yy[valid], xx[valid]
    ids = np.arange(h * w, dtype=np.int32).reshape(h, w)
    offsets = np.array([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    indices = ids[yy[:, None] + offsets[:, 0], xx[:, None] + offsets[:, 1]]
    colors = image.reshape(-1, 3)[indices].astype(np.float64) / 255.0
    centered = colors - colors.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centered, centered) / 9
    covariance += (1e-5 / 9) * np.eye(3)
    inv_cov = np.linalg.inv(covariance)
    local = np.eye(9)[None] - (1 + np.einsum(
        'nki,nij,nlj->nkl', centered, inv_cov, centered)) / 9
    rows = np.broadcast_to(indices[:, :, None], local.shape).reshape(-1)
    cols = np.broadcast_to(indices[:, None, :], local.shape).reshape(-1)
    lap = sparse.coo_matrix((local.reshape(-1), (rows, cols)),
                            shape=(h * w, h * w)).tocsr()
    ui = np.flatnonzero(unknown)
    alpha = core.astype(np.float64).reshape(-1)
    # A weak seed prior resolves completely flat, unidentifiable neighborhoods.
    lhs = lap[ui][:, ui] + sparse.eye(len(ui), format='csr') * 1e-4
    rhs = -(lap @ alpha)[ui] + mask.reshape(-1)[ui] * 1e-4
    alpha[ui] = spsolve(lhs, rhs)
    return np.clip(alpha.reshape(h, w), 0, 1).astype(np.float32)


def minimum_opacity(image, background):
    """Smallest alpha admitting a foreground color in [0,255] for this I and B.

    The necessary premultiplied constraints are 0 <= I-(1-alpha)*B <= 255*alpha.
    Feasibility does not establish that the background or matte is correct.
    """
    image, background = np.asarray(image, np.float32), np.asarray(background, np.float32)
    if image.shape != background.shape or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError('image and background must have matching (H,W,3) shapes')
    if (not np.isfinite(image).all() or not np.isfinite(background).all()
            or image.min() < 0 or image.max() > 255
            or background.min() < 0 or background.max() > 255):
        raise ValueError('image and background must be finite colors in 0..255')
    darker = (background - image) / np.maximum(background, 1e-6)
    lighter = (image - background) / np.maximum(255 - background, 1e-6)
    return np.clip(np.maximum(darker, lighter).max(axis=2), 0, 1).astype(np.float32)


@dataclass
class FrameLayers:
    """One observed drawing, its screen matte, and an observed-background map."""

    alpha: np.ndarray
    background: np.ndarray
    donor: np.ndarray
    inferred: np.ndarray


class LayeredRenderer:
    """Fit screen mattes and render source drawings under a continuous camera.

    `screen_masks` may be supplied for controlled evaluations. Otherwise the motion
    segmentation stage estimates them from the input sequence. Optional boolean
    `donor_world_masks` positively identify usable background donors, independently
    of screen support: an omitted screen object need not be known world content.
    This version models one camera layer plus screen-held drawings; diagnostics
    expose unobserved fill.
    """

    def __init__(self, frames, camera, screen_masks=None, *, matte_radius=None,
                 analysis_width=None, progress=None, donor_world_masks=None):
        self.frames = np.asarray(frames)
        if self.frames.ndim != 4 or self.frames.shape[-1] != 3:
            raise ValueError('frames must have shape (N,H,W,3)')
        if self.frames.dtype != np.float32:
            raise ValueError('frames must be float32 BGR in 0..255')
        if not np.isfinite(self.frames).all():
            raise ValueError('frames contain non-finite values')
        if not len(self.frames) or self.frames.min() < 0 or self.frames.max() > 255:
            raise ValueError('frames must be nonempty and use the 0..255 scale')
        if matte_radius is not None and (not isinstance(matte_radius, int) or matte_radius < 1):
            raise ValueError('matte_radius must be a positive integer')
        if analysis_width is not None and (not isinstance(analysis_width, int) or analysis_width < 16):
            raise ValueError('analysis_width must be an integer of at least 16')
        if len(camera.matrices) != len(frames):
            raise ValueError('camera and frames have different lengths')
        self.camera = camera
        self.n, self.h, self.w = frames.shape[:3]
        self.progress = progress
        self.matte_radius = matte_radius or 3
        self.diagnostics = []
        self.segmentation = []
        if screen_masks is None:
            from .segmentation import segment_screen
            screen_masks, self.segmentation = segment_screen(
                frames, camera, max_width=analysis_width or self.w,
                progress=(lambda i, n: progress(
                    i, dict(stage='segmentation', frame=i, total=n))) if progress else None)
            if matte_radius is None and self.segmentation:
                analysis_width = self.segmentation[0]['analysis_width']
                self.matte_radius = max(3, int(np.ceil(2 * self.w / analysis_width)))
        self.masks = np.asarray(screen_masks, bool)
        if self.masks.shape != frames.shape[:3]:
            raise ValueError('screen masks must have shape (N,H,W)')
        self.donor_world_masks = None
        if donor_world_masks is not None:
            donor_world_masks = np.asarray(donor_world_masks)
            if donor_world_masks.shape != frames.shape[:3] or donor_world_masks.dtype != np.bool_:
                raise ValueError('donor world masks must be boolean with shape (N,H,W)')
            self.donor_world_masks = donor_world_masks
        self._layers = {}
        self._alpha = {}
        self._inv = np.linalg.inv(camera.matrices)

    def matte(self, index):
        """Return a cached soft screen-held matte for one source frame."""
        if index not in self._alpha:
            self._alpha[index] = refine_alpha(
                self.frames[index], self.masks[index], self.matte_radius)
        return self._alpha[index]

    def release_before(self, index):
        """Release cached layers before a sequential export's current position."""
        for cache in (self._layers, self._alpha):
            for key in list(cache):
                if key < index:
                    del cache[key]

    def prepare(self, index):
        """Recover background from other inputs where this drawing hides it.

        The current input supplies every unoccluded pixel. Nearest temporal donors
        fill only the foreground support. Explicit donor confidence is intersected
        before validating the full cubic footprint. Pixels without any eligible
        donor are inpainted and retained in `inferred`; rejected observations are
        counted separately rather than silently treated as clean background.
        """
        if index in self._layers:
            return self._layers[index]
        image = self.frames[index]
        alpha = self.matte(index)
        support = alpha > .005
        background = image.copy()
        donor = np.full((self.h, self.w), index, np.int32)
        donor[support] = -1
        remaining = support.copy()
        confidence_rejected = np.zeros((self.h, self.w), bool)
        for j in sorted(range(self.n), key=lambda j: abs(j - index)):
            if j == index or not remaining.any():
                continue
            transform = self.camera.matrices[index] @ self._inv[j]
            clean = ~binary_dilation(self.masks[j], iterations=self.matte_radius + 1)
            valid = warp_validity(clean, transform)
            if self.donor_world_masks is not None:
                confident = warp_validity(clean & self.donor_world_masks[j], transform)
                confidence_rejected |= remaining & valid & ~confident
                valid = confident
            take = remaining & valid
            if not take.any():
                continue
            candidate = warp_image(self.frames[j], transform)
            background[take] = candidate[take]
            donor[take] = j
            remaining[take] = False
        if remaining.any():
            # Deterministic spatial inference is a last resort, never labelled
            # as an observation. NS avoids Telea's 8-bit brightness overshoot.
            for c in range(3):
                background[:, :, c] = cv2.inpaint(
                    background[:, :, c].copy(), remaining.astype(np.uint8),
                    3, cv2.INPAINT_NS)
        background = np.clip(background, 0, 255)
        alpha = self._temporal_alpha(index, alpha, background, remaining)
        temporal_change = np.abs(alpha - self._alpha[index])
        minimum = minimum_opacity(image, background)
        infeasible = alpha + 1e-5 < minimum
        physical_change = np.maximum(minimum - alpha, 0)
        alpha = np.maximum(alpha, minimum)
        result = FrameLayers(alpha, background, donor, remaining)
        self._layers[index] = result
        self.diagnostics.append(dict(
            frame=index, screen_pixels=int(self.masks[index].sum()),
            mixed_edge_pixels=int(((alpha > .005) & (alpha < .995)).sum()),
            inferred_background_pixels=int(remaining.sum()),
            donor_confidence_provided=self.donor_world_masks is not None,
            donor_confidence_rejected_pixels=int(confidence_rejected.sum()),
            inferred_after_donor_confidence_rejection_pixels=int((remaining & confidence_rejected).sum()),
            infeasible_matte_pixels=int(infeasible.sum()),
            physical_alpha_mean_change=float(physical_change.mean()),
            temporal_alpha_changed_pixels=int(np.count_nonzero(
                temporal_change > .05)),
            temporal_alpha_mean_change=float(temporal_change.mean()),
        ))
        if self.progress:
            self.progress(index, self.diagnostics[-1])
        return result

    def _temporal_alpha(self, index, alpha, background, inferred):
        # For a held cel, I_j - I_i = (1-alpha) * (B_j - B_i).
        # Multiple background colors therefore identify antialias coverage
        # without guessing the foreground color from its nearest interior.
        band = binary_dilation(self.masks[index], iterations=self.matte_radius)
        band &= ~binary_erosion(self.masks[index], iterations=self.matte_radius)
        if not band.any():
            return alpha
        image = self.frames[index]
        prior = 1 - alpha
        numerator = np.zeros(alpha.shape, np.float32)
        denominator = np.zeros(alpha.shape, np.float32)
        for j in range(max(0, index - 3), min(self.n, index + 4)):
            if j == index:
                continue
            core = binary_erosion(self.masks[index] & self.masks[j],
                                   iterations=1) & (alpha > .995)
            if not core.any():
                continue
            di = self.frames[j] - image
            smooth_difference = cv2.GaussianBlur(di, (0, 0), 1)
            detail = (di - smooth_difference)[core]
            noise = 1.4826 * float(np.median(np.abs(detail - np.median(detail, axis=0))))
            held_core = core & (np.max(np.abs(smooth_difference), axis=2)
                                <= max(0.75, 0.8 * noise))
            held_boundary = binary_dilation(held_core, iterations=2 * self.matte_radius + 1)
            # A low color-line residual also fits a redraw whose color change
            # follows the background. Only a nearby unchanged opaque interior
            # provides evidence that the drawing itself was actually held.
            transform = self.camera.matrices[j] @ self._inv[index]
            other_bg = warp_image(background, transform)
            good_bg = warp_validity(~inferred, transform)
            db = other_bg - background
            energy = np.sum(db * db, axis=2)
            cross = np.sum(db * di, axis=2)
            q = np.clip(cross / np.maximum(energy, 1), 0, 1)
            residual = np.mean((di - q[:, :, None] * db) ** 2, axis=2)
            stable = cv2.GaussianBlur(np.minimum(np.mean(di * di, axis=2), 100), (0, 0), 2)
            # Large redraw neighborhoods do not constrain this cel's matte.
            weight = np.exp(-residual / 12) * np.exp(-stable / 75)
            weight *= band & held_boundary & good_bg & ~inferred & (energy > 12)
            numerator += weight * cross
            denominator += weight * energy
        q = np.clip((numerator + 25 * prior) / (denominator + 25), 0, 1)
        refined = np.where(band, 1 - q, alpha)
        refined[refined < .01] = 0
        refined[refined > .99] = 1
        return refined.astype(np.float32)

    def render(self, time, *, return_info=False):
        """Render at source-frame time, preserving exact values at integers.

        Outside the photographed interval the nearest endpoint is held. At fractional
        times the current drawing remains current, even immediately before a redraw.
        """
        if not np.isfinite(time):
            raise ValueError('time must be finite')
        time = float(np.clip(time, 0, self.n - 1))
        nearest = round(time)
        if abs(time - nearest) < 1e-8:
            out = self.frames[nearest].copy()
            return (out, dict(frame=nearest, inferred_pixels=0)) if return_info else out
        index = int(np.floor(time))
        layer = self.prepare(index)
        transform = self.camera.at(time) @ self._inv[index]
        bg = warp_image(layer.background, transform)
        valid = warp_validity(np.ones((self.h, self.w), bool), transform)
        if not valid.all():
            # Offscreen drawing identity is unknown. A neighboring raw frame
            # could introduce a future pose here, even when its screen mask is
            # clear. Extend only the current source and report the inference.
            reflected = cv2.warpAffine(layer.background, transform[:2], (self.w, self.h),
                                       flags=cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_REFLECT_101)
            bg[~valid] = reflected[~valid]
        bg = np.clip(bg, 0, 255)
        q = 1 - layer.alpha[:, :, None]
        out = self.frames[index] - q * layer.background + q * bg
        inferred = ~warp_validity(~layer.inferred, transform)
        visible = (layer.alpha < .995) & inferred
        observed_elsewhere = (layer.donor >= 0) & (layer.donor != index)
        temporal = warp_image(observed_elsewhere.astype(np.uint8), transform, nearest=True) > 0
        info = dict(frame=index, inferred_pixels=int(visible.sum()),
                    unobserved_border_pixels=int((~valid).sum()),
                    temporal_background_pixels=int(((layer.alpha < .995) & temporal).sum()))
        out = np.clip(out, 0, 255).astype(np.float32)
        return (out, info) if return_info else out
