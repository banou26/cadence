"""Observed temporal continuation at a whole-exposure image boundary.

This is a conditional static-content hypothesis, not proof of the artwork that
existed offscreen. In particular, a changed drawing already held before its first
visible observation is unidentifiable. No unseen RGB is synthesized, no original
valid output pixel is modified, and every filled pixel identifies its donor.
"""
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction

import cv2
import numpy as np

from .camera import CameraPath


def _samples(image, points):
    """Sample arbitrary points without exceeding OpenCV's raster-size limit."""
    if not len(points):
        return np.empty((0, *image.shape[2:]), image.dtype)
    count, width = len(points), min(2048, max(1, len(points)))
    rows = (count + width - 1) // width
    coordinates = np.zeros((rows * width, 2), np.float32)
    coordinates[:count] = points
    x = coordinates[:, 0].reshape(rows, width)
    y = coordinates[:, 1].reshape(rows, width)
    values = cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return values.reshape((-1, *image.shape[2:]))[:count]


def _transform(points, matrix):
    return points @ matrix[:2, :2].T + matrix[:2, 2]


@dataclass
class BorderPreparation:
    source: int
    padding: int
    eligible: np.ndarray
    donors: np.ndarray
    support: np.ndarray
    diagnostics: dict


@dataclass
class BorderFrame:
    image: np.ndarray
    filled: np.ndarray
    donors: np.ndarray
    diagnostics: dict


class ObservedBorderExtension:
    """Reuse a single observed donor only when spaced temporal samples agree.

    Frames are native uint16 BGR. Camera matrices map reference coordinates to
    each source frame. RGB agreement uses raw samples and a fixed 3x3 Gaussian;
    the latter's entire footprint must be observed. Every available neighboring
    frame, plus the current exposure where visible, can veto an agreement. No majority
    vote removes evidence of an intervening drawing change. Every border sample
    additionally needs a matching current-edge anchor. Thresholds are heuristic
    code-value tolerances, not a calibrated guarantee of unchanged artwork.
    """

    def __init__(self, frames, camera, *, radius=6, min_donors=3, donor_spacing=2,
                 color_tolerance=4.5, detail_tolerance=12., anchor_width=8):
        if not isinstance(camera, CameraPath) or len(frames) != len(camera):
            raise ValueError('frames and camera must share the source interval')
        if (not isinstance(radius, int) or radius < 1 or not isinstance(min_donors, int) or min_donors < 2
                or not isinstance(donor_spacing, int) or donor_spacing < 1
                or not isinstance(anchor_width, int) or anchor_width < 3
                or not np.isfinite([color_tolerance, detail_tolerance]).all()
                or min(color_tolerance, detail_tolerance) <= 0):
            raise ValueError('invalid observed-border configuration')
        shape = np.asarray(frames[0]).shape
        if (len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 8
                or any(np.asarray(frame).shape != shape or np.asarray(frame).dtype != np.uint16 for frame in frames)):
            raise ValueError('matching native uint16 BGR frames at least 8x8 are required')
        self.frames, self.camera = frames, camera
        self.h, self.w = shape[:2]
        self.radius, self.min_donors, self.donor_spacing = radius, min_donors, donor_spacing
        self.color_tolerance, self.detail_tolerance = color_tolerance, detail_tolerance
        self.anchor_width = anchor_width
        self._images, self._prepared = OrderedDict(), OrderedDict()
        self._inverse = np.linalg.inv(camera.matrices)
        self._full = np.ones((self.h, self.w), np.float32)
        self._interior = self._full.copy()
        self._interior[[0, -1]] = 0
        self._interior[:, [0, -1]] = 0

    def _image(self, index):
        if index not in self._images:
            raw = np.asarray(self.frames[index], np.float32) / 257
            smooth = cv2.GaussianBlur(raw, (3, 3), .7, borderType=cv2.BORDER_CONSTANT)
            self._images[index] = raw, smooth
        self._images.move_to_end(index)
        while len(self._images) > 16:
            self._images.popitem(last=False)
        return self._images[index]

    def _donor_indices(self, index):
        candidates = sorted((j for j in range(max(0, index - self.radius), min(len(self.frames), index + self.radius + 1))
                             if j != index), key=lambda j: (abs(j - index), j))
        chosen = []
        for candidate in candidates:
            if all(abs(candidate - other) >= self.donor_spacing for other in chosen):
                chosen.append(candidate)
        return chosen

    def prepare(self, index):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self.frames):
            raise ValueError('source index outside camera interval')
        if index in self._prepared:
            self._prepared.move_to_end(index)
            return self._prepared[index]
        next_index = min(index + 1, len(self.frames) - 1)
        relative = self.camera.matrices[next_index] @ self._inverse[index]
        corners = np.array([[0, 0], [self.w - 1, 0], [0, self.h - 1], [self.w - 1, self.h - 1]])
        needed = _transform(corners, np.linalg.inv(relative))
        excess = max(0, -needed[:, 0].min(), needed[:, 0].max() - self.w + 1,
                     -needed[:, 1].min(), needed[:, 1].max() - self.h + 1)
        padding = max(4, int(np.ceil(excess)) + 3)
        height, width = self.h + 2 * padding, self.w + 2 * padding
        yy, xx = np.indices((height, width))
        sx, sy = xx - padding, yy - padding
        scope = ((sx < self.anchor_width) | (sx >= self.w - self.anchor_width)
                 | (sy < self.anchor_width) | (sy >= self.h - self.anchor_width))
        y, x = np.nonzero(scope)
        points = np.column_stack((x - padding, y - padding)).astype(np.float64)
        chosen = self._donor_indices(index)
        witnesses = [j for j in range(max(0, index - self.radius), min(len(self.frames), index + self.radius + 1))
                     if j != index] + [index]
        raw_rows, smooth_rows, valid_rows = [], [], []
        for donor in witnesses:
            coords = _transform(points, self.camera.matrices[donor] @ self._inverse[index])
            raw, smooth = self._image(donor)
            raw_rows.append(_samples(raw, coords))
            smooth_rows.append(_samples(smooth, coords))
            valid_rows.append(_samples(self._interior, coords) == 1)
        raw, smooth, valid = np.asarray(raw_rows), np.asarray(smooth_rows), np.asarray(valid_rows)
        chosen_rows = [witnesses.index(donor) for donor in chosen]
        support = valid[chosen_rows].sum(axis=0)
        raw_range = (np.where(valid[..., None], raw, -np.inf).max(axis=0)
                     - np.where(valid[..., None], raw, np.inf).min(axis=0)).max(axis=1)
        smooth_range = (np.where(valid[..., None], smooth, -np.inf).max(axis=0)
                        - np.where(valid[..., None], smooth, np.inf).min(axis=0)).max(axis=1)
        agree = ((support >= self.min_donors) & (raw_range <= self.detail_tolerance)
                 & (smooth_range <= self.color_tolerance))
        agreement = np.zeros((height, width), bool)
        agreement[y, x] = agree
        current_known = np.zeros_like(agreement)
        current_known[y, x] = valid[-1]
        # A border continuation cannot be certified by isolated future evidence.
        # The nearest visible edge neighborhood must also match the current art.
        anchor = cv2.erode((agreement & current_known).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        anchor_x = np.clip(sx, 2, self.w - 3) + padding
        anchor_y = np.clip(sy, 2, self.h - 3) + padding
        anchored = anchor[anchor_y, anchor_x]
        eligible = agreement & anchored
        donor_map = np.full((height, width), -1, np.int32)
        for row, donor in zip(chosen_rows, chosen):
            take = agree & valid[row] & (donor_map[y, x] < 0)
            donor_map[y[take], x[take]] = donor
        donor_map[~eligible] = -1
        counts = np.zeros((height, width), np.uint8)
        counts[y, x] = support
        outside = (sx < 0) | (sx >= self.w) | (sy < 0) | (sy >= self.h)
        diagnostics = dict(source=int(index), padding=padding, donor_indices=chosen,
                           contradiction_witness_indices=witnesses,
                           minimum_spaced_donors=self.min_donors, minimum_donor_spacing=self.donor_spacing,
                           outside_pixels=int(outside.sum()), eligible_outside_pixels=int((eligible & outside).sum()),
                           missing_temporal_support=int((outside & (counts < self.min_donors)).sum()),
                           conditional_static_continuation=True, unobserved_drawing_identity_proven=False)
        prepared = BorderPreparation(int(index), padding, eligible, donor_map, counts, diagnostics)
        self._prepared[index] = prepared
        while len(self._prepared) > 2:
            self._prepared.popitem(last=False)
        return prepared

    def render(self, time, base_rgb8, base_valid):
        time = Fraction(time)
        if not 0 <= time <= len(self.frames) - 1:
            raise ValueError('time outside camera interval')
        base, valid = np.asarray(base_rgb8), np.asarray(base_valid)
        if base.shape != (self.h, self.w, 3) or base.dtype != np.uint8 or valid.shape != base.shape[:2] or valid.dtype != bool:
            raise ValueError('base RGB8 and boolean validity must match native geometry')
        image, filled = base.copy(), np.zeros(valid.shape, bool)
        donors = np.full(valid.shape, -1, np.int32)
        source = time.numerator // time.denominator
        diagnostics = dict(source=source, originally_missing_pixels=int((~valid).sum()), filled_pixels=0,
                           unresolved_pixels=int((~valid).sum()), donor_pixels={},
                           retained_source_pixels_changed=0, conditional_static_continuation=True,
                           future_donors_used=False, unobserved_drawing_identity_proven=False)
        if valid.all():
            return BorderFrame(image, filled, donors, diagnostics)
        prepared = self.prepare(source)
        target_camera = self.camera.at(float(time))
        shift = np.array([[1, 0, -prepared.padding], [0, 1, -prepared.padding], [0, 0, 1.]])
        transform = target_camera @ self._inverse[source] @ shift
        known = cv2.warpAffine(prepared.eligible.astype(np.float32), transform[:2], (self.w, self.h),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) == 1
        ids = cv2.warpAffine(prepared.donors, transform[:2], (self.w, self.h), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        for donor in np.unique(ids[known & ~valid]):
            if donor < 0:
                continue
            y, x = np.nonzero(known & ~valid & (ids == donor))
            points = np.column_stack((x, y))
            coords = _transform(points, self.camera.matrices[donor] @ np.linalg.inv(target_camera))
            complete = _samples(self._full, coords) == 1
            if not complete.any():
                continue
            y, x = y[complete], x[complete]
            raw = self._image(int(donor))[0]
            pixels = _samples(raw, coords[complete])
            image[y, x] = np.clip(np.rint(pixels), 0, 255).astype(np.uint8)
            filled[y, x], donors[y, x] = True, donor
            diagnostics['donor_pixels'][str(donor)] = int(len(x))
        diagnostics.update(filled_pixels=int(filled.sum()), unresolved_pixels=int((~valid & ~filled).sum()),
                           future_donors_used=bool((donors[filled] > source).any()), preparation=prepared.diagnostics)
        return BorderFrame(image, filled, donors, diagnostics)
