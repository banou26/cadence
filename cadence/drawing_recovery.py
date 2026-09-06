"""Recover registered opaque drawings from complementary source observations.

This first recovery stage consumes declared drawing identity, registration and
visible opaque/transparent support. It does not infer mattes, layer identity or
hidden colors. Canonical rasters store evidence and donor ownership, not a
denoised replacement image. Rendering samples original observations directly.
"""
from dataclasses import dataclass

import cv2
import numpy as np


def _affine(matrix):
    matrix = np.array(matrix, dtype=np.float64, copy=True)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[2], (0, 0, 1), rtol=0, atol=1e-12)
            or abs(np.linalg.det(matrix[:2, :2])) < 1e-10):
        raise ValueError('a finite nonsingular affine local-to-screen matrix is required')
    matrix.setflags(write=False)
    return matrix


def _shape(shape):
    if (len(shape) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer))
                              or v < 1 for v in shape)):
        raise ValueError('shape must be positive integer (height, width)')
    return tuple(map(int, shape))


def _warp(array, matrix, shape, *, nearest=False, border=0):
    return cv2.warpAffine(array, matrix[:2], shape[::-1],
                          flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


@dataclass(frozen=True)
class DrawingObservation:
    """One source image with explicitly supplied support for one drawing.

    Images use float BGR code values 0..255, including fractional native values.
    Unlabelled pixels are unknown, never transparent. Partial source alpha needs
    a different observation model; it must not be rounded into either support.
    ``local_to_screen`` uses one stable coordinate system across every drawing
    of the layer, independent of visible crop or bounding box.
    """

    source_id: int
    drawing_id: str
    image: np.ndarray
    local_to_screen: np.ndarray
    opaque: np.ndarray
    transparent: np.ndarray

    def __post_init__(self):
        image = np.array(self.image, dtype=np.float32, copy=True)
        masks = [np.array(mask, copy=True) for mask in (self.opaque, self.transparent)]
        if (not isinstance(self.source_id, (int, np.integer)) or isinstance(self.source_id, bool)
                or self.source_id < 0 or not isinstance(self.drawing_id, str) or not self.drawing_id
                or image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 1
                or not np.isfinite(image).all() or image.min() < 0 or image.max() > 255
                or any(mask.dtype != bool or mask.shape != image.shape[:2] for mask in masks)
                or np.any(masks[0] & masks[1])):
            raise ValueError('bounded BGR, distinct boolean support, and valid source/drawing IDs required')
        for value in (image, *masks):
            value.setflags(write=False)
        object.__setattr__(self, 'image', image)
        object.__setattr__(self, 'opaque', masks[0])
        object.__setattr__(self, 'transparent', masks[1])
        object.__setattr__(self, 'local_to_screen', _affine(self.local_to_screen))


@dataclass(frozen=True)
class RecoveredSample:
    """Premultiplied drawing sample with observed support and original donor IDs.

    ``known`` certifies supported sampling, not correct reconstruction of latent
    artwork. Source rasterization can already have mixed fine colors; agreement
    at canonical centers does not certify arbitrary new fractional samples.
    """

    premultiplied: np.ndarray
    alpha: np.ndarray
    known: np.ndarray
    source_ids: np.ndarray


@dataclass(frozen=True)
class RecoveredDrawing:
    """Immutable canonical evidence for one drawing, backed by original rasters.

    A declared complete exterior is allowed only for a known complete canvas.
    Native sensor crops have unknown exteriors. Color disagreement uses a supplied
    tolerance, not an inferred probability or a guarantee of correct ownership.
    """

    drawing_id: str
    observations: tuple
    shape: tuple
    known: np.ndarray
    opaque: np.ndarray
    donor_index: np.ndarray
    observation_count: np.ndarray
    conflict: np.ndarray
    color_spread: np.ndarray
    outside_known: bool
    color_tolerance: float

    def summary(self):
        """Return JSON-safe coverage and conflict counts without accepting quality."""
        return dict(drawing_id=self.drawing_id, observations=len(self.observations),
                    source_ids=[int(obs.source_id) for obs in self.observations],
                    shape=list(self.shape), known_pixels=int(self.known.sum()),
                    known_opaque_pixels=int((self.known & self.opaque).sum()),
                    unknown_pixels=int((~self.known).sum()),
                    conflict_pixels=int(self.conflict.sum()),
                    multiply_observed_pixels=int((self.observation_count >= 2).sum()),
                    color_tolerance=self.color_tolerance, outside_known=self.outside_known,
                    identity_inferred=False, support_inferred=False,
                    known_semantics='observed sample support; forward reconstruction checked separately',
                    rendered_color='single original donor per output pixel; no temporal averaging')

    def render(self, local_to_output, shape, *, require_complete=True):
        """Resample original RGB and binary alpha together once, never a color atlas.

        Canonical validity and the complete original bilinear footprint must both
        be known. A fixed canonical donor is preferred; alternate agreeing
        observations may cover its otherwise unsupported fractional footprint.
        Their selection is recorded, not represented as noise-free original art.
        """
        matrix, shape = _affine(local_to_output), _shape(shape)
        valid = _warp(self.known.astype(np.float32), matrix, shape,
                      border=int(self.outside_known)) >= 1 - 1e-6
        preferred = _warp(self.donor_index.astype(np.float32), matrix, shape,
                          nearest=True, border=-1).astype(np.int32)
        inside = _warp(np.ones(self.shape, np.float32), matrix, shape) > 0
        known = valid & ~inside if self.outside_known else np.zeros(shape, bool)
        pixels, alpha = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32)
        source_ids = np.full(shape, -1, np.int32)

        # Prefer the frozen canonical owner. A second pass handles new sample
        # footprints without ever relabelling unobserved canonical content.
        for preferred_only in (True, False):
            for index, obs in enumerate(self.observations):
                take = valid & ~known
                if preferred_only:
                    take &= preferred == index
                if not take.any():
                    continue
                transform = matrix @ np.linalg.inv(obs.local_to_screen)
                support = _warp((obs.opaque | obs.transparent).astype(np.float32),
                                transform, shape) >= 1 - 1e-6
                take &= support
                if not take.any():
                    continue
                observed_alpha = obs.opaque.astype(np.float32)
                p = _warp(obs.image * observed_alpha[..., None], transform, shape)
                a = _warp(observed_alpha, transform, shape)
                pixels[take], alpha[take] = p[take], a[take]
                known[take], source_ids[take] = True, obs.source_id
        if require_complete and not known.all():
            raise ValueError(f'{int((~known).sum())} output pixels depend on unknown drawing content')
        return RecoveredSample(pixels, alpha, known, source_ids)


def recover_drawing(observations, shape, *, color_tolerance, minimum_observations=1,
                    outside_known=False):
    """Fuse same-drawing evidence without filling unknowns or averaging source RGB.

    Only fully opaque or transparent canonical samples are accepted in this
    first stage. Conflicting state or color remains unknown regardless of vote
    count. Color tolerance must explicitly account for noise and registration;
    a large tolerance can hide an incorrect drawing identity and is not a fix.
    """
    observations, shape = tuple(observations), _shape(shape)
    if (not observations or not all(isinstance(obs, DrawingObservation) for obs in observations)
            or len({obs.drawing_id for obs in observations}) != 1
            or len({obs.source_id for obs in observations}) != len(observations)
            or not np.isfinite(color_tolerance) or color_tolerance < 0
            or not isinstance(minimum_observations, (int, np.integer))
            or isinstance(minimum_observations, bool) or minimum_observations < 1
            or not isinstance(outside_known, bool)):
        raise ValueError('unique sources of one drawing and explicit finite recovery settings required')
    count = np.zeros(shape, np.int32)
    opaque_seen, transparent_seen = np.zeros(shape, bool), np.zeros(shape, bool)
    donor = np.full(shape, -1, np.int32)
    low, high = np.full((*shape, 3), np.inf, np.float32), np.full((*shape, 3), -np.inf, np.float32)
    for index, obs in enumerate(observations):
        inverse = np.linalg.inv(obs.local_to_screen)
        opaque = _warp(obs.opaque.astype(np.float32), inverse, shape) >= 1 - 1e-6
        transparent = _warp(obs.transparent.astype(np.float32), inverse, shape) >= 1 - 1e-6
        supported = opaque | transparent
        count += supported
        donor[(donor < 0) & supported] = index
        opaque_seen |= opaque
        transparent_seen |= transparent
        colors = _warp(obs.image, inverse, shape)
        low[opaque] = np.minimum(low[opaque], colors[opaque])
        high[opaque] = np.maximum(high[opaque], colors[opaque])
    spread = np.zeros(shape, np.float32)
    spread[opaque_seen] = (high[opaque_seen] - low[opaque_seen]).max(axis=1)
    conflict = (opaque_seen & transparent_seen) | (spread > color_tolerance)
    known = (count >= minimum_observations) & ~conflict
    donor[~known] = -1
    for array in (count, opaque_seen, donor, conflict, known, spread):
        array.setflags(write=False)
    return RecoveredDrawing(observations[0].drawing_id, observations, shape, known,
                            opaque_seen, donor, count, conflict, spread, outside_known,
                            float(color_tolerance))
