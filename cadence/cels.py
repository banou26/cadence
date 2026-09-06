"""Independent geometric placement and discrete artwork for decomposed cels.

This renderer consumes declared layers; it does not infer masks, hidden artwork,
placement keys, registration, or depth from video. A drawing hold does not hold
its placement. Sparse position keys can intentionally retime repeated exposures,
so there is no unconditional source-frame RGB bypass.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .camera import CameraPath


def _times(values):
    values = np.array(values, dtype=np.float64, copy=True)
    if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or np.any(np.diff(values) <= 0)):
        raise ValueError('times must be a finite nonempty strictly increasing vector')
    values.setflags(write=False)
    return values


class TransformTrack:
    """Interpolate similarity placement over explicit, potentially sparse times.

    Translation is linear, rotation follows the shortest arc, and scale is
    log-linear using CameraPath. A single key is valid at that instant only;
    represent a constant interval with two identical keys. No extrapolation.
    """

    def __init__(self, times, matrices):
        self.times = _times(times)
        self.path = CameraPath.from_matrices(matrices)
        if len(self.times) != len(self.path):
            raise ValueError('placement times and matrices must have matching lengths')

    def at(self, time):
        """Return the local-to-parent transform at an in-range continuous time."""
        time = float(time)
        if not np.isfinite(time) or not self.times[0] <= time <= self.times[-1]:
            raise ValueError('time is outside the placement track')
        key = float(np.interp(time, self.times, np.arange(len(self.times))))
        return self.path.at(key)


class CelDrawing:
    """One immutable premultiplied BGR drawing in its own raster coordinates.

    ``to_local`` registers the raster to the layer's stable cel coordinate system;
    changing a pose or crop does not redefine the motion anchor. ``known`` marks
    jointly known color and alpha. The finite canvas extent is declared complete:
    pixels outside it are transparent. Unseen artwork inside it must remain
    unknown, not be represented as a confirmed transparent hole.
    """

    def __init__(self, premultiplied, alpha, *, known=None, to_local=None):
        pixels, alpha = np.array(premultiplied, np.float32, copy=True), np.array(alpha, np.float32, copy=True)
        if (pixels.ndim != 3 or pixels.shape[-1] != 3 or min(pixels.shape[:2]) < 1
                or alpha.shape != pixels.shape[:2] or not np.isfinite(pixels).all()
                or not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1
                or pixels.min() < 0 or np.any(pixels > 255 * alpha[..., None] + 1e-4)):
            raise ValueError('finite premultiplied BGR and matching alpha in [0,1] are required')
        known = np.ones(alpha.shape, bool) if known is None else np.array(known, copy=True)
        if known.dtype != bool or known.shape != alpha.shape:
            raise ValueError('known drawing support must be boolean and match alpha')
        registration = np.eye(3) if to_local is None else np.asarray(to_local)
        registration = CameraPath.from_matrices(registration[None]).matrices[0]
        for array in (pixels, alpha, known):
            array.setflags(write=False)
        self.premultiplied, self.alpha, self.known, self.to_local = pixels, alpha, known, registration


class CelLayer:
    """A fixed-depth layer with independent placement keys and drawing exposures.

    ``drawing_indices`` can reuse artwork. Exposure changes are right-continuous
    and discrete; their timestamps do not implicitly become motion keys. WORLD
    placement composes with the camera; SCREEN placement is already in output
    coordinates. Represent appearance/disappearance with transparent drawings.
    """

    def __init__(self, name, drawings, exposure_times, drawing_indices, motion, *, space='world'):
        if not isinstance(name, str) or not name or space not in ('world', 'screen'):
            raise ValueError('layers need a nonempty name and world or screen coordinate space')
        if not isinstance(motion, TransformTrack):
            raise ValueError('layer placement must be a TransformTrack')
        self.drawings = tuple(drawings)
        self.exposure_times = _times(exposure_times)
        indices = np.array(drawing_indices, copy=True)
        if (not self.drawings or not all(isinstance(d, CelDrawing) for d in self.drawings)
                or indices.shape != self.exposure_times.shape or indices.dtype.kind not in 'iu'
                or np.any(indices < 0) or np.any(indices >= len(self.drawings))
                or self.exposure_times[0] != motion.times[0]
                or self.exposure_times[-1] > motion.times[-1]):
            raise ValueError('drawing exposures must refer to known artwork within the placement interval')
        indices.setflags(write=False)
        self.name, self.motion, self.space, self.drawing_indices = name, motion, space, indices

    def drawing_at(self, time):
        """Return the held drawing index; never mix adjacent artwork or masks."""
        time = float(time)
        if not np.isfinite(time) or not self.motion.times[0] <= time <= self.motion.times[-1]:
            raise ValueError('time is outside the layer interval')
        exposure = np.searchsorted(self.exposure_times, time, side='right') - 1
        return int(self.drawing_indices[exposure])


@dataclass
class CelFrame:
    """Rendered BGR, observed validity, selected artwork IDs and raster transforms."""

    image: np.ndarray
    known: np.ndarray
    drawing_indices: tuple
    transforms: tuple


class CelSceneRenderer:
    """Composite complete registered cels with independent continuous transforms.

    Layers are in explicit back-to-front order; use an opaque WORLD cel for a
    background plate. Premultiplied RGB and alpha share one combined transform
    and a nonnegative linear sampling kernel. Pixels never blend across drawing
    identities. Unobserved visible pixels raise unless explicitly requested for
    diagnostic rendering, in which case CelFrame.known identifies them.
    """

    def __init__(self, shape, camera, layers):
        if (len(shape) != 2 or any(not isinstance(x, (int, np.integer)) or x < 1 for x in shape)
                or not isinstance(camera, TransformTrack)):
            raise ValueError('output needs a positive (height,width) shape and a timed camera')
        layers = tuple(layers)
        if (not layers or not all(isinstance(layer, CelLayer) for layer in layers)
                or len({layer.name for layer in layers}) != len(layers)
                or any(layer.motion.times[0] > camera.times[0]
                       or layer.motion.times[-1] < camera.times[-1] for layer in layers)):
            raise ValueError('uniquely named layers must cover the complete camera interval')
        self.shape, self.camera, self.layers = tuple(map(int, shape)), camera, layers

    def render(self, time, *, require_complete=True):
        """Sample continuous placement and discrete artwork at the same timestamp."""
        camera = self.camera.at(time)
        image = np.zeros((*self.shape, 3), np.float32)
        known = np.zeros(self.shape, bool)
        drawing_indices, transforms = [], []
        for layer in self.layers:
            index = layer.drawing_at(time)
            drawing = layer.drawings[index]
            transform = layer.motion.at(time) @ drawing.to_local
            if layer.space == 'world':
                transform = camera @ transform
            args = dict(M=transform[:2], dsize=self.shape[::-1], flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT)
            pixels = cv2.warpAffine(drawing.premultiplied, **args, borderValue=0)
            alpha = cv2.warpAffine(drawing.alpha, **args, borderValue=0)
            # Linear weights are nonnegative: a validity sum of one means every
            # contributing raster sample is known, including transparent borders.
            valid = cv2.warpAffine(drawing.known.astype(np.float32), **args, borderValue=1) >= 1 - 1e-6
            image = pixels + (1 - alpha[..., None]) * image
            known = valid & (known | (alpha == 1))
            drawing_indices.append(index)
            transforms.append(transform)
        if require_complete and not known.all():
            raise ValueError(f'{int((~known).sum())} rendered pixels depend on unobserved layer content')
        return CelFrame(image, known, tuple(drawing_indices), tuple(transforms))
