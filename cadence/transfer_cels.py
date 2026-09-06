"""Registered source drawings with affine color transfer: output = P + Q * below.

This experimental renderer supports opaque paint, ordinary alpha, colored
transmission and additive emission. It consumes supplied observations and tracks;
it does not infer material, drawing identity, complete extent or hidden artwork.
The arithmetic is in supplied BGR code values, not a claim of linear-light
radiometry. Each drawing's geometry is sampled once and artwork never crossfades.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .camera import CameraPath
from .cels import TransformTrack, _times


class TransferDrawing:
    """Immutable emitted/covered color P and per-channel attenuation Q.

    Q=0 gives opaque paint; P=0,Q=1 is transparent; P>0,Q=1 adds light.
    Outside a native sensor crop is unknown by default. Only a supplied complete
    artwork canvas may declare its exterior known transparent.
    """

    def __init__(self, offset, attenuation, *, known=None, to_local=None, outside_known=False):
        offset = np.array(offset, np.float32, copy=True)
        attenuation = np.array(attenuation, np.float32, copy=True)
        if offset.ndim != 3 or offset.shape[2] != 3 or min(offset.shape[:2]) < 1:
            raise ValueError('offset must be a nonempty BGR image')
        if attenuation.shape == offset.shape[:2]:
            attenuation = np.repeat(attenuation[..., None], 3, axis=2)
        if (attenuation.shape != offset.shape or not np.isfinite(offset).all()
                or not np.isfinite(attenuation).all() or offset.min() < 0 or offset.max() > 255
                or attenuation.min() < 0 or attenuation.max() > 1):
            raise ValueError('offset in [0,255] and matching attenuation in [0,1] required')
        known = np.ones(offset.shape[:2], bool) if known is None else np.array(known, copy=True)
        if known.shape != offset.shape[:2] or known.dtype != bool or not isinstance(outside_known, bool):
            raise ValueError('known support and exterior declaration must be boolean')
        registration = np.eye(3) if to_local is None else np.asarray(to_local)
        registration = CameraPath.from_matrices(registration[None]).matrices[0]
        for array in (offset, attenuation, known):
            array.setflags(write=False)
        self.offset, self.attenuation, self.known = offset, attenuation, known
        self.to_local, self.outside_known = registration, outside_known


def extract_transfer(image, attenuation, background, background_known, attenuation_known,
                     *, to_local=None, outside_known=False):
    """Extract one observed contribution, keeping unsupported inversions unknown.

    Opaque pixels need no background. All other color transfers require observed
    BG: Q=1 alone cannot distinguish transparent background from additive light.
    Negative offsets are not fixed by silently raising opacity: they are marked
    infeasible/unknown. Clipping there is only a bounded diagnostic placeholder.
    """
    image, background = np.asarray(image), np.asarray(background)
    attenuation = np.asarray(attenuation, np.float32)
    if attenuation.shape == image.shape[:2]:
        attenuation = np.repeat(attenuation[..., None], 3, axis=2)
    masks = [np.asarray(background_known), np.asarray(attenuation_known)]
    if (image.ndim != 3 or image.shape[2] != 3 or background.shape != image.shape
            or attenuation.shape != image.shape or min(image.shape[:2]) < 1
            or any(mask.shape != image.shape[:2] or mask.dtype != bool for mask in masks)
            or any(not np.isfinite(array).all() for array in (image, background, attenuation))
            or min(image.min(), background.min()) < 0 or max(image.max(), background.max()) > 255
            or attenuation.min() < 0 or attenuation.max() > 1):
        raise ValueError('matching finite observations, attenuation and boolean validity required')
    offset = image.astype(np.float32) - attenuation * background.astype(np.float32)
    opaque = (attenuation == 0).all(axis=2)
    feasible = (offset >= -1e-5).all(axis=2) & (offset <= 255 + 1e-5).all(axis=2)
    saturated_transfer = ((image >= 255) & (attenuation > 0)).any(axis=2)
    known = masks[1] & (masks[0] | opaque) & feasible & ~saturated_transfer
    drawing = TransferDrawing(np.clip(offset, 0, 255), attenuation, known=known,
                              to_local=to_local, outside_known=outside_known)
    return drawing, dict(known_pixels=int(known.sum()), opaque_pixels=int(opaque.sum()),
                         unknown_pixels=int((~known).sum()), infeasible_pixels=int((~feasible).sum()),
                         saturated_transfer_pixels=int(saturated_transfer.sum()),
                         additive_or_nonalpha_pixels=int((offset > 255 * (1 - attenuation) + 1e-4).any(axis=2).sum()),
                         material_inferred=False)


class TransferLayer:
    def __init__(self, name, drawings, exposure_times, drawing_indices, motion, *, space='screen'):
        if not isinstance(name, str) or not name or space not in ('world', 'screen'):
            raise ValueError('layer needs a name and world/screen space')
        if not isinstance(motion, TransformTrack):
            raise ValueError('layer placement must be a TransformTrack')
        drawings = tuple(drawings)
        times = _times(exposure_times)
        indices = np.array(drawing_indices, copy=True)
        if (not drawings or not all(isinstance(drawing, TransferDrawing) for drawing in drawings)
                or indices.shape != times.shape or indices.dtype.kind not in 'iu'
                or np.any(indices < 0) or np.any(indices >= len(drawings))
                or times[0] != motion.times[0] or times[-1] > motion.times[-1]):
            raise ValueError('drawing exposures must reference artwork within the motion interval')
        indices.setflags(write=False)
        self.name, self.drawings, self.motion, self.space = name, drawings, motion, space
        self.exposure_times, self.drawing_indices = times, indices

    def drawing_at(self, time):
        time = float(time)
        if not np.isfinite(time) or not self.motion.times[0] <= time <= self.motion.times[-1]:
            raise ValueError('time outside layer interval')
        exposure = np.searchsorted(self.exposure_times, time, side='right') - 1
        return int(self.drawing_indices[exposure])


@dataclass
class TransferFrame:
    image: np.ndarray
    known: np.ndarray
    clipped: np.ndarray
    drawing_indices: tuple
    transforms: tuple


class TransferSceneRenderer:
    def __init__(self, shape, camera, layers):
        if (len(shape) != 2 or any(not isinstance(x, (int, np.integer)) or x < 1 for x in shape)
                or not isinstance(camera, TransformTrack)):
            raise ValueError('positive geometry and a timed camera required')
        layers = tuple(layers)
        if (not layers or not all(isinstance(layer, TransferLayer) for layer in layers)
                or len({layer.name for layer in layers}) != len(layers)
                or any(layer.motion.times[0] > camera.times[0] or layer.motion.times[-1] < camera.times[-1]
                       for layer in layers)):
            raise ValueError('distinct layers must cover camera interval')
        self.shape, self.camera, self.layers = tuple(shape), camera, layers

    def render(self, time, *, require_complete=True, canvas=None, canvas_known=None):
        """Composite on an optional already-registered observed canvas.

        Supplying a canvas avoids constructing an already-warped background cel
        only to warp it again. Its provenance and registration remain caller
        responsibilities; it must carry explicit joint RGB support.
        """
        camera = self.camera.at(time)
        if (canvas is None) != (canvas_known is None):
            raise ValueError('canvas pixels and known support must be supplied together')
        if canvas is None:
            image = np.zeros((*self.shape, 3), np.float32)
            known = np.zeros(self.shape, bool)
        else:
            image, known = np.array(canvas, dtype=np.float32, copy=True), np.array(canvas_known, copy=True)
            if (image.shape != (*self.shape, 3) or known.shape != self.shape or known.dtype != bool
                    or not np.isfinite(image).all() or image.min() < 0 or image.max() > 255):
                raise ValueError('canvas needs matching bounded BGR and boolean support')
        drawings, transforms = [], []
        for layer in self.layers:
            index = layer.drawing_at(time)
            drawing = layer.drawings[index]
            transform = layer.motion.at(time) @ drawing.to_local
            if layer.space == 'world':
                transform = camera @ transform
            options = dict(M=transform[:2], dsize=self.shape[::-1], flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT)
            offset = cv2.warpAffine(drawing.offset, **options, borderValue=0)
            attenuation = cv2.warpAffine(drawing.attenuation, **options, borderValue=(1, 1, 1))
            valid = cv2.warpAffine(drawing.known.astype(np.float32), **options,
                                   borderValue=int(drawing.outside_known)) == 1
            image = offset + attenuation * image
            known = valid & (known | (attenuation == 0).all(axis=2))
            drawings.append(index)
            transforms.append(transform)
        if require_complete and not known.all():
            raise ValueError('%d output pixels depend on unknown layer content' % int((~known).sum()))
        clipped = ((image < 0) | (image > 255)).any(axis=2)
        return TransferFrame(np.clip(image, 0, 255), known, clipped, tuple(drawings), tuple(transforms))
