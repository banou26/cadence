"""Experimental registration before pooling explicitly supplied held masks.

Only source pixels, unpooled masks and a declared held group enter this module.
Successful matching is a proposal, not artwork or layer identity proof. The
fixed masked-SSD search is bounded matching at integer placements and
does not require hardware optical flow. Browser execution is not implemented.
No source RGB is repainted, denoised for output, or combined by this experiment.
"""
from dataclasses import asdict, dataclass
import hashlib
from types import MappingProxyType

import cv2
import numpy as np


def _readonly(value):
    array = np.ascontiguousarray(value)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _hash(image):
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


@dataclass(frozen=True)
class HeldPoolingConfig:
    """Exploratory fixed gates in input pixels and0..255 color-code units."""

    search_radius: int = 12
    minimum_mask_pixels: int = 16
    minimum_texture_rms: float = 2.
    maximum_match_rmse: float = 6.
    minimum_runner_up_gap: float = 1.
    viewport_margin: int = 1
    analysis_blur_sigma: float = 0.

    def __post_init__(self):
        for name in ('search_radius', 'minimum_mask_pixels', 'viewport_margin'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError('positive integer '+name+' required')
        if self.search_radius > 32:
            raise ValueError('bounded search radius at most32 required')
        for name in ('minimum_texture_rms', 'maximum_match_rmse', 'minimum_runner_up_gap'):
            value = getattr(self, name)
            if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
                raise ValueError('positive finite '+name+' required')
        sigma = self.analysis_blur_sigma
        if type(sigma) not in (float, int) or not np.isfinite(sigma) or not 0 <= sigma <= 2:
            raise ValueError('analysis blur sigma must be in [0,2]')


@dataclass(frozen=True)
class HeldObservation:
    """One source image and a supplied unpooled local boolean mask.

    ``origin`` is the mask's source-image top-left (x,y), not a tracked pose.
    Image arrays are never modified. They are hashed again before returning.
    The caller supplies group membership; it is not inferred from the image.
    """

    frame_id: int
    image: np.ndarray
    origin: tuple[int, int]
    mask: np.ndarray


@dataclass(frozen=True)
class Registration:
    frame_id: int
    status: str
    seed_origin: tuple[int, int]
    reference_origin: tuple[int, int] | None
    best_rmse: float | None = None
    runner_up_rmse: float | None = None
    rmse_gap: float | None = None
    candidate_count: int = 0
    search_origin: tuple[int, int] | None = None
    rmse_surface: np.ndarray | None = None


@dataclass(frozen=True)
class HeldPoolingResult:
    status: str
    reference_frame_id: int
    registrations: tuple[Registration, ...]
    pooled_mask: np.ndarray | None
    pooled_origin: tuple[int, int] | None
    projected_masks: object
    source_hashes: object
    mask_hashes: object
    contract: object


LIMITATIONS = (
    'Held membership, unpooled masks and the reference frame are supplied, not inferred.',
    'Registration is a proposal, not proof of layer identity or unchanged artwork.',
    'Changes outside the reference mask or below the mismatch gate may be undetectable.',
    'Only integer translation within the fixed search is tested, not rotation, scale or skew.',
    'Viewport-touching templates and search-boundary winners are conservatively refused.',
    'Incorrect masks can include scenery, omit drawing parts, or match another object.',
    'Noise gates are exploratory, not a calibrated grain/noise guarantee.',
    'Browser portability describes the arithmetic; browser runtime and parity are untested.',
)


def _validate(observations):
    observations = tuple(observations)
    if len(observations) < 2 or any(not isinstance(row, HeldObservation) for row in observations):
        raise ValueError('at least two supplied held observations required')
    ids = [row.frame_id for row in observations]
    if any(type(sid) is not int or sid < 0 for sid in ids) or ids != sorted(set(ids)):
        raise ValueError('unique chronological nonnegative frame IDs required')
    shape = None
    for row in observations:
        image, mask = row.image, row.mask
        if (not isinstance(image, np.ndarray) or image.dtype not in (np.dtype('uint8'), np.dtype('float32'))
                or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1
                or not np.isfinite(image).all() or np.any(image < 0) or np.any(image > 255)):
            raise ValueError('finite uint8/float32 source BGR image in [0,255] required')
        if shape is not None and image.shape != shape:
            raise ValueError('all source images must have the same shape')
        shape = image.shape
        if (type(row.origin) is not tuple or len(row.origin) != 2
                or any(type(v) is not int for v in row.origin)):
            raise ValueError('integer (x,y) unpooled mask origin required')
        if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.ndim != 2 or min(mask.shape) < 1:
            raise ValueError('nonempty two-dimensional boolean unpooled mask required')
    return observations


def _contained(origin, mask_shape, image_shape, margin):
    x, y = origin
    h, w = mask_shape
    return x >= margin and y >= margin and x+w <= image_shape[1]-margin and y+h <= image_shape[0]-margin


def _analysis(image, sigma):
    result = np.array(image, dtype=np.float32, copy=True, order='C')
    if sigma:
        result = cv2.GaussianBlur(result, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)
    return result


def _masked_rmse_surface(window, template, mask):
    """OpenCV's established masked SSD primitive, normalized per RGB sample.

    Tiny negative SSD from float32 cancellation is clamped to zero. The explicit
    positive runner-up gap refuses ties rather than letting an argmin pick one.
    """
    weights = np.repeat(mask[..., None].astype(np.float32), 3, axis=2)
    sums = cv2.matchTemplate(window, template, cv2.TM_SQDIFF, mask=weights)
    return np.sqrt(np.maximum(sums.astype(np.float64), 0.)/(3*int(mask.sum())))


def _register(row, template, reference_mask, config):
    seed = row.origin
    if not _contained(seed, row.mask.shape, row.image.shape, config.viewport_margin):
        return Registration(row.frame_id, 'observation_clipped', seed, None)
    if int(row.mask.sum()) < config.minimum_mask_pixels:
        return Registration(row.frame_id, 'insufficient_observation_mask', seed, None)
    h, w = template.shape[:2]
    height, width = row.image.shape[:2]
    r, margin = config.search_radius, config.viewport_margin
    x0, x1 = max(margin, seed[0]-r), min(width-w-margin, seed[0]+r)
    y0, y1 = max(margin, seed[1]-r), min(height-h-margin, seed[1]+r)
    if x1 < x0 or y1 < y0:
        return Registration(row.frame_id, 'template_outside_viewport', seed, None)
    image = _analysis(row.image, config.analysis_blur_sigma)
    window = np.ascontiguousarray(image[y0:y1+h, x0:x1+w])
    surface = _masked_rmse_surface(window, template, reference_mask)
    if surface.size < 2 or not np.isfinite(surface).all():
        return Registration(row.frame_id, 'invalid_search_evidence', seed, None,
            candidate_count=surface.size, search_origin=(x0, y0), rmse_surface=_readonly(surface))
    order = np.argsort(surface, axis=None, kind='stable')
    by, bx = np.unravel_index(order[0], surface.shape)
    best, runner = float(surface.flat[order[0]]), float(surface.flat[order[1]])
    gap = runner-best
    origin = (x0+int(bx), y0+int(by))
    if best > config.maximum_match_rmse:
        status = 'high_mismatch'
    elif gap < config.minimum_runner_up_gap:
        status = 'ambiguous_match'
    elif bx in (0, surface.shape[1]-1) or by in (0, surface.shape[0]-1):
        status = 'search_boundary'
    else:
        status = 'registered_proposal'
    return Registration(row.frame_id, status, seed, origin if status == 'registered_proposal' else None,
        best, runner, gap, surface.size, (x0, y0), _readonly(surface))


def pool_held_observations(observations, *, reference_frame_id, config=None):
    """Fit unpooled crops first, then union masks in the reference drawing frame.

    Every member must register. A failed member refuses the entire union; no
    fallback motion, partial population, or replacement source image is emitted.
    ``pooled_origin`` is relative to the reference crop, and can be negative.
    """
    rows = _validate(observations)
    config = HeldPoolingConfig() if config is None else config
    if not isinstance(config, HeldPoolingConfig) or type(reference_frame_id) is not int:
        raise ValueError('explicit reference frame and held-pooling configuration required')
    by_id = {row.frame_id: row for row in rows}
    if reference_frame_id not in by_id:
        raise ValueError('reference frame must belong to the supplied held group')
    reference = by_id[reference_frame_id]
    source_hashes = {row.frame_id: _hash(row.image) for row in rows}
    mask_hashes = {row.frame_id: _hash(row.mask) for row in rows}
    contract = dict(config=asdict(config), supplied_held_membership=True, supplied_unpooled_masks=True,
        supplied_reference_frame=True, artwork_identity_inferred=False, layer_identity_inferred=False,
        proposal_only=True, original_rgb_modified=False, output_rgb_emitted=False,
        grain_removed_from_output=False, browser_runtime_tested=False,
        noise_guarantee_calibrated=False, limitations=LIMITATIONS)
    error = None
    if not _contained(reference.origin, reference.mask.shape, reference.image.shape, config.viewport_margin):
        error = 'reference_clipped'
    elif int(reference.mask.sum()) < config.minimum_mask_pixels:
        error = 'insufficient_reference_mask'
    else:
        x, y = reference.origin
        h, w = reference.mask.shape
        template = np.ascontiguousarray(_analysis(reference.image, config.analysis_blur_sigma)[y:y+h, x:x+w])
        values = template[reference.mask].astype(np.float64)
        texture = float(np.sqrt(np.mean((values-values.mean(axis=0))**2)))
        contract['reference_texture_rms'] = texture
        if texture < config.minimum_texture_rms:
            error = 'insufficient_reference_texture'
    registrations = []
    for row in rows:
        if error is not None:
            registrations.append(Registration(row.frame_id,
                error if row.frame_id == reference_frame_id else 'reference_unavailable', row.origin, None))
        elif row.frame_id == reference_frame_id:
            registrations.append(Registration(row.frame_id, 'supplied_reference', row.origin, row.origin, 0.))
        else:
            registrations.append(_register(row, template, reference.mask, config))
    pooled, pooled_origin, projected = None, None, {}
    status = 'refused'
    if all(item.reference_origin is not None for item in registrations):
        origins = {item.frame_id: item.reference_origin for item in registrations}
        offsets = {row.frame_id: (row.origin[0]-origins[row.frame_id][0],
            row.origin[1]-origins[row.frame_id][1]) for row in rows}
        left = min(value[0] for value in offsets.values())
        top = min(value[1] for value in offsets.values())
        right = max(offsets[row.frame_id][0]+row.mask.shape[1] for row in rows)
        bottom = max(offsets[row.frame_id][1]+row.mask.shape[0] for row in rows)
        union = np.zeros((bottom-top, right-left), bool)
        for row in rows:
            x, y = offsets[row.frame_id]
            h, w = row.mask.shape
            union[y-top:y-top+h, x-left:x-left+w] |= row.mask
        projection_origins = {sid: (origin[0]+left, origin[1]+top) for sid, origin in origins.items()}
        if all(_contained(origin, union.shape, rows[0].image.shape, config.viewport_margin)
                for origin in projection_origins.values()):
            pooled, pooled_origin = _readonly(union), (left, top)
            for sid, (x, y) in projection_origins.items():
                screen = np.zeros(rows[0].image.shape[:2], bool)
                screen[y:y+union.shape[0], x:x+union.shape[1]] = union
                projected[sid] = _readonly(screen)
            status = 'pooled_registration_proposal'
        else:
            contract['pool_refusal'] = 'pooled_mask_outside_viewport'
    if (source_hashes != {row.frame_id: _hash(row.image) for row in rows}
            or mask_hashes != {row.frame_id: _hash(row.mask) for row in rows}):
        raise ValueError('source image or supplied mask changed during registration')
    contract['config'] = MappingProxyType(contract['config'])
    return HeldPoolingResult(status, reference_frame_id, tuple(registrations), pooled, pooled_origin,
        MappingProxyType(projected), MappingProxyType(source_hashes), MappingProxyType(mask_hashes),
        MappingProxyType(contract))
