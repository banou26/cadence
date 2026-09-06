"""Independent small color/coverage controls with exact integer placement.

Only ``case.training`` belongs in a recovery algorithm. Its clean background,
binary front-layer visibility and registration are supplied scene controls.
No target alpha, foreground color, material labels or grain parameters are
supplied as observations. Evaluation truth and held-out composites are separate.
"""
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np


LOCAL_SHAPE = (40, 64)
SCREEN_SHAPE = (56, 96)
SOURCE_IDS = tuple(range(12))
HELDOUT_IDS = (1, 5, 9)
HOLDOUT_RULE = 'source_id % 4 == 1; fixed before generating any observations'
CONTEXT_PROVENANCE = ('supplied clean B, integer registration and binary front-layer '
                      'visibility; no target opacity or color seeds')
GRAIN_MODEL = ('fixed sigma 1.5 code values; separable [1,2,1] spatial kernel; '
               '0.6 fixed field plus 0.8 independent source field; '
               'shared BGR or independent BGR fields; not independent source samples')


def _readonly(value, dtype=None):
    array = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _source_id(value):
    if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
            or int(value) not in SOURCE_IDS):
        raise ValueError('source ID must be an integer in 0..11')
    return int(value)


@dataclass(frozen=True)
class ColorLineObservation:
    """Immutable BGR 0..255 input, field-compatible with CompositeObservation."""

    source_id: int
    drawing_id: str
    time: float
    image: np.ndarray
    background: np.ndarray
    local_to_screen: np.ndarray
    unoccluded: np.ndarray
    known_opaque: None = None
    known_transparent: None = None

    def __post_init__(self):
        source_id = _source_id(self.source_id)
        image, background = np.asarray(self.image), np.asarray(self.background)
        matrix, visible = np.asarray(self.local_to_screen), np.asarray(self.unoccluded)
        if (self.drawing_id != 'a' or self.time != source_id / 24
                or image.shape != (*SCREEN_SHAPE, 3) or background.shape != image.shape
                or visible.shape != SCREEN_SHAPE or visible.dtype != bool
                or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or not np.array_equal(matrix[:2, :2], np.eye(2))
                or not np.array_equal(matrix[2], [0, 0, 1])
                or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))
                or self.known_opaque is not None or self.known_transparent is not None
                or any(not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 255)
                       for a in (image, background))):
            raise ValueError('fixed geometry, bounded observations and no supplied target labels required')
        object.__setattr__(self, 'source_id', source_id)
        object.__setattr__(self, 'time', float(self.time))
        for name, value, dtype in (('image', image, np.float32),
                                   ('background', background, np.float32),
                                   ('unoccluded', visible, bool),
                                   ('local_to_screen', matrix, np.float64)):
            object.__setattr__(self, name, _readonly(value, dtype))


@dataclass(frozen=True)
class ColorLineInput:
    """A standalone chronological partition with no sibling holdout or truth."""

    observations: tuple[ColorLineObservation, ...]
    local_shape: tuple[int, int] = LOCAL_SHAPE
    context_provenance: str = CONTEXT_PROVENANCE

    def __post_init__(self):
        observations = tuple(self.observations)
        if (not observations or not all(isinstance(o, ColorLineObservation) for o in observations)
                or any(b.source_id <= a.source_id for a, b in zip(observations, observations[1:]))
                or tuple(self.local_shape) != LOCAL_SHAPE
                or self.context_provenance != CONTEXT_PROVENANCE):
            raise ValueError('a chronological fixed-shape observation partition is required')
        object.__setattr__(self, 'observations', observations)
        object.__setattr__(self, 'local_shape', LOCAL_SHAPE)

    @property
    def source_ids(self):
        """Return only the IDs actually included in this partition."""
        return tuple(observation.source_id for observation in self.observations)


@dataclass(frozen=True)
class ColorLineTruth:
    """Evaluation-only latent arrays and source composites, never input seeds.

    All named regions are local-coordinate scoring masks. In particular,
    ``never_visible`` is a real material region without any observed evidence.
    Foreground color at alpha zero is an arbitrary zero convention, not truth
    that a recovery method can identify.
    """

    foreground: np.ndarray
    alpha: np.ndarray
    premultiplied: np.ndarray
    regions: Mapping[str, np.ndarray]
    _clean_images: tuple[np.ndarray, ...]
    _grain: tuple[np.ndarray, ...]

    def __post_init__(self):
        for name in ('foreground', 'alpha', 'premultiplied'):
            object.__setattr__(self, name, _readonly(getattr(self, name), np.float32))
        object.__setattr__(self, 'regions', MappingProxyType({
            name: _readonly(mask, bool) for name, mask in self.regions.items()}))
        for name in ('_clean_images', '_grain'):
            object.__setattr__(self, name, tuple(_readonly(a, np.float32)
                                                for a in getattr(self, name)))

    def clean_at_source(self, source_id):
        """Return the clean composite including the known front occluder."""
        return self._clean_images[_source_id(source_id)]

    def grain_at_source(self, source_id):
        """Return the independently generated additive grain before float32 rounding."""
        return self._grain[_source_id(source_id)]


@dataclass(frozen=True)
class ColorLineCase:
    """A fixed treatment with training, held-out evaluation, and separate truth."""

    name: str
    training: ColorLineInput
    heldout: ColorLineInput
    truth: ColorLineTruth
    noise: str
    background: str
    holdout_rule: str = HOLDOUT_RULE
    grain_model: str = GRAIN_MODEL

    def __post_init__(self):
        if (self.training.source_ids != tuple(i for i in SOURCE_IDS if i not in HELDOUT_IDS)
                or self.heldout.source_ids != HELDOUT_IDS or self.holdout_rule != HOLDOUT_RULE):
            raise ValueError('the independently declared training/held-out split is fixed')


def _artwork():
    foreground = np.zeros((*LOCAL_SHAPE, 3), np.float32)
    alpha = np.zeros(LOCAL_SHAPE, np.float32)
    regions = {}

    def rectangle(name, y, x, coverage, color):
        mask = np.zeros(LOCAL_SHAPE, bool)
        mask[y, x] = True
        alpha[mask] = coverage
        foreground[mask] = color
        regions[name] = mask

    rectangle('flat_material', slice(2, 16), slice(2, 20), .25, (45, 95, 205))
    alpha[3:15, 3:19] = .75
    alpha[4:14, 4:18] = 1
    regions['flat_opaque'] = regions['flat_material'] & (alpha == 1)
    regions['flat_aa'] = regions['flat_material'] & (alpha < 1)

    rectangle('touching_left', slice(3, 15), slice(24, 36), 1, (30, 175, 85))
    rectangle('touching_right', slice(3, 15), slice(36, 48), 1, (185, 60, 155))
    alpha[3, 24:48] = alpha[14, 24:48] = .5
    alpha[3:15, 24] = alpha[3:15, 47] = .5
    touching_line = np.zeros(LOCAL_SHAPE, bool)
    touching_line[4:14, 35:37] = True
    regions['touching_color_boundary'] = touching_line

    rectangle('isolated_opaque', slice(21, 22), slice(5, 6), 1, (220, 45, 105))
    rectangle('isolated_partial', slice(25, 26), slice(5, 6), .375, (70, 215, 195))
    rectangle('translucent_flat', slice(20, 32), slice(13, 29), .375, (190, 105, 45))
    rectangle('translucent_texture', slice(20, 35), slice(34, 48), .625, (0, 0, 0))
    yy, xx = np.indices(LOCAL_SHAPE)
    texture = np.stack((75 + 15 * (xx % 3), 175 - 20 * (yy % 3),
                        70 + 25 * ((xx + yy) % 2)), axis=2)
    foreground[regions['translucent_texture']] = texture[regions['translucent_texture']]
    rectangle('thin_partial_line', slice(36, 37), slice(3, 25), .5, (205, 185, 65))
    rectangle('similar_color', slice(22, 34), slice(53, 61), .5, (121, 141, 161))
    alpha[23:33, 54:60] = 1
    never_visible = np.zeros(LOCAL_SHAPE, bool)
    never_visible[29:32, 42:45] = True
    regions['never_visible'] = never_visible
    regions['transparent'] = alpha == 0
    return foreground, alpha, regions


def _background(source_id, matrix, mode):
    yy, xx = np.indices(SCREEN_SHAPE)
    base = np.array([120, 140, 160], np.float32)
    if mode == 'varying':
        offsets = np.array([((source_id * 7) % 13 - 6) * 3,
                            ((source_id * 5) % 11 - 5) * 4,
                            ((source_id * 3) % 7 - 3) * 5], np.float32)
        spatial = np.stack((2 * (xx % 7), 2 * (yy % 5), (xx + yy) % 9), axis=2)
        result = (base + offsets + spatial).astype(np.float32)
    else:
        offsets = ((source_id - 5) * np.array([2, -1, 3], np.float32) / 64
                   if mode == 'weak' else np.zeros(3, np.float32))
        result = np.broadcast_to(base + offsets, (*SCREEN_SHAPE, 3)).copy()
    if mode == 'varying':
        # A separately specified low-contrast underlay, not selected by target alpha.
        tx, ty = matrix[:2, 2].astype(int)
        result[ty + 20:ty + 36, tx + 51:tx + 63] = base + (source_id - 5) / 64
    return result


def _noise_field(seed, channels):
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((SCREEN_SHAPE[0] + 2, SCREEN_SHAPE[1] + 2, channels))
    horizontal = values[:, :-2] + 2 * values[:, 1:-1] + values[:, 2:]
    return (horizontal[:-2] + 2 * horizontal[1:-1] + horizontal[2:]) / 6


def make_color_line_case(*, noise='none', background='varying'):
    """Build a fixed small treatment without importing a recovery algorithm.

    ``noise`` is none/shared_bgr/independent_bgr. ``background`` is varying,
    weak, or constant. These are evaluation treatment choices, not fit inputs.
    Geometry is pure integer copying; fractional alpha is authored coverage,
    never created by image resampling. Grain is added after compositing, and
    the fixed numeric range leaves clipping unnecessary.
    """
    if noise not in ('none', 'shared_bgr', 'independent_bgr'):
        raise ValueError('unknown noise control')
    if background not in ('varying', 'weak', 'constant'):
        raise ValueError('unknown background control')
    foreground, alpha, regions = _artwork()
    premultiplied = foreground * alpha[..., None]
    observations, clean_images, grain_images = [], [], []
    channels = 1 if noise == 'shared_bgr' else 3
    fixed_noise = _noise_field(47021, channels) if noise != 'none' else None
    for source_id in SOURCE_IDS:
        matrix = np.eye(3, dtype=np.float64)
        tx, ty = 4 + 2 * source_id, 8 + source_id % 3
        matrix[:2, 2] = (tx, ty)
        plate = _background(source_id, matrix, background)
        clean = plate.copy()
        local_view = np.s_[ty:ty + LOCAL_SHAPE[0], tx:tx + LOCAL_SHAPE[1]]
        clean[local_view] = premultiplied + (1 - alpha[..., None]) * plate[local_view]
        hidden = regions['never_visible'].copy()
        column = 25 + 4 * (source_id % 3)
        hidden[9:25, column:column + 2] = True
        unoccluded = np.ones(SCREEN_SHAPE, bool)
        unoccluded[local_view] = ~hidden
        clean[~unoccluded] = (25, 40, 55)
        if noise == 'none':
            grain = np.zeros_like(clean)
        else:
            field = 1.5 * (.6 * fixed_noise + .8 * _noise_field(59011 + source_id, channels))
            grain = np.broadcast_to(field, clean.shape).astype(np.float32).copy()
        image = clean + grain
        observations.append(ColorLineObservation(source_id, 'a', source_id / 24,
                                                 image, plate, matrix, unoccluded))
        clean_images.append(clean)
        grain_images.append(grain)
    truth = ColorLineTruth(foreground, alpha, premultiplied, regions,
                           tuple(clean_images), tuple(grain_images))
    training = ColorLineInput(tuple(o for o in observations if o.source_id not in HELDOUT_IDS))
    heldout = ColorLineInput(tuple(o for o in observations if o.source_id in HELDOUT_IDS))
    return ColorLineCase(f'color_line_{background}_{noise}', training, heldout, truth, noise, background)


def color_line_cases():
    """Return fixed clean, correlated-grain and background-ambiguity controls."""
    return tuple(make_color_line_case(noise=noise, background=background)
                 for noise, background in (('none', 'varying'), ('shared_bgr', 'varying'),
                                           ('independent_bgr', 'varying'), ('none', 'weak'),
                                           ('shared_bgr', 'weak'), ('none', 'constant')))
