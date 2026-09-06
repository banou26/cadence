"""Independent inverse-color/alpha controls with explicit source-frame holdouts.

Only ``case.recovery_input`` may enter a solver. Background plates, occlusion,
drawing IDs and registration are supplied fixture controls, not inferred native
facts. Clean/alternative latent artwork and analytic rendering live in truth.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from eval.decomposition_fixture import DecompositionTruth, OracleLayers


CONTEXT_PROVENANCE = ('supplied clean background plate and unoccluded support; '
                      'oracle-controlled fixture, not automatic inference')
HOLDOUT_RULE = 'source_id % 4 == 1; declared before image generation or scoring'


def _readonly(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _matrix(value):
    result = _readonly(value, np.float64)
    if (result.shape != (3, 3) or not np.isfinite(result).all()
            or not np.allclose(result[2], [0, 0, 1], atol=1e-12, rtol=0)
            or abs(np.linalg.det(result[:2, :2])) < 1e-8):
        raise ValueError('a finite nonsingular affine local-to-screen matrix is required')
    return result


@dataclass(frozen=True)
class InverseObservation:
    """One observed composite and supplied source-screen reconstruction context.

    BGR arrays use float32 code values 0..255. ``background`` is the exact clean
    plate beneath the target in this controlled scene. Observation grain is
    added after compositing and is not included in this plate. ``unoccluded``
    excludes every partially or fully covered pixel of the front occluder, but
    includes fractional target edges. Optional masks constrain target alpha at
    original screen samples; absence of a label never implies transparency.
    """

    source_id: int
    drawing_id: str
    time: float
    image: np.ndarray
    background: np.ndarray
    local_to_screen: np.ndarray
    unoccluded: np.ndarray
    known_opaque: np.ndarray | None = None
    known_transparent: np.ndarray | None = None

    def __post_init__(self):
        image, background = _readonly(self.image, np.float32), _readonly(self.background, np.float32)
        unoccluded = np.asarray(self.unoccluded)
        if (not isinstance(self.source_id, (int, np.integer)) or isinstance(self.source_id, (bool, np.bool_))
                or self.source_id < 0 or not isinstance(self.drawing_id, str) or not self.drawing_id
                or not np.isfinite(self.time) or image.ndim != 3 or image.shape[-1] != 3
                or min(image.shape[:2]) < 1 or background.shape != image.shape
                or not np.isfinite(image).all() or not np.isfinite(background).all()
                or np.any(image < 0) or np.any(image > 255)
                or np.any(background < 0) or np.any(background > 255)
                or unoccluded.dtype != np.bool_ or unoccluded.shape != image.shape[:2]):
            raise ValueError('bounded BGR observations/plates, boolean visibility and valid IDs/time are required')
        masks = []
        for mask in (self.known_opaque, self.known_transparent):
            if mask is not None:
                mask = np.asarray(mask)
                if (mask.dtype != np.bool_ or mask.shape != image.shape[:2]
                        or np.any(mask & ~unoccluded)):
                    raise ValueError('optional alpha labels must be boolean and unoccluded')
                mask = _readonly(mask)
            masks.append(mask)
        if masks[0] is not None and masks[1] is not None and np.any(masks[0] & masks[1]):
            raise ValueError('opaque and transparent support cannot overlap')
        for name, value in (('image', image), ('background', background),
                            ('unoccluded', _readonly(unoccluded)),
                            ('local_to_screen', _matrix(self.local_to_screen)),
                            ('known_opaque', masks[0]), ('known_transparent', masks[1]),
                            ('source_id', int(self.source_id)), ('time', float(self.time))):
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class InverseDrawingInput:
    """A standalone input partition; it carries no sibling holdout or truth."""

    observations: tuple[InverseObservation, ...]
    local_shape: tuple[int, int]
    context_provenance: str = CONTEXT_PROVENANCE

    def __post_init__(self):
        observations, shape = tuple(self.observations), tuple(self.local_shape)
        if (not observations or not all(isinstance(value, InverseObservation) for value in observations)
                or len({value.source_id for value in observations}) != len(observations)
                or any(second.time <= first.time for first, second in zip(observations, observations[1:]))
                or len(shape) != 2 or any(not isinstance(value, (int, np.integer))
                                        or isinstance(value, (bool, np.bool_)) or value < 2 for value in shape)
                or self.context_provenance != CONTEXT_PROVENANCE):
            raise ValueError('unique chronological observations, canonical H,W and supplied-context provenance required')
        object.__setattr__(self, 'observations', observations)
        object.__setattr__(self, 'local_shape', tuple(map(int, shape)))

    @property
    def source_ids(self):
        return tuple(value.source_id for value in self.observations)

    @property
    def drawing_ids(self):
        return tuple(dict.fromkeys(value.drawing_id for value in self.observations))

    def for_drawing(self, drawing_id):
        selected = tuple(value for value in self.observations if value.drawing_id == drawing_id)
        if not selected:
            raise ValueError('drawing ID is absent from this input partition')
        return InverseDrawingInput(selected, self.local_shape)


@dataclass(frozen=True)
class InverseDrawingCase:
    name: str
    recovery_input: InverseDrawingInput
    heldout: InverseDrawingInput
    truth: 'InverseDrawingTruth'
    holdout_rule: str = HOLDOUT_RULE

    def __post_init__(self):
        if (set(self.recovery_input.source_ids) & set(self.heldout.source_ids)
                or self.recovery_input.local_shape != self.heldout.local_shape
                or self.holdout_rule != HOLDOUT_RULE):
            raise ValueError('training and heldout source IDs must be disjoint with a declared split')


class InverseDrawingTruth:
    """Evaluation-only art and cv2 oracle; no recovery model is imported here."""

    source_fps = 24.
    end_time = 2.
    local_shape = (80, 88)
    screen_shape = (128, 176)
    constant_background_color = np.array([120., 140., 155.], np.float32)

    def __init__(self, *, similarity=False, noise_sigma=0., constant_background=False):
        self._base = DecompositionTruth(similarity=similarity)
        self.similarity, self.noise_sigma = similarity, float(noise_sigma)
        self.constant_background = constant_background
        self.times = _readonly(np.arange(49, dtype=np.float64) / self.source_fps)
        self.art, self.alpha, self.premultiplied, self.translucent = {}, {}, {}, {}
        self.alternative_alpha, self.alternative_premultiplied = {}, {}
        self.never_observed_foreground = self._base.never_observed_foreground
        self.thin_appendage = self._base.thin_appendage
        for identity in ('a', 'b'):
            art, alpha = self._base.art[identity].copy(), self._base.alpha[identity].copy()
            patch = np.zeros(self.local_shape, np.uint8)
            center = (61, 42) if identity == 'a' else (65, 35)
            cv2.circle(patch, center, 5, 1, -1)
            patch = patch.astype(bool) & (alpha == 0)
            alpha[patch] = .35 if identity == 'a' else .65
            art[patch] = [90., 230., 120.]
            premultiplied = alpha[..., None] * art
            alternative_alpha = .9 * alpha
            # Under a uniform fixed B this is an exact opacity/color ambiguity:
            # P' = P - .1 * alpha * B, alpha' = .9 * alpha.
            alternative = premultiplied - .1 * alpha[..., None] * self.constant_background_color
            if np.any(alternative < -1e-5) or np.any(alternative > 255 * alternative_alpha[..., None] + 1e-5):
                raise ValueError('ambiguity control must retain physical bounded premultiplied colors')
            for mapping, value in ((self.art, art), (self.alpha, alpha),
                                   (self.premultiplied, premultiplied), (self.translucent, patch),
                                   (self.alternative_alpha, alternative_alpha),
                                   (self.alternative_premultiplied, alternative)):
                mapping[identity] = _readonly(value)

    def local_to_screen(self, time):
        return self._base.local_to_screen(time)

    def drawing_id_at(self, time):
        return self._base.drawing_id_at(time)

    def background_at(self, time):
        sample = self._base._sample(time)
        if self.constant_background:
            result = np.empty((*self.screen_shape, 3), np.float32)
            result[:] = self.constant_background_color
        else:
            offset = np.array([35 * math.sin(2 * math.pi * sample / 11 + .2),
                               32 * math.cos(2 * math.pi * sample / 13 + 1.1),
                               40 * math.sin(2 * math.pi * sample / 17 + 2.)], np.float32)
            result = self._base._background + offset
        return _readonly(result, np.float32)

    def _warp(self, pixels, matrix):
        return cv2.warpAffine(pixels, matrix[:2], self.screen_shape[::-1], flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def layers_at(self, time, *, alternative=False):
        base = self._base.layers_at(time)
        alpha = self.alternative_alpha if alternative else self.alpha
        premultiplied = self.alternative_premultiplied if alternative else self.premultiplied
        return OracleLayers(
            self.background_at(time),
            _readonly(self._warp(premultiplied[base.drawing_id], base.local_to_screen)),
            _readonly(self._warp(alpha[base.drawing_id], base.local_to_screen)),
            base.occluder_premultiplied, base.occluder_alpha, base.local_to_screen, base.drawing_id)

    def render(self, time, *, alternative=False):
        layers = self.layers_at(time, alternative=alternative)
        result = layers.target_premultiplied + (1 - layers.target_alpha[..., None]) * layers.background
        return (layers.occluder_premultiplied
                + (1 - layers.occluder_alpha[..., None]) * result).astype(np.float32)


def _measurement_frames(truth):
    frames = np.stack([truth.render(time) for time in truth.times])
    if truth.noise_sigma:
        rng = np.random.default_rng(917)
        state = np.zeros(truth.screen_shape, np.float32)
        for index in range(len(frames)):
            innovation = cv2.GaussianBlur(rng.normal(size=state.shape).astype(np.float32), (0, 0), .7)
            innovation /= max(float(innovation.std()), 1e-6)
            state = .75 * state + math.sqrt(1 - .75 ** 2) * innovation
            channel_noise = rng.normal(0, .15, frames.shape[1:]).astype(np.float32)
            frames[index] = np.clip(frames[index] + truth.noise_sigma * (state[..., None] + channel_noise), 0, 255)
    return frames


def _case(name, *, similarity=False, noise_sigma=0., constant_background=False,
          include_known_supports=False):
    truth = InverseDrawingTruth(similarity=similarity, noise_sigma=noise_sigma,
                               constant_background=constant_background)
    frames = _measurement_frames(truth)
    training, heldout = [], []
    for source_id, (time, image) in enumerate(zip(truth.times, frames)):
        layers = truth.layers_at(time)
        unoccluded = layers.occluder_alpha == 0
        opaque = transparent = None
        if include_known_supports and not constant_background:
            opaque = unoccluded & (layers.target_alpha == 1)
            transparent = unoccluded & (layers.target_alpha == 0)
        observation = InverseObservation(
            source_id, layers.drawing_id, float(time), image, layers.background,
            layers.local_to_screen, unoccluded, opaque, transparent)
        (heldout if source_id % 4 == 1 else training).append(observation)
    return InverseDrawingCase(name, InverseDrawingInput(tuple(training), truth.local_shape),
                              InverseDrawingInput(tuple(heldout), truth.local_shape), truth)


def make_inverse_drawing_suite(*, include_known_supports=False):
    """Four reconstruction controls and one non-identifiable opacity control.

    The source-ID holdout is fixed before generation and is not tuned to fit
    quality. Grain is temporally correlated across the sequence, including the
    split boundary; this is a source-frame holdout, not independent noise draws.
    The ambiguity case always omits optional alpha labels. No background/noise
    statistics are estimated from either input partition.
    """
    if not isinstance(include_known_supports, bool):
        raise ValueError('include_known_supports must be explicitly boolean')
    options = dict(include_known_supports=include_known_supports)
    return (_case('integer_exact', **options), _case('subpixel_rotation', similarity=True, **options),
            _case('correlated_noise', noise_sigma=1.7, **options),
            _case('subpixel_rotation_noise', similarity=True, noise_sigma=1.7, **options),
            _case('constant_background_ambiguity', constant_background=True, **options))
