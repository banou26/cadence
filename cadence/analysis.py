"""Non-destructive, spatial analysis and conservative temporal boundaries.

Inputs are BGR uint8, uint16, or explicitly scaled floating point. ``original``
preserves exactly the supplied pixels, not an upstream file or pre-resize image.
Analysis filtering is spatial only. Its residual contains fine artwork as well
as nuisance variation and must never be used as an isolated grain layer.

Coarse translation-compensated boundary classification runs before per-range
statistics. Both hard cuts and ambiguous transitions are aggregation barriers.
Candidate scenes are a separate, wider scope for registration hypotheses only:
ordinary uncertainty is retained inside them, never converted to scene continuity.
This is a heuristic first stage, not a dissolve detector or a semantic shot oracle.
"""
from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

from .grain import finite_summary, profile_grain


_BGR_TO_Y = np.array([.0722, .7152, .2126], np.float32)


def _immutable(array):
    contiguous = np.ascontiguousarray(array)
    return np.frombuffer(contiguous.tobytes(), contiguous.dtype).reshape(contiguous.shape)


@dataclass(frozen=True)
class AnalysisConfig:
    spatial_sigma: float = 1.0
    coarse_max_dimension: int = 256
    profile_samples_per_shot: int = 3

    def __post_init__(self):
        if (isinstance(self.spatial_sigma, (bool, np.bool_))
                or not isinstance(self.spatial_sigma, (int, float, np.floating))
                or not np.isfinite(self.spatial_sigma) or self.spatial_sigma <= 0):
            raise ValueError('spatial_sigma must be finite and positive')
        object.__setattr__(self, 'spatial_sigma', float(self.spatial_sigma))
        for name, minimum in (('coarse_max_dimension', 16), ('profile_samples_per_shot', 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')


@dataclass(frozen=True)
class AnalysisFrame:
    original: np.ndarray
    analysis_bgr: np.ndarray
    filtered_residual: np.ndarray


@dataclass(frozen=True)
class BoundaryEvidence:
    """Boundary before ``right_index``; shifts use coarse pixels, not native pixels.

    These metrics describe cut screening, not an accepted registration transform
    or a calibrated probability. Downstream registration must be measured anew.
    """

    right_index: int
    label: str
    barrier: bool
    shift_xy: tuple
    overlap_fraction: float
    phase_response: float
    correlation: float | None
    mean_absolute_change: float
    offset_corrected_change: float
    changed_fraction: float
    histogram_distance: float
    reason: str

    @property
    def scene_barrier(self):
        """Do not propose registration across cuts or unresolved one-frame inserts."""
        return self.label in ('hard_cut', 'flash_or_insert')

    def summary(self):
        return dict(**asdict(self), shift_units='coarse_analysis_pixels',
                    aggregation_barrier=self.barrier, candidate_scene_barrier=self.scene_barrier)


@dataclass(frozen=True)
class ShotNuisance:
    """Source-selected spatial variation, explicitly not calibrated temporal noise."""

    sampled_indices: tuple
    supported_profiles: int
    spatial_band_sigma: tuple | None
    spatial_filtered_sigma: float | None
    temporal_status: str = 'uncalibrated'
    temporal_sigma: None = None

    def summary(self):
        return dict(**asdict(self),
                    model='source-selected detrended spatial nuisance proxy',
                    limitations=[
                        'Fine artwork and texture can contribute to the spatial proxy.',
                        'No vetted aligned temporal observations; grain is uncalibrated.',
                        'No independent-pixel assumption or probability is claimed.'])


@dataclass(frozen=True)
class ShotAnalysis:
    """Half-open aggregation range [start, stop), not a semantic scene partition."""

    start: int
    stop: int
    nuisance: ShotNuisance

    def summary(self):
        return dict(start=self.start, stop=self.stop, nuisance=self.nuisance.summary())


@dataclass(frozen=True)
class CandidateScene:
    """Half-open scope for registration hypotheses, with unresolved internal edges.

    Absolute ``unresolved_boundary_indices`` index the right frame of each
    internal aggregation barrier. Their presence permits only testing a motion
    hypothesis, not accepting that motion, sharing artwork, or averaging pixels.
    ``aggregation_range_indices`` index AnalysisSequence.aggregation_ranges.
    """

    start: int
    stop: int
    aggregation_range_indices: tuple
    unresolved_boundary_indices: tuple

    def summary(self):
        return dict(**asdict(self), purpose='registration_hypotheses_only',
                    permits_temporal_averaging=False)


@dataclass(frozen=True)
class AnalysisSequence:
    frames: tuple
    boundaries: tuple
    shots: tuple
    config: AnalysisConfig
    float_range: str

    @property
    def aggregation_ranges(self):
        """Conservative ranges; ``shots`` remains the existing compatibility name."""
        return self.shots

    @property
    def candidate_scenes(self):
        """Registration-only ranges, separated by hard cuts and flashes/inserts.

        An ambiguous boundary is not evidence of a scene change. Registration
        must independently test it; failed edges may leave disconnected graphs.
        """
        bounds = [0] + [boundary.right_index for boundary in self.boundaries if boundary.scene_barrier]
        bounds.append(len(self.frames))
        return tuple(CandidateScene(
            start, stop,
            tuple(index for index, part in enumerate(self.aggregation_ranges)
                  if start <= part.start and part.stop <= stop),
            tuple(boundary.right_index for boundary in self.boundaries
                  if start < boundary.right_index < stop and boundary.barrier))
            for start, stop in zip(bounds[:-1], bounds[1:]) if start < stop)

    def summary(self):
        return dict(
            frame_count=len(self.frames), config=asdict(self.config), float_range=self.float_range,
            supplied_shapes=[list(frame.original.shape) for frame in self.frames],
            supplied_dtypes=[str(frame.original.dtype) for frame in self.frames],
            original_scope='Exact supplied pixels only; upstream resizing is not reversed.',
            analysis_scale='BGR float32, 0..255; spatial filtering only',
            residual_scope='Filtered residual can contain authored fine detail, not pure noise.',
            boundaries=[boundary.summary() for boundary in self.boundaries],
            shots=[shot.summary() for shot in self.shots],
            shots_semantics='Compatibility name for conservative aggregation ranges, not scene boundaries.',
            aggregation_ranges=[part.summary() for part in self.aggregation_ranges],
            candidate_scenes=[scene.summary() for scene in self.candidate_scenes],
            limitations=[
                'Coarse hard-cut thresholds are heuristic, not calibrated probabilities.',
                'Translation with sufficient overlap is tested; zooms, large pans, and redraws can be ambiguous.',
                'Candidate scenes permit registration hypotheses across ordinary uncertainty, not accepted motion or temporal averaging.',
                'Registration hypotheses must preserve boundary labels and can remain disconnected.',
                'Slow dissolves and other gradual transitions are not solved.',
                'A one-frame returning flash cannot be distinguished from an inserted shot.',
                'No temporally calibrated grain model or clean output image is produced.'])


def _bgr255(image, float_range):
    if image.dtype == np.uint8:
        return image.astype(np.float32)
    if image.dtype == np.uint16:
        return image.astype(np.float32) / 257.0
    if not np.issubdtype(image.dtype, np.floating):
        raise ValueError('expected uint8, uint16, or floating-point BGR input')
    maximum = 1.0 if float_range == '0_1' else 255.0
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > maximum:
        raise ValueError(f'floating-point input must be finite in {float_range}')
    return image.astype(np.float32) * (255.0 if float_range == '0_1' else 1.0)


def _coarse(image, maximum):
    h, w = image.shape[:2]
    scale = min(1.0, maximum / max(h, w))
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def _histogram_distance(a, b):
    distances = []
    for channel in range(3):
        ha = np.histogram(a[..., channel], bins=16, range=(0, 256))[0] / a[..., channel].size
        hb = np.histogram(b[..., channel], bins=16, range=(0, 256))[0] / b[..., channel].size
        distances.append(np.abs(ha - hb).sum())
    return float(np.mean(distances))


def _pair(a, b, right_index):
    h, w = a.shape[:2]
    ya, yb = a @ _BGR_TO_Y, b @ _BGR_TO_Y
    phase_response = 0.0
    shifts = [(0.0, 0.0)]
    if min(h, w) >= 8 and min(float(ya.std()), float(yb.std())) >= 1.0:
        window = cv2.createHanningWindow((w, h), cv2.CV_32F)
        shift, response = cv2.phaseCorrelate(ya.copy(), yb.copy(), window)
        if np.isfinite(response):
            phase_response = float(response)
        if (np.isfinite(shift).all() and phase_response >= .1
                and abs(shift[0]) <= .4 * w and abs(shift[1]) <= .4 * h):
            shifts.append(tuple(float(value) for value in shift))
    candidates = []
    for dx, dy in shifts:
        matrix = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
        warped = cv2.warpAffine(a, matrix, (w, h), flags=cv2.INTER_LINEAR)
        valid = cv2.warpAffine(np.ones((h, w), np.float32), matrix, (w, h),
                               flags=cv2.INTER_LINEAR) >= .999
        if min(h, w) >= 8:
            valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        if valid.sum() < .4 * h * w:
            continue
        x, y = warped[valid], b[valid]
        delta = y - x
        corrected = delta - np.median(delta, axis=0)
        lx, ly = x @ _BGR_TO_Y, y @ _BGR_TO_Y
        lx, ly = lx - lx.mean(), ly - ly.mean()
        norm = float(np.linalg.norm(lx) * np.linalg.norm(ly))
        correlation = float(np.clip(lx @ ly / norm, -1, 1)) if norm > len(lx) else None
        candidates.append(dict(shift_xy=(dx, dy), overlap_fraction=float(valid.mean()),
                               correlation=correlation, mean_absolute_change=float(np.abs(delta).mean()),
                               offset_corrected_change=float(np.abs(corrected).mean()),
                               changed_fraction=float((np.abs(delta).max(axis=1) > 12.0).mean())))
    # Offset correction is a registration score only, never a replacement for original pixels.
    best = min(candidates, key=lambda item: item['offset_corrected_change'])
    corr = best['correlation']
    change, corrected = best['mean_absolute_change'], best['offset_corrected_change']
    changed = best['changed_fraction']
    hist = _histogram_distance(a, b)
    if change <= 3.0 or (corr is not None and corr >= .90 and change <= 8.0 and changed <= .20):
        label, reason = 'continuous', 'Low compensated change on observed overlap.'
    elif corr is not None and corr >= .94 and (corrected <= 8.0 or change >= 12.0):
        label, reason = 'ambiguous_lighting', 'Structure agrees but substantial photometric change remains.'
    elif (corr is not None and corr < .35 and change >= 12.0 and changed >= .60
          and (hist >= .30 or change >= 22.0)):
        label, reason = 'hard_cut', 'Broad change and weak compensated structural agreement.'
    else:
        label, reason = 'ambiguous', 'Insufficient evidence to certify continuity or a hard cut.'
    return BoundaryEvidence(right_index, label, label != 'continuous',
                            phase_response=phase_response, histogram_distance=hist, reason=reason, **best)


def _nuisance(frames, start, stop, samples, float_range):
    indices = tuple(int(index) for index in np.unique(np.linspace(start, stop - 1,
                                                                  min(samples, stop - start), dtype=int)))
    supported = []
    for index in indices:
        image = frames[index].original
        if min(image.shape[:2]) >= 16:
            profile = profile_grain(_bgr255(image, float_range))
            if profile.reliable:
                supported.append(profile)
    if not supported:
        return ShotNuisance(indices, 0, None, None)
    bands = finite_summary(np.median([profile.band_sigma for profile in supported], axis=0))
    return ShotNuisance(indices, len(supported), tuple(tuple(row) for row in bands),
                        float(np.median([profile.filtered_sigma for profile in supported])))


def analyze_sequence(frames, *, config=None, float_range='0_255'):
    """Analyze supplied frames without changing or temporally blending their pixels.

    Float scale is never guessed: the default treats floats as 0..255 code levels,
    including dark values below one. Use ``float_range='0_1'`` for normalized input.
    uint16 always uses the full 0..65535 range. Empty sequences are valid; all
    nonempty frames must have one common positive HWC3 shape. Retained arrays use
    immutable byte-backed copies, so mutation of the caller's inputs is harmless.
    ``aggregation_ranges`` (also named ``shots``) split at all uncertain edges;
    ``candidate_scenes`` permit later registration to investigate those edges
    except hard cuts and unresolved one-frame flash/insert transitions.
    """
    if float_range not in ('0_255', '0_1'):
        raise ValueError("float_range must be '0_255' or '0_1'")
    config = AnalysisConfig() if config is None else config
    if not isinstance(config, AnalysisConfig):
        raise TypeError('config must be AnalysisConfig')
    prepared, coarse = [], []
    shape = None
    for supplied in frames:
        supplied = np.asarray(supplied)
        if supplied.ndim != 3 or supplied.shape[2] != 3 or min(supplied.shape[:2]) < 1:
            raise ValueError('each frame must have a positive HWC3 BGR shape')
        if shape is not None and supplied.shape != shape:
            raise ValueError('all supplied frames must have the same shape')
        shape = supplied.shape
        bgr = _bgr255(supplied, float_range)
        filtered = cv2.GaussianBlur(bgr, (0, 0), config.spatial_sigma)
        prepared.append(AnalysisFrame(_immutable(supplied), _immutable(filtered), _immutable(bgr - filtered)))
        coarse.append(_coarse(filtered, config.coarse_max_dimension))
    boundaries = [_pair(coarse[index - 1], coarse[index], index) for index in range(1, len(coarse))]
    # Returning one-frame events are ambiguous flashes/inserts, not asserted cuts.
    initial = tuple(boundaries)
    for middle in range(1, len(coarse) - 1):
        if initial[middle - 1].barrier and initial[middle].barrier:
            returning = _pair(coarse[middle - 1], coarse[middle + 1], middle + 1)
            if returning.label == 'continuous':
                for index in (middle - 1, middle):
                    boundaries[index] = replace(boundaries[index], label='flash_or_insert', barrier=True,
                                                reason='Neighboring frames agree across a one-frame event.')
    bounds = [0] + [boundary.right_index for boundary in boundaries if boundary.barrier] + [len(prepared)]
    # No per-range statistic is computed until all temporal barriers are frozen.
    shots = tuple(ShotAnalysis(start, stop, _nuisance(prepared, start, stop,
                                                    config.profile_samples_per_shot, float_range))
                  for start, stop in zip(bounds[:-1], bounds[1:]) if start < stop)
    return AnalysisSequence(tuple(prepared), tuple(boundaries), shots, config, float_range)
