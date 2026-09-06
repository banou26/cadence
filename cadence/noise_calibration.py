"""Training-only background-null nuisance calibration, not grain extraction.

The supplied model gives I-B=grain where the target layer is absent. Elsewhere
that residual also contains artwork. Calibration therefore needs enough complete
unoccluded tiles whose coarse residual is near zero, and assumes most selected
tiles are genuinely background-null. Fine authored texture can violate that
assumption without being identifiable from these statistics alone.
"""
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .inverse_drawing import CompositeObservation, _readonly


@dataclass(frozen=True)
class NoiseCalibrationConfig:
    """Fixed source-domain tile selection limits; no fit or holdout tuning."""

    tile_size: int = 32
    maximum_tiles_per_frame: int = 256
    minimum_frames: int = 3
    minimum_tiles: int = 24
    minimum_distinct_tiles: int = 12
    coarse_sigma: float = 3.
    coarse_residual_limit: float = 3.
    lags: tuple = (1, 2, 4, 8)

    def __post_init__(self):
        for value, lower in ((self.tile_size, 12), (self.maximum_tiles_per_frame, 1),
                             (self.minimum_frames, 1), (self.minimum_tiles, 1),
                             (self.minimum_distinct_tiles, 1)):
            if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < lower:
                raise ValueError('invalid noise calibration tile or coverage limit')
        if (not np.isfinite(self.coarse_sigma) or self.coarse_sigma <= 0
                or not np.isfinite(self.coarse_residual_limit) or self.coarse_residual_limit <= 0
                or not self.lags or len(set(self.lags)) != len(self.lags)
                or any(not isinstance(lag, (int, np.integer)) or not 0 < lag < self.tile_size
                       for lag in self.lags)):
            raise ValueError('invalid noise calibration filter or lag settings')
        for name in ('tile_size', 'maximum_tiles_per_frame', 'minimum_frames', 'minimum_tiles',
                     'minimum_distinct_tiles'):
            object.__setattr__(self, name, int(getattr(self, name)))
        for name in ('coarse_sigma', 'coarse_residual_limit'):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, 'lags', tuple(int(lag) for lag in self.lags))


@dataclass(frozen=True)
class NoiseCalibration:
    """Conditional BGR covariance and measured correlation, in source code units.

    ``bgr_covariance`` is 3x3 on the 0..255 intensity scale, not normalized LS
    units. It can be singular for shared-channel grain or zero for zero residual.
    No artificial diagonal floor is inserted. Consumers must inspect ``reliable``
    and choose any numerical floor explicitly. None of the counts below is an
    effective independent sample count.
    """

    bgr_covariance: np.ndarray
    bgr_sigma: np.ndarray
    pooled_sigma: float
    reliable: bool
    status: str
    spatial: dict
    temporal: dict
    diagnostics: dict

    def summary(self):
        """Return JSON-safe calibration, assumptions and all selection provenance."""
        return dict(status=self.status, reliable=self.reliable,
                    covariance_units='BGR 0..255 code-value squared',
                    bgr_covariance=self.bgr_covariance.tolist() if np.isfinite(self.bgr_covariance).all() else None,
                    bgr_sigma=self.bgr_sigma.tolist() if np.isfinite(self.bgr_sigma).all() else None,
                    pooled_sigma=self.pooled_sigma if np.isfinite(self.pooled_sigma) else None,
                    spatial=self.spatial, temporal=self.temporal, diagnostics=self.diagnostics)


def _correlation(first, second):
    a = first.reshape(-1, 3).astype(np.float64)
    b = second.reshape(-1, 3).astype(np.float64)
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    numerator = np.sum(a * b, axis=0)
    denominator = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
    values = np.full(3, np.nan)
    np.divide(numerator, denominator, out=values, where=denominator > 1e-12)
    return np.clip(values, -1, 1)


def _median_finite(rows):
    rows = np.asarray(rows, np.float64).reshape(-1, 3)
    result = []
    for channel in range(3):
        values = rows[:, channel]
        values = values[np.isfinite(values)]
        result.append(float(np.median(values)) if len(values) else None)
    return result


def calibrate_noise(observations, *, config=None):
    """Estimate nuisance covariance from a chronological training observation stream.

    Only image, supplied clean background, unoccluded support and source IDs are
    read. A complete tile is selected by its coarse I-B residual, never by fitted
    alpha, motion residual, fine noise variance, or holdout agreement. Per-channel
    variances and normalized channel correlations are aggregated separately so a
    few colored-art tiles cannot turn exactly shared noise into independent RGB.
    The assembled covariance is projected to positive semidefinite if needed.

    One previous frame's selected residual tiles are retained for descriptive
    temporal correlation at actual source-ID gaps. Spatial and temporal dependence
    are reported, never converted into an independence-based uncertainty bound.
    Input images remain unchanged and are not retained in the returned result.
    """
    config = NoiseCalibrationConfig() if config is None else config
    if not isinstance(config, NoiseCalibrationConfig):
        raise ValueError('config must be NoiseCalibrationConfig')
    moments, tile_means, frame_reports, positions = [], [], [], set()
    spatial = {(axis, lag): [] for axis in ('x', 'y') for lag in config.lags}
    temporal, previous, previous_id = {}, {}, None
    size = config.tile_size
    for observation in observations:
        if not isinstance(observation, CompositeObservation):
            raise ValueError('training observations must be CompositeObservation instances')
        source_id = int(observation.source_id)
        if previous_id is not None and source_id <= previous_id:
            raise ValueError('training source IDs must be strictly increasing')
        residual = observation.image - observation.background
        coarse = cv2.GaussianBlur(residual, (0, 0), config.coarse_sigma)
        h, w = residual.shape[:2]
        margin = int(np.ceil(3 * config.coarse_sigma))
        candidates, complete = [], 0
        for y in range(margin, h - margin - size + 1, size):
            for x in range(margin, w - margin - size + 1, size):
                if not observation.unoccluded[y:y + size, x:x + size].all():
                    continue
                complete += 1
                score = float(np.percentile(np.abs(coarse[y:y + size, x:x + size]).max(axis=2), 90))
                if score <= config.coarse_residual_limit:
                    candidates.append((y, x, score))
        if len(candidates) > config.maximum_tiles_per_frame:
            chosen = np.linspace(0, len(candidates) - 1, config.maximum_tiles_per_frame, dtype=int)
            selected = [candidates[index] for index in chosen]
        else:
            selected = candidates
        current, reports = {}, []
        for y, x, score in selected:
            tile = residual[y:y + size, x:x + size].copy()
            values = tile.reshape(-1, 3).astype(np.float64)
            mean = values.mean(axis=0)
            values -= mean
            covariance = values.T @ values / (len(values) - 1)
            moments.append(covariance)
            tile_means.append(mean)
            positions.add((y, x))
            current[(y, x)] = tile
            reports.append(dict(y=y, x=x, size=size, coarse_residual_p90=score,
                                residual_mean_bgr=mean.tolist(), bgr_covariance=covariance.tolist()))
            for lag in config.lags:
                spatial[('x', lag)].append(_correlation(tile[:, :-lag], tile[:, lag:]))
                spatial[('y', lag)].append(_correlation(tile[:-lag], tile[lag:]))
            if (y, x) in previous:
                gap = source_id - previous_id
                temporal.setdefault(gap, []).append(_correlation(previous[(y, x)], tile))
        frame_reports.append(dict(source_id=source_id, complete_unoccluded_tiles=complete,
            coarse_null_candidate_tiles=len(candidates), selected_tiles=len(selected), tiles=reports))
        previous, previous_id = current, source_id
        del observation, residual, coarse
    if not frame_reports:
        raise ValueError('at least one training observation is required')
    used_frames = sum(frame['selected_tiles'] > 0 for frame in frame_reports)
    reliable = (used_frames >= config.minimum_frames and len(moments) >= config.minimum_tiles
                and len(positions) >= config.minimum_distinct_tiles)
    correction = None
    if moments:
        moments = np.asarray(moments)
        deviations = np.sqrt(np.maximum(np.diagonal(moments, axis1=1, axis2=2), 0))
        denominator = deviations[:, :, None] * deviations[:, None, :]
        correlations = np.full_like(moments, np.nan)
        np.divide(moments, denominator, out=correlations, where=denominator > 1e-12)
        sigma = np.sqrt(np.median(deviations ** 2, axis=0))
        correlation = np.zeros((3, 3))
        for first in range(3):
            for second in range(3):
                values = correlations[:, first, second]
                values = values[np.isfinite(values)]
                correlation[first, second] = np.median(values) if len(values) else 0.
        np.fill_diagonal(correlation, (sigma > 0).astype(float))
        covariance = correlation * np.outer(sigma, sigma)
        covariance = (covariance + covariance.T) / 2
        values, vectors = np.linalg.eigh(covariance)
        psd = (vectors * np.maximum(values, 0)) @ vectors.T
        correction = float(np.linalg.norm(psd - covariance))
        covariance = psd
        sigma = np.sqrt(np.maximum(np.diag(covariance), 0))
        pooled = float(np.sqrt(np.trace(covariance) / 3))
        status = ('measured_zero_centered_variance' if pooled <= 1e-8 else
                  'conditional_background_null_calibration') if reliable else 'insufficient_calibration_coverage'
    else:
        covariance, sigma, pooled = np.full((3, 3), np.nan), np.full(3, np.nan), float('nan')
        status = 'no_background_null_candidates'
    spatial_report = {axis: [dict(lag_pixels=int(lag), bgr_correlation=_median_finite(spatial[(axis, lag)]),
                                      tile_pairs=len(spatial[(axis, lag)])) for lag in sorted(config.lags)]
                      for axis in ('x', 'y')}
    temporal_report = {str(gap): dict(source_id_gap=int(gap), tile_pairs=len(rows),
                                    bgr_correlation=_median_finite(rows)) for gap, rows in sorted(temporal.items())}
    diagnostics = dict(config=asdict(config), source_ids=[row['source_id'] for row in frame_reports],
        frames=frame_reports, contributing_frames=used_frames, selected_tile_observations=len(moments),
        distinct_tile_positions=len(positions), psd_projection_frobenius=correction,
        selected_tile_mean_bgr_median=np.median(tile_means, axis=0).tolist() if tile_means else None,
        selected_tile_mean_bgr_abs_p90=np.percentile(np.abs(tile_means), 90, axis=0).tolist() if tile_means else None,
        selection='complete unoccluded tiles with fixed low coarse I-B residual; no fine-variance ranking',
        estimator='median per-tile channel variances and channel correlations, assembled covariance then PSD projection',
        statistical_confidence_interval=None, independent_sample_count=None,
        source_images_retained=0, temporal_measurement='same screen tile, grouped by actual source-ID gap',
        limitations=['More than half the selected tiles must be background-null or have equivalent nuisance statistics.',
                     'Supplied clean below-layer and unoccluded visibility must be correct.',
                     'Fine authored texture can remain indistinguishable from noise and contaminate calibration.',
                     'Coarse-residual selection can bias strongly colored or low-frequency grain downward.',
                     'Tile-mean subtraction attenuates correlation wider than the tile and slightly lowers variance.',
                     'Zero centered variance does not mean zero I-B residual; tile means retain context bias separately.',
                     'Noise statistics may vary across the image; selected background tiles need not describe every material.',
                     'Tile, channel and frame correlations are not independent sample counts.',
                     'No grain sample, clean foreground, alpha, or material support is recovered here.'])
    return NoiseCalibration(_readonly(covariance), _readonly(sigma), pooled, bool(reliable), status,
                            spatial_report, temporal_report, diagnostics)
