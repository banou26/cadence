"""A conditional training-residual window-scatter prior, not noise debiasing.

Calibration-selected background-null tiles provide actual residual windows. The
centered scatter retains measured spatial and channel dependence; window pixels
are not assumed independent. Authored texture or incorrect supplied backgrounds
can contaminate these residuals. This estimate neither identifies such errors nor
recovers clean foreground, alpha, grain samples, or an unbiased color guide.
"""
from dataclasses import dataclass

import numpy as np

from .inverse_drawing import CompositeObservation, _readonly
from .noise_calibration import NoiseCalibration, NoiseCalibrationConfig


@dataclass(frozen=True)
class _TileScatter:
    source_id: int
    y: int
    x: int
    size: int
    window_count: int
    scatter: np.ndarray

    def summary(self):
        return dict(source_id=self.source_id, y=self.y, x=self.x, size=self.size,
                    window_count=self.window_count, scatter=self.scatter.tolist())


@dataclass(frozen=True)
class LocalNoiseScatter:
    """Immutable robust centered-window scatter in normalized BGR units.

    ``scatter`` estimates the per-window *sum* E.T @ H @ E, not per-pixel
    covariance. Counts describe overlapping windows and dependent tile/frame
    observations, never effective independent samples or confidence intervals.
    """

    scatter: np.ndarray
    radius: int
    window_pixels: int
    selected_tile_observations: int
    window_count: int
    source_ids: tuple
    distinct_tile_positions: int
    contributing_frames: int
    psd_projection_frobenius: float
    minimum_eigenvalue_before_projection: float
    calibration_status: str
    tiles: tuple
    aggregation: str = 'componentwise'

    def summary(self):
        return dict(scatter=self.scatter.tolist(),
            units='normalized 0..1 BGR squared; centered scatter summed within each window',
            radius=self.radius, window_pixels=self.window_pixels,
            selected_tile_observations=self.selected_tile_observations,
            window_count=self.window_count, source_ids=list(self.source_ids),
            distinct_tile_positions=self.distinct_tile_positions,
            contributing_frames=self.contributing_frames,
            psd_projection_frobenius=self.psd_projection_frobenius,
            minimum_eigenvalue_before_projection=self.minimum_eigenvalue_before_projection,
            calibration_status=self.calibration_status,
            tiles=[tile.summary() for tile in self.tiles],
            aggregation=self.aggregation,
            estimator=('mean centered-window scatter per selected tile; '
                + ('componentwise tile median' if self.aggregation == 'componentwise' else
                   'median diagonal scatter and median defined channel correlations')
                + '; PSD projection'),
            selection='replay of reliable training NoiseCalibration selected complete background-null tiles',
            independent_sample_count=None, statistical_confidence_interval=None,
            source_images_retained=0,
            limitations=[
                'This is an extra robust input prior, not a debiasing or clean-signal guarantee.',
                'Supplied clean background and unoccluded support must be correct.',
                'Calibration background-null and representative-noise assumptions remain conditional.',
                'Authored texture or context error within selected tiles can contaminate this estimate.',
                'Windows overlap; tile, pixel, channel and frame counts are not independent samples.',
                'Window centering removes constant residual bias and attenuates long-range variation.',
                'No source masks, target artwork, fitted alpha, heldout pixels or fixture noise parameters are used.'])


def _integer(value, name, *, minimum=0):
    if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
            or value < minimum):
        raise ValueError(f'{name} must be an integer at least {minimum}')
    return int(value)


def _selected_frames(calibration):
    if not isinstance(calibration, NoiseCalibration) or not calibration.reliable:
        raise ValueError('reliable training NoiseCalibration is required')
    if (np.asarray(calibration.bgr_covariance).shape != (3, 3)
            or not np.isfinite(calibration.bgr_covariance).all()
            or not np.isfinite(calibration.pooled_sigma)):
        raise ValueError('calibration must contain finite measured noise statistics')
    try:
        diagnostics = calibration.diagnostics
        config = NoiseCalibrationConfig(**diagnostics['config'])
        source_ids = tuple(_integer(value, 'calibration source ID') for value in diagnostics['source_ids'])
        frames = diagnostics['frames']
        if (not source_ids or len(source_ids) != len(frames)
                or any(a >= b for a, b in zip(source_ids, source_ids[1:]))):
            raise ValueError('calibration source IDs must be distinct and chronological')
        selected, positions, contributing = [], set(), 0
        for source_id, frame in zip(source_ids, frames):
            if _integer(frame['source_id'], 'frame source ID') != source_id:
                raise ValueError('calibration frame/source IDs disagree')
            tiles, seen = [], set()
            for tile in frame['tiles']:
                y, x = _integer(tile['y'], 'tile y'), _integer(tile['x'], 'tile x')
                size = _integer(tile['size'], 'tile size', minimum=1)
                if size != config.tile_size or (y, x) in seen:
                    raise ValueError('duplicate or inconsistent calibration tile')
                seen.add((y, x))
                positions.add((y, x))
                tiles.append((y, x, size))
            if _integer(frame['selected_tiles'], 'selected tile count') != len(tiles):
                raise ValueError('calibration selected tile count disagrees')
            selected.append(tuple(tiles))
            contributing += bool(tiles)
        count = sum(map(len, selected))
        if (_integer(diagnostics['selected_tile_observations'], 'tile observation count') != count
                or contributing < config.minimum_frames or count < config.minimum_tiles
                or len(positions) < config.minimum_distinct_tiles):
            raise ValueError('insufficient or inconsistent calibration tile coverage')
    except (KeyError, TypeError) as error:
        raise ValueError('complete calibration source/tile provenance is required') from error
    return source_ids, tuple(selected), len(positions), contributing


def _mean_window_scatter(tile, radius):
    width = 2 * radius + 1
    windows = np.lib.stride_tricks.sliding_window_view(tile, (width, width), axis=(0, 1))
    windows = np.moveaxis(windows, 2, -1).reshape(-1, width * width, 3)
    centered = windows - windows.mean(axis=1, keepdims=True)
    values = centered.reshape(-1, 3)
    return values.T @ values / len(windows), len(windows)


def _aggregate_scatter(matrices, aggregation):
    if aggregation == 'componentwise':
        return np.median(matrices, axis=0)
    diagonal = np.diagonal(matrices, axis1=1, axis2=2)
    deviation = np.sqrt(np.maximum(diagonal, 0))
    denominator = deviation[:, :, None] * deviation[:, None, :]
    correlations = np.full_like(matrices, np.nan)
    np.divide(matrices, denominator, out=correlations, where=denominator > 0)
    correlations = np.clip(correlations, -1, 1)
    median_diagonal = np.median(diagonal, axis=0)
    correlation = np.zeros((3, 3))
    for first in range(3):
        for second in range(3):
            values = correlations[:, first, second]
            values = values[np.isfinite(values)]
            correlation[first, second] = np.median(values) if len(values) else 0.
    np.fill_diagonal(correlation, (median_diagonal > 0).astype(float))
    return correlation * np.sqrt(median_diagonal[:, None] * median_diagonal[None, :])


def estimate_local_noise_scatter(observations, *, calibration, radius=1, aggregation='componentwise'):
    """Replay exactly the calibration training stream and selected residual tiles.

    For each complete tile, average E_window.T @ H @ E_window over fully
    contained windows, where E=(I-B)/255 and H=I-11.T/n. No temporal or spatial
    independence assumption replaces this measured scatter. The default takes
    the componentwise median of per-tile means. ``aggregation='correlation'``
    separately medians diagonal scatter and defined normalized correlations;
    zero-variance channels do not vote for zero correlation. Both aggregations
    are symmetrized and explicitly projected to PSD. Neither reselects tiles or
    assumes shared channels: independent-color residuals remain a valid input.

    Source IDs, selected tile bounds and complete unoccluded support must match
    the calibration provenance. Selection is not rerun, so pixels outside those
    tiles cannot change the estimate. Missing/extra/duplicate input observations
    are errors, including calibration frames with no selected tiles.
    """
    radius = _integer(radius, 'radius', minimum=1)
    if not isinstance(aggregation, str) or aggregation not in ('componentwise', 'correlation'):
        raise ValueError('aggregation must be componentwise or correlation')
    source_ids, selected, distinct, contributing = _selected_frames(calibration)
    width = 2 * radius + 1
    if any(size < width for tiles in selected for _, _, size in tiles):
        raise ValueError('radius window must fit within every selected tile')
    records = []
    consumed = 0
    for observation in observations:
        if not isinstance(observation, CompositeObservation):
            raise ValueError('training observations must be CompositeObservation instances')
        if consumed >= len(source_ids) or int(observation.source_id) != source_ids[consumed]:
            raise ValueError('training source IDs must exactly match chronological calibration IDs')
        h, w = observation.image.shape[:2]
        for y, x, size in selected[consumed]:
            if y + size > h or x + size > w:
                raise ValueError('selected calibration tile is outside the source viewport')
            if not observation.unoccluded[y:y + size, x:x + size].all():
                raise ValueError('selected calibration tile is no longer fully unoccluded')
            image = observation.image[y:y + size, x:x + size].astype(np.float64)
            background = observation.background[y:y + size, x:x + size].astype(np.float64)
            scatter, count = _mean_window_scatter((image - background) / 255., radius)
            records.append(_TileScatter(int(observation.source_id), y, x, size, count, _readonly(scatter)))
        consumed += 1
    if consumed != len(source_ids):
        raise ValueError('training stream is missing calibration source IDs')
    median = _aggregate_scatter(np.asarray([record.scatter for record in records]), aggregation)
    median = (median + median.T) / 2
    values, vectors = np.linalg.eigh(median)
    projected = (vectors * np.maximum(values, 0)) @ vectors.T
    projected = (projected + projected.T) / 2
    return LocalNoiseScatter(_readonly(projected), radius, width * width, len(records),
        sum(record.window_count for record in records), source_ids, distinct, contributing,
        float(np.linalg.norm(projected - median)), float(values.min()), calibration.status, tuple(records),
        aggregation=aggregation)
