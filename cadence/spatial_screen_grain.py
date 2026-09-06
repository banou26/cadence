"""Five-point source-only nuisance control, not artwork smoothing.

The temporal-only comparison is fitted on the SAME null patches as the spatial
candidate. It is used only for validation. Rejected spatial queries must retain
the separately frozen temporal packet through ``merge_spatial_prediction``.
"""
from dataclasses import asdict, dataclass
import hashlib

import numpy as np

from .integer_drawing import _translation
from .inverse_drawing import CompositeObservation, _readonly
from .occupancy_graph import _fingerprint
from .screen_grain_conditioning import ConditionedObservation, conditional_operator


STENCIL_XY = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class SpatialGrainConfig:
    minimum_training_paths: int = 256
    maximum_training_paths: int = 8192
    minimum_validation_paths: int = 128
    maximum_validation_paths: int = 2048
    spatial_block_size: int = 32
    block_guard: int = 3
    minimum_temporal_donors: int = 3
    minimum_spatial_donors: int = 3
    ridge_sigma: float = .01
    minimum_validation_gain: float = .05
    maximum_sources: int = 63
    maximum_patterns: int = 4096
    maximum_coordinate_dimension: int = 1024
    maximum_residual_bytes: int = 2_000_000_000

    def __post_init__(self):
        for key in ('minimum_training_paths', 'maximum_training_paths', 'minimum_validation_paths',
                    'maximum_validation_paths', 'spatial_block_size', 'block_guard',
                    'minimum_temporal_donors', 'minimum_spatial_donors', 'maximum_sources',
                    'maximum_patterns', 'maximum_coordinate_dimension', 'maximum_residual_bytes'):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError('positive integer calibration/resource limits and guard at least stencil radius required')
            object.__setattr__(self, key, int(value))
        for key in ('ridge_sigma', 'minimum_validation_gain'):
            value = getattr(self, key)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not np.isfinite(value)):
                raise ValueError('finite ridge and validation scales required')
            object.__setattr__(self, key, float(value))
        if (2*self.block_guard >= self.spatial_block_size or self.maximum_sources > 63
                or self.maximum_training_paths < self.minimum_training_paths
                or self.maximum_validation_paths < self.minimum_validation_paths
                or self.ridge_sigma <= 0 or not 0 < self.minimum_validation_gain < 1):
            raise ValueError('invalid stencil guard, covariance or validation settings')


@dataclass(frozen=True)
class SpatialGrainPrediction:
    original: CompositeObservation
    mean: np.ndarray
    noise_energy: np.ndarray
    precision: np.ndarray
    spatial_accepted: np.ndarray


def _sample(mask, maximum):
    indices = np.flatnonzero(mask)
    if len(indices) > maximum:
        indices = indices[np.linspace(0, len(indices)-1, maximum, dtype=np.int64)]
    return indices


def _neighbor(array, dx, dy):
    result = np.zeros_like(array)
    h, w = array.shape
    x0, x1, y0, y1 = max(0, -dx), min(w, w-dx), max(0, -dy), min(h, h-dy)
    result[y0:y1, x0:x1] = array[y0+dy:y1+dy, x0+dx:x1+dx]
    return result


class SpatialScreenGrainModel:
    def __init__(self, ids, fingerprints, residuals, known_bits, query_masks, precision,
                 original_noise_energy, config):
        self.source_ids = tuple(ids)
        self._index = {value: i for i, value in enumerate(ids)}
        self.fingerprints = fingerprints
        self.precision = _readonly(precision)
        self.shape = known_bits.shape
        count, width = len(ids), known_bits.shape[1]
        dimension = len(STENCIL_XY)*count*3
        if dimension > config.maximum_coordinate_dimension:
            raise ValueError('joint stencil/time/channel covariance exceeds coordinate limit')
        signature = np.stack([_neighbor(known_bits, dx, dy) for dx, dy in STENCIL_XY], axis=-1)
        complete = np.all(signature == np.uint64((1 << count)-1), axis=-1)
        yy, xx = np.indices(known_bits.shape)
        block = config.spatial_block_size
        interior = ((xx % block >= config.block_guard) & (xx % block < block-config.block_guard)
                    & (yy % block >= config.block_guard) & (yy % block < block-config.block_guard))
        parity = ((xx//block+yy//block) % 2) == 0
        train = _sample(complete & interior & parity, config.maximum_training_paths)
        validation = _sample(complete & interior & ~parity, config.maximum_validation_paths)
        if len(train) < config.minimum_training_paths or len(validation) < config.minimum_validation_paths:
            raise ValueError('insufficient guarded disjoint complete null stencil trajectories')
        flat = residuals.reshape(count, -1, 3)

        def patches(indices):
            return np.concatenate([flat[:, indices+dy*width+dx].transpose(0, 2, 1).reshape(3*count, -1)
                for dx, dy in STENCIL_XY], axis=0).astype(np.float64)

        training, checked = patches(train), patches(validation)
        center = training.mean(axis=1)
        centered = training-center[:, None]
        covariance = centered@centered.T/training.shape[1]
        self.mean, self.covariance = _readonly(center), _readonly(covariance)
        patterns, pattern_ids = np.unique(signature.reshape(-1, len(STENCIL_XY)), axis=0, return_inverse=True)
        if len(patterns) > config.maximum_patterns:
            raise ValueError('observed null-donor patterns exceed configured limit')
        pattern_ids = pattern_ids.reshape(known_bits.shape)
        self.pattern_ids = _readonly(pattern_ids.astype(np.uint16 if len(patterns) < 65536 else np.uint32))
        predictions = np.zeros_like(residuals)
        accepted_pixels = np.zeros(residuals.shape[:3], bool)
        energy_by_pattern = np.full((len(patterns), count), original_noise_energy, float)
        raw = checked[:3*count].reshape(count, 3, -1).transpose(0, 2, 1)
        raw_energy = np.einsum('tnc,cd,tnd->t', raw, precision, raw)/checked.shape[1]
        reports = []
        for pattern_id, bits_by_offset in enumerate(patterns):
            known = [[t for t in range(count) if int(bits) & (1 << t)] for bits in bits_by_offset]
            donor_pixels = [(offset, t) for offset, times in enumerate(known) for t in times]
            donor_coordinates = np.array([(offset*count+t)*3+c for offset, t in donor_pixels for c in range(3)], int)
            temporal_coordinates = np.array([3*t+c for t in known[0] for c in range(3)], int)
            locations = np.flatnonzero(pattern_ids.ravel() == pattern_id)
            queries = [t for t in range(count) if t not in known[0] and query_masks[t].ravel()[locations].any()]
            row = dict(pattern_id=int(pattern_id), known_source_ids_by_offset=[[ids[t] for t in times] for times in known],
                screen_pixels=int(len(locations)), queries=[])
            if not queries or len(donor_pixels) < config.minimum_spatial_donors:
                row['status'] = 'no_covered_queries' if not queries else 'insufficient_certified_null_donors'
                reports.append(row)
                continue
            query_coordinates = np.array([3*t+c for t in queries for c in range(3)], int)
            if set(query_coordinates) & set(donor_coordinates):
                raise RuntimeError('query entered its own spatial donor set')
            full, residual_covariance = conditional_operator(covariance, donor_coordinates, query_coordinates, config.ridge_sigma)
            spatial_prediction = center[query_coordinates, None]+full@(checked[donor_coordinates]-center[donor_coordinates, None])
            errors = (checked[query_coordinates]-spatial_prediction).reshape(len(queries), 3, -1).transpose(0, 2, 1)
            spatial_energy = np.einsum('tnc,cd,tnd->t', errors, precision, errors)/checked.shape[1]
            temporal_energy = raw_energy[queries].copy()
            if len(known[0]) >= config.minimum_temporal_donors:
                temporal, _ = conditional_operator(covariance, temporal_coordinates, query_coordinates, config.ridge_sigma)
                temporal_prediction = center[query_coordinates, None]+temporal@(
                    checked[temporal_coordinates]-center[temporal_coordinates, None])
                error = (checked[query_coordinates]-temporal_prediction).reshape(len(queries), 3, -1).transpose(0, 2, 1)
                temporal_energy = np.einsum('tnc,cd,tnd->t', error, precision, error)/checked.shape[1]
            values = []
            for offset, t in donor_pixels:
                dx, dy = STENCIL_XY[offset]
                values.append(flat[t, locations+dy*width+dx].T)
            values = np.concatenate(values, axis=0).astype(float)
            predicted = (center[query_coordinates, None]+full@(values-center[donor_coordinates, None])).reshape(
                len(queries), 3, -1).transpose(0, 2, 1)
            for j, t in enumerate(queries):
                reference_energy = min(raw_energy[t], temporal_energy[j])
                arithmetic_floor = 128*np.finfo(float).eps*max(1., float(raw_energy[t]))
                accepted = bool(reference_energy > arithmetic_floor
                    and spatial_energy[j] <= (1-config.minimum_validation_gain)*reference_energy)
                covariance_block = residual_covariance[3*j:3*j+3, 3*j:3*j+3]
                theoretical = max(0., float(np.trace(precision@covariance_block)))
                at = query_masks[t].ravel()[locations]
                indices = locations[at]
                if accepted:
                    predictions[t].reshape(-1, 3)[indices] = predicted[j][at]
                    accepted_pixels[t].ravel()[indices] = True
                    energy_by_pattern[pattern_id, t] = max(theoretical, float(spatial_energy[j]))
                row['queries'].append(dict(source_id=ids[t], spatial_accepted=accepted, query_pixels=int(len(indices)),
                    certified_donor_pixels=len(donor_pixels), temporal_donor_pixels=len(known[0]),
                    raw_validation_energy=float(raw_energy[t]), temporal_validation_energy=float(temporal_energy[j]),
                    spatial_validation_energy=float(spatial_energy[j]), comparison_energy=float(reference_energy),
                    modeled_spatial_residual_energy=theoretical, arithmetic_zero_floor=arithmetic_floor))
            row['status'] = 'spatial_increment_compared_on_disjoint_null_patches'
            reports.append(row)
        self.predictions = _readonly(predictions)
        self.spatial_accepted = _readonly(accepted_pixels)
        self.energy_by_pattern = _readonly(energy_by_pattern)
        self.report = dict(config=asdict(config), sources=fingerprints, source_ids=list(ids), stencil_xy=list(STENCIL_XY),
            coordinate_order='stencil offset, chronological source, BGR', covariance_shape=list(covariance.shape),
            full_spatial_time_channel_covariance=True, training_paths=len(train), validation_paths=len(validation),
            training_indices_sha256=hashlib.sha256(train.tobytes()).hexdigest(),
            validation_indices_sha256=hashlib.sha256(validation.tobytes()).hexdigest(),
            train_validation_disjoint=True, stencil_guard_at_least_radius=True,
            validation_unit='complete null stencils in guarded alternating spatial blocks', patterns=reports,
            spatial_accepted_pixels=int(accepted_pixels.sum()), original_noise_energy=original_noise_energy,
            rejected_prediction_semantics='zero mean and placeholder energy; merge preserves the separately frozen temporal packet exactly',
            temporal_comparison_is_frozen_v11=False, original_pixels_changed=False,
            fitted_opacity_used=False, inside_canvas_residuals_stored=False, own_query_used_as_donor=False,
            limitations=['Known-null donors require supplied finite canvas, exact integer placement and unoccluded support.',
                'Full joint covariance is transported from null stencils to covered queries as a stationarity assumption.',
                'The matched temporal comparison is not a replacement for any frozen earlier temporal model.',
                'No current-frame innovation can be identified from other times when it is independent and the current stencil is covered.',
                'Heldout calibration energy is not a probability bound or an independent-sample guarantee.',
                'Covered-region-only distribution changes are invisible to the null validation controls.',
                'This predicts nuisance only; it does not smooth artwork or establish alpha/color recovery quality.'])

    def predict(self, observation):
        if (not isinstance(observation, CompositeObservation) or observation.source_id not in self._index
                or _fingerprint(observation) != self.fingerprints[self._index[observation.source_id]]['sha256']):
            raise ValueError('prediction requires the exact original source observation')
        t = self._index[observation.source_id]
        return SpatialGrainPrediction(observation, self.predictions[t],
            _readonly(self.energy_by_pattern[self.pattern_ids, t]), self.precision, self.spatial_accepted[t])


def fit_spatial_screen_grain(observation_factory, local_shape, *, precision, original_noise_energy,
                            outside_known=False, config=None):
    config = SpatialGrainConfig() if config is None else config
    w = np.asarray(precision, float)
    if (not callable(observation_factory) or not outside_known or not isinstance(config, SpatialGrainConfig)
            or len(local_shape) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v <= 0 for v in local_shape)
            or w.shape != (3, 3) or not np.isfinite(w).all() or not np.allclose(w, w.T, rtol=0, atol=1e-12)
            or np.linalg.eigvalsh(w).min() <= 0 or not np.isfinite(original_noise_energy) or original_noise_energy < 0):
        raise ValueError('explicit outside-known canvas and finite positive original precision required')
    residuals, known_masks, query_masks, ids, records = [], [], [], [], []
    for obs in observation_factory():
        if (not isinstance(obs, CompositeObservation) or len(ids) >= config.maximum_sources
                or (ids and obs.source_id <= ids[-1]) or (residuals and obs.image.shape != residuals[0].shape)):
            raise ValueError('bounded chronological source observations of one screen shape required')
        if (len(ids)+1)*obs.image.nbytes > config.maximum_residual_bytes:
            raise ValueError('null residual stack exceeds configured byte budget')
        covered = np.zeros(obs.image.shape[:2], bool)
        dx, dy = _translation(obs.local_to_screen)
        sh, sw = covered.shape
        x0, x1, y0, y1 = max(0, dx), min(sw, dx+local_shape[1]), max(0, dy), min(sh, dy+local_shape[0])
        if x0 < x1 and y0 < y1:
            covered[y0:y1, x0:x1] = True
        known = obs.unoccluded & ~covered
        residual = np.zeros_like(obs.image)
        residual[known] = obs.image[known]-obs.background[known]
        known_masks.append(known)
        query_masks.append(obs.unoccluded & covered)
        residuals.append(residual)
        ids.append(int(obs.source_id))
        records.append(dict(source_id=int(obs.source_id), sha256=_fingerprint(obs)))
    if len(ids) < 2:
        raise ValueError('at least two chronological source observations required')
    known_bits = np.zeros(residuals[0].shape[:2], np.uint64)
    for t, known in enumerate(known_masks):
        known_bits |= known.astype(np.uint64) << t
    return SpatialScreenGrainModel(ids, records, np.stack(residuals), known_bits, query_masks, w,
                                   float(original_noise_energy), config)


def merge_spatial_prediction(temporal, spatial):
    """Only validated spatial queries replace a separately frozen old packet."""
    if (not isinstance(temporal, ConditionedObservation) or not isinstance(spatial, SpatialGrainPrediction)
            or _fingerprint(temporal.original) != _fingerprint(spatial.original)
            or not np.array_equal(temporal.precision, spatial.precision)):
        raise ValueError('matching exact original observation and precision required for merge')
    mask = np.asarray(spatial.spatial_accepted)
    shape = temporal.original.image.shape
    if (mask.dtype != bool or mask.shape != shape[:2]
            or any(np.asarray(v).shape != shape or not np.isfinite(v).all() for v in (temporal.mean, spatial.mean))
            or any(np.asarray(v).shape != shape[:2] or not np.isfinite(v).all() or (v < 0).any()
                   for v in (temporal.noise_energy, spatial.noise_energy))):
        raise ValueError('finite compatible spatial/temporal packet arrays required')
    if not mask.any():
        return temporal
    mean, energy = np.array(temporal.mean, copy=True), np.array(temporal.noise_energy, copy=True)
    mean[mask], energy[mask] = spatial.mean[mask], spatial.noise_energy[mask]
    return ConditionedObservation(temporal.original, _readonly(mean), _readonly(energy), temporal.precision)
