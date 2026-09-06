"""Conditional nuisance prediction from certified outside-canvas source pixels.

This supplied-context control never reads fitted alpha or target artwork. Full
time-by-BGR covariance is learned on complete background-null trajectories.
Spatially disjoint control blocks validate each missing-observation pattern.
Predictions are a stationarity/model assumption, not extracted true grain.
"""
from dataclasses import asdict, dataclass
import hashlib

import numpy as np

from .integer_drawing import _translation
from .inverse_drawing import CompositeObservation, _readonly
from .occupancy_graph import _fingerprint


@dataclass(frozen=True)
class ScreenGrainConfig:
    minimum_training_paths: int = 256
    maximum_training_paths: int = 16384
    minimum_validation_paths: int = 128
    maximum_validation_paths: int = 2048
    spatial_block_size: int = 32
    block_guard: int = 3
    minimum_other_views: int = 3
    ridge_sigma: float = .01
    minimum_validation_gain: float = .05
    maximum_sources: int = 63
    maximum_residual_bytes: int = 2_000_000_000

    def __post_init__(self):
        for key in ('minimum_training_paths', 'maximum_training_paths',
                    'minimum_validation_paths', 'maximum_validation_paths',
                    'spatial_block_size', 'minimum_other_views', 'maximum_sources',
                    'maximum_residual_bytes'):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError('positive integer calibration and resource limits required')
        if (not isinstance(self.block_guard, int) or self.block_guard < 0
                or 2*self.block_guard >= self.spatial_block_size
                or self.maximum_sources > 63
                or self.maximum_training_paths < self.minimum_training_paths
                or self.maximum_validation_paths < self.minimum_validation_paths
                or not np.isfinite(self.ridge_sigma) or self.ridge_sigma <= 0
                or not np.isfinite(self.minimum_validation_gain)
                or not 0 <= self.minimum_validation_gain < 1):
            raise ValueError('invalid covariance, validation or block settings')


@dataclass(frozen=True)
class ConditionedObservation:
    original: CompositeObservation
    mean: np.ndarray
    noise_energy: np.ndarray
    precision: np.ndarray


def _sample(mask, maximum):
    indices = np.flatnonzero(mask)
    if len(indices) > maximum:
        indices = indices[np.linspace(0, len(indices)-1, maximum, dtype=np.int64)]
    return indices


def conditional_operator(covariance, observed, query, ridge_sigma):
    """Linear conditional mean and exact error covariance with ridge included."""
    covariance = np.asarray(covariance, np.float64)
    observed, query = np.asarray(observed, np.int64), np.asarray(query, np.int64)
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or not np.isfinite(covariance).all() or not np.isfinite(ridge_sigma) or ridge_sigma <= 0
            or len(set(observed)) != len(observed) or len(set(query)) != len(query)
            or set(observed) & set(query) or min([*observed, *query], default=0) < 0
            or max([*observed, *query], default=-1) >= len(covariance)):
        raise ValueError('finite covariance and distinct disjoint coordinate sets required')
    oo, qo, qq = covariance[np.ix_(observed, observed)], covariance[np.ix_(query, observed)], covariance[np.ix_(query, query)]
    operator = np.linalg.solve(oo+ridge_sigma**2*np.eye(len(observed)), qo.T).T
    residual = qq-operator@qo.T-qo@operator.T+operator@oo@operator.T
    return operator, (residual+residual.T)/2


class ScreenGrainModel:
    def __init__(self, source_ids, fingerprints, residuals, known_bits, query_masks,
                 precision, config, original_noise_energy):
        self.source_ids = tuple(source_ids)
        self._index = {value: index for index, value in enumerate(source_ids)}
        self.fingerprints = fingerprints
        self.precision = _readonly(precision)
        self.config = config
        self.shape = known_bits.shape
        count = len(source_ids)
        complete = known_bits == np.uint64((1 << count)-1)
        yy, xx = np.indices(self.shape)
        block = config.spatial_block_size
        interior = ((xx % block >= config.block_guard) & (xx % block < block-config.block_guard)
                    & (yy % block >= config.block_guard) & (yy % block < block-config.block_guard))
        parity = ((xx//block+yy//block) % 2) == 0
        train = _sample(complete & interior & parity, config.maximum_training_paths)
        validation = _sample(complete & interior & ~parity, config.maximum_validation_paths)
        if len(train) < config.minimum_training_paths or len(validation) < config.minimum_validation_paths:
            raise ValueError('insufficient spatially disjoint complete null trajectories')
        flattened = residuals.reshape(count, -1, 3)
        training = flattened[:, train].transpose(0, 2, 1).reshape(3*count, -1).astype(np.float64)
        checked = flattened[:, validation].transpose(0, 2, 1).reshape(3*count, -1).astype(np.float64)
        center = training.mean(axis=1)
        centered = training-center[:, None]
        covariance = centered@centered.T/training.shape[1]
        self.mean = _readonly(center)
        self.covariance = _readonly(covariance)
        patterns, pattern_ids = np.unique(known_bits, return_inverse=True)
        pattern_ids = pattern_ids.reshape(self.shape)
        self.pattern_ids = _readonly(pattern_ids.astype(np.uint16 if len(patterns) < 65536 else np.uint32))
        self.predictions = np.zeros_like(residuals)
        self.energy_by_pattern = np.empty((len(patterns), count), np.float64)
        self.available_by_pattern = np.zeros((len(patterns), count), bool)
        raw_energy = np.einsum('tnc,cd,tnd->t', checked.reshape(count, 3, -1).transpose(0, 2, 1),
                               precision, checked.reshape(count, 3, -1).transpose(0, 2, 1))/checked.shape[1]
        self.energy_by_pattern[:] = np.maximum(raw_energy, original_noise_energy)
        reports = []
        for pattern_id, bits in enumerate(patterns):
            observed_times = np.array([t for t in range(count) if int(bits) & (1 << t)], dtype=np.int64)
            missing_times = np.array([t for t in range(count) if not int(bits) & (1 << t)], dtype=np.int64)
            locations = np.flatnonzero(pattern_ids.ravel() == pattern_id)
            row = dict(pattern_id=pattern_id, known_source_ids=[source_ids[t] for t in observed_times],
                       screen_pixels=len(locations), query_evaluation=[])
            if len(observed_times) < config.minimum_other_views or not len(missing_times):
                row['status'] = 'no_missing_queries' if not len(missing_times) else 'insufficient_other_null_views'
                reports.append(row)
                continue
            observed = (3*observed_times[:, None]+np.arange(3)).ravel()
            query = (3*missing_times[:, None]+np.arange(3)).ravel()
            operator, residual_covariance = conditional_operator(covariance, observed, query, config.ridge_sigma)
            validation_prediction = center[query, None]+operator@(checked[observed]-center[observed, None])
            errors = (checked[query]-validation_prediction).reshape(len(missing_times), 3, -1).transpose(0, 2, 1)
            error_energy = np.einsum('tnc,cd,tnd->t', errors, precision, errors)/checked.shape[1]
            values = flattened[observed_times[:, None], locations[None, :]].transpose(0, 2, 1).reshape(len(observed), -1).astype(float)
            predicted = (center[query, None]+operator@(values-center[observed, None])).reshape(len(missing_times), 3, -1).transpose(0, 2, 1)
            for offset, t in enumerate(missing_times):
                block_covariance = residual_covariance[3*offset:3*offset+3, 3*offset:3*offset+3]
                theoretical = max(0., float(np.trace(precision@block_covariance)))
                accepted = bool(raw_energy[t] > 0 and error_energy[offset] <= (1-config.minimum_validation_gain)*raw_energy[t])
                at = locations[query_masks[t].ravel()[locations]]
                if accepted:
                    self.predictions[t].reshape(-1, 3)[at] = predicted[offset][query_masks[t].ravel()[locations]]
                    self.energy_by_pattern[pattern_id, t] = max(theoretical, float(error_energy[offset]))
                    self.available_by_pattern[pattern_id, t] = True
                row['query_evaluation'].append(dict(source_id=source_ids[t], applied=accepted,
                    query_pixels=len(at), raw_validation_energy=float(raw_energy[t]),
                    residual_validation_energy=float(error_energy[offset]),
                    modeled_residual_energy=theoretical))
            row['status'] = 'cross_validated_conditional_model'
            reports.append(row)
        self.predictions = _readonly(self.predictions)
        self.energy_by_pattern = _readonly(self.energy_by_pattern)
        self.available_by_pattern = _readonly(self.available_by_pattern)
        self.report = dict(config=asdict(config), sources=fingerprints,
            source_ids=list(source_ids), full_time_channel_covariance=True,
            covariance_shape=list(covariance.shape), training_paths=len(train), validation_paths=len(validation),
            training_indices_sha256=hashlib.sha256(train.tobytes()).hexdigest(),
            validation_indices_sha256=hashlib.sha256(validation.tobytes()).hexdigest(),
            train_validation_disjoint=not bool(np.intersect1d(train, validation).size),
            validation_unit='complete pixel trajectories in guarded alternating spatial blocks',
            original_noise_energy=original_noise_energy, patterns=reports,
            predicted_queries=int(sum(q['query_pixels'] for r in reports for q in r['query_evaluation'] if q['applied'])),
            original_pixels_changed=False, fitted_opacity_used=False, query_residual_used_as_donor=False,
            limitations=['Known-null support requires supplied finite canvas, exact geometry and visibility.',
                'Full null covariance is transported to covered pixels as a stationarity assumption.',
                'Block counts are observed trajectories, not effective independent samples.',
                'The conditional mean is not the realized innovation grain.',
                'Unseen or cross-validation-rejected nuisance predictions stay zero.',
                'Residual energies are marginal second moments, not a time-whitened likelihood.',
                'Corrected fitting samples may leave 0..255 and must not be clipped.'])

    def predict(self, observation):
        if (not isinstance(observation, CompositeObservation) or observation.source_id not in self._index
                or _fingerprint(observation) != self.fingerprints[self._index[observation.source_id]]['sha256']):
            raise ValueError('prediction requires the exact original source observation')
        t = self._index[observation.source_id]
        return ConditionedObservation(observation, self.predictions[t],
            _readonly(self.energy_by_pattern[self.pattern_ids, t]), self.precision)


def fit_screen_grain(observation_factory, local_shape, *, precision, original_noise_energy,
                     outside_known=False, config=None):
    """Learn nuisance only where geometry certifies that the drawing is absent."""
    config = ScreenGrainConfig() if config is None else config
    precision = np.asarray(precision, float)
    if (not callable(observation_factory) or not outside_known or not isinstance(config, ScreenGrainConfig)
            or len(local_shape) != 2 or any(not isinstance(v, (int, np.integer)) or v <= 0 for v in local_shape)
            or precision.shape != (3, 3) or not np.isfinite(precision).all()
            or not np.allclose(precision, precision.T) or np.linalg.eigvalsh(precision).min() <= 0
            or not np.isfinite(original_noise_energy) or original_noise_energy < 0):
        raise ValueError('explicit outside-known canvas and finite positive original precision required')
    residuals, known_masks, query_masks, ids, records = [], [], [], [], []
    for obs in observation_factory():
        if (not isinstance(obs, CompositeObservation) or len(ids) >= config.maximum_sources
                or (ids and obs.source_id <= ids[-1])
                or (residuals and obs.image.shape != residuals[0].shape)):
            raise ValueError('bounded chronological original observations of one screen shape required')
        shape = obs.image.shape[:2]
        if (len(ids)+1)*obs.image.nbytes > config.maximum_residual_bytes:
            raise ValueError('original residual stack exceeds configured byte budget')
        dx, dy = _translation(obs.local_to_screen)
        covered = np.zeros(shape, bool)
        x0, x1, y0, y1 = max(0, dx), min(shape[1], dx+local_shape[1]), max(0, dy), min(shape[0], dy+local_shape[0])
        if x0 < x1 and y0 < y1:
            covered[y0:y1, x0:x1] = True
        known_masks.append(obs.unoccluded & ~covered)
        query_masks.append(obs.unoccluded & covered)
        residuals.append(obs.image-obs.background)
        ids.append(int(obs.source_id))
        records.append(dict(source_id=int(obs.source_id), sha256=_fingerprint(obs)))
    if not ids:
        raise ValueError('source observations required')
    known_bits = np.zeros(residuals[0].shape[:2], np.uint64)
    for t, known in enumerate(known_masks):
        known_bits |= known.astype(np.uint64) << t
    return ScreenGrainModel(ids, records, np.stack(residuals), known_bits, query_masks,
                            precision, config, float(original_noise_energy))
