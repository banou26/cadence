"""Fresh supplied-context scene fitting with the frozen v11/v12 policies.

The case argument is a source-only facade, not a fixture/truth dependency.
No previous scene arrays, fitted noise model, threshold search or renderer are
used here. The separate v14 null-control stage is deliberately not run here.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np

from cadence.conditioned_drawing import fit_conditioned_drawing
from cadence.covariance_integer_drawing import CovarianceIntegerConfig, fit_covariance_integer_drawing
from cadence.endpoint_complexity_prior import EndpointComplexityConfig, fit_endpoint_complexity_prior
from cadence.endpoint_preserving_color import constrain_color_updates
from cadence.inverse_drawing import CompositeObservation, InverseConfig, _readonly
from cadence.local_color_segment import LocalColorSegmentConfig
from cadence.noise_calibration import NoiseCalibrationConfig, calibrate_noise
from cadence.occupancy_graph import OccupancyConfig
from cadence.screen_grain_conditioning import ScreenGrainConfig, fit_screen_grain
from cadence.tiled_metric_color_segment import fit_tiled_metric_color_segment


ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')
PRODUCERS = (
    'probes/v15_scene_pipeline.py', 'eval/test_v15_scene_pipeline.py',
    'cadence/noise_calibration.py', 'cadence/grain.py', 'cadence/inverse_drawing.py',
    'cadence/inverse_observability.py', 'cadence/drawing_recovery.py', 'cadence/sampling_operator.py',
    'cadence/integer_drawing.py', 'cadence/covariance_integer_drawing.py', 'cadence/material_support.py',
    'cadence/screen_grain_conditioning.py', 'cadence/conditioned_drawing.py',
    'cadence/occupancy_graph.py', 'cadence/endpoint_complexity_prior.py',
    'cadence/foreground_cohort.py', 'cadence/foreground_cohort_clustering.py',
    'cadence/local_color_segment.py', 'cadence/metric_color_segment.py',
    'cadence/tiled_metric_color_segment.py', 'cadence/endpoint_preserving_color.py')
SETTINGS = dict(inverse=asdict(InverseConfig()), covariance=asdict(CovarianceIntegerConfig()),
    noise=asdict(NoiseCalibrationConfig()), grain=asdict(ScreenGrainConfig()),
    occupancy=asdict(OccupancyConfig()), endpoint_complexity=asdict(EndpointComplexityConfig()),
    metric_color=asdict(LocalColorSegmentConfig()), color_tile_side=58,
    endpoint_preservation_epsilon=0)


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def observation_hash(observation):
    """Use the exact existing source-archive format without fixture imports."""
    digest = hashlib.sha256()
    digest.update(json.dumps(dict(source_id=int(observation.source_id), drawing_id=observation.drawing_id,
        time=float(observation.time)), sort_keys=True).encode('ascii'))
    for name in ('image', 'background', 'unoccluded', 'local_to_screen', 'known_opaque', 'known_transparent'):
        value = getattr(observation, name)
        value = np.zeros(observation.image.shape[:2], bool) if value is None else np.ascontiguousarray(value)
        digest.update(name.encode('ascii'))
        digest.update(value.dtype.str.encode('ascii'))
        digest.update(str(value.shape).encode('ascii'))
        digest.update(value.tobytes())
    return digest.hexdigest()


class SceneStream:
    """Replay each source on demand; no full image sequence is retained."""

    def __init__(self, case):
        self.case = case
        ids, drawings = tuple(case.source_ids), tuple(case.drawing_ids)
        if (not 3 <= len(ids) <= ScreenGrainConfig().maximum_sources
                or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0 for value in ids)
                or any(a >= b for a, b in zip(ids, ids[1:])) or not drawings
                or len(set(drawings)) != len(drawings)
                or any(not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', value) for value in drawings)):
            raise ValueError('bounded chronological source IDs and unique safe drawing IDs required')
        self.source_ids, self.drawing_ids = tuple(map(int, ids)), drawings
        self.local_shape, self.screen_shape = tuple(case.local_shape), tuple(case.screen_shape)
        for shape in (self.local_shape, self.screen_shape):
            if (len(shape) != 2 or any(isinstance(v, (bool, np.bool_))
                    or not isinstance(v, (int, np.integer)) or v < 1 for v in shape)):
                raise ValueError('positive integer local and screen dimensions required')
        self.local_shape, self.screen_shape = tuple(map(int, self.local_shape)), tuple(map(int, self.screen_shape))
        if np.prod(self.local_shape) > OccupancyConfig().maximum_pixels:
            raise ValueError('canonical canvas exceeds unchanged occupancy work limit')
        self._hashes, self._owners, self._times = {}, {}, {}
        self._sealed = False
        self.seen = {}

    @property
    def expected(self):
        return MappingProxyType(self._hashes)

    def __call__(self, identity=None):
        if identity is not None and identity not in self.drawing_ids:
            raise ValueError('unknown drawing identity')
        for source_id in self.source_ids:
            if self._sealed and identity is not None and self._owners[source_id] != identity:
                continue
            observation = self.case.source_observation(source_id)
            if not isinstance(observation, CompositeObservation):
                observation = CompositeObservation(**vars(observation))
            if (observation.source_id != source_id or observation.drawing_id not in self.drawing_ids
                    or observation.image.shape[:2] != self.screen_shape
                    or observation.known_opaque.any() or observation.known_transparent.any()):
                raise ValueError('unseeded original source identity/shape differs from declared scene')
            matrix = observation.local_to_screen
            if (not np.array_equal(matrix[:2, :2], np.eye(2))
                    or not np.array_equal(matrix[2], [0, 0, 1])
                    or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
                raise ValueError('unchanged current policy requires supplied whole-pixel translations')
            digest = observation_hash(observation)
            if self._sealed:
                if digest != self._hashes[source_id]:
                    raise ValueError('original scene observation changed after input freeze')
            else:
                self._hashes[source_id] = digest
                self._owners[source_id] = observation.drawing_id
                self._times[source_id] = float(observation.time)
            self.seen[source_id] = digest
            if identity is None or observation.drawing_id == identity:
                yield observation

    def freeze(self):
        for _ in self():
            pass
        if set(self._owners.values()) != set(self.drawing_ids):
            raise ValueError('each declared drawing must occur in the original observations')
        times = [self._times[source_id] for source_id in self.source_ids]
        if any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError('strict chronological source times required')
        self._sealed = True

    def verify(self):
        if not self._sealed:
            raise ValueError('original stream is not frozen')
        for _ in self():
            pass
        if self.seen != self._hashes:
            raise ValueError('not all original sources were reproduced')


@dataclass(frozen=True)
class SceneFit:
    case: object
    original: SceneStream
    temporal: object
    calibration: object
    original_baselines: dict
    baseline_complexity: dict
    diagnostics_complexity: dict
    current_color: dict
    diagnostics_color: dict
    source_hashes: dict
    files: dict
    report: dict


def _arrays(drawing):
    return {name: getattr(drawing, name) for name in FIELDS}


def _same_support(first, second):
    for name in ('supported', 'observation_count', 'information_ratio'):
        a, b = getattr(first, name), getattr(second, name)
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise ValueError('a stage changed original support metadata: '+name)


def fit_scene(case, out, *, scene_id, progress=None):
    """Fit fresh inputs through endpoint-preserving color, never score truth.

The facade exposes source_ids/drawing_ids/local_shape/screen_shape and
source_observation only. Its finite canonical exterior, clean B, visibility,
drawing IDs and integer transforms are supplied controls, not recovered here.
RGB remains untouched and predicted grain is not substituted into any output.
"""
    if not isinstance(scene_id, str) or not scene_id or (progress is not None and not callable(progress)):
        raise ValueError('scene label and optional progress callback required')
    original = SceneStream(case)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    inverse, covariance = InverseConfig(), CovarianceIntegerConfig()
    noise, grain = NoiseCalibrationConfig(), ScreenGrainConfig()
    occupancy, complexity, color = OccupancyConfig(), EndpointComplexityConfig(), LocalColorSegmentConfig()
    settings = dict(inverse=asdict(inverse), covariance=asdict(covariance), noise=asdict(noise),
        grain=asdict(grain), occupancy=asdict(occupancy), endpoint_complexity=asdict(complexity),
        metric_color=asdict(color), color_tile_side=58, endpoint_preservation_epsilon=0)
    if settings != SETTINGS:
        raise ValueError('exported fixed settings differ from the actual stage defaults')
    producers, files = {}, {}
    for name in PRODUCERS:
        path = out/'producers'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT/name).read_bytes())
        producers[name] = _file_hash(path)
    design_path = out/'design-frozen.json'
    _write(design_path, dict(scene_id=scene_id, source_ids=original.source_ids, drawing_ids=original.drawing_ids,
        local_shape=original.local_shape, screen_shape=original.screen_shape, config=settings, producers=producers,
        reused_previous_scene_arrays=False, fixture_or_noise_truth_access=False, rendering_performed=False,
        null_stage='not run here; requires fresh matched source-only controls in a separate stage'))
    design_hash = _file_hash(design_path)
    def event(stage, **extra):
        if progress is not None:
            progress(dict(scene_id=scene_id, stage=stage, **extra))
    def save_arrays(name, values, compressed=True):
        path = out/(name+'.npz')
        (np.savez_compressed if compressed else np.savez)(path, **values)
        files[name] = dict(path=path.name, sha256=_file_hash(path))
    def save_json(name, value):
        path = out/(name+'.json')
        _write(path, value)
        files[name] = dict(path=path.name, sha256=_file_hash(path))
    original.freeze()
    save_json('source-frozen', dict(source_hashes=dict(original.expected), source_ids=original.source_ids,
        drawing_by_source=original._owners, time_by_source=original._times))
    event('source_inputs_frozen')
    calibration = calibrate_noise(original(), config=noise)
    if not calibration.reliable:
        raise ValueError('scene lacks reliable calibration under the unchanged fixed noise policy')
    save_json('calibration', calibration.summary())
    event('noise_calibrated', status=calibration.status, pooled_sigma=calibration.pooled_sigma)
    baselines = {}
    for identity in original.drawing_ids:
        baseline = fit_covariance_integer_drawing(original(identity), original.local_shape,
            noise_calibration=calibration, config=inverse, covariance_config=covariance, outside_known=True)
        if not baseline.report['solver']['converged']:
            raise ValueError('original covariance fit did not converge')
        baselines[identity] = baseline
        save_arrays('original-'+identity, _arrays(baseline))
        save_json('original-report-'+identity, baseline.report)
        event('original_covariance_fitted', drawing_id=identity)
    precision = np.asarray(next(iter(baselines.values())).report['covariance_metric']['precision'])
    if any(not np.array_equal(precision, value.report['covariance_metric']['precision']) for value in baselines.values()):
        raise ValueError('drawing-specific metrics disagree with the scene calibration')
    temporal = fit_screen_grain(original, original.local_shape, precision=precision,
        original_noise_energy=float(np.trace(precision@calibration.bgr_covariance)), outside_known=True, config=grain)
    save_arrays('grain-model', dict(predictions=temporal.predictions, mean=temporal.mean, covariance=temporal.covariance,
        pattern_ids=temporal.pattern_ids, energy_by_pattern=temporal.energy_by_pattern,
        available_by_pattern=temporal.available_by_pattern), compressed=False)
    save_json('grain-model-report', temporal.report)
    event('temporal_grain_fitted', training_paths=temporal.report['training_paths'], validation_paths=temporal.report['validation_paths'])
    complexities, complexity_diagnostics, colors, color_diagnostics, stage_reports = {}, {}, {}, {}, {}
    for identity in original.drawing_ids:
        def packets():
            for observation in original(identity):
                yield temporal.predict(observation)
        conditioned = fit_conditioned_drawing(packets, baselines[identity], calibration, config=occupancy)
        old = fit_endpoint_complexity_prior(conditioned, config=complexity)
        complexities[identity] = old
        complexity_diagnostics[identity] = dict(old.diagnostics, state=old.state)
        for name, drawing in (('conditioned-independent', conditioned.baseline),
                              ('conditioned-occupancy', conditioned.drawing), ('complexity', old.drawing)):
            _same_support(baselines[identity], drawing)
            save_arrays(name+'-'+identity, _arrays(drawing))
        save_arrays('complexity-diagnostics-'+identity, complexity_diagnostics[identity])
        event('complexity_fitted', drawing_id=identity)
        proposal = fit_tiled_metric_color_segment(old, config=color, tile_side=58,
            progress=lambda row: event('metric_color_tile', drawing_id=identity, **row))
        proposal_diagnostics = dict(proposal.diagnostics, state=proposal.state)
        values, diagnostics, summary = constrain_color_updates(_arrays(old.drawing), old.state,
            _arrays(proposal.drawing), proposal_diagnostics, proposal.report.get('tiled_local_color_segment', {}))
        drawing_report = deepcopy(proposal.drawing.report)
        drawing_report['tiled_local_color_segment'] = deepcopy(summary)
        result = replace(proposal.drawing, report=drawing_report,
            **{key: _readonly(values[key]) for key in FIELDS})
        _same_support(baselines[identity], result)
        colors[identity], color_diagnostics[identity] = result, diagnostics
        save_arrays('metric-proposal-'+identity, _arrays(proposal.drawing))
        save_arrays('metric-diagnostics-'+identity, proposal_diagnostics)
        save_arrays('color-'+identity, _arrays(result))
        save_arrays('color-diagnostics-'+identity, diagnostics)
        stage_reports[identity] = dict(original=baselines[identity].report,
            conditioned=conditioned.report, complexity=old.report, metric=proposal.report,
            endpoint_preserving_color=summary, drawing=result.report)
        event('endpoint_preserving_color_frozen', drawing_id=identity,
            accepted_pixels=summary['accepted_pixels'], changed_pixels=summary['changed_pixels'])
    original.verify()
    for record in files.values():
        if _file_hash(out/record['path']) != record['sha256']:
            raise ValueError('stage artifact changed before fit freeze')
    for name, digest in producers.items():
        if _file_hash(ROOT/name) != digest or _file_hash(out/'producers'/name) != digest:
            raise ValueError('scene producer changed during fitting')
    if _file_hash(design_path) != design_hash:
        raise ValueError('scene design changed during fitting')
    report = dict(status='scene_prefix_frozen_before_any_target_scoring', scene_id=scene_id,
        source_ids=original.source_ids, drawing_ids=original.drawing_ids,
        source_hashes=dict(original.expected), local_shape=original.local_shape, screen_shape=original.screen_shape,
        files=files, producers=producers, design_sha256=design_hash, config=settings,
        calibration=calibration.summary(), drawings=stage_reports, previous_scene_imports=[],
        supplied_context='clean B, unoccluded support, finite outside-known canonical canvas, drawing IDs, integer translations',
        pipeline_completed_through='v12 endpoint-preserving metric-color policy',
        null_stage='not run; root must produce fresh matched-null classes and apply the unchanged v14 policy separately',
        spatial_grain_experiment_included=False, grain_restored_here=False, original_source_pixels_unchanged=True,
        fixture_or_noise_truth_access=False, independent_cross_scene_quality_acceptance=False,
        automatic_decomposition=False, artifact_free_claimed=False)
    _write(out/'fit-frozen.json', report)
    return SceneFit(case, original, temporal, calibration, baselines, complexities,
        complexity_diagnostics, colors, color_diagnostics, dict(original.expected), files, report)
