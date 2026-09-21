"""Fresh training-only GLS, grain conditioning and occupancy for a source fold.

This is an experiment primitive, not a rendering policy or acceptance gate.
It neither loads archived fits nor predicts grain at withheld source times.
The caller owns source-only context grouping and whole-corpus input binding.
"""
from dataclasses import asdict, dataclass

import numpy as np

from cadence.conditioned_drawing import fit_conditioned_drawing
from cadence.covariance_integer_drawing import CovarianceIntegerConfig, fit_covariance_integer_drawing
from cadence.inverse_drawing import InverseConfig
from cadence.noise_calibration import NoiseCalibrationConfig, calibrate_noise
from cadence.occupancy_graph import OccupancyConfig
from cadence.screen_grain_conditioning import ScreenGrainConfig, fit_screen_grain
from probes.source_fold_view import FoldSourceView


@dataclass(frozen=True)
class SourceFoldPrefix:
    """Training fits plus explicit availability, without held observations.

    ``stages`` maps stage name to drawing ID to InverseDrawing. A missing
    drawing or unavailable conditioning stage has no substitute fit. Arrays
    marked supported remain estimates, not certified clean predictions.
    """

    stages: dict
    calibration: object
    temporal: object
    conditioned: dict
    report: dict


def fit_source_fold_prefix(fold, *, inverse=None, covariance=None, noise=None,
                           grain=None, occupancy=None):
    """Refit the existing V15 prefix using only this fold's allowed originals.

    All five configs default to the existing numerical policies. Overrides are
    recorded for small controls; they do not inherit native-policy readiness.
    Insufficient training/calibration is reported, never filled from a full-data
    fit. Malformed or changing inputs and failed solvers raise. Only the known
    insufficient-null-trajectory error becomes partial stage availability.

    Backgrounds, visibility, artwork IDs, integer poses and the finite
    outside-known canvas remain supplied. No target, admission, threshold
    selection, complexity/color prior, or grain-restoring render is performed.
    """
    if not isinstance(fold, FoldSourceView):
        raise ValueError('a whole-source FoldSourceView is required')
    values = dict(inverse=InverseConfig() if inverse is None else inverse,
        covariance=CovarianceIntegerConfig() if covariance is None else covariance,
        noise=NoiseCalibrationConfig() if noise is None else noise,
        grain=ScreenGrainConfig() if grain is None else grain,
        occupancy=OccupancyConfig() if occupancy is None else occupancy)
    classes = dict(inverse=InverseConfig, covariance=CovarianceIntegerConfig,
        noise=NoiseCalibrationConfig, grain=ScreenGrainConfig, occupancy=OccupancyConfig)
    if any(not isinstance(value, classes[key]) for key, value in values.items()):
        raise ValueError('typed inverse, covariance, noise, grain and occupancy configs required')
    inverse, covariance, noise, grain, occupancy = (values[key] for key in classes)
    if len(fold.source_ids) > grain.maximum_sources:
        raise ValueError('training roster exceeds the configured grain limit')
    stages = dict(original_gls={}, conditioned_gls={}, occupancy={})
    calibration, temporal, conditioned = None, None, {}
    hashes = dict(fold.source_hashes)
    report = dict(schema='fresh_source_fold_prefix_v1',
        training_source_ids=list(fold.source_ids),
        excluded_source_ids=list(fold.excluded_source_ids),
        drawing_ids=list(fold.drawing_ids), missing_drawing_ids=list(fold.missing_drawing_ids),
        local_shape=list(fold.local_shape), screen_shape=list(fold.screen_shape),
        source_hashes=hashes, config={key: asdict(value) for key, value in values.items()},
        fitted={}, held_source_observations_read=False, archived_fits_reused=False,
        precision_refit_in_fold=False, temporal_refit_in_fold=False,
        outside_known_canvas_assumed=True, outside_known_canvas_verified_here=False,
        withheld_grain_predictions=False, support_promoted=False,
        independent_sample_count=None, source_context_grouping_verified_here=False,
        native_target_access=False, rendering_performed=False,
        opacity_certified=False, artifact_free_claimed=False)

    def finish(status):
        fold.verify()
        if dict(fold.source_hashes) != hashes:
            raise ValueError('fold fingerprints changed during fitting')
        report.update(status=status, training_sources_rechecked=True,
            available_stages=[name for name, drawings in stages.items() if drawings])
        return SourceFoldPrefix(stages, calibration, temporal, conditioned, report)

    if len(fold.source_ids) < noise.minimum_frames:
        return finish('insufficient_training_sources')
    calibration = calibrate_noise(fold(), config=noise)
    report['calibration'] = calibration.summary()
    if not calibration.reliable:
        return finish('insufficient_fold_noise_calibration')
    if tuple(calibration.diagnostics['source_ids']) != fold.source_ids:
        raise ValueError('fold calibration did not use exactly the training roster')
    for identity in fold.drawing_ids:
        original = fit_covariance_integer_drawing(fold(identity), fold.local_shape,
            noise_calibration=calibration, config=inverse,
            covariance_config=covariance, outside_known=True)
        if not original.report['solver']['converged']:
            raise RuntimeError('fold original GLS did not converge')
        stages['original_gls'][identity] = original
        report['fitted'][identity] = dict(source_ids=original.report['source_ids'],
            original_supported_pixels=int(original.supported.sum()),
            original_solver=original.report['solver'])
    precision = np.asarray(next(iter(stages['original_gls'].values())).report['covariance_metric']['precision'])
    if any(not np.array_equal(precision, value.report['covariance_metric']['precision'])
           for value in stages['original_gls'].values()):
        raise ValueError('fold drawing precisions disagree with the fresh scene calibration')
    report.update(precision_refit_in_fold=True, precision=precision.tolist())
    try:
        temporal = fit_screen_grain(fold, fold.local_shape, precision=precision,
            original_noise_energy=float(np.trace(precision @ calibration.bgr_covariance)),
            outside_known=True, config=grain)
    except ValueError as error:
        if str(error) != 'insufficient spatially disjoint complete null trajectories':
            raise
        report['conditioning_unavailable_reason'] = str(error)
        return finish('original_only_insufficient_fold_null_trajectories')
    if temporal.source_ids != fold.source_ids:
        raise ValueError('temporal model did not use exactly the training roster')
    report.update(temporal_refit_in_fold=True, temporal=temporal.report)
    source_index = {source_id: index for index, source_id in enumerate(fold.source_ids)}
    for identity, original in stages['original_gls'].items():
        coverage = dict(training_visible_pixel_occurrences=0,
            validated_nuisance_pixel_occurrences=0, unavailable_nuisance_pixel_occurrences=0)
        def packets():
            for observation in fold(identity):
                dx, dy = observation.local_to_screen[:2, 2].astype(np.int64)
                sh, sw = fold.screen_shape
                lh, lw = fold.local_shape
                x0, x1, y0, y1 = max(0, dx), min(sw, dx+lw), max(0, dy), min(sh, dy+lh)
                if x0 < x1 and y0 < y1:
                    visible = observation.unoccluded[y0:y1, x0:x1]
                    patterns = temporal.pattern_ids[y0:y1, x0:x1]
                    valid = temporal.available_by_pattern[patterns, source_index[observation.source_id]]
                    coverage['training_visible_pixel_occurrences'] += int(visible.sum())
                    coverage['validated_nuisance_pixel_occurrences'] += int((visible & valid).sum())
                    coverage['unavailable_nuisance_pixel_occurrences'] += int((visible & ~valid).sum())
                yield temporal.predict(observation)
        result = fit_conditioned_drawing(packets, original, calibration, config=occupancy)
        for drawing in (result.baseline, result.drawing):
            for name in ('supported', 'observation_count', 'information_ratio'):
                first, second = getattr(original, name), getattr(drawing, name)
                if first.dtype != second.dtype or first.shape != second.shape or first.tobytes() != second.tobytes():
                    raise ValueError('conditioning changed fold support metadata: '+name)
        stages['conditioned_gls'][identity] = result.baseline
        stages['occupancy'][identity] = result.drawing
        conditioned[identity] = result
        report['fitted'][identity]['conditioning'] = result.report
        report['fitted'][identity]['conditioning_coverage'] = coverage
        if coverage['training_visible_pixel_occurrences'] != int(original.observation_count.sum()):
            raise ValueError('conditioning coverage does not reproduce fold observation counts')
    return finish('complete_fresh_training_prefix')
