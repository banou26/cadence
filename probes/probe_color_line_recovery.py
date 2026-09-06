"""Fixed small development controls for source-only color/alpha recovery.

These cases and settings are development controls, not untouched validation.
Fitting receives only the standalone training partition. Complete target truth,
heldout pixels, treatment labels and fixture noise parameters are evaluation-only.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.integer_drawing import fit_integer_drawing
from cadence.inverse_drawing import CompositeObservation, InverseConfig
from cadence.noise_calibration import NoiseCalibrationConfig, calibrate_noise
from eval.color_line_fixture import color_line_cases


CALIBRATION_CONFIG = NoiseCalibrationConfig(tile_size=12, coarse_sigma=1.)
CLEAN_TOLERANCE = .01
GRAIN_TOLERANCE = 4.
MEASUREMENT_TOLERANCE = 12.


def observation_hash(observation):
    digest = hashlib.sha256()
    digest.update(json.dumps(dict(source_id=int(observation.source_id), drawing_id=observation.drawing_id,
                                  time=float(observation.time)), sort_keys=True).encode())
    for name in ('image','background','local_to_screen','unoccluded','known_opaque','known_transparent'):
        value = getattr(observation, name)
        digest.update(name.encode())
        if value is None:
            digest.update(b'None')
        else:
            value = np.ascontiguousarray(value)
            digest.update(value.dtype.str.encode())
            digest.update(str(value.shape).encode())
            digest.update(value.tobytes())
    return digest.hexdigest()


def baseline_adapter(observations, shape, *, config, calibration):
    """Unchanged unweighted physical least squares; calibration is descriptive."""
    return fit_integer_drawing(observations, shape, config=config, outside_known=True)


def color_line_adapter(observations, shape, *, config, calibration):
    """Pass only the independently estimated training noise scale to the prior."""
    from cadence.color_line_integer_drawing import fit_color_line_integer_drawing
    if not calibration.reliable:
        raise ValueError('color-line treatment needs reliable training-only calibration')
    return fit_color_line_integer_drawing(observations, shape, config=config,
        noise_sigma=calibration.pooled_sigma, outside_known=True)


def color_line_newton_adapter(observations, shape, *, config, calibration):
    """The same color-line objective with an explicitly separate optimizer."""
    from cadence.color_line_integer_drawing import (ColorLineIntegerConfig,
        fit_color_line_integer_drawing)
    if not calibration.reliable:
        raise ValueError('color-line treatment needs reliable training-only calibration')
    return fit_color_line_integer_drawing(observations, shape, config=config,
        noise_sigma=calibration.pooled_sigma,
        color_line_config=ColorLineIntegerConfig(optimizer='newton'),outside_known=True)


def covariance_adapter(observations, shape, *, config, calibration):
    """Independent GLS treatment; no color-line or support prior is combined."""
    from cadence.covariance_integer_drawing import fit_covariance_integer_drawing
    if not calibration.reliable:
        raise ValueError('covariance treatment needs reliable training-only calibration')
    return fit_covariance_integer_drawing(observations,shape,config=config,
        noise_calibration=calibration,outside_known=True)


def _noise_ridge_adapter(observations, shape, *, config, calibration, aggregation):
    from cadence.color_line_integer_drawing import ColorLineIntegerConfig
    from cadence.local_noise_scatter import estimate_local_noise_scatter
    from cadence.noise_ridge_integer_drawing import fit_noise_ridge_integer_drawing
    if not calibration.reliable:
        raise ValueError('noise-ridge treatment needs reliable training-only calibration')
    settings = ColorLineIntegerConfig(optimizer='newton')
    # This bounded small-case adapter replays only the checked training partition.
    training = tuple(observations)
    options = dict(calibration=calibration, radius=settings.radius)
    if aggregation is not None:
        options['aggregation'] = aggregation
    scatter = estimate_local_noise_scatter(training, **options)
    return fit_noise_ridge_integer_drawing(training, shape, config=config,
        noise_calibration=calibration, noise_scatter=scatter,
        color_line_config=settings, outside_known=True)


def noise_ridge_adapter(observations, shape, *, config, calibration):
    """Keep the original componentwise scatter treatment and fixed Newton settings."""
    return _noise_ridge_adapter(observations, shape, config=config,
                                 calibration=calibration, aggregation=None)


def noise_ridge_correlation_adapter(observations, shape, *, config, calibration):
    """Change only training scatter aggregation to preserve channel correlations."""
    return _noise_ridge_adapter(observations, shape, config=config,
                                 calibration=calibration, aggregation='correlation')


def foreground_prior_adapter(observations, shape, *, config, calibration):
    """Fixed foreground-color prior; opacity is not spatially regularized."""
    from cadence.foreground_prior_integer_drawing import fit_foreground_prior_integer_drawing
    if not calibration.reliable:
        raise ValueError('foreground-color treatment needs reliable training-only calibration')
    return fit_foreground_prior_integer_drawing(observations, shape, config=config,
        noise_sigma=calibration.pooled_sigma, outside_known=True)


def foreground_cohort_adapter(observations, shape, *, config, calibration):
    """Fixed training-only donor cohorts over the unchanged covariance baseline."""
    from cadence.foreground_cohort import fit_foreground_cohort_integer_drawing
    if not calibration.reliable:
        raise ValueError('foreground-cohort treatment needs reliable training-only calibration')
    return fit_foreground_cohort_integer_drawing(observations, shape, config=config,
        noise_calibration=calibration, outside_known=True)


ADAPTERS = {'baseline': baseline_adapter, 'color_line': color_line_adapter,
            'covariance': covariance_adapter, 'color_line_newton': color_line_newton_adapter,
            'noise_ridge': noise_ridge_adapter, 'noise_ridge_correlation': noise_ridge_correlation_adapter,
            'foreground_prior': foreground_prior_adapter, 'foreground_cohort': foreground_cohort_adapter}


def fit_partition(training, *, adapter=baseline_adapter, config=None):
    """This API intentionally cannot access the case, its truth or its holdout."""
    config = InverseConfig() if config is None else config
    source = training.observations
    ids = [observation.source_id for observation in source]
    if not ids or len(set(ids)) != len(ids) or ids != sorted(ids):
        raise ValueError('distinct chronological training source IDs required')
    hashes = {observation.source_id: observation_hash(observation) for observation in source}

    def observations():
        for observation in source:
            if observation_hash(observation) != hashes[observation.source_id]:
                raise ValueError('training input changed between passes')
            yield CompositeObservation(**vars(observation))

    calibration = calibrate_noise(observations(), config=CALIBRATION_CONFIG)
    consumed = []

    def checked_stream():
        for observation in observations():
            consumed.append(observation.source_id)
            yield observation

    drawing = adapter(checked_stream(), training.local_shape, config=config, calibration=calibration)
    if consumed != ids:
        raise ValueError('adapter did not consume the complete training partition')
    frozen = dict(training_source_ids=ids, training_sha256=hashes, inverse_config=asdict(config),
        calibration_config=asdict(CALIBRATION_CONFIG), calibration=calibration.summary(),
        solver_report=drawing.report,
        provenance='training-only supplied background/visibility/registration; no target labels or fixture noise input')
    return drawing, frozen


def region_score(reference, prediction, supported, region, tolerance):
    """Region counts include unsupported pixels; errors never redefine coverage."""
    error = np.abs(np.asarray(reference, np.float64)-prediction)
    if error.ndim == 3:
        error = error.max(axis=2)
    known = supported & region
    count, unknown = int(known.sum()), int((region & ~supported).sum())
    violations = int((error[known] > tolerance).sum())
    return dict(pixels=int(region.sum()), supported=count, unknown=unknown,
        maximum_error=float(error[known].max()) if count else None,
        mean_error=float(error[known].mean()) if count else None,
        absolute_error_sum=float(error[known].sum()), pixels_over_tolerance=violations,
        tolerance=float(tolerance), within_tolerance=unknown == 0 and violations == 0)


def aggregate_scores(scores):
    count = sum(score['supported'] for score in scores)
    finite = [score['maximum_error'] for score in scores if score['maximum_error'] is not None]
    return dict(frames=len(scores), pixels=sum(score['pixels'] for score in scores), supported=count,
        unknown=sum(score['unknown'] for score in scores), maximum_error=max(finite) if finite else None,
        mean_error=sum(score['absolute_error_sum'] for score in scores)/count if count else None,
        pixels_over_tolerance=sum(score['pixels_over_tolerance'] for score in scores),
        within_tolerance=bool(scores) and all(score['within_tolerance'] for score in scores))


def _place(array, matrix, shape):
    """Independent exact integer copy used only for evaluation-region placement."""
    dx, dy = matrix[:2,2].astype(int)
    result = np.zeros((*shape,*array.shape[2:]), array.dtype)
    x0, x1 = max(0,dx), min(shape[1],dx+array.shape[1])
    y0, y1 = max(0,dy), min(shape[0],dy+array.shape[0])
    if x0 < x1 and y0 < y1:
        result[y0:y1,x0:x1] = array[y0-dy:y1-dy,x0-dx:x1-dx]
    return result


def canonical_scores(truth, drawing, *, color_tolerance=GRAIN_TOLERANCE):
    regions = dict(all=np.ones(truth.alpha.shape,bool), foreground=truth.alpha>0,
        opaque=truth.alpha==1, fractional=(truth.alpha>0)&(truth.alpha<1), **truth.regions)
    reports = {}
    positive = drawing.alpha > 0
    estimated_f = np.zeros_like(drawing.premultiplied)
    np.divide(drawing.premultiplied, drawing.alpha[...,None], out=estimated_f, where=positive[...,None])
    for name, region in regions.items():
        foreground = region & (truth.alpha > 0)
        f_defined = drawing.supported & positive
        f_score = region_score(truth.foreground,estimated_f,f_defined,foreground,color_tolerance)
        f_score['unknown'] = int((foreground & ~drawing.supported).sum())
        f_score['undefined_at_zero_estimated_alpha'] = int((foreground & drawing.supported & ~positive).sum())
        f_score['within_tolerance'] = (f_score['unknown']==0 and f_score['undefined_at_zero_estimated_alpha']==0
                                     and f_score['pixels_over_tolerance']==0)
        reports[name] = dict(alpha=region_score(truth.alpha,drawing.alpha,drawing.supported,region,.01),
            premultiplied=region_score(truth.premultiplied,drawing.premultiplied,drawing.supported,region,color_tolerance),
            foreground_color=f_score,
            opaque_or_partial_erased=int((foreground & drawing.supported & ~positive).sum()))
    return reports


def novel_backgrounds(shape):
    """Fixed evaluation-only contexts; independent of source pixels or artwork."""
    yy,xx = np.indices(shape)
    colors = dict(dark=(20.,35.,45.),light=(225.,230.,235.),green=(40.,190.,90.))
    backgrounds = {name:np.broadcast_to(np.array(color,np.float32),(*shape,3)).copy()
                   for name,color in colors.items()}
    first,second = np.array([210.,45.,170.],np.float32),np.array([35.,180.,210.],np.float32)
    backgrounds['checker'] = np.where((((xx//6)+(yy//6))%2)[...,None],first,second)
    return backgrounds


def novel_context_scores(truth,drawing,tolerance):
    """Recompose frozen signal; unknown formerly occluded material stays unknown."""
    regions = dict(all=np.ones(truth.alpha.shape,bool),foreground=truth.alpha>0,
                   **truth.regions)
    contexts = {}
    for name,background in novel_backgrounds(truth.alpha.shape).items():
        reference = truth.premultiplied+(1-truth.alpha[...,None])*background
        prediction = drawing.premultiplied+(1-drawing.alpha[...,None])*background
        contexts[name] = {region:region_score(reference,prediction,drawing.supported,mask,tolerance)
                          for region,mask in regions.items()}
    summary = {region:aggregate_scores([context[region] for context in contexts.values()])
               for region in regions}
    return dict(contexts=contexts,summary=summary,
        fully_known_and_within_tolerance=summary['all']['within_tolerance'],
        scope='evaluation-only fixed backgrounds, no front occluder; formerly hidden canonical pixels remain unknown',
        palette_provenance='fixed dark, light, green and six-pixel checker contexts; never passed to fitting')


def score_case(case, drawing):
    """Evaluation begins here; opacity/color truth is never returned to fitting."""
    tolerance = CLEAN_TOLERANCE if case.noise == 'none' else GRAIN_TOLERANCE
    measurement_tolerance = CLEAN_TOLERANCE if case.noise == 'none' else MEASUREMENT_TOLERANCE
    local_regions = dict(target_foreground=case.truth.alpha>0, target_transparent=case.truth.alpha==0,
                         **case.truth.regions)
    output = {}
    for partition_name, partition in (('training',case.training),('heldout',case.heldout)):
        rows = []
        for observation in partition.observations:
            shape = observation.image.shape[:2]
            sample = drawing.render(observation.local_to_screen,shape,require_complete=False)
            prediction = sample.premultiplied+(1-sample.alpha[...,None])*observation.background
            visible = observation.unoccluded
            inside = _place(np.ones(drawing.alpha.shape,bool),observation.local_to_screen,shape)
            regions = dict(screen_unoccluded=visible, outside_canvas=~inside & visible)
            regions.update({name:_place(mask,observation.local_to_screen,shape)&visible
                            for name,mask in local_regions.items()})
            clean = case.truth.clean_at_source(observation.source_id)
            rows.append(dict(source_id=observation.source_id, source_sha256=observation_hash(observation),
                viewport_pixels=int(np.prod(shape)), supplied_front_pixels_excluded=int((~visible).sum()),
                clean_reference={name:region_score(clean,prediction,sample.supported,mask,tolerance)
                                 for name,mask in regions.items()},
                measurement={name:region_score(observation.image,prediction,sample.supported,mask,measurement_tolerance)
                             for name,mask in regions.items()}))
        summary = {kind:{name:aggregate_scores([row[kind][name] for row in rows])
                         for name in rows[0][kind]} for kind in ('clean_reference','measurement')}
        output[partition_name] = dict(source_ids=list(partition.source_ids), frames=rows, summary=summary)
    return dict(partitions=output,canonical=canonical_scores(case.truth,drawing,color_tolerance=tolerance),
        novel_backgrounds=novel_context_scores(case.truth,drawing,tolerance),
        rendered_signal_accepted=(drawing.report['solver']['converged']
            and drawing.report['global_observability']['status']=='full_rank'
            and all(partition['summary'][kind]['screen_unoccluded']['within_tolerance']
                    for partition in output.values() for kind in ('clean_reference','measurement'))),
        tolerance=tolerance, measurement_tolerance=measurement_tolerance,
        canonical_tolerances=dict(alpha=.01,premultiplied=tolerance,foreground_color=tolerance),
        coverage_scope='all unoccluded source-model pixels; supplied front occluder explicitly excluded; canonical unknown retained')


def _archive_observation(observation, path):
    arrays = {name:getattr(observation,name) for name in
              ('image','background','local_to_screen','unoccluded')}
    np.savez_compressed(path,**arrays,source_id=observation.source_id,drawing_id=observation.drawing_id,
        time=observation.time,known_opaque_supplied=False,known_transparent_supplied=False)


def _diagnostic(case,drawing,path):
    observation = case.heldout.observations[0]
    shape = observation.image.shape[:2]
    sample = drawing.render(observation.local_to_screen,shape,require_complete=False)
    prediction = sample.premultiplied+(1-sample.alpha[...,None])*observation.background
    reference = case.truth.clean_at_source(observation.source_id)
    # The gray overlay is outside this target-layer source model, not a repair.
    candidate = np.clip(np.rint(prediction),0,255).astype(np.uint8)
    candidate[~observation.unoccluded] = [110,110,110]
    candidate[~sample.supported & observation.unoccluded] = [30,30,255]
    clean = np.clip(np.rint(reference),0,255).astype(np.uint8)
    error = np.clip(np.abs(reference-prediction).max(axis=2)*8,0,255).astype(np.uint8)
    error = np.repeat(error[...,None],3,axis=2)
    error[~observation.unoccluded] = [110,110,110]
    error[~sample.supported & observation.unoccluded] = [30,30,255]
    panel = np.concatenate((clean,candidate,error),axis=1)
    cv2.imwrite(str(path),panel)


def _archive_novel(case,drawing,out):
    backgrounds = novel_backgrounds(drawing.alpha.shape)
    np.savez_compressed(out/'novel-backgrounds.npz',**backgrounds)
    worst = None
    for name,background in backgrounds.items():
        reference = case.truth.premultiplied+(1-case.truth.alpha[...,None])*background
        prediction = drawing.premultiplied+(1-drawing.alpha[...,None])*background
        error = np.abs(reference-prediction).max(axis=2)
        maximum = float(error[drawing.supported].max()) if drawing.supported.any() else -1
        if worst is None or maximum > worst[0]:
            worst = maximum,name,background,reference,prediction,error
    _,name,background,reference,prediction,error = worst
    np.savez_compressed(out/'worst-novel.npz',name=name,background=background,reference=reference,
        prediction=prediction,supported=drawing.supported)
    clean = np.clip(np.rint(reference),0,255).astype(np.uint8)
    candidate = np.clip(np.rint(prediction),0,255).astype(np.uint8)
    diagnostic = np.repeat(np.clip(error*8,0,255).astype(np.uint8)[...,None],3,axis=2)
    candidate[~drawing.supported] = diagnostic[~drawing.supported] = [30,30,255]
    cv2.imwrite(str(out/'worst-novel.png'),np.concatenate((clean,candidate,diagnostic),axis=1))


def run_case(case,out,*,method,adapter=None):
    out.mkdir()
    (out/'observations').mkdir()
    if set(case.training.source_ids)&set(case.heldout.source_ids):
        raise ValueError('training and heldout partitions overlap')
    for observation in case.training.observations:
        _archive_observation(observation,out/'observations'/f'{observation.source_id:03}.npz')
    drawing,frozen = fit_partition(case.training,adapter=ADAPTERS[method] if adapter is None else adapter)
    (out/'training-frozen.json').write_text(json.dumps(frozen,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'drawing.npz',premultiplied=drawing.premultiplied,alpha=drawing.alpha,
        supported=drawing.supported,observation_count=drawing.observation_count,information_ratio=drawing.information_ratio)
    for observation in case.heldout.observations:
        _archive_observation(observation,out/'observations'/f'{observation.source_id:03}.npz')
    report = dict(name=case.name,method=method,development_control=True,holdout_rule=case.holdout_rule,
        grain_model=case.grain_model,**score_case(case,drawing),
        limitations=['Fixed development controls, not untouched validation or automatic anime decomposition.',
            'Clean background, registration and foreground-occluder visibility are supplied.',
            'No original grain is restored to estimated signal; correlated samples are not independent evidence.',
            'Foreground color is evaluated only at true positive alpha; zero estimated alpha is explicitly undefined.',
            'Unsupported texels remain in region coverage counts and are never pruned using error.',
            'Source holdout success does not imply valid latent colors; novel backgrounds are separately scored.',
            'diagnostic.png: clean reference, estimated signal, error x8; gray supplied occluder, red unknown.'])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    _diagnostic(case,drawing,out/'diagnostic.png')
    _archive_novel(case,drawing,out)
    return report


def run_suite(out,*,method='baseline'):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    files = ['probes/probe_color_line_recovery.py','eval/color_line_fixture.py','cadence/integer_drawing.py',
        'cadence/inverse_drawing.py','cadence/drawing_recovery.py','cadence/sampling_operator.py',
        'cadence/inverse_observability.py','cadence/noise_calibration.py']
    if method in ('color_line','color_line_newton','noise_ridge','noise_ridge_correlation'):
        files.append('cadence/color_line_integer_drawing.py')
        files.append('cadence/profiled_box_newton.py')
    if method in ('noise_ridge','noise_ridge_correlation'):
        files.extend(('cadence/noise_ridge_integer_drawing.py','cadence/local_noise_scatter.py'))
    if method in ('covariance','foreground_cohort'):
        files.append('cadence/covariance_integer_drawing.py')
    if method=='foreground_cohort':
        files.append('cadence/foreground_cohort.py')
        files.append('cadence/foreground_cohort_clustering.py')
    if method=='foreground_prior':
        files.extend(('cadence/foreground_prior_integer_drawing.py','cadence/color_line_integer_drawing.py'))
    hashes = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    for name in files:
        destination = out/'producers'/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes((ROOT/name).read_bytes())
    report = dict(status='running',method=method,producer_sha256=hashes,development_control=True,cases={})
    try:
        for case in color_line_cases():
            result = run_case(case,out/case.name,method=method)
            held = result['partitions']['heldout']['summary']['clean_reference']
            report['cases'][case.name] = dict(heldout=held['screen_unoccluded'],
                foreground=held['target_foreground'],transparent=held['target_transparent'],
                novel_backgrounds=result['novel_backgrounds']['summary']['all'],
                source_context_reconstruction_accepted=result['rendered_signal_accepted'])
            print(json.dumps(dict(case=case.name,**report['cases'][case.name])),flush=True)
        if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value for name,value in hashes.items()):
            raise RuntimeError('producer changed during benchmark')
        report['status']='complete'
    except BaseException as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--method',choices=tuple(ADAPTERS),default='baseline')
    args=parser.parse_args()
    run_suite(args.out,method=args.method)


if __name__=='__main__':
    main()
