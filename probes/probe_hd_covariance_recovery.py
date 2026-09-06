"""Native-HD fixtures with channel-covariance physical integer fitting.

No spatial prior, source filtering, supplied target RGBA or grain restoration.
Metrics are produced without video by default; --video adds checked exports.
"""
import argparse
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.covariance_integer_drawing import CovarianceIntegerConfig, fit_covariance_integer_drawing
from cadence.inverse_drawing import InverseConfig
from cadence.noise_calibration import calibrate_noise
from eval.hd_drawing_fixture import make_hd_drawing_case
from eval.hd_entry_fixture import HDEntryCase, make_hd_entry_case
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_decomposition import reconstruction_score
from probes.probe_hd_drawing import _observation_hash, _pair, _region_score, _rgb8, _summary, composite_drawing, sample_track
from probes.probe_hd_noise_recovery import TrainingStream, canonical_scores


PRODUCERS = (
    'probes/probe_hd_covariance_recovery.py', 'probes/probe_hd_noise_recovery.py',
    'probes/probe_hd_drawing.py', 'probes/probe_decomposition.py', 'probes/hd_video.py',
    'tools/playback.py', 'cadence/covariance_integer_drawing.py', 'cadence/noise_calibration.py',
    'cadence/integer_drawing.py', 'cadence/inverse_drawing.py', 'cadence/inverse_observability.py',
    'cadence/drawing_recovery.py', 'cadence/sampling_operator.py', 'cadence/material_support.py',
    'eval/hd_drawing_fixture.py', 'eval/hd_entry_fixture.py',
    'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py',
)


def fixture_metadata(case):
    entry = isinstance(case, HDEntryCase)
    return dict(
        fixture='entry' if entry else 'original',
        scope=('Offscreen-entry HD RGB supplied-layer fixture; channel-covariance weighted fit only'
               if entry else 'Original HD RGB supplied-layer fixture; channel-covariance weighted fit only'),
        source_label=f'Source: {case.source_fps:g} fps | '
            + ('offscreen-entry HD fixture' if entry else 'original HD fixture'),
        result_label='Covariance fit: 60 fps | '
            + ('offscreen entry | ' if entry else '')
            + 'whole-pixel positions | grain not restored | unknown red',
        supplied_layer_crop_used=False)


def fit_training(case, config, covariance_config):
    """Calibration and both drawings consume only validated training streams."""
    stream = TrainingStream(case)
    calibration = calibrate_noise(stream.observations())
    if not calibration.reliable:
        raise ValueError('default32px training-only calibration has insufficient coverage')
    print(json.dumps(dict(stage='calibration', sigma=calibration.pooled_sigma,
                          status=calibration.status)), flush=True)
    drawings = {}
    for identity in case.drawing_ids:
        drawings[identity] = fit_covariance_integer_drawing(stream.observations(identity), case.local_shape,
            config=config, covariance_config=covariance_config, noise_calibration=calibration, outside_known=True)
        print(json.dumps(dict(stage='fit', drawing=identity, solver=drawings[identity].report['solver'])), flush=True)
    if set(stream.fingerprints) != stream.training:
        raise ValueError('not all training inputs were consumed')
    return drawings, stream.fingerprints, calibration.summary()


def all_canonical_scores(case, drawings):
    """Evaluation-only regions, retaining every unsupported texel in counts."""
    reports = canonical_scores(case, drawings)
    for identity, drawing in drawings.items():
        for name, region in dict(all=np.ones(case.local_shape, bool),
                                 never_observed_foreground=case.truth.never_observed_foreground[identity]).items():
            selected = region & drawing.supported
            alpha_error = np.abs(drawing.alpha[selected] - case.truth.alpha[identity][selected])
            reports[identity][name] = dict(pixels=int(region.sum()), supported=int(selected.sum()),
                unknown=int((region & ~drawing.supported).sum()),
                alpha_max=float(alpha_error.max()) if alpha_error.size else None,
                alpha_mean=float(alpha_error.mean()) if alpha_error.size else None,
                maximum_premultiplied_error=float(np.abs(drawing.premultiplied[selected]
                    - case.truth.premultiplied[identity][selected]).max()) if selected.any() else None,
                incorrectly_zero_alpha=int((selected & (case.truth.alpha[identity] > 0)
                                              & (drawing.alpha == 0)).sum()))
    return reports


def export_video(case, out, drawings, manifest):
    """Optional presentation step using the already fitted drawings unchanged."""
    presentation = fixture_metadata(case)
    matrices = np.stack([case.source_local_to_screen(i) for i in case.source_ids])
    identities = tuple(case.drawing_id_at_source(i) for i in case.source_ids)
    count = int(Fraction(len(case.source_ids) - 1) * 60 / Fraction(str(case.source_fps))) + 1
    result = CheckedVideo(out / 'result-rgb8.mp4', case.screen_shape, rate=60, expected_frames=count)
    comparison = CheckedVideo(out / 'comparison-rgb8.mp4',
        (case.screen_shape[0] + 48, case.screen_shape[1] * 2), rate=60, expected_frames=count)
    donor_index, donor = None, None
    with result, comparison:
        for index in range(count):
            track = sample_track(matrices, identities, index, source_rate=case.source_fps)
            context = case.truth.layers_at(float(Fraction(index, 60)))
            predicted, supported = composite_drawing(drawings[track.drawing_id], track.matrix,
                context.background, context.occluder_premultiplied, context.occluder_alpha)
            if donor_index != track.source_index:
                donor_index = track.source_index
                observation = case.source_observation(donor_index)
                if _observation_hash(observation) != manifest[donor_index]['sha256']:
                    raise RuntimeError('video source differs from scored source')
                donor = _rgb8(observation.image)
            pixels = _rgb8(predicted)
            pixels[~supported] = [25, 25, 255]
            panel = _pair(donor, pixels, presentation['source_label'], presentation['result_label'])
            result.write(pixels)
            comparison.write(panel)
    exports = dict(result=result.report, comparison=comparison.report)
    previews = {name: compatible_preview(out / f'{name}-rgb8.mp4', out / f'{name}-preview.mp4')
                for name in exports}
    return exports, previews


def archived_comparisons(report, case_name):
    """Read prior results only after this treatment and its scoring are complete."""
    paths = dict(independent='work/decomposition-v3/hd-integer-review',
                 support='work/decomposition-v4/support-review',
                 spatial='work/decomposition-v4/spatial-review-v2',
                 preconditioned='work/decomposition-v4/preconditioned-review')
    hashes = {row['source_id']: row['sha256'] for row in report['source_manifest']}
    result = {}
    for name, directory in paths.items():
        path = ROOT / directory / case_name / 'report.json'
        if not path.exists():
            result[name] = dict(available=False, path=str(path))
            continue
        previous = json.loads(path.read_text())
        previous_hashes = {row['source_id']: row['sha256'] for row in previous['source_manifest']}
        heldout = previous['partitions']['heldout']
        result[name] = dict(available=True, path=str(path), report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            same_source_hashes=hashes == previous_hashes, output=previous['output_summary'],
            foreground=previous['foreground_summary'],
            heldout_clean=heldout.get('clean_summary', heldout.get('clean_reference_summary')),
            heldout_measurement=heldout['measurement_summary'])
    return result


def run_case(case, out, *, config=None, covariance_config=None, video=False, compare_archives=False):
    out.mkdir()
    presentation = fixture_metadata(case)
    config = InverseConfig() if config is None else config
    covariance_config = CovarianceIntegerConfig() if covariance_config is None else covariance_config
    start = time.perf_counter()
    drawings, fingerprints, calibration = fit_training(case, config, covariance_config)
    frozen = dict(scope='training-only channel-covariance fit; no spatial or target-opacity prior',
        config=asdict(config), covariance_config=asdict(covariance_config), calibration=calibration,
        training_sha256=fingerprints, drawings={key: value.report for key, value in drawings.items()})
    (out / 'training-frozen.json').write_text(json.dumps(frozen, indent=2, allow_nan=False) + '\n')
    fitted_files = {}
    for identity, drawing in drawings.items():
        path = out / f'drawing-{identity}.npz'
        np.savez_compressed(path, premultiplied=drawing.premultiplied, alpha=drawing.alpha,
            supported=drawing.supported, observation_count=drawing.observation_count,
            information_ratio=drawing.information_ratio)
        fitted_files[identity] = dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    # Evaluation truth and all held-out observations are first accessed below.
    tolerance, measured_tolerance = (.01, .01) if case.noise_sigma == 0 else (4., 12.)
    matrices = np.stack([case.source_local_to_screen(i) for i in case.source_ids])
    identities = tuple(case.drawing_id_at_source(i) for i in case.source_ids)
    partitions = {key: dict(source_ids=[], clean=[], measurement=[], foreground=[])
                  for key in ('training', 'heldout')}
    manifest = []
    for index in case.source_ids:
        observation = case.source_observation(index)
        fingerprint = _observation_hash(observation)
        if index in fingerprints and fingerprints[index] != fingerprint:
            raise RuntimeError('source changed after calibration/fitting')
        manifest.append(dict(source_id=index, drawing_id=observation.drawing_id, sha256=fingerprint))
        context = case.truth.layers_at(observation.time)
        predicted, supported = composite_drawing(drawings[observation.drawing_id], observation.local_to_screen,
            observation.background, context.occluder_premultiplied, context.occluder_alpha)
        reference = case.truth.render(observation.time)
        partition = partitions['training' if index in fingerprints else 'heldout']
        partition['source_ids'].append(index)
        partition['clean'].append(reconstruction_score(reference, predicted, supported, tolerance=tolerance))
        partition['measurement'].append(reconstruction_score(observation.image, predicted, supported,
                                                              tolerance=measured_tolerance))
        partition['foreground'].append(_region_score(reference, predicted, supported,
            (context.target_alpha > 0) & (context.occluder_alpha < 1), tolerance))
    for partition in partitions.values():
        for key in ('clean', 'measurement', 'foreground'):
            partition[f'{key}_summary'] = _summary(partition[key])
    scores, foreground_scores, motion, worst = [], [], [], None
    count = int(Fraction(len(case.source_ids) - 1) * 60 / Fraction(str(case.source_fps))) + 1
    for index in range(count):
        time_value = float(Fraction(index, 60))
        track = sample_track(matrices, identities, index, source_rate=case.source_fps)
        context = case.truth.layers_at(time_value)
        if context.drawing_id != track.drawing_id or not np.array_equal(context.local_to_screen, track.matrix):
            raise RuntimeError('source-driven interpolation disagrees with independent oracle geometry/art')
        predicted, supported = composite_drawing(drawings[track.drawing_id], track.matrix,
            context.background, context.occluder_premultiplied, context.occluder_alpha)
        reference = case.truth.render(time_value)
        score = reconstruction_score(reference, predicted, supported, tolerance=tolerance)
        scores.append(score)
        foreground_scores.append(_region_score(reference, predicted, supported,
            (context.target_alpha > 0) & (context.occluder_alpha < 1), tolerance))
        motion.append(dict(output_index=index, time=time_value, source_index=track.source_index,
                           drawing_id=track.drawing_id, translation=track.matrix[:2, 2].tolist()))
        if worst is None or score['maximum_known_error'] > worst['maximum_error']:
            error = np.abs(predicted - reference).max(axis=2)
            y, x = np.unravel_index(np.argmax(np.where(supported, error, -1)), case.screen_shape)
            worst = dict(output_index=index, maximum_error=score['maximum_known_error'], x=int(x), y=int(y))
            cv2.imwrite(str(out / 'worst-result.png'), _rgb8(predicted))
            cv2.imwrite(str(out / 'worst-error-x8.png'), _rgb8(np.repeat(error[..., None], 3, axis=2) * 8))
        if index % 30 == 0:
            print(json.dumps(dict(stage='score', output=index)), flush=True)
    output = _summary(scores)
    accepted = (all(d.report['solver']['converged'] and d.report['global_observability']['status'] == 'full_rank'
                    for d in drawings.values()) and output['all_frames_accepted']
                and all(p[f'{key}_summary']['all_frames_accepted'] for p in partitions.values()
                        for key in ('clean', 'measurement')))
    report = dict(status='complete', **presentation,
        noise_sigma=case.noise_sigma, native_shape=list(case.screen_shape), local_shape=list(case.local_shape),
        config=asdict(config), covariance_config=asdict(covariance_config), training_file='training-frozen.json',
        fitted_files=fitted_files, source_manifest=manifest, partitions=partitions,
        canonical=all_canonical_scores(case, drawings), output_scores=scores, output_summary=output,
        foreground_summary=_summary(foreground_scores), motion=motion, worst=worst,
        conditional_recovery_accepted=bool(accepted), video_generated=bool(video),
        limitations=['Clean background, visibility, drawing identities and source geometry are supplied.',
            'Only exact integer geometry is evaluated, not browser performance or automatic anime decomposition.',
            'Channel weighting does not impose a spatial prior or restore the original grain.',
            'The positive covariance floor is a declared model-error allowance, not measured exact chroma.',
            'Original unweighted support/rank remain unchanged; unknown pixels remain in every score.',
            'Grey-only background changes can remain aligned with shared grain and leave alpha ambiguous.'])
    if compare_archives and presentation['fixture'] == 'original':
        report['archived_comparisons'] = archived_comparisons(report, 'clean' if case.noise_sigma == 0 else 'grain')
    elif presentation['fixture'] == 'entry':
        report['archived_comparisons_skipped'] = 'Historical original-scene archives use different source placement.'
    if video:
        report['exports'], report['previews'] = export_video(case, out, drawings, manifest)
    report['seconds'] = time.perf_counter() - start
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', choices=('clean', 'grain'), action='append')
    parser.add_argument('--fixture', choices=('original', 'entry'), default='original')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('use a new output directory')
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in PRODUCERS}
    for name in PRODUCERS:
        destination = args.out / 'producers' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    report = dict(status='running', fixture=args.fixture, code_sha256=hashes, cases={})
    try:
        for name in args.case or ('clean', 'grain'):
            factory = make_hd_entry_case if args.fixture == 'entry' else make_hd_drawing_case
            case = factory(noise_sigma=0. if name == 'clean' else 1.7)
            result = run_case(case, args.out / name, video=args.video,
                              compare_archives=args.fixture == 'original')
            report['cases'][name] = dict(output=result['output_summary'], foreground=result['foreground_summary'],
                heldout_clean=result['partitions']['heldout']['clean_summary'],
                conditional_recovery_accepted=result['conditional_recovery_accepted'])
            print(json.dumps(dict(case=name, **report['cases'][name])), flush=True)
        if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest for name, digest in hashes.items()):
            raise RuntimeError('producer changed during covariance benchmark')
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
