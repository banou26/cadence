"""FULL-INPUT REFIT of the frozen entry scene, not held-out source validation.

All49 source RGB observations enter unchanged calibration and covariance GLS.
The historical37/12 fixture partition remains untouched. Target oracle images
and midpoint scores are read only after fitted arrays/calibration are frozen.
"""
from dataclasses import asdict
from fractions import Fraction
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.covariance_integer_drawing import CovarianceIntegerConfig
from cadence.inverse_drawing import InverseConfig
from eval.hd_entry_fixture import make_hd_entry_case
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_decomposition import reconstruction_score
from probes.probe_hd_covariance_recovery import PRODUCERS as BASE_PRODUCERS, all_canonical_scores, fit_training
from probes.probe_hd_drawing import _observation_hash, _pair, _region_score, _rgb8, _summary, composite_drawing, sample_track


PRODUCERS = ('probes/probe_v8_full_input_covariance.py', *BASE_PRODUCERS)


class FullInputObservations:
    """Fit-only source adapter; no target truth or fixture noise scalar API."""

    def __init__(self, case):
        self._case = case
        self.source_ids = tuple(case.source_ids)
        self.training_source_ids = self.source_ids
        self.heldout_source_ids = ()
        self.drawing_ids = tuple(case.drawing_ids)
        self.local_shape = tuple(case.local_shape)

    def drawing_id_at_source(self, source_id):
        return self._case.drawing_id_at_source(source_id)

    def source_observation(self, source_id):
        return self._case.source_observation(source_id)

    def input_observations(self, identity):
        if identity not in self.drawing_ids:
            raise ValueError('unknown drawing identity')
        for index in self.source_ids:
            if self.drawing_id_at_source(index) == identity:
                yield self.source_observation(index)


def _hash_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_video(case, out, drawings, manifest):
    matrices = np.stack([case.source_local_to_screen(i) for i in case.source_ids])
    identities = tuple(case.drawing_id_at_source(i) for i in case.source_ids)
    expected = {row['source_id']: row['sha256'] for row in manifest}
    result = CheckedVideo(out / 'result-rgb8.mp4', case.screen_shape, rate=60, expected_frames=121)
    comparison = CheckedVideo(out / 'comparison-rgb8.mp4',
        (case.screen_shape[0] + 48, case.screen_shape[1] * 2), rate=60, expected_frames=121)
    previous = None
    with result, comparison:
        for index in range(121):
            track = sample_track(matrices, identities, index, source_rate=case.source_fps)
            time_value = float(Fraction(index, 60))
            background = case.truth.background_at(time_value)
            front_p, front_a = case.truth._occluder
            pixels, supported = composite_drawing(drawings[track.drawing_id], track.matrix,
                                                  background, front_p, front_a)
            if previous != track.source_index:
                previous = track.source_index
                observation = case.source_observation(previous)
                if _observation_hash(observation) != expected[previous]:
                    raise RuntimeError('source changed between scoring and presentation')
                source_pixels = _rgb8(observation.image)
            pixels = _rgb8(pixels)
            pixels[~supported] = [25, 25, 255]
            result.write(pixels)
            comparison.write(_pair(source_pixels, pixels,
                'Original source: 24 fps | HD offscreen entry',
                'FULL-INPUT REFIT: 60 fps | all49 source RGB | grain not restored | unknown red'))
    exports = dict(result=result.report, comparison=comparison.report)
    previews = {name: compatible_preview(out / f'{name}-rgb8.mp4', out / f'{name}-preview.mp4') for name in exports}
    return exports, previews


def historical_ablation(report, case_name):
    path = ROOT / 'work/decomposition-v7/entry-covariance-review' / case_name / 'report.json'
    if not path.exists():
        return dict(available=False, path=str(path))
    previous = json.loads(path.read_text())
    current_hashes = {row['source_id']: row['sha256'] for row in report['source_manifest']}
    prior_hashes = {row['source_id']: row['sha256'] for row in previous['source_manifest']}
    return dict(available=True, path=str(path), report_sha256=_hash_file(path),
        interpretation='information ablation:49 fitting/calibration inputs versus historical37, not same-input method improvement',
        same_source_hashes=current_hashes == prior_hashes,
        same_solver_settings=(report['config'] == previous['config']
                              and report['covariance_config'] == previous['covariance_config']),
        historical_fit_source_ids=previous['partitions']['training']['source_ids'],
        historical_heldout_source_ids=previous['partitions']['heldout']['source_ids'],
        historical_output=previous['output_summary'], historical_foreground=previous['foreground_summary'],
        historical_canonical=previous['canonical'],
        historical_partitions_unchanged=True)


def run_case(case, out, *, video=False, compare_historical=False):
    out.mkdir()
    start = time.perf_counter()
    config, covariance_config = InverseConfig(), CovarianceIntegerConfig()
    inputs = FullInputObservations(case)
    drawings, fingerprints, calibration = fit_training(inputs, config, covariance_config)
    if set(fingerprints) != set(case.source_ids):
        raise RuntimeError('full-input fit did not consume every original source')
    frozen = dict(scope='FULL-INPUT REFIT; all available source RGB; no held-out source partition',
        config=asdict(config), covariance_config=asdict(covariance_config), calibration=calibration,
        fit_source_ids=list(inputs.source_ids), heldout_source_ids=[],
        original_fixture_training_source_ids=list(case.training_source_ids),
        original_fixture_heldout_source_ids=list(case.heldout_source_ids),
        source_sha256=fingerprints, drawings={identity: drawing.report for identity, drawing in drawings.items()})
    fitted_files = {}
    for identity, drawing in drawings.items():
        path = out / f'drawing-{identity}.npz'
        np.savez_compressed(path, premultiplied=drawing.premultiplied, alpha=drawing.alpha,
            supported=drawing.supported, observation_count=drawing.observation_count,
            information_ratio=drawing.information_ratio)
        fitted_files[identity] = dict(path=path.name, sha256=_hash_file(path))
    frozen['fitted_files'] = fitted_files
    freeze_path = out / 'fit-frozen.json'
    freeze_path.write_text(json.dumps(frozen, indent=2, allow_nan=False) + '\n')
    freeze_hash = _hash_file(freeze_path)

    # Every parameter and fitted pixel is fixed before source/midpoint oracle checks.
    tolerance, measured_tolerance = (.01, .01) if case.noise_sigma == 0 else (4., 12.)
    source_scores = dict(clean=[], measurement=[], foreground=[])
    manifest = []
    for source_id in case.source_ids:
        observation = case.source_observation(source_id)
        digest = _observation_hash(observation)
        if digest != fingerprints[source_id]:
            raise RuntimeError('original source changed after full-input fit')
        manifest.append(dict(source_id=source_id, drawing_id=observation.drawing_id, sha256=digest))
        context = case.truth.layers_at(observation.time)
        predicted, supported = composite_drawing(drawings[observation.drawing_id], observation.local_to_screen,
            observation.background, context.occluder_premultiplied, context.occluder_alpha)
        reference = case.truth.render(observation.time)
        source_scores['clean'].append(reconstruction_score(reference, predicted, supported, tolerance=tolerance))
        source_scores['measurement'].append(reconstruction_score(observation.image, predicted, supported,
                                                                  tolerance=measured_tolerance))
        source_scores['foreground'].append(_region_score(reference, predicted, supported,
            (context.target_alpha > 0) & (context.occluder_alpha < 1), tolerance))
    partitions = dict(input=dict(status='all_source_inputs_in_sample', source_ids=list(case.source_ids),
        **source_scores, **{f'{key}_summary': _summary(values) for key, values in source_scores.items()}),
        heldout=dict(status='not_applicable_full_input_refit', source_ids=[], clean_summary=None,
                     measurement_summary=None, foreground_summary=None))
    matrices = np.stack([case.source_local_to_screen(i) for i in case.source_ids])
    identities = tuple(case.drawing_id_at_source(i) for i in case.source_ids)
    scores, foreground, motion, worst = [], [], [], None
    for index in range(121):
        time_value = float(Fraction(index, 60))
        track = sample_track(matrices, identities, index, source_rate=case.source_fps)
        context = case.truth.layers_at(time_value)
        if context.drawing_id != track.drawing_id or not np.array_equal(context.local_to_screen, track.matrix):
            raise RuntimeError('source-driven geometry/art disagrees with independent oracle')
        predicted, supported = composite_drawing(drawings[track.drawing_id], track.matrix,
            context.background, context.occluder_premultiplied, context.occluder_alpha)
        reference = case.truth.render(time_value)
        score = reconstruction_score(reference, predicted, supported, tolerance=tolerance)
        scores.append(score)
        foreground.append(_region_score(reference, predicted, supported,
            (context.target_alpha > 0) & (context.occluder_alpha < 1), tolerance))
        motion.append(dict(output_index=index, time=time_value, source_index=track.source_index,
                           drawing_id=track.drawing_id, translation=track.matrix[:2, 2].tolist()))
        if worst is None or score['maximum_known_error'] > worst['maximum_error']:
            error = np.abs(predicted-reference).max(axis=2)
            y, x = np.unravel_index(np.argmax(np.where(supported, error, -1)), case.screen_shape)
            worst = dict(output_index=index, source_index=track.source_index,
                maximum_error=score['maximum_known_error'], x=int(x), y=int(y))
            cv2.imwrite(str(out / 'worst-result.png'), _rgb8(predicted))
            cv2.imwrite(str(out / 'worst-error-x8.png'), _rgb8(np.repeat(error[..., None], 3, axis=2) * 8))
        if index % 30 == 0:
            print(json.dumps(dict(stage='full_input_oracle_evaluation', output=index)), flush=True)
    output = _summary(scores)
    accepted = (all(d.report['solver']['converged'] and d.report['global_observability']['status'] == 'full_rank'
                    for d in drawings.values()) and output['all_frames_accepted']
                and all(partitions['input'][f'{key}_summary']['all_frames_accepted'] for key in ('clean', 'measurement')))
    report = dict(status='complete', scope='FULL-INPUT REFIT; conditional supplied-context fixture, not held-out validation',
        fixture='entry', case_name=case.name, native_shape=list(case.screen_shape), local_shape=list(case.local_shape),
        source_fps=case.source_fps, duration=case.duration, context_provenance=case.context_provenance,
        exposure_rule=case.exposure_rule, query_rounding=case.query_rounding,
        noise_sigma=case.noise_sigma, config=asdict(config), covariance_config=asdict(covariance_config),
        fit_file=freeze_path.name, fit_file_sha256=freeze_hash, fitted_files=fitted_files,
        source_manifest=manifest, partitions=partitions, canonical=all_canonical_scores(case, drawings),
        output_scores=scores, output_summary=output, foreground_summary=_summary(foreground), motion=motion, worst=worst,
        conditional_full_input_reconstruction_accepted=bool(accepted), heldout_validation_performed=False,
        supplied_layer_crop_used=False, video_generated=bool(video),
        limitations=[
            'All49 source RGB observations enter calibration and fitting; there are no held-out source observations.',
            'The original37/12 fixture split and its archived results remain untouched.',
            'Background, visibility, identity, finite canvas and integer geometry are supplied controls.',
            'No target alpha, clean foreground, direct truth grain or intermediate-time oracle image enters fitting.',
            'Noise covariance is recalibrated from49 input frames with unchanged settings, not held fixed to37-frame estimates.',
            'Oracle source and121-frame checks are evaluation only, after fitted arrays freeze.',
            'This comparison changes available input information; it is not a same-input algorithm improvement.',
            'Original grain is not restored, and conditional fixture acceptance would not prove general anime recovery.'])
    if compare_historical:
        report['historical_information_ablation'] = historical_ablation(report, 'clean' if case.noise_sigma == 0 else 'grain')
    if video:
        report['exports'], report['previews'] = export_video(case, out, drawings, manifest)
    if _hash_file(freeze_path) != freeze_hash or any(_hash_file(out / item['path']) != item['sha256']
                                                   for item in fitted_files.values()):
        raise RuntimeError('fitted artifacts changed after pre-oracle freeze')
    report['seconds'] = time.perf_counter() - start
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--case', choices=('clean', 'grain'), action='append')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('use a new output directory')
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    hashes = {}
    for name in PRODUCERS:
        content = (ROOT / name).read_bytes()
        hashes[name] = hashlib.sha256(content).hexdigest()
        destination = args.out / 'producers' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    status = dict(status='running', scope='FULL-INPUT REFIT, not held-out source validation', code_sha256=hashes, cases={})
    try:
        for name in args.case or ('clean', 'grain'):
            case = make_hd_entry_case(noise_sigma=0. if name == 'clean' else 1.7)
            report = run_case(case, args.out / name, video=args.video, compare_historical=True)
            status['cases'][name] = dict(output=report['output_summary'], foreground=report['foreground_summary'],
                conditional_full_input_reconstruction_accepted=report['conditional_full_input_reconstruction_accepted'])
            print(json.dumps(dict(case=name, **status['cases'][name])), flush=True)
        if any(_hash_file(ROOT / name) != digest for name, digest in hashes.items()):
            raise RuntimeError('producer changed during full-input covariance refit')
        status['status'] = 'complete'
    except BaseException as error:
        status.update(status='failed', error=str(error))
        raise
    finally:
        (args.out / 'report.json').write_text(json.dumps(status, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
