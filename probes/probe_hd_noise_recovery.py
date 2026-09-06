"""Separate, training-only priors on the unchanged native-HD drawing fixture.

This experiment does not recover layer tracks/backgrounds from anime, restore
grain, or certify inferred transparency. Old producers and results are untouched.
"""
import argparse
from dataclasses import asdict, replace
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
from cadence.inverse_drawing import CompositeObservation, InverseConfig, _readonly
from cadence.integer_drawing import fit_integer_drawing
from cadence.material_support import infer_material_support
from cadence.noise_calibration import calibrate_noise
from eval.hd_drawing_fixture import make_hd_drawing_case
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_decomposition import reconstruction_score
from probes.probe_hd_drawing import (
    _observation_hash, _pair, _region_score, _rgb8, _summary,
    composite_drawing, sample_track,
)


class TrainingStream:
    """Validate and fingerprint every consumed training pass before evaluation."""

    def __init__(self, case):
        self.case, self.fingerprints = case, {}
        training, heldout = set(case.training_source_ids), set(case.heldout_source_ids)
        if (training & heldout or not training or len(training) != len(case.training_source_ids)
                or len(heldout) != len(case.heldout_source_ids)
                or training | heldout != set(case.source_ids)
                or len(set(case.source_ids)) != len(case.source_ids)):
            raise ValueError('distinct training IDs and disjoint holdout must partition all sources')
        self.training = training

    def observations(self, identity=None):
        expected = {index for index in self.training
                    if identity is None or self.case.drawing_id_at_source(index) == identity}
        seen = set()
        if identity is None:
            values = (self.case.source_observation(index) for index in sorted(expected))
        else:
            values = self.case.input_observations(identity)
        for observation in values:
            index = observation.source_id
            if (index not in expected or index in seen
                    or observation.drawing_id != self.case.drawing_id_at_source(index)):
                raise ValueError('nontraining, duplicate or mismatched drawing observation')
            fingerprint = _observation_hash(observation)
            if index in self.fingerprints and fingerprint != self.fingerprints[index]:
                raise ValueError('training pixels or metadata changed between passes')
            self.fingerprints[index] = fingerprint
            seen.add(index)
            yield CompositeObservation(**vars(observation))
        if seen != expected:
            raise ValueError('incomplete training observation pass')


def apply_material_support(drawing, proposal):
    """Apply the frozen support-only treatment without changing scored coverage."""
    if proposal.inferred_transparent.shape != drawing.alpha.shape:
        raise ValueError('proposal and canonical drawing shape differ')
    pixels, alpha = drawing.premultiplied.copy(), drawing.alpha.copy()
    pixels[proposal.inferred_transparent] = 0
    alpha[proposal.inferred_transparent] = 0
    report = dict(drawing.report, treatment='training-only inferred transparent support',
                  baseline_fit_statistics_unchanged=True, support_proposal=proposal.report,
                  fit_statistic_scope='Solver residuals describe the baseline, not post-treatment pixels.')
    return replace(drawing, premultiplied=_readonly(pixels), alpha=_readonly(alpha), report=report)


def fit_treatment(case, method, config):
    """Complete every model/parameter decision before accessing evaluation truth."""
    if method not in ('support', 'spatial', 'preconditioned'):
        raise ValueError('unknown independent treatment')
    stream = TrainingStream(case)
    calibration = calibrate_noise(stream.observations()) if method != 'support' else None
    if calibration is not None and not calibration.reliable:
        raise ValueError('insufficient training-only noise calibration')
    drawings = {}
    for identity in case.drawing_ids:
        if method == 'support':
            drawing = fit_integer_drawing(stream.observations(identity), case.local_shape,
                                          config=config, outside_known=True)
            proposal = infer_material_support(stream.observations(identity), case.local_shape)
            drawing = apply_material_support(drawing, proposal)
        elif method == 'spatial':
            from cadence.spatial_integer_drawing import fit_spatial_integer_drawing
            drawing = fit_spatial_integer_drawing(stream.observations(identity), case.local_shape,
                config=config, noise_calibration=calibration, outside_known=True)
        else:
            from cadence.preconditioned_integer_drawing import fit_preconditioned_integer_drawing
            drawing = fit_preconditioned_integer_drawing(stream.observations(identity), case.local_shape,
                config=config, noise_calibration=calibration, outside_known=True)
        drawings[identity] = drawing
        print(json.dumps(dict(stage='fit', method=method, drawing=identity,
                              solver=drawing.report['solver'])), flush=True)
    if set(stream.fingerprints) != stream.training:
        raise ValueError('not every training observation was consumed')
    return drawings, stream.fingerprints, calibration.summary() if calibration is not None else None


def canonical_scores(case, drawings):
    """Evaluation only; retain transparent, fractional, opaque and thin regions."""
    reports = {}
    for identity, drawing in drawings.items():
        alpha, pixels = case.truth.alpha[identity], case.truth.premultiplied[identity]
        masks = dict(transparent=alpha == 0, fractional=(alpha > 0) & (alpha < 1),
                     opaque=alpha == 1, thin=case.truth.thin_appendage[identity])
        reports[identity] = {}
        for name, mask in masks.items():
            selected = mask & drawing.supported
            errors = np.abs(drawing.alpha[selected] - alpha[selected])
            reports[identity][name] = dict(pixels=int(mask.sum()), supported=int(selected.sum()),
                unknown=int((mask & ~drawing.supported).sum()),
                alpha_max=float(errors.max()) if errors.size else None,
                alpha_mean=float(errors.mean()) if errors.size else None,
                maximum_premultiplied_error=float(np.abs(drawing.premultiplied[selected] - pixels[selected]).max())
                    if selected.any() else None,
                incorrectly_zero_alpha=int((selected & (alpha > 0) & (drawing.alpha == 0)).sum()))
    return reports


def accepted_recovery(drawings, output_scores, partitions):
    """Keep numerical data-rank, solve completion and full-image checks separate."""
    return (all(d.report['solver']['converged']
                and d.report['global_observability']['status'] == 'full_rank' for d in drawings.values())
            and _summary(output_scores)['all_frames_accepted']
            and all(partition[f'{key}_summary']['all_frames_accepted'] for partition in partitions.values()
                    for key in ('clean', 'measurement')))


def run_case(case, out, *, method, config, noise_sigma, video=True):
    out.mkdir()
    start = time.perf_counter()
    drawings, fingerprints, calibration = fit_treatment(case, method, config)
    frozen = dict(method=method, config=asdict(config), training_sha256=fingerprints,
                  calibration=calibration, drawings={key: value.report for key, value in drawings.items()})
    (out / 'training-frozen.json').write_text(json.dumps(frozen, indent=2, allow_nan=False) + '\n')
    for name, drawing in drawings.items():
        np.savez_compressed(out / f'drawing-{name}.npz', premultiplied=drawing.premultiplied,
                            alpha=drawing.alpha, supported=drawing.supported,
                            observation_count=drawing.observation_count,
                            information_ratio=drawing.information_ratio)
    shape = case.screen_shape
    matrices = np.stack([case.source_local_to_screen(index) for index in case.source_ids])
    identities = tuple(case.drawing_id_at_source(index) for index in case.source_ids)
    output_count = int(Fraction(len(case.source_ids) - 1) * 60 / Fraction(str(case.source_fps))) + 1
    tolerance, measurement_tolerance = (.01, .01) if noise_sigma == 0 else (4., 12.)
    partitions = {name: dict(source_ids=[], clean=[], measurement=[], foreground=[])
                  for name in ('training', 'heldout')}
    manifest = []
    for index in case.source_ids:
        observation = case.source_observation(index)
        fingerprint = _observation_hash(observation)
        if index in fingerprints and fingerprint != fingerprints[index]:
            raise RuntimeError('regenerated source differs from fitted training input')
        manifest.append(dict(source_id=index, drawing_id=observation.drawing_id, sha256=fingerprint))
        context = case.truth.layers_at(observation.time)
        predicted, supported = composite_drawing(drawings[observation.drawing_id], observation.local_to_screen,
            observation.background, context.occluder_premultiplied, context.occluder_alpha)
        truth = case.truth.render(observation.time)
        partition = partitions['training' if index in fingerprints else 'heldout']
        partition['source_ids'].append(index)
        partition['clean'].append(reconstruction_score(truth, predicted, supported, tolerance=tolerance))
        partition['measurement'].append(reconstruction_score(observation.image, predicted, supported,
                                                              tolerance=measurement_tolerance))
        partition['foreground'].append(_region_score(truth, predicted, supported,
            (context.target_alpha > 0) & (context.occluder_alpha < 1), tolerance))
    for partition in partitions.values():
        for key in ('clean', 'measurement', 'foreground'):
            partition[f'{key}_summary'] = _summary(partition[key])
    output_scores, foreground_scores, motion, worst = [], [], [], None
    for index in range(output_count):
        timestamp = float(Fraction(index, 60))
        track = sample_track(matrices, identities, index, source_rate=case.source_fps)
        context = case.truth.layers_at(timestamp)
        if context.drawing_id != track.drawing_id or not np.array_equal(context.local_to_screen, track.matrix):
            raise RuntimeError('rounded source track disagrees with independently rendered evaluation geometry')
        predicted, supported = composite_drawing(drawings[track.drawing_id], track.matrix, context.background,
            context.occluder_premultiplied, context.occluder_alpha)
        truth = case.truth.render(timestamp)
        score = reconstruction_score(truth, predicted, supported, tolerance=tolerance)
        output_scores.append(score)
        foreground_scores.append(_region_score(truth, predicted, supported,
            (context.target_alpha > 0) & (context.occluder_alpha < 1), tolerance))
        motion.append(dict(output_index=index, source_index=track.source_index, drawing_id=track.drawing_id,
                           translation=track.matrix[:2, 2].tolist()))
        if worst is None or score['maximum_known_error'] > worst['maximum_error']:
            error = np.abs(predicted - truth).max(axis=2)
            y, x = np.unravel_index(np.argmax(np.where(supported, error, -1)), shape)
            worst = dict(output_index=index, maximum_error=score['maximum_known_error'], x=int(x), y=int(y))
            cv2.imwrite(str(out / 'worst-result.png'), _rgb8(predicted))
            cv2.imwrite(str(out / 'worst-error-x8.png'), _rgb8(np.repeat(error[..., None], 3, axis=2) * 8))
            np.savez_compressed(out / 'worst.npz', prediction=predicted, reference=truth, supported=supported)
        if index % 30 == 0:
            print(json.dumps(dict(stage='score', method=method, output=index)), flush=True)
    report = dict(scope='Unchanged HD whole-pixel supplied-layer recovery; explicit independent prior',
        method=method, config=asdict(config), noise_sigma=noise_sigma, source_manifest=manifest,
        native_shape=list(shape), training_file='training-frozen.json', canonical=canonical_scores(case, drawings),
        partitions=partitions, output_scores=output_scores, output_summary=_summary(output_scores),
        foreground_summary=_summary(foreground_scores), worst=worst, motion=motion,
        accepted=accepted_recovery(drawings, output_scores, partitions),
        limitations=['Drawing IDs, source transforms, clean backgrounds and visibility remain supplied controls.',
            'Priors are assumptions, not proof of original alpha or unseen artwork.',
            'Support and tolerance denominators are unchanged; unknown pixels are not silently dropped.',
            'Grain statistics are measured for analysis, but original grain is not yet restored to output.',
            'Native integer translation only; no rotation, scale, skew or fractional-motion quality claim.'])
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if video:
        exports = {}
        result = CheckedVideo(out / 'result-rgb8.mp4', shape, rate=60, expected_frames=output_count)
        comparison = CheckedVideo(out / 'comparison-rgb8.mp4', (shape[0] + 48, shape[1] * 2),
                                   rate=60, expected_frames=output_count)
        donor_index, donor = None, None
        with result, comparison:
            for index in range(output_count):
                track = sample_track(matrices, identities, index, source_rate=case.source_fps)
                context = case.truth.layers_at(float(Fraction(index, 60)))
                predicted, supported = composite_drawing(drawings[track.drawing_id], track.matrix, context.background,
                    context.occluder_premultiplied, context.occluder_alpha)
                if donor_index != track.source_index:
                    donor_index = track.source_index
                    observation = case.source_observation(donor_index)
                    if _observation_hash(observation) != manifest[donor_index]['sha256']:
                        raise RuntimeError('video source differs from evaluated observation')
                    donor = _rgb8(observation.image)
                diagnostic = _rgb8(predicted)
                diagnostic[~supported] = [25, 25, 255]
                panel = _pair(donor, diagnostic,
                    f'Source: {case.source_fps:g} fps | native {shape[1]}x{shape[0]}',
                    f'{method.capitalize()} prior: 60 fps | whole-pixel positions | grain not restored | unknown red')
                result.write(diagnostic)
                comparison.write(panel)
                if index in (31, 60):
                    cv2.imwrite(str(out / f'comparison-{index:03d}.png'), panel)
                if index % 30 == 0:
                    print(json.dumps(dict(stage='video', method=method, output=index)), flush=True)
        exports.update(result=result.report, comparison=comparison.report)
        report['exports'] = exports
        report['previews'] = {name: compatible_preview(out / f'{name}-rgb8.mp4', out / f'{name}-preview.mp4')
                              for name in ('result', 'comparison')}
    report['seconds'] = time.perf_counter() - start
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--method', choices=('support', 'spatial', 'preconditioned'), required=True)
    parser.add_argument('--case', choices=('clean', 'grain'), action='append')
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('use a new output directory')
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    code = ['cadence/integer_drawing.py', 'cadence/inverse_drawing.py', 'cadence/drawing_recovery.py',
            'cadence/inverse_observability.py', 'cadence/sampling_operator.py', 'cadence/material_support.py',
            'cadence/noise_calibration.py', 'eval/hd_drawing_fixture.py', 'eval/inverse_drawing_fixture.py',
            'eval/decomposition_fixture.py', 'probes/probe_hd_drawing.py', 'probes/probe_hd_noise_recovery.py',
            'probes/hd_video.py', 'probes/probe_decomposition.py', 'tools/playback.py']
    if args.method in ('spatial', 'preconditioned'):
        code.append('cadence/spatial_integer_drawing.py')
    if args.method == 'preconditioned':
        code.append('cadence/preconditioned_integer_drawing.py')
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in code}
    for name in code:
        target = args.out / 'producers' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    report = dict(status='running', code_sha256=hashes, method=args.method, cases={})
    try:
        for name in args.case or ('clean', 'grain'):
            sigma = 0. if name == 'clean' else 1.7
            result = run_case(make_hd_drawing_case(noise_sigma=sigma), args.out / name,
                method=args.method, config=InverseConfig(), noise_sigma=sigma, video=not args.no_video)
            report['cases'][name] = dict(output=result['output_summary'], foreground=result['foreground_summary'],
                                         accepted=result['accepted'])
        if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest for name, digest in hashes.items()):
            raise RuntimeError('producer changed during experiment')
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
