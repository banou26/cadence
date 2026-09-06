"""Controlled inverse-drawing recovery with held-out sources and 60fps queries.

Background plates, occlusion, drawing identity and all query transforms are
supplied controls. This tests canonical signal recovery, not native layer
discovery, motion inference, or final grain restoration.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.inverse_drawing import CompositeObservation, InverseConfig, fit_drawing
from eval.inverse_drawing_fixture import make_inverse_drawing_suite
from probes.probe_cel_motion import _video
from probes.probe_decomposition import reconstruction_score


def fit_partition(partition, config):
    """Accept the training partition only; neither holdout nor oracle is reachable here."""
    groups = {}
    for obs in partition.observations:
        groups.setdefault(obs.drawing_id, []).append(CompositeObservation(**vars(obs)))
    return {name: fit_drawing(group, partition.local_shape, config=config, outside_known=True)
            for name, group in groups.items()}


def evaluate_sample(drawing, context):
    """Evaluate a supplied query placement/context without using target oracle pixels."""
    sample = drawing.render(context.local_to_screen, context.background.shape[:2], require_complete=False)
    prediction = sample.premultiplied + (1 - sample.alpha[..., None]) * context.background
    prediction = (context.occluder_premultiplied
                  + (1 - context.occluder_alpha[..., None]) * prediction)
    support = sample.supported | (context.occluder_alpha == 1)
    return prediction, support


def _summary(scores):
    known = sum(score['known_pixels'] for score in scores)
    return dict(frames=len(scores), pixels=sum(score['pixels'] for score in scores),
                known_pixels=known, unknown_pixels=sum(score['unknown_pixels'] for score in scores),
                maximum_known_error=max((score['maximum_known_error'] for score in scores
                                         if score['maximum_known_error'] is not None), default=None),
                mean_known_error=(sum(score['mean_known_error'] * score['known_pixels']
                                     for score in scores if score['known_pixels']) / known if known else None),
                pixels_over_tolerance=sum(score['pixels_over_tolerance'] for score in scores),
                all_frames_accepted=all(score['within_declared_tolerance'] for score in scores))


def _tile(image, label):
    tile = cv2.resize(np.clip(np.rint(image), 0, 255).astype(np.uint8), None,
                      fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    tile = cv2.copyMakeBorder(tile, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(tile, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .45, (235, 235, 235), 1, cv2.LINE_AA)
    return tile


def run_case(case, out, config):
    """Solve before opening held-out observations, then measure every evaluation pixel."""
    start = time.perf_counter()
    drawings = fit_partition(case.recovery_input, config)
    reports = {}
    for name, drawing in drawings.items():
        np.savez_compressed(out / f'drawing-{name}.npz', premultiplied=drawing.premultiplied,
                            alpha=drawing.alpha, supported=drawing.supported,
                            observation_count=drawing.observation_count,
                            information_ratio=drawing.information_ratio)
        reports[name] = drawing.report
        print(json.dumps(dict(case=case.name, drawing=name, seconds=time.perf_counter() - start,
                              solver=drawing.report['solver'], supported=int(drawing.supported.sum()))), flush=True)
    partitions = {}
    for label, partition in (('training', case.recovery_input), ('heldout', case.heldout)):
        measured, clean = [], []
        for obs in partition.observations:
            context = case.truth.layers_at(obs.time)
            predicted, support = evaluate_sample(drawings[obs.drawing_id], context)
            measured.append(reconstruction_score(obs.image, predicted, support,
                                                  tolerance=.01 if case.truth.noise_sigma == 0 else 12.))
            clean.append(reconstruction_score(case.truth.render(obs.time), predicted, support,
                                               tolerance=.01 if case.truth.noise_sigma == 0 else 4.))
        partitions[label] = dict(source_ids=list(partition.source_ids), measurement=measured,
                                  clean_reference=clean, measurement_summary=_summary(measured),
                                  clean_reference_summary=_summary(clean))
    all_observations = sorted(case.recovery_input.observations + case.heldout.observations,
                              key=lambda obs: obs.source_id)
    np.savez_compressed(out / 'observations.npz',
                        source_ids=np.array([obs.source_id for obs in all_observations]),
                        times=np.array([obs.time for obs in all_observations]),
                        drawing_ids=np.array([obs.drawing_id for obs in all_observations]),
                        image=np.stack([obs.image for obs in all_observations]),
                        background=np.stack([obs.background for obs in all_observations]),
                        unoccluded=np.stack([obs.unoccluded for obs in all_observations]),
                        local_to_screen=np.stack([obs.local_to_screen for obs in all_observations]))
    latent = {}
    for name, drawing in drawings.items():
        thin, translucent = case.truth.thin_appendage[name], case.truth.translucent[name]
        never = case.truth.never_observed_foreground[name]
        alpha_error = np.abs(drawing.alpha - case.truth.alpha[name])
        color_error = np.abs(drawing.premultiplied - case.truth.premultiplied[name]).max(axis=2)
        latent[name] = dict(never_observed_falsely_supported=int((never & drawing.supported).sum()),
                            supported_thin_pixels=int((thin & drawing.supported).sum()), thin_pixels=int(thin.sum()),
                            supported_translucent_pixels=int((translucent & drawing.supported).sum()),
                            translucent_pixels=int(translucent.sum()),
                            maximum_supported_alpha_error=float(alpha_error[drawing.supported].max())
                                if drawing.supported.any() else None,
                            maximum_supported_color_error=float(color_error[drawing.supported].max())
                                if drawing.supported.any() else None)
    output_scores, panels = [], []
    for index in range(121):
        timestamp = index / 60
        context = case.truth.layers_at(timestamp)
        predicted, supported = evaluate_sample(drawings[context.drawing_id], context)
        truth = case.truth.render(timestamp)
        output_scores.append(reconstruction_score(truth, predicted, supported,
                                                  tolerance=.01 if case.truth.noise_sigma == 0 else 4.))
        source_index = max(i for i, obs in enumerate(all_observations) if obs.time <= timestamp)
        diagnostic = predicted.copy()
        diagnostic[~supported] = [25, 25, 255]
        error = np.repeat(np.abs(predicted - truth).max(axis=2)[..., None], 3, axis=2) * 8
        error[~supported] = [25, 25, 255]
        top = np.concatenate((_tile(all_observations[source_index].image, 'Original observations: 24 fps'),
                              _tile(diagnostic, 'Recovered signal: 60 fps; unknown red')), axis=1)
        bottom = np.concatenate((_tile(truth, 'Independent clean reference: 60 fps'),
                                 _tile(error, 'Absolute signal error x8; unknown red')), axis=1)
        panel = cv2.copyMakeBorder(np.concatenate((top, bottom), axis=0), 52, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(panel, f'{case.name} | t={timestamp:.2f}s', (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(panel, 'Supplied geometry/context; grain restoration not included', (8, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, .48, (210, 210, 210), 1, cv2.LINE_AA)
        panels.append(panel)
        if index in (0, 27, 60, 90, 120):
            cv2.imwrite(str(out / f'comparison-{index:03d}.png'), panel)
    report = dict(name=case.name, fitting_seconds=time.perf_counter() - start,
                   drawings=reports, partitions=partitions, latent_evaluation=latent,
                   output_reconstruction=output_scores, output_summary=_summary(output_scores),
                   conditional_recovery_accepted=(
                       all(r['solver']['converged'] and r['global_observability']['status'] == 'full_rank'
                           for r in reports.values())
                       and all(p['measurement_summary']['all_frames_accepted']
                               and p['clean_reference_summary']['all_frames_accepted']
                               for p in partitions.values())
                       and _summary(output_scores)['all_frames_accepted']),
                   holdout_rule=case.holdout_rule,
                   query_geometry='supplied exact query transforms, not estimated/interpolated motion',
                   context_provenance=case.recovery_input.context_provenance,
                   grain_policy='original noisy observations archived; recovered signal export has no grain restoration',
                   quality_status='diagnostic; full native decomposition not tested')
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report, panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', choices=('integer_exact', 'subpixel_rotation', 'correlated_noise',
                                          'subpixel_rotation_noise', 'constant_background_ambiguity'),
                        action='append')
    parser.add_argument('--iterations', type=int, default=1000)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('use a new output directory')
    config = InverseConfig(iterations=args.iterations)
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    code = ['cadence/inverse_drawing.py', 'cadence/sampling_operator.py', 'cadence/drawing_recovery.py',
            'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py',
            'probes/probe_inverse_drawing.py', 'probes/probe_decomposition.py',
            'probes/probe_cel_motion.py', 'tools/playback.py']
    if (ROOT / 'cadence/inverse_observability.py').exists():
        code.append('cadence/inverse_observability.py')
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in code}
    for name in code:
        destination = args.out / 'producers' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    report = dict(status='running', config=asdict(config), code_sha256=hashes)
    try:
        reports, panels = [], []
        for case in make_inverse_drawing_suite():
            if args.case and case.name not in args.case:
                continue
            folder = args.out / case.name
            folder.mkdir()
            result, frames = run_case(case, folder, config)
            reports.append(dict(name=case.name, output=result['output_summary'],
                                heldout=result['partitions']['heldout']['measurement_summary'],
                                conditional_recovery_accepted=result['conditional_recovery_accepted'],
                                drawing_status={name: dict(converged=drawing['solver']['converged'],
                                                           observability=drawing['global_observability']['status'])
                                                for name, drawing in result['drawings'].items()}))
            panels.extend(frames)
        export = _video(args.out / 'comparison-rgb8.mp4', panels, 60)
        preview = args.out / 'comparison-preview.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(args.out / 'comparison-rgb8.mp4'),
                        '-an', '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p',
                        '-threads', '2', '-movflags', '+faststart', str(preview)], check=True)
        if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest for name, digest in hashes.items()):
            raise RuntimeError('bound producer changed during the experiment')
        report.update(status='complete', scope='conditional canonical drawing recovery, not native anime interpolation',
                       cases=reports, export=export, preview=preview.name,
                       limitations=['Clean background plates, occlusion, drawing identity and query geometry supplied.',
                                    'Heldout source IDs never enter fitting; observation grain is temporally correlated.',
                                    'Local support does not prove global identifiability; see observability reports.',
                                    'Original noisy observations are retained but grain restoration is pending.',
                                    'Full-frame unknowns and over-tolerance errors remain reported.'])
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
