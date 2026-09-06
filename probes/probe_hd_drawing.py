"""Native-HD drawing recovery with explicitly whole-pixel source-driven motion.

This is a supplied-layer fixture, not anime decomposition. Clean background,
visibility, drawing identity and source placements are controls. Fractional
transforms and grain restoration are deliberately outside this experiment.
"""
import argparse
from dataclasses import asdict, dataclass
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
from cadence.inverse_drawing import CompositeObservation, InverseConfig
from cadence.integer_drawing import fit_integer_drawing
from eval.hd_drawing_fixture import make_hd_drawing_case
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_decomposition import reconstruction_score


@dataclass(frozen=True)
class TrackSample:
    """A held source drawing and rounded interpolation of supplied source positions."""

    drawing_id: str
    source_index: int
    matrix: np.ndarray
    rounding_error: np.ndarray


def sample_track(matrices, drawing_ids, output_index, *, source_rate=24, output_rate=60):
    """Interpolate integer source anchors then round positions, never drawing pixels.

    Source selection uses rational time, including redraw boundaries. Rounding
    is nearest integer with ties to even and is explicitly part of this control,
    not a claim of exact continuous or recovered native motion.
    """
    matrices = np.asarray(matrices, np.float64)
    source_rate, output_rate = Fraction(str(source_rate)), Fraction(str(output_rate))
    if (matrices.ndim != 3 or matrices.shape[1:] != (3, 3)
            or len(matrices) < 2 or len(drawing_ids) != len(matrices)
            or not np.isfinite(matrices).all() or source_rate <= 0 or output_rate <= 0
            or not isinstance(output_index, (int, np.integer)) or isinstance(output_index, bool)
            or output_index < 0 or any(not isinstance(identity, str) or not identity for identity in drawing_ids)):
        raise ValueError('finite source anchors, drawing identities and nonnegative output index required')
    linear = matrices.copy()
    linear[:, :2, 2] = 0
    if (not np.array_equal(linear, np.broadcast_to(np.eye(3), matrices.shape))
            or not np.array_equal(matrices[:, :2, 2], np.rint(matrices[:, :2, 2]))):
        raise ValueError('only exact whole-pixel translation anchors are allowed')
    position = Fraction(int(output_index)) * source_rate / output_rate
    if position > len(matrices) - 1:
        raise ValueError('output is beyond the closed source sample interval')
    lower = position.numerator // position.denominator
    upper = min(lower + 1, len(matrices) - 1)
    fraction = float(position - lower)
    continuous = (1 - fraction) * matrices[lower, :2, 2] + fraction * matrices[upper, :2, 2]
    matrix = np.eye(3)
    matrix[:2, 2] = np.rint(continuous)
    return TrackSample(drawing_ids[lower], lower, matrix, matrix[:2, 2] - continuous)


def composite_drawing(drawing, matrix, background, front_premultiplied, front_alpha):
    """Render fitted art with non-target context only; no target truth is accepted."""
    sample = drawing.render(matrix, background.shape[:2], require_complete=False)
    prediction = sample.premultiplied + (1 - sample.alpha[..., None]) * background
    prediction = front_premultiplied + (1 - front_alpha[..., None]) * prediction
    return prediction, sample.supported | (front_alpha == 1)


def _observation_hash(observation):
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


def fit_case(case, config):
    """Consume training observations only, binding the exact supplied input bytes."""
    drawings, fingerprints = {}, {}
    training, heldout = set(case.training_source_ids), set(case.heldout_source_ids)
    if training & heldout:
        raise ValueError('training and holdout must be disjoint')
    for identity in case.drawing_ids:
        def observations():
            for observation in case.input_observations(identity):
                if observation.source_id not in training or observation.drawing_id != identity:
                    raise ValueError('fixture input partition contains a nontraining observation')
                fingerprints[observation.source_id] = _observation_hash(observation)
                yield CompositeObservation(**vars(observation))
        drawings[identity] = fit_integer_drawing(observations(), case.local_shape,
                                               config=config, outside_known=True)
    if set(fingerprints) != training:
        raise ValueError('fitter did not consume every training observation')
    return drawings, fingerprints


def _summary(scores):
    known = sum(score['known_pixels'] for score in scores)
    return dict(frames=len(scores), pixels=sum(score['pixels'] for score in scores),
                known_pixels=known, unknown_pixels=sum(score['unknown_pixels'] for score in scores),
                maximum_known_error=max((score['maximum_known_error'] for score in scores
                                         if score['maximum_known_error'] is not None), default=None),
                mean_known_error=(sum(score['mean_known_error'] * score['known_pixels']
                                     for score in scores if score['known_pixels']) / known if known else None),
                pixels_over_tolerance=sum(score['pixels_over_tolerance'] for score in scores),
                all_frames_accepted=bool(scores) and all(score['within_declared_tolerance'] for score in scores))


def _region_score(reference, candidate, supported, region, tolerance):
    error = np.abs(reference - candidate).max(axis=2)
    selected = supported & region
    unknown = int((region & ~supported).sum())
    violations = int((selected & (error > tolerance)).sum())
    return dict(pixels=int(region.sum()), known_pixels=int(selected.sum()), unknown_pixels=unknown,
                maximum_known_error=float(error[selected].max()) if selected.any() else None,
                mean_known_error=float(error[selected].mean()) if selected.any() else None,
                pixels_over_tolerance=violations,
                within_declared_tolerance=unknown == 0 and violations == 0)


def _rgb8(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def _pair(left, right, left_label, right_label):
    panel = cv2.copyMakeBorder(np.concatenate((left, right), axis=1), 48, 0, 0, 0, cv2.BORDER_CONSTANT)
    for x, label in ((16, left_label), (left.shape[1] + 16, right_label)):
        cv2.putText(panel, label, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, .8, (235, 235, 235), 1, cv2.LINE_AA)
    return panel


def run_case(case, out, *, config, noise_sigma):
    """Fit, score, archive inputs and stream native-size source/result review files."""
    out.mkdir()
    (out / 'observations').mkdir()
    start = time.perf_counter()
    drawings, training_hashes = fit_case(case, config)
    drawing_reports = {name: drawing.report for name, drawing in drawings.items()}
    for name, drawing in drawings.items():
        np.savez_compressed(out / f'drawing-{name}.npz', premultiplied=drawing.premultiplied,
                            alpha=drawing.alpha, supported=drawing.supported,
                            observation_count=drawing.observation_count,
                            information_ratio=drawing.information_ratio)
        print(json.dumps(dict(drawing=name, fit_seconds=time.perf_counter() - start,
                              solver=drawing.report['solver'], supported=int(drawing.supported.sum()))), flush=True)
    matrices = np.stack([case.source_local_to_screen(index) for index in case.source_ids])
    identities = tuple(case.drawing_id_at_source(index) for index in case.source_ids)
    source_shape = case.truth.screen_shape
    source_count = len(case.source_ids)
    output_count = int(Fraction(source_count - 1) * 60 / Fraction(str(case.source_fps))) + 1
    tolerance = .01 if noise_sigma == 0 else 4.
    measurement_tolerance = .01 if noise_sigma == 0 else 12.
    partitions = {name: dict(measurement=[], clean_reference=[], source_ids=[])
                  for name in ('training', 'heldout')}
    manifest = []
    source_video = CheckedVideo(out / 'source-rgb8.mp4', source_shape, rate=case.source_fps,
                                expected_frames=source_count)
    with source_video:
        for index in case.source_ids:
            observation = case.source_observation(index)
            if (observation.source_id != index or observation.drawing_id != identities[index]
                    or observation.time != float(Fraction(index) / Fraction(str(case.source_fps)))
                    or not np.array_equal(observation.local_to_screen, matrices[index])):
                raise RuntimeError('source metadata differs from the archived observation')
            fingerprint = _observation_hash(observation)
            if index in training_hashes and fingerprint != training_hashes[index]:
                raise RuntimeError('regenerated source differs from fitted observation')
            np.savez_compressed(out / 'observations' / f'{index:05d}.npz',
                                image=observation.image, background=observation.background,
                                unoccluded=observation.unoccluded, local_to_screen=observation.local_to_screen,
                                source_id=index, drawing_id=observation.drawing_id, time=observation.time,
                                known_opaque=(np.zeros(source_shape, bool) if observation.known_opaque is None
                                              else observation.known_opaque),
                                known_transparent=(np.zeros(source_shape, bool) if observation.known_transparent is None
                                                   else observation.known_transparent))
            manifest.append(dict(source_id=index, drawing_id=observation.drawing_id,
                                 time=observation.time, sha256=fingerprint))
            source_video.write(_rgb8(observation.image))
            context = case.truth.layers_at(observation.time)
            predicted, supported = composite_drawing(drawings[observation.drawing_id], observation.local_to_screen,
                                                     observation.background, context.occluder_premultiplied,
                                                     context.occluder_alpha)
            partition = partitions['training' if index in training_hashes else 'heldout']
            partition['source_ids'].append(index)
            partition['measurement'].append(reconstruction_score(observation.image, predicted, supported,
                                                                  tolerance=measurement_tolerance))
            partition['clean_reference'].append(reconstruction_score(case.truth.render(observation.time),
                                                                       predicted, supported, tolerance=tolerance))
            if index % 12 == 0:
                print(json.dumps(dict(stage='source_archive', source=index)), flush=True)
    for partition in partitions.values():
        for label in ('measurement', 'clean_reference'):
            partition[f'{label}_summary'] = _summary(partition[label])
    output_scores, foreground_scores, motion = [], [], []
    result_video = CheckedVideo(out / 'result-rgb8.mp4', source_shape, rate=60, expected_frames=output_count)
    comparison_video = CheckedVideo(out / 'comparison-rgb8.mp4', (source_shape[0] + 48, source_shape[1] * 2),
                                    rate=60, expected_frames=output_count)
    donor_index, donor_image = None, None
    with result_video, comparison_video:
        for index in range(output_count):
            timestamp = float(Fraction(index, 60))
            track = sample_track(matrices, identities, index, source_rate=case.source_fps)
            context = case.truth.layers_at(timestamp)
            if context.drawing_id != track.drawing_id or not np.array_equal(context.local_to_screen, track.matrix):
                raise RuntimeError('independent oracle disagrees with the declared rounded source track')
            predicted, supported = composite_drawing(drawings[track.drawing_id], track.matrix, context.background,
                                                     context.occluder_premultiplied, context.occluder_alpha)
            truth = case.truth.render(timestamp)
            output_scores.append(reconstruction_score(truth, predicted, supported, tolerance=tolerance))
            foreground_scores.append(_region_score(truth, predicted, supported,
                (context.target_alpha > 0) & (context.occluder_alpha < 1), tolerance))
            motion.append(dict(output_index=index, time=timestamp, source_index=track.source_index,
                               drawing_id=track.drawing_id, translation=track.matrix[:2, 2].tolist(),
                               rounding_error=track.rounding_error.tolist()))
            if track.source_index != donor_index:
                donor_index = track.source_index
                donor_image = _rgb8(case.source_observation(donor_index).image)
            diagnostic = _rgb8(predicted)
            diagnostic[~supported] = [25, 25, 255]
            panel = _pair(donor_image, diagnostic,
                          f'Source: {case.source_fps:g} fps | native {source_shape[1]}x{source_shape[0]}'
                          f' | {"grain" if noise_sigma else "clean"} control',
                          'Recovered signal: 60 fps | whole-pixel positions | grain not restored | unknown red')
            result_video.write(diagnostic)
            comparison_video.write(panel)
            if index in (0, 27, 60, 90, output_count - 1):
                cv2.imwrite(str(out / f'comparison-{index:03d}.png'), panel)
                error = np.repeat(np.abs(predicted - truth).max(axis=2)[..., None], 3, axis=2) * 8
                error[~supported] = [25, 25, 255]
                cv2.imwrite(str(out / f'error-{index:03d}.png'), _rgb8(error))
                np.savez_compressed(out / f'output-{index:03d}.npz', prediction=predicted,
                                    clean_reference=truth, supported=supported)
            if index % 30 == 0:
                print(json.dumps(dict(stage='output', output=index)), flush=True)
    exports = dict(source=source_video.report, result=result_video.report, comparison=comparison_video.report)
    previews = {name: compatible_preview(out / f'{name}-rgb8.mp4', out / f'{name}-preview.mp4')
                for name in ('source', 'result', 'comparison')}
    report = dict(scope='HD whole-pixel supplied-layer recovery; not automatic anime decomposition',
                   noise_sigma=noise_sigma, native_shape=list(source_shape), local_shape=list(case.local_shape),
                   seconds=time.perf_counter() - start, drawing_reports=drawing_reports,
                   source_manifest=manifest, partitions=partitions, output_scores=output_scores,
                   output_summary=_summary(output_scores), foreground_summary=_summary(foreground_scores),
                   motion=motion, exports=exports, previews=previews,
                   conditional_recovery_accepted=(all(d.report['solver']['converged']
                       and d.report['global_observability']['status'] == 'full_rank' for d in drawings.values())
                       and _summary(output_scores)['all_frames_accepted']
                       and all(p[f'{key}_summary']['all_frames_accepted'] for p in partitions.values()
                               for key in ('measurement', 'clean_reference'))),
                   limitations=['Source geometry, drawing identity, clean backgrounds and visibility are supplied.',
                                'Query translation is source-anchor interpolation rounded to whole native pixels.',
                                'No rotation, scale, skew or fractional-motion quality claim in this experiment.',
                                'Original grain is archived, not yet restored to fitted signal output.',
                                'Two-second closed sample interval includes both endpoints; no extrapolated tail.',
                                'No unknown or over-tolerance pixel is removed to improve the score.'])
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', choices=('clean', 'grain'), action='append')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('use a new output directory')
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    code = ['cadence/integer_drawing.py', 'cadence/inverse_drawing.py', 'cadence/drawing_recovery.py',
            'cadence/inverse_observability.py', 'cadence/sampling_operator.py', 'eval/hd_drawing_fixture.py',
            'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py',
            'probes/probe_hd_drawing.py', 'probes/hd_video.py', 'probes/probe_decomposition.py', 'tools/playback.py']
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in code}
    for name in code:
        destination = args.out / 'producers' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / name).read_bytes())
    config = InverseConfig()
    report = dict(status='running', code_sha256=hashes, config=asdict(config), cases={},
                   runtime=dict(numpy=np.__version__, opencv=cv2.__version__, python=sys.version))
    try:
        for name in args.case or ('clean', 'grain'):
            sigma = 0. if name == 'clean' else 1.7
            case = make_hd_drawing_case(noise_sigma=sigma)
            result = run_case(case, args.out / name, config=config, noise_sigma=sigma)
            report['cases'][name] = dict(output=result['output_summary'], foreground=result['foreground_summary'],
                                         accepted=result['conditional_recovery_accepted'])
        if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest for name, digest in hashes.items()):
            raise RuntimeError('producer changed during the experiment')
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
