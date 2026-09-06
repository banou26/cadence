"""Experimental fitted-residual readdition, NOT extracted true grain.

The actual render uses frozen fitted drawings and supplied non-target context.
Only after candidate hashes are frozen does evaluation inspect clean target
truth. Readding every source RGB residual makes source anchors an algebraic
identity, not a new held-out reconstruction result or evidence of clean alpha.
"""
from contextlib import ExitStack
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
from cadence.inverse_drawing import InverseDrawing, _readonly
from eval.hd_entry_fixture import make_hd_entry_case
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_decomposition import reconstruction_score
from probes.probe_hd_drawing import _observation_hash, _pair, _rgb8, _summary, composite_drawing, sample_track


DEFAULT_FIT = ROOT / 'work/decomposition-v7/entry-covariance-review/grain'
PRODUCERS = (
    'probes/probe_v8_observed_residual.py', 'probes/hd_video.py', 'tools/playback.py',
    'probes/probe_hd_drawing.py', 'probes/probe_decomposition.py',
    'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py',
    'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py',
    'cadence/integer_drawing.py', 'cadence/inverse_drawing.py',
    'cadence/inverse_observability.py', 'cadence/drawing_recovery.py', 'cadence/sampling_operator.py',
)


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_hash(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(value.dtype.str.encode() + str(value.shape).encode())
    digest.update(memoryview(value).cast('B'))
    return digest.hexdigest()


def actual_residual(source, reconstruction):
    """Preserve the subtraction in float64; its result may contain authored art."""
    source, reconstruction = np.asarray(source), np.asarray(reconstruction)
    if (source.dtype != np.float32 or reconstruction.dtype != np.float32
            or source.ndim != 3 or source.shape[-1] != 3 or source.shape != reconstruction.shape
            or not np.isfinite(source).all() or not np.isfinite(reconstruction).all()):
        raise ValueError('matching finite float32 source and fitted BGR rasters required')
    return source.astype(np.float64) - reconstruction


def add_residual(reconstruction, residual):
    reconstruction, residual = np.asarray(reconstruction), np.asarray(residual)
    if (reconstruction.dtype != np.float32 or residual.dtype != np.float64
            or reconstruction.ndim != 3 or reconstruction.shape[-1] != 3
            or reconstruction.shape != residual.shape or not np.isfinite(reconstruction).all()
            or not np.isfinite(residual).all()):
        raise ValueError('finite float32 reconstruction and matching float64 residual required')
    raw = reconstruction.astype(np.float64) + residual
    clipped = np.any((raw < 0) | (raw > 255), axis=2)
    return np.clip(raw, 0, 255).astype(np.float32), int(clipped.sum())


def load_frozen_fit(directory):
    directory = Path(directory)
    report_path = directory / 'report.json'
    report = json.loads(report_path.read_text())
    if report.get('status') != 'complete' or report.get('fixture') != 'entry':
        raise ValueError('completed offscreen-entry covariance artifact required')
    training_path = directory / report['training_file']
    training = json.loads(training_path.read_text())
    shape = tuple(report['local_shape'])
    drawings, files = {}, {report_path.name: _file_hash(report_path), training_path.name: _file_hash(training_path)}
    for identity, saved in report['fitted_files'].items():
        path = directory / saved['path']
        if _file_hash(path) != saved['sha256']:
            raise ValueError('fitted drawing hash differs from its frozen report')
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in (
                'premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')}
        for name, value in arrays.items():
            expected = (*shape, 3) if name == 'premultiplied' else shape
            if value.shape != expected or not np.isfinite(value).all():
                raise ValueError('invalid frozen drawing shape or nonfinite values')
        if (arrays['alpha'].dtype != np.float32 or arrays['premultiplied'].dtype != np.float32
                or arrays['supported'].dtype != bool
                or arrays['alpha'].min() < 0 or arrays['alpha'].max() > 1
                or arrays['premultiplied'].min() < 0
                or np.any(arrays['premultiplied'] > 255 * arrays['alpha'][..., None] + 1e-4)):
            raise ValueError('frozen color/alpha arrays violate the original physical contract')
        drawing_report = training['drawings'][identity]
        if drawing_report['drawing_id'] != identity or tuple(drawing_report['shape']) != shape:
            raise ValueError('frozen drawing report disagrees with saved arrays')
        drawings[identity] = InverseDrawing(identity, *(_readonly(arrays[name]) for name in (
            'premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')),
            True, drawing_report)
        files[path.name] = saved['sha256']
    binding = dict(directory=str(directory.resolve()), files=files,
        outside_known=True, outside_known_provenance='finite supplied canvas, as in frozen v7 producer',
        original_conditional_recovery_accepted=report['conditional_recovery_accepted'],
        solver_and_support_unchanged=True)
    return drawings, report, binding


def _supplied_context(case, time_value):
    # These are the same explicitly supplied non-target layers used in fitting.
    background = case.truth.background_at(time_value)
    front_p, front_a = case.truth._occluder
    return background, front_p, front_a


def candidate_frames(case, drawings, expected_sources):
    """No target truth render or alpha is read in this actual candidate path."""
    matrices = np.stack([case.source_local_to_screen(i) for i in case.source_ids])
    identities = tuple(case.drawing_id_at_source(i) for i in case.source_ids)
    count = int(Fraction(len(case.source_ids) - 1) * 60 / Fraction(str(case.source_fps))) + 1
    previous = None
    for index in range(count):
        track = sample_track(matrices, identities, index, source_rate=case.source_fps)
        new_donor = previous != track.source_index
        if new_donor:
            previous = track.source_index
            observation = case.source_observation(previous)
            source_hash = _observation_hash(observation)
            if source_hash != expected_sources[previous]:
                raise RuntimeError('actual source RGB/context differs from the bound v7 source')
            source_context = _supplied_context(case, observation.time)
            fitted_source, source_supported = composite_drawing(drawings[observation.drawing_id],
                observation.local_to_screen, *source_context)
            residual = actual_residual(observation.image, fitted_source)
            restored, anchor_clipped = add_residual(fitted_source, residual)
            anchor = dict(source_id=previous, maximum_error=float(np.abs(restored-observation.image).max()),
                exact_float_pixels=bool(np.array_equal(restored, observation.image)),
                unsupported_source_reconstruction_pixels=int((~source_supported).sum()),
                clipped_pixels=anchor_clipped)
        if observation.drawing_id != track.drawing_id:
            raise RuntimeError('source residual was not reset at a drawing change')
        time_value = float(Fraction(index, 60))
        query_context = _supplied_context(case, time_value)
        fitted_query, query_supported = composite_drawing(drawings[track.drawing_id], track.matrix, *query_context)
        result, clipped = add_residual(fitted_query, residual)
        yield dict(index=index, time=time_value, donor=observation, source_sha256=source_hash,
            new_donor=new_donor, source_anchor=anchor, fitted_source=fitted_source,
            source_supported=source_supported, residual=residual, fitted_query=fitted_query,
            query_supported=query_supported, supported=query_supported & source_supported,
            result=result, clipped_pixels=clipped, drawing_id=track.drawing_id)


def _evaluate_frozen(case, drawings, expected_sources, frozen):
    """Oracle target images first enter here, after all candidate hashes freeze."""
    scores = {name: [] for name in ('actual_vs_clean', 'actual_vs_oracle_grain_hold', 'fit_vs_clean')}
    contamination, oracle_residual, rows = [], None, []
    leakage_squares, leakage_samples = 0., 0
    for frame, bound in zip(candidate_frames(case, drawings, expected_sources), frozen['frames'], strict=True):
        if (_array_hash(frame['result']) != bound['result_sha256']
                or _array_hash(frame['supported']) != bound['support_sha256']):
            raise RuntimeError('candidate pixels/support changed after pre-oracle freeze')
        if frame['new_donor']:
            oracle_source = case.truth.render(frame['donor'].time)
            oracle_residual = actual_residual(frame['donor'].image, oracle_source)
            signal_leak = frame['residual'] - oracle_residual
            valid = frame['source_supported']
            values = signal_leak[valid]
            square_sum = float(np.square(values).sum())
            leakage_squares += square_sum
            leakage_samples += int(values.size)
            contamination.append(dict(source_id=frame['donor'].source_id,
                maximum_all_pixels=float(np.abs(signal_leak).max()),
                maximum_supported=float(np.abs(values).max()) if values.size else None,
                rms_supported=(square_sum / values.size) ** .5 if values.size else None,
                unsupported_pixels=int((~valid).sum()),
                pixels_over_4=int((valid & (np.abs(signal_leak).max(axis=2) > 4)).sum())))
        oracle_clean = case.truth.render(frame['time'])
        oracle_grain_hold, oracle_clipped = add_residual(oracle_clean, oracle_residual)
        references = dict(actual_vs_clean=(oracle_clean, frame['result'], frame['supported']),
            actual_vs_oracle_grain_hold=(oracle_grain_hold, frame['result'], frame['supported']),
            fit_vs_clean=(oracle_clean, frame['fitted_query'], frame['query_supported']))
        row = dict(output_index=frame['index'], oracle_reference_clipped_pixels=oracle_clipped)
        for name, (reference, candidate, supported) in references.items():
            score = reconstruction_score(reference, candidate, supported, tolerance=4.)
            scores[name].append(score)
            row[name] = score
        rows.append(row)
    return dict(summaries={name: _summary(values) for name, values in scores.items()}, output_scores=rows,
        source_contamination=contamination,
        signal_leakage=dict(maximum_all_pixels=max(row['maximum_all_pixels'] for row in contamination),
            rms_supported=(leakage_squares / leakage_samples) ** .5 if leakage_samples else None,
            supported_channel_samples=leakage_samples,
            meaning='R_fitted - R_oracle = oracle source composite - fitted source composite; not pure grain'),
        oracle_grain_reference='supplied clean query + held actual-source minus supplied clean source; clipped0..255')


def run_case(case, drawings, fit_report, fit_binding, out, *, video=False):
    out.mkdir()
    start = time.perf_counter()
    expected = {row['source_id']: row['sha256'] for row in fit_report['source_manifest']}
    if set(expected) != set(case.source_ids) or set(drawings) != set(case.drawing_ids):
        raise ValueError('complete frozen source/identity binding required')
    frames, anchors, manifest, writers = [], [], [], {}
    with ExitStack() as stack:
        if video:
            writers['result'] = stack.enter_context(CheckedVideo(out / 'result-rgb8.mp4',
                case.screen_shape, rate=60, expected_frames=121))
            writers['comparison'] = stack.enter_context(CheckedVideo(out / 'comparison-rgb8.mp4',
                (case.screen_shape[0] + 48, case.screen_shape[1] * 2), rate=60, expected_frames=121))
        for frame in candidate_frames(case, drawings, expected):
            if frame['new_donor']:
                anchors.append(frame['source_anchor'])
                manifest.append(dict(source_id=frame['donor'].source_id, sha256=frame['source_sha256'],
                    residual_sha256=_array_hash(frame['residual']), fitted_source_sha256=_array_hash(frame['fitted_source'])))
            frames.append(dict(output_index=frame['index'], time=frame['time'], donor=frame['donor'].source_id,
                drawing_id=frame['drawing_id'], result_sha256=_array_hash(frame['result']),
                support_sha256=_array_hash(frame['supported']), clipped_pixels=frame['clipped_pixels'],
                unknown_source_residual_pixels=int((~frame['source_supported']).sum()),
                unknown_query_pixels=int((~frame['query_supported']).sum()),
                unknown_output_pixels=int((~frame['supported']).sum())))
            if video:
                pixels = _rgb8(frame['result'])
                pixels[~frame['supported']] = [25, 25, 255]
                writers['result'].write(pixels)
                writers['comparison'].write(_pair(_rgb8(frame['donor'].image), pixels,
                    'Original source: 24 fps | HD offscreen entry',
                    'EXPERIMENTAL FITTED RESIDUAL: 60 fps | screen hold | unknown red'))
            if frame['index'] % 30 == 0:
                print(json.dumps(dict(stage='actual_render_before_oracle', output=frame['index'])), flush=True)
    if [row['source_id'] for row in manifest] != list(case.source_ids):
        raise RuntimeError('not every original source donor was processed')
    frozen = dict(status='frozen_before_oracle_evaluation', fit_binding=fit_binding, frames=frames,
        source_manifest=manifest, source_anchors=anchors,
        extraction_claim=False, clean_target_truth_used_for_render=False,
        supplied_context='same clean background and foreground occluder as frozen v7 input contract',
        residual_precision='float64 subtraction/addition, then float32 candidate; original fitted arrays unchanged')
    freeze_path = out / 'render-frozen.json'
    freeze_path.write_text(json.dumps(frozen, indent=2, allow_nan=False) + '\n')
    freeze_hash = _file_hash(freeze_path)
    evaluation = _evaluate_frozen(case, drawings, expected, frozen)
    if _file_hash(freeze_path) != freeze_hash:
        raise RuntimeError('frozen candidate record changed during oracle evaluation')
    exports = {name: writer.report for name, writer in writers.items()}
    previews = {name: compatible_preview(out / f'{name}-rgb8.mp4', out / f'{name}-preview.mp4') for name in writers}
    report = dict(status='complete', scope='EXPERIMENTAL FITTED RESIDUAL, not extracted true grain',
        frozen_render_file=freeze_path.name, frozen_render_sha256=freeze_hash,
        fit_binding=fit_binding, source_frames=len(manifest), output_frames=len(frames), output_rate=60,
        source_anchors=anchors, totals={key: sum(row[key] for row in frames) for key in (
            'clipped_pixels', 'unknown_source_residual_pixels', 'unknown_query_pixels', 'unknown_output_pixels')},
        evaluation=evaluation, exports=exports, previews=previews,
        clean_target_truth_used_for_render=False, oracle_evaluation_after_pixel_freeze=True,
        matte_refitted=False, supported_masks_unchanged=True, synthetic_replacement_grain=False,
        limitations=[
            'Background, foreground occlusion, identity, finite canvas and geometry remain supplied, not automatically inferred.',
            'Residual subtraction contains errors of the frozen fit as well as grain; no clean-noise extraction is claimed.',
            'All49 source RGB frames supply residuals. Source-anchor agreement is algebraic, not held-out recovery evidence.',
            'Original fitted support is preserved; output support also requires the donor source reconstruction at that screen pixel.',
            'Unknowns are marked red only in presentation; scoring uses unmarked candidate pixels and explicit masks.',
            'The oracle-grain reference is a declared source-hold policy, not true unobserved60fps grain.',
            'Preserving original noisy source anchors does not prevent art ghosts between anchors.'],
        seconds=time.perf_counter() - start)
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--fit', type=Path, default=DEFAULT_FIT)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('use a new output directory')
    drawings, fit_report, binding = load_frozen_fit(args.fit)
    case = make_hd_entry_case(noise_sigma=fit_report['noise_sigma'],
        screen_shape=tuple(fit_report['native_shape']), local_shape=tuple(fit_report['local_shape']))
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    hashes = {}
    for name in PRODUCERS:
        content = (ROOT / name).read_bytes()
        hashes[name] = hashlib.sha256(content).hexdigest()
        destination = args.out / 'producers' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    for name, digest in binding['files'].items():
        content = (args.fit / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise RuntimeError('frozen fit changed during input archive')
        destination = args.out / 'frozen-fit' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    status = dict(status='running', code_sha256=hashes, fit_binding=binding)
    try:
        result = run_case(case, drawings, fit_report, binding, args.out / 'entry', video=args.video)
        for name, digest in hashes.items():
            if _file_hash(ROOT / name) != digest:
                raise RuntimeError(f'producer changed during observed-residual control: {name}')
        for name, digest in binding['files'].items():
            if _file_hash(args.fit / name) != digest:
                raise RuntimeError('frozen input fit changed during the control')
        status.update(status='complete', evaluation_summaries=result['evaluation']['summaries'])
    except BaseException as error:
        status.update(status='failed', error=str(error))
        raise
    finally:
        (args.out / 'report.json').write_text(json.dumps(status, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
