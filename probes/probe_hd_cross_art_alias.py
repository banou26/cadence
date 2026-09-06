"""Full native reviews of two fixed cross-redraw pixel-alias prior budgets.

Both treatment fits and all source fingerprints freeze before target truth is
read. This compares explicit priors on a supplied common canonical canvas; it
does not infer cross-drawing correspondences or prove unchanged artwork.
"""
from fractions import Fraction
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.noise_calibration import calibrate_noise
from eval.hd_entry_fixture import make_hd_entry_case
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_decomposition import reconstruction_score
from probes.probe_hd_covariance_recovery import all_canonical_scores
from probes.probe_hd_drawing import (_observation_hash, _pair, _region_score, _rgb8,
    _summary, composite_drawing, sample_track)
from probes.probe_hd_noise_recovery import TrainingStream
from probes.probe_v8_full_input_covariance import FullInputObservations, PRODUCERS as BASE_PRODUCERS, _hash_file


PRODUCERS = tuple(dict.fromkeys((*BASE_PRODUCERS, 'cadence/cross_art_integer_drawing.py',
                               'probes/probe_hd_cross_art_alias.py')))
DRAWING_ARRAYS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')


def _save_drawing(drawing, path):
    np.savez_compressed(path, **{name: getattr(drawing, name) for name in DRAWING_ARRAYS})
    return dict(path=path.name, sha256=_hash_file(path))


def fit_inputs(inputs):
    """Fitter receives an input-only adapter, never case truth or noise settings."""
    from cadence.cross_art_integer_drawing import fit_cross_art_integer_drawings, with_alias_budget
    stream = TrainingStream(inputs)
    calibration = calibrate_noise(stream.observations())
    if not calibration.reliable:
        raise ValueError('reliable all-input calibration required')
    result = fit_cross_art_integer_drawings(stream.observations, inputs.local_shape,
        drawing_ids=inputs.drawing_ids, noise_calibration=calibration, outside_known=True)
    variants = {'budget-0.25': result, 'budget-1': with_alias_budget(result, noise_energy_factor=1.)}
    if set(stream.fingerprints) != set(inputs.source_ids):
        raise RuntimeError('cross-art fit did not consume every original source')
    return variants, dict(stream.fingerprints), calibration.summary()


def freeze_fits(inputs, out):
    variants, fingerprints, calibration = fit_inputs(inputs)
    candidates = out / 'candidates'
    candidates.mkdir()
    first = variants['budget-0.25']
    candidate_files = {f'independent-{identity}': _save_drawing(drawing, candidates/f'independent-{identity}.npz')
                       for identity, drawing in first.baseline_drawings.items()}
    if first.joint_drawing is not None:
        candidate_files['joint'] = _save_drawing(first.joint_drawing, candidates/'joint.npz')
    saved = {}
    for name, result in variants.items():
        directory = out / name
        directory.mkdir()
        files = {identity: _save_drawing(drawing, directory/f'drawing-{identity}.npz')
                 for identity, drawing in result.drawings.items()}
        diagnostic_path = directory/'alias-diagnostics.npz'
        np.savez_compressed(diagnostic_path, alias_mask=result.alias_mask,
                            **{key: value for key, value in result.diagnostics.items() if isinstance(value, np.ndarray)})
        files['diagnostics'] = dict(path=diagnostic_path.name, sha256=_hash_file(diagnostic_path))
        saved[name] = dict(files=files, report=result.report)
    frozen = dict(status='all_treatments_frozen_before_target_oracle',
        scope='experimental cross-art pixel-alias prior on supplied common canonical canvas',
        fit_source_ids=list(inputs.source_ids), heldout_source_ids=[], source_sha256=fingerprints,
        calibration=calibration, treatments=saved, candidate_files=candidate_files,
        correspondence_assumption='same canonical texel across supplied drawing identities; not automatically inferred',
        budgets_predeclared=[.25, 1.], truth_used_for_fitting_or_treatment_selection=False)
    path = out/'fits-frozen.json'
    path.write_text(json.dumps(frozen, indent=2, allow_nan=False)+'\n')
    return variants, frozen, _hash_file(path)


def verify_frozen(out, frozen, digest):
    if _hash_file(out/'fits-frozen.json') != digest:
        raise RuntimeError('cross-art frozen fit report changed')
    for item in frozen['candidate_files'].values():
        if _hash_file(out/'candidates'/item['path']) != item['sha256']:
            raise RuntimeError('independent or joint candidate changed after freeze')
    for name, item in frozen['treatments'].items():
        for file in item['files'].values():
            if _hash_file(out/name/file['path']) != file['sha256']:
                raise RuntimeError('selected treatment changed after freeze')


def export_video(case, drawings, manifest, out, budget):
    expected = {row['source_id']: row['sha256'] for row in manifest}
    matrices = np.stack([case.source_local_to_screen(i) for i in case.source_ids])
    identities = tuple(case.drawing_id_at_source(i) for i in case.source_ids)
    result = CheckedVideo(out/'result-rgb8.mp4', case.screen_shape, rate=60, expected_frames=121)
    comparison = CheckedVideo(out/'comparison-rgb8.mp4',
        (case.screen_shape[0]+48, case.screen_shape[1]*2), rate=60, expected_frames=121)
    previous = None
    with result, comparison:
        for index in range(121):
            track = sample_track(matrices, identities, index, source_rate=case.source_fps)
            background = case.truth.background_at(float(Fraction(index, 60)))
            pixels, supported = composite_drawing(drawings[track.drawing_id], track.matrix,
                background, *case.truth._occluder)
            if track.source_index != previous:
                previous = track.source_index
                source = case.source_observation(previous)
                if _observation_hash(source) != expected[previous]:
                    raise RuntimeError('source changed during video export')
                source_pixels = _rgb8(source.image)
            pixels = _rgb8(pixels)
            pixels[~supported] = [25, 25, 255]
            result.write(pixels)
            comparison.write(_pair(source_pixels, pixels,
                'Original source: 24 fps | HD offscreen entry',
                f'EXPERIMENTAL CROSS-ART ALIAS: 60 fps | budget {budget:g} | grain not restored | unknown red'))
    exports = dict(result=result.report, comparison=comparison.report)
    previews = {name: compatible_preview(out/f'{name}-rgb8.mp4', out/f'{name}-preview.mp4') for name in exports}
    return exports, previews


def evaluate(case, result, manifest, out, budget, *, video):
    drawings = result.drawings
    tolerance, measurement_tolerance = (.01, .01) if case.noise_sigma == 0 else (4., 12.)
    source_scores = {name: [] for name in ('clean', 'measurement', 'foreground')}
    for row in manifest:
        observation = case.source_observation(row['source_id'])
        if _observation_hash(observation) != row['sha256']:
            raise RuntimeError('source changed after candidate freeze')
        context = case.truth.layers_at(observation.time)
        prediction, supported = composite_drawing(drawings[observation.drawing_id], observation.local_to_screen,
            observation.background, context.occluder_premultiplied, context.occluder_alpha)
        reference = case.truth.render(observation.time)
        source_scores['clean'].append(reconstruction_score(reference, prediction, supported, tolerance=tolerance))
        source_scores['measurement'].append(reconstruction_score(observation.image, prediction, supported,
                                                                 tolerance=measurement_tolerance))
        source_scores['foreground'].append(_region_score(reference, prediction, supported,
            (context.target_alpha > 0) & (context.occluder_alpha < 1), tolerance))
    matrices = np.stack([case.source_local_to_screen(i) for i in case.source_ids])
    identities = tuple(case.drawing_id_at_source(i) for i in case.source_ids)
    scores, foreground, motion, changes, worst = [], [], [], [], None
    for index in range(121):
        track = sample_track(matrices, identities, index, source_rate=case.source_fps)
        time_value = float(Fraction(index, 60))
        context = case.truth.layers_at(time_value)
        if context.drawing_id != track.drawing_id or not np.array_equal(context.local_to_screen, track.matrix):
            raise RuntimeError('independent geometry/art oracle disagrees with source-driven query')
        prediction, supported = composite_drawing(drawings[track.drawing_id], track.matrix,
            context.background, context.occluder_premultiplied, context.occluder_alpha)
        baseline, baseline_supported = composite_drawing(result.baseline_drawings[track.drawing_id], track.matrix,
            context.background, context.occluder_premultiplied, context.occluder_alpha)
        if not np.array_equal(supported, baseline_supported):
            raise RuntimeError('alias prior changed rendered support')
        reference = case.truth.render(time_value)
        score = reconstruction_score(reference, prediction, supported, tolerance=tolerance)
        scores.append(score)
        foreground.append(_region_score(reference, prediction, supported,
            (context.target_alpha > 0) & (context.occluder_alpha < 1), tolerance))
        error = np.abs(prediction-reference).max(axis=2)
        old_error = np.abs(baseline-reference).max(axis=2)
        changes.append(dict(output_index=index,
            newly_over_tolerance=int((supported & (error > tolerance) & (old_error <= tolerance)).sum()),
            resolved_violations=int((supported & (error <= tolerance) & (old_error > tolerance)).sum()),
            changed_pixels=int((supported & np.any(prediction != baseline, axis=2)).sum())))
        motion.append(dict(output_index=index, source_index=track.source_index, drawing_id=track.drawing_id,
                           translation=track.matrix[:2, 2].tolist()))
        if worst is None or score['maximum_known_error'] > worst['maximum_error']:
            y, x = np.unravel_index(np.argmax(np.where(supported, error, -1)), case.screen_shape)
            worst = dict(output_index=index, source_index=track.source_index,
                         maximum_error=score['maximum_known_error'], x=int(x), y=int(y))
            cv2.imwrite(str(out/'worst-result.png'), _rgb8(prediction))
            cv2.imwrite(str(out/'worst-reference.png'), _rgb8(reference))
            cv2.imwrite(str(out/'worst-error-x8.png'), _rgb8(np.repeat(error[..., None], 3, axis=2)*8))
    canonical_alias = {}
    a, b = case.drawing_ids
    true_same = ((case.truth.alpha[a] == case.truth.alpha[b])
                 & np.all(case.truth.premultiplied[a] == case.truth.premultiplied[b], axis=2))
    canonical_alias.update(accepted=int(result.alias_mask.sum()),
        truth_identical_accepted=int((result.alias_mask & true_same).sum()),
        truth_changed_accepted=int((result.alias_mask & ~true_same).sum()))
    report = dict(status='complete', scope='EXPERIMENTAL CROSS-ART ALIAS; not inferred cross-redraw identity',
        budget=budget, fixture='entry', input_source_count=len(manifest), source_manifest=manifest,
        heldout_validation_performed=False, prior_report=result.report,
        input_summaries={name: _summary(values) for name, values in source_scores.items()},
        output_summary=_summary(scores), foreground_summary=_summary(foreground),
        output_scores=scores, changes_from_independent=changes, motion=motion, worst=worst,
        canonical=all_canonical_scores(case, drawings), canonical_alias_evaluation=canonical_alias,
        changes_totals={key: sum(row[key] for row in changes)
                        for key in ('newly_over_tolerance', 'resolved_violations', 'changed_pixels')},
        limitations=['Common canonical coordinates, background, visibility, drawing identity and motion are supplied.',
            'All49 original source frames are inputs; source reconstruction is in-sample.',
            'Each pixel alias is an explicit unchanged-art prior, not proof from its source-error gate.',
            'Both fixed budgets are reported; evaluation truth selects neither treatment nor pixels.',
            'Camouflaged redraws can fit this rule and still produce wrong artwork on other backgrounds.',
            'Measured support remains unchanged and all unknown pixels remain in the evaluation denominator.',
            'Original grain is not restored; no general artifact-free decomposition claim.'])
    if video:
        report['exports'], report['previews'] = export_video(case, drawings, manifest, out, budget)
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def run_case(case, out, *, video=False):
    out.mkdir()
    variants, frozen, digest = freeze_fits(FullInputObservations(case), out)
    manifest = [dict(source_id=i, drawing_id=case.drawing_id_at_source(i), sha256=frozen['source_sha256'][i])
                for i in case.source_ids]
    reports = {}
    for name, result in variants.items():
        budget = .25 if name == 'budget-0.25' else 1.
        reports[name] = evaluate(case, result, manifest, out/name, budget, video=video)
        print(json.dumps(dict(case=case.name, treatment=name,
            output=reports[name]['output_summary'], changes=reports[name]['changes_totals'])), flush=True)
    verify_frozen(out, frozen, digest)
    report = dict(status='complete', fit_file='fits-frozen.json', fit_sha256=digest, treatments={
        name: dict(output=r['output_summary'], foreground=r['foreground_summary'],
                   changes=r['changes_totals'], canonical_alias=r['canonical_alias_evaluation'])
        for name, r in reports.items()})
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', choices=('clean', 'grain'), action='append')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    hashes, started = {}, time.perf_counter()
    for name in PRODUCERS:
        target = args.out/'producers'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
        hashes[name] = _hash_file(ROOT/name)
    report = dict(status='running', producers=hashes, cases={})
    try:
        for name in args.case or ('clean', 'grain'):
            case = make_hd_entry_case(noise_sigma=0. if name == 'clean' else 1.7)
            report['cases'][name] = run_case(case, args.out/name, video=args.video)
        if any(_hash_file(ROOT/name) != digest for name, digest in hashes.items()):
            raise RuntimeError('producer changed during cross-art experiment')
        report['status'] = 'complete'
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        report['seconds'] = time.perf_counter()-started
        (args.out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
