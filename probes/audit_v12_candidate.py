"""Independent frozen-candidate replay against the v11 complexity checkpoint.

No fitting or candidate selection. Source/oracle grain treatment matches the
declared original-residual hold. Both clean/grain candidates freeze before any
oracle access. Video comparisons show only current result and oracle reference.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from fractions import Fraction
import hashlib
from pathlib import Path
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_v11_complexity import verify_run, arrays, fixture, FIELDS
from probes.audit_v11_complexity_materials import local_sample, material
from probes.audit_v11_conditioned_grain import read, write, sha
from probes.audit_occupancy_graph import composite, rgb8, array_sha
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_hd_drawing import _observation_hash

SAMPLES = (0, 64, 71, 79, 120)


def verify_pair(run, baseline):
    for path in (run, baseline):
        marker = read(path/'all-fits-frozen.json')
        if set(marker.get('cases', {})) != {'clean', 'grain'}:
            raise ValueError('both clean and grain must be frozen before evaluation')
        if not marker.get('all_candidates_fixed_before_any_oracle_scoring'):
            raise ValueError('all-candidate freeze declaration required')
    checked = {}
    _, current = verify_run(run, 'complexity', checked)
    _, previous = verify_run(baseline, 'complexity', checked)
    for name in ('clean', 'grain'):
        if current[name]['source_hashes'] != previous[name]['source_hashes']:
            raise ValueError('candidate and baseline original source fingerprints differ')
    return current, previous, checked


def canonical_risks(current, baseline, truth_alpha, marked_thin):
    alpha, old = current['alpha'], baseline['alpha']
    valid = current['supported']
    opaque = valid & (truth_alpha == 1)
    partial = valid & (truth_alpha > 0) & (truth_alpha < 1)
    thin = valid & marked_thin & (truth_alpha > 0)
    return dict(supported=int(valid.sum()),
        true_transparent_painted=int((valid & (truth_alpha == 0) & (alpha > 0)).sum()),
        true_opaque_leaking=int((opaque & (alpha < 1)).sum()),
        true_opaque_erased=int((opaque & (alpha == 0)).sum()),
        newly_erased_opaque=int((opaque & (alpha == 0) & (old > 0)).sum()),
        new_fractional_to_transparent=int((partial & (alpha == 0) & (old > 0)).sum()),
        new_fractional_to_opaque=int((partial & (alpha == 1) & (old < 1)).sum()),
        marked_thin_supported=int(thin.sum()), marked_thin_erased=int((thin & (alpha == 0)).sum()),
        marked_thin_newly_erased=int((thin & (alpha == 0) & (old > 0)).sum()),
        marked_thin_new_fractional_endpoint=int((thin & partial & (alpha != old) & ((alpha == 0) | (alpha == 1))).sum()))


def error_rows(index, donor, identity, bad, new, errors, fitted_query, fitted_source,
               clean_query, clean_source, source_image, position, donor_position,
               current, baseline, truth_alpha, thin, state):
    rows = []
    for y, x in zip(*np.nonzero(bad), strict=True):
        x, y = int(x), int(y)
        actual = float(local_sample(truth_alpha, position, x, y))
        previous_actual = float(local_sample(truth_alpha, donor_position, x, y))
        query_error = fitted_query[y, x].astype(float)-clean_query[y, x]
        held_error = clean_source[y, x].astype(float)-fitted_source[y, x]
        query_large, held_large = np.abs(query_error).max() > 4, np.abs(held_error).max() > 4
        mechanism = ('both_query_and_held' if query_large and held_large else 'query_only' if query_large
                     else 'held_residual_only' if held_large else 'two_subthreshold_terms')
        rows.append(dict(output_index=index, source_id=donor, drawing_id=identity,
            screen_xy=[x, y], query_local_xy=(np.array([x, y])-position).astype(int).tolist(),
            donor_local_xy=(np.array([x, y])-donor_position).astype(int).tolist(),
            newly_bad_vs_baseline=bool(new[y, x]),
            max_error=float(errors['current'][y, x]), baseline_max_error=float(errors['baseline'][y, x]),
            query_material=material(actual), donor_material=material(previous_actual), mechanism=mechanism,
            query_truth_alpha=actual, donor_truth_alpha=previous_actual,
            query_alpha=float(local_sample(current['alpha'], position, x, y)),
            baseline_query_alpha=float(local_sample(baseline['alpha'], position, x, y)),
            donor_alpha=float(local_sample(current['alpha'], donor_position, x, y)),
            baseline_donor_alpha=float(local_sample(baseline['alpha'], donor_position, x, y)),
            query_state=int(local_sample(state, position, x, y, default=-2)),
            query_fit_error_bgr=query_error.tolist(), held_model_error_bgr=held_error.tolist(),
            actual_source_grain_bgr=(source_image[y, x].astype(float)-clean_source[y, x]).tolist(),
            query_marked_thin=bool(local_sample(thin, position, x, y))))
    return rows


def pixels(args):
    if args.out.exists():
        raise ValueError('pixels requires a fresh output directory')
    current_meta, baseline_meta, checked = verify_pair(args.run, args.baseline)
    user_path = args.user_audit/'diagnosis.json'
    user = read(user_path)
    args.out.mkdir(parents=True)
    reports = {}
    for name in ('clean', 'grain'):
        fit, old_fit = current_meta[name], baseline_meta[name]
        current = arrays(args.run/name, fit, '')
        baseline = arrays(args.baseline/name, old_fit, '')
        for identity in ('a', 'b'):
            for field in ('supported', 'observation_count', 'information_ratio'):
                assert np.array_equal(current[identity][field], baseline[identity][field]), (name, identity, field)
        clean_exact = all(np.array_equal(current[i][field], baseline[i][field]) for i in ('a', 'b') for field in FIELDS)
        states = {}
        for identity in ('a', 'b'):
            with np.load(args.run/name/fit['files']['diagnostics-'+identity]['path']) as archive:
                states[identity] = archive['state']
            assert states[identity].shape == current[identity]['alpha'].shape
        context_path = Path(fit['imported_conditioned_directory'])/'fit-frozen.json'
        expected_context_hash = fit['imported_files'].get(str(context_path.resolve()))
        if expected_context_hash is None or sha(context_path) != expected_context_hash:
            raise ValueError('conditioned context metadata must have an immutable imported binding')
        context = read(context_path)
        assert context['source_hashes'] == fit['source_hashes']
        checked[str(context_path)] = sha(context_path)
        # Both cases and both runs were bound above before fixture construction.
        case = fixture(context)
        transformations = [case.source_local_to_screen(i)[:2, 2] for i in range(49)]
        front_p, front_a = case.truth._occluder
        canonical = {identity: canonical_risks(current[identity], baseline[identity],
            case.truth.alpha[identity], case.truth.thin_appendage[identity]) for identity in ('a', 'b')}
        baseline_frames = read(args.baseline/name/'review/render-frozen.json')['frames']
        assert len(baseline_frames) == 121
        totals, frames, all_errors, regions = Counter(), [], [], {}
        worst, previous = dict(maximum=-1.), None
        for index in range(121):
            position = Fraction(index*24, 60)
            donor = position.numerator//position.denominator
            fraction, identity = float(position-donor), case.drawing_id_at_source(donor)
            query_position = np.rint((1-fraction)*transformations[donor]+fraction*transformations[min(48, donor+1)]).astype(int)
            sets = dict(current=current[identity], baseline=baseline[identity])
            if previous != donor:
                previous = donor
                source = case.source_observation(donor)
                assert _observation_hash(source) == fit['source_hashes'][str(donor)]
                source_background = case.truth.background_at(source.time)
                source_fits = {key: composite(drawing, transformations[donor], source_background, front_p, front_a)
                               for key, drawing in sets.items()}
                assert np.array_equal(source_fits['current'][1], source_fits['baseline'][1])
                residuals = {key: source.image.astype(float)-image for key, (image, _) in source_fits.items()}
                oracle_source = case.truth.render(source.time)
                oracle_residual = source.image.astype(float)-oracle_source
            background = case.truth.background_at(index/60)
            query = {key: composite(drawing, query_position, background, front_p, front_a) for key, drawing in sets.items()}
            assert np.array_equal(query['current'][1], query['baseline'][1])
            known = query['current'][1] & source_fits['current'][1]
            results = {key: np.clip(image.astype(float)+residuals[key], 0, 255).astype(np.float32)
                       for key, (image, _) in query.items()}
            assert array_sha(results['baseline']) == baseline_frames[index]['result_sha256']
            assert array_sha(known) == baseline_frames[index]['support_sha256']
            clean = case.truth.render(index/60)
            reference = np.clip(clean.astype(float)+oracle_residual, 0, 255).astype(np.float32)
            errors = {key: np.abs(image-reference).max(axis=-1) for key, image in results.items()}
            bad = {key: known & (value > 4) for key, value in errors.items()}
            new, resolved = bad['current'] & ~bad['baseline'], bad['baseline'] & ~bad['current']
            row = dict(output_index=index, source_id=donor, drawing_id=identity,
                result_sha256=array_sha(results['current']), support_sha256=array_sha(known),
                current_bad=int(bad['current'].sum()), baseline_bad=int(bad['baseline'].sum()),
                newly_bad_vs_baseline=int(new.sum()), resolved_vs_baseline=int(resolved.sum()),
                current_fit_bad=int((query['current'][1] & (np.abs(query['current'][0]-clean).max(axis=-1) > 4)).sum()),
                unknown=int((~known).sum()), current_max=float(errors['current'][known].max()))
            frames.append(row)
            for field in ('current_bad', 'baseline_bad', 'newly_bad_vs_baseline', 'resolved_vs_baseline', 'current_fit_bad', 'unknown'):
                totals[field] += row[field]
            if row['current_max'] > worst['maximum']:
                y, x = np.unravel_index(np.where(known, errors['current'], -1).argmax(), known.shape)
                worst = dict(output_index=index, screen_xy=[int(x), int(y)], maximum=row['current_max'])
            if index in SAMPLES:
                np.savez_compressed(args.out/f'{name}-frame-{index:03d}.npz',
                    result=rgb8(results['current']), source=rgb8(source.image), supported=known)
            all_errors.extend(error_rows(index, donor, identity, bad['current'], new, errors,
                query['current'][0], source_fits['current'][0], clean, oracle_source, source.image,
                query_position, transformations[donor], current[identity], baseline[identity],
                case.truth.alpha[identity], case.truth.thin_appendage[identity], states[identity]))
            if name == 'grain':
                for region_name, region in user['records'].items():
                    if index != region['output_index']:
                        continue
                    x, y = region['screen_xy']
                    x0, y0, w, h = region['screenshot_region_xywh']
                    selection = np.s_[y0:y0+h, x0:x0+w]
                    regions[region_name] = dict(output_index=index, screen_xy=[x, y],
                        fixed_crop_xywh=[x0, y0, w, h],
                        representative_error={key: float(value[y, x]) for key, value in errors.items()},
                        region_bad={key: int(value[selection].sum()) for key, value in bad.items()},
                        region_max={key: float(value[selection].max()) for key, value in errors.items()})
                    panels = [np.repeat(np.repeat(rgb8(value[selection]), 3, axis=0), 3, axis=1)
                              for value in (reference, results['current'])]
                    assert cv2.imwrite(str(args.out/(region_name+'-oracle-current.png')), np.concatenate(panels, axis=1))
        assert len(all_errors) == totals['current_bad']
        reports[name] = dict(totals=dict(totals), worst=worst, frames=frames, user_regions=regions,
            source_hashes_all49_reproduced=True, baseline_float_frames_all121_reproduced=True,
            support_count_information_unchanged=True, all_arrays_byte_exact_to_baseline=clean_exact,
            canonical_risks=canonical, error_pixels=all_errors,
            error_materials=dict(Counter(row['query_material'] for row in all_errors)),
            error_mechanisms=dict(Counter(row['mechanism'] for row in all_errors)),
            error_state_codes=dict(Counter(str(row['query_state']) for row in all_errors)),
            new_error_materials=dict(Counter(row['query_material'] for row in all_errors if row['newly_bad_vs_baseline'])))
        print(name, dict(totals), worst, flush=True)
    write(args.out/'pixel-audit.json', dict(status='complete', producer_sha256=sha(__file__),
        run_freeze_sha256=sha(args.run/'all-fits-frozen.json'), baseline_freeze_sha256=sha(args.baseline/'all-fits-frozen.json'),
        verified_files=checked, user_diagnosis_sha256=sha(user_path), cases=reports,
        candidate=str(args.run.resolve()), baseline=str(args.baseline.resolve()),
        scope='post-freeze fixed-threshold comparison, not automatic decomposition or model selection',
        interpretation=dict(material='oracle alpha exactly 0/1/otherwise; outside canvas transparent',
            noise='same actual held source grain in reference and candidate; residual fitting error is separate',
            state='raw candidate diagnostic codes retained, including code3 if supplied; no inferred state remapping',
            thin='fixture-declared one-pixel appendage only, not every thin or isolated artwork feature')))


def videos(args):
    assert read(args.run/'report.json')['status'] == 'complete'
    audit = read(args.out/'pixel-audit.json')
    assert sha(args.run/'all-fits-frozen.json') == audit['run_freeze_sha256']
    assert sha(args.baseline/'all-fits-frozen.json') == audit['baseline_freeze_sha256']
    checks = []
    for name in ('clean', 'grain'):
        directory = args.run/name/'review'
        report, frozen = read(directory/'report.json'), read(directory/'render-frozen.json')
        assert sha(directory/'render-frozen.json') == report['frozen_render_sha256']
        for actual, expected in zip(audit['cases'][name]['frames'], frozen['frames'], strict=True):
            assert actual['result_sha256'] == expected['result_sha256']
            assert actual['support_sha256'] == expected['support_sha256']
        for category in ('exports', 'previews'):
            for kind, item in report[category].items():
                digest, count = hashlib.sha256(), 0
                with av.open(item['path']) as container:
                    for index, frame in enumerate(container.decode(video=0)):
                        assert frame.pts*frame.time_base == Fraction(index, 60)
                        image = frame.to_ndarray(format='bgr24')
                        digest.update(image.tobytes())
                        if category == 'exports' and index in SAMPLES:
                            with np.load(args.out/f'{name}-frame-{index:03d}.npz') as sample:
                                expected = sample['result'].copy()
                                expected[~sample['supported']] = [25, 25, 255]
                                if kind == 'result':
                                    assert np.array_equal(image, expected)
                                else:
                                    h, w = expected.shape[:2]
                                    assert np.array_equal(image[48:48+h, w:2*w], expected)
                                    assert np.array_equal(image[48:48+h, :w], sample['source'])
                        count += 1
                assert count == 121 and digest.hexdigest() == item['decoded_pixel_sha256']
                checks.append(dict(case=name, category=category, kind=kind, frames=count,
                    decoded_sha256=digest.hexdigest(), sha256=sha(item['path']), timestamps='exact index/60'))
    user = read(args.user_audit/'diagnosis.json')
    assert sha(args.user_audit/'diagnosis.json') == audit['user_diagnosis_sha256']
    fit = read(args.run/'grain/fit-frozen.json')
    context_path = Path(fit['imported_conditioned_directory'])/'fit-frozen.json'
    assert sha(context_path) == fit['imported_files'][str(context_path.resolve())]
    context = read(context_path)
    case, crops = fixture(context), {}
    for name, row in user['records'].items():
        x, y, w, h = row['screenshot_region_xywh']
        crops[name] = [max(0, min(round(x+w/2-128), 1920-256)),
                       max(0, min(round(y+h/2-160), 1080-320)), 256, 320]
    original = read(args.run/'grain/review/report.json')['exports']['result']
    digest, previous = hashlib.sha256(), None
    with ExitStack() as stack:
        container = stack.enter_context(av.open(original['path']))
        writers = {name: stack.enter_context(CheckedVideo(args.out/(name+'-detail-rgb8.mp4'),
                   (688, 1024), rate=60, expected_frames=121)) for name in crops}
        for index, frame in enumerate(container.decode(video=0)):
            assert frame.pts*frame.time_base == Fraction(index, 60)
            current = frame.to_ndarray(format='bgr24')
            digest.update(current.tobytes())
            donor = index*24//60
            if donor != previous:
                previous = donor
                source = case.source_observation(donor)
                assert _observation_hash(source) == fit['source_hashes'][str(donor)]
                noise = source.image.astype(float)-case.truth.render(source.time)
            reference = rgb8(np.clip(case.truth.render(index/60).astype(float)+noise, 0, 255).astype(np.float32))
            for name, (x, y, w, h) in crops.items():
                panel = np.zeros((688, 1024, 3), np.uint8)
                for start, image in ((0, reference), (512, current)):
                    panel[48:, start:start+512] = np.repeat(np.repeat(image[y:y+h, x:x+w], 2, axis=0), 2, axis=1)
                for xx, label in ((12, name.upper()+': oracle + held source grain'), (524, 'NEW CANDIDATE: actual rendered result')):
                    cv2.putText(panel, label, (xx, 30), cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 235, 235), 1, cv2.LINE_AA)
                writers[name].write(panel)
                if index == user['records'][name]['output_index']:
                    assert cv2.imwrite(str(args.out/(name+'-detail-representative.png')), panel)
    assert digest.hexdigest() == original['decoded_pixel_sha256']
    details = {name: dict(native_crop_xywh=crops[name], scale=2, master=writer.report,
        preview=compatible_preview(args.out/(name+'-detail-rgb8.mp4'), args.out/(name+'-detail-preview.mp4')))
        for name, writer in writers.items()}
    write(args.out/'video-audit.json', dict(status='complete', producer_sha256=sha(__file__),
        pixel_audit_sha256=sha(args.out/'pixel-audit.json'), checked_native_exports=checks,
        candidate_float_frames_verified=242, detail_videos=details,
        scope='actual new master only versus oracle policy; no baseline treatment shown'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['pixels', 'videos'])
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--user-audit', type=Path, default=ROOT/'work/decomposition-v11/user-defect-audit')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.phase == 'videos':
        if not (args.out/'pixel-audit.json').is_file() or (args.out/'video-audit.json').exists():
            parser.error('videos requires a completed pixel audit and no existing video report')
        if any(args.out.glob('*-detail-*')):
            parser.error('existing detail outputs are never overwritten')
    cv2.setNumThreads(2)
    pixels(args) if args.phase == 'pixels' else videos(args)
