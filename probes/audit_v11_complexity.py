"""Frozen complexity candidate versus two previous fits; no model selection.

Exact screenshot regions are supplied by the completed user-defect audit. Video
panels contain only the current master and the declared oracle grain policy.
"""
from contextlib import ExitStack
from fractions import Fraction
import argparse
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.hd_entry_fixture import make_hd_entry_case
from probes.audit_occupancy_graph import composite, rgb8, array_sha
from probes.audit_v11_conditioned_grain import sha, read, write
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_hd_drawing import _observation_hash

FIELDS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')


def verify_run(path, kind, checked):
    marker = read(path/'all-fits-frozen.json')
    assert marker['all_candidates_fixed_before_any_oracle_scoring']

    def verify(filename, expected):
        filename = str(Path(filename).resolve())
        if filename not in checked:
            checked[filename] = sha(filename)
        assert checked[filename] == expected, filename

    for name, expected in marker['producers'].items():
        verify(ROOT/name, expected)
        verify(path/'producers'/name, expected)
    cases = {}
    for name, record in marker['cases'].items():
        verify(path/name/'fit-frozen.json', record['fit_sha256'])
        fit = read(path/name/'fit-frozen.json')
        for item in fit['files'].values():
            verify(path/name/item['path'], item['sha256'])
        dependencies = fit['imported_files'] if kind == 'complexity' else fit['imported_baseline']['files']
        for filename, expected in dependencies.items():
            verify(filename, expected)
        cases[name] = fit
    return marker, cases


def arrays(path, fit, prefix):
    result = {}
    for identity in ('a', 'b'):
        with np.load(path/fit['files'][prefix+identity]['path'], allow_pickle=False) as archive:
            result[identity] = {field: archive[field] for field in FIELDS}
    return result


def fixture(conditioned_fit):
    metadata = read(Path(conditioned_fit['imported_baseline']['directory'])/'report.json')
    return make_hd_entry_case(noise_sigma=metadata['noise_sigma'],
        screen_shape=tuple(metadata['native_shape']), local_shape=tuple(metadata['local_shape']))


def total_template():
    return dict(current_bad=0, conditioned_bad=0, v10_bad=0, current_fit_bad=0, unknown=0,
        newly_bad_vs_conditioned=0, resolved_vs_conditioned=0,
        newly_bad_vs_v10=0, resolved_vs_v10=0)


def pixels(args):
    checked = {}
    marker, current_cases = verify_run(args.run, 'complexity', checked)
    _, conditioned_cases = verify_run(args.conditioned, 'conditioned', checked)
    _, v10_cases = verify_run(args.v10, 'occupancy', checked)
    user = read(args.user_audit/'diagnosis.json')
    reports = {}
    for name, fit in current_cases.items():
        context, old_context = conditioned_cases[name], v10_cases[name]
        assert fit['source_hashes'] == context['source_hashes'] == old_context['source_hashes']
        assert fit['conditioned_replay_all_arrays_exact'] and fit['nuisance_predictions_unchanged']
        sets = dict(current=arrays(args.run/name, fit, ''),
            conditioned=arrays(args.conditioned/name, context, 'drawing-'),
            v10=arrays(args.v10/name, old_context, ''))
        for identity in ('a', 'b'):
            for key in ('supported', 'observation_count', 'information_ratio'):
                assert all(np.array_equal(item[identity][key], sets['v10'][identity][key]) for item in sets.values())
            if name == 'clean':
                assert all(np.array_equal(item[identity][key], sets['v10'][identity][key])
                           for item in sets.values() for key in FIELDS)
        # Target reference access occurs only after all three run bindings pass.
        case = fixture(context)
        transforms = [case.source_local_to_screen(i) for i in range(49)]
        front_p, front_a = case.truth._occluder
        old_frames = {key: read(path/name/'review/render-frozen.json')['frames']
                      for key, path in (('conditioned', args.conditioned), ('v10', args.v10))}
        previous, rows, user_rows, totals = None, [], {}, total_template()
        worst = dict(maximum=-1.)
        for index in range(121):
            position = Fraction(index*24, 60)
            donor = position.numerator//position.denominator
            fraction, identity = float(position-donor), case.drawing_id_at_source(donor)
            query_position = np.rint((1-fraction)*transforms[donor][:2, 2]
                +fraction*transforms[min(48, donor+1)][:2, 2]).astype(int)
            if donor != previous:
                previous = donor
                source = case.source_observation(donor)
                assert _observation_hash(source) == fit['source_hashes'][str(donor)]
                background = case.truth.background_at(source.time)
                source_fit = {key: composite(value[identity], transforms[donor][:2, 2], background, front_p, front_a)
                              for key, value in sets.items()}
                source_known = source_fit['current'][1]
                assert all(np.array_equal(value[1], source_known) for value in source_fit.values())
                residuals = {key: source.image.astype(float)-value[0] for key, value in source_fit.items()}
                oracle_source = case.truth.render(source.time)
                oracle_residual = source.image.astype(float)-oracle_source
            background = case.truth.background_at(index/60)
            query = {key: composite(value[identity], query_position, background, front_p, front_a)
                     for key, value in sets.items()}
            query_known = query['current'][1]
            assert all(np.array_equal(value[1], query_known) for value in query.values())
            known = query_known & source_known
            results = {key: np.clip(value[0].astype(float)+residuals[key], 0, 255).astype(np.float32)
                       for key, value in query.items()}
            for key in ('conditioned', 'v10'):
                assert array_sha(results[key]) == old_frames[key][index]['result_sha256']
                assert array_sha(known) == old_frames[key][index]['support_sha256']
            clean = case.truth.render(index/60)
            reference = np.clip(clean.astype(float)+oracle_residual, 0, 255).astype(np.float32)
            errors = {key: np.abs(value-reference).max(axis=-1) for key, value in results.items()}
            bad = {key: known & (value > 4) for key, value in errors.items()}
            row = dict(output_index=index, source_id=donor, drawing_id=identity,
                result_sha256=array_sha(results['current']), support_sha256=array_sha(known),
                current_bad=int(bad['current'].sum()), conditioned_bad=int(bad['conditioned'].sum()),
                v10_bad=int(bad['v10'].sum()), unknown=int((~known).sum()),
                current_fit_bad=int((query_known & (np.abs(query['current'][0]-clean).max(axis=-1) > 4)).sum()),
                current_max=float(errors['current'][known].max()))
            for key in ('conditioned', 'v10'):
                row['newly_bad_vs_'+key] = int((bad['current'] & ~bad[key]).sum())
                row['resolved_vs_'+key] = int((bad[key] & ~bad['current']).sum())
            rows.append(row)
            for key in totals:
                totals[key] += row[key]
            if row['current_max'] > worst['maximum']:
                y, x = np.unravel_index(np.where(known, errors['current'], -1).argmax(), known.shape)
                worst = dict(output_index=index, screen_xy=[int(x), int(y)], maximum=row['current_max'])
            if index in (0, 64, 71, 79, 120):
                np.savez_compressed(args.out/f'{name}-frame-{index:03d}.npz',
                    result=rgb8(results['current']), source=rgb8(source.image), supported=known)
            if name != 'grain':
                continue
            for region_name, target in user['records'].items():
                if index != target['output_index']:
                    continue
                x, y = target['screen_xy']
                x0, y0, w, h = target['screenshot_region_xywh']
                lx, ly = np.array([x, y])-query_position
                with np.load(args.run/name/fit['files']['diagnostics-'+identity]['path']) as archive:
                    state = int(archive['state'][ly, lx])
                region = np.s_[y0:y0+h, x0:x0+w]
                user_rows[region_name] = dict(output_index=index, source_id=donor, drawing_id=identity,
                    screen_xy=[x, y], canonical_xy=[int(lx), int(ly)], state=state,
                    alpha={key: float(value[identity]['alpha'][ly, lx]) for key, value in sets.items()},
                    error={key: float(value[y, x]) for key, value in errors.items()},
                    region_bad={key: int(value[region].sum()) for key, value in bad.items()},
                    region_max={key: float(value[region].max()) for key, value in errors.items()},
                    current_fit_error=(query['current'][0][y, x].astype(float)-clean[y, x]).tolist(),
                    model_error_in_held_residual=(oracle_source[y, x].astype(float)-source_fit['current'][0][y, x]).tolist(),
                    true_source_grain=oracle_residual[y, x].tolist())
                panels = [np.repeat(np.repeat(rgb8(value[region]), 3, axis=0), 3, axis=1)
                          for value in (reference, results['current'])]
                cv2.imwrite(str(args.out/(region_name+'-oracle-current.png')), np.concatenate(panels, axis=1))
        reports[name] = dict(totals=totals, worst=worst, user_regions=user_rows, frames=rows,
            source_hashes_all49_reproduced=True, original_support_count_information_unchanged=True,
            clean_arrays_byte_exact_to_both_baselines=name == 'clean')
        print(name, totals, worst, flush=True)
    write(args.out/'pixel-audit.json', dict(status='complete', producer_sha256=sha(__file__),
        run_freeze_sha256=sha(args.run/'all-fits-frozen.json'), verified_files=checked,
        user_diagnosis_sha256=sha(args.user_audit/'diagnosis.json'), cases=reports,
        producers_verified=len(marker['producers']),
        scope='post-freeze three-treatment comparison, not model selection or automatic decomposition'))


def videos(args):
    assert read(args.run/'report.json')['status'] == 'complete'
    audit = read(args.out/'pixel-audit.json')
    assert sha(args.run/'all-fits-frozen.json') == audit['run_freeze_sha256']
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
                import hashlib
                digest, count = hashlib.sha256(), 0
                with av.open(item['path']) as container:
                    for index, frame in enumerate(container.decode(video=0)):
                        assert frame.pts*frame.time_base == Fraction(index, 60)
                        image = frame.to_ndarray(format='bgr24')
                        digest.update(image.tobytes())
                        if category == 'exports' and index in (0, 64, 71, 79, 120):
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
    context = read(args.conditioned/'grain/fit-frozen.json')
    case, crops = fixture(context), {}
    for name, row in user['records'].items():
        x, y, w, h = row['screenshot_region_xywh']
        crops[name] = [max(0, min(round(x+w/2-128), 1920-256)),
                       max(0, min(round(y+h/2-160), 1080-320)), 256, 320]
    original = read(args.run/'grain/review/report.json')['exports']['result']
    import hashlib
    digest, previous = hashlib.sha256(), None
    with ExitStack() as stack:
        container = stack.enter_context(av.open(original['path']))
        writers = {key: stack.enter_context(CheckedVideo(args.out/(key+'-detail-rgb8.mp4'),
                   (688, 1024), rate=60, expected_frames=121)) for key in crops}
        for index, frame in enumerate(container.decode(video=0)):
            assert frame.pts*frame.time_base == Fraction(index, 60)
            current = frame.to_ndarray(format='bgr24')
            digest.update(current.tobytes())
            donor = index*24//60
            if donor != previous:
                previous = donor
                source = case.source_observation(donor)
                assert _observation_hash(source) == context['source_hashes'][str(donor)]
                noise = source.image.astype(float)-case.truth.render(source.time)
            reference = rgb8(np.clip(case.truth.render(index/60).astype(float)+noise, 0, 255).astype(np.float32))
            for name, (x, y, w, h) in crops.items():
                left = np.repeat(np.repeat(reference[y:y+h, x:x+w], 2, axis=0), 2, axis=1)
                right = np.repeat(np.repeat(current[y:y+h, x:x+w], 2, axis=0), 2, axis=1)
                panel = np.zeros((688, 1024, 3), np.uint8)
                panel[48:, :512], panel[48:, 512:] = left, right
                for xx, label in ((12, name.upper()+': oracle + held source grain'),
                                  (524, 'NEW: conditioned + complexity prior')):
                    cv2.putText(panel, label, (xx, 30), cv2.FONT_HERSHEY_SIMPLEX, .62, (235, 235, 235), 1, cv2.LINE_AA)
                writers[name].write(panel)
                if index == user['records'][name]['output_index']:
                    cv2.imwrite(str(args.out/(name+'-detail-representative.png')), panel)
    assert digest.hexdigest() == original['decoded_pixel_sha256']
    details = {key: dict(native_crop_xywh=crops[key], scale=2, master=writer.report,
        preview=compatible_preview(args.out/(key+'-detail-rgb8.mp4'), args.out/(key+'-detail-preview.mp4')))
        for key, writer in writers.items()}
    write(args.out/'video-audit.json', dict(status='complete', checked_native_exports=checks,
        candidate_float_frames_verified=242, detail_videos=details,
        scope='actual current master only versus oracle policy; no old treatment shown'))
    print(json.dumps(dict(status='complete', exports=len(checks), detail_videos=list(details))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['pixels', 'videos'])
    parser.add_argument('--run', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--conditioned', type=Path, default=ROOT/'work/decomposition-v11/conditioned-grain-review')
    parser.add_argument('--v10', type=Path, default=ROOT/'work/decomposition-v10/occupancy-review-v2')
    parser.add_argument('--user-audit', type=Path, default=ROOT/'work/decomposition-v11/user-defect-audit')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.phase == 'pixels':
        if args.out.exists():
            parser.error('pixels requires a fresh output directory')
        if not (args.run/'all-fits-frozen.json').is_file():
            parser.error('all-fits-frozen marker must exist before audit output or reference access')
        args.out.mkdir(parents=True)
    elif not (args.out/'pixel-audit.json').is_file() or (args.out/'video-audit.json').exists():
        parser.error('videos requires a completed pixel audit and no prior video report')
    if args.phase == 'videos' and any(args.out.glob('*-detail-*')):
        parser.error('existing detail outputs are never overwritten')
    cv2.setNumThreads(2)
    pixels(args) if args.phase == 'pixels' else videos(args)
