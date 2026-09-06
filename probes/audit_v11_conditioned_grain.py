"""Independent post-freeze conditioned-grain comparison and user-region videos.

This does not fit, change masks, or choose model settings. Exact screenshot
regions/coordinates come from the separately frozen user-defect audit.
"""
from contextlib import ExitStack
from fractions import Fraction
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.hd_entry_fixture import make_hd_entry_case
from probes.audit_occupancy_graph import composite, rgb8, array_sha
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_hd_drawing import _observation_hash

FIELDS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def verify_frozen(run, *, conditioned):
    frozen = read(run/'all-fits-frozen.json')
    assert frozen['all_candidates_fixed_before_any_oracle_scoring']
    for name, digest in frozen['producers'].items():
        assert sha(ROOT/name) == sha(run/'producers'/name) == digest, name
    cases = {}
    for name, row in frozen['cases'].items():
        assert sha(run/name/'fit-frozen.json') == row['fit_sha256']
        fit = read(run/name/'fit-frozen.json')
        for item in fit['files'].values():
            assert sha(run/name/item['path']) == item['sha256'], item['path']
        for path, digest in fit['imported_baseline']['files'].items():
            assert sha(path) == digest
        if conditioned:
            model = read(run/name/fit['grain_model_report'])
            assert model['source_ids'] == list(range(49))
            with zipfile.ZipFile(run/name/fit['files']['grain-model']['path']) as archive:
                shapes = {}
                for member in archive.namelist():
                    with archive.open(member) as stream:
                        version = np.lib.format.read_magic(stream)
                        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                        shape, _, dtype = reader(stream)
                        assert not dtype.hasobject
                        shapes[member] = dict(shape=list(shape), dtype=str(dtype))
                assert shapes['predictions.npy']['shape'] == [49, 1080, 1920, 3]
            fit['_audited_model_arrays'] = shapes
        cases[name] = fit
    return frozen, cases


def load_arrays(directory, fit, prefix):
    result = {}
    for identity in ('a', 'b'):
        with np.load(directory/fit['files'][prefix+identity]['path'], allow_pickle=False) as archive:
            result[identity] = {key: archive[key] for key in FIELDS}
    return result


def case_from_fit(fit):
    metadata = read(Path(fit['imported_baseline']['directory'])/'report.json')
    return make_hd_entry_case(noise_sigma=metadata['noise_sigma'],
        screen_shape=tuple(metadata['native_shape']), local_shape=tuple(metadata['local_shape']))


def pixels(args):
    new_marker, new_cases = verify_frozen(args.run, conditioned=True)
    _, old_cases = verify_frozen(args.previous, conditioned=False)
    user = read(args.user_audit/'diagnosis.json')
    matches = read(args.user_audit/'matches.json')
    for row in matches['matches'].values():
        assert sha(row['screenshot']) == row['screenshot_sha256']
    reports = {}
    for name, fit in new_cases.items():
        previous = old_cases[name]
        assert fit['source_hashes'] == previous['source_hashes']
        assert fit['imported_baseline']['files'] == previous['imported_baseline']['files']
        new = load_arrays(args.run/name, fit, 'drawing-')
        old = load_arrays(args.previous/name, previous, '')
        conditioned = load_arrays(args.run/name, fit, 'independent-')
        baseline_file = read(Path(fit['imported_baseline']['directory'])/'fit-frozen.json')
        # Original v8 files have their own schema, so baseline byte equivalence is
        # independently checked against the already verified v10 clean bypass.
        clean_exact = all(np.array_equal(new[k][field], old[k][field])
                          and np.array_equal(conditioned[k][field], old[k][field])
                          for k in old for field in FIELDS)
        if name == 'clean':
            assert clean_exact
        for identity in old:
            for field in ('supported', 'observation_count', 'information_ratio'):
                assert np.array_equal(new[identity][field], old[identity][field])
                assert np.array_equal(conditioned[identity][field], old[identity][field])
        case = case_from_fit(fit)
        transforms = [case.source_local_to_screen(i) for i in range(49)]
        front_p, front_a = case.truth._occluder
        old_render = read(args.previous/name/'review/render-frozen.json')['frames']
        rows, point_rows, previous_id = [], {}, None
        totals = dict(previous_bad=0, current_bad=0, newly_bad=0, resolved=0,
                      previous_fit_bad=0, current_fit_bad=0, unknown=0)
        source_verified, worst = [], dict(maximum=-1.)
        for index in range(121):
            position = Fraction(index*24, 60)
            donor = position.numerator//position.denominator
            identity, fraction = case.drawing_id_at_source(donor), float(position-donor)
            query_position = np.rint((1-fraction)*transforms[donor][:2, 2]
                +fraction*transforms[min(48, donor+1)][:2, 2]).astype(int)
            if donor != previous_id:
                previous_id = donor
                source = case.source_observation(donor)
                assert _observation_hash(source) == fit['source_hashes'][str(donor)]
                source_verified.append(donor)
                background = case.truth.background_at(source.time)
                previous_source, source_support = composite(old[identity], transforms[donor][:2, 2], background, front_p, front_a)
                current_source, other_support = composite(new[identity], transforms[donor][:2, 2], background, front_p, front_a)
                assert np.array_equal(source_support, other_support)
                previous_residual = source.image.astype(float)-previous_source
                current_residual = source.image.astype(float)-current_source
                oracle_source = case.truth.render(source.time)
                oracle_residual = source.image.astype(float)-oracle_source
            time = float(Fraction(index, 60))
            background = case.truth.background_at(time)
            previous_fit, query_support = composite(old[identity], query_position, background, front_p, front_a)
            current_fit, other_support = composite(new[identity], query_position, background, front_p, front_a)
            assert np.array_equal(query_support, other_support)
            known = source_support & query_support
            previous_result = np.clip(previous_fit.astype(float)+previous_residual, 0, 255).astype(np.float32)
            current_result = np.clip(current_fit.astype(float)+current_residual, 0, 255).astype(np.float32)
            assert array_sha(previous_result) == old_render[index]['result_sha256']
            assert array_sha(known) == old_render[index]['support_sha256']
            clean = case.truth.render(time)
            reference = np.clip(clean.astype(float)+oracle_residual, 0, 255).astype(np.float32)
            before, after = (np.abs(value-reference).max(axis=-1) for value in (previous_result, current_result))
            bad_old, bad_new = known & (before > 4), known & (after > 4)
            row = dict(output_index=index, source_id=donor, drawing_id=identity,
                result_sha256=array_sha(current_result), support_sha256=array_sha(known),
                previous_bad=int(bad_old.sum()), current_bad=int(bad_new.sum()),
                newly_bad=int((bad_new & ~bad_old).sum()), resolved=int((bad_old & ~bad_new).sum()),
                previous_fit_bad=int((query_support & (np.abs(previous_fit-clean).max(axis=-1) > 4)).sum()),
                current_fit_bad=int((query_support & (np.abs(current_fit-clean).max(axis=-1) > 4)).sum()),
                unknown=int((~known).sum()), previous_max=float(before[known].max()), current_max=float(after[known].max()))
            rows.append(row)
            for key in totals:
                totals[key] += row[key]
            if row['current_max'] > worst['maximum']:
                y, x = np.unravel_index(np.where(known, after, -1).argmax(), known.shape)
                worst = dict(output_index=index, screen_xy=[int(x), int(y)], maximum=row['current_max'])
            if index in (0, 64, 71, 79, 120):
                np.savez_compressed(args.out/f'{name}-frame-{index:03d}.npz',
                    result=rgb8(current_result), source=rgb8(source.image), supported=known)
            if name == 'grain':
                for region_name, target in user['records'].items():
                    if index != target['output_index']:
                        continue
                    x, y = target['screen_xy']
                    x0, y0, w, h = target['screenshot_region_xywh']
                    region = np.s_[y0:y0+h, x0:x0+w]
                    lx, ly = np.array([x, y])-query_position
                    with np.load(args.run/name/fit['files']['diagnostics-'+identity]['path']) as archive:
                        state = int(archive['state'][ly, lx])
                    point_rows[region_name] = dict(output_index=index, source_id=donor, drawing_id=identity,
                        screen_xy=[x, y], canonical_xy=[int(lx), int(ly)], state=state,
                        previous_alpha=float(old[identity]['alpha'][ly, lx]), alpha=float(new[identity]['alpha'][ly, lx]),
                        previous_error=float(before[y, x]), current_error=float(after[y, x]),
                        current_fit_error=(current_fit[y, x].astype(float)-clean[y, x]).tolist(),
                        model_error_in_held_residual=(oracle_source[y, x].astype(float)-current_source[y, x]).tolist(),
                        true_source_grain=oracle_residual[y, x].tolist(),
                        previous_region_bad=int(bad_old[region].sum()), current_region_bad=int(bad_new[region].sum()),
                        current_region_max=float(after[region].max()),
                        pixel_previous=previous_result[y, x].tolist(), pixel_current=current_result[y, x].tolist(),
                        oracle_grain_reference=reference[y, x].tolist())
                    left = cv2.resize(rgb8(reference[region]), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                    right = cv2.resize(rgb8(current_result[region]), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                    cv2.imwrite(str(args.out/(region_name+'-oracle-current.png')), np.concatenate((left, right), axis=1))
        assert source_verified == list(range(49))
        reports[name] = dict(totals=totals, worst=worst, user_regions=point_rows, frames=rows,
            all49_source_hashes_reproduced=True, clean_baseline_arrays_exact=clean_exact,
            original_support_count_information_unchanged=True, model_array_headers=fit['_audited_model_arrays'])
        print(name, totals, worst, flush=True)
    write(args.out/'pixel-audit.json', dict(status='complete', producer_sha256=sha(__file__),
        run=str(args.run), previous=str(args.previous), run_freeze_sha256=sha(args.run/'all-fits-frozen.json'),
        previous_freeze_sha256=sha(args.previous/'all-fits-frozen.json'), user_audit=str(args.user_audit),
        user_diagnosis_sha256=sha(args.user_audit/'diagnosis.json'), producers_verified=len(new_marker['producers']),
        cases=reports, scope='post-freeze source-bound RGB evaluation; no fitting or model selection'))


def videos(args):
    assert read(args.run/'report.json')['status'] == 'complete'
    audit = read(args.out/'pixel-audit.json')
    assert sha(args.run/'all-fits-frozen.json') == audit['run_freeze_sha256']
    checks = []
    for case_name in ('clean', 'grain'):
        directory = args.run/case_name/'review'
        report, render = read(directory/'report.json'), read(directory/'render-frozen.json')
        assert sha(directory/'render-frozen.json') == report['frozen_render_sha256']
        for row, frozen in zip(audit['cases'][case_name]['frames'], render['frames'], strict=True):
            assert row['result_sha256'] == frozen['result_sha256']
            assert row['support_sha256'] == frozen['support_sha256']
        for category in ('exports', 'previews'):
            for kind, bound in report[category].items():
                digest, count = hashlib.sha256(), 0
                with av.open(bound['path']) as container:
                    for index, frame in enumerate(container.decode(video=0)):
                        assert frame.pts*frame.time_base == Fraction(index, 60)
                        image = frame.to_ndarray(format='bgr24')
                        digest.update(image.tobytes())
                        if category == 'exports' and index in (0, 64, 71, 79, 120):
                            with np.load(args.out/f'{case_name}-frame-{index:03d}.npz') as sample:
                                expected = sample['result'].copy()
                                expected[~sample['supported']] = [25, 25, 255]
                                if kind == 'result':
                                    assert np.array_equal(image, expected)
                                else:
                                    h, w = expected.shape[:2]
                                    assert np.array_equal(image[48:48+h, w:2*w], expected)
                                    assert np.array_equal(image[48:48+h, :w], sample['source'])
                        count += 1
                assert count == 121 and digest.hexdigest() == bound['decoded_pixel_sha256']
                checks.append(dict(case=case_name, category=category, kind=kind, frames=count,
                    sha256=sha(bound['path']), decoded_sha256=digest.hexdigest(), timestamps='exact index/60'))
    user = read(args.user_audit/'diagnosis.json')
    assert sha(args.user_audit/'diagnosis.json') == audit['user_diagnosis_sha256']
    fit = read(args.run/'grain/fit-frozen.json')
    case = case_from_fit(fit)
    crops = {}
    for name, row in user['records'].items():
        x, y, w, h = row['screenshot_region_xywh']
        cx, cy = x+w/2, y+h/2
        crops[name] = [max(0, min(round(cx-128), 1920-256)), max(0, min(round(cy-160), 1080-320)), 256, 320]
    result_report = read(args.run/'grain/review/report.json')['exports']['result']
    digest, previous_id = hashlib.sha256(), None
    with ExitStack() as stack:
        container = stack.enter_context(av.open(result_report['path']))
        writers = {name: stack.enter_context(CheckedVideo(args.out/(name+'-detail-rgb8.mp4'),
            (688, 1024), rate=60, expected_frames=121)) for name in crops}
        for index, frame in enumerate(container.decode(video=0)):
            assert frame.pts*frame.time_base == Fraction(index, 60)
            current = frame.to_ndarray(format='bgr24')
            digest.update(current.tobytes())
            donor = index*24//60
            if donor != previous_id:
                previous_id = donor
                source = case.source_observation(donor)
                assert _observation_hash(source) == fit['source_hashes'][str(donor)]
                oracle_residual = source.image.astype(float)-case.truth.render(source.time)
            reference = rgb8(np.clip(case.truth.render(index/60).astype(float)+oracle_residual, 0, 255).astype(np.float32))
            for name, (x, y, w, h) in crops.items():
                left = np.repeat(np.repeat(reference[y:y+h, x:x+w], 2, axis=0), 2, axis=1)
                right = np.repeat(np.repeat(current[y:y+h, x:x+w], 2, axis=0), 2, axis=1)
                panel = np.zeros((688, 1024, 3), np.uint8)
                panel[48:, :512], panel[48:, 512:] = left, right
                for xx, label in ((12, name.upper()+': oracle + held source grain'), (524, 'NEW: conditioned grain + occupancy')):
                    cv2.putText(panel, label, (xx, 30), cv2.FONT_HERSHEY_SIMPLEX, .62, (235, 235, 235), 1, cv2.LINE_AA)
                writers[name].write(panel)
                if index == user['records'][name]['output_index']:
                    cv2.imwrite(str(args.out/(name+'-detail-representative.png')), panel)
    assert digest.hexdigest() == result_report['decoded_pixel_sha256']
    details = {name: dict(native_crop_xywh=crops[name], scale=2, master=writer.report,
        preview=compatible_preview(args.out/(name+'-detail-rgb8.mp4'), args.out/(name+'-detail-preview.mp4')))
        for name, writer in writers.items()}
    write(args.out/'video-audit.json', dict(status='complete', checked_native_exports=checks,
        candidate_float_frames_verified=242, detail_videos=details,
        scope='new master crops versus oracle policy only; fixed predeclared user regions; no old treatment onscreen'))
    print(json.dumps(dict(status='complete', native_exports=len(checks), detail_videos=list(details))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['pixels', 'videos'])
    parser.add_argument('--run', type=Path, default=ROOT/'work/decomposition-v11/conditioned-grain-review')
    parser.add_argument('--previous', type=Path, default=ROOT/'work/decomposition-v10/occupancy-review-v2')
    parser.add_argument('--user-audit', type=Path, default=ROOT/'work/decomposition-v11/user-defect-audit')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.phase == 'pixels':
        if args.out.exists():
            parser.error('pixels requires a fresh output directory')
        args.out.mkdir(parents=True)
    elif not (args.out/'pixel-audit.json').is_file() or (args.out/'video-audit.json').exists():
        parser.error('videos requires the completed pixel audit and no existing video report')
    if args.phase == 'videos' and any(args.out.glob('*-detail-*')):
        parser.error('detail output exists; historical exports are never overwritten')
    cv2.setNumThreads(2)
    pixels(args) if args.phase == 'pixels' else videos(args)
