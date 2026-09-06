"""Post-freeze occupancy audit; never fits or selects a candidate."""
from fractions import Fraction
import argparse
import hashlib
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.inverse_drawing import CompositeObservation
from cadence.occupancy_graph import _fingerprint
from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_hd_drawing import _observation_hash
from probes.probe_v8_current_fit_residual import load_imported_fit


RUN = ROOT/'work/decomposition-v10/occupancy-review-v2'
OUT = ROOT/'work/decomposition-v10/occupancy-independent-audit'
ARRAYS = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    a = np.ascontiguousarray(value)
    digest = hashlib.sha256(a.dtype.str.encode()+str(a.shape).encode())
    digest.update(memoryview(a).cast('B'))
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def composite(arrays, translation, background, front_p, front_a):
    """Independent integer slices, no production drawing renderer or sampler."""
    dx, dy = map(int, translation)
    h, w = arrays['alpha'].shape
    H, W = background.shape[:2]
    x0, x1, y0, y1 = max(0, -dx), min(w, W-dx), max(0, -dy), min(h, H-dy)
    result = background.copy()
    supported = np.ones((H, W), bool)
    if x0 < x1 and y0 < y1:
        local, screen = np.s_[y0:y1, x0:x1], np.s_[y0+dy:y1+dy, x0+dx:x1+dx]
        result[screen] = arrays['premultiplied'][local]+(1-arrays['alpha'][local][..., None])*background[screen]
        supported[screen] = arrays['supported'][local]
    result = front_p+(1-front_a[..., None])*result
    return result, supported | (front_a == 1)


def rgb8(frame):
    return np.clip(np.rint(frame), 0, 255).astype(np.uint8)


def bindings():
    frozen = load(RUN/'all-fits-frozen.json')
    assert frozen['all_candidates_fixed_before_any_oracle_scoring']
    for name, digest in frozen['producers'].items():
        assert sha(ROOT/name) == sha(RUN/'producers'/name) == digest, name
    cases = {}
    for name, record in frozen['cases'].items():
        path = RUN/name/'fit-frozen.json'
        assert sha(path) == record['fit_sha256']
        fit = load(path)
        for item in fit['files'].values():
            assert sha(RUN/name/item['path']) == item['sha256']
        for path, digest in fit['imported_baseline']['files'].items():
            assert sha(path) == digest
        cases[name] = fit
    return frozen, cases


def pixels():
    frozen, cases = bindings()
    reports = {}
    for name, fit in cases.items():
        baseline, metadata, _ = load_imported_fit(fit['imported_baseline']['directory'], fit_format='full-input')
        old = {key: {field: getattr(drawing, field) for field in ARRAYS} for key, drawing in baseline.items()}
        new, diagnostics, canonical = {}, {}, {}
        for key in old:
            with np.load(RUN/name/fit['files'][key]['path']) as archive:
                new[key] = {field: archive[field] for field in ARRAYS}
            with np.load(RUN/name/fit['files']['diagnostics-'+key]['path']) as archive:
                diagnostics[key] = {field: archive[field] for field in archive.files}
            for field in ('supported', 'observation_count', 'information_ratio'):
                assert np.array_equal(old[key][field], new[key][field])
            if name == 'clean':
                assert all(np.array_equal(old[key][field], new[key][field]) for field in ARRAYS)
                assert not fit['drawings'][key]['occupancy']['active']
        case = make_hd_entry_case(noise_sigma=metadata['noise_sigma'],
            screen_shape=tuple(metadata['native_shape']), local_shape=tuple(metadata['local_shape']))
        for key in old:
            truth = case.truth.alpha[key]
            state, known = diagnostics[key]['state'], new[key]['supported']
            canonical[key] = dict(known_pixels=int(known.sum()), unknown_pixels=int((~known).sum()),
                opaque_prior_on_true_transparent=int(((state == 1) & (truth == 0)).sum()),
                transparent_prior_on_true_opaque=int(((state == 0) & (truth == 1)).sum()),
                true_partial_snapped=int((known & (truth > 0) & (truth < 1) & ((state == 0) | (state == 1))).sum()),
                known_alpha_error_max=float(np.abs(new[key]['alpha']-truth)[known].max()))
        source_bindings = {int(k): v for k, v in fit['source_hashes'].items()}
        own_bindings = {r['source_id']: r['sha256'] for item in fit['drawings'].values()
                        for r in item['occupancy']['sources']}
        matrices = [case.source_local_to_screen(i) for i in range(49)]
        front_p, front_a = case.truth._occluder
        rows, previous, totals, worst = [], None, dict(old_bad=0, new_bad=0, newly_bad=0, resolved=0,
            old_fit_bad=0, new_fit_bad=0, unknown=0), (-1., None)
        for index in range(121):
            position = Fraction(index*24, 60)
            source_id = position.numerator//position.denominator
            identity = case.drawing_id_at_source(source_id)
            fraction = float(position-source_id)
            translation = np.rint((1-fraction)*matrices[source_id][:2, 2]
                                 +fraction*matrices[min(48, source_id+1)][:2, 2]).astype(int)
            if source_id != previous:
                previous = source_id
                observation = case.source_observation(source_id)
                assert _observation_hash(observation) == source_bindings[source_id]
                bound = CompositeObservation(**vars(observation))
                assert _fingerprint(bound) == own_bindings[source_id]
                source_background = case.truth.background_at(observation.time)
                source_old, old_support = composite(old[identity], matrices[source_id][:2, 2], source_background, front_p, front_a)
                source_new, new_support = composite(new[identity], matrices[source_id][:2, 2], source_background, front_p, front_a)
                assert np.array_equal(old_support, new_support)
                old_residual = observation.image.astype(float)-source_old
                new_residual = observation.image.astype(float)-source_new
                oracle_residual = observation.image.astype(float)-case.truth.render(observation.time)
                for estimate, residual in ((source_old, old_residual), (source_new, new_residual)):
                    assert np.array_equal(np.clip(estimate.astype(float)+residual, 0, 255).astype(np.float32), observation.image)
            time = float(Fraction(index, 60))
            background = case.truth.background_at(time)
            old_fit, query_support = composite(old[identity], translation, background, front_p, front_a)
            new_fit, new_query_support = composite(new[identity], translation, background, front_p, front_a)
            assert np.array_equal(query_support, new_query_support)
            known = query_support & old_support
            old_result = np.clip(old_fit.astype(float)+old_residual, 0, 255).astype(np.float32)
            new_result = np.clip(new_fit.astype(float)+new_residual, 0, 255).astype(np.float32)
            clean = case.truth.render(time)
            reference = np.clip(clean.astype(float)+oracle_residual, 0, 255).astype(np.float32)
            old_error, new_error = (np.abs(result-reference).max(axis=-1) for result in (old_result, new_result))
            bad_old, bad_new = known & (old_error > 4), known & (new_error > 4)
            row = dict(output_index=index, donor=source_id, result_sha256=array_sha(new_result),
                support_sha256=array_sha(known), old_bad=int(bad_old.sum()), new_bad=int(bad_new.sum()),
                newly_bad=int((bad_new & ~bad_old).sum()), resolved=int((bad_old & ~bad_new).sum()),
                old_fit_bad=int((query_support & (np.abs(old_fit-clean).max(axis=-1) > 4)).sum()),
                new_fit_bad=int((query_support & (np.abs(new_fit-clean).max(axis=-1) > 4)).sum()),
                unknown=int((~known).sum()), old_max=float(old_error[known].max()), new_max=float(new_error[known].max()))
            rows.append(row)
            for field in totals:
                totals[field] += row[field]
            if row['new_max'] > worst[0]:
                y, x = np.unravel_index(np.where(known, new_error, -1).argmax(), known.shape)
                worst = row['new_max'], dict(output_index=index, xy=[int(x), int(y)], maximum=row['new_max'])
                if name == 'grain':
                    cv2.imwrite(str(OUT/'worst-result.png'), rgb8(new_result))
                    cv2.imwrite(str(OUT/'worst-reference.png'), rgb8(reference))
                    x0, y0 = max(0, min(int(x)-130, case.screen_shape[1]-260)), max(0, min(int(y)-130, case.screen_shape[0]-260))
                    panels = []
                    for label, value in (('Policy reference', reference), ('Old baseline', old_result), ('Occupancy prior', new_result)):
                        crop = np.repeat(np.repeat(rgb8(value[y0:y0+260, x0:x0+260]), 2, axis=0), 2, axis=1)
                        panel = np.zeros((552, 520, 3), np.uint8)
                        panel[32:] = crop
                        cv2.putText(panel, label, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
                        panels.append(panel)
                    cv2.imwrite(str(OUT/'worst-crop.png'), np.concatenate(panels, axis=1))
            if index in (0, 54, 73, 84, 120):
                path = OUT/f'{name}-frame-{index:03d}.npz'
                np.savez_compressed(path, result=rgb8(new_result), source=rgb8(observation.image), supported=known)
        reports[name] = dict(totals=totals, worst=worst[1], canonical=canonical, frames=rows,
            all49_source_and_occupancy_hashes_reproduced=True, source_anchors_exact=True,
            all_baseline_arrays_exact=name == 'clean')
        print(name, totals, worst[1], flush=True)
    bindings()
    result = dict(status='complete', producer_sha256=sha(__file__), original_freeze_sha256=sha(RUN/'all-fits-frozen.json'),
        producers_verified=len(frozen['producers']), cases=reports,
        scope='post-freeze independent integer compositor, no fitting or model selection')
    with (OUT/'pixel-audit.json').open('x') as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False)+'\n')


def videos():
    bindings()
    main, audit = load(RUN/'report.json'), load(OUT/'pixel-audit.json')
    assert main['status'] == 'complete'
    assert audit['original_freeze_sha256'] == sha(RUN/'all-fits-frozen.json')
    checks = []
    for name in ('clean', 'grain'):
        review = RUN/name/'review'
        report, render = load(review/'report.json'), load(review/'render-frozen.json')
        assert sha(review/'render-frozen.json') == report['frozen_render_sha256']
        for row, bound in zip(audit['cases'][name]['frames'], render['frames'], strict=True):
            assert row['output_index'] == bound['output_index']
            assert row['result_sha256'] == bound['result_sha256']
            assert row['support_sha256'] == bound['support_sha256']
        for category in ('exports', 'previews'):
            for kind, bound in report[category].items():
                path = Path(bound['path'])
                digest = hashlib.sha256()
                with av.open(str(path)) as container:
                    stream = container.streams.video[0]
                    assert stream.average_rate == Fraction(60, 1)
                    count = 0
                    for index, frame in enumerate(container.decode(stream)):
                        assert frame.pts*frame.time_base == Fraction(index, 60)
                        image = frame.to_ndarray(format='bgr24')
                        digest.update(image.tobytes())
                        if category == 'exports' and index in (0, 54, 73, 84, 120):
                            with np.load(OUT/f'{name}-frame-{index:03d}.npz') as sample:
                                expected = sample['result'].copy()
                                expected[~sample['supported']] = [25, 25, 255]
                                if kind == 'result':
                                    assert np.array_equal(image, expected)
                                else:
                                    h, w = expected.shape[:2]
                                    assert np.array_equal(image[48:48+h, w:2*w], expected)
                                    assert np.array_equal(image[48:48+h, :w], sample['source'])
                        count += 1
                assert count == 121
                assert digest.hexdigest() == bound['decoded_pixel_sha256']
                expected_file = bound.get('file_sha256')
                if expected_file:
                    assert sha(path) == expected_file
                checks.append(dict(case=name, category=category, kind=kind, frames=count,
                    decoded_sha256=digest.hexdigest(), file_sha256=sha(path), time_grid='exact index/60'))
    result = dict(status='complete', producer_sha256=sha(__file__), candidate_float_frames_bound=242,
        checked_videos=checks, sampled_master_frames_and_comparison_panels_exact=[0, 54, 73, 84, 120])
    with (OUT/'video-audit.json').open('x') as handle:
        handle.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(status='complete', checked_videos=len(checks))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['pixels', 'videos'])
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    RUN, OUT = args.run.resolve(), args.out.resolve()
    if args.phase == 'pixels':
        if OUT.exists():
            parser.error('pixels requires a fresh output directory; historical audits are never overwritten')
        OUT.mkdir(parents=True)
    elif not (OUT/'pixel-audit.json').is_file() or (OUT/'video-audit.json').exists():
        parser.error('videos requires the prior pixel audit and no existing video-audit.json')
    cv2.setNumThreads(2)
    pixels() if args.phase == 'pixels' else videos()
