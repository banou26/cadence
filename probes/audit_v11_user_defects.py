"""Post-freeze localization of user screenshots and source-error attribution."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN = ROOT/'work/decomposition-v10/occupancy-review-v2/grain'
SCREENSHOTS = {
    'masonry': '/home/banou/screenshots/2026-09/2026-09-06-23-22-58-ptkki2.png',
    'tree': '/home/banou/screenshots/2026-09/2026-09-06-23-24-29-n6wcju.png',
    'coat': '/home/banou/screenshots/2026-09/2026-09-06-23-24-50-h1kuec.png',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def frames():
    path = Path(read(RUN/'review/report.json')['exports']['result']['path'])
    result = []
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            assert frame.pts*frame.time_base == Fraction(index, 60)
            result.append(frame.to_ndarray(format='bgr24')[:, :1120].copy())
    assert len(result) == 121
    return result, path


def match(out):
    images, video = frames()
    small = [cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5,
                        interpolation=cv2.INTER_AREA) for image in images]
    ratios = np.geomspace(.25, 2., 38)
    matches = {}
    for name, filename in SCREENSHOTS.items():
        screenshot = cv2.imread(filename)
        gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        candidates = []
        for ratio in ratios:
            size = (round(w*ratio*.5), round(h*ratio*.5))
            if min(size) < 10 or size[0] >= small[0].shape[1] or size[1] >= small[0].shape[0]:
                continue
            template = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            for index, image in enumerate(small):
                score = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
                _, value, _, xy = cv2.minMaxLoc(score)
                candidates.append(dict(index=index, ratio=float(ratio), xy=[2*xy[0], 2*xy[1]], coarse=float(value)))
        candidates.sort(key=lambda row: -row['coarse'])
        fine = []
        for row in candidates[:80]:
            image = images[row['index']]
            x, y = row['xy']
            for ratio in np.linspace(row['ratio']*.96, row['ratio']*1.04, 17):
                tw, th = round(w*ratio), round(h*ratio)
                x0, y0 = max(0, x-10), max(0, y-10)
                roi = image[y0:min(image.shape[0], y+th+10), x0:min(image.shape[1], x+tw+10)]
                if roi.shape[0] < th or roi.shape[1] < tw:
                    continue
                template = cv2.resize(screenshot, (tw, th), interpolation=cv2.INTER_AREA)
                scores = cv2.matchTemplate(roi, template, cv2.TM_SQDIFF)
                value, _, xy, _ = cv2.minMaxLoc(scores)
                xx, yy = x0+xy[0], y0+xy[1]
                difference = image[yy:yy+th, xx:xx+tw].astype(float)-template
                fine.append(dict(index=row['index'], ratio=float(ratio), xywh=[xx, yy, tw, th],
                                 rmse=float(np.sqrt(np.mean(difference*difference))), coarse=row['coarse']))
        fine.sort(key=lambda row: row['rmse'])
        best = fine[0]
        x, y, w, h = best['xywh']
        crop = images[best['index']][y:y+h, x:x+w]
        cv2.imwrite(str(out/(name+'-matched-native.png')), crop)
        aligned = cv2.resize(crop, screenshot.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(out/(name+'-registration.png')), np.concatenate((screenshot, aligned), axis=1))
        matches[name] = dict(best=best, alternatives=fine[:12], screenshot=filename, screenshot_sha256=sha(filename))
        print(name, best, flush=True)
    write(out/'matches.json', dict(video=str(video), video_sha256=sha(video), matches=matches,
        method='full121 frozen master search; source/screenshot RGB only, no oracle matching',
        limitations='Screenshot scaling and preview compression can leave adjacent held frames indistinguishable.'))


def measure(out):
    from cadence.inverse_drawing import InverseDrawing
    from eval.hd_entry_fixture import make_hd_entry_case
    from probes.probe_hd_drawing import _observation_hash, composite_drawing, sample_track
    from probes.probe_v8_current_fit_residual import load_imported_fit
    from probes.probe_v8_observed_residual import _array_hash
    matching, fit = read(out/'matches.json'), read(RUN/'fit-frozen.json')
    freeze = read(RUN.parent/'all-fits-frozen.json')
    assert freeze['all_candidates_fixed_before_any_oracle_scoring']
    assert sha(RUN/'fit-frozen.json') == freeze['cases']['grain']['fit_sha256']
    for name, digest in freeze['producers'].items():
        assert sha(ROOT/name) == sha(RUN.parent/'producers'/name) == digest
    assert sha(matching['video']) == matching['video_sha256']
    baseline, metadata, _ = load_imported_fit(fit['imported_baseline']['directory'], fit_format='full-input')
    case = make_hd_entry_case(noise_sigma=metadata['noise_sigma'],
        screen_shape=tuple(metadata['native_shape']), local_shape=tuple(metadata['local_shape']))
    drawings, states = {}, {}
    fields = ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio')
    for identity in baseline:
        row = fit['files'][identity]
        assert sha(RUN/row['path']) == row['sha256']
        with np.load(RUN/row['path']) as arrays:
            drawings[identity] = InverseDrawing(identity, *(arrays[k] for k in fields), True,
                                                fit['drawings'][identity]['drawing'])
        with np.load(RUN/fit['files']['diagnostics-'+identity]['path']) as arrays:
            states[identity] = {key: arrays[key] for key in arrays.files}
    front_p, front_a = case.truth._occluder
    matrices = np.stack([case.source_local_to_screen(i) for i in range(49)])
    ids = [case.drawing_id_at_source(i) for i in range(49)]
    frozen_frames = read(RUN/'review/render-frozen.json')['frames']
    records, points = {}, {}
    for name, match in matching['matches'].items():
        best = match['best']
        index = best['index']
        track = sample_track(matrices, ids, index, source_rate=24)
        source = case.source_observation(track.source_index)
        assert _observation_hash(source) == fit['source_hashes'][str(source.source_id)]
        query_fit, supported = composite_drawing(drawings[track.drawing_id], track.matrix,
            case.truth.background_at(index/60), front_p, front_a)
        source_fit, source_supported = composite_drawing(drawings[track.drawing_id], source.local_to_screen,
            case.truth.background_at(source.time), front_p, front_a)
        source_truth, query_truth = case.truth.render(source.time), case.truth.render(index/60)
        grain = source.image.astype(float)-source_truth
        residual = source.image.astype(float)-source_fit
        output = np.clip(query_fit.astype(float)+residual, 0, 255).astype(np.float32)
        reference = np.clip(query_truth.astype(float)+grain, 0, 255).astype(np.float32)
        assert _array_hash(output) == frozen_frames[index]['result_sha256']
        known = supported & source_supported
        difference = np.abs(output-reference).max(axis=-1)
        x0, y0, width, height = best['xywh']
        region = np.zeros(known.shape, bool)
        region[y0:y0+height, x0:x0+width] = True
        region &= known
        # The screenshot defines the region before truth; now select the worst
        # supported defect there, not a favorable pixel or fitted-data mask.
        y, x = np.unravel_index(np.where(region, difference, -1).argmax(), region.shape)
        local_query = np.array([x, y])-track.matrix[:2, 2].astype(int)
        local_source = np.array([x, y])-source.local_to_screen[:2, 2].astype(int)
        evidence = {}
        for role, local in (('query', local_query), ('source', local_source)):
            lx, ly = map(int, local)
            assert 0 <= ly < case.local_shape[0] and 0 <= lx < case.local_shape[1]
            drawing, original, diagnostic = drawings[track.drawing_id], baseline[track.drawing_id], states[track.drawing_id]
            evidence[role] = dict(canonical_xy=[lx, ly], state=int(diagnostic['state'][ly, lx]),
                alpha=float(drawing.alpha[ly, lx]), premultiplied=drawing.premultiplied[ly, lx].tolist(),
                baseline_alpha=float(original.alpha[ly, lx]), baseline_premultiplied=original.premultiplied[ly, lx].tolist(),
                true_alpha=float(case.truth.alpha[track.drawing_id][ly, lx]),
                count=int(drawing.observation_count[ly, lx]),
                unary=diagnostic['unary'][ly, lx].tolist(),
                endpoint_admissible=diagnostic['admissible'][ly, lx].tolist(),
                endpoint_allowance=float(diagnostic['allowance'][ly, lx]))
            points[name, role] = (track.drawing_id, lx, ly)
        records[name] = dict(output_index=index, source_id=source.source_id, drawing_id=track.drawing_id,
            screen_xy=[int(x), int(y)], screenshot_region_xywh=best['xywh'],
            matching_rmse=best['rmse'], output=output[y, x].tolist(), oracle_grain_reference=reference[y, x].tolist(),
            output_error=float(difference[y, x]), query_fit_error=(query_fit[y, x].astype(float)-query_truth[y, x]).tolist(),
            model_error_in_held_residual=(source_truth[y, x].astype(float)-source_fit[y, x]).tolist(),
            true_source_grain=grain[y, x].tolist(), actual_held_residual=residual[y, x].tolist(),
            fit_vs_clean_already_over_4=bool(np.abs(query_fit[y, x].astype(float)-query_truth[y, x]).max() > 4),
            region_pixels_over_4=int((region & (difference > 4)).sum()), points=evidence)
        p = np.s_[y0:y0+height, x0:x0+width]
        panels = [np.clip(np.rint(value[p]), 0, 255).astype(np.uint8) for value in (reference, query_fit, output)]
        cv2.imwrite(str(out/(name+'-reference-fit-output.png')), np.concatenate(panels, axis=1))
    samples = {point: [] for point in points}
    for source_id in range(49):
        source = case.source_observation(source_id)
        assert _observation_hash(source) == fit['source_hashes'][str(source_id)]
        dx, dy = source.local_to_screen[:2, 2].astype(int)
        for point, (identity, lx, ly) in points.items():
            x, y = lx+dx, ly+dy
            if source.drawing_id == identity and 0 <= x < source.image.shape[1] and 0 <= y < source.image.shape[0] and source.unoccluded[y, x]:
                samples[point].append(dict(source_id=source_id, background=source.background[y, x].tolist(),
                                          image=source.image[y, x].tolist()))
    for (name, role), values in samples.items():
        point = records[name]['points'][role]
        b = np.array([v['background'] for v in values])
        assert len(values) == point['count']
        point.update(training_samples=values, background_min=b.min(axis=0).tolist(), background_max=b.max(axis=0).tolist(),
            background_centered_energy=float(np.sum((b-b.mean(axis=0))**2)))
    write(out/'diagnosis.json', dict(records=records, producer_sha256=sha(__file__),
        fit_freeze_sha256=sha(RUN/'fit-frozen.json'), matching_sha256=sha(out/'matches.json'),
        interpretation='Post-fit oracle attribution, not training data, threshold tuning or recovered grain.'))
    for name, row in records.items():
        print(name, json.dumps({k: row[k] for k in ('output_index', 'source_id', 'drawing_id', 'screen_xy', 'output_error', 'fit_vs_clean_already_over_4')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['match', 'measure'])
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.phase == 'match':
        args.out.mkdir(parents=True, exist_ok=False)
    elif not (args.out/'matches.json').is_file():
        parser.error('measure requires a frozen screenshot match')
    cv2.setNumThreads(2)
    match(args.out) if args.phase == 'match' else measure(args.out)
