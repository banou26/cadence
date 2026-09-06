"""RGB-only screenshot matching, followed by frozen candidate attribution."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from pathlib import Path
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_v11_conditioned_grain import read, write, sha

SCREENSHOTS = dict(
    tree_two='/home/banou/screenshots/2026-09/2026-09-07-01-15-34-150d2e.png',
    tree_many='/home/banou/screenshots/2026-09/2026-09-07-01-15-44-lycau1.png',
    masonry='/home/banou/screenshots/2026-09/2026-09-07-01-16-24-ns0l7j.png')


def match(args):
    if args.out.exists():
        raise ValueError('screenshot match requires a fresh output directory')
    report_path = args.run/'grain/review/report.json'
    report = read(report_path)
    item = report['exports']['result']
    images, digest = [], hashlib.sha256()
    with av.open(item['path']) as container:
        for index, frame in enumerate(container.decode(video=0)):
            assert frame.pts*frame.time_base == Fraction(index, 60)
            image = frame.to_ndarray(format='bgr24')
            digest.update(image.tobytes())
            images.append(image)
    assert len(images) == 121 and digest.hexdigest() == item['decoded_pixel_sha256']
    args.out.mkdir(parents=True)
    small = [cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5,
                        interpolation=cv2.INTER_AREA) for image in images]
    high = [image.astype(np.float32)-cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.) for image in small]
    matches = {}
    for name, filename in SCREENSHOTS.items():
        screenshot = cv2.imread(filename)
        if screenshot is None:
            raise ValueError('unreadable screenshot: '+filename)
        gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        candidates = []
        # Measured first-screenshot magnification motivates this explicit follow-up
        # interval. Keep candidates separately by scale and frequency band.
        for ratio in np.linspace(.18, .30, 21):
            size = round(w*ratio*.5), round(h*ratio*.5)
            if min(size) < 6 or size[0] >= small[0].shape[1] or size[1] >= small[0].shape[0]:
                continue
            template = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
            local_candidates = []
            for band, frames in enumerate((small, high)):
                target = template if band == 0 else template.astype(np.float32)-cv2.GaussianBlur(template.astype(np.float32), (0, 0), 1.)
                band_candidates = []
                for index, image in enumerate(frames):
                    score = cv2.matchTemplate(image, target, cv2.TM_CCOEFF_NORMED)
                    for _ in range(3):
                        _, value, _, xy = cv2.minMaxLoc(score)
                        band_candidates.append(dict(index=index, ratio=float(ratio), xy=[2*xy[0], 2*xy[1]], coarse=float(value), band=band))
                        sx, sy = xy
                        score[max(0, sy-3):sy+4, max(0, sx-3):sx+4] = -2
                band_candidates.sort(key=lambda row: -row['coarse'])
                local_candidates.extend(band_candidates[:12])
            candidates.extend(local_candidates)
        fine = []
        for row in candidates:
            image = images[row['index']]
            x, y = row['xy']
            for ratio in np.linspace(row['ratio']*.98, row['ratio']*1.02, 5):
                tw, th = round(w*ratio), round(h*ratio)
                x0, y0 = max(0, x-10), max(0, y-10)
                roi = image[y0:min(image.shape[0], y+th+10), x0:min(image.shape[1], x+tw+10)]
                if roi.shape[0] < th or roi.shape[1] < tw:
                    continue
                template = cv2.resize(screenshot, (tw, th), interpolation=cv2.INTER_AREA)
                scores = cv2.matchTemplate(roi, template, cv2.TM_SQDIFF)
                _, _, xy, _ = cv2.minMaxLoc(scores)
                xx, yy = x0+xy[0], y0+xy[1]
                difference = image[yy:yy+th, xx:xx+tw].astype(float)-template
                projection = cv2.resize(image[yy:yy+th, xx:xx+tw], (w, h), interpolation=cv2.INTER_LINEAR)
                projection_difference = projection.astype(float)-screenshot
                fine.append(dict(index=row['index'], ratio=float(ratio), xywh=[xx, yy, tw, th],
                                 native_rmse=float(np.sqrt(np.mean(difference*difference))),
                                 rmse=float(np.sqrt(np.mean(projection_difference*projection_difference))), coarse=row['coarse']))
        fine.sort(key=lambda row: row['rmse'])
        from scipy.optimize import minimize
        grid_y, grid_x = np.mgrid[:h, :w].astype(np.float32)
        screenshot_float = screenshot.astype(np.float32)
        refined, seen = [], set()
        for row in fine:
            key = row['index'], *row['xywh'][:2]
            if key in seen:
                continue
            seen.add(key)
            image = images[row['index']]
            def loss(parameters):
                xx, yy, ratio = parameters
                sampled = cv2.remap(image, (xx+(grid_x+.5)*ratio-.5).astype(np.float32),
                                    (yy+(grid_y+.5)*ratio-.5).astype(np.float32), cv2.INTER_LINEAR).astype(np.float32)
                return float(np.mean(np.square(sampled-screenshot_float)))
            x, y, tw, th = row['xywh']
            initial = [float(x), float(y), .5*(tw/w+th/h)]
            optimized = minimize(loss, initial, method='Powell', bounds=[(x-2., x+2.), (y-2., y+2.), (initial[2]*.97, initial[2]*1.03)],
                                 options=dict(maxiter=30, xtol=1e-4, ftol=1e-5))
            xx, yy, ratio = optimized.x
            native_x, native_y = int(np.floor(xx)), int(np.floor(yy))
            refined.append(dict(index=row['index'], ratio=float(ratio), origin_xy=[float(xx), float(yy)],
                xywh=[native_x, native_y, int(np.ceil(xx+w*ratio))-native_x, int(np.ceil(yy+h*ratio))-native_y],
                rmse=float(np.sqrt(optimized.fun)), coarse=row['coarse']))
            if len(refined) == 60:
                break
        fine = sorted(refined, key=lambda row: row['rmse'])
        best = fine[0]
        distinct_frames = {}
        for row in fine:
            distinct_frames.setdefault(row['index'], row)
        x, y, width, height = best['xywh']
        crop = images[best['index']][y:y+height, x:x+width]
        assert cv2.imwrite(str(args.out/(name+'-matched-native.png')), crop)
        xx, yy = best['origin_xy']
        aligned = cv2.remap(images[best['index']], (xx+(grid_x+.5)*best['ratio']-.5).astype(np.float32),
                           (yy+(grid_y+.5)*best['ratio']-.5).astype(np.float32), cv2.INTER_LINEAR)
        assert cv2.imwrite(str(args.out/(name+'-registration.png')), np.concatenate((screenshot, aligned), axis=1))
        matches[name] = dict(best=best, alternatives=list(distinct_frames.values())[:12],
            screenshot=filename, screenshot_sha256=sha(filename))
        print(name, best, flush=True)
    write(args.out/'matches.json', dict(status='complete', producer_sha256=sha(__file__),
        video=item['path'], video_sha256=sha(item['path']), decoded_video_sha256=digest.hexdigest(),
        render_report_sha256=sha(report_path), matches=matches,
        method='all121 full-width master frames; scale-stratified gray/high-pass correlation; original screenshot-resolution RGB reprojection and bounded fractional registration; no oracle',
        scale_interval_provenance='0.18..0.30 declared after first screenshot had convincing RGB match at 0.2334; other two unresolved. This is a follow-up search, not independent validation.',
        limitations='Lossy scaling and held grain can leave nearby outputs indistinguishable; alternative frames are retained.'))


def measure(args):
    from probes.audit_v11_complexity import arrays, fixture, verify_run
    from probes.audit_occupancy_graph import composite, array_sha, rgb8
    from probes.probe_hd_drawing import _observation_hash
    matching_path = args.out/'matches.json'
    matching = read(matching_path)
    assert matching['status'] == 'complete' and sha(__file__) == matching['producer_sha256']
    assert sha(matching['video']) == matching['video_sha256']
    for row in matching['matches'].values():
        assert sha(row['screenshot']) == row['screenshot_sha256']
    checked = {}
    _, fits = verify_run(args.run, 'complexity', checked)
    fit = fits['grain']
    context_path = Path(fit['imported_conditioned_directory'])/'fit-frozen.json'
    assert sha(context_path) == fit['imported_files'][str(context_path)]
    context = read(context_path)
    current = arrays(args.run/'grain', fit, '')
    independent = arrays(context_path.parent, context, 'independent-')
    state, diagnostic = {}, {}
    for identity in ('a', 'b'):
        with np.load(args.run/'grain'/fit['files']['diagnostics-'+identity]['path']) as archive:
            state[identity] = archive['state']
    # Parent diagnostics remain relevant where the color overlay did not apply.
    reference_dir = ROOT/'work/decomposition-v11/complexity-review/grain'
    reference_fit = read(reference_dir/'fit-frozen.json')
    previous = arrays(reference_dir, reference_fit, '')
    for identity in ('a', 'b'):
        item = reference_fit['files']['diagnostics-'+identity]
        assert sha(reference_dir/item['path']) == item['sha256']
        with np.load(reference_dir/item['path']) as archive:
            diagnostic[identity] = {key: archive[key] for key in ('state', 'raw_endpoint_excess',
                'effective_endpoint_allowance', 'admissible', 'continuous_sse', 'endpoint_sse', 'noise_energy_sum')}
    model_path = context_path.parent/context['files']['grain-model']['path']
    assert sha(model_path) == context['files']['grain-model']['sha256']
    with np.load(model_path) as archive:
        predictions = archive['predictions']
        pattern_ids, available = archive['pattern_ids'], archive['available_by_pattern']
    case = fixture(context)
    transforms = [case.source_local_to_screen(i)[:2, 2] for i in range(49)]
    front_p, front_a = case.truth._occluder
    frozen_frames = read(args.run/'grain/review/render-frozen.json')['frames']
    rows, points, neighborhoods = {}, {}, {}
    for name, matching_row in matching['matches'].items():
        best = matching_row['best']
        index = best['index']
        position = Fraction(index*24, 60)
        donor = position.numerator//position.denominator
        fraction, identity = float(position-donor), case.drawing_id_at_source(donor)
        query_position = np.rint((1-fraction)*transforms[donor]+fraction*transforms[min(48, donor+1)]).astype(int)
        source = case.source_observation(donor)
        assert _observation_hash(source) == fit['source_hashes'][str(donor)]
        query_fit, known_query = composite(current[identity], query_position, case.truth.background_at(index/60), front_p, front_a)
        source_fit, known_source = composite(current[identity], transforms[donor], source.background, front_p, front_a)
        source_truth, query_truth = case.truth.render(source.time), case.truth.render(index/60)
        grain = source.image.astype(float)-source_truth
        residual = source.image.astype(float)-source_fit
        result = np.clip(query_fit.astype(float)+residual, 0, 255).astype(np.float32)
        reference = np.clip(query_truth.astype(float)+grain, 0, 255).astype(np.float32)
        assert array_sha(result) == frozen_frames[index]['result_sha256']
        known = known_query & known_source
        assert array_sha(known) == frozen_frames[index]['support_sha256']
        error = np.abs(result-reference).max(axis=-1)
        x0, y0, w, h = best['xywh']
        region = np.zeros(known.shape, bool)
        region[y0:y0+h, x0:x0+w] = True
        region &= known
        ys, xs = np.nonzero(region & (error > 4))
        order = np.argsort(error[ys, xs])[::-1]
        samples = []
        for y, x in zip(ys[order], xs[order], strict=True):
            query_xy = (np.array([x, y])-query_position).astype(int).tolist()
            donor_xy = (np.array([x, y])-transforms[donor]).astype(int).tolist()
            samples.append(dict(screen_xy=[int(x), int(y)], query_local_xy=query_xy, donor_local_xy=donor_xy,
                error=float(error[y, x]), query_fit_error=(query_fit[y, x].astype(float)-query_truth[y, x]).tolist(),
                held_model_error=(source_truth[y, x].astype(float)-source_fit[y, x]).tolist()))
        if not samples:
            raise RuntimeError(f'matched {name} region has no >4 defect; do not manufacture a diagnostic')
        x, y = samples[0]['screen_xy']
        point_rows = {}
        for role, xy in (('query', samples[0]['query_local_xy']), ('donor', samples[0]['donor_local_xy'])):
            lx, ly = xy
            assert 0 <= lx < case.local_shape[1] and 0 <= ly < case.local_shape[0]
            point_rows[role] = dict(canonical_xy=xy, state=int(state[identity][ly, lx]),
                alpha=float(current[identity]['alpha'][ly, lx]), premultiplied=current[identity]['premultiplied'][ly, lx].tolist(),
                independent_alpha=float(independent[identity]['alpha'][ly, lx]),
                v11_alpha=float(previous[identity]['alpha'][ly, lx]),
                v11_premultiplied=previous[identity]['premultiplied'][ly, lx].tolist(),
                unchanged_from_v11=bool(current[identity]['alpha'][ly, lx] == previous[identity]['alpha'][ly, lx]
                    and np.array_equal(current[identity]['premultiplied'][ly, lx], previous[identity]['premultiplied'][ly, lx])),
                oracle_alpha=float(case.truth.alpha[identity][ly, lx]),
                count=int(current[identity]['observation_count'][ly, lx]),
                v11_cost_diagnostics={key: value[ly, lx].tolist() for key, value in diagnostic[identity].items()},
                source_samples=[])
            points[name, role] = identity, lx, ly
        lx, ly = point_rows['query']['canonical_xy']
        nx0, ny0 = max(0, lx-5), max(0, ly-5)
        nx1, ny1 = min(case.local_shape[1], lx+6), min(case.local_shape[0], ly+6)
        area = np.s_[ny0:ny1, nx0:nx1]
        neighborhoods[name] = dict(identity=identity, bounds=[nx0, ny0, nx1, ny1], samples=[],
            alpha=current[identity]['alpha'][area], state=state[identity][area],
            oracle_alpha=case.truth.alpha[identity][area], count=current[identity]['observation_count'][area])
        selection = np.s_[y0:y0+h, x0:x0+w]
        panels = [np.repeat(np.repeat(rgb8(image[selection]), 3, axis=0), 3, axis=1) for image in (reference, query_fit, result)]
        assert cv2.imwrite(str(args.out/(name+'-reference-fit-result.png')), np.concatenate(panels, axis=1))
        rows[name] = dict(output_index=index, source_id=donor, drawing_id=identity,
            crop_xywh=best['xywh'], matching_rmse=best['rmse'], bad_pixels=len(samples), error_pixels=samples,
            worst_screen_xy=[x, y], maximum_error=float(error[y, x]),
            actual_source_grain=grain[y, x].tolist(), actual_held_residual=residual[y, x].tolist(),
            worst_fit_already_over_4=bool(np.abs(query_fit[y, x].astype(float)-query_truth[y, x]).max() > 4),
            points=point_rows)
    for source_id in range(49):
        source = case.source_observation(source_id)
        assert _observation_hash(source) == fit['source_hashes'][str(source_id)]
        dx, dy = source.local_to_screen[:2, 2].astype(int)
        for (name, role), (identity, lx, ly) in points.items():
            x, y = lx+dx, ly+dy
            if source.drawing_id == identity and 0 <= x < case.screen_shape[1] and 0 <= y < case.screen_shape[0] and source.unoccluded[y, x]:
                b, image = source.background[y, x], source.image[y, x]
                predicted = predictions[source_id, y, x]
                rows[name]['points'][role]['source_samples'].append(dict(source_id=source_id,
                    background=b.tolist(), image=image.tolist(), predicted_mean=predicted.tolist(),
                    corrected_delta=(image.astype(float)-b-predicted).tolist(),
                    prediction_available=bool(available[pattern_ids[y, x], source_id])))
        for name, neighborhood in neighborhoods.items():
            if source.drawing_id != neighborhood['identity']:
                continue
            x0, y0, x1, y1 = neighborhood['bounds']
            values = np.full((y1-y0, x1-x0, 3), np.nan)
            for yy in range(y0, y1):
                for xx in range(x0, x1):
                    x, y = xx+dx, yy+dy
                    if 0 <= x < case.screen_shape[1] and 0 <= y < case.screen_shape[0] and source.unoccluded[y, x]:
                        values[yy-y0, xx-x0] = source.image[y, x].astype(float)-source.background[y, x]-predictions[source_id, y, x]
            neighborhood['samples'].append(values)
    for name, row in rows.items():
        for role, point in row['points'].items():
            values = point['source_samples']
            assert len(values) == point['count']
            b = np.asarray([value['background'] for value in values])
            delta = np.asarray([value['corrected_delta'] for value in values])
            point.update(background_min=b.min(0).tolist(), background_max=b.max(0).tolist(),
                corrected_delta_mean=delta.mean(0).tolist(), corrected_delta_rms=np.sqrt(np.mean(delta*delta, axis=0)).tolist(),
                accepted_prediction_views=sum(value['prediction_available'] for value in values))
        neighborhood = neighborhoods[name]
        stack = np.asarray(neighborhood['samples'])
        count = np.isfinite(stack[..., 0]).sum(0)
        mean = np.divide(np.nansum(stack, axis=0), count[..., None], out=np.zeros_like(stack[0]), where=count[..., None] > 0)
        assert np.array_equal(count, neighborhood['count'])
        row['query_neighborhood'] = dict(canonical_bounds_xyxy=neighborhood['bounds'], shape=list(count.shape),
            state_counts=dict(Counter(str(int(value)) for value in neighborhood['state'].ravel())),
            corrected_delta_mean_abs_max=float(np.abs(mean[count > 0]).max()),
            corrected_delta_mean_abs_median=float(np.median(np.abs(mean[count > 0]))),
            oracle_transparent_pixels=int((neighborhood['oracle_alpha'] == 0).sum()),
            oracle_opaque_pixels=int((neighborhood['oracle_alpha'] == 1).sum()),
            oracle_fractional_pixels=int(((neighborhood['oracle_alpha'] > 0) & (neighborhood['oracle_alpha'] < 1)).sum()))
        np.savez_compressed(args.out/(name+'-neighborhood.npz'), state=neighborhood['state'], alpha=neighborhood['alpha'],
            oracle_alpha=neighborhood['oracle_alpha'], source_count=count, corrected_delta_mean=mean,
            original_corrected_delta_samples=stack)
        visual = np.concatenate([np.repeat(np.repeat(np.repeat(value[..., None], 3, axis=2), 18, axis=0), 18, axis=1)
            for value in (rgb8(neighborhood['alpha']*255), rgb8(neighborhood['oracle_alpha']*255))], axis=1)
        assert cv2.imwrite(str(args.out/(name+'-alpha-oracle.png')), visual)
    write(args.out/'diagnosis.json', dict(status='complete', producer_sha256=sha(__file__),
        matching_sha256=sha(matching_path), all_source_hashes_verified=True, verified_files=checked, records=rows,
        interpretation='RGB source-only matching frozen first; post-fit oracle attribution only, no fit/model/donor/mask changes'))
    for name, row in rows.items():
        print(name, {key: row[key] for key in ('output_index', 'source_id', 'drawing_id', 'worst_screen_xy', 'maximum_error', 'bad_pixels')}, flush=True)


def rematch_masonry(args):
    """Resolve repetitive mortar geometry using the screenshot's actual breaks."""
    from scipy.optimize import minimize
    seed_path = ROOT/'work/decomposition-v13/user-defect-audit/registered-v2/matches.json'
    seed = read(seed_path)
    assert sha(seed_path.parent/'matcher.py') == seed['producer_sha256']
    assert sha(seed['video']) == seed['video_sha256']
    if args.out.exists():
        raise ValueError('fresh rematch output required')
    screenshot = cv2.imread(SCREENSHOTS['masonry'])
    h, w = screenshot.shape[:2]
    gy, gx = np.mgrid[:h, :w].astype(np.float32)
    weights = np.full((h, w, 1), .05)
    weights[40:245, 65:100] = 1
    images, candidates = [], []
    with av.open(seed['video']) as container:
        images = [frame.to_ndarray(format='bgr24') for frame in container.decode(video=0)]
    for ratio in np.linspace(.22, .25, 9):
        native = cv2.resize(screenshot, (round(w*ratio), round(h*ratio)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(native, cv2.COLOR_BGR2GRAY).astype(np.float32)
        detail = gray-cv2.GaussianBlur(gray, (1, 13), 0, sigmaY=2.)
        x0, x1, y0, y1 = [round(value*ratio) for value in (65, 100, 40, 245)]
        template = detail[y0:y1, x0:x1].copy()
        scale_candidates = []
        for index, image in enumerate(images):
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            high = gray-cv2.GaussianBlur(gray, (1, 13), 0, sigmaY=2.)
            scores = cv2.matchTemplate(high, template, cv2.TM_CCOEFF_NORMED)
            for _ in range(4):
                _, value, _, xy = cv2.minMaxLoc(scores)
                sx, sy = xy
                scale_candidates.append(dict(index=index, ratio=float(ratio), origin_xy=[sx-x0, sy-y0], coarse=float(value)))
                scores[max(0, sy-4):sy+5, max(0, sx-4):sx+5] = -2
        scale_candidates.sort(key=lambda row: -row['coarse'])
        candidates.extend(scale_candidates[:80])
    def projection(row, parameters):
        x, y, ratio = parameters
        return cv2.remap(images[row['index']], (x+(gx+.5)*ratio-.5).astype(np.float32),
                         (y+(gy+.5)*ratio-.5).astype(np.float32), cv2.INTER_LINEAR)
    def loss(row, parameters):
        difference = projection(row, parameters).astype(float)-screenshot
        offset = np.sum(difference*weights, axis=(0, 1))/weights.sum()
        return float(np.sum(np.square(difference-offset)*weights)/(3*weights.sum()))
    for row in candidates:
        row['loss'] = loss(row, [*row['origin_xy'], row['ratio']])
    candidates.sort(key=lambda row: row['loss'])
    refined, seen = [], set()
    for row in candidates:
        key = row['index'], *row['origin_xy']
        if key in seen:
            continue
        seen.add(key)
        x, y = row['origin_xy']
        r = row['ratio']
        optimum = minimize(lambda z: loss(row, z), [x, y, r], method='Powell',
            bounds=[(x-2, x+2), (y-2, y+2), (r*.97, r*1.03)], options=dict(maxiter=30, xtol=1e-4, ftol=1e-5))
        xx, yy, ratio = optimum.x
        aligned = projection(row, optimum.x)
        nx, ny = int(np.floor(xx)), int(np.floor(yy))
        refined.append(dict(index=row['index'], ratio=float(ratio), origin_xy=[float(xx), float(yy)],
            xywh=[nx, ny, int(np.ceil(xx+w*ratio))-nx, int(np.ceil(yy+h*ratio))-ny],
            rmse=float(np.sqrt(np.mean(np.square(aligned.astype(float)-screenshot)))),
            line_centered_rmse=float(np.sqrt(optimum.fun)), coarse=row['coarse']))
        if len(refined) == 80:
            break
    refined.sort(key=lambda row: row['line_centered_rmse'])
    args.out.mkdir(parents=True)
    seed['matches']['masonry'].update(best=refined[0], alternatives=refined[1:13])
    for name, row in seed['matches'].items():
        best = row['best']
        x, y, tw, th = best['xywh']
        frame = images[best['index']]
        assert cv2.imwrite(str(args.out/(name+'-matched-native.png')), frame[y:y+th, x:x+tw])
        photo = cv2.imread(row['screenshot'])
        sy, sx = np.mgrid[:photo.shape[0], :photo.shape[1]].astype(np.float32)
        xx, yy = best['origin_xy']
        aligned = cv2.remap(frame, (xx+(sx+.5)*best['ratio']-.5).astype(np.float32),
            (yy+(sy+.5)*best['ratio']-.5).astype(np.float32), cv2.INTER_LINEAR)
        assert cv2.imwrite(str(args.out/(name+'-registration.png')), np.concatenate((photo, aligned), axis=1))
    seed.update(producer_sha256=sha(__file__), initial_matches_sha256=sha(seed_path), initial_match_producer_sha256=sha(seed_path.parent/'matcher.py'),
        method='Trees: retained source-RGB frozen pass. Masonry: screenshot vertical-line ROI x65:100,y40:245, vertical high-pass coarse candidates; weighted screenshot-resolution RGB with per-channel constant capture offset; no oracle.')
    write(args.out/'matches.json', seed)
    print('masonry', refined[0], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['match', 'rematch-masonry', 'measure'])
    parser.add_argument('--run', type=Path, default=ROOT/'work/decomposition-v12/endpoint-preserving-review-v2')
    parser.add_argument('--out', type=Path, default=ROOT/'work/decomposition-v13/user-defect-audit')
    args = parser.parse_args()
    if args.phase == 'measure' and (args.out/'diagnosis.json').exists():
        parser.error('completed diagnosis is never overwritten')
    cv2.setNumThreads(2)
    {'match': match, 'rematch-masonry': rematch_masonry, 'measure': measure}[args.phase](args)
