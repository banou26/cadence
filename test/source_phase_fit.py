"""Source-only bounded drawing translation with spatially held-out validation."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import manifest, require, review_outputs
from layer_files import state_paths
from result_paths import RESULT_ROOT, validate_result_directory
from support_diagnostic import digest, picture, verify


BOUND = .75
GRID = np.asarray([(x, y) for y in np.arange(-BOUND, BOUND + .01, .25)
                   for x in np.arange(-BOUND, BOUND + .01, .25)], np.float32)


def analysis_samples(source, target, alpha, visible):
    require(source.dtype == target.dtype == np.uint16 and source.shape == target.shape
            and source.shape == (*alpha.shape, 3) and alpha.dtype == visible.dtype == bool
            and visible.shape == alpha.shape, 'matching source16 BGR and boolean masks required')
    images = [cv2.GaussianBlur(image.astype(np.float32) / 257., (5, 5), .8,
                             borderType=cv2.BORDER_REFLECT_101) for image in (source, target)]
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    gx = cv2.Sobel(gray[0], cv2.CV_32F, 1, 0, ksize=3, scale=1/8)
    gy = cv2.Sobel(gray[0], cv2.CV_32F, 0, 1, ksize=3, scale=1/8)
    core = cv2.erode((alpha & visible).astype(np.uint8), np.ones((7, 7), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    yy, xx = np.indices(alpha.shape)
    # Separate retained block interiors by six pixels, wider than the analysis
    # filter and bounded translation combined. Neighboring edge samples cannot leak.
    interior = ((xx % 16 >= 3) & (xx % 16 < 13) & (yy % 16 >= 3) & (yy % 16 < 13))
    eligible = core & interior & (np.hypot(gx, gy) >= 2.)
    parity = (xx // 16 + yy // 16) % 2
    masks = [eligible & (parity == value) for value in (0, 1)]
    points = []
    for mask in masks:
        ys, xs = np.nonzero(mask)
        indices = np.linspace(0, len(xs) - 1, min(4096, len(xs)), dtype=int) if len(xs) else np.array([], int)
        points.append((ys[indices], xs[indices]))
    return dict(images=images, gray=gray, gradients=(gx, gy), core=core, masks=masks, points=points)


def translation_errors(source_analysis, target_analysis, points, translation):
    """Physical +translation means sampling chosen source at target -translation."""
    ys, xs = points
    offset = np.asarray(translation, np.float64)
    require(offset.shape == (2,) and np.isfinite(offset).all() and np.max(np.abs(offset)) <= BOUND + 1e-7,
            'finite bounded physical translation required')
    if not len(xs):
        return np.empty(0, np.float32)
    mx = (xs.astype(np.float32) - np.float32(offset[0])).reshape(1, -1)
    my = (ys.astype(np.float32) - np.float32(offset[1])).reshape(1, -1)
    moved = cv2.remap(source_analysis, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[0]
    return np.abs(moved - target_analysis[ys, xs]).max(axis=1)


def summarize(errors):
    if not len(errors):
        return None
    return dict(samples=len(errors), capped_mean_codes=float(np.minimum(errors, 12.).mean()),
                mean_codes=float(errors.mean()), p95_codes=float(np.quantile(errors, .95)),
                over12_fraction=float((errors > 12.).mean()))


def texture(gradients, points):
    gx, gy = gradients
    ys, xs = points
    if not len(xs):
        return dict(minimum_eigenvalue=0., eigenvalue_ratio=0.)
    vectors = np.column_stack((gx[ys, xs], gy[ys, xs])).astype(np.float64)
    eigenvalues = np.linalg.eigvalsh(vectors.T @ vectors / len(xs))
    return dict(minimum_eigenvalue=float(eigenvalues[0]),
                eigenvalue_ratio=float(eigenvalues[0] / max(eigenvalues[1], 1e-12)))


def tile_validation(points, fitted_errors, zero_errors, grid_errors, fitted_translation):
    ys, xs = points
    tiles = np.column_stack((xs // 64, ys // 64))
    unique = np.unique(tiles, axis=0)
    rows = []
    for tx, ty in unique:
        here = (tiles[:, 0] == tx) & (tiles[:, 1] == ty)
        if int(here.sum()) < 32:
            continue
        costs = np.minimum(grid_errors[:, here], 12.).mean(axis=1)
        best = int(costs.argmin())
        far = np.linalg.norm(GRID - GRID[best], axis=1) >= .375
        margin = float(costs[far].min() - costs[best])
        fitted_cost = float(np.minimum(fitted_errors[here], 12.).mean())
        zero_cost = float(np.minimum(zero_errors[here], 12.).mean())
        reliable = margin >= .15
        disagreement = reliable and np.linalg.norm(GRID[best] - fitted_translation) > .375 \
            and fitted_cost > float(costs[best]) + .25
        rows.append(dict(tile_xy=[int(tx), int(ty)], samples=int(here.sum()),
            validation_best_grid_translation=GRID[best].astype(float).tolist(),
            grid_separation_margin_codes=margin, reliable=bool(reliable), disagreement=bool(disagreement),
            fitted_cost_codes=fitted_cost, zero_cost_codes=zero_cost,
            worsened=bool(fitted_cost > zero_cost + .5)))
    return rows


def fit_source_phase(source, target, alpha, visible, *, camera_translation=None, is_home=False):
    """Fit one translation; camera is diagnostic only and never seeds the optimizer."""
    data = analysis_samples(source, target, alpha, visible)
    train, held = data['points']
    images = data['images']

    def errors(offset, points):
        return translation_errors(*images, points, offset)

    def scores(offset):
        return dict(training=summarize(errors(offset, train)), validation=summarize(errors(offset, held)))

    report = dict(accepted=False, reason=None, selected_translation=[0., 0.], selected_sampling_phase=[0., 0.],
        training_samples=len(train[0]), validation_samples=len(held[0]),
        texture=texture(data['gradients'], train), validation_texture=texture(data['gradients'], held),
        zero=dict(translation=[0., 0.], sampling_phase=[0., 0.], **scores((0., 0.))), camera=None, fitted=None)
    if camera_translation is not None:
        camera = np.asarray(camera_translation, np.float64)
        require(camera.shape == (2,) and np.isfinite(camera).all(), 'finite camera comparison required')
        bounded = bool(np.max(np.abs(camera)) <= BOUND)
        report['camera'] = dict(translation=camera.tolist(), sampling_phase=(-camera).tolist(), in_bounds=bounded,
                                **(scores(camera) if bounded else dict(training=None, validation=None)))
    if is_home:
        require(np.array_equal(source, target) and visible.all(), 'home must be its exact complete original source crop')
        report.update(accepted=True, reason='exact_source_home')
        return report
    if len(train[0]) < 64 or len(held[0]) < 32:
        report['reason'] = 'insufficient_spatially_separated_gradient_samples'
        return report
    if any(report[name]['minimum_eigenvalue'] < 1. or report[name]['eigenvalue_ratio'] < .02
           for name in ('texture', 'validation_texture')):
        report['reason'] = 'unobservable_translation_or_aperture'
        return report
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        correlation, warp = cv2.findTransformECC(data['gray'][0], data['gray'][1], warp, cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-5),
            data['masks'][0].astype(np.uint8) * 255, 1)
        ecc = warp[:, 2].astype(float)
        finite = bool(np.isfinite(correlation) and np.isfinite(ecc).all())
        report['ecc'] = dict(correlation=float(correlation) if np.isfinite(correlation) else None,
            translation=ecc.tolist() if np.isfinite(ecc).all() else None,
            in_bounds=bool(finite and np.max(np.abs(ecc)) <= BOUND))
    except cv2.error as error:
        report.update(reason='ecc_failed', ecc=dict(error=str(error).splitlines()[0]))
        return report
    if not finite or float(correlation) < .95 or np.max(np.abs(ecc)) > BOUND:
        report['reason'] = 'ecc_unreliable_or_outside_bound'
        return report
    training_grid = np.asarray([errors(offset, train) for offset in GRID])
    costs = np.minimum(training_grid, 12.).mean(axis=1)
    candidates = [GRID[int(costs.argmin())].astype(float), ecc]
    winner = min(candidates, key=lambda candidate: float(np.minimum(errors(candidate, train), 12.).mean()))
    # Refine only training likelihood using chosen 1/32-pixel search increments.
    around = np.asarray([winner + (dx, dy) for dy in np.arange(-.125, .1251, 1/32)
                         for dx in np.arange(-.125, .1251, 1/32)])
    around = around[np.max(np.abs(around), axis=1) <= BOUND]
    local_costs = np.asarray([np.minimum(errors(offset, train), 12.).mean() for offset in around])
    fitted = around[int(local_costs.argmin())]
    fitted_errors, validation_errors = errors(fitted, train), errors(fitted, held)
    zero_validation = errors((0., 0.), held)
    far = np.linalg.norm(GRID - fitted, axis=1) >= .375
    separation = float(costs[far].min() - np.minimum(fitted_errors, 12.).mean())
    grid_validation = np.asarray([errors(offset, held) for offset in GRID])
    tiles = tile_validation(held, validation_errors, zero_validation, grid_validation, fitted)
    fitted_scores = dict(training=summarize(fitted_errors), validation=summarize(validation_errors))
    report['fitted'] = dict(translation=fitted.tolist(), sampling_phase=(-fitted).tolist(),
        training_separation_margin_codes=separation, validation_tiles=tiles, **fitted_scores)
    validation = fitted_scores['validation']
    improvement = report['zero']['validation']['capped_mean_codes'] - validation['capped_mean_codes']
    report['fitted']['validation_improvement_codes'] = float(improvement)
    if separation < .15:
        report['reason'] = 'ambiguous_training_translation'
    elif validation['capped_mean_codes'] > 3. or validation['p95_codes'] > 8. or validation['over12_fraction'] > .01:
        report['reason'] = 'held_out_source_art_disagrees'
    elif sum(tile['reliable'] for tile in tiles) < 3:
        report['reason'] = 'insufficient_independently_observable_tiles'
    elif any(tile['disagreement'] or tile['worsened'] for tile in tiles):
        report['reason'] = 'held_out_tiles_disagree'
    elif improvement < .05 or improvement < .01 * report['zero']['validation']['capped_mean_codes']:
        report['reason'] = 'no_held_out_improvement'
    elif np.linalg.norm(fitted) < 1/32:
        report['reason'] = 'below_minimum_translation'
    else:
        report.update(accepted=True, reason='independently_validated_translation',
                      selected_translation=fitted.tolist(), selected_sampling_phase=(-fitted).tolist())
    return report


def crop_original(frame, origin, shape):
    x, y = origin
    height, width = shape
    result = np.zeros((height, width, 3), np.uint16)
    visible = np.zeros(shape, bool)
    left, top, right, bottom = max(0, x), max(0, y), min(frame.shape[1], x + width), min(frame.shape[0], y + height)
    if right > left and bottom > top:
        result[top-y:bottom-y, left-x:right-x] = frame[top:bottom, left:right]
        visible[top-y:bottom-y, left-x:right-x] = True
    return result, visible


def jitter_diagnostics(rows):
    triples = []
    for lid in sorted({row['layer'] for row in rows}):
        ordered = sorted((row for row in rows if row['layer'] == lid), key=lambda row: row['frame'])
        for a, b, c in zip(ordered, ordered[1:], ordered[2:]):
            if a['state'] != b['state'] or b['state'] != c['state'] or b['frame'] != a['frame'] + 1 \
                    or c['frame'] != b['frame'] + 1:
                continue
            before = np.asarray([[row['x'], row['y']] for row in (a, b, c)], float)
            after = before + np.asarray([row['selected_translation'] for row in (a, b, c)])
            acceleration = [values[2] - 2 * values[1] + values[0] for values in (before, after)]
            triples.append(dict(layer=lid, state=b['state'], center_frame=b['frame'],
                frozen_acceleration=acceleration[0].tolist(), selected_acceleration=acceleration[1].tolist()))
    norms = [[float(np.linalg.norm(row[key])) for row in triples]
             for key in ('frozen_acceleration', 'selected_acceleration')]
    return dict(scope='Second differences only on consecutive triplets within one drawing state. '
                      'Not a physical motion ground truth or a cross-drawing anchor metric.', triplets=triples,
        frozen_mean_acceleration=float(np.mean(norms[0])) if triples else None,
        selected_mean_acceleration=float(np.mean(norms[1])) if triples else None,
        frozen_max_acceleration=max(norms[0]) if triples else None,
        selected_max_acceleration=max(norms[1]) if triples else None)


def run(shot, layers=RESULT_ROOT / 'aligned', output=RESULT_ROOT / 'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'existing separate diagnostic directory required')
    scene, _, _, _, bindings = manifest(layers)
    receipt_path = layers / 'source-report.json'
    receipt = json.loads(receipt_path.read_bytes())
    require(receipt['status'] == 'complete_unpromoted_source_silhouette_hypothesis', 'source provenance required')
    bindings[str(receipt_path)] = digest(receipt_path)
    source_rows = {(row['layer'], row['state']): row for row in receipt['state_rows']}
    sources = [shot / f'f{index:05d}.png' for index in range(scene['frames'])]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == sources, 'complete source roster required')
    for path in sources:
        bindings[str(path)] = digest(path)
        require(receipt['input_bindings'].get(str(path)) == bindings[str(path)], 'original differs from source receipt')
    for name in ('source_phase_fit.py', 'test_source_phase_fit.py', 'compare_layers.py',
                 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    files = review_outputs(output, ('source-phase-fit.json',), bindings)
    verify(bindings)
    files['source-phase-fit.json'].unlink(missing_ok=True)
    rows = []
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for layer in scene['layers']:
            for index, path in enumerate(state_paths(layers, layer)):
                provenance = source_rows[layer['layer'], index]
                home, origin = provenance['home'], provenance['crop_origin']
                saved = picture(path, 4)
                source = picture(sources[home], 3)
                source_crop, source_valid = crop_original(source, origin, saved.shape[:2])
                require(source_valid.all() and np.array_equal(source_crop, saved[..., :3]),
                        'drawing RGB must equal its complete chosen original crop')
                require(np.isin(saved[..., 3], (0, 65535)).all(), 'binary source alpha required')
                del source
                for place in [p for p in layer['placements'] if p['state'] == index]:
                    frame = place['frame']
                    original = picture(sources[frame], 3)
                    target, visible = crop_original(original, (place['x'], place['y']), saved.shape[:2])
                    del original
                    camera_phase = np.asarray(scene['plate']['at'][frame]) - scene['plate']['at'][home] \
                        + np.asarray([place['x'], place['y']]) - origin
                    fit = fit_source_phase(source_crop, target, saved[..., 3] > 0, visible,
                        camera_translation=-camera_phase, is_home=frame == home)
                    row = dict(layer=layer['layer'], state=index, frame=frame, home=home,
                               x=place['x'], y=place['y'], **fit)
                    rows.append(row)
                    print(json.dumps({name: row[name] for name in ('layer', 'state', 'frame', 'home',
                        'accepted', 'reason', 'selected_sampling_phase')}), flush=True)
    finally:
        cv2.setNumThreads(threads)
    verify(bindings)
    reasons = {reason: sum(row['reason'] == reason for row in rows) for reason in sorted({row['reason'] for row in rows})}
    report = dict(status='complete_source_phase_fit_control', placements=rows, placement_count=len(rows),
        state_count=len({(row['layer'], row['state']) for row in rows}), decisions=reasons,
        temporal=jitter_diagnostics(rows), input_bindings=bindings, output_bindings={},
        analysis=dict(gaussian_size=5, gaussian_sigma=.8, core_erosion=7, block_size=16, block_margin=3,
            minimum_gradient_codes=2., maximum_samples_per_partition=4096, translation_bound_pixels=BOUND,
            minimum_training_samples=64, minimum_validation_samples=32, minimum_eigenvalue=1.,
            minimum_eigenvalue_ratio=.02, minimum_ecc_correlation=.95, training_separation_codes=.15,
            validation_capped_mean_limit_codes=3., validation_p95_limit_codes=8., validation_over12_limit=.01,
            validation_tile_size=64, minimum_reliable_tiles=3, minimum_translation_pixels=1/32,
            local_search_increment_pixels=1/32),
        scope=dict(source_rgb_unchanged=True, source_homes_unchanged=True, masks_unchanged=True,
            aligned_manifest_modified=False, camera_is_truth=False, camera_used_to_fit=False,
            manual_regions=False, dense_flow=False, affine_or_shape_warp=False, promoted=False,
            limitation='Interior alpha is an inferred ownership hypothesis and can contain background. '
                       'Independent spatial validation tests registration, not semantic ownership. '
                       'Refusals remain exactly at existing integer placement; no temporal smoothing or '
                       'cross-drawing trajectory inference is applied.'))
    files['source-phase-fit.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1] / 'work/shots/market-pan')
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT / 'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT / 'diagnostics')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
