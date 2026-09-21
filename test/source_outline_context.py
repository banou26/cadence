"""Diagnostic source-color fringe preservation, not an arbitrary-background matte."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import reconstruct
from compare_layers import comparison_frame, digest, picture, require, review_outputs, verify
from layer_files import state_paths
from plate_alpha import checkerboard


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'test/out/layers-market-pan'


def outline_proposals(rgb, alpha, ink, exterior_background):
    require(rgb.dtype == np.uint16 and rgb.shape == (*alpha.shape, 3)
            and all(mask.dtype == bool and mask.shape == alpha.shape
                    for mask in (alpha, ink, exterior_background)), 'source16 RGB and equal boolean masks required')
    report = dict(band_pixels=0, source_ink_candidates=0, exterior_context_pixels=0,
                  color_line_pixels=0, monotone_ramp_pixels=0, proposed_pixels=0)
    proposed = np.zeros(alpha.shape, bool)
    if not alpha.any() or alpha.all():
        return proposed, report
    distance, nearest = cv2.distanceTransformWithLabels((~alpha).astype(np.uint8), cv2.DIST_L2, 5,
                                                       labelType=cv2.DIST_LABEL_PIXEL)
    fy, fx = np.nonzero(alpha)
    lookup_x = np.zeros(int(nearest.max()) + 1, np.int32)
    lookup_y = np.zeros_like(lookup_x)
    lookup_x[nearest[alpha]], lookup_y[nearest[alpha]] = fx, fy
    band = ~alpha & (distance <= 2.01)
    candidates = band & ink
    report['band_pixels'], report['source_ink_candidates'] = int(band.sum()), int(candidates.sum())
    ys, xs = np.nonzero(candidates)
    if not len(xs):
        return proposed, report
    nx, ny = lookup_x[nearest[ys, xs]], lookup_y[nearest[ys, xs]]
    dx, dy = xs - nx, ys - ny
    length = np.hypot(dx, dy)
    dx, dy = dx / length, dy / length
    foreground_x, foreground_y = np.rint(nx - dx).astype(int), np.rint(ny - dy).astype(int)
    background_x, background_y = np.rint(xs + 6 * dx).astype(int), np.rint(ys + 6 * dy).astype(int)
    height, width = alpha.shape
    valid = ((foreground_x >= 0) & (foreground_y >= 0) & (foreground_x < width) & (foreground_y < height)
             & (background_x >= 1) & (background_y >= 1) & (background_x < width - 1)
             & (background_y < height - 1))
    source = rgb.astype(np.float32) / 257
    flat_background = cv2.erode((exterior_background & ~alpha).astype(np.uint8),
        np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    minimum = cv2.erode(source, np.ones((3, 3), np.uint8))
    maximum = cv2.dilate(source, np.ones((3, 3), np.uint8))
    mean = cv2.blur(source, (3, 3))
    indices = np.flatnonzero(valid)
    valid[indices] &= (alpha[foreground_y[indices], foreground_x[indices]]
        & flat_background[background_y[indices], background_x[indices]]
        & ((maximum - minimum)[background_y[indices], background_x[indices]].max(axis=1) <= 12))
    report['exterior_context_pixels'] = int(valid.sum())
    indices = np.flatnonzero(valid)
    if not len(indices):
        return proposed, report
    x, y = xs[indices], ys[indices]
    f = source[foreground_y[indices], foreground_x[indices]]
    b = mean[background_y[indices], background_x[indices]]
    c = source[y, x]
    vector = f - b
    denominator = (vector * vector).sum(axis=1)
    weight = ((c - b) * vector).sum(axis=1) / np.maximum(denominator, 1)
    residual = np.abs(c - (b + weight[:, None] * vector)).max(axis=1)
    keep = (np.abs(vector).max(axis=1) >= 40) & (weight >= .10) & (weight <= .95) & (residual <= 3)
    report['color_line_pixels'] = int(keep.sum())
    previous = weight.copy()
    # A dark background stroke crossing the outward path is not the foreground's
    # antialiased fringe. Every observed outward sample must approach the same BG.
    for step in range(1, 7):
        px = np.rint(x + step * dx[indices]).astype(int)
        py = np.rint(y + step * dy[indices]).astype(int)
        sample = source[py, px]
        projected = ((sample - b) * vector).sum(axis=1) / np.maximum(denominator, 1)
        error = np.abs(sample - (b + projected[:, None] * vector)).max(axis=1)
        keep &= (~alpha[py, px] & (projected <= previous + .08) & (projected >= -.08)
                 & (projected <= 1.08) & (error <= 5))
        previous = np.minimum(previous, projected)
    report['monotone_ramp_pixels'] = report['proposed_pixels'] = int(keep.sum())
    proposed[y[keep], x[keep]] = True
    return proposed, report


def exterior_flat_regions(regions, alpha, origin):
    x, y = origin
    ys, xs = np.nonzero(alpha)
    if not len(xs):
        return np.zeros(alpha.shape, bool)
    left, top, right, bottom = x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1
    sizes = np.bincount(regions.ravel())
    inside = np.bincount(regions[top:bottom, left:right].ravel(), minlength=len(sizes))
    outside = sizes - inside
    eligible = (outside >= 300) & (outside >= .25 * sizes)
    core = cv2.erode(alpha.astype(np.uint8), np.ones((5, 5), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    h, w = alpha.shape
    cropped = regions[y:y+h, x:x+w]
    core_hits = np.bincount(cropped[core], minlength=len(sizes))
    eligible &= core_hits == 0
    eligible[0] = False
    return eligible[cropped]


def validate_components(rgb, proposed, placements, load_frame, shows=30):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(proposed.astype(np.uint8), connectivity=8)
    accepted = np.zeros(proposed.shape, bool)
    rows = []
    points = [np.nonzero(labels == label) for label in range(1, count)]
    wrong = np.zeros(count - 1, np.int64)
    missing = np.zeros(count - 1, np.int64)
    worst = np.zeros(count - 1, np.float64)
    for place in placements:
        frame = load_frame(place['frame'])
        for i, (ys, xs) in enumerate(points):
            tx, ty = xs + place['x'], ys + place['y']
            visible = (tx >= 0) & (ty >= 0) & (tx < frame.shape[1]) & (ty < frame.shape[0])
            missing[i] += int((~visible).sum())
            gap = np.abs(frame[ty[visible], tx[visible]].astype(np.float32)
                         - rgb[ys[visible], xs[visible]].astype(np.float32)).max(axis=1) / 257
            wrong[i] += int((gap > shows).sum())
            if len(gap):
                worst[i] = max(worst[i], float(gap.max()))
        del frame
    for i, (ys, xs) in enumerate(points):
        keep = wrong[i] == 0 and missing[i] == 0
        if keep:
            accepted[ys, xs] = True
        rows.append(dict(component=i + 1, pixels=int(stats[i+1, cv2.CC_STAT_AREA]), accepted=bool(keep),
            source_over30_occurrences=int(wrong[i]), offscreen_occurrences=int(missing[i]),
            max_source_error=float(worst[i])))
    return accepted, rows


def run(shot, root=RESULTS):
    shot, root = Path(shot).resolve(), Path(root).resolve()
    aligned, output = root / 'aligned', root / 'diagnostics'
    require(aligned.is_dir() and output.is_dir(), 'reuse existing aligned and diagnostics directories')
    manifest, receipt_path = aligned / 'layers.json', aligned / 'source-report.json'
    scene, receipt = [json.loads(path.read_bytes()) for path in (manifest, receipt_path)]
    require(scene['shot'] == shot.name and receipt['status'] == 'complete_unpromoted_source_silhouette_hypothesis',
            'matching current source hypothesis required')
    rows = {(row['layer'], row['state']): row for row in receipt['state_rows']}
    sources = [shot / f'f{i:05d}.png' for i in range(scene['frames'])]
    require(sorted(shot.glob('f*.png')) == sources, 'complete original source roster required')
    bindings = {str(path): digest(path) for path in (manifest, receipt_path, *sources)}
    for source in sources:
        require(receipt['input_bindings'].get(str(source)) == bindings[str(source)], 'original differs from source receipt')
    for layer in scene['layers']:
        for path in state_paths(aligned, layer):
            bindings[str(path)] = digest(path)
    for name in ('source_outline_context.py', 'test_source_outline_context.py', 'reconstruct.py',
                 'compare_layers.py', 'layer_files.py', 'plate_alpha.py', 'support_diagnostic.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    owned = review_outputs(output, ['source-outline-context.json', 'source-outline-context.npz',
                                    'source-outline-context.png'], bindings)
    verify(bindings)
    owned['source-outline-context.json'].unlink(missing_ok=True)
    reports, masks, panels = [], {}, []
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for layer in scene['layers']:
            for state, path in enumerate(state_paths(aligned, layer)):
                row = rows[layer['layer'], state]
                home = row['home']
                original, saved = picture(sources[home], 3), picture(path, 4)
                x, y = row['crop_origin']
                h, w = saved.shape[:2]
                require(np.array_equal(saved[..., :3], original[y:y+h, x:x+w]), 'state RGB does not match chosen original')
                alpha = saved[..., 3] > 0
                _, regions, ink = reconstruct.flat_regions(original)
                exterior = exterior_flat_regions(regions, alpha, (x, y))
                proposed, evidence = outline_proposals(saved[..., :3], alpha, ink[y:y+h, x:x+w], exterior)
                placements = [p for p in layer['placements'] if p['state'] == state]
                require(len(placements) > 0, 'used source state required')
                def load_frame(index):
                    return original if index == home else picture(sources[index], 3)
                accepted, components = validate_components(saved[..., :3], proposed, placements, load_frame)
                require(not (accepted & alpha).any() and not (accepted & ~proposed).any(), 'outline control escaped proposed fringe')
                stem = f'layer_{layer["layer"]}_state_{state}'
                masks[stem + '_proposed'] = np.packbits(proposed, axis=-1)
                masks[stem + '_accepted'] = np.packbits(accepted, axis=-1)
                report = dict(layer=layer['layer'], state=state, home=home, origin=[x, y], shape=[h, w],
                    current_pixels=int(alpha.sum()), accepted_pixels=int(accepted.sum()),
                    rejected_pixels=int((proposed & ~accepted).sum()), components=components,
                    masks=dict(proposed=stem + '_proposed', accepted=stem + '_accepted'), **evidence)
                reports.append(report)
                if accepted.any():
                    rgb = saved[..., :3].astype(np.float32) / 257
                    after = alpha | accepted
                    images = [rgb, checkerboard(rgb * alpha[..., None], alpha.astype(np.float32)),
                              checkerboard(rgb * after[..., None], after.astype(np.float32))]
                    panel = comparison_frame(images, 400, labels=(f'SOURCE L{layer["layer"]} S{state}',
                                                                  'CURRENT', 'FRINGE HYPOTHESIS'))
                    panels.append((int(accepted.sum()), panel))
                    panels = sorted(panels, key=lambda pair: -pair[0])[:6]
                print(json.dumps({k: v for k, v in report.items() if k not in ('components', 'masks')}), flush=True)
                del original, saved, regions, ink
    finally:
        cv2.setNumThreads(threads)
    verify(bindings)
    np.savez_compressed(owned['source-outline-context.npz'], **masks)
    image = np.concatenate([panel for _, panel in panels], axis=0) if panels else np.zeros((80, 1200, 3), np.uint8)
    require(cv2.imwrite(str(owned['source-outline-context.png']), image), 'could not write outline review')
    outputs = {str(owned[name]): digest(owned[name]) for name in ('source-outline-context.npz', 'source-outline-context.png')}
    report = dict(status='complete_unpromoted_source_outline_control', states=reports,
        proposed_pixels=sum(row['proposed_pixels'] for row in reports),
        accepted_pixels=sum(row['accepted_pixels'] for row in reports),
        rejected_pixels=sum(row['rejected_pixels'] for row in reports), input_bindings=bindings,
        output_bindings=outputs, scope=dict(plate_used=False, old_alpha_used=False, rgb_unchanged=True,
            recomposition_used=False, manual_regions=False, promoted=False, manifest_exported=False,
            source_color_fringe_only=True, physical_matte=False,
            limitation='Observed fringe RGB already mixes foreground and original background. '
                       'Adding binary coverage is not a valid arbitrary-background alpha matte or ownership proof.'))
    owned['source-outline-context.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=ROOT / 'work/shots/market-pan')
    parser.add_argument('--root', type=Path, default=RESULTS)
    args = parser.parse_args()
    run(args.shot, args.root)
