"""Read-only boundary coverage census; selected layer is an evaluation scope."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import reconstruct
from compare_layers import manifest, require, review_outputs
from layer_files import state_paths
from result_paths import RESULT_ROOT, validate_result_directory
from review_source_outline import expand_mask
from source_plate_context import strict_sample
from support_diagnostic import digest, picture, verify


REVIEWED_WITNESSES = ((56, 1765, 483), (63, 1631, 483), (98, 1430, 633),
                      (56, 1851, 568), (63, 1722, 558), (98, 1315, 691))


def source_witnesses(scene, evidence_path, bindings):
    """Sparse independently reviewed omissions, not inference coordinates."""
    with np.load(evidence_path, allow_pickle=False) as evidence:
        pool, frames = evidence['pool_yx'], evidence['selected_frames']
        clear, covered = evidence['clear'], evidence['covered']
        samples = evidence['samples_codes']
    lookup = {tuple(pair): index for index, pair in enumerate(pool)}
    spots = np.asarray(scene['plate']['at'], np.float64)
    width, height = scene['size']
    rows = []
    for frame in sorted({frame for frame, _, _ in REVIEWED_WITNESSES}):
        path = Path(__file__).resolve().parents[1]/'work/shots'/scene['shot']/f'f{frame:05d}.png'
        require(bindings.get(str(path)) == digest(path), 'reviewed original differs')
        original = picture(path, 3)
        _, regions, _ = reconstruct.flat_regions(original)
        lines = regions == 0
        distance, nearest = cv2.distanceTransformWithLabels(lines.astype(np.uint8), cv2.DIST_L2, 5,
                                                           labelType=cv2.DIST_LABEL_PIXEL)
        flat_y, flat_x = np.nonzero(~lines)
        nearest_y = np.zeros(int(nearest.max())+1, np.int32)
        nearest_x = np.zeros_like(nearest_y)
        nearest_y[nearest[~lines]], nearest_x[nearest[~lines]] = flat_y, flat_x
        for _, x, y in (case for case in REVIEWED_WITNESSES if case[0] == frame):
            nx, ny = int(nearest_x[nearest[y, x]]), int(nearest_y[nearest[y, x]])
            source_rgb = original[y, x].astype(np.float32)/257.
            flat_rgb = original[ny, nx].astype(np.float32)/257.
            px, py = np.asarray([x, y])+spots[frame]
            taps = []
            for ay in (int(np.floor(py)), int(np.floor(py))+1):
                for ax in (int(np.floor(px)), int(np.floor(px))+1):
                    weight = max(0., 1-abs(px-ax))*max(0., 1-abs(py-ay))
                    if not weight:
                        continue
                    index = lookup.get((ay, ax))
                    require(index is not None, 'reviewed omission falls outside evidence pool')
                    sx, sy = ax-spots[frames, 0], ay-spots[frames, 1]
                    visible = (sx >= 0) & (sy >= 0) & (sx <= width-1) & (sy <= height-1)
                    values = samples[visible, index]
                    taps.append(dict(atlas_xy=[ax, ay], weight=weight,
                        clear_frames=frames[clear[:, index]].tolist(),
                        foreground_covered_frames=int(covered[:, index].sum()),
                        raw_visible_frames=int(visible.sum()),
                        raw_visible_minimum_BGR=values.min(axis=0).tolist(),
                        raw_visible_maximum_BGR=values.max(axis=0).tolist(),
                        visible_not_wholly_covered_frames=frames[visible & ~covered[:, index]].tolist()))
            rows.append(dict(frame=frame, source_xy=[x, y], source_BGR=source_rgb.tolist(),
                source_flat_region=int(regions[y, x]), nearest_flat_xy=[nx, ny],
                nearest_flat_distance=float(distance[y, x]), nearest_flat_BGR=flat_rgb.tolist(),
                nearest_flat_color_gap=float(np.abs(source_rgb-flat_rgb).max()), taps=taps,
                note='Hand-reviewed character omission. Raw visible/noncovered samples are NOT clear BG witnesses. '
                     'Source ink cannot inherit a flat anchor when its color gap exceeds six codes.'))
        del original, regions, nearest
    return rows


def run(layer_id=3, layers=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics'):
    layers, output = Path(layers).resolve(), validate_result_directory(output)
    scene, _, _, _, bindings = manifest(layers)
    reports = {}
    for name in ('source-clear-outline', 'source-clear-support', 'source-edge-context-plate-report'):
        path = output/(name+'.json')
        report = json.loads(path.read_bytes())
        verify(report['input_bindings'])
        verify(report['output_bindings'])
        require(all(report['input_bindings'].get(k) == v for k, v in bindings.items()),
                'current layers differ from frozen control')
        reports[name] = report
    for report in reports.values():
        for name, value in report['input_bindings'].items():
            require(name not in bindings or bindings[name] == value, 'input receipts disagree')
            bindings[name] = value
    source_path = layers/'source-report.json'
    source = json.loads(source_path.read_bytes())
    homes = {(r['layer'], r['state']): r for r in source['state_rows']}
    outlines = {(r['layer'], r['state']): r for r in reports['source-clear-outline']['states']}
    plate_path, support_path = output/'source-edge-context-plate.png', output/'source-clear-support.png'
    archive_path = output/'source-clear-outline.npz'
    evidence_path = output/'source-edge-context-plate-evidence.npz'
    for path in (source_path, plate_path, support_path, archive_path, evidence_path,
                 Path(__file__).with_name('reconstruct.py').resolve(),
                 *(output/(name+'.json') for name in reports), Path(__file__).resolve()):
        bindings[str(path)] = digest(path)
    files = review_outputs(output, ('source-hood-background-audit.json', 'source-hood-background-audit.png'), bindings)
    plate, support = picture(plate_path, 4), picture(support_path, 4)
    h, w = plate.shape[:2]
    with np.load(evidence_path, allow_pickle=False) as evidence:
        pool = evidence['pool_yx']
        count, span, spread = evidence['clear_count'], evidence['clear_span'], evidence['spread']
        contradictions = evidence['contradictory_covered_count']
    reason = np.zeros((h, w), np.uint8)
    y, x = pool.T
    reason[y, x] = np.where(count == 0, 1, np.where(count < 4, 2,
        np.where(span < 18, 3, np.where(spread > 12, 4, 5))))
    names = {0: 'outside_evidence_pool', 1: 'zero_clear', 2: 'fewer_than_four_clear',
             3: 'short_span', 4: 'competing_clear_colors', 5: 'stable_clear'}
    lookup = {int(y)*w+int(x): i for i, (y, x) in enumerate(pool)}
    layer = next(row for row in scene['layers'] if row['layer'] == layer_id)
    rows, panels = [], []
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with np.load(archive_path, allow_pickle=False) as archive:
            for index, path in enumerate(state_paths(layers, layer)):
                drawing = picture(path, 4)
                original = drawing[..., :3]
                row, outline = homes[layer_id, index], outlines[layer_id, index]
                mask = (drawing[..., 3] > 0) | expand_mask(archive[outline['masks']['accepted']], outline['shape'])
                band = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~mask
                yy, xx = np.indices(mask.shape, dtype=np.float32)
                home, (ox, oy) = row['home'], row['crop_origin']
                ax, ay = np.asarray([ox, oy])+scene['plate']['at'][home]
                mx, my = xx+np.float32(ax), yy+np.float32(ay)
                _, known = strict_sample(support[..., :3], mx, my, support[..., 3] == 65535)
                alpha, _ = strict_sample(plate[..., 3], mx, my, np.ones((h, w), bool))
                unknown = alpha < 65534.5
                lacking = band & ~known
                counts = {}
                for value, name in names.items():
                    _, complete = strict_sample(reason, mx, my, reason != value)
                    counts[name+'_any_tap'] = int((lacking & ~complete).sum())
                locations = []
                # Ranking is solely a diagnostic witness selector, never an extraction rule.
                ys, xs = np.nonzero(band & unknown)
                ordered = sorted(zip(ys.tolist(), xs.tolist()), key=lambda p: float(alpha[p]))
                used = []
                for cy, cx in ordered:
                    if any((cx-px)**2+(cy-py)**2 < 16**2 for py, px in used):
                        continue
                    used.append((cy, cx))
                    taps = []
                    px, py = float(mx[cy, cx]), float(my[cy, cx])
                    for ty in (int(np.floor(py)), int(np.floor(py))+1):
                        for tx in (int(np.floor(px)), int(np.floor(px))+1):
                            weight = max(0., 1-abs(px-tx))*max(0., 1-abs(py-ty))
                            if not weight:
                                continue
                            slot = lookup.get(ty*w+tx)
                            tap = dict(atlas_xy=[tx, ty], weight=weight, reason=names[int(reason[ty, tx])])
                            if slot is not None:
                                tap.update(clear_count=int(count[slot]), clear_span=int(span[slot]),
                                    spread=float(spread[slot]) if np.isfinite(spread[slot]) else None,
                                    covered_contradictions=int(contradictions[slot]))
                            taps.append(tap)
                    locations.append(dict(source_xy=[ox+cx, oy+cy], atlas_xy=[px, py],
                        plate_alpha=float(alpha[cy, cx]/65535.), independent_B_known=bool(known[cy, cx]), taps=taps))
                    if len(locations) == 8:
                        break
                rows.append(dict(layer=layer_id, state=index, home=home, origin=[ox, oy],
                    boundary_pixels=int(band.sum()), missing_render_plate=int((band & unknown).sum()),
                    missing_render_plate_B_available=int((band & unknown & known).sum()),
                    independent_B_known=int((band & known).sum()),
                    missing_B_reasons=counts, diagnostic_witnesses=locations))
                if index in (5, 10, 11, 18, 24):
                    canvas = np.rint(original/257.).astype(np.uint8)
                    marked = canvas.copy()
                    marked[band & unknown & ~known] = (255, 0, 255)
                    marked[band & unknown & known] = (0, 220, 0)
                    panels.append((index, np.hstack((canvas, marked))))
    finally:
        cv2.setNumThreads(threads)
    maxwidth = max(panel.shape[1] for _, panel in panels)
    totalheight = sum(panel.shape[0]+24 for _, panel in panels)
    sheet = np.full((totalheight, maxwidth, 3), 28, np.uint8)
    top = 0
    for index, panel in panels:
        cv2.putText(sheet, f'L{layer_id} S{index}: original | missing plate, B absent magenta / present green',
            (4, top+17), cv2.FONT_HERSHEY_SIMPLEX, .40, (240, 240, 240), 1, cv2.LINE_AA)
        sheet[top+24:top+24+panel.shape[0], :panel.shape[1]] = panel
        top += panel.shape[0]+24
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        witnesses = source_witnesses(scene, evidence_path, bindings)
    finally:
        cv2.setNumThreads(threads)
    verify(bindings)
    require(cv2.imwrite(str(files['source-hood-background-audit.png']), sheet), 'diagnostic PNG write failed')
    report = dict(status='complete_read_only_source_boundary_background_census', layer=layer_id, states=rows,
        reviewed_character_omissions=witnesses,
        totals={key: sum(r[key] for r in rows) for key in ('boundary_pixels', 'missing_render_plate',
            'missing_render_plate_B_available', 'independent_B_known')}, input_bindings=bindings,
        output_bindings={str(files['source-hood-background-audit.png']): digest(files['source-hood-background-audit.png'])},
        scope=dict(source_home_only=True, boundary_radius=3, changed_current=False,
            manual_inference_regions=False, semantics_proved=False,
            note='Outer contour of current plus accepted binary alpha at chosen original homes. '
                 'This census does not establish foreground/background ownership or repair any pixel.'))
    files['source-hood-background-audit.json'].write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report['totals']), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layer', type=int, default=3)
    args = parser.parse_args()
    run(args.layer)
