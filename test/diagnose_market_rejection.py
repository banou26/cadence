"""Trace real wagon samples through the unchanged native rejection decisions."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import extract
import reconstruct

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'test/out/.market-rejection-diagnostic'
LAYERS = ROOT/'test/out/layers-market-pan'
SHOT = ROOT/'work/shots/market-pan'
ROI = (2080, 550, 2720, 1080)
POINTS = ((2403, 760), (2434, 818), (2406, 650), (2400, 728))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def nearest_ids(regions, lines):
    _, labels = cv2.distanceTransformWithLabels(lines.astype(np.uint8), cv2.DIST_L2, 3,
                                               labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros(int(labels.max())+1, np.int32)
    lookup[labels[~lines]] = regions[~lines]
    return lookup[labels]


def scalar_sample(array, x, y):
    return float(cv2.remap(array.astype(np.float32), np.array([[x]], np.float32),
                          np.array([[y]], np.float32), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)[0, 0])


def run():
    cv2.setNumThreads(1)
    OUTPUT.mkdir(parents=True, exist_ok=False)
    files = [*sorted(SHOT.glob('f*.png')), LAYERS/'layers.json', LAYERS/'plate-evidence.npz',
             LAYERS/'layer-0-plate.png', Path(__file__).resolve(), Path(extract.__file__),
             Path(reconstruct.__file__), ROOT/'test/recover_background.py']
    bindings = {str(p.resolve()): sha(p) for p in files}
    with np.load(LAYERS/'plate-evidence.npz', allow_pickle=False) as data:
        spots, contested, old_clear = data['spots'], data['contested'], data['clear_seen']
    _, frames = reconstruct.read_shot(SHOT)
    print('rebuilding initial plate from117 actual originals', flush=True)
    initial, seen = reconstruct.build_plate(frames, spots, shape=contested.shape)
    reconstruct.patch_rim(frames, spots, initial, seen)
    print('computing exact original agreement/trust', flush=True)
    seen, agree = reconstruct.agreement(frames, spots, initial)
    trusted = ~contested | ((seen >= extract.WITNESSES) & (agree/np.maximum(seen, 1) < extract.CUT))
    mismatch = int((extract.contested_of(seen, agree) != contested).sum())
    cv2.imwrite(str(OUTPUT/'initial-plate.png'), initial)
    np.savez_compressed(OUTPUT/'initial-evidence.npz', seen=seen, agree=agree,
                        trusted=trusted, contested=contested, old_clear_seen=old_clear, spots=spots)
    print(f'initial envelope mismatches: {mismatch}', flush=True)
    x0, y0, x1, y1 = ROI
    zero = contested & (old_clear == 0)
    roi_zero = zero[y0:y1, x0:x1]
    results = []
    for index in (84, 116):
        frame, spot = frames[index], spots[index]
        height, width = frame.shape[:2]
        window = reconstruct.view_of(initial, *spot, height, width)
        here = reconstruct.view_of(contested.astype(np.float32)*255, *spot, height, width) > 127
        near = reconstruct.view_of(trusted.astype(np.float32)*255, *spot, height, width) > 127
        _, matches, raw = extract.split_frame(frame, window, here, near)
        clear = extract.local_background_clear(frame, window, here)
        corrected = raw & ~clear
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(raw.astype(np.uint8), kernel).astype(bool)
        corrected_dilated = cv2.dilate(corrected.astype(np.uint8), kernel).astype(bool)
        difference = np.abs(window-frame.astype(np.float32)).max(axis=2)/257
        tolerance = reconstruct.tolerance_of(window)
        count, regions, lines = reconstruct.flat_regions(frame)
        sizes = np.bincount(regions.ravel(), minlength=count)
        inside = np.bincount(regions.ravel(), weights=here.ravel(), minlength=count)
        outside = sizes-inside
        agree_in = np.bincount(regions.ravel(), weights=(matches & near & here).ravel(), minlength=count)
        agree_out = np.bincount(regions.ravel(), weights=(matches & ~here).ravel(), minlength=count)
        speaks = (outside >= extract.MIN_OUT) & (outside >= extract.OUT_SHARE*np.maximum(sizes, 1))
        continues = agree_out/np.maximum(outside, 1) >= extract.AGREES
        settled = agree_in/np.maximum(inside, 1) >= extract.INSIDE_AGREES
        scenery = np.where(speaks, continues, settled)
        nearest = nearest_ids(regions, lines)
        local_count, local = cv2.connectedComponents((matches & ~lines).astype(np.uint8), connectivity=4)
        local_sizes = np.bincount(local.ravel(), minlength=local_count)
        local_out = np.bincount(local.ravel(), weights=(~here).ravel(), minlength=local_count)
        anchored = (local_out >= extract.MIN_OUT) & (local_out >= extract.OUT_SHARE*np.maximum(local_sizes, 1))
        anchored[0] = False
        local_nearest = nearest_ids(local, lines)
        def pixel(x, y, weight):
            region = int(nearest[y, x] if lines[y, x] else regions[y, x])
            component = int(local_nearest[y, x] if lines[y, x] else local[y, x])
            return {'screen_xy': [x, y], 'weight': weight,
                    'source_BGR': (frame[y, x].astype(float)/257).tolist(),
                    'initial_sample_BGR': (window[y, x]/257).tolist(),
                    'difference': float(difference[y, x]), 'tolerance': float(tolerance[y, x]),
                    **{name: bool(a[y, x]) for name, a in dict(matches=matches, trusted=near,
                        here=here, ink_line=lines, raw=raw, local_clear=clear,
                        corrected=corrected, dilated=dilated, corrected_dilated=corrected_dilated).items()},
                    'raw_region': {'id': region, 'size': int(sizes[region]),
                        'outside': int(outside[region]), 'inside': int(inside[region]),
                        'agrees_inside': int(agree_in[region]), 'agrees_outside': int(agree_out[region]),
                        'outside_share': float(outside[region]/max(sizes[region], 1)),
                        'speaks': bool(speaks[region]), 'continues': bool(continues[region]),
                        'settled': bool(settled[region]), 'scenery': bool(scenery[region])},
                    'local_component': {'id': component, 'size': int(local_sizes[component]),
                        'outside': int(local_out[component]), 'anchored': bool(anchored[component])}}
        witnesses = []
        for px, py in POINTS:
            sx, sy = float(px-spot[0]), float(py-spot[1])
            base, fraction = cv2.convertMaps(np.array([[sx]], np.float32),
                np.array([[sy]], np.float32), cv2.CV_16SC2)
            ix, iy = [int(n) for n in base[0, 0]]
            fx, fy = int(fraction[0, 0]) % 32 / 32, int(fraction[0, 0]) // 32 / 32
            taps = [pixel(ix+dx, iy+dy, wx*wy) for dx, wx in ((0, 1-fx), (1, fx))
                    for dy, wy in ((0, 1-fy), (1, fy)) if wx*wy > 0]
            witnesses.append({'plate_xy': [px, py], 'screen_xy': [sx, sy],
                'old_clear_seen': int(old_clear[py, px]), 'initial_BGR': (initial[py, px]/257).tolist(),
                'seen': int(seen[py, px]), 'agree': int(agree[py, px]), 'trusted': bool(trusted[py, px]),
                'clear_fraction_raw': scalar_sample(~raw, sx, sy),
                'clear_fraction_after_dilation': scalar_sample(~dilated, sx, sy),
                'clear_fraction_corrected_raw': scalar_sample(~corrected, sx, sy),
                'clear_fraction_corrected_dilated': scalar_sample(~corrected_dilated, sx, sy),
                'source_taps': taps})
        mx, my = reconstruct.sample_map(spot, x0, x1, y0, y1)
        registered, whole = reconstruct.take(frame, mx, my)
        def map_mask(a):
            return cv2.remap(a.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT)
        raw_clear, dilated_clear = map_mask(~raw) > .999, map_mask(~dilated) > .999
        corrected_clear, corrected_dilate_clear = map_mask(~corrected) > .999, map_mask(~corrected_dilated) > .999
        population = roi_zero & whole
        summary = {'zero_clear_roi_pixels': int(population.sum()),
            'raw_rejected': int((population & ~raw_clear).sum()),
            'dilation_only_rejected': int((population & raw_clear & ~dilated_clear).sum()),
            'matching_all_taps': int((population & (map_mask(matches) > .999)).sum()),
            'corrected_raw_clear': int((population & corrected_clear).sum()),
            'corrected_dilated_clear': int((population & corrected_dilate_clear).sum())}
        maps = {name: map_mask(a) for name, a in dict(matches=matches, raw=raw,
            local_clear=clear, corrected=corrected, dilated=dilated, corrected_dilated=corrected_dilated).items()}
        np.savez_compressed(OUTPUT/f'frame-{index:03d}-maps.npz', **maps, old_zero_clear=roi_zero,
                            source_codes=registered/257, initial_codes=initial[y0:y1, x0:x1]/257)
        panels = []
        for title, image in [('ORIGINAL', registered/257), ('INITIAL PLATE', initial[y0:y1, x0:x1]/257),
                             *[(name, np.repeat((maps[name]*255)[..., None], 3, axis=2))
                               for name in ('matches', 'raw', 'local_clear', 'corrected_dilated')]]:
            panel = np.full((y1-y0+36, x1-x0, 3), 245, np.uint8)
            panel[36:] = np.clip(np.rint(image), 0, 255).astype(np.uint8)
            cv2.putText(panel, f'frame{index}: {title}', (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        .65, (20, 20, 20), 1, cv2.LINE_AA)
            panels.append(panel)
        cv2.imwrite(str(OUTPUT/f'frame-{index:03d}-decisions.png'),
                    np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])]))
        results.append({'frame': index, 'summary': summary, 'witnesses': witnesses})
        print(json.dumps({'frame': index, **summary}), flush=True)
    if any(sha(p) != h for p, h in bindings.items()):
        raise ValueError('source/producer changed during diagnosis')
    report = {'status': 'complete_actual_source_rejection_diagnostic', 'initial_envelope_difference': mismatch,
              'roi_plate_xyxy': ROI, 'frames': results, 'input_bindings': bindings,
              'scope': 'unchanged actual-source replay; no inference changes or synthetic fill',
              'thresholds': {name: getattr(extract, name) for name in
                  ('WITNESSES', 'CUT', 'MIN_OUT', 'OUT_SHARE', 'AGREES', 'INSIDE_AGREES')},
              'output_bindings': {str(p): sha(p) for p in OUTPUT.iterdir() if p.is_file()}}
    (OUTPUT/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'diagnostic complete: {OUTPUT}', flush=True)


if __name__ == '__main__':
    run()
