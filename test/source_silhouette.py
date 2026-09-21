"""Source-only GrabCut silhouette control; never modifies current layer manifests."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np

import reconstruct
from compare_layers import comparison_frame, digest, picture, require, review_outputs, verify
from layer_files import state_paths
from plate_alpha import checkerboard
from result_paths import validate_result_directory


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'test/out/layers-market-pan'
CASES = ((3, 5), (3, 9), (3, 10), (3, 13), (1, 23), (1, 26))


@dataclass
class Silhouette:
    rgb: np.ndarray
    current: np.ndarray
    refined: np.ndarray
    seeds: np.ndarray
    origin: tuple
    report: dict


def source_background_anchors(frame, hard_foreground, crop_origin, state_origin, state_shape):
    """Source flat regions can anchor scenery only beyond the state box, without core conflicts."""
    previous_threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        count, regions, _ = reconstruct.flat_regions(frame)
    finally:
        cv2.setNumThreads(previous_threads)
    x, y = state_origin
    h, w = state_shape
    left, top = crop_origin
    ch, cw = hard_foreground.shape
    crop_regions = regions[top:top+ch, left:left+cw]
    sizes = np.bincount(regions.ravel(), minlength=count)
    inside = np.bincount(regions[y:y+h, x:x+w].ravel(), minlength=count)
    outside = sizes-inside
    core_hits = np.bincount(crop_regions[hard_foreground], minlength=count)
    exterior = (outside >= 300) & (outside >= .25*sizes)
    exterior[0] = False
    eligible = exterior & (core_hits == 0)
    anchors = eligible[crop_regions]
    crop_counts = np.bincount(crop_regions.ravel(), minlength=count)
    relevant = np.flatnonzero(exterior & (crop_counts > 0))
    report = dict(enabled=True, outside_minimum=300, outside_fraction=.25,
        anchored_pixels=int(anchors.sum()), anchored_regions=int((eligible & (crop_counts > 0)).sum()),
        conflicting_regions=int((exterior & (core_hits > 0) & (crop_counts > 0)).sum()),
        ink_propagation=False,
        regions=[dict(region=int(i), pixels=int(sizes[i]), outside_pixels=int(outside[i]),
            core_pixels=int(core_hits[i]), crop_pixels=int(crop_counts[i]),
            accepted=bool(eligible[i])) for i in relevant])
    return anchors, report


def refine(frame, alpha, origin, *, padding=32, erosion=5, iterations=5, grain_sigma=.6,
           source_anchors=False):
    """Analyze a padded original crop; return untouched source16 RGB and new alpha."""
    require(frame.dtype == np.uint16 and frame.ndim == 3 and frame.shape[2] == 3,
            'source must be uint16 BGR')
    require(alpha.dtype == bool and alpha.ndim == 2 and alpha.any(),
            'current alpha must be a nonempty bool mask')
    require(len(origin) == 2 and all(type(v) is int for v in origin), 'integer source origin required')
    require(type(padding) is int and padding >= 2 and type(erosion) is int and erosion >= 3
            and erosion % 2 == 1 and type(iterations) is int and 1 <= iterations <= 20,
            'padding>=2, odd erosion>=3 and1..20 iterations required')
    require(np.isfinite(grain_sigma) and 0 <= grain_sigma <= 2, 'grain sigma must be within0..2')
    require(type(source_anchors) is bool, 'source_anchors must be boolean')
    x, y = origin
    h, w = alpha.shape
    height, width = frame.shape[:2]
    require(x >= 0 and y >= 0 and x+w <= width and y+h <= height,
            'current state must be inside its source original')
    left, top, right, bottom = max(0, x-padding), max(0, y-padding), min(width, x+w+padding), min(height, y+h+padding)
    rgb = frame[top:bottom, left:right].copy()
    current = np.zeros(rgb.shape[:2], bool)
    current[y-top:y-top+h, x-left:x-left+w] = alpha
    hard_fg = cv2.erode(current.astype(np.uint8), np.ones((erosion, erosion), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    require(int(hard_fg.sum()) >= 16, 'insufficient eroded foreground core')
    hard_bg = np.zeros(current.shape, bool)
    # A frame border cutting through the source state is not background evidence.
    if left < x:
        hard_bg[:, 0] = True
    if right > x+w:
        hard_bg[:, -1] = True
    if top < y:
        hard_bg[0, :] = True
    if bottom > y+h:
        hard_bg[-1, :] = True
    require(hard_bg.any(), 'no observed padding boundary for background seeds')
    require(not np.any(hard_bg & current), 'padding boundary overlaps current foreground')
    anchor_report = dict(enabled=False)
    if source_anchors:
        anchors, anchor_report = source_background_anchors(frame, hard_fg, (left, top), origin, alpha.shape)
        hard_bg |= anchors
    require(not np.any(hard_bg & hard_fg), 'source background anchors overlap foreground core')
    seeds = np.full(current.shape, cv2.GC_PR_BGD, np.uint8)
    seeds[current] = cv2.GC_PR_FGD
    seeds[hard_fg] = cv2.GC_FGD
    seeds[hard_bg] = cv2.GC_BGD
    analysis = cv2.convertScaleAbs(rgb, alpha=1/257)
    if grain_sigma:
        analysis = cv2.GaussianBlur(analysis, (3, 3), grain_sigma)
    labels = seeds.copy()
    before_threads = cv2.getNumThreads()
    start = time.monotonic()
    try:
        cv2.setNumThreads(1)
        cv2.setRNGSeed(0)
        cv2.grabCut(analysis, labels, None, np.zeros((1, 65), np.float64),
                    np.zeros((1, 65), np.float64), iterations, cv2.GC_INIT_WITH_MASK)
    finally:
        cv2.setNumThreads(before_threads)
    refined = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    require(refined[hard_fg].all() and not refined[hard_bg].any(), 'hard seeds changed unexpectedly')
    report = dict(source_origin=[x, y], crop_origin=[left, top], crop_size=[right-left, bottom-top],
        padding=padding, erosion=erosion, iterations=iterations, grain_sigma=grain_sigma,
        hard_foreground_pixels=int(hard_fg.sum()), hard_background_pixels=int(hard_bg.sum()),
        probable_foreground_pixels=int((seeds == cv2.GC_PR_FGD).sum()),
        probable_background_pixels=int((seeds == cv2.GC_PR_BGD).sum()),
        current_pixels=int(current.sum()), refined_pixels=int(refined.sum()),
        added_pixels=int((refined & ~current).sum()), removed_pixels=int((current & ~refined).sum()),
        seconds=time.monotonic()-start,
        source_anchors=anchor_report,
        hard_background=('Observed padding boundary plus unconflicted source-flat exterior anchors.' if source_anchors else
            'Only crop boundary with observed padding; never missing-alpha interiors or clipped source edges.'),
        source_rgb_unchanged=True, physical_alpha_claim=False, background_ownership_verified=False)
    return Silhouette(rgb, current, refined, seeds, (left, top), report)


def run(shot, guarded_root=OUTPUT, output=None, *, source_anchors=False):
    shot, guarded_root = Path(shot).resolve(), Path(guarded_root).resolve()
    output = validate_result_directory(guarded_root/'diagnostics' if output is None else output)
    require(output != guarded_root and output.is_dir(),
            'reuse the existing diagnostics directory, separate from guarded inputs; no new folders')
    manifest_path, receipt_path = guarded_root/'guarded-layers.json', guarded_root/'guarded-report.json'
    scene, receipt = [json.loads(path.read_bytes()) for path in (manifest_path, receipt_path)]
    require(scene['shot'] == shot.name and receipt['status'] == 'complete_source_state_refinement',
            'matching source shot and completed guarded receipt required')
    bindings = {str(path): digest(path) for path in (manifest_path, receipt_path,
        *[Path(__file__).with_name(name).resolve() for name in ('source_silhouette.py',
          'test_source_silhouette.py', 'reconstruct.py', 'compare_layers.py', 'plate_alpha.py',
          'layer_files.py', 'support_diagnostic.py', 'result_paths.py')])}
    require(receipt['output_bindings'].get(str(manifest_path)) == bindings[str(manifest_path)],
            'guarded manifest differs from its source receipt')
    cases = []
    for layer_id, state_id in CASES:
        layer = next(layer for layer in scene['layers'] if layer['layer'] == layer_id)
        diagnostic = next(layer for layer in receipt['layers'] if layer['layer'] == layer_id)['geometry']['runs'][state_id]
        source = shot/f'f{diagnostic["home"]:05d}.png'
        state = state_paths(guarded_root, layer)[state_id]
        for path, registry in ((source, receipt['input_bindings']), (state, receipt['output_bindings'])):
            require(registry.get(str(path)) == digest(path), 'state or original differs from guarded receipt')
            bindings[str(path)] = digest(path)
        cases.append((layer_id, state_id, diagnostic, source, state))
    prefix = 'source-anchored' if source_anchors else 'source-silhouette'
    names = [prefix+'-report.json']
    for lid, state_id, *_ in cases:
        stem = f'{prefix}-layer-{lid}-state-{state_id:03d}'
        names.extend((stem+'.png', stem+'-alpha.png', stem+'-rgba.png'))
    owned = review_outputs(output, names, bindings)
    verify(bindings)
    owned[prefix+'-report.json'].unlink(missing_ok=True)
    rows, outputs = [], {}
    for lid, state_id, diagnostic, source, state_path in cases:
        original, state = picture(source, 3), picture(state_path, 4)
        x, y = diagnostic['source_origin']
        h, w = state.shape[:2]
        require(np.array_equal(state[..., :3], original[y:y+h, x:x+w]),
                'saved RGB is not the declared source rectangle')
        require(np.all((state[..., 3] == 0) | (state[..., 3] == 65535)), 'binary source-state alpha required')
        result = refine(original, state[..., 3] > 0, (x, y), source_anchors=source_anchors)
        color = result.rgb.astype(np.float32)/np.float32(257)
        images = [color, checkerboard(color*result.current[..., None], result.current.astype(np.float32)),
                  checkerboard(color*result.refined[..., None], result.refined.astype(np.float32))]
        stem = f'{prefix}-layer-{lid}-state-{state_id:03d}'
        products = {
            stem+'.png': comparison_frame(images, color.shape[1], exact_height=color.shape[0],
                                          labels=('ORIGINAL SOURCE', 'CURRENT ALPHA',
                                                  'ANCHORED CONTROL' if source_anchors else 'GRABCUT CONTROL')),
            stem+'-alpha.png': result.refined.astype(np.uint8)*255,
            stem+'-rgba.png': np.dstack((result.rgb, result.refined.astype(np.uint16)*65535)),
        }
        for name, image in products.items():
            require(cv2.imwrite(str(owned[name]), image), 'could not write silhouette diagnostic')
            outputs[str(owned[name])] = digest(owned[name])
        rows.append(dict(layer=lid, state=state_id, home=diagnostic['home'],
                         source=str(source), saved_state=str(state_path), **result.report))
        print(json.dumps(rows[-1]), flush=True)
    verify(bindings)
    verify(outputs)
    report = dict(status='complete_source_silhouette_control', source_anchors=source_anchors,
        guarded_root=str(guarded_root), output=str(output), cases=rows, input_bindings=bindings,
        output_bindings=outputs, scope=dict(native_only=True, source_rgb_untouched=True, plate_used=False,
            inpainting=False, learned_model=False, manual_masks=False, manual_boxes=False,
            state_box_plus_fixed_padding=True, source_frames_used=len({row['home'] for row in rows}),
            current_manifest_modified=False, quality_claim=False,
            limitations='Hard foreground inherits surviving alpha errors. RGB color agreement does not establish layer ownership; inspect foreground loss, background leakage and filled legitimate gaps.'))
    owned[prefix+'-report.json'].write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=ROOT/'work/shots/market-pan')
    parser.add_argument('--guarded-root', type=Path, default=OUTPUT)
    parser.add_argument('--out', type=Path, help='existing diagnostics directory; defaults to --guarded-root/diagnostics')
    parser.add_argument('--source-anchors', action='store_true')
    args = parser.parse_args()
    run(args.shot, args.guarded_root, args.out, source_anchors=args.source_anchors)
