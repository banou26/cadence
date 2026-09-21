"""Withdraw contradictory source-only foreground seeds without declaring them background."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

import reconstruct
import source_silhouette
from compare_layers import comparison_frame, digest, picture, require, review_outputs, verify
from layer_files import state_paths
from plate_alpha import checkerboard


def conflict_seeds(frame, anchored):
    """Exterior-connected regions may contradict core ownership, not decide its replacement."""
    report = anchored.report['source_anchors']
    require(report.get('enabled') is True, 'anchored source evidence required')
    rows = [row for row in report['regions'] if row['outside_pixels'] >= 300
            and row['outside_pixels'] >= .25 * row['pixels'] and row['core_pixels'] > 0]
    seeds = anchored.seeds.copy()
    diagnostic = dict(conflicting_regions=len(rows), region_ids=[row['region'] for row in rows],
        withdrawn_hard_foreground_pixels=0, new_hard_background_pixels=0,
        remaining_hard_foreground_pixels=int((seeds == cv2.GC_FGD).sum()),
        prior_alpha_forced_background_pixels=0, other_regions_seed_changes=0, rerun=False)
    if not rows:
        return seeds, diagnostic
    previous_threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        _, regions, _ = reconstruct.flat_regions(frame)
    finally:
        cv2.setNumThreads(previous_threads)
    left, top = anchored.origin
    height, width = seeds.shape
    crop = regions[top:top + height, left:left + width]
    conflicted = np.isin(crop, diagnostic['region_ids'])
    withdraw = conflicted & anchored.current & (seeds == cv2.GC_FGD)
    background = conflicted & ~anchored.current
    require(int(withdraw.sum()) == sum(row['core_pixels'] for row in rows),
            'replayed source regions do not match anchored core conflicts')
    require(not np.any(conflicted & anchored.current & (seeds == cv2.GC_BGD)),
            'conflicting prior alpha was already forced background')
    diagnostic['withdrawn_hard_foreground_pixels'] = int(withdraw.sum())
    diagnostic['new_hard_background_pixels'] = int((background & (seeds != cv2.GC_BGD)).sum())
    seeds[conflicted & anchored.current] = cv2.GC_PR_FGD
    seeds[background] = cv2.GC_BGD
    diagnostic['remaining_hard_foreground_pixels'] = int((seeds == cv2.GC_FGD).sum())
    diagnostic['prior_alpha_forced_background_pixels'] = int(
        (anchored.current & (seeds == cv2.GC_BGD) & (anchored.seeds != cv2.GC_BGD)).sum())
    diagnostic['other_regions_seed_changes'] = int((~conflicted & (seeds != anchored.seeds)).sum())
    require(diagnostic['remaining_hard_foreground_pixels'] >= 16,
            'insufficient remaining hard foreground after source conflicts')
    require(diagnostic['prior_alpha_forced_background_pixels'] == 0
            and diagnostic['other_regions_seed_changes'] == 0, 'seed withdrawal escaped its source region')
    return seeds, diagnostic


def refine_conflicts(frame, alpha, origin, *, padding=32, erosion=5, iterations=5, grain_sigma=.6):
    anchored = source_silhouette.refine(frame, alpha, origin, padding=padding, erosion=erosion,
        iterations=iterations, grain_sigma=grain_sigma, source_anchors=True)
    seeds, diagnostic = conflict_seeds(frame, anchored)
    labels = seeds.copy()
    elapsed = 0.
    if diagnostic['conflicting_regions']:
        analysis = cv2.convertScaleAbs(anchored.rgb, alpha=1/257)
        if grain_sigma:
            analysis = cv2.GaussianBlur(analysis, (3, 3), grain_sigma)
        previous_threads = cv2.getNumThreads()
        start = time.monotonic()
        try:
            cv2.setNumThreads(1)
            cv2.setRNGSeed(0)
            cv2.grabCut(analysis, labels, None, np.zeros((1, 65), np.float64),
                        np.zeros((1, 65), np.float64), iterations, cv2.GC_INIT_WITH_MASK)
        finally:
            cv2.setNumThreads(previous_threads)
        refined = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
        require(refined[seeds == cv2.GC_FGD].all() and not refined[seeds == cv2.GC_BGD].any(),
                'hard seeds changed unexpectedly')
        diagnostic['rerun'] = True
        elapsed = time.monotonic() - start
    else:
        refined = anchored.refined.copy()
    diagnostic.update(seconds=elapsed,
        changed_from_anchored_pixels=int((refined != anchored.refined).sum()),
        added_to_anchored_pixels=int((refined & ~anchored.refined).sum()),
        removed_from_anchored_pixels=int((anchored.refined & ~refined).sum()))
    report = dict(anchored.report)
    report.update(hard_foreground_pixels=int((seeds == cv2.GC_FGD).sum()),
        hard_background_pixels=int((seeds == cv2.GC_BGD).sum()),
        probable_foreground_pixels=int((seeds == cv2.GC_PR_FGD).sum()),
        probable_background_pixels=int((seeds == cv2.GC_PR_BGD).sum()),
        refined_pixels=int(refined.sum()), added_pixels=int((refined & ~anchored.current).sum()),
        removed_pixels=int((anchored.current & ~refined).sum()),
        seconds=anchored.report['seconds'] + elapsed, source_seed_conflicts=diagnostic,
        hard_background='Existing anchored seeds plus conflicting exterior source-region pixels outside prior alpha; '
                        'conflicting prior alpha remains probable foreground, never hard background.')
    return source_silhouette.Silhouette(anchored.rgb, anchored.current, refined, seeds, anchored.origin, report)


def run(shot, layers=source_silhouette.OUTPUT, output=None):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = layers / 'diagnostics' if output is None else Path(output).resolve()
    require(output.is_dir(), 'reuse the existing result directory; no new folders')
    manifest, receipt_path = layers / 'guarded-layers.json', layers / 'guarded-report.json'
    scene, receipt = [json.loads(path.read_bytes()) for path in (manifest, receipt_path)]
    require(scene['shot'] == shot.name and receipt['status'] == 'complete_source_state_refinement',
            'matching source shot and completed guarded receipt required')
    helpers = ('source_seed_conflicts.py', 'test_source_seed_conflicts.py', 'source_silhouette.py',
               'reconstruct.py', 'compare_layers.py', 'plate_alpha.py', 'layer_files.py',
               'support_diagnostic.py')
    bindings = {str(path): digest(path) for path in (manifest, receipt_path,
                *[Path(__file__).with_name(name).resolve() for name in helpers])}
    require(receipt['output_bindings'].get(str(manifest)) == bindings[str(manifest)],
            'guarded manifest differs from its source receipt')
    cases = []
    for layer_id, state_id in source_silhouette.CASES:
        layer = next(row for row in scene['layers'] if row['layer'] == layer_id)
        diagnostic = next(row for row in receipt['layers'] if row['layer'] == layer_id)['geometry']['runs'][state_id]
        source = shot / f'f{diagnostic["home"]:05d}.png'
        state = state_paths(layers, layer)[state_id]
        for path, registry in ((source, receipt['input_bindings']), (state, receipt['output_bindings'])):
            require(registry.get(str(path)) == digest(path), 'state or original differs from guarded receipt')
            bindings[str(path)] = digest(path)
        cases.append((layer_id, state_id, diagnostic, source, state))
    names = ['source-conflicts-report.json']
    for layer_id, state_id, *_ in cases:
        stem = f'source-conflicts-layer-{layer_id}-state-{state_id:03d}'
        names.extend((stem + '.png', stem + '-alpha.png', stem + '-rgba.png'))
    owned = review_outputs(output, names, bindings)
    verify(bindings)
    owned['source-conflicts-report.json'].unlink(missing_ok=True)
    rows, outputs = [], {}
    for layer_id, state_id, diagnostic, source, state_path in cases:
        original, state = picture(source, 3), picture(state_path, 4)
        x, y = diagnostic['source_origin']
        height, width = state.shape[:2]
        require(np.array_equal(state[..., :3], original[y:y + height, x:x + width]),
                'saved RGB is not the declared source rectangle')
        require(np.all((state[..., 3] == 0) | (state[..., 3] == 65535)), 'binary source-state alpha required')
        stem = f'source-conflicts-layer-{layer_id}-state-{state_id:03d}'
        try:
            result = refine_conflicts(original, state[..., 3] > 0, (x, y))
        except ValueError as error:
            rows.append(dict(layer=layer_id, state=state_id, home=diagnostic['home'], refused=True,
                             reason=str(error)))
            for suffix in ('.png', '-alpha.png', '-rgba.png'):
                owned[stem + suffix].unlink(missing_ok=True)
            print(json.dumps(rows[-1]), flush=True)
            continue
        color = result.rgb.astype(np.float32) / np.float32(257)
        images = [color, checkerboard(color * result.current[..., None], result.current.astype(np.float32)),
                  checkerboard(color * result.refined[..., None], result.refined.astype(np.float32))]
        products = {
            stem + '.png': comparison_frame(images, color.shape[1], exact_height=color.shape[0],
                labels=('ORIGINAL SOURCE', 'CURRENT ALPHA', 'CONFLICT SEED CONTROL')),
            stem + '-alpha.png': result.refined.astype(np.uint8) * 255,
            stem + '-rgba.png': np.dstack((result.rgb, result.refined.astype(np.uint16) * 65535)),
        }
        for name, image in products.items():
            require(cv2.imwrite(str(owned[name]), image), 'could not write conflict diagnostic')
            outputs[str(owned[name])] = digest(owned[name])
        rows.append(dict(layer=layer_id, state=state_id, home=diagnostic['home'], refused=False,
                         source=str(source), saved_state=str(state_path), **result.report))
        print(json.dumps(rows[-1]), flush=True)
    verify(bindings)
    verify(outputs)
    report = dict(status='complete_source_seed_conflict_control', input_layers=str(layers),
        output_directory=str(output), cases=rows, input_bindings=bindings,
        output_bindings=outputs, scope=dict(native_only=True, source_rgb_untouched=True,
            plate_used=False, learned_model=False, manual_masks=False, manual_boxes=False,
            inpainting=False, current_manifest_modified=False, quality_claim=False,
            limitation='Seed contradictions become unknown, not evidence of background. '
                       'GrabCut color separation does not prove physical layer ownership.'))
    owned['source-conflicts-report.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=source_silhouette.ROOT / 'work/shots/market-pan')
    parser.add_argument('--layers', type=Path, default=source_silhouette.OUTPUT)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
