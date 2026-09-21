"""Conservative temporal context for newly claimed, frame-clipped source regions."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np

import reconstruct
from compare_layers import comparison_frame, digest, picture, require, review_outputs, verify
from layer_files import state_paths
from plate_alpha import checkerboard
from refine_source_states import validate_receipt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'test/out/layers-market-pan'
WINDOW, DONORS, MARGIN, SEARCH = 16, 6, 8, 2
MEAN_ERROR, WRONG_FRACTION, AMBIGUITY, REGION_ERROR = 6., .001, .25, 10.


def place_mask(shape, mask, origin):
    x, y = origin
    h, w = mask.shape
    require(mask.dtype == bool and x >= 0 and y >= 0 and x + w <= shape[1]
            and y + h <= shape[0], 'source-bounded boolean state mask required')
    output = np.zeros(shape, bool)
    output[y:y + h, x:x + w] = mask
    return output


def border_proposals(regions, prior, candidate):
    require(regions.ndim == 2 and prior.shape == candidate.shape == regions.shape
            and prior.dtype == candidate.dtype == bool and regions.min() >= 0,
            'source labels and matching boolean alpha required')
    size = np.bincount(regions.ravel())
    old = np.bincount(regions[prior], minlength=len(size))
    new = np.bincount(regions[candidate], minlength=len(size))
    border = np.unique(np.concatenate((regions[0], regions[-1], regions[:, 0], regions[:, -1])))
    return [int(label) for label in border if label != 0 and size[label] > 0
            and old[label] == 0 and new[label] == size[label]]


def masked_source_fit(source, donor, core, seed):
    require(source.dtype == donor.dtype == np.uint16 and source.shape == donor.shape
            and source.ndim == 3 and source.shape[2] == 3 and core.dtype == bool
            and core.shape == source.shape[:2], 'matching source16 frames and boolean core required')
    ys, xs = np.nonzero(core)
    if len(xs) < 16:
        return None, dict(accepted=False, reason='insufficient_source_core', core_pixels=len(xs))
    height, width = core.shape
    expected = source[ys, xs].astype(np.float32)
    fits = []
    for dy in range(int(seed[1]) - SEARCH, int(seed[1]) + SEARCH + 1):
        for dx in range(int(seed[0]) - SEARCH, int(seed[0]) + SEARCH + 1):
            tx, ty = xs + dx, ys + dy
            if tx.min() < 0 or ty.min() < 0 or tx.max() >= width or ty.max() >= height:
                continue
            gap = np.abs(donor[ty, tx].astype(np.float32) - expected) / 257
            fits.append(dict(offset=[dx, dy], mean_error=float(gap.mean()),
                             over30_fraction=float((gap.max(axis=1) > 30).mean())))
    if not fits:
        return None, dict(accepted=False, reason='source_core_not_fully_observed', core_pixels=len(xs))
    fits.sort(key=lambda row: (row['mean_error'], row['offset'][1], row['offset'][0]))
    best = fits[0]
    margin = fits[1]['mean_error'] - best['mean_error'] if len(fits) > 1 else None
    report = dict(best, core_pixels=len(xs), alternatives=len(fits), competing_margin=margin,
                  accepted=False, camera_seed=[int(v) for v in seed])
    if best['mean_error'] > MEAN_ERROR or best['over30_fraction'] > WRONG_FRACTION:
        report['reason'] = 'source_art_identity'
    elif margin is None or margin < AMBIGUITY:
        report['reason'] = 'ambiguous_source_fit'
    else:
        report.update(accepted=True, reason=None)
        return tuple(best['offset']), report
    return None, report


def has_margin(xs, ys, shape, margin=MARGIN):
    return bool(len(xs) and xs.min() >= margin and ys.min() >= margin
                and xs.max() < shape[1] - margin and ys.max() < shape[0] - margin)


def donor_background(source, donor, donor_alpha, xs, ys, offset):
    tx, ty = xs + offset[0], ys + offset[1]
    report = dict(accepted=False, offset=list(offset), region_pixels=len(xs),
                  mapped_bounds=[int(tx.min()), int(ty.min()), int(tx.max()) + 1, int(ty.max()) + 1])
    if not has_margin(tx, ty, source.shape[:2]):
        return dict(report, reason='insufficient_observation_margin')
    foreground = int(donor_alpha[ty, tx].sum())
    gap = np.abs(source[ys, xs].astype(np.float32) - donor[ty, tx].astype(np.float32)).max(axis=1) / 257
    report.update(donor_foreground_pixels=foreground, region_max_source_error=float(gap.max()),
                  region_mean_source_error=float(gap.mean()))
    if foreground:
        return dict(report, reason='donor_region_not_background')
    if gap.max() > REGION_ERROR:
        return dict(report, reason='region_source_appearance')
    return dict(report, accepted=True, reason=None)


def distinct_donors(rows, home):
    selected, seen = [], {home}
    for row in sorted(rows, key=lambda row: (abs(row['home'] - home), row['home'], row['state'])):
        if row['home'] in seen or abs(row['home'] - home) > WINDOW:
            continue
        seen.add(row['home'])
        selected.append(row)
    return selected


def run(shot, root=OUTPUT):
    shot, root = Path(shot).resolve(), Path(root).resolve()
    aligned, diagnostics = root / 'aligned', root / 'diagnostics'
    require(aligned.is_dir() and diagnostics.is_dir(), 'reuse existing aligned and diagnostics directories')
    source_manifest, source_receipt = aligned / 'source-layers.json', aligned / 'source-report.json'
    guarded_manifest, guarded_receipt = root / 'guarded-layers.json', root / 'guarded-report.json'
    scene, receipt, guarded, old_receipt = [json.loads(path.read_bytes()) for path in
        (source_manifest, source_receipt, guarded_manifest, guarded_receipt)]
    require(receipt['status'] == 'complete_unpromoted_source_silhouette_hypothesis', 'completed source hypothesis required')
    bindings = validate_receipt(guarded, old_receipt, guarded_manifest, root, shot)
    for path in (source_manifest, source_receipt, guarded_receipt):
        bindings[str(path)] = digest(path)
    require(receipt['input_bindings'].get(str(guarded_manifest)) == digest(guarded_manifest)
            and receipt['input_bindings'].get(str(guarded_receipt)) == digest(guarded_receipt),
            'source hypothesis has different guarded ancestry')
    require(scene['shot'] == guarded['shot'] and scene['frames'] == guarded['frames']
            and scene['size'] == guarded['size'] and scene['plate']['at'] == guarded['plate']['at'],
            'source hypothesis geometry differs from guarded ancestry')
    source_paths, prior_paths, prior_rows = {}, {}, {}
    for layer in scene['layers']:
        old_layer = next(row for row in guarded['layers'] if row['layer'] == layer['layer'])
        require(layer['states'] == old_layer['states'], 'source state identity count changed')
        for state, path in enumerate(state_paths(aligned, layer)):
            source_paths[layer['layer'], state] = path
        for state, path in enumerate(state_paths(root, old_layer)):
            prior_paths[layer['layer'], state] = path
        legacy = next(row for row in old_receipt['layers'] if row['layer'] == layer['layer'])['geometry']['runs']
        for state, row in enumerate(legacy):
            prior_rows[layer['layer'], state] = row
    plate = aligned / scene['plate']['file']
    require(plate.resolve().parent == aligned, 'source plate must be inside aligned directory')
    for path in (source_manifest, plate, *source_paths.values()):
        require(receipt['output_bindings'].get(str(path)) == digest(path), 'source output changed since receipt')
        bindings[str(path)] = digest(path)
    for name in ('source_border_context.py', 'test_source_border_context.py', 'reconstruct.py',
                 'compare_layers.py', 'layer_files.py', 'plate_alpha.py', 'refine_source_states.py',
                 'support_diagnostic.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    rows = {(row['layer'], row['state']): row for row in receipt['state_rows']}
    require(set(rows) == set(source_paths), 'source receipt does not cover the state roster')
    for key, row in rows.items():
        require(row['home'] == prior_rows[key]['home'] and row['source_origin'] == prior_rows[key]['source_origin'],
                'source receipt changed home or guarded source origin')
    names = ['layers.json'] + [f'context-layer-{lid}-state-{state:03d}.png' for lid, state in source_paths]
    exports = review_outputs(aligned, names, bindings)
    review = review_outputs(diagnostics, ['source-border-context.json', 'source-border-context.png'], bindings)
    verify(bindings)
    review['source-border-context.json'].unlink(missing_ok=True)
    result = deepcopy(scene)
    spots = np.asarray(scene['plate']['at'], np.float64)
    state_reports, outputs, panels, changed = [], {}, [], 0
    previous_threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for key, row in rows.items():
            lid, state = key
            home = row['home']
            original = picture(shot / f'f{home:05d}.png', 3)
            current_state, old_state = picture(source_paths[key], 4), picture(prior_paths[key], 4)
            origin, old_origin = tuple(row['crop_origin']), tuple(prior_rows[key]['source_origin'])
            x, y = origin
            h, w = current_state.shape[:2]
            require(np.array_equal(current_state[..., :3], original[y:y+h, x:x+w]), 'source RGB changed')
            require(np.all((current_state[..., 3] == 0) | (current_state[..., 3] == 65535)), 'binary source alpha required')
            prior = place_mask(original.shape[:2], old_state[..., 3] > 0, old_origin)
            candidate = place_mask(original.shape[:2], current_state[..., 3] > 0, origin)
            _, regions, _ = reconstruct.flat_regions(original)
            proposals = border_proposals(regions, prior, candidate)
            log = dict(layer=lid, state=state, home=home, proposals=len(proposals), regions=[], removed_pixels=0)
            after = candidate.copy()
            if proposals:
                core = cv2.erode(prior.astype(np.uint8), np.ones((5, 5), np.uint8),
                    borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
                donors = distinct_donors([other for other in rows.values() if other['layer'] == lid], home)
                for region in proposals:
                    ys, xs = np.nonzero(regions == region)
                    region_log = dict(region=region, pixels=len(xs), bounds=[int(xs.min()), int(ys.min()),
                        int(xs.max()) + 1, int(ys.max()) + 1], accepted=False, donors=[], skipped_context=[])
                    witnesses = []
                    for other in donors:
                        if len(region_log['donors']) >= DONORS:
                            break
                        donor_home = other['home']
                        seed = np.rint(spots[home] - spots[donor_home]).astype(int)
                        if not has_margin(xs + seed[0], ys + seed[1], original.shape[:2], MARGIN + SEARCH):
                            region_log['skipped_context'].append(donor_home)
                            continue
                        donor = picture(shot / f'f{donor_home:05d}.png', 3)
                        offset, identity = masked_source_fit(original, donor, core, seed)
                        attempt = dict(home=donor_home, state=other['state'], identity=identity)
                        if offset is not None:
                            donor_state = picture(source_paths[lid, other['state']], 4)
                            dx, dy = other['crop_origin']
                            dh, dw = donor_state.shape[:2]
                            require(np.array_equal(donor_state[..., :3], donor[dy:dy+dh, dx:dx+dw]),
                                    'donor source RGB changed')
                            donor_alpha = place_mask(donor.shape[:2], donor_state[..., 3] > 0, (dx, dy))
                            evidence = donor_background(original, donor, donor_alpha, xs, ys, offset)
                            attempt['background'] = evidence
                            if evidence['accepted']:
                                witnesses.append(donor_home)
                        region_log['donors'].append(attempt)
                        del donor
                    if len(witnesses) >= 2:
                        after[ys, xs] = False
                        region_log['accepted'] = True
                        log['removed_pixels'] += len(xs)
                    region_log['witness_homes'] = witnesses
                    region_log['reason'] = None if region_log['accepted'] else 'fewer_than_two_distinct_background_witnesses'
                    log['regions'].append(region_log)
            require(not (prior & candidate & ~after).any() and not (after & ~candidate).any(),
                    'context veto erased prior foreground or introduced alpha')
            if log['removed_pixels']:
                changed += 1
                output_state = current_state.copy()
                output_state[..., 3] = after[y:y+h, x:x+w].astype(np.uint16) * 65535
                name = f'context-layer-{lid}-state-{state:03d}.png'
                require(cv2.imwrite(str(exports[name]), output_state), 'could not write context state')
                outputs[str(exports[name])] = digest(exports[name])
                layer = next(layer for layer in result['layers'] if layer['layer'] == lid)
                layer['files'][state] = name
                if len(panels) < 6:
                    rgb = current_state[..., :3].astype(np.float32) / 257
                    before_alpha, after_alpha = candidate[y:y+h, x:x+w], after[y:y+h, x:x+w]
                    images = [rgb, checkerboard(rgb * before_alpha[..., None], before_alpha.astype(np.float32)),
                              checkerboard(rgb * after_alpha[..., None], after_alpha.astype(np.float32))]
                    panels.append(comparison_frame(images, 400, labels=(f'SOURCE L{lid} S{state}',
                                                                       'SOURCE ALPHA', 'BORDER CONTEXT')))
            state_reports.append(log)
            print(json.dumps({k: v for k, v in log.items() if k != 'regions'}), flush=True)
    finally:
        cv2.setNumThreads(previous_threads)
    verify(bindings)
    exports['layers.json'].write_text(json.dumps(result, indent=1) + '\n')
    outputs[str(exports['layers.json'])] = digest(exports['layers.json'])
    if panels:
        diagnostic = np.concatenate(panels, axis=0)
    else:
        diagnostic = np.full((80, 1200, 3), 24, np.uint8)
        cv2.putText(diagnostic, 'NO BORDER REGION PASSED THE CONTEXT CONTROL', (16, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (240, 240, 240), 1, cv2.LINE_AA)
    require(cv2.imwrite(str(review['source-border-context.png']), diagnostic), 'could not write context diagnostic')
    outputs[str(review['source-border-context.png'])] = digest(review['source-border-context.png'])
    verify(bindings)
    verify(outputs)
    report = dict(status='complete_unpromoted_source_border_context', source=str(shot),
        states=state_reports, changed_states=changed, removed_pixels=sum(row['removed_pixels'] for row in state_reports),
        thresholds=dict(donor_window=WINDOW, maximum_donors=DONORS, observation_margin=MARGIN,
            registration_search=SEARCH, core_erosion=5, mean_source_error=MEAN_ERROR,
            over30_fraction=WRONG_FRACTION, ambiguity_margin=AMBIGUITY, region_max_error=REGION_ERROR,
            distinct_witnesses=2), input_bindings=bindings, output_bindings=outputs,
        scope=dict(source_rgb_unchanged=True, placements_unchanged=True, states_unchanged=True,
            plate_unchanged=True, prior_foreground_preserved=True, recomposition_used=False,
            manual_regions=False, learned_model=False, promoted=False, quality_claim=False,
            limitation='Two same-layer source-alpha observations are conservative evidence, not verified ownership.'))
    review['source-border-context.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=ROOT / 'work/shots/market-pan')
    parser.add_argument('--root', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.shot, args.root)
