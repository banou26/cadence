"""Evaluation-only source evidence at reviewed matte and ownership defects."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, manifest, require, review_outputs
from layer_files import state_paths
from result_paths import RESULT_ROOT, validate_result_directory
from review_source_outline import expand_mask
from source_supported_outline import observed_atlas, sample_observed
from support_diagnostic import digest, picture, verify


CASES = (
    ('dark-cloak-contour', 72, 3, (1580, 559)),
    ('opaque-boot-line-top', 59, 1, (803, 965)),
    ('opaque-boot-line-bottom', 59, 1, (803, 966)),
    ('snow-beside-boot-right', 25, 1, (1698, 920)),
    ('snow-beside-boot-left', 25, 1, (1533, 952)),
    ('carried-gray-object-rim', 99, 1, (275, 874)),
)
REVIEWED_SOURCE_SHA256 = {
    25: '90649a8044da83d8f3b5cad17ce2f37ac5f75ee76c6f5bc64b54b7872a3ac1a4',
    59: '7c61e2ed760afc08b4fe36ff0ab6010920e6a96f2a0db38781fdaa1622de8550',
    72: '013a67436922ffd2ff0a4499ee53eaf207959fab454f406e907e8c9b0d041cce',
    99: '4921309ad5b2e6b2c45245515b8871dd2bd63dcee053519877015c03b0dc84e2',
}
INTERPRETATIONS = {
    25: 'Reviewed snow is background incorrectly retained in foreground over a contaminated plate. '
        'Zero eligible-clear votes do not mean no original observation shows snow. Alpha unmixing '
        'must not relabel visible snow as character foreground to hide the plate error.',
    59: 'The reviewed phase-only errors remain opaque with whole source support. These are internal '
        'line/resampling errors, not demonstrated background leakage; changing alpha is not a justified repair.',
    72: 'The dark source contour lacks strictly supported B at the required taps. Neighboring clear '
        'observations cannot certify the missing pixel B, and the much brighter render plate is not '
        'independent B evidence. Both background and constant-foreground assumptions remain unresolved.',
    99: 'Expanded clear observations support B and a large source residual at the reviewed object rim. '
        'They support evaluating foreground coverage, not a unique alpha. Its mixed local core fails '
        'the proposed constant-foreground matte prior.',
}


def feasible_alpha_interval(color, background, foreground_low, foreground_high):
    """Exact channelwise feasibility, conditional on the supplied F interval.

    A returned interval is not an alpha estimate or an ownership decision.
    """
    arrays = [np.asarray(value, np.float64) for value in
              (color, background, foreground_low, foreground_high)]
    require(all(value.shape == (3,) and np.isfinite(value).all() for value in arrays),
            'finite BGR vectors required')
    color, background, low, high = arrays
    require(np.all(low <= high), 'ordered foreground bounds required')
    lower, upper = 0., 1.
    for delta, lo, hi in zip(color - background, low - background, high - background):
        for coefficient, limit in ((lo, delta), (-hi, -delta)):
            if coefficient > 0:
                upper = min(upper, limit / coefficient)
            elif coefficient < 0:
                lower = max(lower, limit / coefficient)
            elif limit < 0:
                return None
    return [float(lower), float(upper)] if lower <= upper else None


def local_core_ranges(rgb, core, point, radius, *, square=False):
    x, y = point
    height, width = core.shape
    left, top, right, bottom = max(0, x-radius), max(0, y-radius), min(width, x+radius+1), min(height, y+radius+1)
    yy, xx = np.mgrid[top:bottom, left:right]
    here = core[top:bottom, left:right].copy()
    if not square:
        here &= ((xx-x)**2 + (yy-y)**2 <= radius**2)
    values = rgb[top:bottom, left:right][here].astype(np.float64) / 257.
    if not len(values):
        return dict(radius=radius, pixels=0)
    return dict(radius=radius, pixels=len(values), minimum_BGR=values.min(axis=0).tolist(),
                maximum_BGR=values.max(axis=0).tolist(), median_BGR=np.median(values, axis=0).tolist(),
                max_channel_range=float(np.ptp(values, axis=0).max()))


def run(shot, layers=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    scene, _, _, _, base = manifest(layers)
    bindings = dict(base)
    receipts = {}
    for name in ('source-phase-fit.json', 'source-supported-outline.json',
                 'source-edge-context-plate-report.json', 'source-phase-joint-report.json'):
        path = output/name
        receipt = json.loads(path.read_bytes())
        verify(receipt['input_bindings'])
        verify(receipt.get('output_bindings', {}))
        require(all(receipt['input_bindings'].get(key) == value for key, value in base.items()),
                'diagnostic does not belong to current layers')
        require(all(bindings[key] == value for key, value in receipt['input_bindings'].items() if key in bindings),
                'diagnostics disagree on shared inputs')
        bindings.update(receipt['input_bindings'])
        bindings[str(path)] = digest(path)
        receipts[name] = receipt
    for name in ('source_edge_identifiability.py', 'test_source_edge_identifiability.py',
                 'source_supported_outline.py', 'source_plate_context.py', 'review_source_outline.py',
                 'compare_layers.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    files = review_outputs(output, ('source-edge-identifiability.json', 'source-edge-identifiability.png'), bindings)
    source_receipt = json.loads((layers/'source-report.json').read_bytes())
    homes = {(row['layer'], row['state']): row for row in source_receipt['state_rows']}
    fits = {(row['layer'], row['state'], row['frame']): row
            for row in receipts['source-phase-fit.json']['placements']}
    proposals = {(row['layer'], row['state']): row
                 for row in receipts['source-supported-outline.json']['states']}
    plate_path = output/'source-edge-context-plate.png'
    plate = picture(plate_path, 4)
    evidence_path = output/'source-edge-context-plate-evidence.npz'
    bindings[str(plate_path)] = digest(plate_path)
    bindings[str(evidence_path)] = digest(evidence_path)
    evidence_receipt = receipts['source-edge-context-plate-report.json']
    require(all(evidence_receipt['output_bindings'].get(str(path)) == digest(path)
                for path in (plate_path, evidence_path)), 'independent B evidence is not authenticated')
    expanded_path, expanded_report_path = output/'source-clear-support.png', output/'source-clear-support.json'
    expanded_report = json.loads(expanded_report_path.read_bytes())
    require(expanded_report['status'] == 'complete_conditional_source_clear_support', 'completed expanded B evidence required')
    verify(expanded_report['input_bindings']); verify(expanded_report['output_bindings'])
    require(all(expanded_report['input_bindings'].get(key) == value for key, value in base.items()),
            'expanded B evidence does not belong to current layers')
    require(expanded_report['output_bindings'].get(str(expanded_path)) == digest(expanded_path),
            'expanded B image changed')
    require(all(bindings[key] == value for key, value in expanded_report['input_bindings'].items() if key in bindings),
            'expanded evidence disagrees on shared inputs')
    bindings.update(expanded_report['input_bindings'])
    bindings[str(expanded_path)] = digest(expanded_path)
    bindings[str(expanded_report_path)] = digest(expanded_report_path)
    expanded = picture(expanded_path, 4)
    with np.load(evidence_path, allow_pickle=False) as evidence:
        pool, accepted, chosen = evidence['pool_yx'], evidence['accepted'], evidence['chosen_slot']
        samples = evidence['samples_codes']
        observed, supported = observed_atlas(plate.shape[:2], pool, accepted, chosen, samples)
        selected_frames = evidence['selected_frames']
        clear, covered = evidence['clear'], evidence['covered']
        spread, clear_count, clear_span = evidence['spread'], evidence['clear_count'], evidence['clear_span']
    lookup = {tuple(map(int, pair)): index for index, pair in enumerate(pool)}

    poses = np.asarray(scene['plate']['at'], np.float64)[selected_frames]

    def atlas_taps(x, y, reference):
        result = []
        for ay in (int(np.floor(y)), int(np.floor(y))+1):
            for ax in (int(np.floor(x)), int(np.floor(x))+1):
                weight = max(0., 1-abs(x-ax)) * max(0., 1-abs(y-ay))
                if not weight:
                    continue
                index = lookup.get((ay, ax))
                row = dict(atlas_xy=[ax, ay], weight=weight, in_envelope=index is not None,
                           expanded_supported=bool(expanded[ay, ax, 3] == 65535))
                if index is not None:
                    valid = clear[:, index]
                    values = samples[valid, index]
                    source_x, source_y = ax - poses[:, 0], ay - poses[:, 1]
                    visible = ((source_x >= 0) & (source_x <= scene['size'][0]-1)
                               & (source_y >= 0) & (source_y <= scene['size'][1]-1))
                    raw = samples[visible, index]
                    matching = visible & (np.abs(samples[:, index] - reference).max(axis=1) <= 12.)
                    row.update(accepted=bool(accepted[index]), clear_count=int(clear_count[index]),
                        clear_span=int(clear_span[index]), clear_frames=selected_frames[valid].tolist(),
                        covered_frames=selected_frames[covered[:, index]].tolist(),
                        clear_range_codes=float(spread[index]) if np.isfinite(spread[index]) else None,
                        clear_minimum_BGR=values.min(axis=0).tolist() if len(values) else None,
                        clear_maximum_BGR=values.max(axis=0).tolist() if len(values) else None,
                        chosen_frame=int(selected_frames[chosen[index]]) if accepted[index] else None,
                        raw_visible_observations=int(visible.sum()),
                        raw_visible_minimum_BGR=raw.min(axis=0).tolist() if len(raw) else None,
                        raw_visible_maximum_BGR=raw.max(axis=0).tolist() if len(raw) else None,
                        raw_matching_reference_within12_frames=selected_frames[matching].tolist(),
                        raw_observation_note='Registered original samples, not certified clear background. Reference agreement is diagnostic only.')
                result.append(row)
        return result

    @lru_cache(maxsize=2)
    def original(frame):
        path = shot/f'f{frame:05d}.png'
        require(bindings.get(str(path)) == digest(path), 'source differs from authenticated diagnostics')
        if frame in REVIEWED_SOURCE_SHA256:
            require(digest(path) == REVIEWED_SOURCE_SHA256[frame], 'source differs from reviewed semantic witness')
        return picture(path, 3)

    reports, panels = [], []
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with np.load(output/'source-supported-outline.npz', allow_pickle=False) as archive:
            for name, frame, lid, (sx, sy) in CASES:
                layer = next(layer for layer in scene['layers'] if layer['layer'] == lid)
                place = next(row for row in layer['placements'] if row['frame'] == frame)
                key = lid, place['state']; provenance = homes[key]; home = provenance['home']
                x, y = provenance['crop_origin']; saved = picture(state_paths(layers, layer)[key[1]], 4)
                proposal = proposals[key]
                added = expand_mask(archive[proposal['masks']['proposed']], proposal['shape'])
                alpha = (saved[..., 3] > 0) | added
                core = cv2.erode(alpha.astype(np.uint8), np.ones((7, 7), np.uint8),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                ky, kx = np.mgrid[-3:4, -3:4]
                matte_core = cv2.erode(alpha.astype(np.uint8), (kx*kx+ky*ky <= 9).astype(np.uint8),
                                       borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                ky, kx = np.mgrid[-2:3, -2:3]
                matte_band = alpha & (cv2.dilate((~alpha).astype(np.uint8), (kx*kx+ky*ky <= 4).astype(np.uint8),
                                                borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
                h, w = alpha.shape
                require(np.array_equal(saved[..., :3], original(home)[y:y+h, x:x+w]), 'source RGB changed')
                bx, by = scene['plate']['at'][home]
                background, known = sample_observed(observed, supported, alpha.shape, (x+bx, y+by))
                expanded_background, expanded_known = sample_observed(expanded[..., :3], expanded[..., 3] == 65535,
                                                                       alpha.shape, (x+bx, y+by))
                plate_codes, plate_known = sample_observed(plate[..., :3], plate[..., 3] == 65535,
                                                           alpha.shape, (x+bx, y+by))
                phase = fits[lid, key[1], frame]['selected_sampling_phase']
                qx, qy = sx-place['x']+phase[0], sy-place['y']+phase[1]
                taps = []
                for ty in (int(np.floor(qy)), int(np.floor(qy))+1):
                    for tx in (int(np.floor(qx)), int(np.floor(qx))+1):
                        weight = max(0., 1-abs(qx-tx)) * max(0., 1-abs(qy-ty))
                        if not weight:
                            continue
                        require(0 <= tx < w and 0 <= ty < h, 'reviewed source tap outside crop')
                        color = saved[ty, tx, :3].astype(np.float64) / 257.
                        ranges = [local_core_ranges(saved[..., :3], core, (tx, ty), radius) for radius in (3, 7, 12)]
                        tap = dict(home_source_xy=[tx+x, ty+y], state_xy=[tx, ty], weight=weight,
                            composite_BGR=color.tolist(), old_alpha=bool(saved[ty, tx, 3]),
                            proposed=bool(added[ty, tx]), joint_seed_alpha=bool(alpha[ty, tx]),
                            inside_7x7_core=bool(core[ty, tx]), independently_observed_B=bool(known[ty, tx]),
                            expanded_independently_observed_B=bool(expanded_known[ty, tx]),
                            inside_planned_matte_band=bool(matte_band[ty, tx]),
                            planned_matte_core_window=local_core_ranges(saved[..., :3], matte_core, (tx, ty), 5, square=True),
                            actual_joint_plate_known=bool(plate_known[ty, tx]), actual_joint_plate_BGR=plate_codes[ty, tx].tolist(),
                            local_core_ranges=ranges, evidence_taps=atlas_taps(tx+x+bx, ty+y+by, color))
                        if known[ty, tx]:
                            tap['prior_observed_BGR'] = background[ty, tx].tolist()
                        if expanded_known[ty, tx]:
                            bg = expanded_background[ty, tx].astype(np.float64)
                            tap.update(expanded_observed_BGR=bg.tolist(), raw_C_minus_B=(color-bg).tolist(),
                                code_gamut_only_alpha_interval=feasible_alpha_interval(color, bg, np.zeros(3), np.full(3, 255.)),
                                observed_vs_render_B_max_difference=float(np.abs(bg-plate_codes[ty, tx]).max()))
                            for sample in [*ranges, tap['planned_matte_core_window']]:
                                if sample['pixels']:
                                    sample['conditional_alpha_interval'] = feasible_alpha_interval(
                                        color, bg, sample['minimum_BGR'], sample['maximum_BGR'])
                                    sample['conditional_alpha_interval_with_3code_margin'] = feasible_alpha_interval(
                                        color, bg, np.asarray(sample['minimum_BGR'])-3, np.asarray(sample['maximum_BGR'])+3)
                        taps.append(tap)
                reports.append(dict(name=name, frame=frame, layer=lid, state=key[1], home=home,
                    screen_xy=[sx, sy], source_sample_xy=[qx+x, qy+y], phase=phase,
                    target_original_BGR=(original(frame)[sy, sx].astype(float)/257).tolist(), source_taps=taps,
                    reviewed_interpretation=INTERPRETATIONS[frame]))
                radius=50; cx, cy=int(round(qx)), int(round(qy)); left=max(0,min(w-101,cx-radius));top=max(0,min(h-101,cy-radius))
                crop=np.s_[top:top+101, left:left+101]
                yy, xx=np.indices(alpha[crop].shape); check=np.where(((xx//8+yy//8)%2)[...,None],140,200)
                bg_view=np.where(expanded_known[crop][...,None],expanded_background[crop],check)
                overlay=saved[crop][...,:3].astype(np.float32)/257.
                overlay[~alpha[crop]]*=.3
                overlay[core[crop]]=.65*overlay[core[crop]]+.35*np.array([30,200,30])
                target=original(frame)[sy-radius:sy+radius+1,sx-radius:sx+radius+1].astype(np.float32)/257.
                panels.append(comparison_frame([target,saved[crop][...,:3].astype(np.float32)/257.,bg_view,overlay],
                    101,exact_height=101,labels=(f'F{frame} {sx},{sy}',f'HOME F{home} RGB','EXPANDED OBSERVED B','GREEN CORE PRIOR')))
    finally:
        cv2.setNumThreads(old_threads)
        original.cache_clear()
    verify(bindings)
    require(cv2.imwrite(str(files['source-edge-identifiability.png']),np.concatenate(panels)), 'native image write failed')
    result=dict(status='complete_evaluation_only_edge_identifiability',cases=reports,input_bindings=bindings,
        output_bindings={str(files['source-edge-identifiability.png']):digest(files['source-edge-identifiability.png'])},
        scope=dict(inference_changed=False,matte_estimated=False,manual_locations_evaluation_only=True,
            background_evidence='Strictly supported accepted temporal source samples; prior and expanded clear-support rules reported separately. Old joint plate is diagnostic, never B evidence.',
            foreground_prior='Current joint seed, with separate 7x7-square core neighborhoods and exact planned disk3-eroded core within11x11. Ownership is not certified. Raw local channel ranges are conditional assumptions, not recovered foreground color.',
            limitation='Known B and C alone leave alpha/F underdetermined. Feasible intervals quantify conditional ambiguity, not physical-alpha truth. Missing current B evidence does not prove no original frame can ever reveal background.'))
    files['source-edge-identifiability.json'].write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps([dict(name=r['name'],observed_B_taps=sum(t['independently_observed_B'] for t in r['source_taps']),
                          expanded_B_taps=sum(t['expanded_independently_observed_B'] for t in r['source_taps']),
                          taps=len(r['source_taps'])) for r in reports],indent=2))
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot',type=Path,default=Path(__file__).resolve().parents[1]/'work/shots/market-pan')
    parser.add_argument('--layers',type=Path,default=RESULT_ROOT/'aligned')
    parser.add_argument('--out',type=Path,default=RESULT_ROOT/'diagnostics')
    args=parser.parse_args()
    run(args.shot,args.layers,args.out)
