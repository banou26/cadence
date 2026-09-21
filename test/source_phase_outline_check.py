"""Evaluation-only phase check on a frozen proposed-fringe pixel universe."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, manifest, require, review_outputs
from layer_files import state_paths
from result_paths import RESULT_ROOT, validate_result_directory
from review_source_outline import expand_mask
from review_source_phase import phase_registry
from source_plate_context import strict_sample
from support_diagnostic import digest, picture, verify


def component_phase_check(rgb, proposed, placements, phases, load_frame, shows=30.):
    require(rgb.dtype == np.uint16 and rgb.shape == (*proposed.shape, 3)
            and proposed.dtype == bool and np.isfinite(shows) and shows > 0,
            'source16 RGB, equal boolean proposals, and positive source threshold required')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(proposed.astype(np.uint8), connectivity=8)
    ys, xs = np.nonzero(proposed)
    ids = labels[ys, xs]
    rows = [dict(component=label, pixels=int(stats[label, cv2.CC_STAT_AREA]),
        original_accepted=True, phase_accepted=True, original_source_over30_occurrences=0,
        phase_source_over30_occurrences=0, target_offscreen_occurrences=0, phase_missing_tap_occurrences=0,
        original_max_source_error=0., phase_max_source_error=0., held_frames=[])
        for label in range(1, count)]
    if not len(xs):
        return rows
    direct = rgb[ys, xs].astype(np.float32)
    source_whole = np.ones(proposed.shape, bool)
    for place in placements:
        frame = load_frame(place['frame'])
        require(frame.dtype == np.uint16 and frame.ndim == 3 and frame.shape[2] == 3,
                'original source16 frame required')
        phase = np.asarray(phases[place['frame']], np.float64)
        require(phase.shape == (2,) and np.isfinite(phase).all() and np.max(np.abs(phase)) <= .75,
                'finite bounded selected sampling phase required')
        if np.array_equal(phase, [0., 0.]):
            prediction, whole = direct, np.ones(len(xs), bool)
        else:
            mx = (xs.astype(np.float32) + np.float32(phase[0])).reshape(1, -1)
            my = (ys.astype(np.float32) + np.float32(phase[1])).reshape(1, -1)
            prediction, whole = strict_sample(rgb, mx, my, source_whole)
            prediction, whole = prediction[0], whole[0]
        tx, ty = xs + place['x'], ys + place['y']
        visible = (tx >= 0) & (ty >= 0) & (tx < frame.shape[1]) & (ty < frame.shape[0])
        baseline_error, phase_error = np.zeros(len(xs)), np.zeros(len(xs))
        original = frame[ty[visible], tx[visible]].astype(np.float32)
        baseline_error[visible] = np.abs(original - direct[visible]).max(axis=1) / 257.
        phase_error[visible] = np.abs(original - prediction[visible]).max(axis=1) / 257.
        for row in rows:
            here = ids == row['component']
            visible_here, compared = here & visible, here & visible & whole
            baseline_wrong = int((visible_here & (baseline_error > shows)).sum())
            phase_wrong = int((compared & (phase_error > shows)).sum())
            missing, offscreen = int((here & ~whole).sum()), int((here & ~visible).sum())
            old_max = float(baseline_error[visible_here].max()) if visible_here.any() else 0.
            new_max = float(phase_error[compared].max()) if compared.any() else 0.
            row['original_accepted'] &= baseline_wrong == 0 and offscreen == 0
            row['phase_accepted'] &= phase_wrong == 0 and missing == 0 and offscreen == 0
            row['original_source_over30_occurrences'] += baseline_wrong
            row['phase_source_over30_occurrences'] += phase_wrong
            row['target_offscreen_occurrences'] += offscreen
            row['phase_missing_tap_occurrences'] += missing
            row['original_max_source_error'] = max(row['original_max_source_error'], old_max)
            row['phase_max_source_error'] = max(row['phase_max_source_error'], new_max)
            worst = int(np.argmax(np.where(compared, phase_error, -1))) if compared.any() else None
            row['held_frames'].append(dict(frame=place['frame'], sampling_phase=phase.tolist(),
                original_over30=baseline_wrong, phase_over30=phase_wrong, missing_source_taps=missing,
                target_offscreen=offscreen, original_max_source_error=old_max, phase_max_source_error=new_max,
                worst_phase_screen_xy=[int(tx[worst]), int(ty[worst])] if worst is not None else None))
        del frame
    return rows


def witness_panel(rgb, proposed, component, placements, phases, load_frame):
    _, labels = cv2.connectedComponents(proposed.astype(np.uint8), connectivity=8)
    mask = labels == component
    ys, xs = np.nonzero(mask)
    require(len(xs) > 0, 'nonempty diagnostic component required')
    cx, cy = int(np.median(xs)), int(np.median(ys))
    left, top = max(0, cx - 72), max(0, cy - 72)
    right, bottom = min(rgb.shape[1], cx + 73), min(rgb.shape[0], cy + 73)
    yy, xx = np.mgrid[top:bottom, left:right].astype(np.float32)
    panels = []
    for place in placements:
        frame = load_frame(place['frame'])
        require(left + place['x'] >= 0 and top + place['y'] >= 0
                and right + place['x'] <= frame.shape[1] and bottom + place['y'] <= frame.shape[0],
                'diagnostic crop must be fully visible')
        source = frame[top+place['y']:bottom+place['y'], left+place['x']:right+place['x']].astype(np.float32) / 257.
        phase = phases[place['frame']]
        shifted, known = strict_sample(rgb, xx + np.float32(phase[0]), yy + np.float32(phase[1]),
                                      np.ones(rgb.shape[:2], bool))
        shifted = shifted / 257.
        shifted[~known] = (128, 0, 128)
        marked = source.copy()
        marked[mask[top:bottom, left:right]] = (255, 0, 255)
        panels.append(comparison_frame([source, rgb[top:bottom, left:right].astype(np.float32) / 257., shifted, marked],
            right-left, exact_height=bottom-top,
            labels=(f'ORIGINAL F{place["frame"]}', 'INTEGER RGB', 'FITTED PHASE', 'FROZEN PIXELS')))
        del frame
    return np.concatenate(panels)


def run(shot, layers=RESULT_ROOT / 'aligned', output=RESULT_ROOT / 'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'existing separate diagnostics directory required')
    scene, _, _, _, bindings = manifest(layers)
    outline_path, phase_path = output / 'source-supported-outline.json', output / 'source-phase-fit.json'
    outline, phase_report = [json.loads(path.read_bytes()) for path in (outline_path, phase_path)]
    require(outline['status'] == 'complete_unpromoted_source_supported_outline_control', 'completed source proposals required')
    for report in (outline, phase_report):
        require(all(report['input_bindings'].get(name) == value for name, value in bindings.items()),
                'control belongs to different current layers')
        verify(report['input_bindings'])
        verify(report['output_bindings'])
    bindings.update(outline['input_bindings'])
    bindings.update(phase_report['input_bindings'])
    source_path = layers / 'source-report.json'
    source = json.loads(source_path.read_bytes())
    registry = phase_registry(scene, phase_report, source['state_rows'])
    sources = [shot / f'f{frame:05d}.png' for frame in range(scene['frames'])]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == sources, 'complete original roster required')
    for path in sources:
        checksum = digest(path)
        require(all(report['input_bindings'].get(str(path)) == checksum for report in (outline, phase_report)),
                'original differs between source controls')
        bindings[str(path)] = checksum
    mask_path = output / 'source-supported-outline.npz'
    require(outline['output_bindings'].get(str(mask_path)) == digest(mask_path), 'proposal mask binding differs')
    for path in (outline_path, phase_path, source_path, mask_path):
        bindings[str(path)] = digest(path)
    for name in ('source_phase_outline_check.py', 'test_source_phase_outline_check.py', 'review_source_outline.py',
                 'review_source_phase.py', 'source_plate_context.py', 'compare_layers.py', 'layer_files.py',
                 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    files = review_outputs(output, ('source-phase-outline-check.json', 'source-phase-outline-check.png'), bindings)
    verify(bindings)
    files['source-phase-outline-check.json'].unlink(missing_ok=True)
    provenance = {(row['layer'], row['state']): row for row in source['state_rows']}
    proposals = {(row['layer'], row['state']): row for row in outline['states']}
    expected = {(layer['layer'], index) for layer in scene['layers'] for index in range(layer['states'])}
    require(set(provenance) == set(proposals) == expected, 'exact source-state roster required')
    results, witness = [], None
    transitions = {name: dict(components=0, pixels=0) for name in
                   ('pass_to_pass', 'pass_to_refuse', 'refuse_to_pass', 'refuse_to_refuse')}
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        with np.load(mask_path, allow_pickle=False) as masks:
            for layer in scene['layers']:
                for index, path in enumerate(state_paths(layers, layer)):
                    key = (layer['layer'], index)
                    row, proof = proposals[key], provenance[key]
                    home, origin = proof['home'], proof['crop_origin']
                    saved = picture(path, 4)
                    original = picture(sources[home], 3)
                    height, width = saved.shape[:2]
                    require(np.array_equal(saved[..., :3], original[origin[1]:origin[1]+height, origin[0]:origin[0]+width]),
                            'state RGB differs from chosen original')
                    del original
                    proposed = expand_mask(masks[row['masks']['proposed']], row['shape'])
                    accepted = expand_mask(masks[row['masks']['accepted']], row['shape'])
                    members = [p for p in layer['placements'] if p['state'] == index]
                    phases = {p['frame']: registry[layer['layer'], index, p['frame']] for p in members}
                    load_frame = lambda frame: picture(sources[frame], 3)
                    components = component_phase_check(saved[..., :3], proposed, members, phases, load_frame)
                    prior = {c['component']: c for c in row['components']}
                    require(len(prior) == len(components), 'proposed component roster differs')
                    for component in components:
                        before = prior[component['component']]
                        require(component['pixels'] == before['pixels']
                                and component['original_accepted'] == before['accepted']
                                and component['original_source_over30_occurrences'] == before['source_over30_occurrences']
                                and component['target_offscreen_occurrences'] == before['offscreen_occurrences']
                                and abs(component['original_max_source_error'] - before['max_source_error']) < 1e-5,
                                'integer source check failed to reproduce frozen component decision')
                        transition = ('pass' if component['original_accepted'] else 'refuse') + '_to_' \
                            + ('pass' if component['phase_accepted'] else 'refuse')
                        transitions[transition]['components'] += 1
                        transitions[transition]['pixels'] += component['pixels']
                        component['transition'] = transition
                        if key == (1, 41) and component['component'] == 11:
                            witness = dict(layer=key[0], state=index, home=home, **component)
                            panel = witness_panel(saved[..., :3], proposed, component['component'], members, phases, load_frame)
                            require(cv2.imwrite(str(files['source-phase-outline-check.png']), panel), 'failed to write native phase witness')
                    require(sum(c['pixels'] for c in components if c['original_accepted']) == int(accepted.sum()),
                            'accepted source-mask population differs')
                    results.append(dict(layer=key[0], state=index, home=home, proposed_pixels=int(proposed.sum()), components=components))
                    print(json.dumps(dict(layer=key[0], state=index, components=len(components),
                        refuse_to_pass=sum(c['pixels'] for c in components if c['transition'] == 'refuse_to_pass'),
                        pass_to_refuse=sum(c['pixels'] for c in components if c['transition'] == 'pass_to_refuse'))), flush=True)
    finally:
        cv2.setNumThreads(threads)
    verify(bindings)
    report = dict(status='complete_evaluation_only_phase_outline_check', states=results,
        state_count=len(results), transitions=transitions, reviewed_component=witness,
        scope=dict(evaluation_only=True, proposed_pixel_universe_unchanged=True, threshold_codes=30.,
            output_masks=False, source_rgb_modified=False, source_homes_modified=False, phase_refit=False,
            shifted_matte_validated=False, ownership_proved=False, promoted=False,
            prediction='Raw chosen source RGB sampled at frozen local pixel + independently selected phase. '
                       'Every nonzero source tap must remain inside the original source crop.',
            limitation='Comparison locations remain the exact frozen proposed pixel coordinates at original integer placements. '
                       'This does not certify resampled foreground alpha, new boundary pixels, background unmixing, '
                       'occlusion ownership, or an actually shifted composite.'),
        input_bindings=bindings, output_bindings={str(files['source-phase-outline-check.png']):
            digest(files['source-phase-outline-check.png'])} if witness else {})
    files['source-phase-outline-check.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1] / 'work/shots/market-pan')
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT / 'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT / 'diagnostics')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
