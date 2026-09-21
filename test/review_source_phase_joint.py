"""Unpromoted joint plate/fringe/phase render over frozen source drawing files."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, encode, manifest, metrics, require, review_outputs
from layer_files import state_paths
from plate_alpha import checkerboard, over_state, read_plate, sample_plate
from render_source_plate_context import authenticated_candidate
from result_paths import RESULT_ROOT, validate_result_directory
from review_source_outline import add_fringe, expand_mask
from review_source_phase import phase_registry, summarize
from source_phase_render import over_phase, phase_sample
from support_diagnostic import digest, picture, verify


def unique_rows(rows, fields, expected, name):
    found = {tuple(row[field] for field in fields): row for row in rows}
    require(len(found) == len(rows) and set(found) == set(expected), f'exact unique {name} roster required')
    return found


def checked_masks(state, proposed, accepted, outline, check, phases):
    """Authenticate the complete frozen pixel/component universe, not just counts."""
    require(state.dtype == np.uint16 and state.ndim == 3 and state.shape[2] == 4
            and proposed.dtype == accepted.dtype == bool and proposed.shape == accepted.shape == state.shape[:2],
            'source16 state and matching boolean masks required')
    require(np.isin(state[..., 3], (0, 65535)).all() and not (proposed & (state[..., 3] != 0)).any()
            and not (accepted & ~proposed).any(), 'fringes must be outside current binary alpha and preserve prior accepted')
    require(int(proposed.sum()) == outline['proposed_pixels'] == check['proposed_pixels']
            and int(accepted.sum()) == outline['accepted_pixels']
            and int((proposed & ~accepted).sum()) == outline['rejected_pixels'], 'mask populations differ')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(proposed.astype(np.uint8), connectivity=8)
    expected = {(index,) for index in range(1, count)}
    prior = unique_rows(outline['components'], ('component',), expected, 'prior component')
    checked = unique_rows(check['components'], ('component',), expected, 'phase-checked component')
    transitions = {'pass_to_pass': dict(components=0, pixels=0), 'refuse_to_pass': dict(components=0, pixels=0)}
    for index in range(1, count):
        old, row = prior[index,], checked[index,]
        region = labels == index
        pixels = int(stats[index, cv2.CC_STAT_AREA])
        require(type(old['accepted']) is bool and type(row['original_accepted']) is bool
                and type(row['phase_accepted']) is bool, 'boolean component verdicts required')
        require(pixels == old['pixels'] == row['pixels'] and old['accepted'] == row['original_accepted']
                and np.all(accepted[region] == old['accepted']), 'whole prior component verdict differs')
        require(row['phase_accepted'] and row['phase_source_over30_occurrences'] == 0
                and row['phase_missing_tap_occurrences'] == 0 and row['target_offscreen_occurrences'] == 0
                and np.isfinite(row['phase_max_source_error']) and 0 <= row['phase_max_source_error'] <= 30,
                'every proposed component must pass its complete frozen source-phase check')
        require(row['original_source_over30_occurrences'] == old['source_over30_occurrences']
                and row['target_offscreen_occurrences'] == old['offscreen_occurrences']
                and abs(row['original_max_source_error'] - old['max_source_error']) < 1e-5,
                'phase check original verdict does not reproduce prior source control')
        held = unique_rows(row['held_frames'], ('frame',), {(frame,) for frame in phases}, 'component held-frame')
        for (frame,), witness in held.items():
            require(np.array_equal(witness['sampling_phase'], phases[frame])
                    and witness['phase_over30'] == witness['missing_source_taps'] == witness['target_offscreen'] == 0
                    and np.isfinite(witness['phase_max_source_error']) and 0 <= witness['phase_max_source_error'] <= 30,
                    'component held-frame phase or passing evidence differs')
        transition = 'pass_to_pass' if old['accepted'] else 'refuse_to_pass'
        require(row['transition'] == transition, 'component transition differs')
        transitions[transition]['components'] += 1
        transitions[transition]['pixels'] += pixels
    return transitions


def merge_bindings(bindings, incoming):
    require(all(name not in bindings or bindings[name] == value for name, value in incoming.items()),
            'conflicting source/control bindings')
    bindings.update(incoming)


def run(shot, layers=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'existing separate diagnostic directory required')
    scene, current_plate, _, placements, current_bindings = manifest(layers)
    observed_plate, _, bindings = authenticated_candidate(output, current_bindings)
    paths = {name: output/file for name, file in (
        ('outline', 'source-supported-outline.json'), ('masks', 'source-supported-outline.npz'),
        ('phase', 'source-phase-fit.json'), ('check', 'source-phase-outline-check.json'))}
    controls = {name: json.loads(paths[name].read_bytes()) for name in ('outline', 'phase', 'check')}
    require(controls['outline']['status'] == 'complete_unpromoted_source_supported_outline_control'
            and controls['phase']['status'] == 'complete_source_phase_fit_control'
            and controls['check']['status'] == 'complete_evaluation_only_phase_outline_check',
            'completed supported-outline, phase, and component-check controls required')
    for control in controls.values():
        require(all(control['input_bindings'].get(name) == value for name, value in current_bindings.items()),
                'control belongs to different current layers')
        verify(control['input_bindings'])
        verify(control['output_bindings'])
        merge_bindings(bindings, control['input_bindings'])
    require(controls['outline']['output_bindings'].get(str(paths['masks'])) == digest(paths['masks']),
            'supported outline mask archive differs')
    require(controls['outline']['input_bindings'].get(str(observed_plate)) == digest(observed_plate),
            'supported outline and observed plate differ')
    for name in ('outline', 'masks', 'phase'):
        require(controls['check']['input_bindings'].get(str(paths[name])) == digest(paths[name]),
                'phase component check belongs to different proposal/phase controls')
    for path in paths.values():
        bindings[str(path)] = digest(path)
    source_path = layers/'source-report.json'
    source = json.loads(source_path.read_bytes())
    require(source['status'] == 'complete_unpromoted_source_silhouette_hypothesis'
            and all(control['input_bindings'].get(str(source_path)) == digest(source_path)
                    for control in controls.values()), 'same authenticated original state provenance required')
    bindings[str(source_path)] = digest(source_path)
    registry = phase_registry(scene, controls['phase'], source['state_rows'])
    expected = {(layer['layer'], index) for layer in scene['layers'] for index in range(layer['states'])}
    provenance = unique_rows(source['state_rows'], ('layer', 'state'), expected, 'original source-state')
    outline = unique_rows(controls['outline']['states'], ('layer', 'state'), expected, 'supported state')
    check = unique_rows(controls['check']['states'], ('layer', 'state'), expected, 'phase-checked state')
    originals = [shot/f'f{index:05d}.png' for index in range(scene['frames'])]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == originals, 'complete original source roster required')
    for path in originals:
        checksum = digest(path)
        require(all(control['input_bindings'].get(str(path)) == checksum for control in controls.values()),
                'original source differs between frozen controls')
        bindings[str(path)] = checksum
    for name in ('review_source_phase_joint.py', 'test_review_source_phase_joint.py', 'review_source_phase.py',
                 'review_source_outline.py', 'source_phase_render.py', 'compare_layers.py', 'plate_alpha.py',
                 'render_source_plate_context.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        if str(path) in bindings:
            require(bindings[str(path)] == digest(path), 'shared producer differs from frozen control')
        bindings[str(path)] = digest(path)
    outputs = review_outputs(output, ['source-phase-joint-comparison.mp4', 'source-phase-joint-report.json',
                                      'source-phase-joint-worst.png'], bindings)
    transitions = {name: dict(components=0, pixels=0) for name in ('pass_to_pass', 'refuse_to_pass')}
    masks, states, by_frame = {}, {}, {}
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with np.load(paths['masks'], allow_pickle=False) as archive:
            names = [row['masks'][name] for row in outline.values() for name in ('proposed', 'accepted')]
            require(len(set(names)) == len(names) and set(names) == set(archive.files), 'exact unique archive mask roster required')
            for layer in scene['layers']:
                for index, path in enumerate(state_paths(layers, layer)):
                    key = layer['layer'], index
                    row, proof, checked = outline[key], provenance[key], check[key]
                    drawing = picture(path, 4)
                    require(row['shape'] == list(drawing.shape[:2]) and row['home'] == checked['home'] == proof['home']
                            and row['origin'] == proof['crop_origin'], 'state shape/home/origin differs between controls')
                    home = picture(originals[proof['home']], 3)
                    x, y = proof['crop_origin']
                    h, w = drawing.shape[:2]
                    require(x >= 0 and y >= 0 and x+w <= home.shape[1] and y+h <= home.shape[0]
                            and np.array_equal(drawing[..., :3], home[y:y+h, x:x+w]), 'saved state RGB differs from original crop')
                    del home
                    members = [place for place in layer['placements'] if place['state'] == index]
                    require(members and any(place['frame'] == proof['home'] and [place['x'], place['y']] == [x, y]
                                            for place in members), 'original source-home placement must remain present')
                    proposed = expand_mask(archive[row['masks']['proposed']], row['shape'])
                    accepted = expand_mask(archive[row['masks']['accepted']], row['shape'])
                    phases = {place['frame']: registry[layer['layer'], index, place['frame']] for place in members}
                    counts = checked_masks(drawing, proposed, accepted, row, checked, phases)
                    for name, count in counts.items():
                        for field, value in count.items():
                            transitions[name][field] += value
                    masks[str(path)] = (accepted, proposed)
                    states[key] = str(path)
                for place in layer['placements']:
                    key = (layer['layer'], place['state'], place['frame'])
                    by_frame.setdefault(place['frame'], []).append((Path(states[key[:2]]), place['x'], place['y'], key))
        for frame in range(scene['frames']):
            require([(path, x, y) for path, x, y, _ in by_frame.get(frame, [])] == placements.get(frame, []),
                    'joint layer compositing order differs from current manifest')
        total_proposed = sum(row['proposed_pixels'] for row in outline.values())
        total_accepted = sum(row['accepted_pixels'] for row in outline.values())
        require(total_proposed == controls['outline']['proposed_pixels']
                and total_accepted == controls['outline']['accepted_pixels']
                and total_proposed-total_accepted == controls['outline']['rejected_pixels'], 'global proposal populations differ')
        for name, total in transitions.items():
            require(controls['check']['transitions'][name] == total, 'phase component transition totals differ')
        require(all(controls['check']['transitions'][name] == dict(components=0, pixels=0)
                    for name in ('pass_to_refuse', 'refuse_to_refuse')), 'not all proposed components passed frozen phase check')
        require(controls['check']['state_count'] == len(expected), 'phase-check state count differs')
        verify(bindings)
        plates = [read_plate(path) for path in (current_plate, observed_plate)]
        require(plates[0][0].shape == plates[1][0].shape, 'same plate atlas geometry required')
        width, height = scene['size']
        rows, worst = [], {}

        @lru_cache(maxsize=8)
        def drawings(path):
            original = picture(path, 4)
            accepted, proposed = masks[str(path)]
            return original, add_fringe(original, accepted), add_fringe(original, proposed)

        def frames():
            for frame, path in enumerate(originals):
                original = picture(path, 3).astype(np.float32)/257.
                require(original.shape == (height, width, 3), 'source dimensions differ')
                current, current_alpha = sample_plate(*plates[0], *scene['plate']['at'][frame], height, width)
                supported, supported_alpha = sample_plate(*plates[1], *scene['plate']['at'][frame], height, width)
                joint, joint_alpha = supported.copy(), supported_alpha.copy()
                for state_path, x, y, key in by_frame.get(frame, []):
                    raw, prior, all_proposed = drawings(state_path)
                    over_state(current, current_alpha, raw, x, y)
                    over_state(supported, supported_alpha, prior, x, y)
                    over_phase(joint, joint_alpha, phase_sample(all_proposed, *registry[key]), x, y)
                a = metrics(original, current, joint, current_alpha, joint_alpha)
                b = metrics(original, supported, joint, supported_alpha, joint_alpha)
                rows.append(dict(frame=frame, current_to_joint=a, supported_to_joint=b))
                rank = (b['new_bad_over30'], a['new_bad_over30'], b['new_bad_over10'],
                        a['new_bad_over10'], b['positive_error_increase_sum'])
                if not worst or rank > tuple(worst['rank']):
                    panel = comparison_frame([original, checkerboard(current, current_alpha),
                        checkerboard(supported, supported_alpha), checkerboard(joint, joint_alpha)], width,
                        exact_height=height, labels=('ORIGINAL', 'CURRENT INTEGER', 'PRIOR SUPPORTED INTEGER', 'JOINT EXPERIMENT'))
                    require(cv2.imwrite(str(outputs['source-phase-joint-worst.png']), panel), 'failed to save joint worst review')
                    worst.update(frame=frame, rank=list(rank), ranking='prior-supported regressions, then current regressions')
                print(json.dumps(dict(frame=frame, current_new30=a['new_bad_over30'],
                    supported_new30=b['new_bad_over30'], newly_observed=a['newly_observed_pixels'])), flush=True)
                yield comparison_frame([original, checkerboard(joint, joint_alpha)], width, exact_height=height,
                                       labels=('ORIGINAL', 'EXPERIMENTAL PLATE + FRINGE + PHASE'))

        movie = encode(outputs['source-phase-joint-comparison.mp4'], frames(), (height+32, 2*width, 3), len(originals))
        drawings.cache_clear()
        require(len(rows) == len(originals), 'incomplete joint review')
        verify(bindings)
        totals = {name: summarize([row[name] for row in rows]) for name in ('current_to_joint', 'supported_to_joint')}
        report = dict(status='complete_unpromoted_source_phase_joint_review', frames=rows, totals=totals,
            movie=movie, worst=worst, additions=dict(states=len(expected), prior_accepted_pixels=total_accepted,
                all_proposed_pixels=total_proposed, newly_admitted_pixels=total_proposed-total_accepted,
                transitions=transitions, prior_accepted_preserved=True),
            scope=dict(current_candidate_changed=False, state_files_changed=False, stored_rgb_changed=False,
                stored_alpha_changed=False, source_homes_changed=False, placement_files_changed=False,
                plate='authenticated source-observed diagnostic candidate',
                previous_control='same observed plate + prior accepted fringe, integer placements',
                joint='same observed plate + all frozen proposed fringe in RAM, independently selected phase',
                proposal_rule_unchanged=True, component_check='All proposed raw-source components pass at frozen integer '
                    'comparison coordinates after selected phase; this did not pre-certify shifted alpha or new edge pixels.',
                recomposition_used_for_selection=False, new_ownership_proved=False, physical_matte_recovered=False,
                source_bounds_certified=False, retimed=False, promoted=False, artifact_free_claim=False),
            input_bindings=bindings, output_bindings={str(path): digest(path) for name, path in outputs.items()
                                                     if name != 'source-phase-joint-report.json'})
        outputs['source-phase-joint-report.json'].write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(dict(additions=report['additions'], totals=totals)), flush=True)
        return report
    finally:
        cv2.setNumThreads(old_threads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, required=True)
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT/'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT/'diagnostics')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
