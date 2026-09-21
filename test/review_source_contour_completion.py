"""Full source-clock ridge-contour review; frozen plate, colors, and motion."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import comparison_frame, encode, manifest, metrics, require, review_outputs
from layer_files import state_paths
from plate_alpha import checkerboard, read_plate, sample_plate
from render_source_plate_context import authenticated_candidate
from result_paths import RESULT_ROOT, validate_result_directory
from review_source_clear_outline import checked_masks, visible_nonwhole
from review_source_outline import add_fringe, expand_mask
from review_source_phase import phase_registry, summarize
from review_source_phase_joint import merge_bindings, unique_rows
from source_phase_render import over_phase, phase_sample
from support_diagnostic import digest, picture, verify


def check_control_pair(before, after):
    require(before['status'] == 'complete_unpromoted_source_clear_outline_control',
            'completed latest clear-fringe control required')
    require(after['status'] == 'complete_unpromoted_source_contour_completion'
            and after['scope']['method'] == 'ridge', 'completed ridge contour producer required')
    require(after['scope']['prior_fringe_preserved'] is True
            and after['scope']['current_changed'] is False
            and after['scope']['source_rgb_changed'] is False
            and after['scope']['plate_changed'] is False
            and after['scope']['phase_refit'] is False, 'fringe-only unpromoted control required')
    require(after['totals']['prior_pixels'] == before['totals']['accepted_pixels'],
            'contour prior must be latest accepted clear fringe, not earlier proposals')


def run(shot, layers=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'existing separate diagnostics directory required')
    scene, _, _, placements, current_bindings = manifest(layers)
    observed_plate, _, bindings = authenticated_candidate(output, current_bindings)
    paths = {name: output/file for name, file in (
        ('before', 'source-clear-outline.json'), ('before_masks', 'source-clear-outline.npz'),
        ('after', 'source-contour-completion.json'), ('after_masks', 'source-contour-completion.npz'),
        ('phase', 'source-phase-fit.json'), ('previous_review', 'source-clear-outline-review.json'))}
    controls = {name: json.loads(paths[name].read_bytes()) for name in ('before', 'after', 'phase', 'previous_review')}
    check_control_pair(controls['before'], controls['after'])
    require(controls['phase']['status'] == 'complete_source_phase_fit_control'
            and controls['previous_review']['status'] == 'complete_unpromoted_source_clear_outline_review',
            'completed phase and latest clear review required')
    for report in controls.values():
        require(all(report['input_bindings'].get(name) == value for name, value in current_bindings.items()),
                'control belongs to different current layers')
        verify(report['input_bindings'])
        verify(report['output_bindings'])
        merge_bindings(bindings, report['input_bindings'])
    for name in ('before', 'before_masks', 'phase'):
        require(controls['after']['input_bindings'].get(str(paths[name])) == digest(paths[name]),
                'contour producer belongs to different prior or phase controls')
    for name in ('before', 'before_masks'):
        require(controls['previous_review']['input_bindings'].get(str(paths[name])) == digest(paths[name]),
                'prior review is not the latest clear-fringe control')
    for name in ('before', 'after'):
        require(controls[name]['output_bindings'].get(str(paths[name+'_masks'])) == digest(paths[name+'_masks']),
                'mask archive differs from completed producer')
        require(controls[name]['input_bindings'].get(str(observed_plate)) == digest(observed_plate),
                'observed render plate differs between controls')
    for path in paths.values():
        bindings[str(path)] = digest(path)
    source_path = layers/'source-report.json'
    source = json.loads(source_path.read_bytes())
    require(source['status'] == 'complete_unpromoted_source_silhouette_hypothesis'
            and controls['after']['input_bindings'].get(str(source_path)) == digest(source_path),
            'authenticated original source provenance required')
    bindings[str(source_path)] = digest(source_path)
    registry = phase_registry(scene, controls['phase'], source['state_rows'])
    expected = {(layer['layer'], index) for layer in scene['layers'] for index in range(layer['states'])}
    provenance = unique_rows(source['state_rows'], ('layer', 'state'), expected, 'source-state')
    before = unique_rows(controls['before']['states'], ('layer', 'state'), expected, 'clear-fringe state')
    after = unique_rows(controls['after']['states'], ('layer', 'state'), expected, 'ridge-contour state')
    originals = [shot/f'f{frame:05d}.png' for frame in range(scene['frames'])]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == originals, 'complete original source roster required')
    for path in originals:
        checksum = digest(path)
        require(controls['after']['input_bindings'].get(str(path)) == checksum, 'original differs from frozen source control')
        bindings[str(path)] = checksum
    for name in ('review_source_contour_completion.py', 'test_review_source_contour_completion.py',
                 'review_source_clear_outline.py', 'review_source_phase_joint.py', 'review_source_phase.py',
                 'review_source_outline.py', 'source_phase_render.py', 'compare_layers.py', 'plate_alpha.py',
                 'render_source_plate_context.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        merge_bindings(bindings, {str(path): digest(path)})
    files = review_outputs(output, ('source-contour-comparison.mp4', 'source-contour-review.json',
                                    'source-contour-worst.png'), bindings)
    masks, by_frame = {}, {}
    counts = {name: 0 for name in ('prior_pixels', 'proposed_pixels', 'accepted_pixels', 'new_proposed_pixels',
                                  'new_accepted_pixels', 'new_rejected_pixels')}
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with np.load(paths['before_masks'], allow_pickle=False) as old_archive, np.load(paths['after_masks'], allow_pickle=False) as archive:
            for rows, content in ((before, old_archive), (after, archive)):
                roster = [row['masks'][name] for row in rows.values() for name in ('prior', 'proposed', 'accepted')]
                require(len(set(roster)) == len(roster) and set(roster) == set(content.files), 'exact unique mask archive roster required')
            for layer in scene['layers']:
                state_files = state_paths(layers, layer)
                for index, path in enumerate(state_files):
                    key = layer['layer'], index
                    row, proof, previous = after[key], provenance[key], before[key]
                    drawing = picture(path, 4)
                    require(row['shape'] == previous['shape'] == list(drawing.shape[:2])
                            and row['home'] == previous['home'] == proof['home']
                            and row['origin'] == previous['origin'] == proof['crop_origin'], 'source shape/home/origin differs')
                    x, y = proof['crop_origin']
                    h, w = drawing.shape[:2]
                    home = picture(originals[proof['home']], 3)
                    require(x >= 0 and y >= 0 and x+w <= home.shape[1] and y+h <= home.shape[0]
                            and np.array_equal(drawing[..., :3], home[y:y+h, x:x+w]), 'saved RGB differs from original crop')
                    del home
                    members = [place for place in layer['placements'] if place['state'] == index]
                    require(members and any(place['frame'] == proof['home'] and [place['x'], place['y']] == [x, y]
                                            for place in members), 'source-home placement absent or changed')
                    prior, proposed, accepted = [expand_mask(archive[row['masks'][name]], row['shape'])
                                                 for name in ('prior', 'proposed', 'accepted')]
                    frozen_prior = expand_mask(old_archive[previous['masks']['accepted']], previous['shape'])
                    phases = {place['frame']: registry[*key, place['frame']] for place in members}
                    for name, value in checked_masks(drawing, prior, proposed, accepted, frozen_prior, row, phases).items():
                        counts[name] += value
                    masks[str(path)] = prior, accepted
                for place in layer['placements']:
                    key = layer['layer'], place['state'], place['frame']
                    by_frame.setdefault(place['frame'], []).append((state_files[place['state']], place['x'], place['y'], key))
        require(counts == controls['after']['totals'], 'global contour populations differ')
        for frame in range(scene['frames']):
            require([(path, x, y) for path, x, y, _ in by_frame.get(frame, [])] == placements.get(frame, []),
                    'compositing order differs from frozen manifest')
        pose_count = sum(len(rows) for rows in by_frame.values())
        require(pose_count == len(registry), 'complete selected-pose roster required')
        verify(bindings)
        files['source-contour-review.json'].unlink(missing_ok=True)
        plate = read_plate(observed_plate)
        width, height = scene['size']
        rows, worst = [], {}

        @lru_cache(maxsize=8)
        def drawings(path):
            original = picture(path, 4)
            return tuple(add_fringe(original, mask) for mask in masks[str(path)])

        def frames():
            for frame, path in enumerate(originals):
                original = picture(path, 3).astype(np.float32)/np.float32(257)
                require(original.shape == (height, width, 3), 'source dimensions differ')
                old_color, old_alpha = sample_plate(*plate, *scene['plate']['at'][frame], height, width)
                new_color, new_alpha = old_color.copy(), old_alpha.copy()
                bounds = dict(previous_clear_visible_nonwhole=0, new_visible_nonwhole=0)
                for state_path, x, y, key in by_frame.get(frame, []):
                    prior_drawing, revised_drawing = drawings(state_path)
                    old_sample, new_sample = [phase_sample(state, *registry[key]) for state in (prior_drawing, revised_drawing)]
                    bounds['previous_clear_visible_nonwhole'] += visible_nonwhole(old_sample, x, y, (height, width))
                    bounds['new_visible_nonwhole'] += visible_nonwhole(new_sample, x, y, (height, width))
                    over_phase(old_color, old_alpha, old_sample, x, y)
                    over_phase(new_color, new_alpha, new_sample, x, y)
                measured = metrics(original, old_color, new_color, old_alpha, new_alpha)
                rows.append(dict(frame=frame, metrics=measured, source_boundary=bounds))
                rank = (measured['new_bad_over30'], measured['new_bad_over10'], measured['positive_error_increase_sum'])
                if not worst or rank > tuple(worst['rank']):
                    panel = comparison_frame([original, checkerboard(old_color, old_alpha), checkerboard(new_color, new_alpha)],
                        width, exact_height=height, labels=('ORIGINAL', 'PREVIOUS CLEAR FRINGE', 'EXPERIMENTAL RIDGE CONTOUR'))
                    require(cv2.imwrite(str(files['source-contour-worst.png']), panel), 'failed to save contour worst review')
                    worst.update(frame=frame, rank=list(rank), ranking='new >30, new >10, then positive error increase')
                print(json.dumps(dict(frame=frame, new30=measured['new_bad_over30'], healed30=measured['healed_over30'],
                                      source_boundary=bounds)), flush=True)
                yield comparison_frame([original, checkerboard(new_color, new_alpha)], width, exact_height=height,
                                       labels=('ORIGINAL', 'EXPERIMENTAL RIDGE CONTOUR'))

        movie = encode(files['source-contour-comparison.mp4'], frames(), (height+32, 2*width, 3), len(originals))
        drawings.cache_clear()
        require(len(rows) == len(originals), 'incomplete contour review')
        verify(bindings)
        report = dict(status='complete_unpromoted_source_contour_review', method='ridge', frames=rows,
            totals=summarize([row['metrics'] for row in rows]), movie=movie, worst=worst, additions=counts,
            roster=dict(states=len(expected), placements=pose_count, frames=len(originals)),
            source_boundary={name: sum(row['source_boundary'][name] for row in rows)
                             for name in ('previous_clear_visible_nonwhole', 'new_visible_nonwhole')},
            scope=dict(current_candidate_changed=False, state_files_changed=False, source_rgb_changed=False,
                source_homes_changed=False, placement_files_changed=False, plate_changed=False, selected_phase_changed=False,
                previous='observed plate + current alpha and latest accepted clear fringe + selected phase',
                new='same plate and phase + current alpha and accepted ridge-completed contour',
                prior_accepted_fringe_preserved=True, new_masks_in_memory_only=True,
                source_boundary_counts='onscreen positive-alpha layer-sample occurrences with incomplete source-rectangle '
                    'taps, before later-layer occlusion',
                retimed=False, promoted=False, physical_matte_recovered=False, new_ownership_proved=False,
                recomposition_used_for_selection=False, artifact_free_claim=False),
            input_bindings=bindings, output_bindings={str(path): digest(path) for name, path in files.items()
                                                    if name != 'source-contour-review.json'})
        files['source-contour-review.json'].write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        return report
    finally:
        cv2.setNumThreads(threads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1]/'work/shots/market-pan')
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT/'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT/'diagnostics')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
