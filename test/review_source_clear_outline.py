"""Unpromoted expanded-clear-view fringe review with plate and phase frozen."""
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
from review_source_outline import add_fringe, expand_mask
from review_source_phase import phase_registry, summarize
from review_source_phase_joint import merge_bindings, unique_rows
from source_phase_render import over_phase, phase_sample
from support_diagnostic import digest, picture, verify


def checked_masks(state, prior, proposed, accepted, frozen_prior, row, phases):
    """Require exact old pixels and whole new components with all-held evidence."""
    require(state.dtype == np.uint16 and state.ndim == 3 and state.shape[2] == 4
            and np.isin(state[..., 3], (0, 65535)).all(), 'binary alpha source16 drawing required')
    require(all(mask.dtype == bool and mask.shape == state.shape[:2]
                for mask in (prior, proposed, accepted, frozen_prior)), 'matching boolean fringe masks required')
    require(np.array_equal(prior, frozen_prior), 'prior fringe must exactly reproduce frozen joint pixels')
    require(not (prior & ~accepted).any() and not (accepted & ~proposed).any()
            and not (proposed & (state[..., 3] != 0)).any(),
            'fringes must preserve prior and stay outside current alpha')
    populations = dict(prior_pixels=int(prior.sum()), proposed_pixels=int(proposed.sum()),
        accepted_pixels=int(accepted.sum()), new_proposed_pixels=int((proposed & ~prior).sum()),
        new_accepted_pixels=int((accepted & ~prior).sum()), new_rejected_pixels=int((proposed & ~accepted).sum()))
    require(all(row[name] == value for name, value in populations.items()), 'fringe populations differ')
    count, labels, stats, _ = cv2.connectedComponentsWithStats((proposed & ~prior).astype(np.uint8), connectivity=8)
    components = unique_rows(row['components'], ('component',), {(index,) for index in range(1, count)}, 'new component')
    for (index,), component in components.items():
        require(type(component['phase_accepted']) is bool
                and component['pixels'] == int(stats[index, cv2.CC_STAT_AREA]), 'component size or verdict differs')
        witnesses = unique_rows(component['held_frames'], ('frame',), {(frame,) for frame in phases}, 'component held-frame')
        totals = dict(phase_source_over30_occurrences=0, phase_missing_tap_occurrences=0,
                      target_offscreen_occurrences=0)
        max_error = 0.
        for (frame,), witness in witnesses.items():
            require(np.array_equal(witness['sampling_phase'], phases[frame]), 'held-frame phase differs')
            for total, field in (('phase_source_over30_occurrences', 'phase_over30'),
                                 ('phase_missing_tap_occurrences', 'missing_source_taps'),
                                 ('target_offscreen_occurrences', 'target_offscreen')):
                require(type(witness[field]) is int and 0 <= witness[field] <= component['pixels'],
                        'nonnegative bounded held-frame counts required')
                totals[total] += witness[field]
            error = witness['phase_max_source_error']
            require(np.isfinite(error) and 0 <= error <= 255, 'finite bounded source error required')
            require(bool(witness['phase_over30']) == (error > 30), 'held-frame threshold evidence differs')
            max_error = max(max_error, error)
        require(all(component[name] == value for name, value in totals.items())
                and component['phase_max_source_error'] == max_error, 'component evidence aggregates differ')
        verdict = not any(totals.values()) and max_error <= 30
        require(component['phase_accepted'] == verdict
                and np.all(accepted[labels == index] == verdict), 'whole new component verdict differs')
    return populations


def visible_nonwhole(sample, x, y, frame_shape):
    """Count placed positive-alpha samples with taps outside the source rectangle.

    This is a layer-sample occurrence count, before occlusion by later layers;
    it is not scene opacity or a count of unique final-image pixels.
    """
    height, width = frame_shape
    x, y = x + sample.offset[0], y + sample.offset[1]
    sh, sw = sample.alpha.shape
    x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + sw), min(height, y + sh)
    if x1 <= x0 or y1 <= y0:
        return 0
    crop = np.s_[y0-y:y1-y, x0-x:x1-x]
    return int(np.count_nonzero((sample.alpha[crop] > 0) & ~sample.source_whole[crop]))


def run(shot, layers=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'existing separate diagnostics directory required')
    scene, _, _, placements, current_bindings = manifest(layers)
    observed_plate, _, bindings = authenticated_candidate(output, current_bindings)
    paths = {name: output/file for name, file in (
        ('clear', 'source-clear-outline.json'), ('masks', 'source-clear-outline.npz'),
        ('joint', 'source-phase-joint-report.json'), ('phase', 'source-phase-fit.json'),
        ('outline', 'source-supported-outline.json'), ('prior_masks', 'source-supported-outline.npz'),
        ('support', 'source-clear-support.json'), ('support_atlas', 'source-clear-support.png'))}
    reports = {name: json.loads(paths[name].read_bytes()) for name in ('clear', 'joint', 'phase', 'outline', 'support')}
    for name, status in (
        ('clear', 'complete_unpromoted_source_clear_outline_control'),
        ('joint', 'complete_unpromoted_source_phase_joint_review'),
        ('phase', 'complete_source_phase_fit_control'),
        ('outline', 'complete_unpromoted_source_supported_outline_control'),
        ('support', 'complete_conditional_source_clear_support')):
        report = reports[name]
        require(report['status'] == status, f'completed {name} control required')
        require(all(report['input_bindings'].get(path) == value for path, value in current_bindings.items()),
                f'{name} control belongs to different current layers')
        verify(report['input_bindings'])
        verify(report['output_bindings'])
        merge_bindings(bindings, report['input_bindings'])
    for name in ('joint', 'phase', 'outline', 'prior_masks', 'support', 'support_atlas'):
        require(reports['clear']['input_bindings'].get(str(paths[name])) == digest(paths[name]),
                'expanded clear fringe belongs to different frozen controls')
    require(reports['clear']['output_bindings'].get(str(paths['masks'])) == digest(paths['masks']),
            'clear fringe mask archive differs')
    require(reports['outline']['output_bindings'].get(str(paths['prior_masks'])) == digest(paths['prior_masks']),
            'prior fringe mask archive differs')
    require(reports['support']['output_bindings'].get(str(paths['support_atlas'])) == digest(paths['support_atlas']),
            'clear source support atlas differs')
    require(reports['clear']['input_bindings'].get(str(observed_plate)) == digest(observed_plate)
            and reports['joint']['input_bindings'].get(str(observed_plate)) == digest(observed_plate),
            'previous and new observed render plates differ')
    for path in paths.values():
        bindings[str(path)] = digest(path)
    source_path = layers/'source-report.json'
    source = json.loads(source_path.read_bytes())
    require(source['status'] == 'complete_unpromoted_source_silhouette_hypothesis'
            and reports['clear']['input_bindings'].get(str(source_path)) == digest(source_path),
            'authenticated original source-state provenance required')
    bindings[str(source_path)] = digest(source_path)
    registry = phase_registry(scene, reports['phase'], source['state_rows'])
    expected = {(layer['layer'], index) for layer in scene['layers'] for index in range(layer['states'])}
    provenance = unique_rows(source['state_rows'], ('layer', 'state'), expected, 'source-state')
    clear = unique_rows(reports['clear']['states'], ('layer', 'state'), expected, 'clear fringe state')
    outline = unique_rows(reports['outline']['states'], ('layer', 'state'), expected, 'prior fringe state')
    originals = [shot/f'f{frame:05d}.png' for frame in range(scene['frames'])]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == originals, 'complete original source roster required')
    for path in originals:
        require(reports['clear']['input_bindings'].get(str(path)) == digest(path), 'original differs from frozen control')
        bindings[str(path)] = digest(path)
    for name in ('review_source_clear_outline.py', 'test_review_source_clear_outline.py', 'review_source_phase_joint.py',
                 'review_source_phase.py', 'review_source_outline.py', 'source_phase_render.py', 'compare_layers.py',
                 'plate_alpha.py', 'render_source_plate_context.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        merge_bindings(bindings, {str(path): digest(path)})
    files = review_outputs(output, ('source-clear-outline-comparison.mp4', 'source-clear-outline-review.json',
                                    'source-clear-outline-worst.png'), bindings)
    masks, by_frame = {}, {}
    counts = {name: 0 for name in ('prior_pixels', 'proposed_pixels', 'accepted_pixels', 'new_proposed_pixels',
                                  'new_accepted_pixels', 'new_rejected_pixels')}
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with np.load(paths['masks'], allow_pickle=False) as archive, np.load(paths['prior_masks'], allow_pickle=False) as prior_archive:
            for rows, names, content in ((clear, ('prior', 'proposed', 'accepted'), archive),
                                         (outline, ('proposed', 'accepted'), prior_archive)):
                roster = [row['masks'][name] for row in rows.values() for name in names]
                require(len(set(roster)) == len(roster) and set(roster) == set(content.files), 'exact unique mask archive roster required')
            for layer in scene['layers']:
                state_files = state_paths(layers, layer)
                for index, path in enumerate(state_files):
                    key = layer['layer'], index
                    row, proof, previous = clear[key], provenance[key], outline[key]
                    drawing = picture(path, 4)
                    require(row['shape'] == previous['shape'] == list(drawing.shape[:2])
                            and row['home'] == previous['home'] == proof['home']
                            and row['origin'] == previous['origin'] == proof['crop_origin'], 'source shape/home/origin differs')
                    x, y = proof['crop_origin']
                    h, w = drawing.shape[:2]
                    home = picture(originals[proof['home']], 3)
                    require(x >= 0 and y >= 0 and x+w <= home.shape[1] and y+h <= home.shape[0]
                            and np.array_equal(drawing[..., :3], home[y:y+h, x:x+w]), 'saved RGB differs from original source crop')
                    del home
                    members = [place for place in layer['placements'] if place['state'] == index]
                    require(members and any(place['frame'] == proof['home'] and [place['x'], place['y']] == [x, y]
                                            for place in members), 'source-home placement is absent or changed')
                    prior, proposed, accepted = [expand_mask(archive[row['masks'][name]], row['shape'])
                                                 for name in ('prior', 'proposed', 'accepted')]
                    frozen_prior = expand_mask(prior_archive[previous['masks']['proposed']], previous['shape'])
                    phases = {place['frame']: registry[*key, place['frame']] for place in members}
                    for name, value in checked_masks(drawing, prior, proposed, accepted, frozen_prior, row, phases).items():
                        counts[name] += value
                    masks[str(path)] = prior, accepted
                for place in layer['placements']:
                    key = layer['layer'], place['state'], place['frame']
                    by_frame.setdefault(place['frame'], []).append((state_files[place['state']], place['x'], place['y'], key))
        require(counts == reports['clear']['totals'], 'global clear-fringe populations differ')
        require(counts['prior_pixels'] == reports['joint']['additions']['all_proposed_pixels'], 'prior joint pixel total differs')
        for frame in range(scene['frames']):
            require([(path, x, y) for path, x, y, _ in by_frame.get(frame, [])] == placements.get(frame, []),
                    'compositing order differs from manifest')
        verify(bindings)
        files['source-clear-outline-review.json'].unlink(missing_ok=True)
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
                before, before_alpha = sample_plate(*plate, *scene['plate']['at'][frame], height, width)
                after, after_alpha = before.copy(), before_alpha.copy()
                bounds = dict(previous_joint_visible_nonwhole=0, new_visible_nonwhole=0)
                for state_path, x, y, key in by_frame.get(frame, []):
                    old_state, new_state = drawings(state_path)
                    old_sample, new_sample = [phase_sample(state, *registry[key]) for state in (old_state, new_state)]
                    bounds['previous_joint_visible_nonwhole'] += visible_nonwhole(old_sample, x, y, (height, width))
                    bounds['new_visible_nonwhole'] += visible_nonwhole(new_sample, x, y, (height, width))
                    over_phase(before, before_alpha, old_sample, x, y)
                    over_phase(after, after_alpha, new_sample, x, y)
                measured = metrics(original, before, after, before_alpha, after_alpha)
                rows.append(dict(frame=frame, metrics=measured, source_boundary=bounds))
                rank = (measured['new_bad_over30'], measured['new_bad_over10'], measured['positive_error_increase_sum'])
                if not worst or rank > tuple(worst['rank']):
                    panel = comparison_frame([original, checkerboard(before, before_alpha), checkerboard(after, after_alpha)],
                        width, exact_height=height, labels=('ORIGINAL', 'PREVIOUS JOINT CONTROL', 'EXPANDED CLEAR FRINGE'))
                    require(cv2.imwrite(str(files['source-clear-outline-worst.png']), panel), 'failed to save worst clear-fringe review')
                    worst.update(frame=frame, rank=list(rank), ranking='new >30, new >10, then positive error increase')
                print(json.dumps(dict(frame=frame, new30=measured['new_bad_over30'],
                    healed30=measured['healed_over30'], source_boundary=bounds)), flush=True)
                yield comparison_frame([original, checkerboard(after, after_alpha)], width, exact_height=height,
                                       labels=('ORIGINAL', 'EXPERIMENTAL EXPANDED CLEAR FRINGE'))

        movie = encode(files['source-clear-outline-comparison.mp4'], frames(), (height+32, 2*width, 3), len(originals))
        drawings.cache_clear()
        require(len(rows) == len(originals), 'incomplete clear-fringe review')
        verify(bindings)
        report = dict(status='complete_unpromoted_source_clear_outline_review', frames=rows,
            totals=summarize([row['metrics'] for row in rows]), movie=movie, worst=worst, additions=counts,
            source_boundary={name: sum(row['source_boundary'][name] for row in rows)
                             for name in ('previous_joint_visible_nonwhole', 'new_visible_nonwhole')},
            scope=dict(current_candidate_changed=False, state_files_changed=False, source_rgb_changed=False,
                source_homes_changed=False, placement_files_changed=False, plate_changed=False, selected_phase_changed=False,
                previous='observed plate + current alpha and frozen prior joint fringes + selected phase',
                new='same plate and phase + current alpha and accepted expanded-clear fringes',
                prior_joint_fringe_preserved=True, new_masks_in_memory_only=True, source_boundary_counts='onscreen positive-alpha '
                    'layer-sample occurrences with incomplete source-rectangle taps, before later-layer occlusion',
                retimed=False, promoted=False, physical_matte_recovered=False, new_ownership_proved=False,
                recomposition_used_for_selection=False, artifact_free_claim=False),
            input_bindings=bindings, output_bindings={str(path): digest(path) for name, path in files.items()
                                                    if name != 'source-clear-outline-review.json'})
        files['source-clear-outline-review.json'].write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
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
