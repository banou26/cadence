"""Read-only audit of conditional source background evidence and ink refusals."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

import reconstruct
from compare_layers import comparison_frame, manifest, require, review_outputs
from layer_files import state_paths
from plate_alpha import checkerboard
from render_source_plate_context import authenticated_candidate
from result_paths import RESULT_ROOT, validate_result_directory
from source_clear_support import choose_stable_clear
from source_phase_audit import REVIEWED_BACKGROUND_BOXES, box_mask
from source_plate_context import anchored_clear, color_compatible_ink, coordinate_maps, place_union, strict_sample
from support_diagnostic import digest, picture, verify


# Sparse original-image witnesses are evaluation only, never candidate selection.
CONTROLS = [(88, 658, 673, 'wagon_canvas_fold', 'background'),
    (68, 896, 765, 'wagon_lower_fold', 'background'), (36, 1184, 672, 'architecture', 'background'),
    (63, 1741, 548, 'hood_background_spur', 'background'), (94, 568, 913, 'coat_edge', 'foreground'),
    (99, 275, 874, 'gray_object_edge', 'foreground'), (99, 561, 876, 'snow', 'background'),
    (99, 297, 683, 'awning', 'background'), (63, 1725, 600, 'hood_sleeve', 'foreground'),
    (25, 1698, 920, 'early_snow_right', 'background'), (25, 1533, 952, 'early_snow_left', 'background'),
    (72, 1580, 559, 'dark_cloak_contour', 'edge_ownership_not_asserted'),
    (56, 1864, 572, 'hood_gap', 'background')]


def bracketed_exterior_ink(regions, flat_clear, foreground):
    require(regions.ndim == 2 and regions.dtype == np.int32 and flat_clear.dtype == foreground.dtype == bool
            and regions.shape == flat_clear.shape == foreground.shape, 'matching source regions and boolean evidence required')
    distance = cv2.distanceTransform((~foreground).astype(np.uint8), cv2.DIST_L2, 5)
    horizontal, vertical = np.zeros_like(flat_clear), np.zeros_like(flat_clear)
    horizontal[:, 4:-4] = flat_clear[:, :-8] & flat_clear[:, 8:]
    vertical[4:-4] = flat_clear[:-8] & flat_clear[8:]
    return (regions == 0) & ~foreground & (distance >= 8.) & (horizontal | vertical), distance


def remote_exterior_flat(regions, envelope, foreground, distance):
    """Trial local support, not a declaration that a whole conflicted region is BG."""
    require(regions.dtype == np.int32 and envelope.dtype == foreground.dtype == bool
            and regions.shape == envelope.shape == foreground.shape == distance.shape,
            'matching source regions, envelope, foreground, and distance required')
    size = np.bincount(regions.ravel())
    outside = np.bincount(regions[~envelope], minlength=len(size))
    exterior = (outside >= 300) & (outside >= .25 * size)
    exterior[0] = False
    return exterior[regions] & ~foreground & (distance >= 8.)


def stable_atlas(samples, clear, frames, pool, shape):
    atlas = np.zeros((*shape, 3), np.uint16)
    known = np.zeros(shape, bool)
    selected = np.zeros(len(pool), bool)
    for start in range(0, len(pool), 2048):
        stop = min(start + 2048, len(pool))
        population = choose_stable_clear(samples[:, start:stop], clear[:, start:stop], frames)
        ids = np.flatnonzero(population['stable']) + start
        slots = population['chosen_slot'][ids-start]
        ys, xs = pool[ids].T
        atlas[ys, xs] = np.rint(samples[slots, ids] * 257.).astype(np.uint16)
        known[ys, xs], selected[ids] = True, True
    return atlas, known, selected


def sample_support(rgb, known, shape, origin):
    yy, xx = np.indices(shape, dtype=np.float32)
    colors, whole = strict_sample(rgb, xx + np.float32(origin[0]), yy + np.float32(origin[1]), known)
    return colors / 257., whole


def run(shot, layers=RESULT_ROOT / 'aligned', output=RESULT_ROOT / 'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    scene, _, _, placements, bindings = manifest(layers)
    candidate, receipt, bindings = authenticated_candidate(output, bindings)
    evidence_path = output / 'source-edge-context-plate-evidence.npz'
    support_path, support_report_path = output / 'source-clear-support.png', output / 'source-clear-support.json'
    support_report = json.loads(support_report_path.read_bytes())
    require(support_report['status'] == 'complete_conditional_source_clear_support', 'completed conditional source support required')
    verify(support_report['input_bindings'])
    verify(support_report['output_bindings'])
    require(all(support_report['input_bindings'].get(name) == checksum for name, checksum in bindings.items()),
            'clear support belongs to different source evidence')
    bindings.update(support_report['input_bindings'])
    source_receipt_path = layers / 'source-report.json'
    source_receipt = json.loads(source_receipt_path.read_bytes())
    for path in (evidence_path, support_path, support_report_path, source_receipt_path):
        bindings[str(path)] = digest(path)
    originals = [shot / f'f{index:05d}.png' for index in range(scene['frames'])]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == originals, 'complete original roster required')
    for path in originals:
        require(receipt['input_bindings'].get(str(path)) == digest(path), 'source differs from evidence producer')
    for name in ('source_background_support_audit.py', 'test_source_background_support_audit.py', 'source_clear_support.py',
                 'source_phase_audit.py', 'source_plate_context.py', 'reconstruct.py', 'compare_layers.py',
                 'plate_alpha.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    outputs = review_outputs(output, ('source-background-support-audit.json', 'source-background-support-audit.png'), bindings)
    verify(bindings)
    outputs['source-background-support-audit.json'].unlink(missing_ok=True)
    saved_support = picture(support_path, 4)
    shape = saved_support.shape[:2]
    spots = np.asarray(scene['plate']['at'])
    width, height = scene['size']
    with np.load(evidence_path, allow_pickle=False) as evidence:
        pool, frames, old_clear = evidence['pool_yx'], evidence['selected_frames'], evidence['clear']
        covered, old_accepted = evidence['covered'], evidence['accepted']
        count, span, spread = evidence['clear_count'], evidence['clear_span'], evidence['spread']
        contradictions = evidence['contradictory_covered_count']
    ready = (count >= 4) & (span >= 18) & (spread <= 12.)
    lookup = {int(y) * shape[1] + int(x): slot for slot, (y, x) in enumerate(pool)}
    controls = []
    for frame, x, y, name, ownership in CONTROLS:
        atlas = np.asarray([x, y]) + spots[frame]
        ax, ay = np.rint(atlas).astype(int)
        slot = lookup.get(int(ay) * shape[1] + int(ax))
        require(slot is not None, 'reviewed source point is not in foreground envelope')
        controls.append(dict(name=name, expected_ownership=ownership, frame=frame, source_xy=[x, y],
            atlas_xy=atlas.tolist(), nearest_atlas_xy=[int(ax), int(ay)], slot=slot,
            existing=dict(clear_count=int(count[slot]), clear_span=int(span[slot]),
                clear_range_codes=float(spread[slot]) if np.isfinite(spread[slot]) else None,
                covered_count=int(covered[:, slot].sum()), contradictory_covered_count=int(contradictions[slot]),
                accepted=bool(old_accepted[slot]), stable_clear=bool(ready[slot])), source_frames=[]))

    @lru_cache(maxsize=8)
    def state(path):
        return picture(path, 4)

    envelope = np.zeros(shape, bool)
    for index, rows in placements.items():
        for path, x, y in rows:
            place_union(envelope, state(path)[..., 3] > 0, x + spots[index, 0], y + spots[index, 1])
    envelope = cv2.dilate(envelope.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    require(np.array_equal(np.column_stack(np.nonzero(envelope)), pool), 'replayed scene envelope differs')
    alternate = old_clear.copy()
    local_alternate, combined_alternate = old_clear.copy(), old_clear.copy()
    frame_rows = []
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for slot, index in enumerate(frames):
            source = picture(originals[index], 3)
            foreground = np.zeros((height, width), bool)
            for path, x, y in placements.get(int(index), []):
                place_union(foreground, state(path)[..., 3] > 0, x, y)
            here = reconstruct.view_of(envelope.astype(np.float32), *spots[index], height, width) > 0
            _, regions, _ = reconstruct.flat_regions(source)
            flat = anchored_clear(regions, here, foreground)
            current = color_compatible_ink(source, regions, flat, foreground)
            extension, distance = bracketed_exterior_ink(regions, flat, foreground)
            remote = remote_exterior_flat(regions, here, foreground, distance)
            mx, my = coordinate_maps(pool[:, 1], pool[:, 0], spots[index])
            _, current_votes = strict_sample(source, mx, my, current)
            require(np.array_equal(current_votes.ravel()[:len(pool)], old_clear[slot]), 'source eligibility replay differs')
            _, extra_votes = strict_sample(source, mx, my, current | extension)
            alternate[slot] = extra_votes.ravel()[:len(pool)]
            _, local_votes = strict_sample(source, mx, my, current | remote)
            local_alternate[slot] = local_votes.ravel()[:len(pool)]
            _, combined_votes = strict_sample(source, mx, my, current | extension | remote)
            combined_alternate[slot] = combined_votes.ravel()[:len(pool)]
            sizes = np.bincount(regions.ravel())
            exterior = np.bincount(regions[~here], minlength=len(sizes))
            core = cv2.erode(foreground.astype(np.uint8), np.ones((5, 5), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
            conflicts = np.bincount(regions[core], minlength=len(sizes))
            for control in controls:
                x, y = np.asarray(control['nearest_atlas_xy']) - spots[index]
                nx, ny = int(round(x)), int(round(y))
                if not (0 <= nx < width and 0 <= ny < height):
                    continue
                label = int(regions[ny, nx])
                control['source_frames'].append(dict(frame=int(index), mapped_source_xy=[float(x), float(y)],
                    nearest_source_xy=[nx, ny], source_region=label, region_size=int(sizes[label]),
                    region_exterior_pixels=int(exterior[label]), region_foreground_core_hits=int(conflicts[label]),
                    point_foreground=bool(foreground[ny, nx]), foreground_distance=float(distance[ny, nx]),
                    flat_anchor=bool(flat[ny, nx]), current_clear_nearest=bool(current[ny, nx]),
                    bracketed_ink_nearest=bool(extension[ny, nx]),
                    remote_flat_nearest=bool(remote[ny, nx]),
                    strict_current_vote=bool(old_clear[slot, control['slot']]),
                    strict_bracketed_vote=bool(alternate[slot, control['slot']]),
                    strict_remote_flat_vote=bool(local_alternate[slot, control['slot']]),
                    strict_combined_vote=bool(combined_alternate[slot, control['slot']])))
            frame_rows.append(dict(frame=int(index), existing_clear_atlas_votes=int(old_clear[slot].sum()),
                additional_clear_atlas_votes=int((alternate[slot] & ~old_clear[slot]).sum()),
                new_source_ink_pixels=int((extension & ~current).sum()),
                additional_remote_flat_atlas_votes=int((local_alternate[slot] & ~old_clear[slot]).sum()),
                additional_combined_atlas_votes=int((combined_alternate[slot] & ~old_clear[slot]).sum()),
                conflicted_exterior_far_source_pixels=int((remote & ~current).sum())))
            if int(index) % 20 == 0:
                print(json.dumps(frame_rows[-1]), flush=True)
            del source, regions
        with np.load(evidence_path, allow_pickle=False) as evidence:
            samples = evidence['samples_codes']
        trials = {}
        for name, votes in [('bracketed_ink', alternate), ('remote_flat', local_alternate), ('combined', combined_alternate)]:
            rgb, known, selected = stable_atlas(samples, votes, frames, pool, shape)
            trials[name] = (rgb, known, selected, votes)
        del samples
        for control in controls:
            index = control['slot']
            control['trial_populations'] = {name: dict(clear_count=int(votes[:, index].sum()),
                additional_clear_votes=int((votes[:, index] & ~old_clear[:, index]).sum()), stable=bool(selected[index]))
                for name, (_, _, selected, votes) in trials.items()}
            actual = picture(originals[control['frame']], 3)
            x, y = control['source_xy']
            backgrounds = [('original_stable_clear', saved_support[..., :3], saved_support[..., 3] == 65535)]
            backgrounds += [(name + '_population', rgb, known) for name, (rgb, known, _, _) in trials.items()]
            for name, rgb, known in backgrounds:
                sample, whole = sample_support(rgb, known, (1, 1), control['atlas_xy'])
                control[name] = dict(full_sampling_support=bool(whole[0, 0]),
                    observed_background_BGR=sample[0, 0].tolist() if whole[0, 0] else None,
                    source_BGR=(actual[y, x].astype(np.float32) / 257.).tolist(),
                    max_source_background_difference_codes=float(np.abs(sample[0, 0] - actual[y, x] / 257.).max())
                        if whole[0, 0] else None)
            del actual
        reference = next(layer for layer in scene['layers'] if layer['layer'] == 1)
        drawing = state(state_paths(layers, reference)[39])
        provenance = next(row for row in source_receipt['state_rows'] if (row['layer'], row['state']) == (1, 39))
        native = picture(originals[provenance['home']], 3)
        ox, oy = provenance['crop_origin']
        require(np.array_equal(drawing[..., :3], native[oy:oy+drawing.shape[0], ox:ox+drawing.shape[1]]),
                'reviewed drawing RGB differs from original')
        del native
        origin = np.asarray(provenance['crop_origin']) + spots[provenance['home']]
        colors, knowns = [], []
        for rgb, known in [(saved_support[..., :3], saved_support[..., 3] == 65535)] \
                + [(rgb, known) for rgb, known, _, _ in trials.values()]:
            color, known = sample_support(rgb, known, drawing.shape[:2], origin)
            colors.append(color)
            knowns.append(known)
        foreground = drawing[..., 3] > 0
        source_rgb = drawing[..., :3].astype(np.float32) / 257.
        regions = [('all_current_foreground', foreground)]
        regions += [(name, box_mask(foreground.shape, [(name, box)]) & foreground)
                    for name, box in REVIEWED_BACKGROUND_BOXES[1, 39]]
        drawing_rows = []
        for name, selected in regions:
            scores = []
            for color, known in zip(colors, knowns):
                error = np.abs(color - source_rgb).max(axis=2)
                scores.append(dict(observed=int((selected & known).sum()), matching6=int((selected & known & (error <= 6)).sum()),
                    matching12=int((selected & known & (error <= 12)).sum()), differing30=int((selected & known & (error > 30)).sum())))
            drawing_rows.append(dict(region=name, pixels=int(selected.sum()), current_stable_support=scores[0],
                bracketed_support=scores[1], remote_flat_support=scores[2], combined_support=scores[3]))
        panel = comparison_frame([source_rgb, checkerboard(source_rgb * foreground[..., None], foreground.astype(np.float32)),
            checkerboard(colors[0] * knowns[0][..., None], knowns[0].astype(np.float32)),
            checkerboard(colors[3] * knowns[3][..., None], knowns[3].astype(np.float32))], drawing.shape[1], exact_height=drawing.shape[0],
            labels=('L1 S39 ORIGINAL', 'CURRENT ALPHA', 'STABLE CLEAR OBSERVATIONS', 'COMBINED AUDIT ONLY'))
    finally:
        cv2.setNumThreads(threads)
        state.cache_clear()
    verify(bindings)
    require(cv2.imwrite(str(outputs['source-background-support-audit.png']), panel), 'could not save background support audit')
    report = dict(status='complete_read_only_source_background_support_audit',
        existing_population=dict(atlas_sites=len(pool), accepted_replacement_sites=int(old_accepted.sum()),
            stable_clear_sites=int(ready.sum()), stable_but_no_covered_contradictions=int((ready & ~old_accepted).sum()),
            no_clear_observations=int((count == 0).sum()), insufficient_clear_count=int(((count > 0) & (count < 4)).sum()),
            insufficient_span=int(((count >= 4) & (span < 18)).sum()),
            competing_clear_colors=int(((count >= 4) & (span >= 18) & (spread > 12.)).sum())),
        hypothetical_populations={name: dict(stable_sites=int(selected.sum()), newly_stable=int((selected & ~ready).sum()),
            formerly_stable_now_competing=int((ready & ~selected).sum()), extra_observation_votes=int((votes & ~old_clear).sum()))
            for name, (_, _, selected, votes) in trials.items()},
        frames=frame_rows, controls=controls, layer1_state39=drawing_rows,
        scope=dict(evaluation_only=True, source_plate_rgb_used=False, masks_modified=False, plate_modified=False,
            hypothetical_support_exported=False, manual_regions_in_inference=False, camera_consistency_used_as_ownership=False,
            limitation='The trial retains current inferred masks and source-region anchors. Bracketed source ink is only '
                       'conditional evidence, not background ground truth. Manual point/box witnesses are evaluation only. '
                       'No matching foreground is removed and no new support artifact is exported. '
                       'A wholly missed static object sharing an exterior-connected flat region can remain ambiguous; '
                       'neither trial proves that inferred transparent pixels contain no foreground.'),
        trial_rule='Source ink at least8pixels from all inferred foreground, with existing exterior-anchored source flat '
                   'pixels on opposite horizontal or vertical sides4pixels away. Preserve strict full sampling support; '
                   'retest all eligible observations with unchanged4frame/18span/12code-range gates.',
        remote_flat_trial_rule='Retain minimum300 exterior source pixels and25percent exterior region share, '
                   'but waive only the global region-core-conflict veto at individual flat pixels at least8pixels '
                   'away from all inferred foreground. Never classify whole conflicted regions or foreground core pixels.',
        input_bindings=bindings, output_bindings={str(outputs['source-background-support-audit.png']):
                                                digest(outputs['source-background-support-audit.png'])})
    outputs['source-background-support-audit.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(existing=report['existing_population'], trial=report['hypothetical_populations'],
                         drawing=drawing_rows)), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1] / 'work/shots/market-pan')
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT / 'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT / 'diagnostics')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
