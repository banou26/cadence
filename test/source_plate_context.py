"""Diagnostic observed plate replacements with source-only disocclusion witnesses.

The saved alpha is a hypothesis, not a clear-view oracle. A donor also needs an
exterior-connected source region, a narrow independent temporal population, and
contradicting foreground-covered observations. No accepted extraction is edited.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import warnings

import cv2
import numpy as np

import reconstruct
from compare_layers import comparison_frame, manifest, metrics, require, review_outputs
from plate_alpha import checkerboard, over_state, sample_plate
from result_paths import RESULT_ROOT, validate_result_directory
from support_diagnostic import digest, picture, verify


def place_union(destination, mask, x, y):
    """Conservative fractional support, without sampling across source borders."""
    require(destination.dtype == mask.dtype == bool and destination.ndim == mask.ndim == 2,
            'boolean destination and source masks required')
    height, width = mask.shape
    left, top = int(np.floor(x)), int(np.floor(y))
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(destination.shape[1], left + width + 1), min(destination.shape[0], top + height + 1)
    if x1 <= x0 or y1 <= y0:
        return
    matrix = np.array([[1, 0, x - x0], [0, 1, y - y0]], np.float64)
    # Float coverage preserves every contributing source sample at fractional origins.
    moved = cv2.warpAffine(mask.astype(np.float32), matrix, (x1 - x0, y1 - y0),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    destination[y0:y1, x0:x1] |= moved > 0


def anchored_clear(regions, envelope, foreground, *, minimum=300, outside_share=.25):
    require(regions.ndim == 2 and regions.dtype == np.int32 and regions.min() >= 0
            and envelope.shape == foreground.shape == regions.shape
            and envelope.dtype == foreground.dtype == bool, 'matching source labels and boolean masks required')
    require(type(minimum) is int and minimum > 0 and 0 < outside_share <= 1,
            'positive exterior witness count and share required')
    size = np.bincount(regions.ravel())
    outside = np.bincount(regions[~envelope], minlength=len(size))
    core = cv2.erode(foreground.astype(np.uint8), np.ones((5, 5), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    conflict = np.bincount(regions[core], minlength=len(size)) > 0
    eligible = (outside >= minimum) & (outside >= outside_share * size) & ~conflict
    eligible[0] = False
    return eligible[regions] & ~foreground


def color_compatible_ink(frame, regions, clear, foreground, *, radius=4., tolerance=6.):
    """An ink pixel may borrow evidence only from its nearest flat source pixel."""
    require(frame.dtype == np.uint16 and frame.shape == (*regions.shape, 3)
            and regions.dtype == np.int32 and clear.dtype == foreground.dtype == bool
            and clear.shape == foreground.shape == regions.shape and radius >= 0 and tolerance >= 0,
            'matching source16 RGB, region labels and clear/foreground masks required')
    lines = regions == 0
    if lines.all() or not lines.any() or not clear.any():
        return clear.copy()
    distance, nearest = cv2.distanceTransformWithLabels(lines.astype(np.uint8), cv2.DIST_L2, 5,
                                                       labelType=cv2.DIST_LABEL_PIXEL)
    flat = ~lines
    source_rgb = np.zeros((int(nearest.max()) + 1, 3), np.float32)
    source_clear = np.zeros(len(source_rgb), bool)
    source_rgb[nearest[flat]] = frame[flat].astype(np.float32) / 257.
    source_clear[nearest[flat]] = clear[flat]
    matches = np.abs(frame.astype(np.float32) / 257. - source_rgb[nearest]).max(axis=2) <= tolerance
    extension = lines & ~foreground & (distance <= radius) & source_clear[nearest] & matches
    return clear | extension


def observed_consensus(samples, clear, covered, frames, *, minimum=4, span=18,
                       spread_limit=12., contradiction_limit=12., minimum_occlusions=2):
    """Reject competing clear appearances instead of averaging or inflating MAD."""
    samples = np.asarray(samples)
    frames = np.asarray(frames)
    require(samples.ndim == 3 and samples.shape[-1] == 3 and np.isfinite(samples).all()
            and clear.shape == covered.shape == samples.shape[:2]
            and clear.dtype == covered.dtype == bool and not np.any(clear & covered),
            'finite frame/pixel/color samples and disjoint boolean evidence required')
    require(frames.shape == (len(samples),) and np.issubdtype(frames.dtype, np.integer)
            and (np.diff(frames) > 0).all(), 'distinct increasing source frame IDs required')
    require(type(minimum) is int and minimum > 0 and type(span) is int and span >= 0
            and spread_limit >= 0 and contradiction_limit > 0
            and type(minimum_occlusions) is int and minimum_occlusions > 0, 'invalid evidence thresholds')
    count = clear.sum(axis=0).astype(np.int16)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        center = np.nanmedian(np.where(clear[..., None], samples, np.nan), axis=0)
    low = np.min(np.where(clear[..., None], samples, np.inf), axis=0)
    high = np.max(np.where(clear[..., None], samples, -np.inf), axis=0)
    spread = (high - low).max(axis=1)
    first = np.min(np.where(clear, frames[:, None], np.iinfo(np.int32).max), axis=0)
    last = np.max(np.where(clear, frames[:, None], -1), axis=0)
    temporal_span = np.where(count > 0, last - first, 0)
    gap = np.abs(samples - center[None]).max(axis=2)
    contradiction = (covered & (gap > contradiction_limit)).sum(axis=0).astype(np.int16)
    accepted = (count >= minimum) & (temporal_span >= span) & (spread <= spread_limit) \
        & (contradiction >= minimum_occlusions)
    chosen = np.argmin(np.where(clear, gap, np.inf), axis=0).astype(np.int16)
    chosen[~accepted] = -1
    return dict(accepted=accepted, chosen_slot=chosen, clear_count=count,
                clear_span=temporal_span, spread=spread, contradictory_covered_count=contradiction)


def coordinate_maps(xs, ys, spot):
    count = len(xs)
    require(xs.shape == ys.shape and xs.ndim == 1 and count > 0, 'nonempty coordinate arrays required')
    padded = ((count + 511) // 512) * 512
    mx, my = np.full(padded, -10., np.float32), np.full(padded, -10., np.float32)
    mx[:count], my[:count] = xs - np.float32(spot[0]), ys - np.float32(spot[1])
    return mx.reshape(-1, 512), my.reshape(-1, 512)


def strict_sample(frame, mx, my, keep):
    """Every nonzero bilinear tap must be valid, including tiny corner weights."""
    require(frame.ndim in (2, 3) and keep.dtype == bool and keep.shape == frame.shape[:2]
            and mx.shape == my.shape and mx.dtype == my.dtype == np.float32,
            'source image, matching boolean support and float32 coordinate maps required')
    # The installed OpenCV5 float-map path mishandles aliased x/y arrays.
    if np.shares_memory(mx, my):
        my = my.copy()
    forbidden = cv2.remap((~keep).astype(np.float32), mx, my, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=1.)
    sample = cv2.remap(frame.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0.)
    return sample, forbidden == 0


def region_witness(regions, envelope, foreground, source_x, source_y):
    """Evaluation-only explanation of the source region at one reviewed point."""
    x, y = int(round(source_x)), int(round(source_y))
    if x < 0 or y < 0 or x >= regions.shape[1] or y >= regions.shape[0]:
        return dict(source_xy=[source_x, source_y], outside_source=True)
    label = int(regions[y, x])
    region = regions == label
    core = cv2.erode(foreground.astype(np.uint8), np.ones((5, 5), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    size, outside, conflict = int(region.sum()), int((region & ~envelope).sum()), int((region & core).sum())
    return dict(source_xy=[source_x, source_y], nearest_source_xy=[x, y], region=label,
        size=size, exterior_pixels=outside, exterior_fraction=outside / max(size, 1),
        foreground_core_conflicts=conflict, point_foreground=bool(foreground[y, x]),
        point_envelope=bool(envelope[y, x]), ink=label == 0)


def run(shot, layers=RESULT_ROOT / 'aligned', output=RESULT_ROOT / 'diagnostics', *, stride=6, extend_ink=False):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'separate existing diagnostic directory required')
    require(type(stride) is int and stride > 0, 'positive uniform source stride required')
    require(type(extend_ink) is bool, 'boolean ink-extension mode required')
    scene, plate_path, _, placements, bindings = manifest(layers)
    paths = sorted(shot.glob('f*.png'))
    require(scene['shot'] == shot.name and [p.name for p in paths]
            == [f'f{i:05d}.png' for i in range(scene['frames'])], 'source shot roster differs')
    selected = sorted(set(range(0, scene['frames'], stride)) | {scene['frames'] - 1})
    evaluation_frame = 99 if scene['frames'] > 99 else scene['frames'] - 1
    controls = [(561, 876, 'snow_background'), (275, 874, 'genuine_foreground_edge'),
                (297, 683, 'awning_background')] if evaluation_frame == 99 else []
    for index in sorted(set(selected) | {evaluation_frame}):
        bindings[str(paths[index])] = digest(paths[index])
    for name in ('source_plate_context.py', 'test_source_plate_context.py', 'reconstruct.py',
                 'compare_layers.py', 'plate_alpha.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    prefix = 'source-edge-context-plate' if extend_ink else 'source-context-plate'
    names = [prefix + suffix for suffix in ('.png', '-mask.png', '-evidence.npz', '-review.png', '-report.json')]
    outputs = review_outputs(output, names, bindings)
    plate = picture(plate_path, 4)
    spots = np.asarray(scene['plate']['at'], np.float64)
    width, height = scene['size']

    @lru_cache(maxsize=8)
    def state(path):
        return picture(path, 4)

    def foreground(index):
        result = np.zeros((height, width), bool)
        for path, x, y in placements.get(index, []):
            place_union(result, state(path)[..., 3] > 0, x, y)
        return result

    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        envelope = np.zeros(plate.shape[:2], bool)
        for index, rows in placements.items():
            for path, x, y in rows:
                place_union(envelope, state(path)[..., 3] > 0, x + spots[index, 0], y + spots[index, 1])
        envelope = cv2.dilate(envelope.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        ys, xs = np.nonzero(envelope)
        require(len(xs) > 0, 'no foreground envelope to examine')
        samples, clear, covered, votes, anchor_witnesses = [], [], [], [], []
        for index in selected:
            frame = picture(paths[index], 3)
            require(frame.shape == (height, width, 3), 'source dimensions differ')
            fg = foreground(index)
            here = reconstruct.view_of(envelope.astype(np.float32), *spots[index], height, width) > 0
            _, regions, _ = reconstruct.flat_regions(frame)
            eligible = anchored_clear(regions, here, fg)
            flat_eligible_count = int(eligible.sum())
            if extend_ink:
                eligible = color_compatible_ink(frame, regions, eligible, fg)
            mx, my = coordinate_maps(xs, ys, spots[index])
            sample, whole_clear = strict_sample(frame, mx, my, eligible)
            _, whole_covered = strict_sample(fg.astype(np.float32), mx, my, fg)
            samples.append(sample.reshape(-1, 3)[:len(xs)] / 257.)
            clear.append(whole_clear.ravel()[:len(xs)])
            covered.append(whole_covered.ravel()[:len(xs)])
            votes.append(dict(frame=index, clear_pixels=int(clear[-1].sum()), covered_pixels=int(covered[-1].sum()),
                              ink_extension_source_pixels=int(eligible.sum()) - flat_eligible_count))
            anchor_witnesses.append(dict(frame=index, witnesses=[dict(expected_ownership=ownership,
                **region_witness(regions, here, fg, round(x + spots[evaluation_frame, 0]) - spots[index, 0],
                                 round(y + spots[evaluation_frame, 1]) - spots[index, 1]))
                for x, y, ownership in controls]))
            print(json.dumps(votes[-1]), flush=True)
        samples, clear, covered = np.asarray(samples, np.float32), np.asarray(clear), np.asarray(covered)
        evidence = observed_consensus(samples, clear, covered, np.asarray(selected))
        accepted = evidence['accepted']
        pixels = samples[np.maximum(evidence['chosen_slot'], 0), np.arange(len(xs))]
        changed = accepted & ((np.abs(pixels - plate[ys, xs, :3].astype(np.float32) / 257.).max(axis=1) > 6.)
                              | (plate[ys, xs, 3] < 65535))
        candidate = plate.copy()
        candidate[ys[changed], xs[changed], :3] = np.clip(np.rint(pixels[changed] * 257.), 0, 65535).astype(np.uint16)
        candidate[ys[changed], xs[changed], 3] = 65535
        mask = np.zeros(envelope.shape, np.uint8)
        mask[ys[changed], xs[changed]] = 255
        original = picture(paths[evaluation_frame], 3).astype(np.float32) / 257.
        colors, alphas = [], []
        for image in (plate, candidate):
            alpha = image[..., 3].astype(np.float32) / 65535.
            color = image[..., :3].astype(np.float32) / 257. * alpha[..., None]
            color, alpha = sample_plate(color, alpha, *spots[evaluation_frame], height, width)
            for path, x, y in placements.get(evaluation_frame, []):
                over_state(color, alpha, state(path), x, y)
            colors.append(color)
            alphas.append(alpha)
        evaluation = metrics(original, *colors, *alphas)
        witnesses, panels = [], []
        # Historical reviewed points are evaluated after inference; they never select donors or masks.
        lookup = {int(y) * envelope.shape[1] + int(x): slot for slot, (y, x) in enumerate(zip(ys, xs))}
        for x, y, ownership in controls:
            px, py = int(round(x + spots[evaluation_frame, 0])), int(round(y + spots[evaluation_frame, 1]))
            slot = lookup.get(py * envelope.shape[1] + px)
            row = dict(source_xy=[x, y], nearest_plate_xy=[px, py], expected_ownership=ownership,
                       in_envelope=slot is not None,
                       before_error=float(np.abs(colors[0][y, x] - original[y, x]).max()),
                       after_error=float(np.abs(colors[1][y, x] - original[y, x]).max()))
            if slot is not None:
                row.update(accepted=bool(accepted[slot]), changed=bool(changed[slot]),
                    clear_frames=np.asarray(selected)[clear[:, slot]].tolist(),
                    covered_frames=np.asarray(selected)[covered[:, slot]].tolist(),
                    clear_count=int(evidence['clear_count'][slot]), clear_span=int(evidence['clear_span'][slot]),
                    spread=float(evidence['spread'][slot]) if np.isfinite(evidence['spread'][slot]) else None,
                    contradictory_covered_count=int(evidence['contradictory_covered_count'][slot]),
                    chosen_frame=int(selected[evidence['chosen_slot'][slot]]) if accepted[slot] else None,
                    source_samples_codes=samples[:, slot].tolist())
            witnesses.append(row)
            crop = np.s_[y - 72:y + 73, x - 72:x + 73]
            panels.append(comparison_frame([original[crop], checkerboard(colors[0], alphas[0])[crop],
                checkerboard(colors[1], alphas[1])[crop]], 145, exact_height=145,
                labels=(f'ORIGINAL {x},{y}', 'CURRENT PLATE', 'SOURCE CONTEXT')))
        review = np.concatenate(panels) if panels else comparison_frame(
            [original, checkerboard(colors[0], alphas[0]), checkerboard(colors[1], alphas[1])])
    finally:
        cv2.setNumThreads(threads)
    verify(bindings)
    for name, image in [(prefix + '.png', candidate), (prefix + '-mask.png', mask),
                        (prefix + '-review.png', review)]:
        require(cv2.imwrite(str(outputs[name]), image), 'failed to save plate context diagnostic')
        require(np.array_equal(cv2.imread(str(outputs[name]), -1), image), 'diagnostic PNG did not round trip')
    np.savez_compressed(outputs[prefix + '-evidence.npz'], pool_yx=np.column_stack((ys, xs)),
        selected_frames=np.asarray(selected), samples_codes=samples, clear=clear, covered=covered,
        changed=changed, **evidence)
    report = dict(status='unpromoted_source_observed_plate_context_hypothesis', shot=str(shot), layers=str(layers),
        selected_frames=selected, examined_pixels=len(xs), accepted_evidence_pixels=int(accepted.sum()),
        changed_pixels=int(changed.sum()), changed_opaque_pixels=int((changed & (plate[ys, xs, 3] == 65535)).sum()),
        changed_unknown_pixels=int((changed & (plate[ys, xs, 3] < 65535)).sum()),
        algorithm=dict(stride=stride, exterior_minimum=300, exterior_share=.25, core_erosion=5,
            envelope_dilation=9, minimum_clear_frames=4, minimum_clear_span=18, maximum_clear_range_codes=12.,
            minimum_covered_contradictions=2, contradiction_codes=12., replacement_difference_codes=6.,
            ink_allowed=extend_ink, ink_nearest_flat_radius=4., ink_source_color_difference_codes=6.),
        pool='Union of saved foreground support across all placements, expanded4pixels. No manual ROI.',
        source_rule='One bilinearly registered original sample nearest clear-sample median; no temporal RGB averaging, '
            'denoising or invented fill. Registration interpolates original pixels, not an exact source-pixel copy.',
        acceptance='Exterior-anchored source flat regions without foreground-core conflict, entire sampling support clear; '
            'at least4 distinct clear sources spanning18frames, range<=12codes, and2 covered source contradictions>12codes.',
        ink_rule='Optional extension only to ink whose nearest flat pixel within4pixels is already clear, '
            'whose original RGB differs by<=6codes, and whose current alpha is zero. Never step past a nearer '
            'nonclear flat region; no unconditional nearest-label propagation.',
        limitation='Inferred alpha, camera registration and region topology remain fallible. Disocclusion evidence is not '
            'semantic ground truth; same-motion foreground may still be ambiguous. No whole-clip acceptance claim.',
        candidate_only=True, accepted_extraction_modified=False, inpainting=False, learned_model=False,
        support_rule='Remap forbidden contributing taps including exterior with borderValue1; require exactly zero. '
            'The former >.999 valid-weight tolerance was not strict and is not used. Aliased float-coordinate '
            'maps are copied independently to avoid the installed OpenCV5 alias issue without changing interpolation.',
        frame_votes=votes, evaluation_frame=evaluation_frame, evaluation_metrics=evaluation, evaluation_witnesses=witnesses,
        evaluation_anchor_witnesses=anchor_witnesses,
        input_bindings=bindings, output_bindings={str(path): digest(path) for name, path in outputs.items()
            if name != prefix + '-report.json'}, runtime=dict(opencv=cv2.__version__, numpy=np.__version__))
    verify(bindings)
    outputs[prefix + '-report.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: report[key] for key in ('examined_pixels', 'accepted_evidence_pixels', 'changed_pixels',
        'changed_opaque_pixels', 'changed_unknown_pixels', 'evaluation_witnesses')}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, required=True)
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT / 'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT / 'diagnostics')
    parser.add_argument('--stride', type=int, default=6)
    parser.add_argument('--extend-ink', action='store_true')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out, stride=args.stride, extend_ink=args.extend_ink)
