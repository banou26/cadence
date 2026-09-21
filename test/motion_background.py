"""Private motion-supported background proposals; flow never warps output artwork.

Stationary support from distinct donors can cross linework, while any reliable
differential-motion observation vetoes it. Large unanchored flat regions and
their adjacent ink protect held artwork provisionally, not semantically.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import extract
import reconstruct
import source_motion_evidence as motion


def held_guard(frame, here, minimum=300, outside_share=.25, raw_foreground=None):
    count, regions, lines = reconstruct.flat_regions(frame)
    sizes = np.bincount(regions.ravel(), minlength=count)
    outside = np.bincount(regions.ravel(), weights=(~here).ravel(), minlength=count)
    anchored = (outside >= minimum) & (outside >= outside_share*np.maximum(sizes, 1))
    protected = (sizes >= minimum) & ~anchored
    if raw_foreground is not None:
        drawing = np.bincount(regions.ravel(), weights=(raw_foreground & here & ~lines).ravel(), minlength=count) > 0
        protected |= (sizes >= minimum) & drawing
    protected[0] = False
    mask = protected[regions] & ~lines
    mask |= lines & extract.nearest_verdict(regions, protected, lines)
    return mask & here


def stationary_support(pairs, protected, here, minimum_donors=2, minimum_outside=300, outside_share=.25):
    donors = {}
    moving = np.zeros(here.shape, bool)
    for donor, stationary, differential in pairs:
        donors.setdefault(donor, np.zeros(here.shape, bool))[:] |= stationary
        moving |= differential
    counts = np.zeros(here.shape, np.int16)
    for vote in donors.values():
        counts += vote
    veto = cv2.dilate(moving.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    graph = (counts >= minimum_donors) & ~veto & ~protected
    count, regions = cv2.connectedComponents(graph.astype(np.uint8), connectivity=4)
    sizes = np.bincount(regions.ravel(), minlength=count)
    exterior = np.bincount(regions.ravel(), weights=(~here).ravel(), minlength=count)
    anchored = (exterior >= minimum_outside) & (exterior >= outside_share*np.maximum(sizes, 1))
    anchored[0] = False
    return anchored[regions] & here, counts, veto


def observed_median_sample(samples, eligible, frame_ids):
    """Pick one eligible observed RGB nearest the median, never the averaged median itself."""
    samples, eligible, frame_ids = np.asarray(samples, np.float32), np.asarray(eligible, bool), np.asarray(frame_ids)
    if samples.shape != (*eligible.shape, 3) or len(frame_ids) != len(samples) or not eligible.any(axis=0).all():
        raise ValueError('each proposed pixel needs at least one eligible real sample')
    if samples.shape[1] == 0:
        return np.empty((0, 3), np.uint16), np.empty(0, np.int16), dict(maximum=0., p50=0., p90=0., p99=0.)
    stack = np.where(eligible[..., None], samples, np.nan)
    middle = np.nanmedian(stack, axis=0)
    distances = np.where(eligible, np.abs(stack-middle).sum(axis=2), np.inf)
    choice = np.argmin(distances, axis=0)
    chosen = stack[choice, np.arange(samples.shape[1])]
    spread = np.nanmax(np.abs(stack-chosen[None]).max(axis=2)/257., axis=0)
    return chosen.astype(np.uint16), frame_ids[choice].astype(np.int16), dict(
        maximum=float(spread.max()), **{f'p{q}': float(np.percentile(spread, q)) for q in (50, 90, 99)})


def coherent_guard(protected, closing, margin):
    if closing < 1 or closing % 2 == 0 or margin < 0:
        raise ValueError('positive odd closing width and nonnegative boundary margin required')
    closed = cv2.morphologyEx(protected.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((closing, closing), np.uint8))
    filled = protected | reconstruct.fill_holes(closed.astype(bool))
    return cv2.dilate(filled.astype(np.uint8), np.ones((2*margin+1, 2*margin+1), np.uint8)).astype(bool)


def guarded_vote(original, counts, veto, protected, here, closing, margin):
    guard = coherent_guard(protected, closing, margin) if closing else protected
    graph = (counts >= 2) & ~veto & ~guard
    count, regions = cv2.connectedComponents(graph.astype(np.uint8), connectivity=4)
    sizes = np.bincount(regions.ravel(), minlength=count)
    outside = np.bincount(regions.ravel(), weights=(~here).ravel(), minlength=count)
    anchored = (outside >= extract.MIN_OUT) & (outside >= extract.OUT_SHARE*np.maximum(sizes, 1))
    anchored[0] = False
    return original & anchored[regions] & ~guard


def run(shot, layers, output, targets, offsets=(24, 48), minimum_targets=2):
    shot, layers, output = Path(shot).resolve(), Path(layers).resolve(), Path(output).absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(layers):
        raise ValueError('fresh output outside the baseline required')
    manifest_path, evidence_path = layers/'layers.json', layers/'plate-evidence.npz'
    manifest = json.loads(manifest_path.read_bytes())
    with np.load(evidence_path, allow_pickle=False) as evidence:
        spots, contested = evidence['spots'], evidence['contested']
    plate_path = layers/manifest['plate']['file']
    plate = cv2.imread(str(plate_path), cv2.IMREAD_UNCHANGED)
    if plate is None or plate.dtype != np.uint16 or plate.shape != (*contested.shape, 4):
        raise ValueError('16-bit BGRA baseline required')
    paths = sorted(shot.glob('f*.png'))
    targets, offsets = sorted(set(targets)), sorted(set(offsets))
    if len(paths) != manifest['frames'] or shot.name != manifest['shot'] or not targets \
            or any(i < 0 or i >= len(paths) for i in targets) or min(offsets, default=0) <= 0 or minimum_targets <= 0:
        raise ValueError('invalid source shot or target/donor selection')
    if spots.shape != (len(paths), 2) or not np.allclose(spots, manifest['plate']['at'], atol=.005001, rtol=0.):
        raise ValueError('camera evidence differs')
    donor_sets = {i: sorted({i+direction*lag for lag in offsets for direction in (-1, 1)
                             if 0 <= i+direction*lag < len(paths)}) for i in targets}
    selected = sorted(set(targets).union(*(set(v) for v in donor_sets.values())))
    bound = [manifest_path, evidence_path, plate_path, Path(__file__), Path(extract.__file__),
             Path(reconstruct.__file__), Path(motion.__file__), *[paths[i] for i in selected]]
    bindings = {str(p): motion.digest(p) for p in bound}
    frames = {i: cv2.imread(str(paths[i]), cv2.IMREAD_UNCHANGED) for i in selected}
    h, w = manifest['size'][1], manifest['size'][0]
    if any(f is None or f.dtype != np.uint16 or f.shape != (h, w, 3) for f in frames.values()):
        raise ValueError('matching 16-bit source frames required')
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    target_votes, guards, donor_counts, vetoes, pair_reports, samples = [], [], [], [], [], []
    try:
        for target in targets:
            raw = frames[target]
            here = reconstruct.view_of(contested.astype(np.float32)*255., *spots[target], h, w) > 127
            guard = held_guard(raw, here, extract.MIN_OUT, extract.OUT_SHARE)
            mx, my = reconstruct.sample_map(spots[target], 0, contested.shape[1], 0, contested.shape[0])
            protected = cv2.remap(guard.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT) > 0.
            source, whole = reconstruct.take(raw, mx, my)
            samples.append(source)
            pairs = []
            for donor in donor_sets[target]:
                at = spots[[target, donor]]
                x0, y0 = np.maximum(np.ceil(at.max(axis=0)).astype(int), 0)
                x1, y1 = np.minimum(np.floor(at.min(axis=0)+[w-1, h-1]).astype(int),
                                    [contested.shape[1], contested.shape[0]])
                if min(x1-x0, y1-y0) < 100:
                    pair_reports.append(dict(target=target, donor=donor, refused='insufficient common view'))
                    continue
                pair_samples = [reconstruct.take(frames[i], *reconstruct.sample_map(spots[i], x0, x1, y0, y1))
                                for i in (target, donor)]
                valid = pair_samples[0][1] & pair_samples[1][1]
                try:
                    result = motion.motion_evidence(pair_samples[0][0], pair_samples[1][0], valid,
                                                    ~contested[y0:y1, x0:x1])
                except ValueError as error:
                    pair_reports.append(dict(target=target, donor=donor, refused=str(error)))
                    continue
                stationary, moving = np.zeros(contested.shape, bool), np.zeros(contested.shape, bool)
                stationary[y0:y1, x0:x1] = result['stationary']
                moving[y0:y1, x0:x1] = result['moving']
                pairs.append((donor, stationary, moving))
                missing = plate[..., 3] == 0
                row = dict(target=target, donor=donor, bounds_xyxy=[int(v) for v in (x0, y0, x1, y1)],
                    camera_residual=result['camera_residual'].tolist(),
                    missing_stationary=int((missing & stationary).sum()), missing_moving=int((missing & moving).sum()))
                pair_reports.append(row)
                print(json.dumps(row), flush=True)
                del result, pair_samples
            clear, counts, veto = stationary_support(pairs, protected, contested,
                minimum_outside=extract.MIN_OUT, outside_share=extract.OUT_SHARE)
            clear &= whole
            target_votes.append(clear)
            guards.append(protected)
            donor_counts.append(counts)
            vetoes.append(veto)
            print(f'target {target}: {int((clear & (plate[..., 3] == 0)).sum())} missing pixels clear', flush=True)
        counts = np.count_nonzero(target_votes, axis=0).astype(np.int16)
        accepted = contested & (plate[..., 3] == 0) & (counts >= minimum_targets)
        candidate, chosen = plate.copy(), np.full(contested.shape, -1, np.int16)
        pixels, selected, spread = observed_median_sample([sample[accepted] for sample in samples],
            [clear[accepted] for clear in target_votes], targets)
        candidate[..., :3][accepted], candidate[..., 3][accepted], chosen[accepted] = pixels, 65535, selected
    finally:
        cv2.setNumThreads(old_threads)
    if any(motion.digest(path) != digest for path, digest in bindings.items()):
        raise ValueError('source or producer changed; no proposal published')
    output.mkdir(parents=True)
    for name, data in [('proposal-plate.png', candidate), ('proposal-mask.png', accepted.astype(np.uint8)*255)]:
        if not cv2.imwrite(str(output/name), data):
            raise ValueError('could not save diagnostic proposal')
    np.savez_compressed(output/'evidence.npz', target_frames=np.array(targets), target_clear=target_votes,
        protected=guards, donor_stationary_counts=donor_counts, moving_veto=vetoes,
        distinct_target_counts=counts, accepted=accepted, chosen_source_frame=chosen)
    report = dict(status='private_motion_background_proposal', targets=targets, donor_offsets=offsets,
        minimum_donors_per_target=2, minimum_distinct_targets=minimum_targets, pair_reports=pair_reports,
        proposed_missing_pixels=int(accepted.sum()), missing_pixels=int((plate[..., 3] == 0).sum()),
        missing_with_ten_distinct_targets=int(((plate[..., 3] == 0) & (counts >= 10)).sum()),
        held_guard='Provisional: non-ink regions of area>=300 lacking exterior anchors, plus adjacent ink. '
            'Small held details remain a known false-accept risk.',
        veto='Any reliable differential motion from any evaluated donor, dilated 3x3, vetoes that target pixel.',
        source_rule='Each proposal uses one original camera-registered sample; optical flow is evidence only.',
        source_selection='Eligible real sample nearest channelwise median, using build_plate L1 distance rule.',
        eligible_max_deviation_codes=spread,
        candidate_only=True, inpainting=False, optical_flow_warped_artwork=False, quality_claim=False,
        unsupported_pixels_left_transparent=True, unaccepted_rgba_unchanged=bool(np.array_equal(candidate[~accepted], plate[~accepted])),
        input_bindings=bindings, output_bindings={p.name: motion.digest(p) for p in output.iterdir() if p.is_file()})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(f"PROPOSED {report['proposed_missing_pixels']}/{report['missing_pixels']} missing pixels", flush=True)
    return report


def reselect(shot, layers, output, votes_directory, guard_closing=0, guard_margin=0, initial_cache=None):
    """Re-render frozen classification evidence without recalculating or changing its flow votes."""
    shot, layers, output, votes_directory = map(lambda p: Path(p).resolve(), (shot, layers, output, votes_directory))
    if output.exists() or output.is_relative_to(layers) or output.is_relative_to(votes_directory):
        raise ValueError('fresh separate selection output required')
    old_report = json.loads((votes_directory/'report.json').read_bytes())
    for path, digest in old_report['input_bindings'].items():
        if Path(path).resolve() != Path(__file__).resolve() and motion.digest(path) != digest:
            raise ValueError(f'classification input changed: {path}')
    manifest_path = layers/'layers.json'
    manifest = json.loads(manifest_path.read_bytes())
    plate_path, evidence_path = layers/manifest['plate']['file'], layers/'plate-evidence.npz'
    plate = cv2.imread(str(plate_path), -1)
    with np.load(evidence_path, allow_pickle=False) as evidence:
        spots, contested = evidence['spots'], evidence['contested']
    with np.load(votes_directory/'evidence.npz', allow_pickle=False) as evidence:
        targets, votes, accepted = evidence['target_frames'], evidence['target_clear'], evidence['accepted']
        counts, vetoes, guards = evidence['donor_stationary_counts'], evidence['moving_veto'], evidence['protected']
    sources = [shot/f'f{int(index):05d}.png' for index in targets]
    bound = [*sources, manifest_path, plate_path, evidence_path, Path(__file__),
             votes_directory/'report.json', votes_directory/'evidence.npz']
    if initial_cache:
        initial_cache = Path(initial_cache).resolve()
        cache_report = json.loads((initial_cache/'report.json').read_bytes())
        initial_path, initial_evidence = initial_cache/'initial-plate.png', initial_cache/'initial-evidence.npz'
        for path in (initial_path, initial_evidence):
            if motion.digest(path) != cache_report['output_bindings'][str(path)]:
                raise ValueError('initial plate cache changed')
        for path in [manifest_path, evidence_path, *sources, Path(extract.__file__), Path(reconstruct.__file__)]:
            if motion.digest(path) != cache_report['input_bindings'][str(path)]:
                raise ValueError('initial cache source or producer differs')
        initial = cv2.imread(str(initial_path), -1)
        with np.load(initial_evidence, allow_pickle=False) as evidence:
            trusted = evidence['trusted']
            if not np.array_equal(evidence['spots'], spots) or not np.array_equal(evidence['contested'], contested):
                raise ValueError('initial cache geometry differs')
        bound.extend([initial_path, initial_evidence, initial_cache/'report.json'])
    bindings = {str(path): motion.digest(path) for path in bound}
    packed, eligible = [], []
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        if guard_closing or initial_cache:
            refined = []
            for index, path, original, counts_at, veto, protected in zip(
                    targets, sources, votes, counts, vetoes, guards, strict=True):
                if initial_cache:
                    frame = cv2.imread(str(path), -1)
                    height, width = frame.shape[:2]
                    here = reconstruct.view_of(contested.astype(np.float32)*255., *spots[index], height, width) > 127
                    window = reconstruct.view_of(initial, *spots[index], height, width)
                    near = reconstruct.view_of(trusted.astype(np.float32)*255., *spots[index], height, width) > 127
                    _, _, raw = extract.split_frame(frame, window, here, near)
                    raw_guard = held_guard(frame, here, extract.MIN_OUT, extract.OUT_SHARE, raw)
                    mx, my = reconstruct.sample_map(spots[index], 0, plate.shape[1], 0, plate.shape[0])
                    protected = protected | (cv2.remap(raw_guard.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                                                      borderMode=cv2.BORDER_CONSTANT) > 0.)
                refined.append(guarded_vote(original, counts_at, veto, protected, contested, guard_closing, guard_margin))
            votes = np.array(refined)
            original_accepted = accepted.copy()
            accepted &= np.count_nonzero(votes, axis=0) >= old_report['minimum_distinct_targets']
            if (accepted & ~original_accepted).any():
                raise ValueError('guard refinement introduced a new proposal')
        for index, path, clear in zip(targets, sources, votes, strict=True):
            frame = cv2.imread(str(path), -1)
            sample, whole = reconstruct.take(frame, *reconstruct.sample_map(spots[index], 0, plate.shape[1], 0, plate.shape[0]))
            if (clear & accepted & ~whole).any():
                raise ValueError('frozen vote has no whole real sample')
            packed.append(sample[accepted])
            eligible.append(clear[accepted])
        pixels, selected, spread = observed_median_sample(packed, eligible, targets)
    finally:
        cv2.setNumThreads(old_threads)
    candidate, chosen = plate.copy(), np.full(plate.shape[:2], -1, np.int16)
    candidate[..., :3][accepted], candidate[..., 3][accepted], chosen[accepted] = pixels, 65535, selected
    if any(motion.digest(path) != digest for path, digest in bindings.items()):
        raise ValueError('selection input changed')
    output.mkdir(parents=True)
    if not cv2.imwrite(str(output/'proposal-plate.png'), candidate):
        raise ValueError('could not save selected-source plate')
    cv2.imwrite(str(output/'proposal-mask.png'), accepted.astype(np.uint8)*255)
    np.savez_compressed(output/'selection-evidence.npz', accepted=accepted, chosen_source_frame=chosen,
                       target_frames=targets, target_clear=votes)
    report = dict(old_report, selection_reuses_frozen_votes=str(votes_directory),
        proposed_missing_pixels=int(accepted.sum()),
        missing_with_ten_distinct_targets=int(((plate[..., 3] == 0) &
            (np.count_nonzero(votes, axis=0) >= 10)).sum()),
        source_selection='Eligible real sample nearest channelwise median, using build_plate L1 distance rule.',
        eligible_max_deviation_codes=spread, selection_input_bindings=bindings,
        coherent_guard_closing=guard_closing, coherent_guard_boundary_margin=guard_margin,
        large_raw_foreground_guard_cache=str(initial_cache) if initial_cache else None,
        guard_refinement_can_only_remove_proposals=True,
        output_bindings={p.name: motion.digest(p) for p in output.iterdir() if p.is_file()})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(proposed_pixels=int(accepted.sum()), eligible_max_deviation_codes=spread)), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shot', 'layers', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--targets', default='36,60,84,108')
    parser.add_argument('--offsets', default='24,48')
    parser.add_argument('--minimum-targets', type=int, default=2)
    parser.add_argument('--reuse-votes', type=Path)
    parser.add_argument('--guard-closing', type=int, default=0)
    parser.add_argument('--guard-margin', type=int, default=0)
    parser.add_argument('--initial-cache', type=Path)
    args = parser.parse_args()
    if args.reuse_votes:
        reselect(args.shot, args.layers, args.out, args.reuse_votes, args.guard_closing, args.guard_margin, args.initial_cache)
    else:
        run(args.shot, args.layers, args.out, [int(v) for v in args.targets.split(',')],
            [int(v) for v in args.offsets.split(',')], args.minimum_targets)
