"""Private source-appearance recovery with semantic foreground vetoes, without flow or ink barriers."""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

import extract
import reconstruct
from motion_background import observed_median_sample
from source_motion_evidence import digest


def appearance_support(matches, whole, semantic_veto, successful, contested,
                       minimum_outside=300, outside_share=.25):
    graph = matches & whole & ~semantic_veto & (~contested | successful)
    count, regions = cv2.connectedComponents(graph.astype(np.uint8), connectivity=4)
    sizes = np.bincount(regions.ravel(), minlength=count)
    exterior = np.bincount(regions.ravel(), weights=(~contested).ravel(), minlength=count)
    anchored = (exterior >= minimum_outside) & (exterior >= outside_share*np.maximum(sizes, 1))
    anchored[0] = False
    return anchored[regions] & contested


def run(shot, layers, semantic, initial_cache, output):
    shot, layers, semantic, initial_cache, output = map(lambda p: Path(p).resolve(),
        (shot, layers, semantic, initial_cache, output))
    if output.exists() or any(output.is_relative_to(p) for p in (layers, semantic, initial_cache)):
        raise ValueError('fresh output outside all inputs required')
    semantic_report_path, initial_report_path = semantic/'report.json', initial_cache/'report.json'
    semantic_report = json.loads(semantic_report_path.read_bytes())
    initial_report = json.loads(initial_report_path.read_bytes())
    manifest_path, baseline_evidence = layers/'layers.json', layers/'plate-evidence.npz'
    scene = json.loads(manifest_path.read_bytes())
    plate_path, initial_path = layers/scene['plate']['file'], initial_cache/'initial-plate.png'
    initial_evidence = initial_cache/'initial-evidence.npz'
    for path in (initial_path, initial_evidence):
        if digest(path) != initial_report['output_bindings'][str(path)]:
            raise ValueError('initial plate cache changed')
    for path in (manifest_path, plate_path, baseline_evidence, Path(extract.__file__), Path(reconstruct.__file__)):
        if digest(path) != initial_report['input_bindings'][str(path)]:
            raise ValueError('baseline or producer differs from initial cache')
    plate, initial = cv2.imread(str(plate_path), -1), cv2.imread(str(initial_path), -1)
    with np.load(baseline_evidence, allow_pickle=False) as evidence:
        contested, spots = evidence['contested'], evidence['spots']
    with np.load(initial_evidence, allow_pickle=False) as evidence:
        if not np.array_equal(evidence['contested'], contested) or not np.array_equal(evidence['spots'], spots):
            raise ValueError('initial geometry differs')
    if plate.dtype != np.uint16 or plate.shape != (*contested.shape, 4) \
            or initial.dtype != np.uint16 or initial.shape != (*contested.shape, 3):
        raise ValueError('matching16-bit initial and BGRA baseline plates required')
    targets = semantic_report['targets']
    paths = [shot/f'f{index:05d}.png' for index in targets]
    if len(targets) != len(set(targets)) or shot.name != scene['shot']:
        raise ValueError('distinct originals from matching shot required')
    for path in [manifest_path, baseline_evidence, plate_path, *paths]:
        if digest(path) != semantic_report['input_bindings'][str(path)]:
            raise ValueError('source or baseline differs from semantic cache')
    frames_paths = [semantic/'frames'/f'frame-{index:03d}.npz' for index in targets]
    for path in frames_paths:
        if digest(path) != semantic_report['output_bindings'][str(path.relative_to(semantic))]:
            raise ValueError('semantic frame evidence changed')
    baseline = {str(p.relative_to(layers)): digest(p) for p in sorted(layers.rglob('*')) if p.is_file()}
    bindings = {str(p): digest(p) for p in [*paths, *frames_paths, manifest_path, baseline_evidence,
        plate_path, initial_path, initial_evidence, semantic_report_path, initial_report_path, Path(__file__),
        Path(extract.__file__), Path(reconstruct.__file__), Path(__file__).with_name('motion_background.py'),
        Path(__file__).with_name('source_motion_evidence.py')]}
    pool = contested & (plate[..., 3] == 0)
    votes, samples, rows = [], [], []
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        initial_float = initial.astype(np.float32)
        tolerance = reconstruct.tolerance_of(initial)
        for index, path, semantic_path in zip(targets, paths, frames_paths, strict=True):
            frame = cv2.imread(str(path), -1)
            if frame is None or frame.dtype != np.uint16 or frame.shape != (scene['size'][1], scene['size'][0], 3):
                raise ValueError('matching16-bit original required')
            sample, whole = reconstruct.take(frame, *reconstruct.sample_map(spots[index], 0, plate.shape[1], 0, plate.shape[0]))
            matches = np.abs(sample-initial_float).max(axis=2)/257. <= tolerance
            with np.load(semantic_path, allow_pickle=False) as evidence:
                semantic_veto, successful = evidence['world_semantic_veto'], evidence['successful_world_components']
                if not np.array_equal(evidence['whole_source_support'], whole):
                    raise ValueError('source support differs from cached semantic registration')
            clear = appearance_support(matches, whole, semantic_veto, successful, contested, extract.MIN_OUT, extract.OUT_SHARE)
            votes.append(clear)
            samples.append(sample[pool])
            row = dict(frame=index, missing_matches=int((pool & whole & matches).sum()),
                missing_semantically_eligible=int((pool & whole & matches & ~semantic_veto & successful).sum()),
                missing_exterior_connected=int((pool & clear).sum()))
            rows.append(row)
            print(json.dumps(row), flush=True)
        counts = np.count_nonzero(votes, axis=0).astype(np.int16)
        accepted = pool & (counts >= extract.REVEALS)
        pixels, selected, spread = observed_median_sample([s[accepted[pool]] for s in samples],
            [vote[accepted] for vote in votes], targets)
        candidate, chosen = plate.copy(), np.full(contested.shape, -1, np.int16)
        candidate[..., :3][accepted], candidate[..., 3][accepted], chosen[accepted] = pixels, 65535, selected
    finally:
        cv2.setNumThreads(old_threads)
    if any(digest(path) != checksum for path, checksum in bindings.items()) \
            or any(digest(layers/name) != checksum for name, checksum in baseline.items()):
        raise ValueError('source, baseline, semantic evidence, or producer changed during recovery')
    output.mkdir(parents=True)
    shutil.copytree(layers, output/'layers')
    if not cv2.imwrite(str(output/'layers'/scene['plate']['file']), candidate):
        raise ValueError('could not save private plate')
    if any(digest(output/'layers'/name) != checksum for name, checksum in baseline.items() if name != scene['plate']['file']):
        raise ValueError('copied artwork or placement changed')
    if not np.array_equal(cv2.imread(str(output/'layers'/scene['plate']['file']), -1), candidate):
        raise ValueError('candidate16-bit PNG did not round trip')
    np.savez_compressed(output/'evidence.npz', target_frames=targets, target_clear=votes,
        distinct_target_counts=counts, accepted=accepted, chosen_source_frame=chosen)
    report = dict(status='private_semantic_guarded_appearance_background_candidate', source=str(shot), baseline=str(layers),
        semantic_cache=str(semantic), initial_cache=str(initial_cache), frames=rows, targets=targets,
        accepted_pixels=int(accepted.sum()), remaining_transparent_pixels=int((candidate[..., 3] == 0).sum()),
        minimum_distinct_originals=extract.REVEALS,
        rule='Real whole source samples must match authenticated initial plate within existing tolerance_of, '
            'avoid semantic foreground veto, remain inside successful semantic components when contested, '
            'and connect through matching samples to>=300exterior pixels with>=25%exterior share. '
            'Failed/unprocessed semantic components refuse recovery. No ink barrier or optical flow is used.',
        source_rule='One eligible real registered sample nearest the channelwise median; never averaged RGB.',
        initial_plate_is_not_truth=True, semantic_absence_is_background=False,
        eligible_max_deviation_codes=spread, optical_flow_used=False, inpainting=False,
        artwork_and_manifest_unchanged=True, unaccepted_rgba_unchanged=bool(np.array_equal(candidate[~accepted], plate[~accepted])),
        candidate_only=True, quality_claim=False, semantic_checkpoint_sha256=semantic_report['checkpoint_sha256'],
        inherited_reports='Copied baseline diagnostics describe baseline, not this private candidate.',
        input_bindings=bindings, baseline_bindings=baseline,
        output_bindings={str(p.relative_to(output)): digest(p) for p in sorted(output.rglob('*')) if p.is_file()})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(accepted_pixels=report['accepted_pixels'], eligible_max_deviation_codes=spread)), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shot', 'layers', 'semantic', 'initial-cache', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.shot, args.layers, args.semantic, args.initial_cache, args.out)
