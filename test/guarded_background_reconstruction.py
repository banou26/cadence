"""Reconstruct contested background from protected original observations, not initial RGB."""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

import extract
import reconstruct
from appearance_background_recovery import appearance_support
from coherent_background_observations import coherent_observations
from motion_background import observed_median_sample
from source_motion_evidence import digest


def protected_support(whole, veto, successful, contested, minimum_outside=300, outside_share=.25):
    # Crossing ink is allowed; entering any foreground veto or failed component is not.
    return appearance_support(np.ones_like(whole), whole, veto, successful, contested,
                              minimum_outside, outside_share)


def consistent_background(samples_codes, eligible, origins, minimum=10, maximum_limit=30.):
    result = coherent_observations(samples_codes, eligible, origins, minimum)
    if not np.isfinite(maximum_limit) or maximum_limit < reconstruct.MISFIT:
        raise ValueError('finite ambiguity ceiling at least MISFIT required')
    result['ambiguous'] = result['limits'].max(axis=1) > maximum_limit
    result['accepted'] &= ~result['ambiguous']
    return result


def run(shot, layers, semantic, output):
    shot, layers, semantic, output = [Path(p).resolve() for p in (shot, layers, semantic, output)]
    if output.exists() or any(output.is_relative_to(p) for p in (shot, layers, semantic)):
        raise ValueError('fresh output outside inputs required')
    semantic_path = semantic/'report.json'
    cache = json.loads(semantic_path.read_bytes())
    manifest_path, evidence_path = layers/'layers.json', layers/'plate-evidence.npz'
    scene = json.loads(manifest_path.read_bytes())
    plate_path = layers/scene['plate']['file']
    plate = cv2.imread(str(plate_path), -1)
    with np.load(evidence_path, allow_pickle=False) as data:
        spots, contested = data['spots'], data['contested']
    targets = cache['targets']
    paths = [shot/f'f{index:05d}.png' for index in targets]
    caches = [semantic/'frames'/f'frame-{index:03d}.npz' for index in targets]
    if shot.name != scene['shot'] or len(targets) != len(set(targets)):
        raise ValueError('distinct originals from the manifest shot required')
    if plate is None or plate.dtype != np.uint16 or plate.shape != (*contested.shape, 4):
        raise ValueError('16-bit BGRA baseline required')
    for path in [manifest_path, evidence_path, plate_path, *paths]:
        if digest(path) != cache['input_bindings'][str(path)]:
            raise ValueError('original or baseline differs from semantic evidence')
    for path in caches:
        if digest(path) != cache['output_bindings'][str(path.relative_to(semantic))]:
            raise ValueError('semantic frame evidence changed')
    baseline = {str(p.relative_to(layers)): digest(p) for p in sorted(layers.rglob('*')) if p.is_file()}
    producers = [Path(__file__), Path(extract.__file__), Path(reconstruct.__file__),
                 Path(__file__).with_name('appearance_background_recovery.py'),
                 Path(__file__).with_name('coherent_background_observations.py'),
                 Path(__file__).with_name('motion_background.py'),
                 Path(__file__).with_name('source_motion_evidence.py')]
    bindings = {str(p): digest(p) for p in [*paths, *caches, manifest_path, evidence_path,
                                         plate_path, semantic_path, *producers]}
    values, eligibility, rows = [], [], []
    previous_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        for index, path, cache_path in zip(targets, paths, caches, strict=True):
            frame = cv2.imread(str(path), -1)
            if frame is None or frame.dtype != np.uint16 or frame.shape != (scene['size'][1], scene['size'][0], 3):
                raise ValueError('matching 16-bit original required')
            sample, whole = reconstruct.take(frame, *reconstruct.sample_map(
                spots[index], 0, plate.shape[1], 0, plate.shape[0]))
            with np.load(cache_path, allow_pickle=False) as data:
                if not np.array_equal(whole, data['whole_source_support']):
                    raise ValueError('registered visibility differs from semantic evidence')
                eligible = protected_support(whole, data['world_semantic_veto'],
                    data['successful_world_components'], contested, extract.MIN_OUT, extract.OUT_SHARE)
            values.append(sample[contested])
            eligibility.append(eligible[contested])
            row = dict(frame=index, eligible_contested_pixels=int(eligible.sum()))
            rows.append(row)
            print(json.dumps(row), flush=True)
        values, eligibility = np.asarray(values), np.asarray(eligibility)
        filtered = consistent_background(values/257., eligibility, targets, extract.REVEALS)
        kept = filtered['accepted']
        pixels, chosen, spread = observed_median_sample(values[:, kept], filtered['inliers'][:, kept], targets)
        candidate, accepted = plate.copy(), np.zeros_like(contested)
        accepted[contested] = kept
        candidate[..., :3][accepted], candidate[..., 3][accepted] = pixels, 65535
        selected = np.full(contested.shape, -1, np.int16)
        selected[accepted] = chosen
    finally:
        cv2.setNumThreads(previous_threads)
    if any(digest(p) != expected for p, expected in bindings.items()) or any(
            digest(layers/name) != expected for name, expected in baseline.items()):
        raise ValueError('inputs or producer changed during reconstruction')
    output.mkdir(parents=True)
    shutil.copytree(layers, output/'layers')
    saved = output/'layers'/scene['plate']['file']
    if not cv2.imwrite(str(saved), candidate) or not np.array_equal(cv2.imread(str(saved), -1), candidate):
        raise ValueError('candidate PNG did not round trip')
    if any(digest(output/'layers'/name) != expected for name, expected in baseline.items()
           if name != scene['plate']['file']):
        raise ValueError('copied artwork or metadata changed')
    np.savez_compressed(output/'evidence.npz', target_frames=targets, pool=contested,
        pool_yx=np.argwhere(contested), samples_codes=values/257., original_eligible=eligibility,
        inliers=filtered['inliers'], distinct_inlier_counts=filtered['counts'],
        mad_codes=filtered['mad'], limits_codes=filtered['limits'], ambiguous=filtered['ambiguous'],
        accepted=accepted, chosen_source_frame=selected)
    changed = np.any(candidate != plate, axis=2)
    report = dict(status='private_semantically_guarded_background_reconstruction', source=str(shot),
        baseline=str(layers), semantic_cache=str(semantic), targets=targets, frames=rows,
        accepted_pixels=int(accepted.sum()), restored_transparent_pixels=int((accepted & (plate[..., 3] == 0)).sum()),
        changed_opaque_pixels=int((changed & (plate[..., 3] != 0)).sum()),
        remaining_transparent_pixels=int((candidate[..., 3] == 0).sum()),
        ambiguous_refused_pixels=int(filtered['ambiguous'].sum()), minimum_distinct_originals=extract.REVEALS,
        maximum_mad_limit_codes=30., eligible_max_deviation_codes=spread,
        rule='Whole registered original observations outside filled semantic foreground vetoes; '
             'failed/unprocessed contested components refuse. Eligible samples must connect to exterior '
             'background support. Per-channel median/MAD filters samples; >=10 distinct inliers required, '
             'and broad MAD limits above30codes refuse rather than certify competing appearances.',
        source_rule='One actual eligible inlier source sample nearest the channelwise median; no RGB averaging.',
        initial_plate_color_used=False, optical_flow_used=False, inpainting=False,
        semantic_absence_is_background=False, candidate_only=True, quality_claim=False,
        ownership_caveat='Repeated semantic false negatives can still retain foreground. Source consistency '
                         'is necessary but does not establish background ownership.',
        unaccepted_rgba_unchanged=bool(np.array_equal(candidate[~accepted], plate[~accepted])),
        artwork_and_manifest_unchanged=True,
        inherited_reports='Copied baseline support evidence and previews are not candidate metadata.',
        input_bindings=bindings, baseline_bindings=baseline,
        output_bindings={str(p.relative_to(output)): digest(p) for p in sorted(output.rglob('*')) if p.is_file()})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: report[key] for key in ('accepted_pixels', 'restored_transparent_pixels',
          'changed_opaque_pixels', 'remaining_transparent_pixels')}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shot', 'layers', 'semantic', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.shot, args.layers, args.semantic, args.out)
