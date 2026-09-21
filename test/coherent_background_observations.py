"""Filter a private appearance candidate by robust agreement of real observations."""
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


def coherent_observations(samples_codes, eligible, origins, minimum=10):
    samples, eligible = np.asarray(samples_codes, np.float32), np.asarray(eligible, bool)
    origins = np.asarray(origins)
    if eligible.ndim != 2 or samples.shape != (*eligible.shape, 3) \
            or origins.shape != (len(samples),) or len(np.unique(origins)) != len(origins):
        raise ValueError('matching sample arrays and distinct original frame IDs required')
    if minimum < 1 or not np.isfinite(samples[eligible]).all():
        raise ValueError('positive minimum and finite eligible observations required')
    center = np.full((samples.shape[1], 3), np.nan, np.float32)
    mad = center.copy()
    supported = eligible.any(axis=0)
    if supported.any():
        stack = np.where(eligible[:, supported, None], samples[:, supported], np.nan)
        center[supported] = np.nanmedian(stack, axis=0)
        mad[supported] = np.nanmedian(np.abs(stack-center[None, supported]), axis=0)
    limits = np.maximum(reconstruct.MISFIT, 3*1.4826*mad)
    inliers = eligible & (np.abs(samples-center[None]) <= limits[None]).all(axis=2)
    counts = np.count_nonzero(inliers, axis=0).astype(np.int32)
    return dict(center=center, mad=mad, limits=limits, inliers=inliers,
                counts=counts, accepted=counts >= minimum)


def summary(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return dict(maximum=float(values.max()) if values.size else 0.,
                **{f'p{q}': float(np.percentile(values, q)) if values.size else 0. for q in (50, 90, 99)})


def run(appearance, output):
    appearance, output = Path(appearance).resolve(), Path(output).absolute()
    previous_path = appearance/'report.json'
    previous = json.loads(previous_path.read_bytes())
    layers, shot = Path(previous['baseline']), Path(previous['source'])
    if output.exists() or output.is_symlink() or any(output.resolve().is_relative_to(p) for p in (appearance, layers, shot)):
        raise ValueError('fresh output outside inputs required')
    evidence_path = appearance/'evidence.npz'
    if digest(evidence_path) != previous['output_bindings']['evidence.npz']:
        raise ValueError('appearance evidence changed')
    with np.load(evidence_path, allow_pickle=False) as evidence:
        targets, pool = evidence['target_frames'], evidence['accepted']
        eligible = evidence['target_clear'][:, pool]
        previous_counts = evidence['distinct_target_counts'][pool]
    if targets.tolist() != previous['targets'] or not np.array_equal(eligible.sum(axis=0), previous_counts):
        raise ValueError('appearance support counts or targets differ')
    scene = json.loads((layers/'layers.json').read_bytes())
    plate_path, geometry_path = layers/scene['plate']['file'], layers/'plate-evidence.npz'
    plate = cv2.imread(str(plate_path), -1)
    with np.load(geometry_path, allow_pickle=False) as evidence:
        spots, contested = evidence['spots'], evidence['contested']
    if plate is None or plate.dtype != np.uint16 or plate.shape != (*pool.shape, 4) \
            or np.any(pool & (~contested | (plate[..., 3] != 0))):
        raise ValueError('candidate pool must contain only missing contested baseline pixels')
    if int(pool.sum()) != previous['accepted_pixels'] or np.any(previous_counts < extract.REVEALS):
        raise ValueError('appearance acceptance differs from recorded minimum support')
    baseline = {str(p.relative_to(layers)): digest(p) for p in sorted(layers.rglob('*')) if p.is_file()}
    if baseline != previous['baseline_bindings']:
        raise ValueError('baseline extraction changed')
    paths = [shot/f'f{int(index):05d}.png' for index in targets]
    producers = [Path(reconstruct.__file__), Path(extract.__file__), Path(__file__).with_name('motion_background.py'),
                 Path(__file__).with_name('source_motion_evidence.py')]
    for path in [*paths, *producers]:
        if digest(path) != previous['input_bindings'][str(path.resolve())]:
            raise ValueError('original sample or sampling producer changed')
    bindings = {str(p.resolve()): digest(p) for p in [*paths, *producers, Path(__file__),
                previous_path, evidence_path, plate_path, geometry_path, layers/'layers.json']}
    samples = []
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        for index, path, valid in zip(targets, paths, eligible, strict=True):
            frame = cv2.imread(str(path), -1)
            if frame is None or frame.dtype != np.uint16 or frame.shape != (scene['size'][1], scene['size'][0], 3):
                raise ValueError('matching 16-bit original required')
            sample, whole = reconstruct.take(frame, *reconstruct.sample_map(spots[index], 0, pool.shape[1], 0, pool.shape[0]))
            if np.any(valid & ~whole[pool]):
                raise ValueError('eligible original lacks whole sample support')
            samples.append(sample[pool])
        samples = np.asarray(samples, np.float32)
        filtered = coherent_observations(samples/257., eligible, targets, extract.REVEALS)
        kept = filtered['accepted']
        _, _, before_spread = observed_median_sample(samples, eligible, targets)
        pixels, selected, after_spread = observed_median_sample(samples[:, kept], filtered['inliers'][:, kept], targets)
        accepted, chosen, candidate = np.zeros_like(pool), np.full(pool.shape, -1, np.int16), plate.copy()
        accepted[pool] = kept
        candidate[..., :3][accepted], candidate[..., 3][accepted], chosen[accepted] = pixels, 65535, selected
    finally:
        cv2.setNumThreads(old_threads)
    if any(digest(path) != checksum for path, checksum in bindings.items()) \
            or any(digest(layers/name) != checksum for name, checksum in baseline.items()):
        raise ValueError('source, evidence, producer, or baseline changed during filtering')
    output.mkdir(parents=True)
    shutil.copytree(layers, output/'layers')
    saved_plate = output/'layers'/scene['plate']['file']
    if not cv2.imwrite(str(saved_plate), candidate) or not np.array_equal(cv2.imread(str(saved_plate), -1), candidate):
        raise ValueError('16-bit candidate plate did not round trip')
    if any(digest(output/'layers'/name) != checksum for name, checksum in baseline.items() if name != scene['plate']['file']):
        raise ValueError('copied artwork or placement changed')
    np.savez_compressed(output/'evidence.npz', target_frames=targets, pool=pool, pool_yx=np.argwhere(pool),
        samples_codes=samples/257., original_eligible=eligible, original_counts=previous_counts,
        inliers=filtered['inliers'], distinct_inlier_counts=filtered['counts'], center_codes=filtered['center'],
        mad_codes=filtered['mad'], limits_codes=filtered['limits'], accepted=accepted, chosen_source_frame=chosen)
    report = dict(status='private_robust_observation_filtered_background_candidate',
        source=str(shot), baseline=str(layers), appearance_cache=str(appearance), targets=targets.tolist(),
        original_candidate_pixels=int(pool.sum()), accepted_pixels=int(accepted.sum()),
        rejected_candidate_pixels=int(pool.sum()-accepted.sum()), minimum_distinct_originals=extract.REVEALS,
        original_observations=int(eligible.sum()), inlier_observations=int(filtered['inliers'].sum()),
        remaining_transparent_pixels=int((candidate[..., 3] == 0).sum()),
        rule='Per pixel/channel median and MAD over eligible real originals; require every channel residual '
             '<=max(MISFIT,3*1.4826*MAD), then require at least REVEALS distinct inlier originals.',
        source_rule='One real inlier registered sample nearest its inlier channelwise median; never averaged RGB.',
        misfit_codes=reconstruct.MISFIT, mad_scale=1.4826, mad_multiplier=3,
        before_max_deviation_codes=before_spread, after_max_deviation_codes=after_spread,
        per_channel_mad_codes=summary(filtered['mad']), per_channel_limits_codes=summary(filtered['limits']),
        accepted_pixels_with_limit_above_30_codes=int((filtered['limits'][kept].max(axis=1) > 30).sum()),
        ambiguity_note='Wide or competing populations can inflate MAD. Passing this filter is not background ownership proof.',
        candidate_only=True, quality_claim=False, inpainting=False, model_rerun=False, optical_flow_rerun=False,
        artwork_and_manifest_unchanged=True, additions_subset_of_original_candidate=bool(not np.any(accepted & ~pool)),
        unaccepted_rgba_unchanged=bool(np.array_equal(candidate[~accepted], plate[~accepted])),
        packed_evidence_geometry='sample, eligibility, inlier, center, MAD and limit pixel axes follow pool_yx order',
        inherited_reports='Copied baseline diagnostics describe baseline, not this private candidate.',
        input_bindings=bindings, baseline_bindings=baseline,
        output_bindings={str(p.relative_to(output)): digest(p) for p in sorted(output.rglob('*')) if p.is_file()})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: report[key] for key in ('accepted_pixels', 'rejected_candidate_pixels',
        'before_max_deviation_codes', 'after_max_deviation_codes', 'accepted_pixels_with_limit_above_30_codes')}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--appearance', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.appearance, args.out)
