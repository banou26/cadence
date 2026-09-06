"""Experimental battle reference placement from raw feature correspondences.

The shot-specific track grouping and optional externally declared head-reference
windows are reported inputs, not automatic object identities. Nothing here
renders, modifies masks, estimates scale, or uses mask-centroid displacement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.placement import placement_track, source_registration, translation_witness
from probes.probe_object_anchors import native_features, matched_points


GROUPS = [
    ('left_main', [1, 10], [1, 4, 7, 10], 'left_head'),
    ('right', [2, 3], [1, 4, 7, 10], 'right_head'),
    ('central', [4, 5], [1, 5, 9, 10], None),
    ('left_edge', [6, 9], [1, 4, 7, 10], None),
    ('archer', [7], [1, 4, 7, 10], None),
    ('lower', [8], [1, 4, 7, 10], None),
]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_safe(value):
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def supported_runs(times, witnesses):
    runs, start = [], None
    for index in range(len(witnesses) + 1):
        valid = index < len(witnesses) and witnesses[index]['status'] == 'local_reference_supported'
        if valid and start is None:
            start = index
        if not valid and start is not None:
            runs.append(placement_track(times[start:index + 1], witnesses[start:index]))
            start = None
    return runs


def run(source, tracks, out, reference_regions=None):
    if out.exists():
        raise ValueError('use a new output directory')
    with np.load(tracks) as data:
        masks = data['object_masks']
        source_indices, object_ids = data['source_indices'], data['object_ids']
    lookup = {int(value): index for index, value in enumerate(source_indices)}
    slots = {int(value): index for index, value in enumerate(object_ids)}
    declared = json.loads(reference_regions.read_text()) if reference_regions else None
    frames, features, references, manifest = {}, {}, {}, []
    for source_index in sorted({time for _, _, times, _ in GROUPS for time in times}):
        path = source / f'f{source_index:05d}.png'
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16 or raw.ndim != 3 or raw.shape[2] != 3:
            raise ValueError('native RGB16 source PNGs required')
        image = raw.astype(np.float32) / 257
        frames[source_index] = image
        manifest.append(dict(source=source_index, path=str(path.resolve()), shape=list(raw.shape),
                             pixel_sha256=hashlib.sha256(raw.tobytes()).hexdigest(), file_sha256=digest(path)))
        group_masks = np.stack([masks[lookup[source_index], [slots[obj] for obj in members]].any(axis=0)
                                for _, members, _, _ in GROUPS])
        features[source_index] = native_features(image, group_masks)
        if declared and source_index in (1, 4, 7, 10):
            named, reference_masks = [], []
            for name, _, _, reference in GROUPS:
                if reference is None:
                    continue
                box = declared['manual_evaluation_regions'][reference][[1, 4, 7, 10].index(source_index)]
                x, y, w, h = box
                mask = np.zeros(raw.shape[:2], bool)
                mask[y:y + h, x:x + w] = True
                reference_masks.append(mask)
                named.append(name)
            extracted = native_features(image, np.stack(reference_masks))
            references[source_index] = dict(zip(named, extracted))
    out.mkdir(parents=True)
    groups, point_artifact = [], {}
    observed = np.full((12, len(GROUPS), 2), np.nan)
    observed_known, assumed = np.zeros((12, len(GROUPS)), bool), np.zeros((12, len(GROUPS)), bool)
    drawing_source = np.full((12, len(GROUPS)), -1, np.int32)
    registration = np.full((12, len(GROUPS), 3, 3), np.nan)
    for slot, (name, members, times, reference) in enumerate(GROUPS):
        witnesses, group_witnesses = [], []
        for first, second in zip(times[:-1], times[1:]):
            p, q = matched_points(features[first][slot], features[second][slot])
            whole = translation_witness(p, q)
            whole.update(first=first, second=second)
            group_witnesses.append(whole)
            point_artifact[f'{name}_{first}_{second}_group_source'] = p
            point_artifact[f'{name}_{first}_{second}_group_target'] = q
            if declared and reference is not None:
                p, q = matched_points(references[first][name], references[second][name])
                witness = translation_witness(p, q)
                witness['reference_convention'] = 'externally_declared_' + reference
            else:
                witness = dict(whole)
                witness['reference_convention'] = 'dominant_local_feature_cluster_in_merged_track'
            witness.update(first=first, second=second)
            witnesses.append(witness)
            point_artifact[f'{name}_{first}_{second}_reference_source'] = p
            point_artifact[f'{name}_{first}_{second}_reference_target'] = q
        strict = placement_track(times, witnesses)
        experimental = placement_track(times, witnesses, allow_continuity=True, allow_screen_reference=True)
        if name == 'central':
            # Source10 is a placement endpoint inside the drawing9 exposure,
            # not an extra artwork change.
            strict['exposure_times'] = strict['exposure_times'][:-1]
            experimental['exposure_times'] = experimental['exposure_times'][:-1]
        for index in range(times[0], times[-1] + 1):
            exposure, matrix = source_registration(experimental, index)
            observed[index, slot] = -matrix[:2, 2]
            registration[index, slot] = matrix
            drawing_source[index, slot] = int(experimental['exposure_times'][exposure])
            observed_known[index, slot] = bool(np.isfinite(strict['positions_xy'][exposure]).all())
            assumed[index, slot] = not observed_known[index, slot]
        row = dict(name=name, member_track_ids=members,
                   reference_convention=witnesses[0]['reference_convention'],
                   exposure_times=experimental['exposure_times'], motion_times=experimental['motion_times'],
                   positions_xy=experimental['positions_xy'],
                   interval_provenance=experimental['interval_provenance'],
                   evidence=witnesses, merged_group_evidence=group_witnesses,
                   strict_track=strict, independently_anchored_supported_runs=supported_runs(times, witnesses),
                   assumptions=['Local feature reference is a declared drawing registration convention, not recovered cel origin.',
                                'Within each declared exposure, the reference position is held in the original source.',
                                'Linear between-exposure placement is an experimental motion model.'],
                   contains_assumptions=experimental['contains_assumptions'], quality_accepted=False)
        if name == 'left_main':
            row['assumptions'].append('Combined overlapping rear figure and front caster use the rear head reference; independent caster placement is unresolved.')
        groups.append(row)
        print(json.dumps(json_safe(dict(name=name, positions=row['positions_xy'],
              provenance=row['interval_provenance'], evidence=witnesses)), allow_nan=False), flush=True)
    np.savez_compressed(out / 'placements.npz', source_indices=np.arange(12),
                        group_names=np.asarray([row['name'] for row in groups]),
                        observed_position_xy=observed, observed_position_known=observed_known,
                        registration_assumed=assumed, source_to_drawing=registration,
                        drawing_source_indices=drawing_source)
    np.savez_compressed(out / 'point-evidence.npz', **point_artifact)
    report = dict(scope='Assumption-enabled native placement experiment, not a recovered decomposition.',
                  quality_accepted=False, valid_interval_source_units=[1, 10],
                  coordinate_space='screen', source_time_units='native source index at24000/1001fps',
                  grouping='Declared overlapping-track unions, not automatically recovered object identities.',
                  mask_centroids_used=False, masks_modified=False, rgb_modified=False,
                  groups=groups, source_manifest=manifest, tracks=str(tracks.resolve()), tracks_sha256=digest(tracks),
                  reference_regions=str(reference_regions.resolve()) if reference_regions else None,
                  reference_regions_sha256=digest(reference_regions) if reference_regions else None,
                  artifact_sha256={name:digest(out / name) for name in ['placements.npz', 'point-evidence.npz']},
                  code_sha256={str(path.relative_to(ROOT)):digest(path) for path in
                               [Path(__file__), ROOT / 'cadence/placement.py', ROOT / 'probes/probe_object_anchors.py']})
    (out / 'report.json').write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('tracks', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--reference-regions', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    run(args.source, args.tracks, args.out, args.reference_regions)


if __name__ == '__main__':
    main()
