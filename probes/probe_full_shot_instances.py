"""Build an assumption-labeled, renderable full-shot per-instance motion model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.full_shot_placement import complete_reference_track
from cadence.placement import placement_at, translation_witness
from probes.probe_object_anchors import matched_points, native_features
from probes.probe_occluded_placement import patch_correspondences


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def photometry(first, second, first_mask, second_mask, shift):
    """Whole visible interior photometry, not a claim about hidden drawing art."""
    matrix = np.column_stack((np.eye(2), shift)).astype(np.float32)
    shape = first.shape[1::-1]
    transported = cv2.warpAffine(first_mask.astype(np.float32), matrix, shape,
                                flags=cv2.INTER_LINEAR)
    overlap = (transported == 1) & second_mask
    support = cv2.erode(overlap.astype(np.uint8), np.ones((13,13), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    count = int(support.sum())
    row = dict(pixels=count, status='insufficient_visible_interior')
    if count < 256:
        return row
    warped = cv2.warpAffine(first, matrix, shape, flags=cv2.INTER_LINEAR)
    a, b = [cv2.GaussianBlur(image, (9,9), 1.2) for image in (warped, second)]
    difference = np.abs(a-b).max(axis=2)[support]
    coverage = int(overlap.sum()) / max(1, min(int(first_mask.sum()), int(second_mask.sum())))
    median, p90 = float(np.median(difference)), float(np.percentile(difference,90))
    held = median <= 1.5 and p90 <= 3 and coverage >= .65
    row.update(status='observed_translated_local_hold' if held else 'changed_or_mixed_visible_raster',
               median=median, p90=p90, overlap_fraction=coverage,
               fraction_under3=float(np.mean(difference<=3)))
    return row


def safe(value):
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {key:safe(item) for key,item in value.items()}
    if isinstance(value, (list,tuple)):
        return [safe(item) for item in value]
    return value


def fixed_initial(count, old_report, old_artifact, name):
    """Preserve only the three previously tested local reference conventions."""
    old_name = {'left_rear_bear':'left_main','right_bear':'right',
                'central_human':'central'}.get(name)
    if old_name is None:
        return {}
    group = next(row for row in old_report['groups'] if row['name']==old_name)
    old_slot = list(old_artifact['group_names']).index(old_name)
    observed, desired = np.full((count,2),np.nan), np.full((count,2),np.nan)
    known = np.zeros(count,bool)
    anchor_times = set(int(value) for value in group['exposure_times']) | {10}
    for index in range(1,min(11,count)):
        desired[index] = placement_at(group,index)
        if index in anchor_times:
            observed[index] = old_artifact['observed_position_xy'][index,old_slot]
            known[index] = old_artifact['observed_position_known'][index,old_slot]
    return dict(fixed_observed=observed, fixed_desired=desired, fixed_known=known)


def run(source, masks, camera_report, prior, out, patch_fallback):
    if out.exists():
        raise ValueError('new output directory required')
    camera = json.loads(camera_report.read_text())
    cameras = np.asarray(camera['camera']['matrices'],float)
    paths = sorted(source.glob('f*.png'))
    if cameras.shape != (len(paths),3,3):
        raise ValueError('camera count differs from native shot')
    old_report = json.loads((prior/'report.json').read_text())
    with np.load(prior/'placements.npz') as data:
        old_data = {key:data[key] for key in data.files}
    mask_report = json.loads((masks/'report.json').read_text())
    if not mask_report.get('complete'):
        raise ValueError('a complete producer mask report is required')
    names_by_id = {row.get('object_id',index+1):row['name']
                   for index,row in enumerate(mask_report['prompts'])}
    if (len(names_by_id)!=len(mask_report['prompts'])
            or len(set(names_by_id.values()))!=len(names_by_id)):
        raise ValueError('unique declared mask IDs and names required')
    with np.load(masks/'source-00000'/'masks.npz') as initial:
        ids = initial['object_ids']
        if len(set(ids.tolist())) != len(ids) or set(ids.tolist()) != set(names_by_id):
            raise ValueError('native mask IDs differ from declared identities')
    names = [names_by_id[int(value)] for value in ids]
    rows = [[] for _ in names]
    manifest, masks_manifest, points = [],[],{}
    visible = np.zeros((len(paths),len(names)),np.int64)
    previous = previous_masks = previous_features = None
    producer_paths = [Path(__file__),ROOT/'cadence/full_shot_placement.py',
        ROOT/'cadence/placement.py',ROOT/'probes/probe_object_anchors.py',
        ROOT/'probes/probe_occluded_placement.py']
    code_hashes = {str(path.relative_to(ROOT)):digest(path) for path in producer_paths}
    input_hashes = {str(path.resolve()):digest(path) for path in
        [camera_report,prior/'report.json',prior/'placements.npz',masks/'report.json']}
    out.mkdir(parents=True)
    for index,path in enumerate(paths):
        raw = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16 or raw.ndim != 3 or raw.shape[2] != 3:
            raise ValueError('native RGB16 input required')
        image = raw.astype(np.float32)/257
        expected = camera['source_manifest'][index]
        if (expected['name'] != path.name or expected['pixel_sha256'] !=
                hashlib.sha256(raw.tobytes()).hexdigest()):
            raise ValueError('native source differs from the verified camera run')
        mask_path = masks/f'source-{index:05d}'/'masks.npz'
        with np.load(mask_path) as data:
            object_masks = data['masks']
            if (object_masks.dtype != bool or object_masks.shape != (len(ids),*raw.shape[:2])
                    or not np.array_equal(data['object_ids'],ids)
                    or int(data['source_index']) != index):
                raise ValueError('per-source instance mask artifact differs')
        # Shared ownership cannot certify either object's reference geometry.
        exclusive = object_masks & (object_masks.sum(axis=0)==1)[None]
        visible[index] = exclusive.sum(axis=(1,2))
        features = native_features(image,exclusive)
        manifest.append(dict(index=index,name=path.name,file_sha256=digest(path),
                             pixel_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
        masks_manifest.append(dict(index=index,path=str(mask_path.resolve()),sha256=digest(mask_path),
                                   raw_area=object_masks.sum(axis=(1,2)).tolist(),
                                   exclusive_area=visible[index].tolist()))
        if index:
            for slot,name in enumerate(names):
                p,q = matched_points(previous_features[slot],features[slot])
                witness = translation_witness(p,q)
                method = 'native_SIFT_mutual_ratio'
                if (patch_fallback and witness['status']!='local_reference_supported'
                        and min(visible[index-1,slot],visible[index,slot])>=512):
                    a,b,evidence = patch_correspondences(previous,image,previous_masks[slot],
                                                         exclusive[slot],search_radius=(150,90))
                    alternative = translation_witness(a,b)
                    if alternative['status']=='local_reference_supported':
                        p,q,witness,method = a,b,alternative,'native_bidirectional_structure_patches'
                shift = witness['translation_xy'] or [0.,0.]
                photo = photometry(previous,image,previous_masks[slot],exclusive[slot],shift)
                held = (witness['status']=='local_reference_supported' and
                        photo['status']=='observed_translated_local_hold')
                row = dict(first=index-1,second=index,**witness,held_art=held,
                           photometry=photo,method=method)
                rows[slot].append(row)
                points[f'{name}_{index-1}_{index}_p'],points[f'{name}_{index-1}_{index}_q'] = p,q
            print(json.dumps(dict(source=index, supported=[row[-1]['status']=='local_reference_supported'
                 for row in rows],held=[row[-1]['held_art'] for row in rows],
                 visible=visible[index].tolist())),flush=True)
        previous,previous_masks,previous_features = image,exclusive,features
    tracks = []
    fallback = np.diff(cameras[:,:2,2],axis=0)
    for slot,name in enumerate(names):
        track = complete_reference_track(rows[slot],fallback_velocity=fallback,
                    **fixed_initial(len(paths),old_report,old_data,name))
        tracks.append(dict(name=name,object_id=int(ids[slot]),**track,
                           evidence=rows[slot],visible_area=visible[:,slot]))
    array_keys = ['observed_position_xy','desired_position_xy','observed_position_known',
        'registration_assumed','desired_position_assumed','source_to_drawing',
        'drawing_source_indices','interval_translation_xy','interval_measured']
    np.savez_compressed(out/'placements.npz',source_indices=np.arange(len(paths)),
        group_names=np.asarray(names),object_ids=ids,
        visible_area=visible,**{key:np.stack([track[key] for track in tracks],axis=1) for key in array_keys})
    np.savez_compressed(out/'correspondences.npz',**points)
    for path,expected in input_hashes.items():
        if digest(path)!=expected:
            raise ValueError('producer input changed during native measurement')
    for row in masks_manifest:
        if digest(row['path'])!=row['sha256']:
            raise ValueError('source masks changed during native measurement')
    for path,expected in code_hashes.items():
        if digest(ROOT/path)!=expected:
            raise ValueError('producer code changed during native measurement')
        destination=out/'producer'/path
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes((ROOT/path).read_bytes())
    report = dict(status='complete',scope='Full-shot assumption-enabled per-instance local references.',
        quality_accepted=False,source_interval=[0,len(paths)-1],source_fps='24000/1001',
        coordinate_space='screen',whole_cel_origin_recovered=False,mask_centroids_used=False,
        rgb_modified=False,source_manifest=manifest,masks_manifest=masks_manifest,
        input_sha256=input_hashes,code_sha256=code_hashes,groups=tracks,
        assumptions=['SAM instance identities and visible masks are conditional, not ground truth.',
            'Source reference is the dominant stable interior feature cluster, not an original cel origin.',
            'Unknown steps use nearby or shot-median measured redraw velocity, then camera velocity.',
            'Visible-raster holds are local photometric evidence; hidden artwork changes are unknown.',
            'Desired placement interpolates between detected visible-raster exposure boundaries.',
            'Validated first1..10 left rear/right/central reference conventions are preserved.',
            'No previous video frames are used by this full-shot motion model.'],
        artifact_sha256={name:digest(out/name) for name in ['placements.npz','correspondences.npz']})
    (out/'report.json').write_text(json.dumps(safe(report),indent=2,allow_nan=False)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('masks',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--camera-report',type=Path,
        default=Path('work/video-review/exposure-control-v1/street-busy/report.json'))
    parser.add_argument('--prior',type=Path,default=Path('work/placement/battle-reference-v1'))
    parser.add_argument('--patch-fallback',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(4)
    run(args.source,args.masks,args.camera_report,args.prior,args.out,args.patch_fallback)


if __name__=='__main__':
    main()
