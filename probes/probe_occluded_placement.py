"""Audit independent visible-part placement, with explicit unsupported intervals.

The named windows below are declared reference regions, not inferred object
identities or segmentation. Original drawings and source masks are never edited.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.placement import translation_witness


# Rectangles constrain reference ownership, never provide displacement.
INVENTORY = [
    dict(name='left_main_monster', track_ids=[1, 10], reference='face',
         boxes={1:[302, 471, 148, 170], 4:[249, 466, 150, 172],
                7:[196, 461, 150, 178], 10:[141, 457, 150, 176]},
         previous='independent rear-head placement, shared with front caster'),
    dict(name='front_caster', track_ids=[1], reference='hood and collar',
         boxes={1:[387, 650, 77, 90], 4:[336, 650, 77, 90],
                7:[284, 650, 77, 90], 10:[236, 650, 77, 90]},
         previous='merged with left main monster; no independent registration'),
    dict(name='right_monster', track_ids=[2, 3], reference='face',
         boxes={1:[1580, 564, 144, 162], 4:[1505, 553, 149, 173],
                7:[1430, 549, 148, 171], 10:[1360, 548, 146, 175]},
         previous='independent head reference'),
    dict(name='central_caster', track_ids=[4, 5], reference='hair',
         boxes={1:[909, 649, 70, 43], 4:[909, 649, 70, 43],
                7:[909, 649, 70, 43], 10:[909, 649, 70, 43]},
         previous='independent reference; drawing clock differs'),
    dict(name='left_edge_human', track_ids=[6, 9], reference='coat interior',
         boxes={1:[32, 809, 150, 248], 4:[0, 815, 150, 245],
                7:[0, 816, 108, 241], 10:[0, 880, 46, 172]},
         previous='merged with left edge monster and own raised arm'),
    dict(name='left_edge_monster', track_ids=[6, 9], reference='too little unoccluded interior',
         boxes={}, previous='merged left-edge track; sensor-cropped and occluded'),
    dict(name='archer', track_ids=[7], reference='visible armor and clothing',
         boxes={1:[1363, 784, 140, 198], 4:[1321, 779, 135, 205],
                7:[1303, 779, 137, 205], 10:[1227, 771, 143, 208]},
         previous='literal zero-motion assumed_screen_reference'),
    dict(name='lower_rear_monster', track_ids=[8], reference='visible head fragments',
         boxes={1:[1040, 875, 169, 181], 4:[1029, 900, 101, 150],
                7:[787, 921, 65, 128], 10:[716, 917, 132, 155]},
         previous='literal zero-motion assumed_screen_reference'),
]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def structure(image):
    image = np.asarray(image, np.float32)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(image, (9, 9), 1.2)


def eroded(mask, radius):
    return cv2.erode(np.asarray(mask, np.uint8), np.ones((2*radius+1, 2*radius+1), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


def subpixel_peak(scores, x, y):
    delta = []
    for v in (scores[y, x-1:x+2] if 0 < x < scores.shape[1]-1 else [],
              scores[y-1:y+2, x] if 0 < y < scores.shape[0]-1 else []):
        denominator = v[0] - 2*v[1] + v[2] if len(v) else 0
        delta.append(float(np.clip(.5*(v[0]-v[2])/denominator, -.5, .5))
                     if denominator < -1e-6 else 0.)
    return np.array([x, y], np.float32) + delta


def local_match(image, template, allowed_centers, center, search_radius, patch_radius):
    h, w = image.shape
    x, y = np.round(center).astype(int)
    sx, sy = search_radius
    x0, y0 = max(patch_radius, x-sx), max(patch_radius, y-sy)
    x1, y1 = min(w-patch_radius-1, x+sx), min(h-patch_radius-1, y+sy)
    if x1 < x0 or y1 < y0:
        return None
    candidates = allowed_centers[y0:y1+1, x0:x1+1]
    if not candidates.any():
        return None
    search = image[y0-patch_radius:y1+patch_radius+1, x0-patch_radius:x1+patch_radius+1]
    scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    scores = np.where(candidates, scores, -1.)
    _, score, _, peak = cv2.minMaxLoc(scores)
    if score < .97:
        return None
    px, py = peak
    alternate = scores.copy()
    alternate[max(0,py-4):py+5, max(0,px-4):px+5] = -1
    margin = score-float(alternate.max())
    if margin < .025:
        return None
    point = subpixel_peak(scores, px, py) + [x0, y0]
    aligned = cv2.getRectSubPix(image, template.shape[::-1], tuple(point.astype(float)))
    difference = np.abs(template-aligned)
    if np.percentile(difference, 90) > 4 or difference.mean() > 2:
        return None
    return point, dict(ncc=float(score), alternate_margin=margin,
                       aligned_mae=float(difference.mean()), aligned_p90=float(np.percentile(difference, 90)))


def patch_correspondences(first, second, first_mask, second_mask, *, patch_radius=6,
                          search_radius=(120, 60)):
    """Structure patches require full support, distinctive peaks, and reverse agreement."""
    first, second = structure(first), structure(second)
    support_a, support_b = [eroded(mask, patch_radius + 4) for mask in (first_mask, second_mask)]
    points = cv2.goodFeaturesToTrack(first, maxCorners=400, qualityLevel=.01, minDistance=7,
                                   mask=support_a.astype(np.uint8)*255, blockSize=5)
    source, target, evidence = [], [], []
    if points is None:
        return np.empty((0, 2)), np.empty((0, 2)), []
    size = 2*patch_radius+1
    for point in points.reshape(-1, 2):
        template = cv2.getRectSubPix(first, (size, size), tuple(point.astype(float)))
        if template.std() < 3:
            continue
        matched = local_match(second, template, support_b, point, search_radius, patch_radius)
        if matched is None:
            continue
        destination, row = matched
        reverse_template = cv2.getRectSubPix(second, (size, size), tuple(destination.astype(float)))
        reverse = local_match(first, reverse_template, support_a, destination, search_radius, patch_radius)
        if reverse is None or np.linalg.norm(reverse[0]-point) > .75:
            continue
        source.append(point)
        target.append(destination)
        row['forward_backward_error'] = float(np.linalg.norm(reverse[0]-point))
        evidence.append(row)
    return np.asarray(source).reshape(-1, 2), np.asarray(target).reshape(-1, 2), evidence


def reference_mask(shape, semantic, box):
    mask = np.zeros(shape, bool)
    if box is not None:
        x, y, w, h = box
        mask[y:y+h, x:x+w] = True
    return mask & semantic


def screen_raster_evidence(first, second, first_mask, second_mask):
    """A held local raster is evidence for a clock, not a cross-redraw origin."""
    support = eroded(first_mask & second_mask, 4)
    row = dict(pixels=int(support.sum()), status='insufficient_visible_interior')
    if support.sum() < 256:
        return row
    a, b = structure(first), structure(second)
    difference = np.abs(a-b)[support]
    mae, p90 = float(difference.mean()), float(np.percentile(difference, 90))
    row.update(mae=mae, p90=p90, status='held_local_raster' if mae <= 2 and p90 <= 4
               else 'local_raster_changed')
    return row


def build_registration(times, witnesses):
    """Unsupported crossings stay unknown, never become zero-motion tracks."""
    times = np.asarray(times, float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or len(witnesses) != len(times)-1):
        raise ValueError('increasing finite reference times and one witness per interval required')
    positions = np.full((len(times), 2), np.nan)
    known = np.zeros(len(times), bool)
    positions[0] = 0
    known[0] = True
    runs, current = [], [0]
    for index, row in enumerate(witnesses):
        if row['status'] == 'local_reference_supported':
            shift = np.asarray(row['translation_xy'], float)
            if shift.shape != (2,) or not np.isfinite(shift).all():
                raise ValueError('supported interval must contain a finite translation')
            if known[index]:
                positions[index+1] = positions[index] + shift
                known[index+1] = True
            current.append(index+1)
        else:
            if len(current) > 1:
                runs.append(current)
            current = [index+1]
    if len(current) > 1:
        runs.append(current)
    return positions, known, runs


def run(source, tracks, out):
    if out.exists():
        raise ValueError('use a new output directory')
    code_paths = [Path(__file__), ROOT/'cadence/placement.py']
    code_hashes = {str(path.relative_to(ROOT)):digest(path) for path in code_paths}
    track_hash = digest(tracks)
    with np.load(tracks) as data:
        masks = data['object_masks']
        indices, ids = data['source_indices'], data['object_ids']
    frames, manifest = {}, []
    for index in range(1, 12):
        path = source / f'f{index:05d}.png'
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16:
            raise ValueError('native RGB16 PNG sources required')
        frames[index] = raw.astype(np.float32)/257
        manifest.append(dict(source=index, path=str(path.resolve()), file_sha256=digest(path),
                             pixel_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
    times = [1, 4, 7, 10]
    points_artifact, rows = {}, []
    positions = np.full((len(INVENTORY), len(times), 2), np.nan)
    known = np.zeros((len(INVENTORY), len(times)), bool)
    for slot, declared in enumerate(INVENTORY):
        reference_masks = {}
        for index in range(1, 12):
            donor = max(value for value in times if value <= index)
            semantic = masks[int(np.flatnonzero(indices == index)[0]),
                             [int(np.flatnonzero(ids == obj)[0]) for obj in declared['track_ids']]].any(axis=0)
            reference_masks[index] = reference_mask(semantic.shape, semantic, declared['boxes'].get(donor))
        raster_evidence = []
        for first in range(1, 11):
            row = screen_raster_evidence(frames[first], frames[first+1],
                                         reference_masks[first], reference_masks[first+1])
            row.update(first=first, second=first+1)
            raster_evidence.append(row)
        local_times = [1] + [row['second'] for row in raster_evidence
                            if row['status'] != 'held_local_raster']
        local_times = sorted(set(local_times + [11]))
        witnesses, hold_checks = [], []
        cross_pairs = list(zip(local_times[:-1], local_times[1:]))
        for first, second in list(dict.fromkeys(cross_pairs + [(i,i+1) for i in range(1,11)])):
            p, q, diagnostics = patch_correspondences(frames[first], frames[second],
                                                      reference_masks[first], reference_masks[second])
            witness = translation_witness(p, q)
            witness.update(first=first, second=second, patch_diagnostics=diagnostics)
            prefix = f"{declared['name']}_{first}_{second}"
            points_artifact[prefix+'_source'] = p
            points_artifact[prefix+'_target'] = q
            if (first, second) in cross_pairs:
                witnesses.append(witness)
            if second-first == 1:
                hold_checks.append(witness)
        position, valid, runs = build_registration(local_times, witnesses)
        if not reference_masks[1].any():
            position[:] = np.nan
            valid[:] = False
        for key_index, time in enumerate(times):
            if time in local_times:
                local_index = local_times.index(time)
                positions[slot, key_index], known[slot, key_index] = position[local_index], valid[local_index]
        row = dict(**declared, witnesses=witnesses, adjacent_reference_checks=hold_checks,
                   local_raster_evidence=raster_evidence, local_reference_times=local_times,
                   local_raster_change_times=[row['second'] for row in raster_evidence
                                              if row['status'] == 'local_raster_changed'],
                   unknown_raster_event_times=[row['second'] for row in raster_evidence
                                               if row['status'] == 'insufficient_visible_interior'],
                   positions_xy=[[float(x) if np.isfinite(x) else None for x in p] for p in position],
                   positions_known=valid.tolist(), supported_interval_runs=runs,
                   status='all_intervals_locally_supported' if valid.all() else 'partial_or_unsupported',
                   quality_accepted=False, whole_character_reference_proven=False)
        rows.append(row)
        print(json.dumps(dict(name=row['name'], matches=[w['matches'] for w in witnesses],
                              translation=[w['translation_xy'] for w in witnesses],
                              status=[w['status'] for w in witnesses])), flush=True)
    out.mkdir(parents=True)
    np.savez_compressed(out/'points.npz', **points_artifact)
    np.savez_compressed(out/'placements.npz', names=np.asarray([d['name'] for d in INVENTORY]),
                        source_times=times, positions_xy=positions, positions_known=known)
    interval_objects, first_times, second_times, shifts, supported = [], [], [], [], []
    for slot, row in enumerate(rows):
        for witness in row['witnesses']:
            interval_objects.append(slot)
            first_times.append(witness['first'])
            second_times.append(witness['second'])
            accepted = witness['status'] == 'local_reference_supported'
            supported.append(accepted)
            shifts.append(witness['translation_xy'] if accepted else [np.nan, np.nan])
    np.savez_compressed(out/'intervals.npz', names=np.asarray([d['name'] for d in INVENTORY]),
                        object_slots=interval_objects, first=first_times, second=second_times,
                        translation_xy=shifts, supported=supported)
    if (track_hash != digest(tracks) or any(digest(path) != code_hashes[str(path.relative_to(ROOT))]
                                          for path in code_paths)
            or any(digest(row['path']) != row['file_sha256'] for row in manifest)):
        raise ValueError('an input or producer changed during the measurement run')
    for path in code_paths:
        shutil.copyfile(path, out/('producer-'+path.name))
    report = dict(scope='Declared visible-part references, not automatic whole-cel placement or segmentation.',
                  quality_accepted=False, source_interval=[1,11], source_units='source frame at 24000/1001 fps',
                  grouping_is_manual=True, mask_centroids_used=False, rgb_modified=False,
                  unsupported_motion='NaN, not substituted with a static screen reference',
                  unsupported_is_not_evidence_of_zero_motion=True,
                  first_position_zero_is_only_a_coordinate_convention=True,
                  exposure_times_are_declared=False,
                  exposure_warning='Local raster changes can be placement or drawing changes; source11 is a motion endpoint, not an extra detected exposure.',
                  reference_warning='A local patch can move during a redraw without defining the whole cel origin.',
                  inventory=rows, source_manifest=manifest, tracks=str(tracks.resolve()), tracks_sha256=track_hash,
                  input_and_producer_hashes_stable=True, code_sha256=code_hashes,
                  artifact_sha256={name:digest(out/name) for name in
                                   ['points.npz','placements.npz','intervals.npz',
                                    *['producer-'+path.name for path in code_paths]]})
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('tracks', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    run(args.source, args.tracks, args.out)


if __name__ == '__main__':
    main()
