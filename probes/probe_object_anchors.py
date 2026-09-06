"""Measure native object transforms from observed features, never mask displacement.

This is a measurement probe, not a renderer. A distributed feature transform can
remain conditional across a redraw: matching one body part does not establish a
whole-character placement anchor or justify smoothly morphing the drawing.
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
from cadence.layers import warp_image, warp_validity
from probes.recompose_native_masks import validate_artifact
from tools.layered import load_frames, preview


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def native_features(image, masks):
    """Keep SIFT descriptor footprints inside each observed semantic silhouette."""
    gray = cv2.cvtColor(preview(image), cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), .7)
    sift = cv2.SIFT_create(nfeatures=16000, contrastThreshold=.01, edgeThreshold=15)
    keypoints, descriptors = sift.detectAndCompute(gray, masks.any(axis=0).astype(np.uint8) * 255)
    result = []
    points = np.asarray([key.pt for key in keypoints], np.float32).reshape(-1, 2)
    sizes = np.asarray([key.size for key in keypoints], np.float32)
    rounded = np.round(points).astype(int)
    for mask in masks:
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        # OpenCV's 4x4 SIFT descriptor footprint extends about 5.3 keypoint sizes.
        keep = distance[rounded[:, 1], rounded[:, 0]] >= np.ceil(5.5 * sizes) + 2
        result.append(dict(points=points[keep], descriptors=descriptors[keep] if descriptors is not None
                           else np.empty((0, 128), np.float32), sizes=sizes[keep]))
    return result


def matched_points(first, second, ratio=.75):
    """Use mutual descriptor-ratio matches and deduplicate SIFT orientations."""
    if min(len(first['points']), len(second['points'])) < 2:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(first['descriptors'], second['descriptors'], k=2)
    backward = matcher.knnMatch(second['descriptors'], first['descriptors'], k=2)
    reverse = {(pair[0].trainIdx, pair[0].queryIdx) for pair in backward
               if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance}
    matches = [pair[0] for pair in forward if len(pair) == 2
               and pair[0].distance < ratio * pair[1].distance
               and (pair[0].queryIdx, pair[0].trainIdx) in reverse]
    matches.sort(key=lambda match: match.distance)
    selected = []
    for match in matches:
        a, b = first['points'][match.queryIdx], second['points'][match.trainIdx]
        if any(np.linalg.norm(a - old_a) < 1 or np.linalg.norm(b - old_b) < 1
               for old_a, old_b in selected):
            continue
        selected.append((a, b))
    if not selected:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    return tuple(np.asarray(points, np.float32) for points in zip(*selected))


def robust_similarity(first, second):
    if len(first) < 3:
        return None, np.zeros(len(first), bool)
    cv2.setRNGSeed(73)
    affine, inliers = cv2.estimateAffinePartial2D(first, second, method=cv2.RANSAC,
        ransacReprojThreshold=2, maxIters=10000, confidence=.999, refineIters=20)
    if affine is None:
        return None, np.zeros(len(first), bool)
    matrix = np.eye(3)
    matrix[:2] = affine
    return matrix, inliers.ravel().astype(bool)


def project(points, matrix):
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def coverage(points, mask):
    """Quantify anchor coverage; the mask bounds never supply displacement."""
    yy, xx = np.where(mask)
    if not len(xx) or not len(points):
        return dict(occupied_grid_cells=0, convex_hull_area_fraction=0, span_fraction_xy=[0, 0])
    bounds = np.array([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1])
    span = bounds[2:] - bounds[:2]
    normalized = (points - bounds[:2]) / span
    cells = np.clip((normalized * 4).astype(int), 0, 3)
    hull_support = np.zeros(mask.shape, np.uint8)
    if len(points) >= 3:
        cv2.fillConvexPoly(hull_support, cv2.convexHull(np.round(points).astype(np.int32)), 1)
    return dict(occupied_grid_cells=len(set(map(tuple, cells))),
                convex_hull_area_fraction=float((mask & (hull_support > 0)).sum() / mask.sum()),
                span_fraction_xy=(np.ptp(points, axis=0) / span).tolist())


def fit_anchor(first, second, mask_first, mask_second):
    """Return conditional translation/similarity and spatially held-out residuals."""
    first, second = np.asarray(first, np.float32), np.asarray(second, np.float32)
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 2:
        raise ValueError('matching native point arrays are required')
    row = dict(matches=len(first), status='insufficient_correspondences', matrix=None)
    matrix, inliers = robust_similarity(first, second)
    if matrix is None:
        return row, inliers
    residual = np.linalg.norm(project(first, matrix) - second, axis=1)
    translation = np.median(second[inliers] - first[inliers], axis=0)
    translation_residual = np.linalg.norm(first + translation - second, axis=1)
    source_coverage, target_coverage = coverage(first[inliers], mask_first), coverage(second[inliers], mask_second)
    folds = []
    yy, xx = np.where(mask_first)
    span = np.maximum([xx.max() + 1 - xx.min(), yy.max() + 1 - yy.min()], 1)
    cells = np.clip(((first - [xx.min(), yy.min()]) / span * 4).astype(int), 0, 3)
    parity = cells.sum(axis=1) % 2
    for fold in (0, 1):
        train, test = parity != fold, parity == fold
        fitted, _ = robust_similarity(first[train], second[train])
        error = np.linalg.norm(project(first[test], fitted) - second[test], axis=1) if fitted is not None else []
        folds.append(dict(fold=fold, train_points=int(train.sum()), test_points=int(test.sum()),
                          test_median=float(np.median(error)) if len(error) else None,
                          test_p90=float(np.percentile(error, 90)) if len(error) else None,
                          test_fit_fraction=float((error <= 2).mean()) if len(error) else None))
    distributed = (inliers.sum() >= 8 and inliers.mean() >= .5
        and all(value['occupied_grid_cells'] >= 4 and value['convex_hull_area_fraction'] >= .05
                and min(value['span_fraction_xy']) >= .25 for value in (source_coverage, target_coverage)))
    heldout = all(fold['test_points'] >= 3 and fold['test_median'] is not None
                  and fold['test_median'] <= 2 and fold['test_fit_fraction'] >= .5 for fold in folds)
    row.update(status='distributed_feature_anchor' if distributed and heldout else 'local_or_unstable_feature_fit',
               matrix=matrix.tolist(), inliers=int(inliers.sum()), inlier_fraction=float(inliers.mean()),
               residual_median=float(np.median(residual[inliers])),
               residual_p90=float(np.percentile(residual[inliers], 90)),
               translation_xy=translation.tolist(),
               translation_inlier_residual_median=float(np.median(translation_residual[inliers])),
               scale=float(np.hypot(matrix[0, 0], matrix[1, 0])),
               angle_degrees=float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))),
               source_coverage=source_coverage, target_coverage=target_coverage,
               blocked_spatial_holdouts=folds,
               inlier_mean_displacement_xy=(second[inliers]-first[inliers]).mean(axis=0).tolist())
    return row, inliers


def photometric_fit(first, second, mask_first, mask_second, matrix):
    """Check the fitted transform on observed interior, without borrowing pixels."""
    kernel = np.ones((9, 9), np.uint8)
    raw_valid = mask_second & warp_validity(mask_first, matrix)
    common = cv2.erode(raw_valid.astype(np.uint8), kernel,
                       borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if not common.any():
        return dict(pixels=0, mae=None, p90=None)
    # A fitted scale changes the source filter footprint; filter both in target space.
    a, b = [cv2.GaussianBlur(image, (9, 9), 1)
            for image in (warp_image(first, matrix), second)]
    difference = np.abs(a - b).mean(axis=2)[common]
    return dict(pixels=int(common.sum()), mae=float(difference.mean()), p90=float(np.percentile(difference, 90)),
                fraction_under3=float((difference <= 3).mean()))


def update_interior_classification(row):
    """Refresh only the classification derived from native photometric evidence."""
    previous = row['previous_observed_pair']
    row['drawing_state'] = ('observed_held_in_screen' if previous and previous['hold_space'] == 'screen'
                            else 'redraw_or_other_transform_not_yet_disambiguated')
    measured = row.get('transformed_interior')
    if (measured and row['status'] == 'distributed_feature_anchor' and measured['pixels']
            and measured['mae'] <= 1 and measured['p90'] <= 3
            and np.linalg.norm(row['translation_xy']) <= .5
            and abs(row['scale'] - 1) <= .003 and abs(row['angle_degrees']) <= .2
            and row['drawing_state'] != 'observed_held_in_screen'):
        row['drawing_state'] = 'native_feature_supported_near_identity_interior'


def refresh_photometry(args, frames, masks, indices, object_ids, producer, code_hash):
    """Reuse hashed correspondences and fits, changing only photometric diagnostics."""
    old_path = args.refresh_from / 'report.json'
    report = json.loads(old_path.read_text())
    if (report['tracks_sha256'] != digest(args.tracks)
            or report['source_manifest'] != producer['source_manifest']):
        raise ValueError('cached anchor inputs differ')
    if not validate_artifact(report, args.refresh_from / 'correspondences.npz'):
        raise ValueError('cached correspondences lack producer-hashed provenance')
    with np.load(args.refresh_from / 'correspondences.npz') as cached:
        if (not np.array_equal(cached['source_indices'], indices)
                or not np.array_equal(cached['object_ids'], object_ids)):
            raise ValueError('cached correspondence indices differ')
    args.out.mkdir(parents=True)
    offsets = {int(index):offset for offset,index in enumerate(indices)}
    objects = {int(object_id):offset for offset,object_id in enumerate(object_ids)}
    changes = []
    for row in report['pairs']:
        if row['matrix'] is None:
            continue
        first, second, obj = row['first'], row['second'], objects[row['object_id']]
        before = row['transformed_interior']
        old_state = row['drawing_state']
        row['transformed_interior'] = photometric_fit(frames[first], frames[second],
            masks[offsets[first],obj], masks[offsets[second],obj], np.asarray(row['matrix']))
        update_interior_classification(row)
        changes.append(dict(object_id=row['object_id'], first=first, second=second,
                            previous=before, refreshed=row['transformed_interior'],
                            previous_drawing_state=old_state, refreshed_drawing_state=row['drawing_state']))
    copied = [args.refresh_from / 'correspondences.npz', *sorted(args.refresh_from.glob('*.png'))]
    for path in copied:
        shutil.copyfile(path, args.out / path.name)
    report['anchor_stage_provenance'] = dict(report=str(old_path.resolve()), report_sha256=digest(old_path),
        code_sha256_at_start=report['code_sha256_at_start'], code_sha256_at_end=report['code_sha256_at_end'],
        correspondences_sha256=digest(args.refresh_from / 'correspondences.npz'))
    report['code_sha256_at_start'], report['code_sha256_at_end'] = code_hash, digest(__file__)
    report['photometric_refresh'] = dict(cached_correspondences_and_geometric_fits_unchanged=True,
        method='Gaussian9(warp_cubic(raw_source)) versus Gaussian9(raw_target)',
        support='complete target9x9 footprint of source-mask cubic warp validity and target mask',
        changed_drawing_classifications=[row for row in changes
            if row['previous_drawing_state'] != row['refreshed_drawing_state']], comparisons=changes)
    report['artifact_sha256'] = {path.name:digest(args.out/path.name) for path in copied}
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(refreshed_pairs=len(changes), changed_drawing_classifications=
        len(report['photometric_refresh']['changed_drawing_classifications']))), flush=True)


def correspondence_plot(first, second, mask_first, mask_second, p, q, inliers, title):
    """Show native-coordinate matches; automatic bounds are display-only."""
    yy, xx = np.where(mask_first | mask_second)
    x0, y0 = max(0, int(xx.min()) - 16), max(0, int(yy.min()) - 16)
    x1, y1 = min(first.shape[1], int(xx.max()) + 17), min(first.shape[0], int(yy.max()) + 17)
    width, height = x1 - x0, y1 - y0
    canvas = np.zeros((height + 48, width * 2 + 16, 3), np.uint8)
    canvas[48:, :width] = preview(first[y0:y1, x0:x1])
    canvas[48:, width+16:] = preview(second[y0:y1, x0:x1])
    cv2.putText(canvas, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (245,245,245), 1)
    cv2.putText(canvas, f'Native crop origin ({x0},{y0}); green=inlier, red=outlier',
                (8, 38), cv2.FONT_HERSHEY_SIMPLEX, .43, (245,245,245), 1)
    for a, b, valid in zip(p, q, inliers):
        aa = tuple(np.round(a - [x0, y0] + [0, 48]).astype(int))
        bb = tuple(np.round(b - [x0, y0] + [width + 16, 48]).astype(int))
        color = (70,225,90) if valid else (75,70,240)
        cv2.line(canvas, aa, bb, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, aa, 3, color, 1)
        cv2.circle(canvas, bb, 3, color, 1)
    return canvas


def run(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be new or empty')
    cv2.setNumThreads(4)
    code_hash = digest(__file__)
    producer = json.loads(args.tracks.with_name('report.json').read_text())
    if not validate_artifact(producer, args.tracks):
        raise ValueError('object tracks require producer-hashed provenance')
    with np.load(args.tracks) as data:
        masks, indices, object_ids = data['object_masks'], data['source_indices'], data['object_ids']
    manifest = []
    frames, _ = load_frames(args.shot, limit=int(indices.max()) + 1, manifest=manifest)
    if [manifest[index] for index in indices] != producer['source_manifest']:
        raise ValueError('source manifest differs from object track producer')
    if args.refresh_from is not None:
        refresh_photometry(args, frames, masks, indices, object_ids, producer, code_hash)
        return
    args.out.mkdir(parents=True)
    features = []
    for offset, index in enumerate(indices):
        features.append(native_features(frames[index], masks[offset]))
        print(json.dumps(dict(source=int(index), interior_features=[len(f['points']) for f in features[-1]])), flush=True)
    pairs = sorted(set((i, i + 1) for i in range(len(indices)-1)) | {(0, j) for j in range(2, len(indices))})
    old_pairs = {(item['object_index'], pair['first'], pair['second']): pair
                 for item in producer['audit']['objects'] for pair in item['pairs']}
    rows, arrays = [], {}
    for first, second in pairs:
        for obj, object_id in enumerate(object_ids):
            p, q = matched_points(features[first][obj], features[second][obj])
            row, inliers = fit_anchor(p, q, masks[first, obj], masks[second, obj])
            row.update(first=int(indices[first]), second=int(indices[second]), object_id=int(object_id))
            previous = old_pairs.get((obj, row['first'], row['second']))
            row['previous_observed_pair'] = None if previous is None else {
                key:previous[key] for key in ('hold_space', 'reason', 'models', 'analysis_size')}
            row['drawing_state'] = ('observed_held_in_screen' if previous and previous['hold_space'] == 'screen'
                                    else 'redraw_or_other_transform_not_yet_disambiguated')
            if row['matrix'] is not None:
                row['transformed_interior'] = photometric_fit(frames[indices[first]], frames[indices[second]],
                    masks[first, obj], masks[second, obj], np.asarray(row['matrix']))
                update_interior_classification(row)
            key = f'object{object_id}_source{indices[first]}_{indices[second]}'
            arrays[key + '_first'], arrays[key + '_second'], arrays[key + '_inliers'] = p, q, inliers
            if second == first + 1 and row['drawing_state'] != 'observed_held_in_screen' and len(p) >= 3:
                name = key + '-native-matches.png'
                plot = correspondence_plot(frames[indices[first]], frames[indices[second]], masks[first,obj],
                    masks[second,obj], p, q, inliers,
                    f'ID {object_id}, {indices[first]} -> {indices[second]}: {row["status"]}')
                cv2.imwrite(str(args.out / name), plot)
                row['native_correspondence_plot'] = name
            rows.append(row)
        print(json.dumps(dict(pair=[int(indices[first]), int(indices[second])],
                              statuses=[row['status'] for row in rows[-len(object_ids):]])), flush=True)
    canvas = preview(frames[indices[0]])
    palette = [(70,230,255),(220,120,70),(180,230,100),(80,120,250),(220,150,230),
               (200,230,60),(250,190,110),(90,250,150),(160,120,250),(230,230,230)]
    for obj, object_id in enumerate(object_ids):
        color = palette[obj % len(palette)]
        contours, _ = cv2.findContours(masks[0,obj].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, 1)
        for point in features[0][obj]['points']:
            cv2.circle(canvas, tuple(np.round(point).astype(int)), 2, color, 1)
        yy, xx = np.where(masks[0,obj])
        if len(xx):
            label_point = (int(np.median(xx)), int(np.median(yy)))
            cv2.putText(canvas, f'ID {object_id}', label_point, cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
    cv2.imwrite(str(args.out / 'source0-native-feature-coverage.png'), canvas)
    np.savez_compressed(args.out / 'correspondences.npz', source_indices=indices, object_ids=object_ids, **arrays)
    report = dict(status='measurement_only_not_renderer_integration', source_manifest=producer['source_manifest'],
                  tracks_sha256=digest(args.tracks), tracks_report_sha256=digest(args.tracks.with_name('report.json')),
                  code_sha256_at_start=code_hash, code_sha256_at_end=digest(__file__),
                  motion_from_mask_centroids=False, native_geometry=list(frames[0].shape),
                  descriptor_footprint_radius_keypoint_sizes=5.5, mutual_descriptor_ratio=.75,
                  ransac_threshold_native_pixels=2, features_by_source=[[len(f['points']) for f in item] for item in features],
                  object_ids=object_ids.tolist(), pairs=rows,
                  artifact_sha256={name:digest(args.out/name) for name in ('correspondences.npz','source0-native-feature-coverage.png')},
                  limitations=['Feature agreement can describe a rigid body part rather than whole-character placement.',
                               'Redrawn pairs with a fit remain conditional; neither mask centers nor semantic anatomy infer a pose anchor.',
                               'Spatial heldouts validate feature extrapolation, not hidden ground truth or drawing identity.',
                               'Existing observed held-pair identity remains measured even when SIFT coverage is insufficient.'])
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--tracks', type=Path, default=Path('work/shot-masks/street0-11-joint-expanded-v3/object-tracks.npz'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--refresh-from', type=Path,
                        help='refresh photometry only from a producer-hashed anchor report/cache')
    run(parser.parse_args())
