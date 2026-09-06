"""Fixed multiscale RGB patch diagnostic on frozen native feature witnesses.

No new feature detection, transform fitting, masking or semantic assignment.
Training locations stay fixed while native/bandwidth proposals compete against
the same source patch. Oracle center labels enter only after measurements freeze.
"""
from collections import Counter
from dataclasses import asdict, dataclass
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.probe_hd_entry_motion import file_hash, pixel_hash, write_json

PAIR_SOURCES = (1, 3, 8, 16, 28, 40)


@dataclass(frozen=True)
class PatchConfig:
    sigmas: tuple = (0., 1., 4.)
    radius: int = 12
    minimum_spatial_rms: float = 1.
    absolute_score_margin: float = .25
    relative_score_margin: float = .1
    same_geometry_tolerance: float = 1.
    maximum_training_witnesses: int = 32
    sampling_cell: int = 32


def _transform(points, matrix):
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def _valid_matrix(matrix):
    return (matrix.shape == (3, 3) and np.isfinite(matrix).all()
            and np.array_equal(matrix[2], [0, 0, 1]) and abs(np.linalg.det(matrix[:2, :2])) > 1e-12)


def image_pyramid(image, config):
    image = np.asarray(image)
    if (image.dtype != np.float32 or image.ndim != 3 or image.shape[2] != 3
            or not np.isfinite(image).all() or np.any((image < 0) | (image > 255))):
        raise ValueError('original finite BGR float32 image required')
    levels = []
    for sigma in config.sigmas:
        halo = int(np.ceil(4*sigma))
        value = image if sigma == 0 else cv2.GaussianBlur(image, (2*halo+1, 2*halo+1), sigma,
                                                        borderType=cv2.BORDER_CONSTANT)
        levels.append((value, halo))
    return levels


def compare_patch(source_levels, target_levels, point, candidates, config=PatchConfig()):
    """Evaluate all transforms at exactly one fixed source footprint per scale."""
    point = np.asarray(point, np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        return dict(source_xy=point.tolist(), levels=[], status='invalid_source_point')
    yy, xx = np.mgrid[-config.radius:config.radius+1, -config.radius:config.radius+1]
    xy = np.stack((xx, yy), axis=-1).astype(np.float64)+point
    flat = xy.reshape(-1, 2)
    matrices = [np.asarray(candidate['matrix'], np.float64) for candidate in candidates]
    result = []
    for sigma, (source, halo), (target, _) in zip(config.sigmas, source_levels, target_levels, strict=True):
        def inside(coords, image):
            return bool(np.all(coords[..., 0] >= halo) and np.all(coords[..., 1] >= halo)
                and np.all(coords[..., 0] < image.shape[1]-1-halo)
                and np.all(coords[..., 1] < image.shape[0]-1-halo))
        rows = []
        if not inside(xy, source):
            result.append(dict(sigma=sigma, status='source_border', source_spatial_rms=None,
                               candidates=[], competitive_indices=[]))
            continue
        a = cv2.remap(source, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float64)
        source_rms = float(np.sqrt(np.mean(np.square(a-a.mean(axis=(0, 1))))))
        for index, matrix in enumerate(matrices):
            row = dict(candidate=index, observed=False)
            if not _valid_matrix(matrix):
                row['status'] = 'invalid_transform'
            else:
                target_xy = _transform(flat, matrix).reshape(xy.shape)
                if not inside(target_xy, target):
                    row['status'] = 'target_border'
                else:
                    b = cv2.remap(target, target_xy[..., 0].astype(np.float32), target_xy[..., 1].astype(np.float32),
                                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float64)
                    difference = np.abs(a-b)
                    row.update(status='observed', observed=True, mae=float(difference.mean()),
                        absolute_error_p90=float(np.percentile(difference, 90)),
                        target_spatial_rms=float(np.sqrt(np.mean(np.square(b-b.mean(axis=(0, 1)))))))
            rows.append(row)
        observed = [row for row in rows if row['observed']]
        common = len(observed) == len(rows) and bool(observed)
        state = 'incomplete_competitor_coverage' if not common else 'low_contrast'
        competitive, geometry_spread = [], None
        if observed:
            minimum = min(row['mae'] for row in observed)
            margin = max(config.absolute_score_margin, config.relative_score_margin*minimum)
            competitive = [row['candidate'] for row in observed if row['mae'] <= minimum+margin]
            geometry_spread = max((float(np.linalg.norm(_transform(flat, matrices[i])-_transform(flat, matrices[j]), axis=1).max())
                                   for i in competitive for j in competitive), default=0.)
            if common and source_rms >= config.minimum_spatial_rms:
                state = ('one_local_geometry_family' if geometry_spread <= config.same_geometry_tolerance
                         else 'ambiguous_competing_geometry')
        result.append(dict(sigma=sigma, status=state, source_spatial_rms=source_rms, candidates=rows,
            competitive_indices=competitive, competitive_geometry_spread=geometry_spread,
            all_competitors_observed=common))
    return dict(source_xy=point.tolist(), status='measured', levels=result)


def _read_run(path, case_name):
    report_path = path/'report.json'
    report = json.loads(report_path.read_text())
    if report['status'] != 'complete' or not report['all_hypotheses_frozen_before_any_truth_scoring']:
        raise ValueError('completed frozen image-only motion run required')
    base = path/case_name
    manifest_path, extraction_path = base/'source-manifest.json', base/'frozen-extraction.json'
    if (file_hash(manifest_path) != report['cases'][case_name]['source_manifest_sha256']
            or file_hash(extraction_path) != report['cases'][case_name]['frozen_extraction_sha256']):
        raise ValueError('source/extraction binding mismatch')
    manifest = json.loads(manifest_path.read_text())
    extraction = json.loads(extraction_path.read_text())
    if extraction['analysis_shape'] != extraction['native_shape']:
        raise ValueError('this diagnostic expects both proposal archives in native coordinates')
    pairs, bindings = {}, {str(report_path): file_hash(report_path), str(manifest_path): file_hash(manifest_path),
                           str(extraction_path): file_hash(extraction_path)}
    for item in extraction['registrations']:
        if 'registration_file' not in item:
            continue
        registration_path = base/item['registration_file']
        if file_hash(registration_path) != item['registration_sha256']:
            raise ValueError('proposal archive changed')
        bindings[str(registration_path)] = file_hash(registration_path)
        registration = json.loads(registration_path.read_text())
        for pair in registration['pairs']:
            source, target = pair['source_frame_index'], pair['target_frame_index']
            if source in PAIR_SOURCES and target == source+1:
                pairs[source] = pair
    return manifest, pairs, bindings


def _training_rows(points, indices, config):
    chosen, cells = [], set()
    for index in indices:
        cell = tuple(np.floor(points[index]/config.sampling_cell).astype(int))
        if cell not in cells:
            chosen.append(int(index))
            cells.add(cell)
        if len(chosen) == config.maximum_training_witnesses:
            break
    return chosen


def measure_archives(native, bandwidth, out, config):
    all_cases, bindings = {}, {}
    for case_name in ('clean', 'grain'):
        manifest, pairs, source_bindings = _read_run(native, case_name)
        matched_manifest, matched_pairs, comparison_bindings = _read_run(bandwidth, case_name)
        bindings.update(source_bindings)
        bindings.update(comparison_bindings)
        signature = lambda records: [(row['source_index'], row['pixel_sha256'], row['shape'], row['dtype']) for row in records]
        if signature(manifest) != signature(matched_manifest):
            raise ValueError('native and bandwidth runs do not share exact original RGB')
        records = []
        for source_id in PAIR_SOURCES:
            if source_id not in pairs:
                records.append(dict(source=source_id, target=source_id+1, status='native_pair_unavailable'))
                continue
            images = []
            for index in (source_id, source_id+1):
                row = manifest[index]
                if file_hash(row['path']) != row['file_sha256']:
                    raise ValueError('original RGB file changed')
                image = np.load(row['path'], allow_pickle=False)
                if pixel_hash(image) != row['pixel_sha256']:
                    raise ValueError('original RGB pixels changed')
                bindings[row['path']] = row['file_sha256']
                images.append(image_pyramid(image, config))
            native_pair = pairs[source_id]
            native_hypotheses = native_pair['discovery']['hypotheses']
            candidates = [dict(origin='native', hypothesis=index, matrix=hypothesis['matrix'])
                          for index, hypothesis in enumerate(native_hypotheses)]
            if source_id in matched_pairs:
                candidates += [dict(origin='matched_bandwidth', hypothesis=index, matrix=hypothesis['matrix'])
                    for index, hypothesis in enumerate(matched_pairs[source_id]['discovery']['hypotheses'])]
            candidates.append(dict(origin='explicit_identity_control', hypothesis=None, matrix=np.eye(3).tolist()))
            points = np.asarray(native_pair['discovery']['source_points']).reshape(-1, 2)
            cohorts = []
            for index, hypothesis in enumerate(native_hypotheses):
                chosen = _training_rows(points, hypothesis['training_indices'], config)
                measurements = [dict(training_row=row, **compare_patch(*images, points[row], candidates, config)) for row in chosen]
                cohorts.append(dict(native_hypothesis=index, native_validated=hypothesis['validated'],
                    total_training_witnesses=len(hypothesis['training_indices']), sampled_training_rows=chosen,
                    measurements=measurements, state='no_training_witnesses' if not chosen else 'measured'))
            records.append(dict(source=source_id, target=source_id+1, status='measured',
                original_pair_status=native_pair['status'], original_selected=native_pair['selected'],
                candidates=candidates, cohorts=cohorts))
            print(json.dumps(dict(stage='source_only_multiscale_patches', case=case_name, pair=[source_id, source_id+1])), flush=True)
        all_cases[case_name] = records
    return dict(config=asdict(config), source_pairs=[[i, i+1] for i in PAIR_SOURCES], cases=all_cases,
        input_bindings=bindings, oracle_accessed=False,
        scope='training-witness patch diagnostic, not independent feature validation or recovered material motion',
        measurement_rules=[
            'Source native training feature locations are never moved, re-detected or replaced.',
            'Each source patch compares the same native/bandwidth candidates plus an explicit identity control.',
            'Fixed per-channel MAE; no brightness fitting, target search, masks, clean plates or fixture geometry.',
            'Gaussian filters affect analysis copies only; original RGB remains untouched.',
            'Full kernel halo and bilinear sampling support must lie inside the viewport; no reflected padding evidence.',
            'One geometry family means only near-equivalent competitive transforms over this patch, not unique motion.',
            'Low contrast and multiple geometry families are unresolved, not positive stationary-material evidence.',
            'Spatial sampling is deterministic per native hypothesis; unsampled/empty cohorts are counted explicitly.'])


def evaluate_labels(frozen):
    # Import and inspect fixture target/geometry only after the source-only file is frozen.
    from eval.hd_entry_fixture import make_hd_entry_case
    evaluations = {}
    for case_name, pairs in frozen['cases'].items():
        case = make_hd_entry_case(noise_sigma=0. if case_name == 'clean' else 1.7)
        front = case.truth._occluder[1]
        counts, rows = Counter(), []
        for pair in pairs:
            if pair['status'] != 'measured':
                continue
            source = pair['source']
            target_matrix = case.source_local_to_screen(pair['target']) @ np.linalg.inv(case.source_local_to_screen(source))
            for cohort in pair['cohorts']:
                proposal = np.asarray(pair['candidates'][cohort['native_hypothesis']]['matrix'])
                for measurement in cohort['measurements']:
                    point = np.asarray(measurement['source_xy'])
                    x, y = np.rint(point).astype(int)
                    label, expected = 'background_center', np.eye(3)
                    expected[0, 2] = -7
                    if front[y, x] > 0:
                        label, expected = 'front_occluder_center', np.eye(3)
                    else:
                        local = np.array([x, y])-case.source_local_to_screen(source)[:2, 2].astype(int)
                        if 0 <= local[0] < case.local_shape[1] and 0 <= local[1] < case.local_shape[0]:
                            alpha = case.truth.alpha[case.drawing_id_at_source(source)][local[1], local[0]]
                            if alpha > 0:
                                label, expected = ('opaque_target_center' if alpha >= .999 else 'partial_target_center'), target_matrix
                    agreement = bool(np.linalg.norm(_transform(point[None], proposal)-_transform(point[None], expected)) <= 3)
                    levels = []
                    for level in measurement['levels']:
                        retained = cohort['native_hypothesis'] in level['competitive_indices']
                        counts[(label, agreement, level['sigma'], level['status'], retained)] += 1
                        levels.append(dict(sigma=level['sigma'], status=level['status'], native_candidate_competitive=retained))
                    rows.append(dict(source=source, native_hypothesis=cohort['native_hypothesis'], training_row=measurement['training_row'],
                        center_label=label, native_proposal_agrees_with_center_geometry=agreement, levels=levels))
        evaluations[case_name] = dict(rows=rows, counts=[dict(center_label=key[0], native_geometry_agrees=key[1],
            sigma=key[2], patch_status=key[3], native_candidate_competitive=key[4], count=value) for key, value in sorted(counts.items())],
            warning='Center label does not identify an entire patch or prove descriptor ownership; sky can be genuinely motion-ambiguous.')
    return evaluations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, default=ROOT/'work/decomposition-v9/hd-entry-image-motion-native')
    parser.add_argument('--bandwidth', type=Path, default=ROOT/'work/decomposition-v9/hd-entry-image-motion-native-bandwidth')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    producers = {}
    for name in ('probes/probe_v9_multiscale_motion_witnesses.py', 'eval/test_v9_multiscale_motion_witnesses.py',
                 'probes/probe_hd_entry_motion.py', 'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py'):
        target = args.out/'producers'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
        producers[name] = file_hash(target)
    measurements = measure_archives(args.native, args.bandwidth, args.out, PatchConfig())
    measurements['producer_sha256'] = producers
    frozen_path = args.out/'measurements-frozen.json'
    write_json(frozen_path, measurements)
    frozen_hash = file_hash(frozen_path)
    labels = evaluate_labels(measurements)
    if file_hash(frozen_path) != frozen_hash or any(file_hash(path) != value for path, value in measurements['input_bindings'].items()):
        raise RuntimeError('frozen measurements or source/proposal archives changed')
    if any(file_hash(ROOT/name) != value for name, value in producers.items()):
        raise RuntimeError('diagnostic producer changed during evaluation')
    write_json(args.out/'report.json', dict(status='complete', frozen_measurements_sha256=frozen_hash,
        config=measurements['config'], source_pairs=measurements['source_pairs'], oracle_evaluation_after_freeze=labels,
        scope=measurements['scope'], measurement_rules=measurements['measurement_rules']))
    print(json.dumps(dict(status='complete', output=str(args.out))), flush=True)


if __name__ == '__main__':
    main()
