"""Source-only class-shared null paths with separate original member equations."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes import probe_v12_native_null_transport as frozen
from probes.probe_v13_selected_null_transport import extract_samples
from probes import probe_v13_trajectory_classes as census


PRODUCERS = tuple(dict.fromkeys((*frozen.PRODUCERS, *census.PRODUCERS,
    'probes/probe_v13_selected_null_transport.py', 'eval/test_v13_selected_null_transport.py',
    'probes/probe_v14_class_null_controls.py', 'eval/test_v14_class_null_controls.py')))
SETTINGS = dict(frozen_sampling=dict(frozen.SETTINGS), profile_minimum_paths_per_group=128,
    covariance_minimum_paths_per_group_unchanged=256,
    profile_group_roles={'0': 'future profile construction only', '1': 'future profile validation only'},
    source_selection='all members of the frozen exact trajectory census; no target-based selection',
    envelope_policy='none fitted here; any future profile must use each member background separately')


def read(path):
    return json.loads(Path(path).read_text())


def verify_bindings(bindings):
    for path, expected in bindings.items():
        if frozen._hash_file(path) != expected:
            raise ValueError('bound input changed: '+str(path))


def class_key(record):
    key = census.trajectory_key(record['identity'], record['source_ids'],
        np.asarray(record['normalized_integer_path']), record['donor_source_ids'], record['availability'])
    if hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest() != record['key_sha256']:
        raise ValueError('census class key hash mismatch')
    return key


def load_census(directory):
    directory = Path(directory).resolve()
    report = read(directory/'report.json')
    if (report.get('status') != 'complete' or report.get('source_fit_changed') is not False
            or report.get('candidate_changed') is not False or report.get('target_artwork_access') is not False
            or report.get('every_selected_donor_pattern_reproduced_from_original_geometry') is not True
            or report.get('settings') != census.SETTINGS):
        raise ValueError('completed unchanged source-only census required')
    bindings = dict(report['imported_files'])
    bindings[str(directory/'report.json')] = frozen._hash_file(directory/'report.json')
    for name, sha in report['producers'].items():
        bindings[str(ROOT/name)] = sha
        bindings[str(directory/'producers'/name)] = sha
    for key in ('classes', 'design'):
        bindings[str(directory/report[key+'_file'])] = report[key+'_sha256']
    assignments = {}
    for identity, meta in report['files'].items():
        path = directory/meta['path']
        bindings[str(path)] = meta['sha256']
        assignments[identity] = census.arrays(path)
    verify_bindings(bindings)
    records = read(directory/report['classes_file'])['classes']
    if [record['class_id'] for record in records] != list(range(len(records))):
        raise ValueError('contiguous archived class IDs required')
    if len(records) != report['total_classes']:
        raise ValueError('census class count mismatch')
    for record in records:
        class_key(record)
    return records, assignments, report, bindings


def profile_eligibility(groups):
    groups = np.asarray(groups)
    if groups.ndim != 1 or not np.issubdtype(groups.dtype, np.integer) or np.any((groups < 0) | (groups > 1)):
        raise ValueError('exact binary group IDs required')
    counts = [int((groups == i).sum()) for i in (0, 1)]
    profile = min(counts) >= SETTINGS['profile_minimum_paths_per_group']
    return dict(group_counts=counts, profile_eligible=profile,
        profile_status='eligible_for_separate_member_profiles' if profile else 'abstain_insufficient_profile_controls',
        covariance_eligible_under_frozen_256_per_group=min(counts) >= SETTINGS['covariance_minimum_paths_per_group_unchanged'])


def verify_member_keys(record, points, sources, inputs, known_bits, pattern_bits):
    """Reconstruct every member's full key; no key is inferred from its neighbor."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 2 or not np.issubdtype(points.dtype, np.integer):
        raise ValueError('integer member coordinates required')
    expected = class_key(record)
    ids = record['source_ids']
    by_id = {sid: t for t, sid in enumerate(ids)}
    temporal_indices = {sid: t for t, sid in enumerate(inputs.temporal.report['source_ids'])}
    patterns = {int(row['pattern_id']): tuple(row['known_source_ids']) for row in inputs.temporal.report['patterns']}
    positions = np.zeros((len(points), len(ids), 2), np.int64)
    pids = np.zeros((len(points), len(ids)), np.int64)
    availability = np.zeros_like(pids, bool)
    for sid, source in sources.items():
        if source['identity'] != record['identity']:
            continue
        xy = points+source['translation']
        height, width = source['visible'].shape
        visible = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
        at = np.flatnonzero(visible)
        visible[at] &= source['visible'][xy[at, 1], xy[at, 0]]
        if not np.all(visible == (sid in by_id)):
            raise ValueError('member visibility differs from its archived class')
        if sid not in by_id:
            continue
        t = by_id[sid]
        positions[:, t] = xy
        pids[:, t] = inputs.temporal.pattern_ids[xy[:, 1], xy[:, 0]]
        availability[:, t] = inputs.temporal.available_by_pattern[pids[:, t], temporal_indices[sid]]
        for pid in np.unique(pids[:, t]):
            at = pids[:, t] == pid
            if not np.all(known_bits[xy[at, 1], xy[at, 0]] == pattern_bits[int(pid)]):
                raise ValueError('member original donor geometry differs from frozen conditioner')
    for m in range(len(points)):
        key = census.trajectory_key(record['identity'], ids, positions[m],
            [patterns[int(pid)] for pid in pids[m]], availability[m])
        if key != expected:
            raise ValueError('member exact source/conditioning/path key differs from class')
    return positions, pids


def capture_member_source(observation, item, temporal):
    """Covered original equations are separate from all known-null controls."""
    ids = item['record']['source_ids']
    if observation.drawing_id != item['record']['identity'] or observation.source_id not in ids:
        return
    t = ids.index(observation.source_id)
    points = item['member_canonical_xy']+np.array(frozen._translation(observation.local_to_screen))
    x, y = points[:, 0], points[:, 1]
    height, width = observation.image.shape[:2]
    if np.any((x < 0) | (x >= width) | (y < 0) | (y >= height)) or not observation.unoccluded[y, x].all():
        raise ValueError('archived member query is not observed')
    if item['member_source_seen'][:, t].any():
        raise ValueError('duplicate original member query')
    index = temporal.sources[observation.source_id][0]
    original = observation.image[y, x].astype(np.float64)
    prediction = temporal.predictions[index, y, x].astype(np.float64)
    item['member_original_images'][:, t] = original
    item['member_backgrounds'][:, t] = observation.background[y, x].astype(np.float64)
    item['member_nuisance_predictions'][:, t] = prediction
    item['member_corrected_images'][:, t] = original-prediction
    item['member_screen_xy'][:, t] = points
    item['member_source_seen'][:, t] = True


def run(census_directory, candidate, reference, out):
    census_directory, candidate, reference, out = (Path(path).resolve() for path in (census_directory, candidate, reference, out))
    if out.exists():
        raise ValueError('fresh class control directory required')
    records, assignments, census_report, bound = load_census(census_directory)
    current_metadata, reference_metadata, checked = census.verify_pair(candidate, reference)
    bound.update(checked)
    inputs = frozen.import_reference(reference/'grain')
    bound.update(inputs.imported_files)
    if {int(k): v for k, v in census_report['original_source_hashes'].items()} != inputs.binding['source_hashes']:
        raise ValueError('census and original stream source fingerprints differ')
    classes = {}
    for identity in ('a', 'b'):
        current_path = candidate/'grain'/current_metadata['grain']['files'][identity]['path']
        diagnostic_path = reference/'grain'/reference_metadata['grain']['files']['diagnostics-'+identity]['path']
        for path in (current_path, diagnostic_path):
            if census_report['imported_files'].get(str(path)) != frozen._hash_file(path):
                raise ValueError('candidate and source diagnostic must be the exact census-bound inputs')
        current = census.arrays(current_path)
        diag = census.arrays(diagnostic_path)
        selected = census.selected_samples(current, diag)
        yy, xx = np.nonzero(selected['mask'])
        assignment = assignments[identity]
        if not np.array_equal(assignment['canonical_xy'], np.stack((xx, yy), axis=-1)):
            raise ValueError('current candidate source selection differs from frozen census')
        for name in ('gain', 'cap', 'energy', 'arithmetic', 'raw_margin', 'policy_margin', 'admitted'):
            if not np.array_equal(assignment[name], selected[name][selected['mask']]):
                raise ValueError('census member archived cost differs from original source diagnostics')
        for record in records:
            if record['identity'] != identity:
                continue
            at = np.flatnonzero(assignment['class_ids'] == record['class_id'])
            points = assignment['canonical_xy'][at]
            m, t = len(points), len(record['source_ids'])
            if m != record['texels'] or not m or not np.array_equal(points[0], record['representative_canonical_xy']):
                raise ValueError('census member count or representative differs')
            item = dict(record=record, member_canonical_xy=points, member_census_indices=at,
                member_screen_xy=np.zeros((m, t, 2), np.int64), member_source_seen=np.zeros((m, t), bool),
                **{key: np.zeros((m, t, 3)) for key in ('member_backgrounds', 'member_original_images',
                    'member_corrected_images', 'member_nuisance_predictions')})
            for key in ('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio'):
                item['member_current_'+key] = current[key][points[:, 1], points[:, 0]]
            for key in ('gain', 'cap', 'energy', 'arithmetic', 'raw_margin', 'policy_margin', 'admitted'):
                item['member_archived_'+key] = assignment[key][at]
            classes[record['class_id']] = item
    if sum(len(item['member_canonical_xy']) for item in classes.values()) != census_report['total_texels']:
        raise ValueError('all census members must be included')
    verify_bindings(bound)
    out.mkdir(parents=True)
    producers = {}
    for name in PRODUCERS:
        content = (ROOT/name).read_bytes()
        producers[name] = hashlib.sha256(content).hexdigest()
        destination = out/'producers'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    design_path = out/'design-frozen.json'
    frozen.write_json(design_path, dict(settings=SETTINGS, census_directory=str(census_directory),
        candidate_directory=str(candidate), reference_directory=str(reference),
        classes=records, class_count=len(records), member_count=census_report['total_texels'],
        imported_files=bound, producers=producers, original_source_hashes=inputs.binding['source_hashes'],
        conditioning_source_fingerprints=inputs.temporal.report['sources'], source_only=True,
        target_or_screenshot_access=False, source_fit_or_candidate_changed=False))
    design_hash = frozen._hash_file(design_path)
    source_ids = list(inputs.temporal.report['source_ids'])
    indices = {sid: index for index, sid in enumerate(source_ids)}
    pattern_bits = {int(row['pattern_id']): np.uint64(sum(1 << indices[j] for j in row['known_source_ids']))
        for row in inputs.temporal.report['patterns']}
    known_bits = np.zeros(inputs.case.screen_shape, np.uint64)
    representatives = sorted({tuple(record['representative_canonical_xy']) for record in records})
    sources = {}
    for obs in inputs.original():
        translation = np.array(frozen._translation(obs.local_to_screen))
        height, width = obs.image.shape[:2]
        backgrounds = {}
        for point in representatives:
            sx, sy = np.array(point)+translation
            if 0 <= sx < width and 0 <= sy < height:
                backgrounds[point] = obs.background[sy, sx].astype(float)
        sources[obs.source_id] = dict(identity=obs.drawing_id, translation=translation,
            visible=obs.unoccluded.copy(), probe_backgrounds=backgrounds)
        dx, dy = translation
        covered = np.zeros((height, width), bool)
        x0, x1 = max(0, dx), min(width, dx+inputs.case.local_shape[1])
        y0, y1 = max(0, dy), min(height, dy+inputs.case.local_shape[0])
        if x0 < x1 and y0 < y1:
            covered[y0:y1, x0:x1] = True
        known_bits[obs.unoccluded & ~covered] |= np.uint64(1 << indices[obs.source_id])
        for item in classes.values():
            capture_member_source(obs, item, inputs.temporal)
    if inputs.original.seen != inputs.binding['source_hashes']:
        raise ValueError('all 49 original source hashes must reproduce')
    controls, reports = {}, {}
    for cid, item in sorted(classes.items()):
        record, points = item['record'], item['member_canonical_xy']
        positions, pids = verify_member_keys(record, points, sources, inputs, known_bits, pattern_bits)
        if not item['member_source_seen'].all() or not np.array_equal(positions, item['member_screen_xy']):
            raise ValueError('member original query collection is incomplete or differently placed')
        item['member_pattern_ids'] = pids
        control, report = frozen.prepare_probe(record['identity'], tuple(record['representative_canonical_xy']), sources, inputs)
        if control is None:
            raise ValueError('frozen supported census representative unexpectedly lacks support')
        if report['source_ids'] != record['source_ids']:
            raise ValueError('representative control source order differs from exact class')
        if not np.array_equal(control['backgrounds'], item['member_backgrounds'][0]):
            raise ValueError('representative background differs between independent source passes')
        reports[str(cid)] = dict(report, class_id=cid, members=record['texels'], class_key_sha256=record['key_sha256'],
            all_member_keys_reproduced=True, **profile_eligibility(control['group']))
        controls[cid] = control
        print(json.dumps(dict(stage='class_paths_prepared', class_id=cid, classes=len(records),
            members=record['texels'], **profile_eligibility(control['group']))), flush=True)
    extract_samples(inputs, sources, controls)
    if inputs.original.seen != inputs.binding['source_hashes']:
        raise ValueError('source replay changed during null extraction')
    files = {}
    for cid, item in sorted(classes.items()):
        control = controls[cid]
        for member_key, control_key in (('member_original_images', 'query_original_images'),
                ('member_corrected_images', 'query_corrected_images'), ('member_nuisance_predictions', 'query_nuisance_predictions')):
            if not np.array_equal(item[member_key][0], control[control_key]):
                raise ValueError('representative source query changed between member and control replay')
        path = out/('class-%03d.npz' % cid)
        member_arrays = {key: value for key, value in item.items() if key.startswith('member_')}
        np.savez_compressed(path, class_id=np.int64(cid), source_ids=np.asarray(item['record']['source_ids'], np.int64),
            screen_paths_xy=control['paths'], groups=control['group'], raw=control['raw'], corrected=control['corrected'],
            precision=inputs.temporal.precision, **member_arrays)
        files[str(cid)] = dict(path=path.name, sha256=frozen._hash_file(path))
    sequence_path = out/'sequences-frozen.json'
    frozen.write_json(sequence_path, dict(files=files, classes=reports, design_sha256=design_hash,
        source_hashes=inputs.original.seen, source_only=True, candidate_fits_changed=False,
        observed_query_residuals_used_for_null_covariance=False))
    sequence_hash = frozen._hash_file(sequence_path)
    frozen.verify_inputs(inputs)
    verify_bindings(bound)
    verify_bindings({str(ROOT/name): sha for name, sha in producers.items()})
    verify_bindings({str(out/'producers'/name): sha for name, sha in producers.items()})
    verify_bindings({str(out/meta['path']): meta['sha256'] for meta in files.values()})
    verify_bindings({str(design_path): design_hash, str(sequence_path): sequence_hash})
    eligible = [row for row in reports.values() if row['profile_eligible']]
    summary = dict(classes=len(reports), members=sum(row['members'] for row in reports.values()),
        profile_eligible_classes=len(eligible), profile_eligible_members=sum(row['members'] for row in eligible),
        profile_abstaining_classes=len(reports)-len(eligible),
        frozen_covariance_eligible_classes=sum(row['covariance_eligible_under_frozen_256_per_group'] for row in reports.values()),
        selected_path_count_histogram=dict(Counter(str(row['selected_disjoint_paths']) for row in reports.values())))
    frozen.write_json(out/'report.json', dict(status='complete', settings=SETTINGS, summary=summary,
        classes=reports, files=files, producers=producers, imported_files=bound,
        source_hashes=inputs.original.seen, design_file=design_path.name, design_sha256=design_hash,
        sequences_file=sequence_path.name, sequences_sha256=sequence_hash,
        census_directory=str(census_directory), candidate_directory=str(candidate), reference_directory=str(reference),
        all_original_member_keys_reproduced=True, covered_residuals_used_as_noise=False,
        observed_query_images_archived_separately=True, observed_query_residuals_used_for_null_covariance=False,
        fixed_screen_covariance_used_as_path_covariance=False,
        original_fixed_screen_operator_reapplied_at_translated_null_locations=True,
        target_artwork_or_quality_access=False, source_fit_changed=False, candidate_changed=False,
        opacity_decision=None, gaussian_confidence_claimed=False,
        limitations=['The source-only census is an explicit selected sample, not all candidate pixels.',
            'Classes share exact sampling/conditioning geometry only; every member has its own background design.',
            'At least 128 paths per group is a new profile-only design, not a relaxed 256/group covariance criterion.',
            'Spatially disjoint footprints and alternating groups do not establish statistical independence.',
            'Exterior nuisance transport to covered material and conditioning preprocessing remain assumptions.',
            'Groups may overlap controls from other classes; do not pool class counts as independent samples.',
            'No member profile, probability bound, null threshold or drawing update is fitted here.']))
    print(json.dumps(dict(stage='class_null_controls_complete', **summary)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--census', type=Path, default=ROOT/'work/decomposition-v13/trajectory-classes-v1')
    parser.add_argument('--candidate', type=Path, default=ROOT/'work/decomposition-v12/endpoint-preserving-review-v2')
    parser.add_argument('--reference', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.census, args.candidate, args.reference, args.out)
