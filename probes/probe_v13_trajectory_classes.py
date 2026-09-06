"""Count exact source-only matching-control classes, without fitting or updating art."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.integer_drawing import _translation
from probes.audit_v12_candidate import verify_pair
from probes.probe_hd_occupancy_graph import write_json
from probes.probe_v12_endpoint_preserving_color import PRODUCERS as BASE_PRODUCERS
from probes.probe_v8_full_input_covariance import _hash_file
from probes.v12_frozen_inputs import import_reference, verify_inputs


PRODUCERS = tuple(dict.fromkeys((*BASE_PRODUCERS,
    'probes/probe_v13_trajectory_classes.py', 'eval/test_v13_trajectory_classes.py')))
SETTINGS = dict(minimum_views=12, maximum_null_gain_over_energy=2., current_alpha_test='strictly greater than zero',
    selection_role='explicit heuristic source-only feasibility sample, not full-canvas coverage or opacity certification')


def selected_samples(current, diagnostic):
    alpha, supported, count = (np.asarray(current[key]) for key in ('alpha', 'supported', 'observation_count'))
    gain = np.asarray(diagnostic['raw_endpoint_excess'])[..., 0]
    cap = np.asarray(diagnostic['effective_endpoint_allowance'])[..., 0]
    energy, arithmetic = (np.asarray(diagnostic[key]) for key in ('noise_energy_sum', 'arithmetic_allowance'))
    if (supported.dtype != np.bool_ or not np.issubdtype(count.dtype, np.integer) or (count < 0).any()
            or (alpha > 1).any() or any(value.shape != alpha.shape for value in (supported, count, gain, cap, energy, arithmetic))
            or any(not np.isfinite(value).all() or (value < 0).any() for value in (alpha, gain, cap, energy, arithmetic))):
        raise ValueError('finite matching archived source costs and original support required')
    chosen = supported & (count >= SETTINGS['minimum_views']) & (alpha > 0) & (gain <= SETTINGS['maximum_null_gain_over_energy']*energy)
    return dict(mask=chosen, gain=gain, cap=cap, energy=energy, arithmetic=arithmetic,
        raw_margin=gain-cap, policy_margin=gain-cap-arithmetic, admitted=gain <= cap+arithmetic)


def trajectory_key(identity, source_ids, positions, donors, availability):
    """Absolute position is removable; source IDs, donor masks and paths are not."""
    ids, positions = tuple(source_ids), np.asarray(positions)
    if (not ids or positions.shape != (len(ids), 2) or not np.issubdtype(positions.dtype, np.integer)
            or len(donors) != len(ids) or len(availability) != len(ids)
            or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in ids)
            or any(b <= a for a, b in zip(ids, ids[1:]))):
        raise ValueError('complete exact chronological IDs, integer positions and conditional patterns required')
    rows = []
    normalized = positions-positions[0]
    for source_id, point, original_donors, available in zip(ids, normalized, donors, availability, strict=True):
        original_donors = tuple(original_donors)
        if (not isinstance(available, (bool, np.bool_)) or source_id in original_donors
                or any(isinstance(j, (bool, np.bool_)) or not isinstance(j, (int, np.integer)) for j in original_donors)
                or any(b <= a for a, b in zip(original_donors, original_donors[1:]))):
            raise ValueError('exact chronological donor pattern and boolean availability required')
        rows.append((int(source_id), tuple(map(int, original_donors)), bool(available), tuple(map(int, point))))
    return str(identity), tuple(rows)


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def run(candidate, reference, out):
    candidate, reference, out = (Path(value).resolve() for value in (candidate, reference, out))
    if out.exists():
        raise ValueError('fresh source-only class diagnostic directory required')
    current_metadata, reference_metadata, checked = verify_pair(candidate, reference)
    inputs = import_reference(reference/'grain')
    current_meta, prior_meta = current_metadata['grain'], reference_metadata['grain']
    out.mkdir(parents=True)
    producers = {}
    for name in PRODUCERS:
        content = (ROOT/name).read_bytes()
        producers[name] = hashlib.sha256(content).hexdigest()
        destination = out/'producers'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    bound = dict(checked)
    bound.update(inputs.imported_files)
    for directory in (candidate, reference):
        bound[str(directory/'all-fits-frozen.json')] = _hash_file(directory/'all-fits-frozen.json')
    originals, samples = {}, {}
    for identity in ('a', 'b'):
        current = arrays(candidate/'grain'/current_meta['files'][identity]['path'])
        original = arrays(reference/'grain'/prior_meta['files'][identity]['path'])
        diagnostic = arrays(reference/'grain'/prior_meta['files']['diagnostics-'+identity]['path'])
        for name in ('supported', 'observation_count', 'information_ratio'):
            if not np.array_equal(current[name], original[name]) or not np.array_equal(current[name], getattr(inputs.baseline[identity], name)):
                raise ValueError('current candidate or reference changed original measured support')
        if not np.array_equal(diagnostic['raw_endpoint_excess'], np.maximum(
                diagnostic['endpoint_sse']-diagnostic['continuous_sse'][..., None], 0)):
            raise ValueError('archived null profile gain does not reproduce original conditioned costs')
        expected = diagnostic['allowance']+2*diagnostic['complexity_charge']
        if not np.array_equal(expected, diagnostic['effective_endpoint_allowance'][..., 0]):
            raise ValueError('archived complexity null cap differs from its original charge')
        selected = selected_samples(current, diagnostic)
        yy, xx = np.nonzero(selected['mask'])
        selected.update(xx=xx, yy=yy, rows=[[] for _ in range(len(xx))])
        originals[identity], samples[identity] = current, selected
    design_path = out/'design-frozen.json'
    write_json(design_path, dict(settings=SETTINGS, producers=producers, imported_files=bound,
        original_source_hashes=inputs.binding['source_hashes'],
        original_conditioning_source_fingerprints=inputs.temporal.report['sources'],
        cap_role='archived v11 complexity transparent raw excess allowance plus separately archived arithmetic slack',
        source_fit_or_candidate_update=False, target_or_screenshot_selection=False))
    design_hash = _hash_file(design_path)
    ids = list(inputs.temporal.report['source_ids'])
    source_index = {source_id: i for i, source_id in enumerate(ids)}
    patterns = {int(row['pattern_id']): tuple(row['known_source_ids']) for row in inputs.temporal.report['patterns']}
    pattern_bits = {pid: sum(1 << source_index[j] for j in donors) for pid, donors in patterns.items()}
    lookup = np.zeros(max(patterns)+1, np.uint64)
    for pid, bits in pattern_bits.items(): lookup[pid] = bits
    known_bits = np.zeros(inputs.case.screen_shape, np.uint64)
    source_geometry = {}
    for obs in inputs.original():
        dx, dy = _translation(obs.local_to_screen)
        height, width = obs.image.shape[:2]
        covered = np.zeros((height, width), bool)
        x0, x1, y0, y1 = max(0, dx), min(width, dx+inputs.case.local_shape[1]), max(0, dy), min(height, dy+inputs.case.local_shape[0])
        if x0 < x1 and y0 < y1: covered[y0:y1, x0:x1] = True
        known_bits[obs.unoccluded & ~covered] |= np.uint64(1 << source_index[obs.source_id])
        source_geometry[obs.source_id] = dict(identity=obs.drawing_id, translation=(dx, dy), visible=obs.unoccluded.copy())
    if inputs.original.seen != inputs.binding['source_hashes']:
        raise ValueError('all49 source bytes must reproduce before classifying geometry')
    for source_id, geometry in source_geometry.items():
        selected = samples[geometry['identity']]
        dx, dy = geometry['translation']
        sx, sy = selected['xx']+dx, selected['yy']+dy
        height, width = geometry['visible'].shape
        at = np.flatnonzero((sx >= 0) & (sx < width) & (sy >= 0) & (sy < height))
        at = at[geometry['visible'][sy[at], sx[at]]]
        pids = inputs.temporal.pattern_ids[sy[at], sx[at]]
        if not np.array_equal(known_bits[sy[at], sx[at]], lookup[pids]):
            raise ValueError('selected query donor masks differ from original source geometry/visibility')
        available = inputs.temporal.available_by_pattern[pids, source_index[source_id]]
        for index, pid, applied in zip(at, pids, available, strict=True):
            selected['rows'][index].append((source_id, int(pid), bool(applied), dx, dy))
    records, class_lookup, files, summaries = [], {}, {}, {}
    for identity, selected in samples.items():
        assignments = np.empty(len(selected['xx']), np.int64)
        for index, rows in enumerate(selected['rows']):
            x, y = int(selected['xx'][index]), int(selected['yy'][index])
            if len(rows) != originals[identity]['observation_count'][y, x]:
                raise ValueError('class source pattern differs from original per-texel view count')
            key = trajectory_key(identity, [row[0] for row in rows], [[row[3], row[4]] for row in rows],
                [patterns[row[1]] for row in rows], [row[2] for row in rows])
            if key not in class_lookup:
                class_id = len(records)
                class_lookup[key] = class_id
                records.append(dict(class_id=class_id, identity=identity, source_ids=[row[0] for row in key[1]],
                    donor_source_ids=[list(row[1]) for row in key[1]], availability=[row[2] for row in key[1]],
                    normalized_integer_path=[list(row[3]) for row in key[1]],
                    key_sha256=hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest(),
                    representative_canonical_xy=[x, y], texels=0, old_cap_admitted=0, old_cap_failed=0,
                    maximum_raw_cap_margin=-float('inf'), maximum_policy_cap_margin=-float('inf'),
                    maximum_source_null_gain=0., maximum_noise_energy=0.))
            class_id = class_lookup[key]
            assignments[index] = class_id
            record = records[class_id]
            record['texels'] += 1
            admitted = bool(selected['admitted'][y, x])
            record['old_cap_admitted' if admitted else 'old_cap_failed'] += 1
            for output, field in (('maximum_raw_cap_margin', 'raw_margin'), ('maximum_policy_cap_margin', 'policy_margin'),
                                  ('maximum_source_null_gain', 'gain'), ('maximum_noise_energy', 'energy')):
                record[output] = max(record[output], float(selected[field][y, x]))
        path = out/(identity+'-assignments.npz')
        np.savez_compressed(path, canonical_xy=np.stack((selected['xx'], selected['yy']), axis=-1), class_ids=assignments,
            **{name: selected[name][selected['mask']] for name in ('gain', 'cap', 'energy', 'arithmetic', 'raw_margin', 'policy_margin', 'admitted')})
        files[identity] = dict(path=path.name, sha256=_hash_file(path))
        subset = [record for record in records if record['identity'] == identity]
        margins = selected['policy_margin'][selected['mask']]
        summaries[identity] = dict(texels=len(assignments), classes=len(subset),
            old_cap_admitted=int(selected['admitted'][selected['mask']].sum()),
            old_cap_failed=int((~selected['admitted'][selected['mask']]).sum()),
            maximum_policy_cap_margin=float(margins.max()) if len(margins) else None,
            class_size_histogram=dict(Counter(str(row['texels']) for row in subset)),
            maximum_class_size=max((row['texels'] for row in subset), default=0))
    classes_path = out/'classes.json'
    write_json(classes_path, dict(classes=records, settings=SETTINGS, source_only=True))
    classes_hash = _hash_file(classes_path)
    verify_inputs(inputs)
    for path, expected in bound.items():
        if _hash_file(path) != expected: raise ValueError('bound original input changed')
    for name, expected in producers.items():
        if _hash_file(ROOT/name) != expected or _hash_file(out/'producers'/name) != expected:
            raise ValueError('class diagnostic producer changed')
    if _hash_file(design_path) != design_hash: raise ValueError('class design changed')
    for record in files.values():
        if _hash_file(out/record['path']) != record['sha256']:
            raise ValueError('class assignments changed')
    if _hash_file(classes_path) != classes_hash: raise ValueError('class records changed')
    write_json(out/'report.json', dict(status='complete', settings=SETTINGS, cases=summaries,
        total_texels=sum(row['texels'] for row in summaries.values()), total_classes=len(records),
        files=files, classes_file=classes_path.name, classes_sha256=classes_hash,
        design_file=design_path.name, design_sha256=design_hash, producers=producers, imported_files=bound,
        original_source_hashes=inputs.original.seen,
        every_selected_donor_pattern_reproduced_from_original_geometry=True,
        class_key_components=['identity', 'ordered visible source IDs', 'ordered full per-query donor IDs',
            'per-query conditioning availability', 'integer screen path relative to first visible query'],
        source_fit_changed=False, candidate_changed=False, target_artwork_access=False,
        null_domain_threshold_changed=False, whole_canvas_coverage_claimed=False,
        limitations=['Gain<=2E is an explicit feasibility sample, not a valid opacity test.',
            'Classes share control geometry/conditioning only, not background color, query RGB or physical artwork.',
            'Matching classes do not prove spatial stationarity or independent calibration paths.',
            'This counts potential reuse; it does not extract controls, fit a temporal metric or update pixels.']))
    print(json.dumps(dict(status='complete', cases=summaries, total_classes=len(records))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, default=ROOT/'work/decomposition-v12/endpoint-preserving-review-v2')
    parser.add_argument('--reference', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.candidate, args.reference, args.out)
