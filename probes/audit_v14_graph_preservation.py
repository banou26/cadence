"""Read frozen arrays and graph decisions; no source fitting or oracle access."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


FIELDS = ('alpha', 'premultiplied', 'supported', 'observation_count', 'information_ratio')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def equal_bytes(first, second):
    return (first.shape == second.shape and first.dtype == second.dtype
            and np.ascontiguousarray(first).tobytes() == np.ascontiguousarray(second).tobytes())


def changed_bytes(first, second, shape):
    require(first.shape == second.shape and first.dtype == second.dtype, 'array shape/dtype changed')
    a = np.ascontiguousarray(first).view(np.uint8).reshape(*shape, -1)
    b = np.ascontiguousarray(second).view(np.uint8).reshape(*shape, -1)
    return np.any(a != b, axis=-1)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def frozen(directory, bound):
    marker_path = directory/'all-fits-frozen.json'
    marker = read(marker_path)
    require(set(marker['cases']) == {'clean', 'grain'}, 'both cases must be frozen')
    require(marker['all_candidates_fixed_before_any_oracle_scoring'], 'missing global freeze declaration')
    bound[str(marker_path)] = sha(marker_path)
    result = {}
    for case in ('clean', 'grain'):
        path = directory/case/'fit-frozen.json'
        require(sha(path) == marker['cases'][case]['fit_sha256'], 'fit marker changed')
        bound[str(path)] = sha(path)
        result[case] = read(path)
        for record in result[case]['files'].values():
            path = directory/case/record['path']
            require(sha(path) == record['sha256'], 'fitted artifact changed')
            bound[str(path)] = record['sha256']
    return marker, result


def graph_audit(before, after, incoming, current, old, report):
    shape = before['alpha'].shape
    d = {key.removeprefix('null_domain_'): value for key, value in current.items()
         if key.startswith('null_domain_')}
    changed = changed_bytes(before['alpha'], after['alpha'], shape)
    changed |= changed_bytes(before['premultiplied'], after['premultiplied'], shape)
    require(equal_bytes(changed, d['changed']), 'declared change mask differs from actual pixel bytes')
    for field in ('supported', 'observation_count', 'information_ratio'):
        require(equal_bytes(before[field], after[field]), 'original support metadata changed: '+field)
    for key in incoming:
        if key != 'state':
            require(equal_bytes(incoming[key], current[key]), 'incoming non-state diagnostic changed: '+key)
    candidate, available = d['candidate_mask'], d['available']
    expected_mutable = candidate & available & before['supported'] & (incoming['state'] != 3) & (before['alpha'] != 0)
    require(equal_bytes(d['mutable'], expected_mutable), 'mutable-node definition differs')
    fixed = before['supported'] & ~expected_mutable & (incoming['state'] != 3)
    fixed &= (before['alpha'] == 0) | (before['alpha'] == 1)
    require(equal_bytes(fixed, d['fixed_boundary']), 'fixed context differs')
    protected = {'state3': incoming['state'] == 3, 'exact_alpha0': before['alpha'] == 0,
        'unsupported': ~before['supported'], 'noncandidate': ~candidate,
        'unavailable_control_candidates': candidate & ~available,
        'fewer_than_two_source_views': before['observation_count'] < 2,
        'fewer_than_three_source_views': before['observation_count'] < 3}
    for name, mask in protected.items():
        require(not np.any(changed & mask), 'protected pixels changed: '+name)
        require(equal_bytes(incoming['state'][mask], current['state'][mask]), 'protected state changed: '+name)
    gain = np.maximum(old['endpoint_sse'][..., 0]-old['continuous_sse'], 0)
    cap = old['effective_endpoint_allowance'][..., 0].copy()
    cap[available] = np.maximum(cap[available], d['empirical_caps'][available])
    require(equal_bytes(gain, d['null_gain']) and equal_bytes(cap, d['effective_null_cap']), 'raw gain/cap changed')
    admitted = expected_mutable & ~old['admissible'][..., 0] & (cap > old['effective_endpoint_allowance'][..., 0])
    admitted &= gain <= cap+old['arithmetic_allowance']
    require(equal_bytes(admitted, d['newly_admitted_null']), 'null admissions differ')
    control = np.zeros((*shape, 2), bool)
    control[expected_mutable] = old['admissible'][expected_mutable]
    control[..., 0][fixed & (before['alpha'] == 0)] = True
    control[..., 1][fixed & (before['alpha'] == 1)] = True
    expanded = control.copy()
    expanded[..., 0][admitted] = True
    require(equal_bytes(control, d['control_admissible']), 'control graph domains differ')
    require(equal_bytes(expanded, d['expanded_admissible']), 'expanded graph domains differ')
    require(equal_bytes(control[..., 1], expanded[..., 1]), 'opaque permissions changed between cuts')
    require(equal_bytes(old['unary'], d['original_unary']), 'graph unaries changed')
    selected = expected_mutable & (d['expanded_state'] == 0) & (d['control_state'] != 0)
    require(equal_bytes(selected, changed), 'changes are not caused by null-domain expansion')
    require(np.all(gain[changed] <= cap[changed]+old['arithmetic_allowance'][changed]), 'emitted null exceeds source cap')
    require(np.all(after['alpha'][changed] == 0) and np.all(after['premultiplied'][changed] == 0), 'non-null painting emitted')
    expected_state = incoming['state'].copy()
    expected_state[changed] = 0
    require(equal_bytes(current['state'], expected_state) and equal_bytes(d['state'], expected_state), 'state changed outside emitted nulls')
    for field in ('alpha', 'premultiplied'):
        require(equal_bytes(before[field][~changed], after[field][~changed]), 'unselected material bytes changed')
    edge_report, potentials = {}, []
    config = report['config']
    for axis, name in enumerate(('horizontal', 'vertical')):
        energy, profile, count = (old[name+suffix] for suffix in ('_noise_energy_sum', '_pair_sse', '_joint_views'))
        contrast = np.zeros_like(profile)
        np.divide(profile, config['boundary_contrast_factor']*energy, out=contrast, where=energy > 0)
        maximum = config['boundary_energy_factor']*energy
        potential = maximum*np.exp(-contrast)
        potential[count < config['minimum_edge_views']] = 0
        potentials.append(potential)
        def both(nodes):
            return nodes[:, :-1] & nodes[:, 1:] if axis == 0 else nodes[:-1] & nodes[1:]
        require(equal_bytes(np.where(both(old['active']), potential, 0), old[name+'_weight']), 'old weights do not reproduce')
        for title, domain in (('control', control), ('expanded', expanded)):
            expected = np.where(both(domain.any(axis=-1)), potential, 0)
            actual = d[title+'_'+name+'_weight']
            require(equal_bytes(expected, actual), 'edge weights differ from original formula')
            require(np.all(actual <= maximum), 'edge exceeds original absolute maximum')
        common_edges = both(control.any(axis=-1)) & both(expanded.any(axis=-1))
        require(equal_bytes(d['control_'+name+'_weight'][common_edges],
                            d['expanded_'+name+'_weight'][common_edges]), 'an existing common edge was strengthened')
        edge_report[name] = {'common_edge_weights_unchanged': int(common_edges.sum()),
            'newly_restored_positive_edges': int(np.count_nonzero(
                (d['control_'+name+'_weight'] == 0) & (d['expanded_'+name+'_weight'] > 0)))}
    energies = {}
    for name, domain in (('control', control), ('expanded', expanded)):
        labels, active = d[name+'_state'], domain.any(axis=-1)
        require(np.all(labels[~active] == 2), 'inactive graph state differs')
        rows = np.nonzero(active)
        choices = labels[active]
        require(np.all(domain[rows][np.arange(len(choices)), choices]), 'cut chose a forbidden endpoint')
        source = float(old['unary'][rows][np.arange(len(choices)), choices].sum())
        boundary = float(np.sum(d[name+'_horizontal_weight']*(labels[:, :-1] != labels[:, 1:]))
            + np.sum(d[name+'_vertical_weight']*(labels[:-1] != labels[1:])))
        expected = report[name+'_solver']['total_energy']
        require(abs(source+boundary-expected) < 1e-9*max(1., abs(expected)), 'direct graph energy differs')
        energies[name] = {'unary': source, 'boundary': boundary, 'total': source+boundary}
    require(int(changed.sum()) == report['changed_pixels'], 'reported change count differs')
    require(int(admitted.sum()) == report['newly_admitted_null_pixels'], 'reported admission count differs')
    return {'changed_pixels': int(changed.sum()), 'null_domains_added': int(admitted.sum()),
        'candidate_pixels': int(candidate.sum()), 'available_candidates': int((candidate & available).sum()),
        'protected_pixels_unchanged': {name: int(mask.sum()) for name, mask in protected.items()},
        'changed_original_source_views_minimum': int(before['observation_count'][changed].min()),
        'unchanged_material_pixels': int((~changed).sum()), 'all_support_metadata_byte_exact': True,
        'control_cut_original_endpoint_differences': report['control_cut_difference_from_incoming_endpoint_state'],
        'fixed_boundary_domain_override_pixels': int(np.count_nonzero(fixed & np.any(control != old['admissible'], axis=-1))),
        'emissions_null_only_and_domain_induced': True, 'opaque_domains_and_unaries_preserved_on_mutable_nodes': True,
        'original_edge_formula_preserved': True, 'edges': edge_report, 'direct_graph_energies': energies,
        'changed_original_state_counts': {str(value): int(np.count_nonzero(changed & (incoming['state'] == value)))
            for value in np.unique(incoming['state'][changed])}}


def run(directory, out):
    directory, out = Path(directory).resolve(), Path(out).resolve()
    require(not out.exists(), 'fresh audit directory required')
    bound = {}
    marker, current_meta = frozen(directory, bound)
    design = read(directory/'design-frozen.json')
    require(sha(directory/'design-frozen.json') == marker['design_sha256'], 'trial design changed')
    bound[str(directory/'design-frozen.json')] = marker['design_sha256']
    baseline = Path(design['current_candidate'])
    reference = Path(current_meta['grain']['imported_reference_directory']).parent
    _, baseline_meta = frozen(baseline, bound)
    _, original_meta = frozen(reference, bound)
    root = Path(__file__).resolve().parents[1]
    for name, digest in marker['producers'].items():
        for path in (directory/'producers'/name, root/name):
            require(sha(path) == digest, 'trial producer changed: '+str(path))
            bound[str(path)] = digest
    cases = {}
    for case in ('clean', 'grain'):
        require(current_meta[case]['source_hashes'] == baseline_meta[case]['source_hashes']
            == original_meta[case]['source_hashes'], 'source fingerprint dictionaries differ')
        rows = {}
        for identity in ('a', 'b'):
            def item(parent, metadata, name):
                return load(parent/case/metadata[case]['files'][name]['path'])
            before, after = item(baseline, baseline_meta, identity), item(directory, current_meta, identity)
            incoming = item(baseline, baseline_meta, 'diagnostics-'+identity)
            current = item(directory, current_meta, 'diagnostics-'+identity)
            if case == 'clean':
                old_arrays = item(reference, original_meta, identity)
                require(all(equal_bytes(before[key], after[key]) and equal_bytes(old_arrays[key], after[key])
                    for key in FIELDS), 'clean arrays changed')
                require(equal_bytes(incoming['state'], current['state']), 'clean state changed')
                rows[identity] = {'all_five_arrays_and_state_byte_exact': True, 'changed_pixels': 0}
            else:
                old = item(reference, original_meta, 'diagnostics-'+identity)
                report = current_meta[case]['drawings'][identity]['report']['null_domain_graph']
                rows[identity] = graph_audit(before, after, incoming, current, old, report)
        cases[case] = rows
    for path, digest in bound.items():
        require(sha(path) == digest, 'bound artifact changed during audit')
    out.mkdir(parents=True)
    producer = Path(__file__).resolve()
    (out/'audit-producer.py').write_bytes(producer.read_bytes())
    report = {'status': 'pass', 'run': str(directory), 'latest_baseline': str(baseline),
        'original_graph_reference': str(reference), 'cases': cases, 'verified_artifact_sha256': bound,
        'audit_producer_sha256': sha(producer), 'source_only_structure_audit': True,
        'source_pixels_rehashed_here': False, 'source_fingerprint_manifests_equal': True,
        'empirical_control_calibration_audited_here': False, 'oracle_accessed': False,
        'new_fit_or_graph_optimization_run': False, 'visual_or_material_quality_acceptance': False}
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status': 'pass', 'cases': cases}, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.run, args.out)
