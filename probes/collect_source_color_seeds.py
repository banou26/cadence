"""Freeze all12 fixed-neighbor source evidence before any effective-color LP."""
import argparse
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

from cadence.clean_display_families import _families, collect_clean_display_families
from cadence.clean_opaque_components import _array_sha
from probes import collect_clean_display_families as sources
from probes.audit_v15_scenes import inside
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, validate_pack
from probes.source_effective_color import SourceEffectiveColor


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT/'work/regression/source-diagnostics/painted-display-envelope-independent-review-v1/report.json'
REVIEW = ROOT/'work/regression/source-diagnostics/local-color-basis-independent-review-v1/helper-review.json'
PINS = {str(APP): '7ea2331593877f41fa2d2bdc87670b63d077a784d4fc9d4f39ab4b95c5740f1e',
    str(REVIEW): '58e3cbc24c411076813214cec8998b3e9c9582fd22345748782bde387b0d8efe'}
PROTOCOL = 'probes/source_color_seed_collection_protocol.md'
NEW_PRODUCERS = sources.NEW_PRODUCERS | {PROTOCOL, 'probes/collect_source_color_seeds.py',
    'eval/test_source_color_seed_collection.py', 'probes/source_effective_color.py',
    'eval/test_source_effective_color.py', 'probes/source_effective_color_protocol.md',
    'probes/painted_display_envelope.py', 'eval/test_painted_display_envelope.py',
    'probes/painted_display_envelope_protocol.md', 'probes/clean_display_envelope.py',
    'eval/test_clean_display_envelope.py', 'probes/clean_display_envelope_protocol.md',
    'probes/contrast_linear_bounds.py', 'eval/test_contrast_linear_bounds.py', 'probes/contrast_bounds_protocol.md'}
NEIGHBORS = ((0, -1), (0, 1), (-1, 0), (1, 0))
SEED_REASONS = ('grain_disabled', 'unseen', 'insufficient_views', 'varying_image', 'accepted_color_mismatch', 'eligible')
EDGE_REASONS = ('grain_disabled', 'outside_canvas', 'not_seed_candidate', 'target_unseen', 'seed_ineligible',
    'insufficient_joint_views', 'eligible')
TARGET_REASONS = ('grain_disabled', 'unseen', 'no_neighbor_candidates', 'no_eligible_relations', 'source_basis_ready')
COLOR_STATES = ('not_eligible', 'empty_outer_family', 'beta_solver_failure', 'effective_color_undefined',
    'color_solver_failure', 'bounded_effective_color')
MAX_FAMILIES = 262_144
MAX_SCORED_FAMILIES = 65_536
POLICY = dict(schema='fixed_four_neighbor_source_color_seed_census_v1', paint_depth=128,
    neighbors=[list(value) for value in NEIGHBORS], minimum_views=2, minimum_joint_views=2,
    helper_settings=sources.SETTINGS, maximum_families_per_art=MAX_FAMILIES,
    maximum_scored_families_per_art=MAX_SCORED_FAMILIES,
    all_unsupported_canonical_targets=True, accepted_alpha1_is_candidate_enumeration_only=True,
    fixed_geometry_without_radius_expansion=True, complete_source_passes=3, originals_per_pass=49,
    all12_source_evidence_frozen_before_lp=True, query_access=False, old_demand_score_access=False,
    witness_pair_access=False, target_array_access=False, native_error_array_access=False,
    native_admission=False, local_basis_completeness_verified=False, mixed_material_solver=False)
POPCOUNT = np.array([i.bit_count() for i in range(256)], np.uint8)


def _json(value):
    if isinstance(value, np.ndarray): return _json(value.tolist())
    if isinstance(value, np.generic): return _json(value.item())
    if isinstance(value, dict): return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return dict(nonfinite_float='nan' if np.isnan(value) else 'positive_infinity' if value > 0 else 'negative_infinity')
    return value


def load_inputs(*, source_inputs=None, applicability=APP, review=REVIEW, pins=PINS):
    inputs = sources.load_inputs() if source_inputs is None else source_inputs
    paths = [Path(value).resolve() for value in (applicability, review)]
    for path in paths:
        if str(path) not in pins or sha(path) != pins[str(path)]:
            raise ValueError('independently reviewed source color prerequisites required')
    app, checked = map(read, paths)
    if (app['status'] != 'complete_independent_painted_envelope_applicability_review'
            or app['findings'] != [] or app['uniform_paint_depth'] != 128
            or app['all_bound_files_unchanged'] is not True
            or app['recurrence_rounding_bound_independently_verified'] is not True
            or app['static_depth_and_palette_independently_reviewed'] is not True
            or checked['status'] != 'complete_bounded_independent_source_effective_color_review' or checked['findings'] != []
            or any(checked[key] is not True for key in ('complete_source_inequality_rows_independently_rebuilt',
                'exact_nonempty_source_witness_checked', 'exact_source_beta_dual_certificates_independently_replayed',
                'exact_color_dual_certificates_independently_replayed', 'downward_transform_coefficients_and_upward_t_bound_checked',
                'exact_mapped_witness_and_all_compiled_rows_checked', 'float64_outward_color_intervals_preserved'))
            or any(checked[key] is not False for key in ('population_access', 'actual_source_render_access',
                'actual_query_access', 'target_array_access', 'native_error_access', 'native_admission',
                'local_basis_completeness_established'))):
        raise ValueError('complete independent paint applicability and effective-color review required')
    for name in ('probes/source_effective_color.py', 'eval/test_source_effective_color.py',
            'probes/source_effective_color_protocol.md', 'probes/painted_display_envelope.py',
            'probes/clean_display_envelope.py', 'probes/contrast_linear_bounds.py'):
        if str(ROOT/name) not in checked['bindings']:
            raise ValueError('source effective-color producer review closure incomplete')
    math = checked['math_review']
    if checked['bindings'].get(math['path']) != math['sha256']:
        raise ValueError('independent rounding review missing from helper review closure')
    bindings = merge_bindings(inputs['bindings'], app['bindings'], checked['bindings'], pins)
    verify_files(bindings); validate_pack(inputs['cases'])
    cases = {key: dict(spec, paint_applicability_sha256=pins[str(paths[0])]) for key, spec in inputs['cases'].items()}
    return dict(inputs, cases=cases, bindings=bindings, prerequisite_pins=pins)


def layout(canonical):
    supported, alpha, p = (np.asarray(canonical[key]) for key in ('supported', 'alpha', 'premultiplied'))
    shape = supported.shape
    if (len(shape) != 2 or min(shape) < 1 or np.prod(shape, dtype=object) > sources.SETTINGS['maximum_pixels']
            or supported.dtype != bool or alpha.dtype != np.float32 or alpha.shape != shape
            or p.dtype != np.float32 or p.shape != (*shape, 3) or not np.isfinite(alpha).all()
            or not np.isfinite(p).all() or np.any((alpha < 0) | (alpha > 1)) or np.any((p < 0) | (p > 255))):
        raise ValueError('unchanged finite canonical P/alpha/support geometry required')
    target = np.flatnonzero(~supported).astype(np.int64)
    y, x = np.unravel_index(target, shape)
    neighbors = np.full((len(target), 4), -1, np.int64)
    for column, (dy, dx) in enumerate(NEIGHBORS):
        yy, xx = y+dy, x+dx
        valid = (yy >= 0) & (yy < shape[0]) & (xx >= 0) & (xx < shape[1])
        neighbors[valid, column] = yy[valid]*shape[1]+xx[valid]
    opaque_candidate = (supported & (alpha == 1)).ravel()
    selected = (neighbors >= 0) & opaque_candidate[np.maximum(neighbors, 0)]
    seed = np.unique(neighbors[selected])
    union = ~supported.copy(); union.ravel()[seed] = True
    lookup = np.full(supported.size, -1, np.int32); lookup[seed] = np.arange(len(seed), dtype=np.int32)
    seed_index = np.full(neighbors.shape, -1, np.int32)
    seed_index[selected] = lookup[neighbors[selected]]
    return dict(target_flat=target, neighbor_flat=neighbors, seed_flat=seed,
        neighbor_seed_index=seed_index, candidate_mask=union)


def _counts(bits):
    value = np.ascontiguousarray(bits)
    return POPCOUNT[value.view(np.uint8).reshape((*value.shape, 8))].sum(axis=-1, dtype=np.uint8)


def neighborhood_evidence(families, canonical, clean):
    result = layout(canonical)
    if not np.array_equal(families['candidate_mask'], result.pop('candidate_mask')):
        raise ValueError('complete target/neighbor union differs from source collection')
    target, seed = result['target_flat'], result['seed_flat']
    lookup = np.full(canonical['supported'].size, -1, np.int32)
    lookup[families['candidate_flat_indices']] = np.arange(len(families['candidate_flat_indices']), dtype=np.int32)
    target_rows, seed_rows = lookup[target], lookup[seed]
    bits = families['source_membership_bits']
    result.update(target_source_bits=bits[target_rows], seed_source_bits=bits[seed_rows],
        target_family_id=families['family_id'].ravel()[target], seed_family_id=families['family_id'].ravel()[seed])
    seed_count = _counts(result['seed_source_bits'])
    first = np.zeros((len(seed), 3), np.uint32); initialized = np.zeros(len(seed), bool)
    constant, matches = np.ones(len(seed), bool), np.ones(len(seed), bool)
    accepted = np.ascontiguousarray(canonical['premultiplied'].reshape(-1, 3)[seed]).view(np.uint32)
    for source_row in families['source_equation_ids']:
        assignment = source_row[seed_rows]
        visible = assignment >= 0
        observed = families['equation_bits'][assignment[visible], 3:]
        fresh = visible & ~initialized
        first[fresh] = families['equation_bits'][assignment[fresh], 3:]
        initialized |= visible
        constant[visible] &= np.all(observed == first[visible], axis=1)
        matches[visible] &= np.all(observed == accepted[visible], axis=1)
    constant &= initialized; matches &= initialized
    seed_reason = np.full(len(seed), 5, np.uint8)
    seed_reason[~matches] = 4; seed_reason[~constant] = 3
    seed_reason[seed_count < 2] = 2; seed_reason[seed_count == 0] = 1
    if not clean: seed_reason[:] = 0
    slots = result['neighbor_seed_index']; selected = slots >= 0
    joint = np.zeros(slots.shape, np.uint64)
    target_bits = np.broadcast_to(result['target_source_bits'][:, None], slots.shape)
    joint[selected] = target_bits[selected] & result['seed_source_bits'][slots[selected]]
    joint_count = _counts(joint)
    edge_reason = np.full(slots.shape, 6, np.uint8)
    edge_reason[joint_count < 2] = 5
    eligible_seed = np.zeros(slots.shape, bool); eligible_seed[selected] = seed_reason[slots[selected]] == 5
    edge_reason[~eligible_seed] = 4
    edge_reason[target_bits == 0] = 3; edge_reason[~selected] = 2
    edge_reason[result['neighbor_flat'] < 0] = 1
    if not clean: edge_reason[:] = 0
    ready = (edge_reason == 6).any(axis=1)
    target_reason = np.where(ready, 4, 3).astype(np.uint8)
    target_reason[~selected.any(axis=1)] = 2; target_reason[result['target_source_bits'] == 0] = 1
    if not clean: target_reason[:] = 0
    eligible_family = np.zeros(len(families['family_offsets'])-1, bool)
    eligible_family[result['seed_family_id'][seed_reason == 5]] = True
    result.update(seed_first_image_bits=first, seed_constant=constant, seed_matches_accepted=matches,
        seed_reason=seed_reason, relation_joint_source_bits=joint, relation_joint_count=joint_count,
        relation_reason=edge_reason, target_reason=target_reason, eligible_seed_family=eligible_family)
    return result


def summary(arrays):
    def count(key, reasons):
        return dict(zip(reasons, np.bincount(arrays[key].ravel(), minlength=len(reasons)).tolist()))
    return dict(targets=len(arrays['target_flat']), seed_candidates=len(arrays['seed_flat']),
        families=len(arrays['eligible_seed_family']), eligible_seed_families=int(arrays['eligible_seed_family'].sum()),
        seed_reasons=count('seed_reason', SEED_REASONS), relation_reasons=count('relation_reason', EDGE_REASONS),
        target_reasons=count('target_reason', TARGET_REASONS))


def validate_family_arrays(arrays, detail, spec, art, candidate):
    ids = [sid for sid in range(49) if spec['source_roster'][str(sid)] == art]
    flat = np.flatnonzero(candidate).astype(np.int64)
    if (set(arrays) != sources.EVIDENCE_FIELDS or arrays['candidate_mask'].dtype != bool
            or not np.array_equal(arrays['candidate_mask'], candidate)
            or arrays['candidate_flat_indices'].dtype != np.int64 or not np.array_equal(arrays['candidate_flat_indices'], flat)
            or arrays['source_ids'].dtype != np.int64 or arrays['source_ids'].tolist() != ids
            or arrays['source_times'].dtype != np.float64 or arrays['source_times'].shape != (len(ids),)
            or not np.isfinite(arrays['source_times']).all() or np.any(np.diff(arrays['source_times']) <= 0)
            or arrays['translations'].dtype != np.int64 or arrays['translations'].shape != (len(ids), 2)):
        raise ValueError('complete source/candidate evidence identity differs')
    assignments, equations = arrays['source_equation_ids'], arrays['equation_bits']
    if (assignments.dtype != np.int32 or assignments.shape != (len(ids), len(flat))
            or assignments.size > sources.SETTINGS['maximum_candidate_samples']
            or equations.dtype != np.uint32 or equations.ndim != 2 or equations.shape[1] != 6
            or np.any(assignments < -1) or np.any(assignments >= len(equations))
            or not np.array_equal(np.unique(equations, axis=0), equations)):
        raise ValueError('exact complete original-to-equation assignments required')
    values = np.ascontiguousarray(equations).view(np.float32)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 255)):
        raise ValueError('finite complete source color equations required')
    if not np.array_equal(np.unique(assignments[assignments >= 0]), np.arange(len(equations), dtype=np.int32)):
        raise ValueError('every exact source equation must retain original membership')
    labels, offsets, family_ids, pixels = _families(assignments)
    visible = assignments >= 0
    count = visible.sum(axis=0, dtype=np.uint8)
    bits = np.zeros(len(flat), np.uint64)
    for index, sid in enumerate(ids): bits[visible[index]] |= np.uint64(1) << np.uint64(sid)
    state = np.zeros(candidate.shape, np.uint8)
    state.ravel()[flat] = np.where(count > 0, 2, 1) if spec['clean_confirmed'] else 3
    family_map = np.full(candidate.shape, -1, np.int32); family_map.ravel()[flat] = labels
    expected = dict(source_membership_bits=bits, observation_count=count, state=state, family_id=family_map,
        family_offsets=offsets, family_equation_ids=family_ids, family_pixel_count=pixels,
        equation_clipped_channels=(values[:, 3:] == 0) | (values[:, 3:] == 255))
    if (any(arrays[key].dtype != value.dtype or arrays[key].shape != value.shape
            or arrays[key].tobytes() != value.tobytes() for key, value in expected.items())
            or not spec['clean_confirmed'] and (len(equations) or visible.any())):
        raise ValueError('source family sets, counts, visibility or grain state differs')
    checks = dict(drawing_id=art, local_shape=spec['local_shape'], screen_shape=spec['screen_shape'], source_ids=ids,
        source_hashes={str(sid): spec['source_hashes'][str(sid)] for sid in ids}, all_expected_originals_verified=True,
        zero_noise_confirmed=spec['clean_confirmed'], zero_noise_provenance=spec['clean_provenance'],
        collection_enabled=spec['clean_confirmed'], source_visibility_evidence_collected=spec['clean_confirmed'],
        candidate_pixels=len(flat), observed_candidate_pixels=int((count > 0).sum()),
        unseen_candidate_pixels=int((count == 0).sum()) if spec['clean_confirmed'] else 0,
        disabled_candidate_pixels=0 if spec['clean_confirmed'] else len(flat), visible_source_occurrences=int(count.sum()),
        distinct_equations=len(equations), families=len(offsets)-1, total_family_equations=len(family_ids),
        candidate_mask_sha256=_array_sha(candidate), **sources.SETTINGS)
    if any(detail[key] != value for key, value in checks.items()):
        raise ValueError('source provenance/count report differs')


def collect_sources(case, spec, canonical):
    ids = tuple(range(49)); roster = {int(sid): art for sid, art in spec['source_roster'].items()}
    if (any(hasattr(case, key) for key in ('truth', 'render', 'background_at')) or tuple(case.source_ids) != ids
            or set(roster) != set(ids) or set(case.drawing_ids) != {'a', 'b'} or set(canonical) != {'a', 'b'}
            or tuple(case.local_shape) != tuple(spec['local_shape']) or tuple(case.screen_shape) != tuple(spec['screen_shape'])
            or set(spec['source_hashes']) != {str(sid) for sid in ids}
            or any(case.drawing_id_at_source(sid) != roster[sid] for sid in ids)):
        raise ValueError('complete source-only original identity and geometry required')
    before = {art: {key: _array_sha(value) for key, value in arrays.items()} for art, arrays in canonical.items()}
    masks = {art: layout(arrays)['candidate_mask'] for art, arrays in canonical.items()}
    stream = sources.SceneStream(case); stream.freeze()
    if {str(sid): value for sid, value in stream.expected.items()} != spec['source_hashes']:
        raise ValueError('original source fingerprint differs')
    result = {}
    for art in ('a', 'b'):
        expected = {sid: spec['source_hashes'][str(sid)] for sid in ids if roster[sid] == art}
        families = collect_clean_display_families(stream(art), tuple(case.local_shape), drawing_id=art,
            expected_fingerprints=expected, candidate_mask=masks[art], zero_noise_confirmed=spec['clean_confirmed'],
            zero_noise_provenance=spec['clean_provenance'], **sources.SETTINGS)
        arrays = families.to_arrays(); neighbors = neighborhood_evidence(arrays, canonical[art], spec['clean_confirmed'])
        if len(neighbors['eligible_seed_family']) > MAX_FAMILIES or neighbors['eligible_seed_family'].sum() > MAX_SCORED_FAMILIES:
            raise ValueError('complete source family population exceeds resource cap; no truncation')
        validate_family_arrays(arrays, families.report, spec, art, masks[art])
        result[art] = arrays, families.report, neighbors
    stream.verify()
    if before != {art: {key: _array_sha(value) for key, value in arrays.items()} for art, arrays in canonical.items()}:
        raise ValueError('canonical arrays changed during source collection')
    return result


def _save_arrays(path, arrays):
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as archive:
        _equal_arrays({key: archive[key] for key in archive.files}, arrays)


def _equal_arrays(actual, expected):
    if (set(actual) != set(expected) or any(actual[key].dtype != value.dtype or actual[key].shape != value.shape
            or actual[key].tobytes() != value.tobytes() for key, value in expected.items())):
        raise ValueError('complete saved evidence arrays differ')


def _read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def collect_case(key, spec, output):
    if key != spec['key']:
        raise ValueError('case differs from all12 frozen contract')
    verify_files(spec['input_bindings'])
    canonical = sources.canonical_arrays(spec)
    result = collect_sources(sources._source_case(spec), spec, canonical)
    output.mkdir(parents=True, exist_ok=False)
    files, summaries = {}, {}
    for art, (families, detail, neighbors) in result.items():
        files[art] = {}
        for role, value in (('families', families), ('neighbors', neighbors)):
            path = output/(role+'-'+art+'.npz'); _save_arrays(path, value)
            files[art][role] = dict(path=path.name, sha256=sha(path))
        path = output/('families-'+art+'.json'); atomic_json(path, detail, exclusive=True)
        files[art]['source_report'] = dict(path=path.name, sha256=sha(path))
        path = output/('canonical-input-'+art+'.npz'); shutil.copyfile(spec['canonical_inputs'][art]['path'], path)
        if sha(path) != spec['canonical_inputs'][art]['sha256']:
            raise ValueError('canonical snapshot differs from unchanged input')
        files[art]['canonical'] = dict(path=path.name, sha256=sha(path))
        summaries[art] = summary(neighbors)
        print(key, art, 'targets', summaries[art]['targets'], 'seed candidates', summaries[art]['seed_candidates'],
            'eligible families', summaries[art]['eligible_seed_families'], flush=True)
    verify_files(spec['input_bindings'])
    path = output/'report.json'
    atomic_json(path, dict(status='complete_source_seed_evidence_before_lp', key=key, spec=spec, policy=POLICY,
        files=files, summaries=summaries, complete_source_passes=3, originals_per_pass=49,
        query_access=False, lp_access=False), exclusive=True)
    return dict(key=key, path=str(path.resolve()), sha256=sha(path))


def verify_source_case(item, spec):
    path = Path(item['path']); bindings = {str(path): item['sha256']}; verify_files(bindings)
    report = read(path)
    if (report['key'] != item['key'] or report['key'] != spec['key'] or report['spec'] != spec or report['policy'] != POLICY
            or report['status'] != 'complete_source_seed_evidence_before_lp' or report['complete_source_passes'] != 3
            or report['originals_per_pass'] != 49 or report['query_access'] is not False or report['lp_access'] is not False
            or set(report['files']) != {'a', 'b'} or set(report['summaries']) != {'a', 'b'}):
        raise ValueError('complete source seed case receipt required')
    canonical = sources.canonical_arrays(spec)
    artifacts = {}
    for art, roles in report['files'].items():
        names = dict(families='families-'+art+'.npz', neighbors='neighbors-'+art+'.npz',
            source_report='families-'+art+'.json', canonical='canonical-input-'+art+'.npz')
        if set(roles) != set(names):
            raise ValueError('complete source evidence roles required')
        for role, name in names.items():
            if roles[role]['path'] != name:
                raise ValueError('source evidence role/artwork identity differs')
            bindings[str(inside(name, path.parent))] = roles[role]['sha256']
        if roles['canonical']['sha256'] != spec['canonical_inputs'][art]['sha256']:
            raise ValueError('canonical snapshot hash differs')
        verify_files(bindings)
        families = _read_arrays(path.parent/names['families'])
        neighbors = _read_arrays(path.parent/names['neighbors'])
        validate_family_arrays(families, read(path.parent/names['source_report']), spec, art, layout(canonical[art])['candidate_mask'])
        expected = neighborhood_evidence(families, canonical[art], spec['clean_confirmed'])
        _equal_arrays(neighbors, expected)
        if summary(expected) != report['summaries'][art]:
            raise ValueError('source target/seed/joint-evidence totals differ')
        if len(expected['eligible_seed_family']) > MAX_FAMILIES or expected['eligible_seed_family'].sum() > MAX_SCORED_FAMILIES:
            raise ValueError('complete saved source population exceeds resource cap')
        artifacts[art] = families, neighbors
    return artifacts, bindings


def freeze_sources(output, design, design_sha, completed):
    validate_pack(completed)
    bindings, summaries = {}, {}
    for key, item in sorted(completed.items()):
        _, files = verify_source_case(item, design['cases'][key])
        bindings = merge_bindings(bindings, files)
        summaries[key] = read(item['path'])['summaries']
    verify_files(design['bindings']); verify_producers(output, design['seed_producers'])
    if sha(output/'suite-design.json') != design_sha:
        raise ValueError('all12 source design changed before source freeze')
    path = output/'all-source-seeds-frozen.json'
    atomic_json(path, dict(status='complete_all12_source_seed_evidence_before_any_lp', policy=POLICY,
        suite_design_sha256=design_sha, cases=completed, summaries=summaries, output_bindings=bindings,
        query_access=False, lp_access=False), exclusive=True)
    return dict(path=str(path.resolve()), sha256=sha(path))


def frozen_sources(item):
    verify_files({item['path']: item['sha256']})
    path = Path(item['path']); report = read(path); validate_pack(report['cases'])
    design_path = path.parent/'suite-design.json'
    verify_files({str(design_path): report['suite_design_sha256']})
    design = read(design_path); validate_pack(design['cases'])
    if (report['status'] != 'complete_all12_source_seed_evidence_before_any_lp' or report['policy'] != POLICY
            or report['query_access'] is not False or report['lp_access'] is not False
            or design['status'] != 'all12_inputs_frozen_before_original_access' or design['policy'] != POLICY
            or set(report['summaries']) != set(report['cases'])):
        raise ValueError('complete all12 source freeze required before any LP')
    verify_producers(path.parent, design['seed_producers'])
    expected = {}
    for key, entry in report['cases'].items():
        case_path = path.parent/'sources'/key/'report.json'
        if entry['key'] != key or entry['path'] != str(case_path.resolve()):
            raise ValueError('source case path differs from global freeze')
        expected[str(case_path.resolve())] = entry['sha256']
        verify_files({str(case_path.resolve()): entry['sha256']})
        case = read(case_path)
        if (case['key'] != key or case['spec'] != design['cases'][key] or case['policy'] != POLICY
                or case['status'] != 'complete_source_seed_evidence_before_lp'
                or case['summaries'] != report['summaries'][key] or set(case['files']) != {'a', 'b'}):
            raise ValueError('source case attached to incomplete global closure')
        for art, roles in case['files'].items():
            names = dict(families='families-'+art+'.npz', neighbors='neighbors-'+art+'.npz',
                source_report='families-'+art+'.json', canonical='canonical-input-'+art+'.npz')
            if set(roles) != set(names): raise ValueError('source artifact closure incomplete')
            for role, name in names.items():
                if roles[role]['path'] != name: raise ValueError('source artifact identity differs')
                expected[str(inside(name, case_path.parent))] = roles[role]['sha256']
    if expected != report['output_bindings']:
        raise ValueError('source global output registry incomplete')
    verify_files(expected)
    return report, design


def _color_rows(families, neighbors, spec, results):
    count = len(neighbors['eligible_seed_family'])
    equation_counts = np.diff(families['family_offsets'])
    if len(results) != count:
        raise ValueError('every source family must retain a color-stage record')
    states = np.zeros(count, np.uint8); lower = np.zeros((count, 3), np.float64); upper = lower.copy()
    singleton = np.zeros(count, bool); rgb8 = np.zeros((count, 3), np.uint8)
    for identity, result in enumerate(results):
        if not neighbors['eligible_seed_family'][identity]:
            if result is not None: raise ValueError('ineligible seed family was scored')
            continue
        if result is None or result['schema'] != 'source_ideal_effective_color_interval_v1':
            raise ValueError('eligible seed family omitted its effective-color result')
        if (result['source_count'] != int(equation_counts[identity])
                or result['clean_provenance'] != spec['clean_provenance'] or result['paint_depth'] != 128
                or result['paint_provenance'] != 'independently reviewed uniform N128 painter applicability; '+spec['paint_applicability_sha256']
                or any(result[key] is not False for key in ('source_contract_verified', 'paint_contract_verified',
                    'stored_native_feasibility_verified', 'coefficients_identified', 'opacity_identified',
                    'palette_completeness_verified', 'native_admission', 'effective_color_is_native_query_rgb'))
                or result['status'] not in COLOR_STATES[1:]):
            raise ValueError('unchanged effective-color conditional result contract required')
        states[identity] = COLOR_STATES.index(result['status'])
        if result['status'] == 'bounded_effective_color':
            lo, hi = np.asarray(result['lower'], np.float64), np.asarray(result['upper'], np.float64)
            if (lo.shape != (3,) or hi.shape != (3,) or not np.isfinite(lo).all() or not np.isfinite(hi).all()
                    or np.any(lo < 0) or np.any(hi > 255) or np.any(lo > hi)
                    or result['continuous_outer_nonempty_verified'] is not True
                    or not 0 <= result['beta_upper'] < 1
                    or result['beta_bounds']['status'] != 'bounded' or result['color_bounds']['status'] != 'bounded'):
                raise ValueError('bounded color requires finite outward intervals and complete phase proofs')
            lower[identity], upper[identity] = lo, hi
            same = bool(np.array_equal(np.rint(lo), np.rint(hi)))
            if result['effective_color_rgb8_singleton'] is not same:
                raise ValueError('effective-color display singleton disagrees with interval')
            if same:
                value = np.rint(lo).astype(np.uint8)
                if not np.array_equal(result['rgb8'], value): raise ValueError('effective-color singleton value differs')
                singleton[identity], rgb8[identity] = True, value
            elif result['rgb8'] is not None: raise ValueError('ambiguous color cannot publish RGB8')
        elif (result['lower'] is not None or result['upper'] is not None or result['rgb8'] is not None
                or result['effective_color_rgb8_singleton'] is not False):
            raise ValueError('undefined or failed color cannot publish an interval')
    slots = neighbors['neighbor_seed_index']; selected = slots >= 0
    seed_ready = np.zeros(len(neighbors['seed_flat']), bool)
    valid = neighbors['seed_reason'] == 5
    seed_ready[valid] = singleton[neighbors['seed_family_id'][valid]]
    edge_ready = np.zeros(slots.shape, bool)
    edge_ready[selected] = seed_ready[slots[selected]]
    edge_ready &= neighbors['relation_reason'] == 6
    ready_count = edge_ready.sum(axis=1, dtype=np.uint8)
    arrays = dict(family_id=np.arange(count, dtype=np.int32), state=states, lower=lower, upper=upper,
        display_singleton=singleton, rgb8=rgb8, seed_display_ready=seed_ready,
        relation_display_ready=edge_ready, target_ready_neighbor_count=ready_count)
    detail = dict(family_states=dict(zip(COLOR_STATES, np.bincount(states, minlength=len(COLOR_STATES)).tolist())),
        display_singleton_families=int(singleton.sum()), eligible_seed_families=int(neighbors['eligible_seed_family'].sum()),
        display_ready_seeds=int(seed_ready.sum()), display_ready_relations=int(edge_ready.sum()),
        target_ready_neighbor_histogram=np.bincount(ready_count, minlength=5).tolist(),
        target_count=len(ready_count), native_admission=False, local_basis_completeness_verified=False)
    return arrays, detail


def color_art(families, neighbors, spec):
    results = []
    for identity, eligible in enumerate(neighbors['eligible_seed_family']):
        if not eligible:
            results.append(None); continue
        start, stop = families['family_offsets'][identity:identity+2]
        rows = families['equation_bits'][families['family_equation_ids'][start:stop]]
        background, image = (np.ascontiguousarray(rows[:, part]).view(np.float32) for part in (slice(0, 3), slice(3, 6)))
        model = SourceEffectiveColor(background, image, spec['clean_confirmed'], spec['clean_provenance'], 128, True,
            'independently reviewed uniform N128 painter applicability; '+spec['paint_applicability_sha256'])
        results.append(_json(model.effective_color()))
    arrays, detail = _color_rows(families, neighbors, spec, results)
    return arrays, dict(detail, records=[dict(family_id=identity, result=result) for identity, result in enumerate(results)])


def score_case(key, spec, frozen, output):
    freeze, _ = frozen_sources(frozen)
    artifacts, _ = verify_source_case(freeze['cases'][key], spec)
    output.mkdir(parents=True, exist_ok=False)
    files, summaries = {}, {}
    for art, (families, neighbors) in artifacts.items():
        arrays, detail = color_art(families, neighbors, spec)
        path = output/('colors-'+art+'.npz'); _save_arrays(path, arrays)
        files[art] = dict(arrays=dict(path=path.name, sha256=sha(path)))
        path = output/('colors-'+art+'.json'); atomic_json(path, detail, exclusive=True)
        files[art]['report'] = dict(path=path.name, sha256=sha(path))
        summaries[art] = {key: value for key, value in detail.items() if key != 'records'}
        print(key, art, 'source color singleton families', detail['display_singleton_families'], flush=True)
    path = output/'report.json'
    atomic_json(path, dict(status='complete_all_source_seed_color_results', key=key, spec=spec, policy=POLICY,
        source_freeze=frozen, files=files, summaries=summaries), exclusive=True)
    return dict(key=key, path=str(path.resolve()), sha256=sha(path))


def verify_color_case(item, spec, frozen):
    freeze, _ = frozen_sources(frozen)
    artifacts, _ = verify_source_case(freeze['cases'][spec['key']], spec)
    path = Path(item['path']); bindings = {str(path): item['sha256']}; verify_files(bindings)
    report = read(path)
    if (report['key'] != item['key'] or report['key'] != spec['key'] or report['spec'] != spec or report['policy'] != POLICY
            or report['source_freeze'] != frozen or report['status'] != 'complete_all_source_seed_color_results'
            or set(report['files']) != {'a', 'b'} or set(report['summaries']) != {'a', 'b'}):
        raise ValueError('complete same-case effective-color result receipt required')
    for art, roles in report['files'].items():
        if set(roles) != {'arrays', 'report'}: raise ValueError('complete color artifact roles required')
        for role, suffix in (('arrays', '.npz'), ('report', '.json')):
            if roles[role]['path'] != 'colors-'+art+suffix: raise ValueError('color artifact identity differs')
            bindings[str(inside(roles[role]['path'], path.parent))] = roles[role]['sha256']
        verify_files(bindings)
        detail = read(path.parent/roles['report']['path'])
        families, neighbors = artifacts[art]
        if [row['family_id'] for row in detail['records']] != list(range(len(neighbors['eligible_seed_family']))):
            raise ValueError('complete ordered family records required')
        arrays, expected = _color_rows(families, neighbors, spec, [row['result'] for row in detail['records']])
        _equal_arrays(_read_arrays(path.parent/roles['arrays']['path']), arrays)
        if expected != report['summaries'][art] or expected != {key: value for key, value in detail.items() if key != 'records'}:
            raise ValueError('complete source-color/basis coverage counts differ')
    return bindings


def run(args):
    output = Path(args.out).resolve()
    if output.exists(): raise ValueError('fresh output required; partial seed evidence is preserved')
    cv2.setNumThreads(1); started = time.monotonic()
    inputs = load_inputs(); validate_pack(inputs['cases']); verify_files(inputs['bindings'])
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[key] != value for key, value in inputs['producers'].items()):
        raise ValueError('accepted source producer changed before original access')
    design = dict(inputs, status='all12_inputs_frozen_before_original_access', policy=POLICY, seed_producers=producers)
    path = output/'suite-design.json'; atomic_json(path, design, exclusive=True); design_sha = sha(path)
    completed = {key: collect_case(key, spec, output/'sources'/key) for key, spec in sorted(inputs['cases'].items())}
    frozen = freeze_sources(output, design, design_sha, completed)
    colors = {key: score_case(key, spec, frozen, output/'colors'/key) for key, spec in sorted(inputs['cases'].items())}
    validate_pack(colors)
    source_report, _ = frozen_sources(frozen)
    bindings = merge_bindings(source_report['output_bindings'], {frozen['path']: frozen['sha256']})
    summaries = {}
    for key, item in colors.items():
        bindings = merge_bindings(bindings, verify_color_case(item, inputs['cases'][key], frozen))
        summaries[key] = read(item['path'])['summaries']
    verify_files(inputs['bindings']); verify_files(bindings); verify_producers(output, producers)
    if sha(output/'suite-design.json') != design_sha: raise ValueError('all12 design changed before completion')
    report = dict(status='complete_all12_source_seed_and_effective_color_census', policy=POLICY,
        source_cases=completed, source_freeze=frozen, source_summaries=source_report['summaries'],
        cases=colors, color_summaries=summaries, output_bindings=bindings, suite_design_sha256=design_sha,
        elapsed_seconds=time.monotonic()-started, query_access=False, native_admission=False)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
