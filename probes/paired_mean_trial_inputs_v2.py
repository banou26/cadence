"""Pinned accepted/source/calibration inputs, without source or score execution.

The inherited accepted loader validates archived accepted arrays. This new
layer reads metadata and original-archive headers only; it never parses the
large validation score documents or decodes original mean arrays.
"""
from collections.abc import Mapping
from copy import deepcopy
import importlib.util
import hashlib
import math
from pathlib import Path

from probes import accepted_identity_inputs as accepted
from probes import collect_paired_mean_sources as source_pack
from probes import fable_grain_calibration as calibration_driver
from probes.moving_context_validation import POLICY as V3_POLICY
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import validate_pack


ROOT = Path(__file__).resolve().parents[1]
SOURCE_REVIEWER = ROOT/'work/regression/source-diagnostics/paired-mean-originals-reviewer-v1'
REVIEWER_NAMES = ('review.py', 'test_review.py', 'PROTOCOL.md')
PROTOCOL = 'probes/paired_mean_trial_inputs_v2_protocol.md'
NEW_PRODUCERS = source_pack.NEW_PRODUCERS | set(calibration_driver.PRODUCERS) | {
    'probes/paired_mean_trial_inputs_v2.py', 'eval/test_paired_mean_trial_inputs_v2.py', PROTOCOL,
    'work/fable/GRAIN_CALIBRATION_PROTOCOL.md',
    *(str((SOURCE_REVIEWER/name).relative_to(ROOT)) for name in REVIEWER_NAMES),
}
ROLES = frozenset(('source_pack', 'source_review', 'source_readiness',
    'calibration', 'calibration_freeze', 'calibration_readiness', 'calibration_protocol'))
V3_PINS = dict(calibration_driver.PINNED)
V3_INDEPENDENT = Path(calibration_driver.INDEPENDENT)/'report.json'
READINESS_CONTROLS = frozenset(('literal_input_and_protocol_pins',
    'full_independent_binding_graph_before_score_and_after', 'all12_case_population_rosters',
    'nonempty_clean_controls_retained_not_selected', 'ordered_group_ids_and_per_group_masses',
    'all_mode_status_counts_and_masses', 'threshold_search_even_partition_only',
    'retrospective_not_independent_validation_claim', 'matched_primary_target_controls',
    'separation_and_insufficient_states_retained', 'integer_columns_and_zero_sample_target_flag',
    'strict_streamed_json_nesting_suffix_and_nonfinite', 'mutation_prevents_publication',
    'final_suite_isolated_fresh_bytecode_cache'))


def _require(value, message):
    if not value:
        raise ValueError(message)


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _absolute(path):
    _require(isinstance(path, str) and Path(path).is_absolute()
        and path == str(Path(path).resolve()), 'canonical absolute artifact path required')
    return Path(path)


def _graph(value, *, relative=False):
    _require(isinstance(value, dict) and value, 'nonempty complete artifact graph required')
    result = {}
    for path, digest in value.items():
        target = (ROOT/path).resolve() if relative else _absolute(path)
        _require(_hash(digest), 'artifact graph requires SHA256 digests')
        result = merge_bindings(result, {str(target): digest})
    return result


def _subset(required, bound, message):
    _require(all(bound.get(path) == digest for path, digest in required.items()), message)


def _bound_read(path, bindings):
    path = Path(path).resolve()
    _require(bindings.get(str(path)) == sha(path), 'missing or changed bound metadata: '+str(path))
    return read(path)


def _pins(value):
    _require(isinstance(value, Mapping) and set(value) == ROLES, 'all seven explicit artifact pin roles required')
    result, graph = {}, {}
    for role, item in value.items():
        _require(isinstance(item, Mapping) and set(item) == {'path', 'sha256'}
            and _hash(item['sha256']), 'each artifact role requires an explicit path and SHA256')
        path = _absolute(item['path'])
        result[role] = dict(path=str(path), sha256=item['sha256'])
        graph = merge_bindings(graph, {str(path): item['sha256']})
    _require(len(graph) == len(ROLES), 'artifact roles must identify distinct files')
    verify_files(graph)
    return result, graph


def _load_reviewer(bindings):
    live = {str(SOURCE_REVIEWER/name): bindings.get(str(SOURCE_REVIEWER/name)) for name in REVIEWER_NAMES}
    _require(all(_hash(digest) for digest in live.values()), 'completed review must bind all original reviewer producers')
    verify_files(live)
    spec = importlib.util.spec_from_file_location('_paired_mean_original_metadata', SOURCE_REVIEWER/'review.py')
    module = importlib.util.module_from_spec(spec)
    code = (SOURCE_REVIEWER/'review.py').read_bytes()
    _require(hashlib.sha256(code).hexdigest() == live[str(SOURCE_REVIEWER/'review.py')],
        'original reviewer source bytes changed before execution')
    exec(compile(code, str(SOURCE_REVIEWER/'review.py'), 'exec'), module.__dict__)
    verify_files(live)
    return module, live


def _sources(inputs, pins, pin_bindings):
    review_path = Path(pins['source_review']['path'])
    review = _bound_read(review_path, pin_bindings)
    _require(review['status'] == 'complete_independent_all12_original_mean_archive_review'
        and type(review['original_count']) is int and review['original_count'] == 588
        and all(review[name] is True for name in ('all12_all49_originals_verified',
            'all24_artwork_archives_verified', 'all_source_pixels_visibility_censor_and_geometry_exact',
            'all_bound_files_unchanged')), 'complete independent all12 source archive proof required')
    validate_pack(review['cases'])
    bound = _graph(review['bindings'])
    verify_files(bound)
    reviewer, live = _load_reviewer(bound)
    pack_path = Path(pins['source_pack']['path'])
    _require(pack_path.name == 'report.json' and review['pack'] == str(pack_path.parent)
        and review['pack_report_sha256'] == pins['source_pack']['sha256']
        and review['policy'] == reviewer.POLICY,
        'independent source review must describe exactly the supplied source pack')
    # Reuse only the existing metadata/header verifier, with the already loaded
    # accepted object. No second accepted load or original replay is performed.
    checked = reviewer.load_inputs(pack_path.parent, pins['source_pack']['sha256'],
        accepted_loader=lambda: inputs, readiness_path=pins['source_readiness']['path'],
        readiness_sha=pins['source_readiness']['sha256'])
    frozen_path = review_path.parent/'inputs-frozen.json'
    frozen = _bound_read(frozen_path, bound)
    snapshots = {str(review_path.parent/'reviewer'/Path(path).name): digest for path, digest in live.items()}
    _require({str(p.resolve()) for p in (review_path.parent/'reviewer').rglob('*') if p.is_file()}
        == set(snapshots), 'complete independent original reviewer snapshot registry required')
    before = merge_bindings(checked['bindings'], live, snapshots)
    _require(frozen['status'] == 'all12_bound_before_any_original'
        and frozen['pack'] == checked['pack'] == review['pack']
        and frozen['pack_report_sha256'] == checked['report_sha256'] == review['pack_report_sha256']
        and frozen['pack_design_sha256'] == checked['design_sha256'] == review['pack_design_sha256']
        and frozen['policy'] == review['policy'] and frozen['cases'] == checked['cases']
        and frozen['resource_plan'] == checked['resource_plan'] == review['resource_plan']
        and frozen['bindings'] == before
        and review['inputs_frozen_sha256'] == bound[str(frozen_path)],
        'complete independently frozen original input graph differs')
    expected = merge_bindings(before, {str(frozen_path): bound[str(frozen_path)]})
    pack_report = _bound_read(pack_path, pin_bindings)
    source_cases = {}
    for key, item in sorted(review['cases'].items()):
        path = review_path.parent/(key+'.json')
        _require(item == dict(path=str(path), sha256=bound.get(str(path)), original_count=49),
            'complete original proof case registry differs')
        proof = _bound_read(path, bound)
        source = checked['cases'][key]['source']
        _require(proof['key'] == key and type(proof['original_count']) is int
            and proof['original_count'] == 49 and set(proof['artworks']) == {'a', 'b'}
            and proof['all_original_pixels_metadata_and_censor_bits_exact'] is True
            and proof['query_target_access'] is False, 'complete original proof metadata differs')
        seen = []
        for art, entry in source['tables'].items():
            actual = proof['artworks'][art]
            _require(actual['source_ids'] == entry['source_ids']
                and actual['array_hashes'] == source['mean_array_hashes'][art]
                and actual['archive_sha256'] == entry['sha256']
                and actual['logical_bytes'] == entry['logical_bytes']
                and actual['outside_known'] is entry['outside_known']
                and actual['outside_provenance'] == entry['outside_provenance']
                and [row['source_id'] for row in actual['originals']] == entry['source_ids'],
                'complete original proof artwork/archive association differs')
            for row in actual['originals']:
                sid = row['source_id']
                _require(type(sid) is int and row['fingerprint'] == source['source_hashes'][str(sid)]
                    and all(type(row[n]) is int and row[n] >= 0 for n in ('visible_pixels', 'censored_pixels'))
                    and row['censored_pixels'] <= row['visible_pixels'] <= entry['local_shape'][0]*entry['local_shape'][1],
                    'original proof row differs')
                seen.append(sid)
        _require(sorted(seen) == list(range(49)), 'original proof dropped or duplicated source IDs')
        expected = merge_bindings(expected, {str(path): item['sha256']})
        source_cases[key] = pack_report['cases'][key]['report']['source_tables']
    _require(bound == expected, 'complete independent original review graph differs')
    producers = _bound_read(pack_path.parent/'suite-design.json', checked['bindings'])['producers']
    producers = merge_bindings(producers, {str(Path(path).relative_to(ROOT)): digest for path, digest in live.items()})
    return source_cases, merge_bindings(bound, pin_bindings), producers


def _calibration_readiness(pins, pin_bindings):
    path = Path(pins['calibration_readiness']['path'])
    receipt = _bound_read(path, pin_bindings)
    _require(receipt['schema'] == 'opus_calibration_driver_independent_readiness_v2'
        and receipt['status'] == 'complete' and receipt['verdict'] == 'no_current_pinned_input_blocker'
        and receipt['findings_blocking_current_pinned_run'] == []
        and all(receipt[name] is False for name in ('actual_population_access', 'native_execution',
            'actual_calibration_execution', 'original_or_query_execution', 'archived_error_array_access'))
        and receipt['declared_input_pins_checked_in_code_not_actual_population'] == V3_PINS
        and set(receipt['controls']) == READINESS_CONTROLS
        and all(value is True for value in receipt['controls'].values()),
        'explicit passing calibration driver readiness required')
    bindings = _graph(receipt['producer_bindings'])
    required = {str(ROOT/name) for name in calibration_driver.PRODUCERS}
    required.add(pins['calibration_protocol']['path'])
    _require(required == set(bindings), 'readiness must bind exactly every calibration producer and protocol')
    _require(bindings[pins['calibration_protocol']['path']] == pins['calibration_protocol']['sha256'],
        'calibration readiness protocol differs')
    own = _graph(receipt['review_bindings'])
    _require(set(own) == {str(path.parent/name) for name in ('test_review.py', 'README.md')},
        'complete calibration readiness review producer registry required')
    snapshot_root = _absolute(receipt['snapshot_root'])
    _require(snapshot_root == path.parent/'reviewed-producers', 'calibration readiness snapshot location differs')
    snapshots = {str(snapshot_root/Path(name).relative_to(ROOT)): digest for name, digest in bindings.items()}
    _require({str(p.resolve()) for p in snapshot_root.rglob('*') if p.is_file()} == set(snapshots),
        'complete calibration readiness snapshot registry required')
    result = merge_bindings(bindings, own, snapshots)
    verify_files(result)
    return result


def _calibration(inputs, pins, pin_bindings, readiness):
    path = Path(pins['calibration']['path'])
    report = _bound_read(path, pin_bindings)
    _require(report['schema'] == 'fable_grain_calibration_v2' and report['status'] == 'complete'
        and report['published'] is True and report['failed_controls'] == []
        and report['nonpublication_reason'] is None and report['candidate_rendered'] is False
        and report['protocol'] == pins['calibration_protocol']['path']
        and report['pinned'] == V3_PINS
        and report['pinned']['protocol'] == pins['calibration_protocol']['sha256'],
        'completed, published and prospectively pinned calibration V2 required')
    expected_controls = {'all_cases_read', 'dependency_graph_unchanged', 'receipt_unchanged',
        'no_training_moment_violations', 'both_thresholds_found'}
    _require(set(report['controls']) == expected_controls
        and all(v is True for v in report['controls'].values()), 'every calibration completion control must pass')
    graph = _graph(report['dependency_graph'])
    _require(report['recheck'] == graph, 'calibration final input graph changed')
    verify_files(graph)
    frozen_path = path.parent/'inputs-frozen.json'
    _require(pins['calibration_freeze']['path'] == str(frozen_path),
        'separately pinned calibration freeze must be the exact sibling inputs-frozen.json')
    frozen = _bound_read(frozen_path, pin_bindings)
    v3 = _absolute(frozen['v3'])
    v3_path = v3/'report.json'
    independent_path = V3_INDEPENDENT
    expected_pins = {str(v3_path): V3_PINS['v3_report'],
        str(independent_path): V3_PINS['independent_receipt'],
        pins['calibration_protocol']['path']: V3_PINS['protocol']}
    _subset(expected_pins, graph, 'complete pinned calibration/V3 roots required')
    independent = _bound_read(independent_path, graph)
    _require(independent['status'] == 'complete' and independent['run'] == str(v3)
        and independent['all_bound_files_unchanged'] is True
        and independent['all_contrasts_byte_exact'] is True
        and independent['no_native_candidate_or_admission_threshold'] is True,
        'complete pinned archived V3 replay required')
    validate_pack(independent['cases'])
    independent_bindings = _graph(independent['bindings'])
    _subset(independent_bindings, graph, 'calibration dropped an independent V3 leaf')
    receipt = report['v3_independent_receipt']
    _require(receipt['sha256'] == V3_PINS['independent_receipt'] and receipt['cases'] == 12
        and receipt['status'] == 'complete' and receipt['bindings'] == independent_bindings
        and receipt['binding_count'] == len(independent_bindings)
        and receipt['all_bound_files_unchanged'] is True and receipt['all_contrasts_byte_exact'] is True
        and frozen['protocol'] == report['protocol'] and frozen['pinned'] == report['pinned']
        and frozen['dependency_graph'] == graph and frozen['v3_independent_receipt'] == receipt,
        'calibration prospective dependency freeze differs')
    live = {str(ROOT/name): readiness[str(ROOT/name)] for name in calibration_driver.PRODUCERS}
    expected_graph = merge_bindings(independent_bindings, expected_pins, live)
    _require(graph == expected_graph, 'calibration complete input/producer graph differs')
    v3_report = _bound_read(v3_path, graph)
    validate_pack(v3_report['cases']); validate_pack(v3_report['population_cases'])
    validate_pack(report['cases'])
    _require(v3_report['status'] == 'complete' and v3_report['policy'] == V3_POLICY
        and v3_report['all12_patterns_frozen_before_any_contrasts'] is True
        and v3_report['native_candidate_rendered'] is False and v3_report['all_bound_files_unchanged'] is True,
        'complete source-only V3 population and score closure required')
    # Numerical replay intentionally excludes temporary execution checkpoints.
    # Their registry is pinned by v3_path; final geometry and contrasts are below.
    for field in ('bindings', 'frozen_files', 'output_files'):
        _subset(_graph(v3_report[field]), independent_bindings, 'V3 replay dropped '+field)
    populations, validations = {}, {}
    grain_groups = grain_mass = even_groups = odd_groups = 0
    for key, row in sorted(inputs['cases'].items()):
        item, scored = v3_report['population_cases'][key], v3_report['cases'][key]
        population_path, validation_path = _absolute(item['path']), _absolute(scored['path'])
        _require(graph.get(str(population_path)) == item['sha256']
            and graph.get(str(validation_path)) == scored['sha256']
            and population_path.parent == validation_path.parent,
            'complete same-case V3 population/validation file association required')
        pop = _bound_read(population_path, graph)
        fit, roster = row[7], row[1]['source_roster']
        _require(pop['status'] == 'all_patterns_and_anchor_geometry_frozen' and pop['key'] == key
            and pop['policy'] == V3_POLICY and pop['spec']['key'] == key
            and pop['source_hashes'] == pop['spec']['source_hashes'] == fit['source_hashes']
            and pop['source_roster'] == [roster[str(i)] for i in range(49)]
            and pop['spec']['fixture_kwargs'] == fit['fixture_kwargs']
            and pop['spec']['condition'] == fit['condition']
            and pop['spec']['outside_known'] == fit['outside_known']
            and [frame['output_index'] for frame in pop['frames']] == list(range(121)),
            'V3 complete original population differs from accepted V26 source contract')
        geometry_path = _absolute(item['geometry_path'])
        _require(graph.get(str(geometry_path)) == item['geometry_sha256'] == pop['geometry']['sha256']
            and (population_path.parent/pop['geometry']['path']).resolve() == geometry_path,
            'bound V3 geometry association differs')
        case = report['cases'][key]
        _require(all(type(g['occurrences']) is int and g['occurrences'] > 0 for g in pop['groups']),
            'positive integer source population masses required')
        count, mass = len(pop['groups']), sum(g['occurrences'] for g in pop['groups'])
        _require(case['case'] == key and case['frames'] == 121
            and all(type(case[n]) is int for n in ('frames', 'groups', 'population_groups',
                'rows_bound', 'eligible', 'occurrences', 'training_moment_violations'))
            and all(case[n] == count for n in ('groups', 'population_groups', 'rows_bound'))
            and case['eligible'] == case['occurrences'] == pop['totals']['eligible'] == mass
            and case['training_moment_violations'] == 0
            and case['feeds_threshold_selection'] is (fit['condition'] == 'grain'),
            'complete calibration case/population counts differ')
        _require(type(independent['cases'][key]['group_count']) is int
            and independent['cases'][key]['group_count'] == count,
            'independent archived review population group count differs')
        if fit['condition'] == 'grain':
            grain_groups += count; grain_mass += mass
            even_groups += (count+1)//2; odd_groups += count//2
        populations[key], validations[key] = (population_path, pop), validation_path
    _require(report['grid'] == list(calibration_driver.GRID)
        and all(type(v) is float for v in report['grid'])
        and all(type(report[name]) is int and report[name] == expected for name, expected in
            (('pack_groups', grain_groups), ('pack_occurrences', grain_mass),
             ('selection_groups', even_groups), ('held_out_groups', odd_groups))),
        'complete grain pack and per-case parity totals or fixed threshold grid differ')
    _require(set(report['thresholds']) == {'conservative', 'permissive'}, 'both frozen policies required')
    policies = {}
    for name, entry in report['thresholds'].items():
        threshold = entry['threshold']
        _require(type(threshold) in (int, float) and math.isfinite(threshold) and 0 < threshold < 4
            and threshold in report['grid']
            and type(entry['required_headroom']) in (int, float)
            and entry['required_headroom'] == (calibration_driver.CONSERVATIVE
                if name == 'conservative' else calibration_driver.PERMISSIVE),
            'finite preselected calibration threshold and fixed headroom required')
        policies[name] = dict(threshold=float(threshold))
    _require(policies['conservative']['threshold'] <= policies['permissive']['threshold'],
        'conservative threshold exceeds permissive threshold')
    bindings = merge_bindings(graph, readiness, pin_bindings, {str(frozen_path): sha(frozen_path)})
    producers = {str(Path(path).relative_to(ROOT)): digest for path, digest in live.items()}
    return populations, validations, report, policies, bindings, producers


def load_trial_inputs(pins, *, accepted_loader=None):
    """Authenticate all12 graphs once; later stages must still freeze decisions.

    Seven role pins are caller-provided immutable path/SHA256 records. No missing
    pin is populated from current disk bytes. Inherited accepted NPZ validation
    remains unchanged and is not a claim that this entire call is array-free.
    """
    fixed, pinned = _pins(pins)
    readiness = _calibration_readiness(fixed, pinned)
    inputs = (accepted_loader or accepted.load_trial_inputs)()
    validate_pack(inputs['cases'])
    _require(set(inputs['references']) == {'v16', 'v21', 'v23', 'v24', 'v25', 'v26'},
        'full independently accepted V26 input chain required')
    source_cases, source_bindings, source_producers = _sources(inputs, fixed, pinned)
    populations, validations, calibration, policies, calibration_bindings, calibration_producers = _calibration(
        inputs, fixed, pinned, readiness)
    producers = merge_bindings(inputs['producers'], source_producers, calibration_producers)
    current = {name: sha(ROOT/name) for name in NEW_PRODUCERS}
    producers = merge_bindings(producers, current)
    bindings = merge_bindings(inputs['bindings'], source_bindings, calibration_bindings,
        {str(ROOT/name): digest for name, digest in producers.items()})
    verify_files(bindings)
    return dict(inputs, source_cases=deepcopy(source_cases), populations=populations,
        validations=validations, calibration=calibration, policies=policies,
        source_pack_report=Path(fixed['source_pack']['path']),
        source_review_report=Path(fixed['source_review']['path']),
        calibration_report=Path(fixed['calibration']['path']), artifact_pins=fixed,
        bindings=bindings, producers=producers)
