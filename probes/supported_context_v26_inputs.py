"""Source-only inputs for a fresh census of the accepted V26 support population.

The two pinned acceptance receipts are trusted for their completed numerical and
media review. This adapter authenticates their source and current-mask metadata;
it does not replay that review or decode native NPZ members. The census leaf must
decode only ``known`` and check its array hash against ``expected_support_sha256``.
V25 canonical archives remain inherited source provenance, not V26 mask inputs.
"""
from copy import deepcopy
from pathlib import Path

from probes import collect_clean_display_families as accepted_sources
from probes import collect_supported_context_population as previous
from probes.audit_v15_scenes import inside
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import validate_pack


ROOT = Path(__file__).resolve().parents[1]
ACCEPTED = ROOT/'work/regression/runs/v26-composite-identity-v1'
INDEPENDENT = ROOT/'work/regression/v26-diagnostics/independent-v1/report.json'
BUCKETS = accepted_sources.BUCKETS
PINS = {
    str(ACCEPTED/'review/report.json'): '57058ebe3ec49824b1db55f9850e2b6384a421c26bba45efbc383351f5b928dd',
    str(INDEPENDENT): '9253b63e6615aec6df8bb4165770efa3da9ce8c962e328ac3453bdc3141386cb',
}
NEW_PRODUCERS = set(previous.NEW_PRODUCERS) | {
    'probes/supported_context_v26_inputs.py', 'eval/test_supported_context_v26_inputs.py'}
POLICY = dict(previous.POLICY, schema='supported_context_v26_population_sizing_v1',
    accepted_revision='V26', v26_support_claim=True,
    fresh_v26_source_memberships=True, reused_v25_query_archives=False,
    support_hash_field='support_sha256', incoming_accepted_support_hash_used=False,
    acceptance_receipts_trusted=True, acceptance_numerical_review_replayed=False,
    input_adapter_native_arrays_decoded=False)
CLOCK = dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _subset(expected, actual, message):
    _require(all(actual.get(name) == digest for name, digest in expected.items()), message)


def _digest(value):
    return (type(value) is str and len(value) == 64
        and all(c in '0123456789abcdef' for c in value))


def load_inputs(accepted=ACCEPTED, independent=INDEPENDENT, buckets=BUCKETS, *,
                pins=PINS, source_loader=None):
    """Return all12 source specs and121 current V26 mask references per case.

    ``source_loader`` is a zero-argument metadata-loader injection for tiny tests.
    The default calls only the established source-only V25 loader. Neither the
    inherited numerical trial loader nor an original/query renderer is invoked.
    File bindings are checked again before returning, including the pinned roots.
    """
    accepted, independent, buckets = (Path(p).resolve() for p in (accepted, independent, buckets))
    inputs = deepcopy((source_loader or accepted_sources.load_inputs)())
    validate_pack(inputs['cases'])
    source_run = Path(inputs['accepted_run']).resolve()
    native_path = accepted/'review/report.json'
    roots = {str(path): pins.get(str(path)) for path in (native_path, independent)}
    _require(all(_digest(value) for value in roots.values()), 'both fixed V26 receipt pins required')
    verify_files(roots)
    native, audit = read(native_path), read(independent)
    validate_pack(native['cases']); validate_pack(audit['cases'])
    _require(native['status'] == audit['status'] == 'complete'
        and native['candidate'] == str(accepted) and native['reference'] == str(source_run/'review')
        and audit['review'] == str(accepted/'review') and audit['reference'] == str(source_run/'review')
        and native['cases_with_regressions'] == [] and native['cases_with_nonexact_additions'] == []
        and audit['quality_passed'] is True and audit['all_added_support_exact'] is True
        and audit['all_bound_files_unchanged'] is True,
        'pinned accepted V26 receipt status or reference differs')
    bindings = merge_bindings(inputs['bindings'], roots)

    def bind(path, expected=None):
        path = Path(path).resolve()
        value = audit['bindings'].get(str(path))
        _require(_digest(value) and (expected is None or value == expected),
            'V26 independent binding absent or different: '+str(path))
        verify_files({str(path): value})
        if str(path) in bindings:
            _require(bindings[str(path)] == value, 'conflicting source and V26 file binding')
        bindings[str(path)] = value
        return path

    def document(path, expected=None):
        return read(bind(path, expected))

    def source_document(path, expected=None):
        path = Path(path).resolve()
        value = inputs['bindings'].get(str(path))
        _require(_digest(value) and (expected is None or value == expected),
            'source-only dependency binding absent or different: '+str(path))
        return document(path, value)

    design_path, marker_path = accepted/'suite-design.json', accepted/'all-sources-replayed.json'
    freeze_path = accepted/'review/audit-inputs-frozen.json'
    design = document(design_path)
    marker = document(marker_path)
    freeze = document(freeze_path, native['audit_inputs_sha256'])
    validate_pack(design['cases']); validate_pack(marker['cases'])
    _require(design['status'] == 'frozen_before_source_replay_or_query'
        and design['cases'] == sorted(inputs['cases'])
        and design['accepted_run'] == str(source_run)
        and design['all_twelve_candidates_fixed_before_target'] is True
        and design['corpus_sha256'] == native['corpus_sha256'] == inputs['corpus_sha256']
        and marker['status'] == 'complete_before_any_query'
        and marker['suite_design_sha256'] == bindings[str(design_path)]
        and marker['all49_originals_all12_cases'] is True
        and type(marker['original_replay_occurrences']) is int
        and marker['original_replay_occurrences'] == 5880
        and freeze['status'] == 'frozen_before_any_query'
        and freeze['all_twelve_sources_replayed'] is True
        and native['policy'] == design['policy'] == marker['policy'] == freeze['policy']
        and design['producers'] == freeze['producers'],
        'V26 prospective source design or complete replay registry differs')
    _subset(inputs['bindings'], design['input_bindings'], 'V26 inherited source dependency differs')
    _subset(inputs['bindings'], freeze['files'], 'V26 source audit dependency differs')
    _subset(inputs['bindings'], audit['bindings'], 'V26 reviewed source dependency differs')
    _subset(inputs['producers'], design['producers'], 'V26 inherited producer bytes differ')
    for name, digest in design['producers'].items():
        bind(inside(name, ROOT), digest)
        bind(inside(name, accepted/'producers'), digest)
    registry_path = buckets/'all-fits-frozen.json'
    registry = source_document(registry_path)
    validate_pack(registry['cases'])
    _require(registry['status'] == 'complete', 'complete source fit registry required')
    source_files = {str(design_path): bindings[str(design_path)],
                    str(marker_path): bindings[str(marker_path)]}
    cases = {}
    for key, spec in sorted(inputs['cases'].items()):
        source_ids = {str(i) for i in range(49)}
        _require(spec['key'] == key and set(spec['source_hashes']) == source_ids
            and all(_digest(value) for value in spec['source_hashes'].values())
            and set(spec['source_roster']) == source_ids
            and set(spec['source_roster'].values()) == {'a', 'b'}
            and type(spec['clean_confirmed']) is bool,
            'complete source fingerprint and artwork roster required')
        fit_item = registry['cases'][key]
        meta_path = inside(fit_item['fit_path'], buckets)
        meta = source_document(meta_path, fit_item['fit_sha256'])
        base_path = Path(meta['base_fit_path']).resolve()
        base = source_document(base_path, meta['base_fit_sha256'])
        exterior = base['outside_known']
        _require(meta['key'] == base['key'] == key
            and meta['fixture_kwargs'] == base['fixture_kwargs'] == spec['fixture_kwargs']
            and base['source_hashes'] == spec['source_hashes']
            and base['local_shape'] == spec['local_shape']
            and base['screen_shape'] == spec['screen_shape']
            and meta['independent_clean_confirmed'] is spec['clean_confirmed']
            and base['contextual_zero_noise_confirmed'] is spec['clean_confirmed']
            and spec['clean_confirmed'] is (base['condition'] == 'clean')
            and spec['clean_provenance'] == (base['contextual_contract_provenance']
                                           if spec['clean_confirmed'] else None)
            and set(exterior) == {'a', 'b'} and all(type(v) is bool for v in exterior.values()),
            'source fixture, geometry, clean or exterior contract differs')
        pre_path = accepted/'source-preflight'/(key+'.json')
        old = source_document(source_run/'source-preflight'/(key+'.json'))
        item = marker['cases'][key]
        pre = document(pre_path, item['sha256'])
        _require(item['path'] == str(pre_path) and item['report'] == pre
            and {k: v for k, v in pre.items() if k != 'elapsed_seconds'}
                == {k: v for k, v in old.items() if k != 'elapsed_seconds'}
            and pre['key'] == key and pre['status'] == 'complete_source_only_replay'
            and pre['query_target_access'] is False and pre['original_frames_per_pass'] == 49
            and pre['inherited_passes'] == 7 and pre['opaque_passes'] == 3
            and pre['source_hashes'] == spec['source_hashes']
            and pre['source_roster'] == spec['source_roster'],
            'V26 preflight differs from pinned complete source-only provenance')
        source_files[str(pre_path)] = item['sha256']
        for name, digest in pre['evidence_bindings'].items():
            _require(design['input_bindings'].get(name) == freeze['files'].get(name) == digest,
                'V26 preflight evidence is outside the frozen source graph')
            bind(name, digest)

        case_path = accepted/'review'/key/'report.json'
        entry = native['cases'][key]
        _require(entry['report_path'] == key+'/report.json'
            and native['verified_output_bindings'].get(str(case_path)) == entry['report_sha256'],
            'native V26 case report association differs')
        report = document(case_path, entry['report_sha256'])
        _require(report['status'] == 'complete' and report['scene_id']+'-'+report['condition'] == key
            and report['corpus_sha256'] == inputs['corpus_sha256']
            and report['fixture_kwargs'] == spec['fixture_kwargs']
            and report['source_hashes'] == spec['source_hashes']
            and report['clock'] == CLOCK and all(type(v) is int for v in report['clock'].values())
            and report['policy'] == native['policy']
            and len(report['frames']) == 121
            and [row['source_id'] for row in report['source_anchors']] == list(range(49))
            and all(type(row['source_id']) is int and row['original_exact'] is True
                    for row in report['source_anchors']),
            'complete native source, fixture or clock association differs')
        replay = report['source_replay']
        _require(replay['status'] == 'exact_source_and_evidence_replay'
            and replay['original_sources'] == 49 and replay['original_passes'] == 3
            and replay['inherited_original_passes'] == 7
            and replay['source_roster_complete'] is True
            and replay['all_original_clocks_and_hashes_verified'] is True
            and replay['query_artwork_access'] is False and replay['target_capability_received'] is False,
            'native source replay summary differs')
        masks = []
        for index, row in enumerate(report['frames']):
            source_id = index*24//60
            translation = row['query_translation']
            _require(type(row['output_index']) is int and row['output_index'] == index
                and type(row['source_id']) is int and row['source_id'] == source_id
                and row['drawing_id'] == spec['source_roster'][str(source_id)]
                and row['coincident_original'] is (index % 5 == 0)
                and isinstance(translation, list) and len(translation) == 2
                and all(type(value) is int for value in translation)
                and _digest(row.get('support_sha256')),
                'V26 frame clock, artwork, position or current support hash differs')
            path = accepted/'review'/key/'maps'/f'{index:05d}.npz'
            mask = row['error_map']
            _require(inside(mask['path'], case_path.parent) == path
                and native['verified_output_bindings'].get(str(path)) == mask['sha256'],
                'native current V26 mask container association differs')
            bind(path, mask['sha256'])
            masks.append(dict(output_index=index, path=str(path), sha256=mask['sha256'],
                array='known', expected_support_sha256=row['support_sha256'], source_id=source_id,
                drawing_id=row['drawing_id'], query_translation=list(translation)))
        cases[key] = dict(spec, outside_known=dict(exterior),
            outside_provenance=str(base_path)+'#outside_known', masks=masks)
    _subset(source_files, freeze['files'], 'V26 source preflight audit binding differs')
    verify_files(bindings)
    return dict(inputs, cases=cases, bindings=bindings, producers=dict(design['producers']),
        accepted_run=str(accepted), accepted_receipts=roots,
        source_accepted_run=str(source_run), source_accepted_receipts=dict(inputs['accepted_receipts']))
