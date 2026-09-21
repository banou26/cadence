"""Fixed accepted-V24 and original-only opaque evidence for one native trial."""
from pathlib import Path

import numpy as np

from probes import collect_clean_opaque_components as collection
from probes import run_singleton_context_regression as accepted_runner
from probes.accepted_context_stream import prepare_accepted_context
from probes.audit_null_component_regression import same_bytes
from probes.audit_regression import verify_reference
from probes.audit_v15_scenes import inside
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings, producer_bindings
from probes.run_regression import validate_pack


ROOT = Path(__file__).resolve().parents[1]
ACCEPTED = ROOT/'work/regression/runs/v24-singleton-context-v1'
COLLECTION = ROOT/'work/regression/source-diagnostics/clean-opaque-component-prior-v1'
INDEPENDENT = ROOT/'work/regression/v24-diagnostics/independent-v1/report.json'
EXPORTS = ROOT/'work/regression/v24-diagnostics/all-exports-v1/report.json'
PINS = {
    str(ACCEPTED/'review/report.json'): '3ec53e7967c552c37d1be93fce7c5134e6c956561977b8797f8c3d1337de6c14',
    str(INDEPENDENT): '5d4b841528d914455ab208f95767d907c012ba77bad1144296c68114bd7910c4',
    str(EXPORTS): 'f0f0b7595bb8b3deb59e4301629b244a1322ffc6eebf1300f58f7d39444cc56b',
    str(COLLECTION/'report.json'): '0c4723481ea5acaf62078cdfc8c0e23399e98779f78e8c7297922a9ecd92190e',
}


def require_pin(path, pins=PINS):
    path = Path(path).resolve()
    if str(path) not in pins or sha(path) != pins[str(path)]:
        raise ValueError('fixed independently accepted artifact differs: '+str(path))
    return read(path)


def load_trial_inputs():
    """No source construction or query evaluation; verify the entire fixed pack."""
    native = require_pin(ACCEPTED/'review/report.json')
    independent, exports = require_pin(INDEPENDENT), require_pin(EXPORTS)
    source_report = require_pin(COLLECTION/'report.json')
    marker, design, cases, source_bindings = accepted_runner.verify_suite(ACCEPTED)
    validate_pack(cases)
    audit_path = ACCEPTED/'review/audit-inputs-frozen.json'
    audit = read(audit_path)
    if (native['status'] != 'complete' or native['cases_with_regressions']
            or native['cases_with_nonexact_context_additions']
            or native['policy'] != accepted_runner.POLICY
            or native['audit_inputs_sha256'] != sha(audit_path)
            or audit['files'] != source_bindings or audit['producers'] != marker['producers']
            or audit['all_twelve_fits_bound_before_oracle'] is not True
            or audit['video_requested'] is not True
            or independent['review'] != str(ACCEPTED/'review')
            or exports['review'] != str(ACCEPTED/'review')):
        raise ValueError('pinned native acceptance differs from replayed source suite')
    base_cases = {key: (row[6], row[7]) for key, row in cases.items()}
    v21_design = read(Path(design['v21_reference']).parent/'suite-design.json')
    directories = dict(v16=Path(v21_design['reference']), v21=Path(design['v21_reference']),
        v23=Path(design['reference']), v24=ACCEPTED/'review')
    references, reference_bindings = {}, {}
    for stage, directory in directories.items():
        references[stage], bound = verify_reference(directory, base_cases,
            corpus_sha256=design['corpus_sha256'])
        reference_bindings = merge_bindings(reference_bindings, bound)
    required = merge_bindings(source_bindings, reference_bindings, native['verified_output_bindings'],
        {str(audit_path): native['audit_inputs_sha256']})
    if any(independent['bindings'].get(path) != digest for path, digest in required.items()):
        raise ValueError('independent V24 review does not bind the full accepted closure')
    bindings = merge_bindings(required, independent['bindings'], exports['bindings'],
        exports['artifact_bindings'], PINS)
    for item in independent['cases'].values():
        path = inside(item['path'], INDEPENDENT.parent)
        bindings = merge_bindings(bindings, {str(path): item['sha256']})
    frozen_path = INDEPENDENT.parent/'inputs-frozen.json'
    if any(independent['bindings'].get(path) != digest
           for path, digest in read(frozen_path)['bindings'].items()):
        raise ValueError('independent V24 input freeze differs')
    bindings = merge_bindings(bindings, {str(frozen_path): sha(frozen_path)})
    collection_design_path = COLLECTION/'suite-design.json'
    source_design = read(collection_design_path)
    if (source_report['status'] != 'complete' or source_report['policy'] != collection.POLICY
            or source_report['suite_design_sha256'] != sha(collection_design_path)
            or source_design['policy'] != collection.POLICY
            or source_design['input_run'] != design['accepted_run']
            or source_design['corpus_sha256'] != design['corpus_sha256']):
        raise ValueError('opaque evidence is not the fixed compatible source collection')
    validate_pack(source_report['cases'])
    validate_pack(source_design['cases'])
    opaque_outputs = {}
    for key, row in cases.items():
        expected = collection.case_design(key, row[2:])
        if expected != source_design['cases'][key]:
            raise ValueError('opaque source/canonical/art evidence differs from V24')
        opaque_outputs = merge_bindings(opaque_outputs,
            collection.verify_case_outputs(source_report['cases'][key], expected))
    if opaque_outputs != source_report['output_bindings']:
        raise ValueError('opaque evidence output closure differs')
    verify_producers(COLLECTION, source_design['producers'])
    bindings = merge_bindings(bindings, source_design['input_files'], opaque_outputs,
        producer_bindings(COLLECTION, source_design['producers']),
        {str(collection_design_path): sha(collection_design_path)})
    verify_files(bindings)
    return dict(cases=cases, references=references, reference_bindings=reference_bindings,
        bindings=bindings, producers=merge_bindings(marker['producers'], source_design['producers']),
        corpus_sha256=design['corpus_sha256'], opaque_cases=source_report['cases'])


def verify_replayed_opaque(proposals, report_path, report):
    """Compare every source evidence array and helper report, not just proposals."""
    bindings = {str(report_path): sha(report_path)}
    if read(report_path) != report or set(proposals) != {'a', 'b'}:
        raise ValueError('complete same-art replay and immutable collection report required')
    for identity, proposal in proposals.items():
        roles = report['files'][identity]
        evidence = inside(roles['evidence']['path'], report_path.parent)
        detail = inside(roles['report']['path'], report_path.parent)
        bindings = merge_bindings(bindings,
            {str(evidence): roles['evidence']['sha256'], str(detail): roles['report']['sha256']})
        verify_files(bindings)
        arrays = proposal.to_arrays()
        with np.load(evidence, allow_pickle=False) as archived:
            if set(archived.files) != collection.EVIDENCE_FIELDS or set(arrays) != set(archived.files):
                raise ValueError('complete opaque evidence schema differs')
            if any(not same_bytes(arrays[name], archived[name]) for name in arrays):
                raise ValueError('opaque original replay evidence differs')
        if proposal.report != read(detail):
            raise ValueError('opaque original replay report differs')
    verify_files(bindings)
    return bindings


def prepare_trial_case(row, opaque_item):
    """Reproduce inherited seven-pass evidence and opaque three-pass evidence."""
    from eval.regression_fixture import make_regression_case
    report_path = Path(opaque_item['report_path']).resolve()
    verify_files({str(report_path): opaque_item['report_sha256']})
    report = read(report_path)
    expected = collection.case_design(opaque_item['key'], row[2:])
    collection.verify_case_outputs(opaque_item, expected)
    case = make_regression_case(**row[7]['fixture_kwargs'])
    prepared = prepare_accepted_context(row, source_only(case))
    canonical, _ = collection._canonical(row[6], row[7])
    proposals = collection.collect_sources(prepared.source,
        expected_hashes=expected['source_hashes'],
        expected_roster={int(i): art for i, art in expected['source_roster'].items()},
        canonical=canonical, clean_confirmed=expected['clean_confirmed'],
        clean_provenance=expected['clean_provenance'])
    replay_bindings = verify_replayed_opaque(proposals, report_path, report)
    verify_files({str(report_path): opaque_item['report_sha256']})
    return case, prepared, proposals, replay_bindings
