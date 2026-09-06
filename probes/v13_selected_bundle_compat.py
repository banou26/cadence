"""Explicit schema adapter for one reviewed frozen selected-path extractor."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REVIEWED_PRODUCERS = {
    'probes/probe_v13_selected_null_transport.py': 'fb5544b7f258d1ec67258bac7c59c0225876a298170b9552a3234086f3abe524',
    'eval/test_v13_selected_null_transport.py': 'd6d04374edfeccde78407b7e67eba8d51aa273430b201463e228fca705b97888',
    'probes/probe_v12_native_null_transport.py': '61d59c839ba2798fd2503ee526aabccdb15fbebb5f391a3ebfe6b269814f7d09',
}
ADAPTER_PRODUCERS = ('probes/v13_selected_bundle_compat.py', 'eval/test_v13_selected_bundle_compat.py')
FIELD = 'observed_query_residuals_used_for_null_covariance'


def _hash(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _normalized_report(report, original_path, original_hash):
    """Never interpret an unknown missing field as a negative assertion."""
    if (FIELD in report or report.get('status') != 'complete'
            or report.get('selection_role') != 'error-driven source RGB inspection, not independent success evaluation'
            or any(report.get('producers', {}).get(name) != expected for name, expected in REVIEWED_PRODUCERS.items())
            or report.get('observed_query_images_archived_separately') is not True
            or report.get('original_fixed_screen_operator_reapplied_at_translated_null_locations') is not True
            or any(report.get(name) is not False for name in ('alpha_truth_accessed', 'covered_residuals_used_as_noise',
                'fixed_screen_covariance_used_as_path_covariance', 'source_fit_changed'))):
        raise ValueError('only the explicitly reviewed frozen selected-path schema can be adapted')
    normalized = deepcopy(report)
    normalized[FIELD] = False
    normalized['schema_compatibility'] = dict(original_report=str(original_path), original_report_sha256=original_hash,
        added_fields={FIELD: False}, verified_extractor_revisions=REVIEWED_PRODUCERS.copy(),
        original_report_modified=False,
        justification='Reviewed extract_samples guards every raw/control donor or query sample with null_valid; covered query RGB is stored only in separate query_* arrays. sequence_summary receives only raw/corrected controls.',
        default_for_unknown_schema=False)
    return normalized


def validated_metadata(directory):
    """Return copied compatible metadata plus exact original/adapter bindings.

    Callers must preserve ``bound`` in their own new result and recheck it after
    consuming the arrays. Original file names remain relative to ``directory``.
    Neither this function nor its metadata patch performs fitting or writing.
    """
    directory = Path(directory).resolve()
    original = directory/'report.json'
    original_hash = _hash(original)
    report = json.loads(original.read_text())
    normalized = _normalized_report(report, original, original_hash)
    bound = {str(original): original_hash}
    for path_key, hash_key in (('design_file', 'design_sha256'), ('sequences_file', 'sequences_sha256')):
        bound[str(directory/report[path_key])] = report[hash_key]
    for path, expected in bound.items():
        if _hash(path) != expected:
            raise ValueError('selected bundle freeze binding changed')
    design = json.loads((directory/report['design_file']).read_text())
    sequence = json.loads((directory/report['sequences_file']).read_text())
    if (sequence['design_sha256'] != report['design_sha256'] or sequence['files'] != report['files']
            or sequence['source_hashes'] != report['source_hashes']
            or design['original_source_hashes'] != report['source_hashes']
            or design['producers'] != report['producers'] or design['imported_files'] != report['imported_files']
            or design['selection_sha256'] != report['selection_sha256']
            or design['selection_file'] != report['selection_file']):
        raise ValueError('inconsistent selected source-only manifests')
    for name, expected in report['producers'].items():
        bound[str(ROOT/name)] = expected
        bound[str(directory/'producers'/name)] = expected
    bound.update(report['imported_files'])
    for row in report['files'].values():
        bound[str(directory/row['path'])] = row['sha256']
    for path in (Path(report['selection_file']), directory/'source-rgb-selection.json'):
        bound[str(path)] = report['selection_sha256']
    selection = json.loads((directory/'source-rgb-selection.json').read_text())
    if selection != design['requested_probes']:
        raise ValueError('source-RGB selection differs from frozen declaration')
    evidence = selection.get('evidence_files')
    if not isinstance(evidence, dict) or len(evidence) < 2:
        raise ValueError('explicit screenshot and matched-native RGB evidence bindings required')
    bound.update(evidence)
    adapter = {name: _hash(ROOT/name) for name in ADAPTER_PRODUCERS}
    for name, expected in adapter.items():
        bound[str(ROOT/name)] = expected
    for path, expected in bound.items():
        if _hash(path) != expected:
            raise ValueError('selected source, sequence, evidence or producer changed: '+path)
    normalized['schema_compatibility']['adapter_producers'] = adapter
    return normalized, bound
