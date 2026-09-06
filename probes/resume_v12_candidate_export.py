"""Resume export of globally frozen v12 candidates without fitting or rewriting them."""
from copy import deepcopy
from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.inverse_drawing import _readonly
from probes.audit_v12_candidate import verify_pair
from probes.probe_hd_occupancy_graph import write_json
from probes.probe_v8_current_fit_residual import ARRAYS, run_case as render_case
from probes.probe_v8_full_input_covariance import _hash_file
from probes.v12_frozen_inputs import import_reference, verify_inputs


EXPORT_PRODUCERS = ('probes/resume_v12_candidate_export.py', 'eval/test_v12_candidate_export_resume.py',
    'probes/audit_v12_candidate.py', 'probes/audit_v11_complexity.py',
    'probes/audit_v11_complexity_materials.py', 'probes/audit_v11_conditioned_grain.py',
    'probes/audit_occupancy_graph.py', 'probes/probe_v8_current_fit_residual.py',
    'probes/v12_frozen_inputs.py', 'probes/probe_hd_occupancy_graph.py',
    'probes/probe_v8_full_input_covariance.py', 'cadence/inverse_drawing.py')


def source_ids_for_runtime(mapping):
    """Normalize canonical JSON decimal keys only; never round or infer IDs."""
    if not isinstance(mapping, dict):
        raise ValueError('source hash dictionary required')
    result = {}
    for key, digest in mapping.items():
        if isinstance(key, str):
            if not key.isascii() or not key.isdecimal() or str(int(key)) != key:
                raise ValueError('canonical nonnegative decimal source IDs required')
            index = int(key)
        elif isinstance(key, (int, np.integer)) and not isinstance(key, (bool, np.bool_)):
            index = int(key)
        else:
            raise ValueError('integer or canonical decimal source IDs required')
        if index in result:
            raise ValueError('source IDs collide after normalization')
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('original SHA256 source fingerprint required')
        result[index] = digest
    if set(result) != set(range(49)):
        raise ValueError('exact all49 original source IDs required')
    return dict(sorted(result.items()))


def load_case(directory, reference, metadata, checked):
    """Import original identity/exterior metadata, then replace all frozen fields."""
    inputs = import_reference(reference)
    drawings = {}
    for identity in ('a', 'b'):
        path = directory/metadata['files'][identity]['path']
        expected = metadata['files'][identity]['sha256']
        if _hash_file(path) != expected:
            raise ValueError('candidate array binding changed')
        with np.load(path, allow_pickle=False) as archive:
            if not set(ARRAYS).issubset(archive.files):
                raise ValueError('complete frozen drawing arrays required')
            values = {key: archive[key] for key in ARRAYS}
        baseline = inputs.baseline[identity]
        report = deepcopy(metadata['drawings'][identity]['drawing'])
        shape = baseline.alpha.shape
        if (report.get('drawing_id') != identity or tuple(report.get('shape', ())) != shape
                or values['alpha'].shape != shape or values['premultiplied'].shape != (*shape, 3)):
            raise ValueError('frozen candidate identity or shape differs from original metadata')
        for key in ('supported', 'observation_count', 'information_ratio'):
            original = getattr(baseline, key)
            if values[key].dtype != original.dtype or not np.array_equal(values[key], original):
                raise ValueError('frozen candidate changed original support metadata')
        drawings[identity] = replace(baseline, report=report,
            **{key: _readonly(values[key]) for key in ARRAYS})
    source_hashes = source_ids_for_runtime(metadata['source_hashes'])
    if source_hashes != source_ids_for_runtime(inputs.binding['source_hashes']):
        raise ValueError('candidate and imported original source hashes differ')
    verify_inputs(inputs)
    files = dict(checked)
    files.update(inputs.imported_files)
    files[str(directory/'fit-frozen.json')] = _hash_file(directory/'fit-frozen.json')
    files.update({str(directory/item['path']): item['sha256'] for item in metadata['files'].values()})
    return inputs.case, drawings, files, source_hashes


def preserve_incomplete_review(directory):
    source = directory/'review'
    if not source.exists():
        return None
    if not source.is_dir() or (source/'report.json').exists() or (source/'render-frozen.json').exists():
        raise ValueError('only an incomplete, non-frozen review can be preserved for export resume')
    destination = directory/'review-failed-source-id-import'
    if destination.exists():
        raise ValueError('failed review preservation destination already exists')
    hashes = {str(path.relative_to(source)): _hash_file(path) for path in source.rglob('*') if path.is_file()}
    source.rename(destination)
    if any(_hash_file(destination/name) != expected for name, expected in hashes.items()):
        raise ValueError('failed review bytes changed while preserving them')
    return dict(path=str(destination), files=hashes, deleted_files=0)


def run(directory, reference, *, video=True, label='ENDPOINT-PRESERVING COLOR PROFILES'):
    directory, reference = Path(directory).resolve(), Path(reference).resolve()
    if (directory/'report.json').exists() or (directory/'export-frozen.json').exists():
        raise ValueError('fresh export binding and absent completed report required')
    metadata, _, checked = verify_pair(directory, reference)
    marker_path = directory/'all-fits-frozen.json'
    original_marker_hash = _hash_file(marker_path)
    marker = json.loads(marker_path.read_text())
    checked[str(marker_path)] = original_marker_hash
    checked[str(reference/'all-fits-frozen.json')] = _hash_file(reference/'all-fits-frozen.json')
    cases = {name: load_case(directory/name, reference/name, metadata[name], checked)
             for name in ('clean', 'grain')}
    producer_names = tuple(dict.fromkeys((*marker['producers'], *EXPORT_PRODUCERS)))
    producers, copies = {}, {}
    for name in producer_names:
        content = (ROOT/name).read_bytes()
        expected = hashlib.sha256(content).hexdigest()
        destination = directory/'export-producers'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as handle:
            handle.write(content)
        producers[name] = expected
        copies[str(destination)] = expected
    preserved = {name: preserve_incomplete_review(directory/name) for name in cases}
    frozen = dict(status='export_bound_before_any_render', fitter_marker_sha256=original_marker_hash,
        fitter_producers=marker['producers'], export_producers=producers,
        export_producer_copies=copies, preserved_failed_reviews=preserved,
        cases={name: dict(files=value[2], source_hashes=value[3]) for name, value in cases.items()},
        runtime_source_key_normalization='canonical decimal JSON keys to exact integer IDs 0..48 only',
        fitting_repeated=False, candidate_arrays_rewritten=False, fitter_marker_rewritten=False,
        label=label, video=bool(video))
    freeze_path = directory/'export-frozen.json'
    write_json(freeze_path, frozen)
    export_hash = _hash_file(freeze_path)
    print(json.dumps(dict(stage='all_existing_candidates_bound_for_export', export_sha256=export_hash)), flush=True)
    cv2.setNumThreads(4)
    reports = {}
    for name, (case, drawings, files, source_hashes) in cases.items():
        runtime_files = dict(files, **copies)
        runtime_files[str(freeze_path)] = export_hash
        binding = dict(directory=str(directory/name), format='frozen-v12-export-resume', label=label,
            files=runtime_files, source_hashes=source_hashes, fitting_source_ids=list(range(49)),
            residual_source_ids=list(range(49)), heldout_source_ids=[],
            outside_known=True, original_fitted_arrays_unchanged=True,
            supplied_context=metadata[name]['supplied_context'])
        result = render_case(case, drawings, binding, directory/name/'review', video=video)
        reports[name] = dict(evaluation=result['evaluation']['summaries'],
            signal_leakage=result['evaluation']['signal_leakage'], totals=result['totals'],
            accepted_pixels=sum(row['accepted_pixels'] for row in metadata[name]['drawings'].values()),
            changed_pixels=sum(row['changed_pixels'] for row in metadata[name]['drawings'].values()),
            review_report=str(directory/name/'review/report.json'),
            review_report_sha256=_hash_file(directory/name/'review/report.json'))
        for path, expected in runtime_files.items():
            if _hash_file(path) != expected:
                raise ValueError('bound candidate, source or export evidence changed')
        print(json.dumps(dict(stage='resumed_case_complete', case=name,
            output_frames=result['output_frames'], output_rate=result['output_rate'])), flush=True)
    for name, expected in producers.items():
        if _hash_file(ROOT/name) != expected or _hash_file(directory/'export-producers'/name) != expected:
            raise ValueError('export producer changed')
    if _hash_file(marker_path) != original_marker_hash or _hash_file(freeze_path) != export_hash:
        raise ValueError('global fitter or export marker changed')
    write_json(directory/'report.json', dict(status='complete', cases=reports, producers=marker['producers'],
        export_producers=producers, export_binding_file=freeze_path.name, export_binding_sha256=export_hash,
        original_fitter_marker_sha256=original_marker_hash, original_fitter_marker_unchanged=True,
        all_candidates_fixed_before_oracle=True, automatic_decomposition=False,
        fitting_repeated=False, candidate_arrays_rewritten=False, export_resumed=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=ROOT/'work/decomposition-v11/complexity-review')
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--label', default='ENDPOINT-PRESERVING COLOR PROFILES')
    args = parser.parse_args()
    run(args.run, args.reference, video=not args.no_video, label=args.label)
