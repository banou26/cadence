"""Observe inferred unpooled masks and holds in a pinned extractor replay.

The observer calls the original holds_of and returns its exact result object.
It does not replace hold inference, camera pooling or state extraction. A
capture is faithful only if every regenerated output file matches the completed
image-only baseline byte-for-byte. No fixtures, truth or new registration are
evaluated here. Refused and failed baseline cases remain in the all12 roster.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback

import cv2
import numpy as np

from probes import run_source_decomposition_baseline as baseline
from probes import score_source_decomposition_baseline as scorer
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import ROOT, atomic_json, sha, validate_pack


NEW_PRODUCERS = set(scorer.NEW_PRODUCERS) | {
    'probes/capture_source_decomposition_holds.py',
    'eval/test_source_decomposition_hold_capture.py',
}
POLICY = dict(schema='observed_unpooled_source_holds_v1', cases=12, sources_per_case=49,
    original_inputs='existing baseline uint16 PNGs only', extractor_algorithm_unchanged=True,
    observational_hook='holds_of inputs snapshotted; original called; identical returned run object',
    pre_group_hook='layers_from final split marks snapshotted once; original call and return unchanged',
    complete49_pre_group_marks_required=True,
    entries_captured_before_final_pooling=True, holds_inferred_by_pinned_extractor=True,
    masks_inferred_by_pinned_extractor=True, camera_inferred_by_pinned_extractor=True,
    replay_comparison='exact complete relative-path output-file SHA256 registry',
    mismatch_capture_usable=False, failed_and_refused_baseline_cases_retained=True,
    new_pooling_applied=False, fixtures_regenerated=False, truth_accessed=False,
    output_retimed=False, artifact_free_claim=False, workers=1)
STATUSES = ('faithful_capture', 'replay_mismatch', 'replay_failed', 'refused', 'failed')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _token(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _array_sha(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast('B')).hexdigest()


def _context_arrays(boxes, frames, spots):
    _require(isinstance(frames, np.ndarray) and frames.dtype == np.uint16
        and frames.ndim == 4 and frames.shape[0] == 49 and frames.shape[3] == 3,
        'observer requires the original49 uint16 BGR frame stack')
    _require(isinstance(spots, np.ndarray) and spots.shape == (49, 2)
        and spots.dtype == np.float64 and np.isfinite(spots).all(), 'inferred camera spots differ')
    _require(len(boxes) == 49, 'complete inferred envelope roster required')
    arrays = dict(camera_spots=spots.copy(), envelope_boxes=np.full((49, 4), -1, np.int64),
        envelope_present=np.zeros(49, bool))
    height, width = frames.shape[1:3]
    for index, box in enumerate(boxes):
        if box is not None:
            _require(len(box) == 4 and all(type(v) is int for v in box), 'integer envelope box required')
            x0, y0, x1, y1 = box
            _require(0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height, 'envelope box outside source')
            arrays['envelope_boxes'][index] = box
            arrays['envelope_present'][index] = True
    return arrays


def _snapshot(entries, boxes, frames, spots):
    arrays = _context_arrays(boxes, frames, spots)
    _require(len(entries) > 0, 'nonempty inferred layer required')
    height, width = frames.shape[1:3]
    ids, geometry = [], []
    for ordinal, entry in enumerate(entries):
        _require(len(entry) == 6 and all(type(v) is int for v in entry[:5]), 'inferred entry geometry differs')
        sid, x, y, w, h, mask = entry
        _require(0 <= sid < 49 and 0 <= x < x+w <= width and 0 <= y < y+h <= height
            and isinstance(mask, np.ndarray) and mask.dtype == bool and mask.shape == (h, w)
            and mask.any(), 'invalid inferred unpooled entry')
        ids.append(sid)
        geometry.append((x, y, w, h))
        arrays[f'mask_{ordinal:05d}'] = np.array(mask, copy=True, order='C')
    _require(ids == sorted(set(ids)), 'inferred entries must have unique chronological source IDs')
    arrays.update(entry_frame_ids=np.array(ids, np.int64), entry_boxes=np.array(geometry, np.int64))
    return arrays


def _snapshot_final_marks(frames, spots, marks, boxes):
    arrays = _context_arrays(boxes, frames, spots)
    _require(len(marks) == 49, 'all49 final split masks required')
    height, width = frames.shape[1:3]
    packed = np.empty((49, height, (width+7)//8), np.uint8)
    counts = np.empty(49, np.int64)
    for index, mask in enumerate(marks):
        _require(isinstance(mask, np.ndarray) and mask.dtype == bool and mask.shape == (height, width),
            'final split mask must be boolean and match the complete source screen')
        packed[index] = np.packbits(mask, axis=1, bitorder='little')
        counts[index] = np.count_nonzero(mask)
    arrays.update(packed_final_marks=packed, marked_pixels=counts)
    return arrays


def observe_layers(original, output, stages):
    """Observe every final split mark before grouping or size/lifetime filters."""
    output = Path(output)

    def observed(frames, spots, marks, boxes):
        _require(not stages, 'original layers_from must be observed exactly once')
        arrays = _snapshot_final_marks(frames, spots, marks, boxes)
        before = {key: _array_sha(value) for key, value in arrays.items()}
        frame_hash = _array_sha(frames)
        failure, layer_count = None, None
        try:
            result = original(frames, spots, marks, boxes)
            _require(type(result) is list, 'original layers_from must return its layer list')
            layer_count = len(result)
            after = _snapshot_final_marks(frames, spots, marks, boxes)
            _require(before == {key: _array_sha(value) for key, value in after.items()}
                and frame_hash == _array_sha(frames), 'original layers_from mutated source pixels or final split inputs')
            return result
        except BaseException as error:
            failure = dict(type=type(error).__name__, message=str(error))
            raise
        finally:
            path = output/'final-split-marks.npz'
            np.savez_compressed(path, **arrays)
            stages.append(dict(path=str(path), sha256=sha(path),
                status='captured_final_split_masks' if failure is None else 'layer_grouping_failed',
                failure=failure, source_shape=list(frames.shape[1:3]), source_count=49,
                bitorder='little', packing_axis='screen_x', before_grouping_and_size_lifetime_filters=True,
                marked_pixels_by_source=arrays['marked_pixels'].tolist(),
                marked_pixel_occurrences=int(arrays['marked_pixels'].sum()), layer_count=layer_count,
                arrays={name: dict(dtype=str(value.dtype), shape=list(value.shape), sha256=_array_sha(value))
                    for name, value in arrays.items()}, supplied_truth=False))
    return observed


def _save_group(output, ordinal, arrays, runs, shape, failure):
    flat, offsets = [], [0]
    for run in runs:
        flat.extend(run)
        offsets.append(len(flat))
    arrays.update(run_frame_ids=np.array(flat, np.int64), run_offsets=np.array(offsets, np.int64))
    path = output/f'layer-{ordinal:05d}.npz'
    np.savez_compressed(path, **arrays)
    details = {name: dict(dtype=str(value.dtype), shape=list(value.shape), sha256=_array_sha(value))
        for name, value in arrays.items()}
    item = dict(layer_id=ordinal, path=str(path), sha256=sha(path), arrays=details,
        status='captured_inferred_holds' if failure is None else 'holds_failed', failure=failure,
        source_shape=list(shape), source_count=49, entry_count=len(arrays['entry_frame_ids']),
        runs=[list(run) for run in runs], run_count=len(runs), masks_unpooled=True,
        run_ids_inferred=True, supplied_truth=False)
    return item


def observe_holds(original, output, records):
    """Wrap one original function without changing its arguments or return value."""
    output = Path(output)

    def observed(entries, boxes, frames, spots):
        arrays = _snapshot(entries, boxes, frames, spots)
        frame_hash = _array_sha(frames)
        before = {key: _array_sha(value) for key, value in arrays.items()}
        runs, failure = [], None
        try:
            result = original(entries, boxes, frames, spots)
            _require(type(result) is list and all(type(run) is list and run for run in result),
                'original held runs must be nonempty lists')
            runs = [list(run) for run in result]
            flattened = [sid for run in runs for sid in run]
            _require(all(type(sid) is int for sid in flattened)
                and flattened == arrays['entry_frame_ids'].tolist(),
                'original held runs must partition the chronological entries exactly')
            after = _snapshot(entries, boxes, frames, spots)
            _require(before == {key: _array_sha(value) for key, value in after.items()}
                and frame_hash == _array_sha(frames), 'original hold call mutated source pixels or unpooled inputs')
            return result
        except BaseException as error:
            failure = dict(type=type(error).__name__, message=str(error))
            raise
        finally:
            records.append(_save_group(output, len(records)+1, arrays, runs,
                frames.shape[1:3], failure))
    return observed


def _relative_files(files, directory):
    root = Path(directory).resolve()
    result = {}
    for name, digest in files.items():
        path = Path(name).resolve()
        _require(path.is_relative_to(root), 'extractor output is outside the declared destination')
        relative = path.relative_to(root).as_posix()
        _require(relative not in result, 'duplicate relative extractor output')
        result[relative] = digest
    return result


def capture_case(record, output, producer_directory, *, extractor_loader=None):
    """One source-only replay; ordinary extractor failure is an explicit outcome."""
    output, producer_directory = Path(output).resolve(), Path(producer_directory).resolve()
    _require(record['status'] == 'extracted', 'only extracted baseline cases are replayed')
    verify_files(record['files'])
    producer_bindings = {str(producer_directory/name): digest for name, digest in baseline.CLAUDE_PINS.items()}
    verify_files(producer_bindings)
    parent, groups, stage_directory = output/'extractor', output/'groups', output/'pre-group'
    _require(not parent.exists() and not groups.exists() and not stage_directory.exists()
        and not (output/'capture-result.json').exists(),
        'fresh private replay destination required')
    output.mkdir(parents=True, exist_ok=True)
    parent.mkdir()
    groups.mkdir()
    stage_directory.mkdir()
    key = record['key']
    shot = Path(record['inputs'][0]['path']).parent
    _require(shot.name == key and len(record['inputs']) == 49, 'complete case-labelled original shot required')
    log_path = output/'extract.log'
    old_argv, old_threads = sys.argv, cv2.getNumThreads()
    old_modules = {name: sys.modules.get(name) for name in ('extract', 'reconstruct')}
    extract, original_holds, original_layers, original_out = None, None, None, None
    records, stages, failure = [], [], None
    started = time.monotonic()
    try:
        cv2.setNumThreads(1)
        with log_path.open('w') as log, redirect_stdout(log), redirect_stderr(log):
            try:
                extract = (baseline._import_extractor if extractor_loader is None else extractor_loader)(producer_directory)
                original_holds, original_layers, original_out = extract.holds_of, extract.layers_from, extract.OUT
                extract.holds_of = observe_holds(original_holds, groups, records)
                extract.layers_from = observe_layers(original_layers, stage_directory, stages)
                extract.OUT = parent/'unused-output-name'
                sys.argv = [str(extract.__file__), str(shot)]
                extract.main()
            except (Exception, SystemExit) as error:
                failure = dict(type=type(error).__name__, message=str(error))
                traceback.print_exc()
        verify_files(merge_bindings(record['files'], producer_bindings))
        destination = parent/('layers-'+key)
        files = baseline._tree(parent)
        actual = _relative_files(files, destination)
        expected = _relative_files(record['extractor']['output_files'], record['extractor']['output_directory'])
        differences = [dict(path=name, expected_sha256=expected.get(name), actual_sha256=actual.get(name))
            for name in sorted(set(expected) | set(actual)) if expected.get(name) != actual.get(name)]
        association = False
        manifest = destination/'layers.json'
        if failure is None and manifest.is_file():
            try:
                layer_ids = [item['layer'] for item in baseline._read(manifest)['layers']]
                association = layer_ids == [item['layer_id'] for item in records]
            except (KeyError, TypeError, ValueError):
                association = False
        stage = stages[0] if len(stages) == 1 else None
        stage_valid = (stage is not None and stage['status'] == 'captured_final_split_masks'
            and stage['source_count'] == 49 and stage['layer_count'] == len(records))
        faithful = failure is None and not differences and association and stage_valid
        status = 'replay_failed' if failure else 'faithful_capture' if faithful else 'replay_mismatch'
        result = dict(key=key, baseline_status='extracted', status=status, failure=failure,
            baseline_inputs=deepcopy(record['inputs']), baseline_input_report=deepcopy(record['input_report']),
            pre_group_stage=stage, pre_group_capture_valid=stage_valid,
            groups=records, group_count=len(records), run_count=sum(item['run_count'] for item in records),
            replay_output_directory=str(destination), replay_output_files=files,
            expected_relative_outputs=expected, actual_relative_outputs=actual,
            replay_differences=differences, layer_capture_association_matches=association,
            exact_baseline_output_match=not differences, faithful_capture=faithful,
            usable_for_pooling=faithful and bool(records),
            original_holds_calls=len(records), original_layers_from_calls=len(stages),
            extractor_algorithm_unchanged=True, new_pooling_applied=False,
            truth_accessed=False, source_files_unchanged=True,
            log=dict(path=str(log_path), sha256=sha(log_path)),
            producer_bindings=producer_bindings, testing_extractor_loader=extractor_loader is not None,
            runtime=dict(numpy=np.__version__, opencv=cv2.__version__, opencv_threads=1),
            elapsed_seconds=time.monotonic()-started)
        verify_files({item['path']: item['sha256'] for item in records})
        if stage is not None:
            verify_files({stage['path']: stage['sha256']})
        atomic_json(output/'capture-result.json', result, exclusive=True)
        return result
    finally:
        if extract is not None and original_holds is not None:
            extract.holds_of, extract.layers_from, extract.OUT = original_holds, original_layers, original_out
        sys.argv = old_argv
        cv2.setNumThreads(old_threads)
        for name, previous in old_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def _subprocess_case(directory, producers, pin):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with TemporaryDirectory(prefix='cadence-hold-capture-pycache-') as cache:
        env['PYTHONPYCACHEPREFIX'] = cache
        with (directory/'worker-process.log').open('w') as log:
            process = subprocess.run([sys.executable, '-m', 'probes.capture_source_decomposition_holds',
                '--case-input', str(directory/'capture-input.json'), '--case-sha256', pin,
                '--producer-dir', str(producers), '--case-output', str(directory)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    _require(process.returncode == 0, 'capture subprocess exited '+str(process.returncode))
    return baseline._read(directory/'capture-result.json')


def _case(record, output, producers, loader):
    output.mkdir()
    path = output/'capture-input.json'
    atomic_json(path, record, exclusive=True)
    result = dict(key=record['key'], baseline_status=record['status'], status=record['status'],
        groups=[], group_count=0, run_count=0, faithful_capture=False, usable_for_pooling=False,
        pre_group_stage=None, pre_group_capture_valid=False,
        baseline_failure=record['failure'], new_pooling_applied=False, truth_accessed=False)
    if record['status'] == 'extracted':
        try:
            result = (capture_case(record, output, producers, extractor_loader=loader)
                if loader is not None else _subprocess_case(output, producers, sha(path)))
        except Exception as error:
            result.update(status='replay_failed', failure=dict(type=type(error).__name__, message=str(error)))
            with (output/'case-failure.log').open('w') as stream:
                traceback.print_exc(file=stream)
    files = baseline._tree(output)
    for item in result['groups']:
        _require(files.get(item['path']) == item['sha256'], 'captured group changed before case publication')
    stage = result['pre_group_stage']
    if stage is not None:
        _require(files.get(stage['path']) == stage['sha256'], 'pre-group capture changed before case publication')
    result['files'] = files
    report_path = output/'report.json'
    atomic_json(report_path, result, exclusive=True)
    return dict(key=record['key'], path=str(report_path), sha256=sha(report_path),
        status=result['status'], baseline_status=record['status'], group_count=result['group_count'],
        run_count=result['run_count'], usable_for_pooling=result['usable_for_pooling'],
        files=merge_bindings(files, {str(report_path): sha(report_path)}))


def run(baseline_path, output, *, expected_sha256, allow_test_inputs=False, extractor_loader=None):
    """Bind the complete baseline before replay, then freeze every captured case."""
    output = Path(output).resolve()
    _require(not output.exists(), 'fresh all12 hold-capture output required')
    _require(type(allow_test_inputs) is bool, 'explicit boolean testing input flag required')
    inputs = scorer.load_baseline(baseline_path, expected_sha256=expected_sha256, allow_test_inputs=allow_test_inputs)
    token, policy_token = _token(inputs), _token(POLICY)
    output.mkdir(parents=True)
    completed, outputs = {}, {}
    try:
        producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
        _require(all(producers[name] == digest for name, digest in inputs['producers'].items()),
            'baseline producers changed after authentication')
        testing = dict(allow_test_inputs=allow_test_inputs, extractor_loader=extractor_loader is not None,
            baseline=deepcopy(inputs['report']['design']['testing_injections']))
        design = dict(status='all12_baseline_bound_before_inferred_hold_capture', policy=deepcopy(POLICY),
            baseline_path=inputs['path'], baseline_sha256=inputs['sha256'],
            cases=deepcopy(inputs['report']['design']['cases']),
            baseline_outcomes={key: value['status'] for key, value in inputs['cases'].items()},
            input_bindings=inputs['bindings'], producers=producers, testing_injections=testing)
        atomic_json(output/'suite-design.json', design, exclusive=True)
        outputs[str(output/'suite-design.json')] = sha(output/'suite-design.json')
        (output/'cases').mkdir()
        for key, record in inputs['cases'].items():
            verify_producers(output, producers)
            item = _case(record, output/'cases'/key, output/'producers', extractor_loader)
            completed[key] = item
            outputs = merge_bindings(outputs, item['files'])
            atomic_json(output/'progress.json', dict(completed=completed))
            print(key+': '+item['status']+', '+str(item['group_count'])+' inferred layers', flush=True)
        validate_pack(completed)
        _require(_token(inputs) == token and _token(POLICY) == policy_token, 'bound capture metadata changed')
        verify_producers(output, producers)
        verify_files(merge_bindings(inputs['bindings'], outputs))
        counts = dict(cases=12, **{name: sum(item['status'] == name for item in completed.values()) for name in STATUSES},
            baseline_extracted=sum(item['baseline_status'] == 'extracted' for item in completed.values()),
            groups=sum(item['group_count'] for item in completed.values()),
            runs=sum(item['run_count'] for item in completed.values()),
            usable_cases=sum(item['usable_for_pooling'] for item in completed.values()))
        report = dict(status='complete_all12_source_decomposition_hold_capture', policy=deepcopy(POLICY),
            baseline_path=inputs['path'], baseline_sha256=inputs['sha256'], cases=completed, counts=counts,
            all_extracted_cases_faithfully_replayed=counts['faithful_capture'] == counts['baseline_extracted'],
            complete_capture_graph_frozen=True, all_declared_outcomes_retained=True,
            input_bindings=inputs['bindings'], output_bindings=outputs, producers=producers,
            testing_injections=testing, new_pooling_applied=False, truth_accessed=False,
            artifact_free_claim=False)
        atomic_json(output/'report.json', report, exclusive=True)
        return report
    except BaseException as error:
        atomic_json(output/'partial.json', dict(status='incomplete', completed=completed,
            error_type=type(error).__name__, error=str(error)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--baseline-sha256')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--case-input', type=Path)
    parser.add_argument('--case-sha256')
    parser.add_argument('--producer-dir', type=Path)
    parser.add_argument('--case-output', type=Path)
    args = parser.parse_args()
    if args.case_input is not None:
        if (any(value is not None for value in (args.baseline, args.baseline_sha256, args.out))
                or any(value is None for value in (args.case_sha256, args.producer_dir, args.case_output))):
            parser.error('worker mode requires only case input/hash/output and producer directory')
        verify_files({str(args.case_input): args.case_sha256})
        capture_case(baseline._read(args.case_input), args.case_output, args.producer_dir)
        verify_files({str(args.case_input): args.case_sha256})
    else:
        if (any(value is None for value in (args.baseline, args.baseline_sha256, args.out))
                or any(value is not None for value in (args.case_sha256, args.producer_dir, args.case_output))):
            parser.error('suite mode requires only baseline/hash and out')
        run(args.baseline, args.out, expected_sha256=args.baseline_sha256)


if __name__ == '__main__':
    main()
