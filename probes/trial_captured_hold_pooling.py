"""Source-only fixed registration trial on faithfully captured inferred holds.

All12 capture and baseline graphs are authenticated before decoding arrays.
Masks and held runs are the pinned extractor's inferences, not truth. Successful
registration proposes masks only; refusal never substitutes a repaired mask.
Original RGB, saved decomposition states and renderers are untouched.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np

from cadence.held_layer_pooling import HeldObservation, HeldPoolingConfig, pool_held_observations
from probes import capture_source_decomposition_holds as capture
from probes import run_source_decomposition_baseline as baseline
from probes import score_source_decomposition_baseline as scorer
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import ROOT, atomic_json, sha, validate_pack


CONFIG = HeldPoolingConfig()
NEW_PRODUCERS = {'probes/trial_captured_hold_pooling.py', 'eval/test_captured_hold_pooling.py',
    'cadence/held_layer_pooling.py', 'eval/test_held_layer_pooling.py'}
POLICY = dict(schema='captured_held_pooling_trial_v1', cases=12, config=asdict(CONFIG),
    reference='largest unpooled mask; tie earliest source ID',
    source_decode='float32(saved original uint16 BGR) / float32(257)',
    old_union='unchanged camera-coordinate integer-rounded mask union',
    maximum_camera_canvas_screen_multiple=16,
    singletons='unchanged supplied mask; not registered or counted as repaired',
    refusals='retain full run and diagnostics; emit no new mask',
    inference_inputs='saved original pixels plus captured inferred masks and holds only',
    truth_accessed=False, rgb_rewritten=False, new_rendering=False, proposal_only=True,
    grouping_or_artwork_identity_verified=False, artifact_free_claim=False)
RUN_STATUSES = ('pooled_registration_proposal', 'singleton_unchanged', 'registration_refused')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _token(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def load_inputs(capture_report, *, expected_sha256, allow_test_inputs=False):
    """Authenticate complete metadata/files only; no NPZ, PNG, fixture or truth reads."""
    path = Path(capture_report).resolve()
    if path.is_dir():
        path = path/'report.json'
    _require(type(expected_sha256) is str and len(expected_sha256) == 64
        and type(allow_test_inputs) is bool, 'explicit root pin and boolean test-input flag required')
    verify_files({str(path): expected_sha256})
    report, directory = baseline._read(path), path.parent
    _require(report['status'] == 'complete_all12_source_decomposition_hold_capture'
        and report['policy'] == capture.POLICY and report['complete_capture_graph_frozen'] is True
        and report['all_declared_outcomes_retained'] is True
        and report['all_extracted_cases_faithfully_replayed'] is True
        and report['new_pooling_applied'] is False and report['truth_accessed'] is False
        and report['artifact_free_claim'] is False, 'complete faithful all12 capture required; mismatches are unusable')
    original = scorer.load_baseline(report['baseline_path'], expected_sha256=report['baseline_sha256'],
        allow_test_inputs=allow_test_inputs)
    design_path = directory/'suite-design.json'
    design = baseline._read(design_path)
    producers = report['producers']
    testing = report['testing_injections']
    _require(set(testing) == {'allow_test_inputs', 'extractor_loader', 'baseline'}
        and type(testing['allow_test_inputs']) is bool and type(testing['extractor_loader']) is bool
        and testing['baseline'] == original['report']['design']['testing_injections'], 'capture testing provenance differs')
    _require(allow_test_inputs or not (testing['allow_test_inputs'] or testing['extractor_loader']
        or any(testing['baseline'].values())), 'test-injected capture is not native evidence')
    _require(set(producers) == set(original['producers']) | capture.NEW_PRODUCERS
        and all(producers[name] == digest for name, digest in original['producers'].items()),
        'capture producer closure differs from its baseline')
    _require(design == dict(status='all12_baseline_bound_before_inferred_hold_capture', policy=capture.POLICY,
        baseline_path=original['path'], baseline_sha256=original['sha256'],
        cases=original['report']['design']['cases'],
        baseline_outcomes={key: value['status'] for key, value in original['cases'].items()},
        input_bindings=original['bindings'], producers=producers, testing_injections=testing)
        and report['input_bindings'] == original['bindings'], 'capture design or inherited graph differs')
    verify_producers(directory, producers)
    validate_pack(report['cases'])
    cases, outputs = {}, {str(design_path): sha(design_path)}
    for key, source in original['cases'].items():
        item = report['cases'][key]
        case_dir, case_path = directory/'cases'/key, directory/'cases'/key/'report.json'
        _require(item['key'] == key and item['path'] == str(case_path), 'capture case association differs')
        verify_files({str(case_path): item['sha256']})
        case = baseline._read(case_path)
        _require(case['key'] == key and item['baseline_status'] == case['baseline_status'] == source['status']
            and item['status'] == case['status'] and case['new_pooling_applied'] is False
            and case['truth_accessed'] is False, 'capture case outcome/provenance differs')
        files = merge_bindings(case['files'], {str(case_path): item['sha256']})
        _require(files == item['files'] and set(files) == scorer._tree_paths(case_dir)
            and all(Path(name).is_relative_to(case_dir) for name in files), 'exact complete captured case file graph required')
        _require(baseline._read(case_dir/'capture-input.json') == source, 'captured baseline case body differs')
        for name in ('group_count', 'run_count', 'usable_for_pooling'):
            _require(item[name] == case[name], 'capture case summary differs: '+name)
        _require(type(case['groups']) is list and case['group_count'] == len(case['groups'])
            and case['run_count'] == sum(group['run_count'] for group in case['groups']), 'captured group/run counts differ')
        if source['status'] != 'extracted':
            _require(case['status'] == source['status'] and not case['groups']
                and case['pre_group_stage'] is None and case['pre_group_capture_valid'] is False
                and case['faithful_capture'] is False and case['usable_for_pooling'] is False,
                'baseline refusal/failure must remain unprocessed')
        else:
            _require(case['status'] == 'faithful_capture' and case['failure'] is None
                and case['faithful_capture'] is True and case['pre_group_capture_valid'] is True
                and case['usable_for_pooling'] is bool(case['groups'])
                and case['exact_baseline_output_match'] is True and not case['replay_differences']
                and case['layer_capture_association_matches'] is True
                and case['source_files_unchanged'] is True and case['extractor_algorithm_unchanged'] is True
                and case['baseline_inputs'] == source['inputs'] and case['baseline_input_report'] == source['input_report']
                and case['testing_extractor_loader'] == testing['extractor_loader']
                and case['runtime'] == dict(numpy=np.__version__, opencv=cv2.__version__, opencv_threads=1),
                'extracted case is not a faithful source-associated replay')
            _require(baseline._read(case_dir/'capture-result.json') == {k: v for k, v in case.items() if k != 'files'},
                'case report differs from saved capture result')
            destination = case_dir/'extractor'/('layers-'+key)
            expected = capture._relative_files(source['extractor']['output_files'], source['extractor']['output_directory'])
            _require(case['replay_output_directory'] == str(destination)
                and set(case['replay_output_files']) == scorer._tree_paths(case_dir/'extractor')
                and all(files.get(name) == digest for name, digest in case['replay_output_files'].items())
                and case['expected_relative_outputs'] == case['actual_relative_outputs'] == expected
                and capture._relative_files(case['replay_output_files'], destination) == expected,
                'replayed decomposition no longer exactly matches baseline')
            _require(case['producer_bindings'] == {str(directory/'producers'/name): digest
                for name, digest in baseline.CLAUDE_PINS.items()}, 'capture worker producer association differs')
            shape = source['spec']['fixture_kwargs']['screen_shape']
            stage = case['pre_group_stage']
            _require(stage['path'] == str(case_dir/'pre-group/final-split-marks.npz')
                and files.get(stage['path']) == stage['sha256']
                and stage['status'] == 'captured_final_split_masks' and stage['failure'] is None
                and stage['source_count'] == 49 and stage['source_shape'] == shape
                and stage['layer_count'] == len(case['groups']) and stage['bitorder'] == 'little'
                and stage['packing_axis'] == 'screen_x'
                and stage['before_grouping_and_size_lifetime_filters'] is True
                and len(stage['marked_pixels_by_source']) == 49
                and stage['marked_pixel_occurrences'] == sum(stage['marked_pixels_by_source']),
                'complete bound pre-group stage required')
            ids = [group['layer_id'] for group in case['groups']]
            _require(ids == list(range(1, len(ids)+1))
                and ids == [layer['layer'] for layer in baseline._read(destination/'layers.json')['layers']]
                and case['original_holds_calls'] == len(ids) and case['original_layers_from_calls'] == 1,
                'observational call/layer association differs')
            for group in case['groups']:
                _require(group['path'] == str(case_dir/'groups'/f"layer-{group['layer_id']:05d}.npz")
                    and files.get(group['path']) == group['sha256']
                    and group['status'] == 'captured_inferred_holds' and group['failure'] is None
                    and group['source_count'] == 49 and group['source_shape'] == shape
                    and group['masks_unpooled'] is True and group['run_ids_inferred'] is True
                    and group['supplied_truth'] is False and group['run_count'] == len(group['runs'])
                    and all(group['arrays'][name] == stage['arrays'][name]
                        for name in ('camera_spots', 'envelope_boxes', 'envelope_present')),
                    'bound unpooled inferred group contract differs')
        verify_files(files)
        outputs = merge_bindings(outputs, files)
        cases[key] = case
    counts = dict(cases=12, **{name: sum(case['status'] == name for case in cases.values()) for name in capture.STATUSES},
        baseline_extracted=sum(case['baseline_status'] == 'extracted' for case in cases.values()),
        groups=sum(case['group_count'] for case in cases.values()), runs=sum(case['run_count'] for case in cases.values()),
        usable_cases=sum(case['usable_for_pooling'] for case in cases.values()))
    _require(report['counts'] == counts and report['output_bindings'] == outputs,
        'capture aggregate counts or complete output registry differs')
    bindings = merge_bindings(original['bindings'], outputs, {str(path): expected_sha256},
        {str(ROOT/name): digest for name, digest in producers.items()},
        {str(directory/'producers'/name): digest for name, digest in producers.items()})
    verify_files(bindings)
    return dict(capture_path=str(path), capture_sha256=expected_sha256, capture=deepcopy(report),
        cases=cases, baseline=original, bindings=bindings, producers=dict(producers))


def _readonly(value):
    value = np.ascontiguousarray(value)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def _load_group(group):
    verify_files({group['path']: group['sha256']})
    expected = {'camera_spots', 'envelope_boxes', 'envelope_present', 'entry_frame_ids',
        'entry_boxes', 'run_frame_ids', 'run_offsets'} | {f'mask_{i:05d}' for i in range(group['entry_count'])}
    _require(set(group['arrays']) == expected, 'exact captured group array schema required')
    with np.load(group['path'], allow_pickle=False) as archive:
        _require(len(archive.files) == len(expected) and set(archive.files) == expected, 'captured group array population differs')
        arrays = {name: _readonly(archive[name]) for name in archive.files}
    for name, value in arrays.items():
        _require(group['arrays'][name] == dict(dtype=str(value.dtype), shape=list(value.shape),
            sha256=capture._array_sha(value)), 'captured array fingerprint differs: '+name)
    ids, boxes = arrays['entry_frame_ids'], arrays['entry_boxes']
    n, height, width = group['entry_count'], *group['source_shape']
    _require(type(n) is int and n > 0 and ids.dtype == np.int64 and ids.shape == (n,)
        and (ids >= 0).all() and (ids < 49).all() and (np.diff(ids) > 0).all()
        and boxes.dtype == np.int64 and boxes.shape == (n, 4), 'invalid unpooled entry geometry')
    for i, (x, y, w, h) in enumerate(boxes.tolist()):
        mask = arrays[f'mask_{i:05d}']
        _require(0 <= x < x+w <= width and 0 <= y < y+h <= height
            and mask.dtype == bool and mask.shape == (h, w) and mask.any(), 'invalid unpooled mask or box')
    spots = arrays['camera_spots']
    _require(spots.dtype == np.float64 and spots.shape == (49, 2) and np.isfinite(spots).all(), 'invalid camera spots')
    envelopes, present = arrays['envelope_boxes'], arrays['envelope_present']
    _require(envelopes.dtype == np.int64 and envelopes.shape == (49, 4)
        and present.dtype == bool and present.shape == (49,), 'invalid envelope arrays')
    for box, exists in zip(envelopes.tolist(), present.tolist()):
        x0, y0, x1, y1 = box
        _require((0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height) if exists else box == [-1]*4,
            'captured envelope bounds differ')
    offsets, flat = arrays['run_offsets'], arrays['run_frame_ids']
    _require(offsets.dtype == np.int64 and offsets.shape == (group['run_count']+1,)
        and offsets[0] == 0 and offsets[-1] == n and (np.diff(offsets) > 0).all()
        and flat.dtype == np.int64 and np.array_equal(flat, ids), 'held runs do not partition entries')
    runs = [flat[a:b].tolist() for a, b in zip(offsets[:-1], offsets[1:])]
    _require(runs == group['runs'], 'held-run metadata differs from saved arrays')
    verify_files({group['path']: group['sha256']})
    return arrays


def _source(row, shape):
    verify_files({row['path']: row['sha256']})
    image = cv2.imread(row['path'], cv2.IMREAD_UNCHANGED)
    _require(image is not None and image.dtype == np.uint16 and image.shape == (*shape, 3)
        and capture._array_sha(image) == row['encoded_pixel_sha256'], 'original PNG pixel association differs')
    value = image.astype(np.float32)/np.float32(257)
    verify_files({row['path']: row['sha256']})
    return value


def _old_union(entries, spots, shape):
    """The pinned camera-pooling arithmetic, without importing its extractor."""
    placed = [(x+int(round(spots[sid, 0])), y+int(round(spots[sid, 1])))
        for sid, x, y, mask in entries]
    left, top = min(x for x, y in placed), min(y for x, y in placed)
    right = max(x+entry[3].shape[1] for entry, (x, y) in zip(entries, placed))
    bottom = max(y+entry[3].shape[0] for entry, (x, y) in zip(entries, placed))
    _require((bottom-top)*(right-left) <= POLICY['maximum_camera_canvas_screen_multiple']*shape[0]*shape[1],
        'camera-union resource bound exceeded')
    union = np.zeros((bottom-top, right-left), bool)
    for (_, _, _, mask), (x, y) in zip(entries, placed):
        union[y-top:y-top+mask.shape[0], x-left:x-left+mask.shape[1]] |= mask
    packed = np.zeros((len(entries), shape[0], (shape[1]+7)//8), np.uint8)
    occurrences = 0
    for i, (sid, x, y, mask) in enumerate(entries):
        origin = (left-int(round(spots[sid, 0])), top-int(round(spots[sid, 1])))
        x0, y0 = max(0, origin[0]), max(0, origin[1])
        x1, y1 = min(shape[1], origin[0]+union.shape[1]), min(shape[0], origin[1]+union.shape[0])
        screen = np.zeros(shape, bool)
        if x1 > x0 and y1 > y0:
            screen[y0:y1, x0:x1] = union[y0-origin[1]:y1-origin[1], x0-origin[0]:x1-origin[0]]
        if not screen.any():
            screen[y:y+mask.shape[0], x:x+mask.shape[1]] = mask
        occurrences += int(screen.sum())
        packed[i] = np.packbits(screen, axis=1, bitorder='little')
    return union, (left, top), packed, occurrences


def _save_run(output, ordinal, arrays, record):
    path = output/f'run-{ordinal:05d}.npz'
    np.savez_compressed(path, **arrays)
    record.update(path=str(path), sha256=sha(path), arrays={name: dict(dtype=str(value.dtype),
        shape=list(value.shape), sha256=capture._array_sha(value)) for name, value in arrays.items()})
    return record


def _trial_run(group, arrays, run_index, source_rows, output, ordinal):
    ids = group['runs'][run_index]
    lookup = {int(sid): i for i, sid in enumerate(arrays['entry_frame_ids'])}
    entries = [(sid, *arrays['entry_boxes'][lookup[sid], :2].tolist(), arrays[f'mask_{lookup[sid]:05d}']) for sid in ids]
    reference = min(entries, key=lambda entry: (-int(entry[3].sum()), entry[0]))[0]
    shape = tuple(group['source_shape'])
    old, origin, old_packed, old_occurrences = _old_union(entries, arrays['camera_spots'], shape)
    saved = dict(source_ids=np.array(ids, np.int64),
        unpooled_boxes=arrays['entry_boxes'][[lookup[sid] for sid in ids]].copy(),
        camera_spots=arrays['camera_spots'][ids].copy(), old_pooled_mask=old,
        old_pooled_origin=np.array(origin, np.int64), old_projected_packed=old_packed)
    saved.update({f'unpooled_mask_{i:05d}': entry[3].copy() for i, entry in enumerate(entries)})
    record = dict(layer_id=group['layer_id'], inferred_run_index=run_index, source_ids=ids,
        reference_source_id=reference, source_shape=list(shape), bitorder='little',
        input_group=dict(path=group['path'], sha256=group['sha256']),
        source_inputs=[deepcopy(source_rows[sid]) for sid in ids],
        unpooled_pixel_occurrences=sum(int(entry[3].sum()) for entry in entries),
        old_union_pixels=int(old.sum()), old_projected_pixel_occurrences=old_occurrences,
        new_union_pixels=None, new_projected_pixel_occurrences=None, changed_projection_pixels=None,
        registrations=[], proposal_only=True, repaired=False, truth_accessed=False, rgb_rewritten=False,
        grouping_or_artwork_identity_verified=False)
    if len(ids) == 1:
        sid, x, y, mask = entries[0]
        new = mask.copy()
        screen = np.zeros(shape, bool)
        screen[y:y+mask.shape[0], x:x+mask.shape[1]] = mask
        projected = np.packbits(screen, axis=1, bitorder='little')[None]
        saved.update(new_pooled_mask=new, new_pooled_origin=np.zeros(2, np.int64),
            new_projected_packed=projected, reference_origins=np.array([[x, y]], np.int64))
        record['status'] = 'singleton_unchanged'
    else:
        rows = [HeldObservation(sid, _source(source_rows[sid], shape), (x, y), mask) for sid, x, y, mask in entries]
        result = pool_held_observations(rows, reference_frame_id=reference, config=CONFIG)
        record['registration_contract'] = dict(result.contract, config=dict(result.contract['config']))
        record['source_pixel_hashes'] = dict(result.source_hashes)
        for index, item in enumerate(result.registrations):
            row = asdict(item)
            surface = row.pop('rmse_surface')
            if surface is not None:
                name = f'rmse_surface_{index:05d}'
                saved[name] = surface
                row['rmse_surface_array'] = name
            record['registrations'].append(row)
        if result.status == 'refused':
            record['status'] = 'registration_refused'
            return _save_run(output, ordinal, saved, record)
        _require(result.status == 'pooled_registration_proposal', 'unexpected fixed registration result')
        projected = np.empty_like(old_packed)
        for i, sid in enumerate(ids):
            projected[i] = np.packbits(result.projected_masks[sid], axis=1, bitorder='little')
        new = result.pooled_mask
        saved.update(new_pooled_mask=new, new_pooled_origin=np.array(result.pooled_origin, np.int64),
            new_projected_packed=projected,
            reference_origins=np.array([item.reference_origin for item in result.registrations], np.int64))
        record['status'] = result.status
    record.update(new_union_pixels=int(new.sum()),
        new_projected_pixel_occurrences=int(np.unpackbits(projected, axis=2, count=shape[1], bitorder='little').sum()),
        changed_projection_pixels=int(np.unpackbits(projected ^ old_packed, axis=2, count=shape[1], bitorder='little').sum()))
    return _save_run(output, ordinal, saved, record)


def _case(key, case, source_case, output):
    output.mkdir()
    runs = []
    if case['baseline_status'] == 'extracted':
        for group in case['groups']:
            arrays = _load_group(group)
            for run_index in range(group['run_count']):
                runs.append(_trial_run(group, arrays, run_index, source_case['inputs'], output, len(runs)))
    verify_files({row['path']: row['sha256'] for row in runs})
    counts = dict(runs=len(runs), **{name: sum(row['status'] == name for row in runs) for name in RUN_STATUSES},
        source_occurrences=sum(len(row['source_ids']) for row in runs),
        unpooled_pixel_occurrences=sum(row['unpooled_pixel_occurrences'] for row in runs))
    _require(len(runs) == case['run_count'], 'inferred run population was dropped')
    report = dict(key=key, status='trial_complete' if case['baseline_status'] == 'extracted' else case['baseline_status'],
        baseline_status=case['baseline_status'], runs=runs, counts=counts, policy=deepcopy(POLICY),
        source_shape=source_case['spec']['fixture_kwargs']['screen_shape'],
        no_new_masks_for_refused_runs=True, truth_accessed=False, rgb_rewritten=False)
    path = output/'report.json'
    atomic_json(path, report, exclusive=True)
    return dict(key=key, path=str(path), sha256=sha(path), status=report['status'], counts=counts,
        files=baseline._tree(output))


def run(capture_report, output, *, expected_sha256, allow_test_inputs=False):
    output = Path(output).resolve()
    _require(not output.exists(), 'fresh captured-hold pooling output required')
    inputs = load_inputs(capture_report, expected_sha256=expected_sha256, allow_test_inputs=allow_test_inputs)
    token, policy_token = _token(inputs), _token(POLICY)
    output.mkdir(parents=True)
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    completed, outputs = {}, {}
    try:
        producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
        _require(all(producers[name] == digest for name, digest in inputs['producers'].items()), 'capture producer changed')
        design = dict(status='complete_capture_bound_before_pooling', policy=deepcopy(POLICY),
            capture_path=inputs['capture_path'], capture_sha256=inputs['capture_sha256'],
            cases=list(inputs['cases']), input_bindings=inputs['bindings'], producers=producers,
            testing_injections=dict(allow_test_inputs=allow_test_inputs,
                capture=inputs['capture']['testing_injections']))
        atomic_json(output/'suite-design.json', design, exclusive=True)
        outputs[str(output/'suite-design.json')] = sha(output/'suite-design.json')
        (output/'cases').mkdir()
        for key, case in inputs['cases'].items():
            verify_producers(output, producers)
            item = _case(key, case, inputs['baseline']['cases'][key], output/'cases'/key)
            completed[key] = item
            outputs = merge_bindings(outputs, item['files'])
            atomic_json(output/'progress.json', dict(completed=completed))
            print(key+': '+item['status']+', '+str(item['counts']['runs'])+' inferred runs', flush=True)
        validate_pack(completed)
        _require(_token(inputs) == token and _token(POLICY) == policy_token and asdict(CONFIG) == POLICY['config'],
            'trial inputs or fixed matching policy changed')
        verify_producers(output, producers)
        verify_files(merge_bindings(inputs['bindings'], outputs))
        totals = {name: sum(item['counts'][name] for item in completed.values())
            for name in next(iter(completed.values()))['counts']}
        _require(totals['runs'] == inputs['capture']['counts']['runs'], 'full captured-run denominator differs')
        report = dict(status='complete_all12_captured_hold_pooling_trial', policy=deepcopy(POLICY), cases=completed,
            counts=dict(cases=12, expected_original_frames=12*49, **totals), all_inferred_runs_retained=True,
            case_outcomes={name: sum(item['status'] == name for item in completed.values())
                for name in ('trial_complete', 'refused', 'failed')},
            input_bindings=inputs['bindings'], output_bindings=outputs, producers=producers,
            capture_path=inputs['capture_path'], capture_sha256=inputs['capture_sha256'],
            testing_injections=design['testing_injections'], proposal_only=True, truth_accessed=False,
            rgb_rewritten=False, new_rendering=False, artifact_free_claim=False)
        atomic_json(output/'report.json', report, exclusive=True)
        return report
    except BaseException as error:
        atomic_json(output/'partial.json', dict(status='incomplete', completed=completed,
            error_type=type(error).__name__, error=str(error)))
        raise
    finally:
        cv2.setNumThreads(old_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--capture-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.capture, args.out, expected_sha256=args.capture_sha256)


if __name__ == '__main__':
    main()
