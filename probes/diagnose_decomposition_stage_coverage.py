"""Evaluate captured source-stage coverage after the complete capture is frozen.

Fixture truth is never supplied to extraction, mask grouping, or hold inference.
These are aggregate visible-foreground diagnostics, not object identity tests.
The registration and pooling outputs were not captured separately; differences
between unpooled entries and saved alpha must not be attributed to either one.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from eval.source_decomposition_manifest import load_manifest, verify_manifest
from probes import score_source_decomposition_baseline as scorer
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, sha, validate_pack


STAGES = ('final_split_marks', 'unpooled_entries', 'saved_positive_alpha')
POLICY = dict(schema='source_decomposition_stage_coverage_v1', declared_cases=12,
    original_frames_per_case=49, source_fps=24, stages=list(STAGES),
    full_capture_bound_before_mask_decode_or_truth=True,
    source_identity='fresh requested float32 original and independent uint16 export equality',
    truth_use='positive visible target, front, and their union; evaluation only',
    selection='explicit case keys and original frame IDs, never error or truth based',
    registration_stage_captured=False, pooling_stage_captured=False,
    mask_absence_alone_implies_rgb_error=False, rgb_error_measured=False,
    plate_membership_alone_is_not_a_reconstruction_failure=True,
    transition_counts_are_causal_attribution=False, object_identity_verified=False,
    hidden_plate_recovery_verified=False, retimed=False, artifact_free_claim=False)
NEW_PRODUCERS = {
    'probes/diagnose_decomposition_stage_coverage.py',
    'eval/test_decomposition_stage_coverage.py',
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _token(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _arrays(item):
    """Check bound bytes before decoding, then every declared logical array."""
    verify_files({item['path']: item['sha256']})
    with np.load(item['path'], allow_pickle=False) as archive:
        _require(set(archive.files) == set(item['arrays']), 'capture NPZ array roster differs')
        result = {}
        for name, metadata in item['arrays'].items():
            value = archive[name]
            _require(str(value.dtype) == metadata['dtype'] and list(value.shape) == metadata['shape']
                and _array_sha(value) == metadata['sha256'], 'capture logical array differs: '+name)
            result[name] = value
    verify_files({item['path']: item['sha256']})
    return result


def captured_masks(record, shape, frames):
    """Decode only captured evidence, without a fixture, source pixels, or truth."""
    frames = tuple(frames)
    _require(len(shape) == 2 and all(type(v) is int and v > 0 for v in shape)
        and frames and all(type(sid) is int and 0 <= sid < 49 for sid in frames)
        and list(frames) == sorted(set(frames)), 'valid screen shape and unique original IDs required')
    height, width = shape
    _require(record['status'] == 'faithful_capture' and record['faithful_capture'] is True,
        'stage coverage requires a faithful capture')
    stage = record['pre_group_stage']
    _require(stage['status'] == 'captured_final_split_masks' and stage['source_count'] == 49
        and stage['source_shape'] == list(shape) and stage['bitorder'] == 'little'
        and stage['packing_axis'] == 'screen_x' and stage['supplied_truth'] is False,
        'final split capture contract differs')
    arrays = _arrays(stage)
    packed, counts = arrays['packed_final_marks'], arrays['marked_pixels']
    _require(packed.dtype == np.uint8 and packed.shape == (49, height, (width+7)//8)
        and counts.dtype == np.int64 and counts.shape == (49,), 'packed final split shape/type differs')
    # Count packed bytes without allocating a full49 unpacked screen stack.
    popcount = np.array([int(i).bit_count() for i in range(256)], np.uint8)
    _require(np.array_equal(popcount[packed].sum(axis=(1, 2)), counts)
        and counts.tolist() == stage['marked_pixels_by_source']
        and int(counts.sum()) == stage['marked_pixel_occurrences'], 'final split pixel counts differ')
    if width % 8:
        _require(not np.any(packed[:, :, -1] >> (width % 8)), 'nonzero unused packed mask bits')
    context = {name: arrays[name] for name in ('camera_spots', 'envelope_boxes', 'envelope_present')}
    _require(context['camera_spots'].dtype == np.float64 and context['camera_spots'].shape == (49, 2)
        and np.isfinite(context['camera_spots']).all()
        and context['envelope_boxes'].dtype == np.int64 and context['envelope_boxes'].shape == (49, 4)
        and context['envelope_present'].dtype == bool and context['envelope_present'].shape == (49,),
        'captured context shape/type differs')
    result = {sid: dict(final_split_marks=np.unpackbits(packed[sid], axis=1, count=width,
        bitorder='little').astype(bool), unpooled_entries=np.zeros(shape, bool)) for sid in frames}
    _require(len(record['groups']) == record['group_count'] == stage['layer_count'],
        'group and pre-group layer counts differ')
    for ordinal, group in enumerate(record['groups'], 1):
        _require(group['layer_id'] == ordinal and group['status'] == 'captured_inferred_holds'
            and group['source_shape'] == list(shape) and group['source_count'] == 49
            and group['masks_unpooled'] is True and group['supplied_truth'] is False,
            'unpooled group association differs')
        values = _arrays(group)
        _require(all(np.array_equal(values[name], value) for name, value in context.items()),
            'group camera/envelope context differs from final split capture')
        ids, boxes = values['entry_frame_ids'], values['entry_boxes']
        _require(ids.dtype == np.int64 and ids.ndim == 1 and len(ids) == group['entry_count']
            and ids.tolist() == sorted(set(ids.tolist())) and np.all((ids >= 0) & (ids < 49))
            and boxes.dtype == np.int64 and boxes.shape == (len(ids), 4),
            'unpooled source IDs or boxes differ')
        masks = {name for name in values if name.startswith('mask_')}
        _require(masks == {f'mask_{index:05d}' for index in range(len(ids))},
            'unpooled mask roster differs')
        runs = group['runs']
        _require(group['run_count'] == len(runs) and all(type(run) is list and run for run in runs)
            and [sid for run in runs for sid in run] == ids.tolist(), 'held runs do not partition entries')
        flat = values['run_frame_ids']
        offsets = values['run_offsets']
        _require(flat.dtype == np.int64 and np.array_equal(flat, ids)
            and offsets.dtype == np.int64
            and offsets.tolist() == [0, *np.cumsum([len(run) for run in runs]).tolist()],
            'stored held run arrays differ')
        for index, sid in enumerate(ids.tolist()):
            x, y, w, h = boxes[index].tolist()
            mask = values[f'mask_{index:05d}']
            _require(0 <= x < x+w <= width and 0 <= y < y+h <= height
                and mask.dtype == bool and mask.shape == (h, w) and mask.any(),
                'invalid unpooled mask placement')
            if sid in result:
                result[sid]['unpooled_entries'][y:y+h, x:x+w] |= mask
    return result


def saved_positive_alpha(manifest, frame):
    """Independent integer clipping of saved alpha, without RGB recomposition."""
    _require(type(frame) is int and 0 <= frame < manifest.frames, 'invalid original frame')
    width, height = manifest.size
    result = np.zeros((height, width), bool)
    for layer in manifest.layers:
        placement = layer.placements.get(frame)
        if placement is None:
            continue
        state = layer.states[placement.state]
        h, w = state.shape[:2]
        x0, y0 = max(0, placement.x), max(0, placement.y)
        x1, y1 = min(width, placement.x+w), min(height, placement.y+h)
        if x0 < x1 and y0 < y1:
            alpha = state[y0-placement.y:y1-placement.y, x0-placement.x:x1-placement.x, 3]
            result[y0:y1, x0:x1] |= alpha > 0
    return result


def stage_counts(masks, target_alpha, front_alpha):
    """Keep each stage and both transition directions; masks need not be nested."""
    shape = np.asarray(target_alpha).shape
    _require(len(shape) == 2 and min(shape) > 0, 'nonempty truth screen required')
    for name, alpha in (('target', target_alpha), ('front', front_alpha)):
        _require(isinstance(alpha, np.ndarray) and alpha.shape == shape and alpha.dtype.kind == 'f'
            and np.isfinite(alpha).all() and np.all((alpha >= 0) & (alpha <= 1)),
            name+' truth alpha must be finite [0,1]')
    _require(set(masks) == set(STAGES) and all(isinstance(mask, np.ndarray) and mask.dtype == bool
        and mask.shape == shape for mask in masks.values()), 'complete boolean stage masks required')
    truth = dict(target=(target_alpha > 0) & (front_alpha < 1), front=front_alpha > 0)
    truth['union'] = truth['target'] | truth['front']
    stages = {}
    for name in STAGES:
        mask = masks[name]
        stages[name] = dict(present_pixels=int(mask.sum()),
            present_outside_visible_foreground_pixels=int((mask & ~truth['union']).sum()),
            foreground={slot: dict(visible_pixels=int(visible.sum()),
                covered_pixels=int((visible & mask).sum()), missing_pixels=int((visible & ~mask).sum()))
                for slot, visible in truth.items()})
    transitions = []
    for first, second in zip(STAGES[:-1], STAGES[1:]):
        removed, added = masks[first] & ~masks[second], masks[second] & ~masks[first]
        transitions.append(dict(from_stage=first, to_stage=second,
            removed_pixels=int(removed.sum()), added_pixels=int(added.sum()),
            foreground={slot: dict(removed_pixels=int((visible & removed).sum()),
                added_pixels=int((visible & added).sum())) for slot, visible in truth.items()},
            causal_attribution=False))
    return dict(screen_pixels=int(np.prod(shape)),
        truth_visible_pixels={slot: int(value.sum()) for slot, value in truth.items()},
        target_front_overlap_pixels=int((truth['target'] & truth['front']).sum()),
        stages=stages, transitions=transitions, layer_identity_verified=False,
        saved_transition_includes_unobserved_registration_pooling_state_and_placement_steps=True)


def load_capture(path, *, expected_sha256, allow_test_inputs=False):
    """Use the shared metadata-only authentication boundary, not its pooling code."""
    from probes.trial_captured_hold_pooling import load_inputs
    return load_inputs(path, expected_sha256=expected_sha256, allow_test_inputs=allow_test_inputs)


def _evaluate_case(record, source, frames, factory):
    shape = tuple(source['spec']['fixture_kwargs']['screen_shape'])
    masks = captured_masks(record, shape, frames)
    manifest = load_manifest(source['extractor']['manifest']['path'], expected_frames=49,
        expected_size=(shape[1], shape[0]), expected_shot=source['key'])
    _require(all(source['files'].get(path) == digest for path, digest in manifest.input_bindings.items()),
        'saved alpha decoder used an unbound baseline file')
    # Freeze all observed masks for the requested frames before generating truth.
    for sid in frames:
        masks[sid]['saved_positive_alpha'] = saved_positive_alpha(manifest, sid)
    case = factory(deepcopy(source['spec']))
    _require(tuple(case.source_ids) == tuple(range(49)) and case.source_fps == 24,
        'fresh fixture original source clock differs')
    rows = []
    for sid in frames:
        source_row = source['inputs'][sid]
        scorer._source_pixels(source_row, case.source_observation(sid).image, shape)
        truth = case.truth.layers_at(sid/24)
        metrics = stage_counts(masks[sid], truth.target_alpha, truth.occluder_alpha)
        rows.append(dict(index=sid, time_numerator=sid, time_denominator=24,
            source_preserved=True, source_pixel_sha256=source_row['source_pixel_sha256'],
            stage_mask_sha256={name: _array_sha(mask) for name, mask in masks[sid].items()},
            metrics=metrics))
    verify_manifest(manifest)
    return rows


def run(capture_path, output, *, expected_sha256,
        keys=('coast-grain', 'courtyard-lift-grain'), frames=(48,),
        fixture_factory=None, allow_test_inputs=False):
    """Diagnose an explicit subset while retaining the complete all12 denominator."""
    output = Path(output).resolve()
    _require(not output.exists(), 'fresh stage-coverage output directory required')
    keys, frames = tuple(keys), tuple(frames)
    _require(bool(keys) and all(type(key) is str for key in keys) and len(keys) == len(set(keys)),
        'nonempty unique case keys required')
    _require(bool(frames) and all(type(sid) is int and 0 <= sid < 49 for sid in frames)
        and list(frames) == sorted(set(frames)), 'unique chronological original IDs in [0,48] required')
    _require(type(allow_test_inputs) is bool, 'explicit boolean test-input flag required')
    inputs = load_capture(capture_path, expected_sha256=expected_sha256, allow_test_inputs=allow_test_inputs)
    validate_pack(inputs['cases'])
    _require(set(keys) <= set(inputs['cases']), 'requested case is absent from the bound all12 capture')
    input_token, policy_token = _token(inputs), _token(POLICY)
    from probes.trial_captured_hold_pooling import NEW_PRODUCERS as LOADER_PRODUCERS
    output.mkdir(parents=True)
    old_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    completed = {}
    try:
        producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS | LOADER_PRODUCERS)
        _require(all(producers[name] == digest for name, digest in inputs['producers'].items()),
            'capture producer changed after authentication')
        design = dict(status='all12_capture_and_baseline_bound_before_decode_and_truth',
            policy=deepcopy(POLICY), capture_path=inputs['capture_path'], capture_sha256=inputs['capture_sha256'],
            requested_cases=list(keys), requested_original_ids=list(frames),
            baseline_outcomes={key: case['status'] for key, case in inputs['baseline']['cases'].items()},
            capture_outcomes={key: case['status'] for key, case in inputs['cases'].items()},
            input_bindings=inputs['bindings'], producers=producers,
            testing_injections=dict(fixture_factory=fixture_factory is not None,
                allow_test_inputs=allow_test_inputs, capture=deepcopy(inputs['capture']['testing_injections'])))
        atomic_json(output/'suite-design.json', design, exclusive=True)
        outputs = {str(output/'suite-design.json'): sha(output/'suite-design.json')}
        factory = scorer._default_factory if fixture_factory is None else fixture_factory
        for key, captured in inputs['cases'].items():
            source = inputs['baseline']['cases'][key]
            requested = key in keys
            item = dict(key=key, baseline_status=source['status'], capture_status=captured['status'],
                requested=requested, requested_original_ids=list(frames) if requested else [],
                suite_original_frames=49, status='not_requested', frames=[])
            if source['status'] != 'extracted':
                item.update(status=source['status'], unavailable_reason='baseline_'+source['status'])
            elif requested:
                verify_producers(output, producers)
                item['frames'] = _evaluate_case(captured, source, frames, factory)
                _require([row['index'] for row in item['frames']] == list(frames),
                    'requested original frame accounting differs')
                item['status'] = 'evaluated'
            completed[key] = item
        validate_pack(completed)
        _require(_token(inputs) == input_token and _token(POLICY) == policy_token,
            'bound evaluation metadata changed')
        verify_producers(output, producers)
        verify_files(merge_bindings(inputs['bindings'], outputs))
        counts = dict(declared_cases=12, suite_original_frame_slots=12*49,
            requested_cases=len(keys), requested_original_frame_slots=len(keys)*len(frames),
            evaluated_cases=sum(item['status'] == 'evaluated' for item in completed.values()),
            evaluated_original_frames=sum(len(item['frames']) for item in completed.values()),
            not_requested_extracted_cases=sum(item['status'] == 'not_requested' for item in completed.values()),
            baseline_refused_cases=sum(item['baseline_status'] == 'refused' for item in completed.values()),
            baseline_failed_cases=sum(item['baseline_status'] == 'failed' for item in completed.values()),
            unavailable_requested_original_frames=sum(len(item['requested_original_ids'])
                for item in completed.values() if item['requested'] and item['status'] in ('refused', 'failed')))
        _require(counts['evaluated_original_frames']+counts['unavailable_requested_original_frames']
            == counts['requested_original_frame_slots'], 'requested frame denominator differs')
        report = dict(status='complete_requested_source_stage_coverage_diagnostic', policy=deepcopy(POLICY),
            capture_path=inputs['capture_path'], capture_sha256=inputs['capture_sha256'],
            requested_cases=list(keys), requested_original_ids=list(frames), cases=completed, counts=counts,
            input_bindings=inputs['bindings'], output_bindings=outputs, producers=producers,
            testing_injections=design['testing_injections'], all12_case_outcomes_retained=True,
            all_requested_frames_evaluated=counts['unavailable_requested_original_frames'] == 0,
            full49_all12_truth_evaluation=counts['evaluated_original_frames'] == 588,
            truth_used_only_after_frozen_inference=True,
            inference_rerun=False, pooling_or_registration_causal_claim=False, artifact_free_claim=False)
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
    parser.add_argument('--case', action='append', dest='keys')
    parser.add_argument('--frame', action='append', type=int, dest='frames')
    args = parser.parse_args()
    run(args.capture, args.out, expected_sha256=args.capture_sha256,
        keys=('coast-grain', 'courtyard-lift-grain') if args.keys is None else args.keys,
        frames=(48,) if args.frames is None else args.frames)


if __name__ == '__main__':
    main()
