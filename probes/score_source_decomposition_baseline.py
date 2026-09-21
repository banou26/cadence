"""Evaluate every saved source decomposition outcome, after its all-case freeze.

The independent PNG recomposer never calls the extractor. Fixture truth is used
only for visible coverage diagnostics after the whole extraction graph is bound.
This is original-frame evaluation, not retiming or object-identity validation.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from eval.source_decomposition_manifest import load_manifest, recompose_frame, verify_manifest
from eval.source_decomposition_metrics import aggregate, frame_metrics
from probes import run_source_decomposition_baseline as baseline
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import ROOT, atomic_json, sha, specs, validate_pack


NEW_PRODUCERS = {
    'probes/score_source_decomposition_baseline.py', 'eval/test_source_decomposition_evaluation.py',
    'eval/source_decomposition_manifest.py', 'eval/test_source_decomposition_manifest.py',
    'eval/source_decomposition_metrics.py', 'eval/test_source_decomposition_metrics.py',
}
POLICY = dict(schema='independent_source_decomposition_evaluation_v1', cases=12,
    original_frames_per_case=49, source_fps=24,
    complete_extraction_graph_before_any_truth=True,
    source_identity='exact fresh float32 bytes and round(float64(original)*257) uint16 pixels',
    rgb_reference='saved original uint16 BGR divided by257 in float64',
    truth_use='visible target/front alpha union only, after frozen extraction',
    sampling_support='geometric full remapped plate coverage or an opaque covering sprite',
    refused_failed_malformed_and_source_failures_retained=True,
    output_retimed=False, per_object_identity_verified=False,
    hidden_plate_recovery_verified=False, artifact_free_claim=False)
OUTCOMES = ('evaluated', 'refused', 'failed', 'malformed', 'source_preservation_failed', 'evaluation_failed')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _token(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _read(path):
    return json.loads(Path(path).read_text())


def _pixel_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _tree_paths(directory):
    directory = Path(directory)
    result = set()
    for path in directory.rglob('*'):
        _require(not path.is_symlink(), 'symlink in baseline file graph')
        if path.is_file():
            result.add(str(path))
    return result


def _default_factory(spec):
    from eval.regression_fixture import make_regression_case
    return make_regression_case(**spec['fixture_kwargs'])


def load_baseline(path, *, expected_sha256, allow_test_inputs=False):
    """Authenticate all12 metadata and file graphs without opening fixture truth."""
    path = Path(path).resolve()
    if path.is_dir():
        path = path / 'report.json'
    _require(isinstance(expected_sha256, str) and len(expected_sha256) == 64,
        'explicit baseline root SHA256 required')
    verify_files({str(path): expected_sha256})
    report, directory = _read(path), path.parent
    _require(report['status'] == 'complete_all12_source_decomposition_baseline'
        and report['all_declared_cases_attempted'] is True
        and report['truth_evaluated'] is False and report['output_retimed'] is False
        and report['artifact_free_claim'] is False, 'complete unscored all12 baseline required')
    design = report['design']
    design_path = directory / 'suite-design.json'
    _require(design == _read(design_path)
        and design['status'] == 'all12_specs_and_code_fixed_before_extraction'
        and design['policy'] == baseline.POLICY
        and design['runtime'] == dict(numpy=np.__version__, opencv=cv2.__version__),
        'baseline design, policy or runtime differs')
    injections = design['testing_injections']
    _require(set(injections) == {'source_factory', 'worker', 'spec_factory'}
        and all(type(v) is bool for v in injections.values()), 'explicit baseline injection flags required')
    _require(allow_test_inputs or not any(injections.values()), 'test-injected baseline is not native evidence')
    declared = design['cases']
    _require(type(declared) is list and len(declared) == 12, 'all12 declarations required')
    validate_pack([item['key'] for item in declared])
    validate_pack(report['cases'])
    if not injections['spec_factory']:
        _require(declared == specs(), 'native case declarations differ from the unchanged corpus')
    producers = report['producers']
    _require(set(producers) == set(baseline.PRODUCERS) and producers == design['producers']
        and report['claude_producer_pins'] == design['claude_producer_pins'] == baseline.CLAUDE_PINS
        and all(producers.get(name) == digest for name, digest in baseline.CLAUDE_PINS.items()),
        'baseline producer closure or unchanged extractor pin differs')
    verify_producers(directory, producers)
    outputs = {str(design_path): sha(design_path)}
    cases = {}
    for spec in declared:
        key = spec['key']
        shape = spec['fixture_kwargs']['screen_shape']
        _require(type(shape) is list and len(shape) == 2
            and all(type(v) is int and 1 <= v <= 4096 for v in shape), 'invalid declared screen shape')
        case_dir = directory / 'cases' / key
        item = report['cases'][key]
        case_path = case_dir / 'report.json'
        _require(item['key'] == key and item['path'] == str(case_path), 'case report association differs')
        verify_files({str(case_path): item['sha256']})
        case = _read(case_path)
        _require(case['key'] == key and case['spec'] == spec
            and case['status'] == item['status'] and case['status'] in ('extracted', 'refused', 'failed')
            and case['counts'] == item['counts']
            and case['truth_evaluated'] is False and case['output_retimed'] is False
            and case['artifact_free_claim'] is False, 'case metadata association differs')
        files = merge_bindings(case['files'], {str(case_path): item['sha256']})
        _require(files == item['files'] and set(files) == _tree_paths(case_dir)
            and all(Path(name).is_relative_to(case_dir) for name in files), 'exact complete case file graph required')
        rows = case['inputs']
        _require(type(rows) is list and len(rows) <= 49
            and case['counts'] == dict(original_inputs=len(rows), expected_original_inputs=49),
            'complete or explicitly failed source-export population required')
        for index, row in enumerate(rows):
            source_path = case_dir / 'input' / key / f'f{index:05d}.png'
            _require(type(row['index']) is int and row['index'] == index
                and row['time_numerator'] == index and row['time_denominator'] == 24
                and row['path'] == str(source_path) and files.get(str(source_path)) == row['sha256']
                and row['shape'] == [*shape, 3] and row['dtype'] == 'uint16'
                and 0 <= row['maximum_quantization_error_codes'] <= 1/514+1e-13,
                'source clock, shape, path or quantization association differs')
        input_item = case['input_report']
        if input_item is not None:
            input_path = case_dir / 'input-report.json'
            _require(input_item['path'] == str(input_path)
                and files.get(str(input_path)) == input_item['sha256'], 'input report association differs')
            source_report = _read(input_path)
            _require(len(rows) == 49 and source_report == dict(
                status='complete_image_only_original_inputs', key=key, source_frames=49,
                source_fps=24, image_shape=[*shape, 3], inputs=rows,
                original_quantization=baseline.POLICY['original_quantization']),
                'source input report body differs')
            _require(_tree_paths(case_dir/'input') == {row['path'] for row in rows},
                'source input directory contains an undeclared file')
        extractor = case['extractor']
        if case['status'] in ('extracted', 'refused'):
            _require(len(rows) == 49 and input_item is not None and extractor is not None,
                'successful worker outcome requires all49 source inputs')
            destination = case_dir / 'extractor' / ('layers-'+key)
            _require(extractor['key'] == key and extractor['status'] == case['status']
                and extractor['input_sha256'] == input_item['sha256']
                and extractor['truth_or_scorer_invoked'] is False
                and extractor['output_directory'] == str(destination)
                and extractor['claude_producer_bindings'] == {
                    str(directory/'producers'/name): digest for name, digest in baseline.CLAUDE_PINS.items()}
                and extractor['runtime'] == dict(numpy=np.__version__, opencv=cv2.__version__, opencv_threads=1),
                'extractor result case/input/producer association differs')
            _require(set(extractor['output_files']) == _tree_paths(case_dir/'extractor')
                and all(files.get(name) == digest for name, digest in extractor['output_files'].items()),
                'extractor output graph is incomplete')
            log = extractor['log']
            _require(log['path'] == str(case_dir/'extract.log') and files.get(log['path']) == log['sha256'],
                'extractor log association differs')
            manifest = extractor['manifest']
            if case['status'] == 'extracted':
                _require(manifest is not None and manifest['path'] == str(destination/'layers.json')
                    and files.get(manifest['path']) == manifest['sha256'], 'extracted manifest association differs')
            else:
                _require(manifest is None and str(destination/'layers.json') not in files,
                    'refused case unexpectedly has an extracted manifest')
            worker_path = case_dir/'worker-result.json'
            _require(str(worker_path) in files and _read(worker_path) == extractor,
                'saved worker result differs from the case report')
        verify_files(files)
        outputs = merge_bindings(outputs, files)
        cases[key] = case
    counts = dict(cases=12, **{name: sum(case['status'] == name for case in cases.values())
        for name in ('extracted', 'refused', 'failed')})
    _require(report['counts'] == counts
        and report['extraction_success_for_all'] is (counts['extracted'] == 12)
        and report['output_bindings'] == outputs, 'baseline counts or full output closure differs')
    bindings = merge_bindings(outputs, {str(path): expected_sha256},
        {str(ROOT/name): digest for name, digest in producers.items()},
        {str(directory/'producers'/name): digest for name, digest in producers.items()})
    verify_files(bindings)
    return dict(path=str(path), sha256=expected_sha256, report=deepcopy(report),
        cases=deepcopy(cases), bindings=bindings, producers=dict(producers))


def _source_pixels(row, image, shape):
    """Independent scalar arithmetic contract, not the exporter's encode helper."""
    _require(isinstance(image, np.ndarray) and image.dtype == np.float32
        and image.shape == (*shape, 3) and np.isfinite(image).all()
        and np.all((image >= 0) & (image <= 255)), 'fresh source is not finite float32 BGR')
    _require(_pixel_sha(image) == row['source_pixel_sha256'], 'fresh original float32 hash differs')
    path = Path(row['path'])
    _require(sha(path) == row['sha256'], 'saved original bytes changed')
    saved = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    _require(saved is not None and saved.dtype == np.uint16 and saved.shape == (*shape, 3),
        'saved original is not the declared uint16 BGR')
    exact = image.astype(np.float64)
    expected = np.rint(exact * 257.).astype(np.uint16)
    _require(_pixel_sha(saved) == row['encoded_pixel_sha256'] and np.array_equal(saved, expected),
        'saved original pixels differ from independently quantized fresh source')
    error = float(np.abs(saved.astype(np.float64)/257. - exact).max())
    _require(error == row['maximum_quantization_error_codes'] and error <= 1/514+1e-13,
        'source quantization error differs from its export receipt')
    return saved.astype(np.float64) / 257.


def _evaluate_case(record, factory):
    result = dict(key=record['key'], extraction_status=record['status'], status=record['status'],
        extraction_failure=record['failure'], frames=[], summary=None,
        expected_original_frames=49, source_frames_checked=0, source_preservation_failures=0,
        evaluated_frames=0, malformed=None, evaluation_failure=None,
        output_retimed=False, per_object_identity_verified=False, artifact_free_claim=False)
    if record['status'] != 'extracted':
        return result
    spec = record['spec']
    height, width = spec['fixture_kwargs']['screen_shape']
    manifest = None
    try:
        manifest = load_manifest(record['extractor']['manifest']['path'],
            expected_frames=49, expected_size=(width, height), expected_shot=record['key'])
        _require(all(record['files'].get(name) == digest for name, digest in manifest.input_bindings.items()),
            'manifest reader used an unbound input')
    except (OSError, ValueError, cv2.error) as error:
        result['status'] = 'malformed'
        result['malformed'] = dict(type=type(error).__name__, message=str(error))
    try:
        case = factory(deepcopy(spec))
        _require(tuple(case.source_ids) == tuple(range(49)) and case.source_fps == 24,
            'fresh fixture original source clock differs')
        for row in record['inputs']:
            sid = row['index']
            frame = dict(index=sid, time_numerator=sid, time_denominator=24,
                source_preserved=False, status='source_preservation_failed', metrics=None)
            try:
                source = _source_pixels(row, case.source_observation(sid).image, (height, width))
                frame['source_preserved'] = True
            except Exception as error:
                frame['failure'] = dict(type=type(error).__name__, message=str(error))
                result['source_preservation_failures'] += 1
            result['source_frames_checked'] += 1
            if frame['source_preserved']:
                frame['status'] = 'malformed' if manifest is None else 'evaluated'
                if manifest is not None:
                    try:
                        composite = recompose_frame(manifest, sid)
                        truth = case.truth.layers_at(sid/24)
                        frame['metrics'] = frame_metrics(composite.image, composite.supported,
                            composite.painted_alpha, source, truth.target_alpha, truth.occluder_alpha)
                        result['evaluated_frames'] += 1
                    except Exception as error:
                        frame['status'] = 'evaluation_failed'
                        frame['failure'] = dict(type=type(error).__name__, message=str(error))
            result['frames'].append(frame)
        if manifest is not None:
            verify_manifest(manifest)
        metric_rows = [frame['metrics'] for frame in result['frames'] if frame['metrics'] is not None]
        if metric_rows:
            result['summary'] = aggregate(metric_rows)
            result['summary']['all49_original_frames_evaluated'] = len(metric_rows) == 49
        if result['source_preservation_failures']:
            result['status'] = 'source_preservation_failed'
        elif any(frame['status'] == 'evaluation_failed' for frame in result['frames']):
            result['status'] = 'evaluation_failed'
        elif manifest is not None:
            result['status'] = 'evaluated'
    except Exception as error:
        result['status'] = 'evaluation_failed'
        result['evaluation_failure'] = dict(type=type(error).__name__, message=str(error))
        for row in record['inputs'][len(result['frames']):]:
            result['frames'].append(dict(index=row['index'], time_numerator=row['index'],
                time_denominator=24, source_preserved=False, status='not_evaluated', metrics=None,
                failure=dict(type=type(error).__name__, message=str(error))))
    return result


def run(baseline_path, output, *, expected_sha256, fixture_factory=None, allow_test_inputs=False):
    """Publish all12 outcomes; complete accounting is not extraction success."""
    output = Path(output).resolve()
    _require(not output.exists(), 'fresh evaluation output directory required')
    _require(type(allow_test_inputs) is bool, 'explicit boolean test-input permission required')
    inputs = load_baseline(baseline_path, expected_sha256=expected_sha256, allow_test_inputs=allow_test_inputs)
    input_token, policy_token = _token(inputs), _token(POLICY)
    output.mkdir(parents=True)
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    completed, outputs, metric_rows = {}, {}, []
    try:
        producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
        _require(all(producers[name] == digest for name, digest in inputs['producers'].items()),
            'inherited producer changed after baseline authentication')
        design = dict(status='all12_extraction_outputs_bound_before_any_fixture_truth',
            baseline_path=inputs['path'], baseline_sha256=inputs['sha256'], policy=deepcopy(POLICY),
            cases=deepcopy(inputs['report']['design']['cases']),
            baseline_outcomes={key: value['status'] for key, value in inputs['cases'].items()},
            input_bindings=inputs['bindings'], producers=producers,
            runtime=dict(numpy=np.__version__, opencv=cv2.__version__),
            testing_injections=dict(fixture_factory=fixture_factory is not None,
                allow_test_inputs=allow_test_inputs,
                baseline=deepcopy(inputs['report']['design']['testing_injections'])))
        atomic_json(output/'suite-design.json', design, exclusive=True)
        outputs[str(output/'suite-design.json')] = sha(output/'suite-design.json')
        (output/'cases').mkdir()
        for key, record in inputs['cases'].items():
            verify_producers(output, producers)
            result = _evaluate_case(record, _default_factory if fixture_factory is None else fixture_factory)
            metric_rows.extend(row['metrics'] for row in result['frames'] if row['metrics'] is not None)
            path = output/'cases'/(key+'.json')
            atomic_json(path, result, exclusive=True)
            digest = sha(path)
            outputs[str(path)] = digest
            completed[key] = dict(path=str(path), sha256=digest, status=result['status'],
                extraction_status=result['extraction_status'], summary=result['summary'],
                source_frames_checked=result['source_frames_checked'],
                source_preservation_failures=result['source_preservation_failures'],
                evaluated_frames=result['evaluated_frames'])
            print(key+': '+result['status']+', '+str(result['evaluated_frames'])+'/49 originals evaluated', flush=True)
        validate_pack(completed)
        _require(_token(inputs) == input_token and _token(POLICY) == policy_token,
            'bound evaluation metadata changed')
        verify_producers(output, producers)
        verify_files(merge_bindings(inputs['bindings'], outputs))
        counts = dict(cases=12, **{name: sum(item['status'] == name for item in completed.values()) for name in OUTCOMES},
            expected_original_frames=12*49,
            extracted_original_frames=49*inputs['report']['counts']['extracted'],
            evaluated_original_frames=sum(item['evaluated_frames'] for item in completed.values()),
            source_frames_checked=sum(item['source_frames_checked'] for item in completed.values()),
            source_preservation_failures=sum(item['source_preservation_failures'] for item in completed.values()))
        result = dict(status='complete_all12_source_decomposition_evaluation', policy=deepcopy(POLICY),
            baseline_path=inputs['path'], baseline_sha256=inputs['sha256'], cases=completed, counts=counts,
            evaluated_frame_summary=aggregate(metric_rows) if metric_rows else None,
            aggregate_denominator='evaluated frames only; all588 expected frames remain in counts',
            all_declared_outcomes_retained=True, all49_frames_evaluated_for_all12=counts['evaluated_original_frames'] == 588,
            input_bindings=inputs['bindings'], output_bindings=outputs, producers=producers,
            suite_design_sha256=outputs[str(output/'suite-design.json')],
            testing_injections=design['testing_injections'], output_retimed=False,
            per_object_identity_verified=False, hidden_plate_recovery_verified=False, artifact_free_claim=False)
        atomic_json(output/'report.json', result, exclusive=True)
        return result
    except BaseException as error:
        atomic_json(output/'partial.json', dict(status='incomplete', completed=completed,
            error_type=type(error).__name__, error=str(error)))
        raise
    finally:
        cv2.setNumThreads(threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--baseline-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.baseline, args.out, expected_sha256=args.baseline_sha256)


if __name__ == '__main__':
    main()
