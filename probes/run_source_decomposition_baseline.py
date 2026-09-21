"""Run the unchanged image-only Claude extractor on all12 original sequences.

The fixture boundary reads only source_observation(i).image. Inference receives
49 detached uint16 PNGs and their case directory name, never masks, artwork IDs,
poses, backgrounds or evaluation truth. All12 outcomes include refusals and
exceptions; a completed experiment is not acceptance or a60fps interpolation.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import importlib.util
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

from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import CORPUS_PRODUCERS, ROOT, atomic_json, sha, specs, validate_pack


CLAUDE_PINS = {
    'test/extract.py': 'c2acf3b018d5151a52286390bc8cc214dc4adc467d535425294ac4407dfc4d54',
    'test/reconstruct.py': 'bc01ae7ede0ca193e67d8186340deb5686119e03ec69753b232c10124874596c',
    'test/score.py': '7f991e6db20155c08e39c8567b0cb690f519d116642676ec530c7e0b78efa6e2',
}
PRODUCERS = tuple(sorted(set(CORPUS_PRODUCERS) | set(CLAUDE_PINS) | {
    'probes/run_source_decomposition_baseline.py', 'eval/test_source_decomposition_baseline.py',
    'probes/run_bucket_regression.py', 'probes/run_null_component_regression.py', 'probes/run_regression.py',
}))
POLICY = dict(schema='unchanged_source_decomposition_baseline_v1', cases=12,
    source_frames=49, source_fps=24, native_screen_shape=[1080, 1920], workers=1,
    inference_inputs='detached original-image PNGs and case label only',
    original_quantization='uint16(round(float64(original_float32) * 257))',
    maximum_original_quantization_error_codes=1/514,
    decode_to_original_codes='float64(uint16_png) / 257',
    all12_declared_before_extraction=True, failed_and_refused_cases_retained=True,
    extractor_algorithm_unchanged=True, scorer_bound_but_not_invoked=True,
    masks_artwork_geometry_or_backgrounds_supplied=False, truth_evaluated=False,
    output_retimed=False, layer_crop_origins_normalized=False,
    artifact_free_claim=False)
SOURCE_IDS = tuple(range(49))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _read(path):
    return json.loads(Path(path).read_text())


def _pixels_sha(value):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def encode_original(image):
    """Detach and quantize0..255 float32 BGR without an intermediate uint8 step."""
    _require(isinstance(image, np.ndarray) and image.dtype == np.float32
        and image.ndim == 3 and image.shape[-1] == 3 and min(image.shape[:2]) >= 1
        and np.isfinite(image).all() and np.all((image >= 0) & (image <= 255)),
        'finite native float32 BGR original in [0,255] required')
    original = np.array(image, dtype=np.float32, copy=True, order='C')
    exact = original.astype(np.float64)
    encoded = np.rint(exact*257).astype(np.uint16)
    error = float(np.max(np.abs(encoded.astype(np.float64)/257-exact)))
    _require(error <= 1/514+1e-13, 'uint16 original quantization exceeded its rounding bound')
    return encoded, dict(source_pixel_sha256=_pixels_sha(original),
        encoded_pixel_sha256=_pixels_sha(encoded), maximum_quantization_error_codes=error)


def _tree(directory):
    directory = Path(directory).resolve()
    if not directory.exists():
        return {}
    result = {}
    for file in sorted(directory.rglob('*')):
        _require(not file.is_symlink(), 'symlink in isolated extractor output')
        if file.is_file():
            _require(file.resolve().is_relative_to(directory), 'extractor output escaped its isolated directory')
            result[str(file)] = sha(file)
    return result


def _default_factory(spec):
    from eval.regression_fixture import make_regression_case
    return make_regression_case(**spec['fixture_kwargs'])


def _export(spec, directory, factory, rows):
    case = factory(deepcopy(spec))
    ids = tuple(case.source_ids)
    _require(ids == SOURCE_IDS and all(type(value) is int for value in ids),
        'complete49 chronological original source IDs required')
    shot = directory/'input'/spec['key']
    shot.mkdir(parents=True, exist_ok=False)
    shape = tuple(spec['fixture_kwargs']['screen_shape'])
    for sid in SOURCE_IDS:
        # No other observation field crosses the source-export boundary.
        image = case.source_observation(sid).image
        _require(isinstance(image, np.ndarray) and image.shape == (*shape, 3),
            'original image differs from declared native screen shape')
        encoded, pixel_record = encode_original(image)
        path = shot/f'f{sid:05d}.png'
        _require(cv2.imwrite(str(path), encoded), 'uint16 PNG export failed')
        decoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        _require(decoded is not None and decoded.dtype == np.uint16
            and np.array_equal(decoded, encoded), 'saved uint16 PNG differs from detached original encoding')
        _require(_pixels_sha(image) == pixel_record['source_pixel_sha256'], 'original changed during image-only export')
        rows.append(dict(index=sid, time_numerator=sid, time_denominator=24,
            path=str(path), sha256=sha(path), shape=list(encoded.shape), dtype='uint16', **pixel_record))
        del image, encoded, decoded
    return shot


def _input_report(directory, expected_sha256):
    path = directory/'input-report.json'
    verify_files({str(path): expected_sha256})
    report = _read(path)
    key = report['key']
    _require(type(key) is str and key == directory.name and len(report['inputs']) == 49
        and report['status'] == 'complete_image_only_original_inputs'
        and report['source_frames'] == 49 and report['source_fps'] == 24
        and report['original_quantization'] == POLICY['original_quantization'],
        'complete case-labelled49-source image-only input report required')
    shot = directory/'input'/key
    expected_names = [f'f{sid:05d}.png' for sid in SOURCE_IDS]
    _require(sorted(file.name for file in shot.iterdir()) == expected_names,
        'exact49 PNG-only input directory required')
    bindings = {str(path): expected_sha256}
    for sid, row in enumerate(report['inputs']):
        expected = shot/expected_names[sid]
        _require(type(row['index']) is int and row['index'] == sid
            and row['time_numerator'] == sid and row['time_denominator'] == 24
            and row['path'] == str(expected) and not expected.is_symlink()
            and row['dtype'] == 'uint16' and row['shape'] == report['image_shape']
            and row['maximum_quantization_error_codes'] <= 1/514+1e-13,
            'ordered original input clock/path/quantization differs')
        bindings[str(expected)] = row['sha256']
    verify_files(bindings)
    return report, shot, bindings


def _import_extractor(producer_directory):
    modules = {}
    for name in ('reconstruct', 'extract'):
        path = producer_directory/'test'/(name+'.py')
        spec = importlib.util.spec_from_file_location(name, path)
        _require(spec is not None and spec.loader is not None, 'frozen extractor module loader unavailable')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    return modules['extract']


def worker_case(case_dir, producer_dir, *, input_sha256):
    """Isolated worker boundary; override only extract.OUT and its CLI input.

    The unchanged writer deletes an existing output. This boundary requires its
    entire private parent to be absent first, so an old/user output is never an
    eligible destination. This is filesystem isolation by API, not a sandbox.
    """
    directory, producer_directory = Path(case_dir).resolve(), Path(producer_dir).resolve()
    report, shot, input_bindings = _input_report(directory, input_sha256)
    producer_bindings = {str(producer_directory/name): digest for name, digest in CLAUDE_PINS.items()}
    verify_files(producer_bindings)
    parent, log_path, result_path = directory/'extractor', directory/'extract.log', directory/'worker-result.json'
    _require(not parent.exists() and not result_path.exists(), 'fresh isolated extractor destination required')
    parent.mkdir()
    destination = parent/('layers-'+report['key'])
    old_argv, old_threads = sys.argv, cv2.getNumThreads()
    old_modules = {name: sys.modules.get(name) for name in ('extract', 'reconstruct')}
    started = time.monotonic()
    status, failure = 'failed', None
    try:
        cv2.setNumThreads(1)
        with log_path.open('w') as log, redirect_stdout(log), redirect_stderr(log):
            try:
                extract = _import_extractor(producer_directory)
                extract.OUT = parent/'unused-output-name'
                _require(extract.OUT.parent/('layers-'+shot.name) == destination and not destination.exists(),
                    'extractor output override does not name the fresh case destination')
                sys.argv = [str(extract.__file__), str(shot)]
                extract.main()
                status = 'extracted' if (destination/'layers.json').is_file() else 'refused'
            except (Exception, SystemExit) as error:
                failure = dict(type=type(error).__name__, message=str(error))
                traceback.print_exc()
        verify_files(merge_bindings(input_bindings, producer_bindings))
        files = _tree(parent)
        manifest = destination/'layers.json'
        result = dict(status=status, key=report['key'], failure=failure,
            output_directory=str(destination), output_files=files,
            manifest=dict(path=str(manifest), sha256=files[str(manifest)]) if str(manifest) in files else None,
            log=dict(path=str(log_path), sha256=sha(log_path)), input_sha256=input_sha256,
            claude_producer_bindings=producer_bindings,
            runtime=dict(numpy=np.__version__, opencv=cv2.__version__, opencv_threads=1),
            elapsed_seconds=time.monotonic()-started, truth_or_scorer_invoked=False)
        atomic_json(result_path, result, exclusive=True)
        return result
    finally:
        sys.argv = old_argv
        cv2.setNumThreads(old_threads)
        for name, previous in old_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def _default_worker(directory, producer_directory, input_sha256):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with TemporaryDirectory(prefix='cadence-source-extract-pycache-') as cache:
        env['PYTHONPYCACHEPREFIX'] = cache
        with (directory/'worker-process.log').open('w') as log:
            result = subprocess.run([sys.executable, '-m', 'probes.run_source_decomposition_baseline',
                '--case-dir', str(directory), '--producer-dir', str(producer_directory),
                '--input-sha256', input_sha256], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    _require(result.returncode == 0, 'isolated extractor worker exited '+str(result.returncode))
    return _read(directory/'worker-result.json')


def _case(spec, directory, producer_directory, factory, worker):
    directory.mkdir()
    rows, result, failure, input_item = [], None, None, None
    status = 'failed'
    try:
        _export(spec, directory, factory, rows)
        path = directory/'input-report.json'
        atomic_json(path, dict(status='complete_image_only_original_inputs', key=spec['key'],
            source_frames=49, source_fps=24, image_shape=rows[0]['shape'], inputs=rows,
            original_quantization=POLICY['original_quantization']), exclusive=True)
        input_item = dict(path=str(path), sha256=sha(path))
        candidate = worker(directory, producer_directory, input_item['sha256'])
        _require(candidate['key'] == spec['key'] and candidate['status'] in ('extracted', 'refused', 'failed')
            and candidate['input_sha256'] == input_item['sha256'] and candidate['truth_or_scorer_invoked'] is False
            and isinstance(candidate['output_files'], dict) and isinstance(candidate['log'], dict),
            'isolated worker returned a different case or unsupported status')
        result = candidate
        status, failure = result['status'], result['failure']
    except Exception as error:
        failure = dict(type=type(error).__name__, message=str(error))
        with (directory/'case-failure.log').open('w') as log:
            traceback.print_exc(file=log)
    files = _tree(directory)
    for row in rows:
        _require(files.get(row['path']) == row['sha256'], 'exported original input changed during extraction')
    if result is not None:
        _require(all(files.get(name) == digest for name, digest in result['output_files'].items())
            and files.get(result['log']['path']) == result['log']['sha256'],
            'extractor output/log changed before case completion')
    report = dict(key=spec['key'], spec=deepcopy(spec), status=status, failure=failure,
        inputs=rows, input_report=input_item, extractor=result, files=files,
        counts=dict(original_inputs=len(rows), expected_original_inputs=49),
        maximum_quantization_error_codes=max((row['maximum_quantization_error_codes'] for row in rows), default=None),
        truth_evaluated=False, output_retimed=False, artifact_free_claim=False)
    path = directory/'report.json'
    atomic_json(path, report, exclusive=True)
    return dict(key=spec['key'], path=str(path), sha256=sha(path), status=status, counts=report['counts'],
        files=merge_bindings(files, {str(path): sha(path)}))


def run(output, *, source_factory=None, worker=None, spec_factory=None):
    """Freeze all12 specs/code, then attempt every case serially without scores."""
    output = Path(output).resolve()
    _require(not output.exists(), 'fresh source decomposition baseline directory required')
    declared = (specs if spec_factory is None else spec_factory)()
    validate_pack([spec['key'] for spec in declared])
    _require(len(declared) == 12, 'exact all12 declared scene/condition specs required')
    declared = json.loads(_json(declared))
    for spec in declared:
        shape = spec['fixture_kwargs']['screen_shape']
        _require(type(shape) is list and len(shape) == 2
            and all(type(value) is int and 1 <= value <= 4096 for value in shape),
            'bounded declared original screen shape required')
        if spec_factory is None:
            _require(shape == [1080, 1920], 'native original baseline uses unchanged1080p fixtures')
    verify_files({str(ROOT/name): digest for name, digest in CLAUDE_PINS.items()})
    output.mkdir(parents=True, exist_ok=False)
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    completed, outputs, stage = {}, {}, 'producer_freeze'
    try:
        producers = freeze_producers(output, PRODUCERS)
        _require(all(producers.get(name) == value for name, value in CLAUDE_PINS.items()),
            'unchanged Claude producer snapshot differs')
        testing = dict(source_factory=source_factory is not None, worker=worker is not None,
            spec_factory=spec_factory is not None)
        design = dict(status='all12_specs_and_code_fixed_before_extraction', policy=deepcopy(POLICY),
            cases=declared, producers=producers, claude_producer_pins=dict(CLAUDE_PINS),
            testing_injections=testing, runtime=dict(numpy=np.__version__, opencv=cv2.__version__))
        design_token = _json(design)
        atomic_json(output/'suite-design.json', design, exclusive=True)
        outputs[str(output/'suite-design.json')] = sha(output/'suite-design.json')
        (output/'cases').mkdir()
        for spec in declared:
            stage = spec['key']
            verify_producers(output, producers)
            item = _case(spec, output/'cases'/spec['key'], output/'producers',
                _default_factory if source_factory is None else source_factory,
                _default_worker if worker is None else worker)
            completed[spec['key']] = item
            outputs = merge_bindings(outputs, item['files'])
            atomic_json(output/'progress.json', dict(completed=completed))
        stage = 'final_freeze'
        validate_pack(completed)
        _require(_json(design) == design_token, 'declared baseline metadata changed')
        verify_producers(output, producers)
        verify_files(outputs)
        counts = {name: sum(item['status'] == name for item in completed.values())
            for name in ('extracted', 'refused', 'failed')}
        report = dict(status='complete_all12_source_decomposition_baseline', design=design,
            cases=completed, counts=dict(cases=12, **counts), output_bindings=outputs,
            producers=producers, claude_producer_pins=dict(CLAUDE_PINS),
            all_declared_cases_attempted=True, extraction_success_for_all=counts['extracted'] == 12,
            truth_evaluated=False, output_retimed=False, artifact_free_claim=False)
        atomic_json(output/'report.json', report, exclusive=True)
        return report
    except BaseException as error:
        atomic_json(output/'partial.json', dict(status='incomplete', stage=stage, completed=completed,
            error_type=type(error).__name__, error=str(error)))
        raise
    finally:
        cv2.setNumThreads(threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--case-dir', type=Path)
    parser.add_argument('--producer-dir', type=Path)
    parser.add_argument('--input-sha256')
    args = parser.parse_args()
    if args.case_dir is not None:
        if args.out is not None or args.producer_dir is None or args.input_sha256 is None:
            parser.error('worker mode requires only --case-dir, --producer-dir and --input-sha256')
        worker_case(args.case_dir, args.producer_dir, input_sha256=args.input_sha256)
    else:
        if args.out is None or args.producer_dir is not None or args.input_sha256 is not None:
            parser.error('suite mode requires --out')
        run(args.out)


if __name__ == '__main__':
    main()
