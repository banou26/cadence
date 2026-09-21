"""Labeled24fps originals versus saved recompositions, without fixture truth.

These resized RGB8/H.264 previews are viewing aids, not a pixel-perfect archive,
an interpolated result, or evidence that the inferred layers are correct.
"""
import argparse
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from eval.source_decomposition_manifest import load_manifest, recompose_frame, verify_manifest
from probes import score_source_decomposition_baseline as scorer
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, sha, validate_pack


NEW_PRODUCERS = set(scorer.NEW_PRODUCERS) | {
    'probes/render_source_decomposition_review.py', 'eval/test_source_decomposition_review.py'}
LABELS = ('ORIGINAL 24 FPS', 'RECOMPOSED ORIGINALS 24 FPS')
POLICY = dict(schema='source_decomposition_originals_review_v1', cases=12,
    frames=49, fps=24, labels=list(LABELS), header_height=40,
    resize='each BGR float32 panel with cv2.INTER_AREA; aspect ratio rounded to even height',
    quantization='clip(round(resized codes),0,255) to uint8, then BGR to RGB',
    codec='libx264 CRF18 yuv420p, fastdecode, one thread, no audio',
    unsupported_sampling='uncovered remap values shown unchanged; no invented fill',
    diagnostic_only=True, lossy=True, truth_accessed=False, extractor_rerun=False,
    interpolated=False, improvement_claim=False, artifact_free_claim=False)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _token(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def panel_shape(source_shape, preview_width=1920):
    _require(type(preview_width) is int and 64 <= preview_width <= 3840
        and preview_width % 4 == 0, 'preview width must be a multiple of4 between64 and3840')
    height, width = source_shape
    _require(type(height) is int and type(width) is int and min(height, width) > 0,
        'positive source dimensions required')
    panel_width = preview_width//2
    panel_height = max(2, 2*round(height*panel_width/width/2))
    return panel_height+POLICY['header_height'], preview_width, 3


def comparison_frame(original, recomposed, shape):
    """Produce only uint8 RGB for the encoder; all labels live above the image."""
    _require(original.shape == recomposed.shape and original.ndim == 3 and original.shape[-1] == 3,
        'source and recomposition dimensions differ')
    height, width, _ = shape
    panel_width, header = width//2, POLICY['header_height']
    result = np.full(shape, 24, np.uint8)
    for column, (image, label) in enumerate(zip((original, recomposed), LABELS)):
        _require(image.dtype.kind == 'f' and np.isfinite(image).all()
            and np.all((image >= 0) & (image <= 255)), 'finite floating BGR codes required')
        resized = cv2.resize(image.astype(np.float32), (panel_width, height-header), interpolation=cv2.INTER_AREA)
        result[header:, column*panel_width:(column+1)*panel_width] = np.clip(np.rint(resized), 0, 255).astype(np.uint8)
        label_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1., 1)[0][0]
        scale = min(.65, (panel_width-12)/label_width)
        cv2.putText(result, label, (column*panel_width+6, 26), cv2.FONT_HERSHEY_SIMPLEX,
            scale, (240, 240, 240), 1, cv2.LINE_AA)
    return np.ascontiguousarray(result[..., ::-1])


def probe_video(path, shape, expected_frames=49):
    """Require the complete rational24fps presentation clock, not metadata alone."""
    expected_hash = sha(path)
    command = ['ffprobe', '-v', 'error', '-count_frames', '-show_entries',
        'stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,time_base,nb_read_frames,duration_ts:'
        'frame=best_effort_timestamp', '-of', 'json', str(path)]
    completed = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
    data = json.loads(completed.stdout)
    _require(len(data.get('streams', [])) == 1, 'one video stream and no audio required')
    stream = data['streams'][0]
    clock = Fraction(stream['time_base'])
    times = [int(row['best_effort_timestamp'])*clock for row in data.get('frames', [])]
    _require(stream['codec_type'] == 'video' and stream['codec_name'] == 'h264'
        and stream['pix_fmt'] == 'yuv420p' and [stream['height'], stream['width'], 3] == list(shape)
        and int(stream['nb_read_frames']) == expected_frames
        and Fraction(stream['avg_frame_rate']) == 24
        and times == [Fraction(index, 24) for index in range(expected_frames)]
        and int(stream['duration_ts'])*clock == Fraction(expected_frames, 24),
        'review video codec, size, frame count or exact24fps clock differs')
    _require(sha(path) == expected_hash, 'review movie changed during ffprobe')
    return dict(path=str(path), sha256=expected_hash, bytes=Path(path).stat().st_size,
        frames=expected_frames, width=shape[1], height=shape[0], fps=24,
        duration=str(Fraction(expected_frames, 24)), codec='h264', pixel_format='yuv420p',
        presentation_clock_verified=True, ffprobe_command=command)


def encode_video(path, frames, shape, *, expected_frames=49):
    path = Path(path)
    _require(not path.exists(), 'fresh movie destination required')
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{shape[1]}x{shape[0]}', '-r', '24', '-i', '-', '-an', '-c:v', 'libx264',
        '-crf', '18', '-preset', 'fast', '-tune', 'fastdecode', '-pix_fmt', 'yuv420p',
        '-bf', '0', '-threads', '1', '-movflags', '+faststart', '-video_track_timescale', '24', str(path)]
    count, digest = 0, hashlib.sha256()
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
        try:
            for frame in frames:
                _require(isinstance(frame, np.ndarray) and frame.dtype == np.uint8
                    and frame.shape == shape and count < expected_frames, 'encoder requires declared uint8 RGB frames')
                raw = np.ascontiguousarray(frame).tobytes()
                _require(process.stdin.write(raw) == len(raw), 'encoder accepted a partial frame')
                digest.update(raw)
                count += 1
            process.stdin.close()
            code = process.wait(timeout=120)
            log.seek(0)
            _require(code == 0, 'ffmpeg failed: '+log.read().decode('utf8', errors='replace'))
            _require(count == expected_frames, 'encoder did not receive all49 original frames')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.stdin is not None and not process.stdin.closed:
                try:
                    process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
    result = probe_video(path, shape, expected_frames)
    result.update(input_rgb8_sha256=digest.hexdigest(), encoder_command=command,
        decoded_pixels_exact=False, diagnostic_only=True, interpolated=False)
    return result


def _frames(record, manifest, shape, rows):
    for source in record['inputs']:
        path = Path(source['path'])
        encoded = path.read_bytes()
        _require(hashlib.sha256(encoded).hexdigest() == source['sha256'], 'bound original PNG changed')
        image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
        _require(image is not None and image.dtype == np.uint16
            and list(image.shape) == source['shape']
            and hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest() == source['encoded_pixel_sha256'],
            'decoded original differs from the frozen source pixels')
        result = recompose_frame(manifest, source['index'])
        rows.append(dict(index=source['index'], time_numerator=source['index'], time_denominator=24,
            source_sha256=source['sha256'], sampling_uncovered_pixels=int((~result.supported).sum()),
            painted_alpha_sum=float(result.painted_alpha.astype(np.float64).sum())))
        yield comparison_frame(image.astype(np.float32)/np.float32(257), result.image, shape)


def _case(record, directory, preview_width, encoder):
    directory.mkdir()
    result = dict(key=record['key'], extraction_status=record['status'], status=record['status'],
        extraction_failure=record['failure'], movie=None, frames=[], failure=None,
        expected_original_frames=49, diagnostic_only=True, interpolated=False, improvement_claim=False)
    if record['status'] == 'extracted':
        try:
            height, width = record['spec']['fixture_kwargs']['screen_shape']
            manifest = load_manifest(record['extractor']['manifest']['path'], expected_frames=49,
                expected_size=(width, height), expected_shot=record['key'])
            _require(all(record['files'].get(name) == digest for name, digest in manifest.input_bindings.items()),
                'manifest references an unbound extraction input')
        except (OSError, ValueError, cv2.error) as error:
            result.update(status='malformed', failure=dict(type=type(error).__name__, message=str(error)))
        else:
            try:
                shape = panel_shape((height, width), preview_width)
                path = directory/'source-vs-recomposition-preview.mp4'
                movie = encoder(path, _frames(record, manifest, shape, result['frames']), shape, expected_frames=49)
                _require(len(result['frames']) == 49 and movie['frames'] == 49 and movie['fps'] == 24
                    and movie['duration'] == '49/24' and movie['width'] == shape[1] and movie['height'] == shape[0]
                    and movie['path'] == str(path) and movie['sha256'] == sha(path)
                    and movie['codec'] == 'h264' and movie['pixel_format'] == 'yuv420p'
                    and movie['presentation_clock_verified'] is True, 'incomplete review movie proof')
                verify_manifest(manifest)
                result.update(status='rendered', movie=movie)
            except Exception as error:
                result.update(status='render_failed', failure=dict(type=type(error).__name__, message=str(error)))
    path = directory/'report.json'
    atomic_json(path, result, exclusive=True)
    files = {str(file): sha(file) for file in directory.iterdir() if file.is_file()}
    return dict(key=record['key'], path=str(path), sha256=files[str(path)], status=result['status'],
        extraction_status=result['extraction_status'], movie=result['movie'], output_bindings=files)


def run(baseline_path, output, *, expected_sha256, preview_width=1920, encoder=None, allow_test_inputs=False):
    output = Path(output).resolve()
    _require(not output.exists(), 'fresh diagnostic review directory required')
    panel_shape((1080, 1920), preview_width)
    _require(type(allow_test_inputs) is bool, 'explicit boolean test-input flag required')
    inputs = scorer.load_baseline(baseline_path, expected_sha256=expected_sha256, allow_test_inputs=allow_test_inputs)
    input_token, policy_token = _token(inputs), _token(POLICY)
    output.mkdir(parents=True)
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    completed, outputs = {}, {}
    try:
        producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
        _require(all(producers[name] == digest for name, digest in inputs['producers'].items()), 'baseline producer changed')
        design = dict(status='all12_original_and_extraction_files_bound_before_review',
            baseline_path=inputs['path'], baseline_sha256=inputs['sha256'], cases=list(inputs['cases']),
            policy=deepcopy(POLICY), preview_width=preview_width, input_bindings=inputs['bindings'], producers=producers,
            runtime=dict(numpy=np.__version__, opencv=cv2.__version__),
            testing_injections=dict(encoder=encoder is not None, allow_test_inputs=allow_test_inputs,
                nondefault_preview_width=preview_width != 1920,
                baseline=deepcopy(inputs['report']['design']['testing_injections'])))
        atomic_json(output/'suite-design.json', design, exclusive=True)
        outputs[str(output/'suite-design.json')] = sha(output/'suite-design.json')
        (output/'cases').mkdir()
        for key, record in inputs['cases'].items():
            verify_producers(output, producers)
            item = _case(record, output/'cases'/key, preview_width, encode_video if encoder is None else encoder)
            completed[key] = item
            outputs = merge_bindings(outputs, item['output_bindings'])
            print(key+': '+item['status'], flush=True)
        validate_pack(completed)
        _require(_token(inputs) == input_token and _token(POLICY) == policy_token, 'review metadata changed')
        verify_producers(output, producers)
        verify_files(merge_bindings(inputs['bindings'], outputs))
        statuses = ('rendered', 'refused', 'failed', 'malformed', 'render_failed')
        counts = dict(cases=12, **{name: sum(item['status'] == name for item in completed.values()) for name in statuses})
        _require(sum(counts[name] for name in statuses) == 12, 'review lost a declared case outcome')
        report = dict(status='complete_all12_source_decomposition_review_index', policy=deepcopy(POLICY),
            baseline_path=inputs['path'], baseline_sha256=inputs['sha256'], cases=completed, counts=counts,
            input_bindings=inputs['bindings'], output_bindings=outputs, producers=producers,
            suite_design_sha256=outputs[str(output/'suite-design.json')], testing_injections=design['testing_injections'],
            all_declared_outcomes_retained=True, all12_movies_rendered=counts['rendered'] == 12,
            diagnostic_only=True, truth_accessed=False, extractor_rerun=False, interpolated=False,
            improvement_claim=False, artifact_free_claim=False)
        atomic_json(output/'report.json', report, exclusive=True)
        return report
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
