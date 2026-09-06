"""Stream-copy completed review clips and verify every decoded BGR frame."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from tools.playback import check_timestamps

ORDER = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
RATE = Fraction(60)
FRAMES = 121
SHAPE = (1128, 3840, 3)
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
REVIEW = RUN / 'review'


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def save(path, value):
    with Path(path).open('x') as target:
        json.dump(value, target, indent=2, allow_nan=False)
        target.write('\n')


def metadata(path):
    command = ['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)]
    result = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    if len(result['streams']) != 1:
        raise ValueError(f'expected one video stream only: {path}')
    stream = result['streams'][0]
    required = dict(codec_type='video', codec_name='h264', pix_fmt='yuv420p',
                    width=SHAPE[1], height=SHAPE[0], avg_frame_rate='60/1',
                    r_frame_rate='60/1', time_base='1/60', start_pts=0)
    for key, value in required.items():
        if stream.get(key) != value:
            raise ValueError(f'incompatible video metadata {key}: {path}')
    with av.open(str(path)) as container:
        extra = container.streams.video[0].codec_context.extradata
    result['extradata_sha256'] = hashlib.sha256(extra).hexdigest()
    result['probe_command'] = command
    return result


def compatible_fields(meta):
    stream = meta['streams'][0]
    keys = ('codec_name', 'codec_tag_string', 'profile', 'width', 'height',
            'coded_width', 'coded_height', 'pix_fmt', 'level', 'field_order',
            'chroma_location', 'color_range', 'color_space', 'color_transfer',
            'color_primaries', 'is_avc', 'nal_length_size', 'time_base')
    return dict(fields={key: stream.get(key) for key in keys},
                extradata_sha256=meta['extradata_sha256'])


def time_of(frame):
    if frame.pts is None:
        raise ValueError('decoded frame lacks PTS')
    return frame.pts * frame.time_base


def pixels_of(frame):
    pixels = np.ascontiguousarray(frame.to_ndarray(format='bgr24'))
    if pixels.dtype != np.uint8 or pixels.shape != SHAPE:
        raise ValueError('decoded frame dimensions or pixel type changed')
    return pixels


def verify_reel(path, sources):
    whole_input, whole_output = hashlib.sha256(), hashlib.sha256()
    output_times, segments = [], []
    with av.open(str(path)) as destination:
        stream = destination.streams.video[0]
        stream.codec_context.thread_count = 2
        output_frames = iter(destination.decode(stream))
        for segment_index, item in enumerate(sources):
            source_hash, segment_hash = hashlib.sha256(), hashlib.sha256()
            source_times, output_segment_times = [], []
            frame_hashes = []
            with av.open(item['path']) as source:
                source_stream = source.streams.video[0]
                source_stream.codec_context.thread_count = 2
                for source_index, source_frame in enumerate(source.decode(source_stream)):
                    if source_index >= FRAMES:
                        raise ValueError('source decoded too many frames')
                    try:
                        output_frame = next(output_frames)
                    except StopIteration as error:
                        raise ValueError('reel decoded too few frames') from error
                    original, output = pixels_of(source_frame), pixels_of(output_frame)
                    if not np.array_equal(original, output):
                        raise ValueError(f'decoded BGR mismatch: segment {segment_index}, frame {source_index}')
                    source_time, output_time = time_of(source_frame), time_of(output_frame)
                    if source_time != Fraction(source_index, 60):
                        raise ValueError('source does not have the exact original timestamp grid')
                    if output_time != Fraction(segment_index * FRAMES + source_index, 60):
                        raise ValueError('reel does not have the exact concatenated timestamp grid')
                    source_times.append(source_time)
                    output_times.append(output_time)
                    output_segment_times.append(output_time)
                    original_bytes = memoryview(original).cast('B')
                    output_bytes = memoryview(output).cast('B')
                    source_hash.update(original_bytes)
                    segment_hash.update(output_bytes)
                    whole_input.update(original_bytes)
                    whole_output.update(output_bytes)
                    frame_hashes.append(hashlib.sha256(output_bytes).hexdigest())
            if len(source_times) != FRAMES:
                raise ValueError('source decoded frame count mismatch')
            if source_hash.hexdigest() != item['expected_decoded_pixel_sha256']:
                raise ValueError('source pixels no longer match the completed review report')
            if source_hash.hexdigest() != segment_hash.hexdigest():
                raise ValueError('segment pixel hash mismatch')
            segments.append(dict(scene_id=item['scene_id'], first_output_frame=segment_index * FRAMES,
                last_output_frame=(segment_index + 1) * FRAMES - 1, frames=FRAMES,
                start_timestamp=str(output_segment_times[0]), last_timestamp=str(output_segment_times[-1]),
                source_timing=check_timestamps(source_times, RATE, Fraction(0)),
                input_pixel_sha256=source_hash.hexdigest(), output_pixel_sha256=segment_hash.hexdigest(),
                frame_pixel_sha256=frame_hashes, all_frames_array_equal=True,
                matches_completed_review_pixel_hash=True))
            print(f'{path.name}: verified {item["scene_id"]}, {(segment_index + 1) * FRAMES} frames', flush=True)
        if next(output_frames, None) is not None:
            raise ValueError('reel decoded too many frames')
    if len(output_times) != len(ORDER) * FRAMES or output_times[0] != 0:
        raise ValueError('reel count/start mismatch')
    timing = check_timestamps(output_times, RATE, Fraction(0))
    if whole_input.hexdigest() != whole_output.hexdigest():
        raise ValueError('whole-reel decoded pixel hash mismatch')
    return dict(frames=len(output_times), rate=str(RATE), timing=timing,
        duration_rational=str(Fraction(len(output_times), 60)), duration_seconds=len(output_times) / 60,
        exact_timestamps=[str(value) for value in output_times], segments=segments,
        input_pixel_sha256=whole_input.hexdigest(), output_pixel_sha256=whole_output.hexdigest(),
        all_frames_array_equal=True, exact_rational_timestamps=True)


def main():
    start = time.monotonic()
    bindings = {}
    def bind(path):
        path = Path(path).resolve()
        bindings[str(path)] = digest(path)
        return bindings[str(path)]

    summary = json.loads((REVIEW / 'report.json').read_text())
    freeze = json.loads((RUN / 'all-fits-frozen.json').read_text())
    cases = {f'{scene}-{condition}' for scene in ORDER for condition in ('clean', 'grain')}
    if (summary['status'] != 'complete' or freeze['status'] != 'complete'
            or set(summary['cases']) != cases or set(freeze['cases']) != cases):
        raise ValueError('all twelve cases must be frozen and audited before reel assembly')
    for path in (REVIEW / 'report.json', REVIEW / 'audit-inputs-frozen.json',
                 RUN / 'all-fits-frozen.json', RUN / 'suite-design.json', Path(__file__),
                 ROOT / 'tools/playback.py'):
        bind(path)
    if digest(REVIEW / 'audit-inputs-frozen.json') != summary['audit_inputs_sha256']:
        raise ValueError('completed audit input binding mismatch')
    inputs, common = {}, None
    for condition in ('clean', 'grain'):
        inputs[condition] = []
        for scene in ORDER:
            case_id = f'{scene}-{condition}'
            report_path = REVIEW / case_id / 'report.json'
            if bind(report_path) != summary['cases'][case_id]['report_sha256']:
                raise ValueError('case report no longer matches completed audit')
            report = json.loads(report_path.read_text())
            if report['status'] != 'complete' or len(report['frames']) != FRAMES:
                raise ValueError('case audit is incomplete')
            expected = report['previews']['comparison']
            path = (REVIEW / case_id / 'comparison-preview.mp4').resolve()
            if Path(expected['path']).resolve() != path or bind(path) != expected['file_sha256']:
                raise ValueError('comparison input is not the audited preview')
            meta = metadata(path)
            if int(meta['streams'][0]['nb_frames']) != FRAMES or int(meta['streams'][0]['duration_ts']) != FRAMES:
                raise ValueError('input count/duration metadata differs from 121/60')
            fields = compatible_fields(meta)
            common = fields if common is None else common
            if fields != common:
                raise ValueError('preview codec/color metadata or parameter sets differ')
            inputs[condition].append(dict(scene_id=scene, case_id=case_id, path=str(path),
                file_sha256=bindings[str(path)], review_report_path=str(report_path),
                review_report_sha256=bindings[str(report_path)], metadata=meta,
                expected_decoded_pixel_sha256=expected['decoded_pixel_sha256']))
    save(HERE / 'inputs-frozen.json', dict(status='frozen', scene_order=list(ORDER),
        bindings=bindings, inputs=inputs, runtime=dict(pyav=av.__version__, numpy=np.__version__,
        libav=av.library_versions), scope='packaging existing previews only, no quality evaluation'))
    manifest_hashes, outputs = {}, {}
    for condition, sources in inputs.items():
        manifest = HERE / f'{condition}-six.ffconcat'
        with manifest.open('x') as target:
            target.write('ffconcat version 1.0\n')
            for item in sources:
                if "'" in item['path'] or '\n' in item['path']:
                    raise ValueError('unsupported manifest path quoting')
                target.write(f"file '{item['path']}'\n")
        manifest_hashes[str(manifest)] = digest(manifest)
        destination = HERE / f'{condition}-six-comparison-preview.mp4'
        command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'concat', '-safe', '0',
                   '-i', str(manifest), '-map', '0:v:0', '-an', '-c:v', 'copy',
                   '-video_track_timescale', '60', '-movflags', '+faststart', str(destination)]
        subprocess.run(command, check=True, capture_output=True)
        result = verify_reel(destination, sources)
        result.update(path=str(destination), command=command, metadata=metadata(destination),
                      file_sha256=digest(destination), bytes=destination.stat().st_size,
                      reencoded=False, additional_decoded_pixel_change=False)
        if int(result['metadata']['streams'][0]['duration_ts']) != len(ORDER) * FRAMES:
            raise ValueError('output stream display duration mismatch')
        save(HERE / f'{condition}-verification.json', result)
        outputs[condition] = result
    for path, expected in bindings.items():
        if digest(path) != expected:
            raise ValueError(f'bound input changed during reel assembly: {path}')
    for path, expected in manifest_hashes.items():
        if digest(path) != expected:
            raise ValueError('concat manifest changed during assembly')
    save(HERE / 'report.json', dict(status='complete', scene_order=list(ORDER),
        inputs_frozen_sha256=digest(HERE / 'inputs-frozen.json'), manifests=manifest_hashes,
        input_bindings_unchanged=True, all_twelve_review_inputs_unchanged=True,
        producer_files_unchanged=True, whole_frame_equality_not_only_container_hashes=True,
        outputs=outputs, elapsed_seconds=time.monotonic() - start,
        limitation='No additional pixel changes relative to the existing lossy YUV420 previews. '
                   'Not a lossless RGB8-source archive or a new reconstruction-quality claim.'))
    print('Both reels complete; full BGR equality, exact timestamps and unchanged inputs verified.', flush=True)


if __name__ == '__main__':
    main()
