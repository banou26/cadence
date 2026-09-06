"""Demonstrate continuous cel placement with discrete artwork on known layers.

This is a renderer-contract proof, not native video decomposition. The fixture
supplies clean premultiplied artwork, exposure times, geometry, and depth.
"""
import argparse
from dataclasses import asdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.cels import CelDrawing, CelLayer, CelSceneRenderer, TransformTrack
from eval.cel_motion_fixture import CelMotionConfig, CelMotionFixture
from tools.layered import output16
from tools.playback import check_timestamps, quantize8


def make_renderer(fixture):
    """Adapt supplied fixture assets/tracks to Cadence without using its truth images."""
    end = float(fixture.config.nframes - 1)
    camera = TransformTrack([0, end], [fixture.camera_matrix(0), fixture.camera_matrix(end)])
    shift = np.eye(3)
    shift[:2, 2] = -fixture.pad
    background = CelDrawing(fixture.painting, np.ones(fixture.painting.shape[:2], np.float32))
    layers = [CelLayer('background', [background], [0], [0],
                       TransformTrack([0, end], [shift, shift]), space='world')]
    for name in fixture.depth_order:
        drawings = [CelDrawing(pixels, alpha) for pixels, alpha in fixture.sprites[name]]
        motion = TransformTrack(fixture.pose_times,
                                [fixture.placement(name, t) for t in fixture.pose_times])
        exposures = fixture.exposure_times[name]
        layers.append(CelLayer(name, drawings, exposures, np.arange(len(exposures)) % len(drawings),
                               motion, space=fixture.spaces[name]))
    return CelSceneRenderer((fixture.height, fixture.width), camera, layers)


def _video(path, frames, rate):
    """Encode explicit RGB8 pixels and verify their decoded values and time grid."""
    h, w = frames[0].shape[:2]
    rate = Fraction(str(rate))
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
               '-s', f'{w}x{h}', '-r', str(rate), '-i', '-', '-an', '-c:v', 'libx264rgb',
               '-qp', '0', '-preset', 'ultrafast', '-tune', 'fastdecode', '-threads', '2',
               '-color_range', 'pc', '-movflags', '+faststart',
               '-video_track_timescale', str(rate.numerator), str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    expected = hashlib.sha256()
    try:
        for frame in frames:
            if frame.dtype != np.uint8 or frame.shape != (h, w, 3):
                raise ValueError('video frames must be matching RGB8 arrays')
            raw = np.ascontiguousarray(frame).tobytes()
            expected.update(raw)
            process.stdin.write(raw)
        process.stdin.close()
        if process.wait():
            raise RuntimeError('fixture video encoder failed')
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()
    restored, times = hashlib.sha256(), []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            restored.update(frame.to_ndarray(format='bgr24').tobytes())
            times.append(frame.pts * frame.time_base)
        timing = check_timestamps(times, rate, stream.time_base)
    if restored.digest() != expected.digest() or len(times) != len(frames):
        raise RuntimeError('fixture video does not reproduce encoded RGB8 pixels')
    return dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rgb8_pixels_sha256=expected.hexdigest(), decoded_pixels_exact=True, timing=timing)


def _comparison(images, time, drawings):
    tiles = []
    for label, pixels in images:
        tile = cv2.copyMakeBorder(quantize8(output16(pixels)), 32, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(tile, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1, cv2.LINE_AA)
        tiles.append(tile)
    panel = np.concatenate([np.concatenate(tiles[:2], axis=1), np.concatenate(tiles[2:], axis=1)], axis=0)
    text = f't={time:.1f}   rear drawing {drawings["rear"]}   front drawing {drawings["front"]}'
    cv2.putText(panel, text, (8, panel.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, .45,
                (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def main():
    """Export known truth, incorrect controls, and checked 60fps renderer videos."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('work/cel-motion/translation'))
    parser.add_argument('--similarity', action='store_true')
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('use a new output directory for this experiment')
    args.out.mkdir(parents=True)
    for folder in ('source', 'candidate', 'samples'):
        (args.out / folder).mkdir()
    code_paths = ['cadence/cels.py', 'eval/cel_motion_fixture.py', 'eval/layered_fixture.py',
                  'probes/probe_cel_motion.py']
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in code_paths}
    report = dict(status='running', scope='known-layer renderer proof, not native decomposition',
                   code_sha256=hashes, supplied=['clean premultiplied drawings', 'complete alpha',
                    'independent placement keys', 'drawing exposures', 'camera', 'fixed depth order'])
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    fixture = CelMotionFixture(CelMotionConfig(similarity=args.similarity))
    renderer = make_renderer(fixture)
    sources_exact = True
    source_maximum = 0.
    for index, truth in enumerate(fixture.source_frames):
        candidate = renderer.render(float(index)).image
        source_maximum = max(source_maximum, float(np.abs(candidate - truth).max()))
        sources_exact &= np.array_equal(output16(candidate), output16(truth))
        cv2.imwrite(str(args.out / 'source' / f'f{index:05d}.png'), output16(truth))
    scores, videos, comparisons = {}, [], []
    samples = {int(np.argmin(np.abs(fixture.output_times - t))) for t in (.8, 1.8, 2.8, 12.4, 24.4, 47.6)}
    for index, time in enumerate(fixture.output_times):
        truth = fixture.render(time)
        rendered = renderer.render(time)
        expected_drawings = (0, truth.drawings['rear'], truth.drawings['front'])
        if rendered.drawing_indices != expected_drawings or not rendered.known.all():
            raise RuntimeError('renderer selected wrong artwork or incomplete supplied layers')
        variants = dict(candidate=rendered.image,
                         held_placement=fixture.composite(time, mode='held-placement')[0],
                         drawing_blend=fixture.composite(time, mode='drawing-blend')[0])
        scopes = dict(full=np.ones((fixture.height, fixture.width), bool),
                       background=truth.background_mask, boundary=truth.boundary_mask,
                       rear_visible=truth.visible_alpha['rear'] > .99,
                       front_visible=truth.visible_alpha['front'] > .99, redraw=truth.redraw_mask)
        for name, pixels in variants.items():
            error = np.abs(pixels - truth.image)
            for scope_name, scope in scopes.items():
                key = f'{name}/{scope_name}'
                accumulator = scores.setdefault(key, dict(sum=0., samples=0, maximum=0., pixels_over_one=0))
                if scope.any():
                    selected = error[scope]
                    accumulator['sum'] += float(selected.sum(dtype=np.float64))
                    accumulator['samples'] += selected.size
                    accumulator['maximum'] = max(accumulator['maximum'], float(selected.max()))
                    accumulator['pixels_over_one'] += int((selected.max(axis=1) > 1).sum())
        panel = _comparison([('Independent oracle', truth.image), ('Continuous placement, held artwork', rendered.image),
                              ('Wrong: source-held character placement', variants['held_placement']),
                              ('Wrong: blended drawings, correct placement', variants['drawing_blend'])],
                             time, truth.drawings)
        videos.append(quantize8(output16(rendered.image)))
        comparisons.append(panel)
        cv2.imwrite(str(args.out / 'candidate' / f'f{index:05d}.png'), output16(rendered.image))
        if index in samples:
            cv2.imwrite(str(args.out / 'samples' / f'comparison-{index:05d}.png'), panel)
            cv2.imwrite(str(args.out / 'samples' / f'truth-{index:05d}.png'), output16(truth.image))
        if index % 30 == 0:
            print(json.dumps(dict(output_index=index, source_time=float(time), drawings=truth.drawings)), flush=True)
    exports = [_video(args.out / 'candidate-rgb8.mp4', videos, fixture.config.output_fps),
                _video(args.out / 'comparison-rgb8.mp4', comparisons, fixture.config.output_fps)]
    preview = args.out / 'comparison-preview.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(args.out / 'comparison-rgb8.mp4'),
                    '-an', '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-pix_fmt', 'yuv420p',
                    '-threads', '2', '-movflags', '+faststart', str(preview)], check=True)
    for name, expected in hashes.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('renderer or fixture code changed during the experiment')
    report.update(status='complete', config=asdict(fixture.config),
                   source_integer_rgb16_exact=bool(sources_exact), source_integer_maximum=source_maximum,
                   metrics={key: dict(mae=value['sum'] / value['samples'] if value['samples'] else None,
                       scalar_samples=value['samples'], maximum=value['maximum'],
                       pixel_observations_over_one=value['pixels_over_one']) for key, value in scores.items()},
                   exposure_times={name: times.tolist() for name, times in fixture.exposure_times.items()},
                   pose_times=fixture.pose_times.tolist(), exports=exports,
                   preview=dict(path=preview.name, lossy=True, sha256=hashlib.sha256(preview.read_bytes()).hexdigest()),
                   limitations=['Known artwork, registration, alpha, depth, and motion are supplied, not inferred.',
                                'This does not solve native decomposition, hidden content, or tracking uncertainty.',
                                'RGB16 PNGs retain renderer precision; RGB8 videos are explicitly quantized.',
                                'Compatibility preview is lossy and is not used for metrics.'])
    (args.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('exposure_times', 'code_sha256')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
