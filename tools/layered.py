#!/usr/bin/env python3
"""Render a native shot with continuous camera motion and discrete drawings.

    ./py tools/layered.py work/shots/market-pan work/layered/market --width 960

An optional --motion accepts an existing motion.json solely for the camera
path. Segmentation and rendering do not consume the old mosaic or its masks.
"""
import argparse
from fractions import Fraction
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.camera import CameraPath, estimate_camera
from cadence.io import frame_names, load16, save16
from cadence.layers import LayeredRenderer


def load_frames(path, width=0, limit=0, *, manifest=None):
    """Load through the project's 16-bit reader; optional resize uses area sampling."""
    path = Path(path)
    names = frame_names(path)
    if limit:
        names = names[:limit]
    if not names:
        raise ValueError('no source frames in %s' % path)
    first = load16(str(path / names[0]))
    source_h, source_w = first.shape[:2]
    n = len(names)
    scale = min(1, width / source_w) if width else 1
    w, h = int(round(source_w * scale)), int(round(source_h * scale))
    if min(w, h) < 2:
        raise ValueError('requested frame dimensions are too small')
    frames = np.empty((n, h, w, 3), np.float32)
    for i, name in enumerate(names):
        raw = first if i == 0 else load16(str(path / name))
        if raw.shape != first.shape:
            raise ValueError('source frames have different dimensions')
        if manifest is not None:
            manifest.append(dict(name=name, shape=list(raw.shape), dtype=str(raw.dtype),
                                 pixel_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
        image = raw.astype(np.float32) / 257
        frames[i] = image if image.shape[:2] == (h, w) else cv2.resize(
            image, (w, h), interpolation=cv2.INTER_AREA)
    return frames, (w / source_w, h / source_h)


def encoder(path, size, fps):
    """Open a silent preview encoder; analysis stays in floating point."""
    return subprocess.Popen([
        'ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-s', '%dx%d' % size, '-r', str(fps), '-i', '-', '-an',
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
        '-c:v', 'libx264', '-preset', 'fast', '-crf', '16',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path),
    ], stdin=subprocess.PIPE)


def preview(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def lossless_encoder(path, size, fps):
    """Preserve all 16-bit RGB channels without chroma subsampling."""
    return subprocess.Popen([
        'ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr48le',
        '-s', '%dx%d' % size, '-r', str(fps), '-i', '-', '-an',
        '-c:v', 'ffv1', '-level', '3', '-coder', '1', '-context', '1',
        '-g', '1', '-slicecrc', '1', '-pix_fmt', 'gbrp16le', str(path),
    ], stdin=subprocess.PIPE)


def output16(image):
    return np.clip(np.rint(image * 257), 0, 65535).astype('<u2')


def finish_encoders(processes):
    """Reap every child even if another encoder already broke its input pipe."""
    problems = []
    for process in processes:
        try:
            process.stdin.close()
        except OSError as error:
            problems.append(str(error))
    for process in processes:
        try:
            code = process.wait()
            if code:
                problems.append('encoder exited %d' % code)
        except Exception as error:
            problems.append(str(error))
    if problems:
        message = 'FFmpeg cleanup: ' + '; '.join(problems)
        if sys.exception() is not None:
            sys.exception().add_note(message)
        else:
            raise RuntimeError(message)


def code_hashes():
    root = Path(__file__).resolve().parents[1]
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in (
        'cadence/camera.py', 'cadence/segmentation.py', 'cadence/layers.py',
        'cadence/semantic.py', 'tools/layered.py')}


def model_provenance(args):
    if args.semantic_model is None:
        return None
    with args.semantic_model.open('rb') as stream:
        checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
    result = dict(checkpoint=str(args.semantic_model.resolve()), config=args.semantic_config,
                  checkpoint_sha256=checksum, max_prompts=args.semantic_max_prompts, device='cpu',
                  scope='automatic source-only prompts; model scores are not correctness certificates')
    if args.semantic_repo:
        repo = args.semantic_repo.resolve()
        revision = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                                  capture_output=True, text=True, check=True).stdout.strip()
        config_path = repo / 'sam2' / args.semantic_config
        result.update(repo=str(repo), repo_revision=revision,
                      config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())
    result['versions'] = {name: metadata.version(name) for name in ('torch', 'torchvision', 'SAM-2')}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('shot', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--width', type=int, default=0, help='0 keeps full source resolution')
    ap.add_argument('--limit', type=int, default=0, help='input frame limit')
    ap.add_argument('--analysis-width', type=int, default=0,
                    help='0 analyzes full output resolution; a positive width trades detail for speed')
    ap.add_argument('--fps', default='60')
    ap.add_argument('--source-fps', default='24000/1001')
    ap.add_argument('--motion', type=Path)
    ap.add_argument('--no-screen', action='store_true', help='camera-only diagnostic control')
    ap.add_argument('--save-frames', action='store_true')
    ap.add_argument('--lossless', action='store_true',
                    help='also write 16-bit RGB FFV1 in lossless.mkv for pixel inspection')
    ap.add_argument('--semantic-model', type=Path,
                    help='optional local SAM 2 checkpoint for motion-classified object masks')
    ap.add_argument('--semantic-repo', type=Path, help='optional official SAM 2 checkout')
    ap.add_argument('--semantic-config', default='configs/sam2.1/sam2.1_hiera_t.yaml')
    ap.add_argument('--semantic-max-prompts', type=int, default=24)
    ap.add_argument('--semantic-donor-policy', choices=('evidence', 'mask-only'), default='evidence',
                    help='mask-only reproduces the older unsafe donor-assumption experiment')
    args = ap.parse_args()
    if args.width != 0 and args.width < 32:
        ap.error('--width must be 0 or at least 32')
    if args.limit < 0:
        ap.error('--limit must be nonnegative')
    if args.analysis_width != 0 and args.analysis_width < 16:
        ap.error('--analysis-width must be 0 or at least 16')
    if args.semantic_model is not None and not args.semantic_model.is_file():
        ap.error('--semantic-model must be an existing checkpoint')
    if args.semantic_model is not None and args.no_screen:
        ap.error('--semantic-model and --no-screen are different experiment arms')
    if args.semantic_max_prompts < 1:
        ap.error('--semantic-max-prompts must be positive')
    fps, source_fps = Fraction(args.fps), Fraction(args.source_fps)
    if fps <= 0 or source_fps <= 0:
        ap.error('frame rates must be positive')
    if args.out.exists() and any(args.out.iterdir()):
        ap.error('output directory must be empty; choose a new run directory')
    args.out.mkdir(parents=True, exist_ok=True)
    status = args.out / 'run-status.json'
    status.write_text(json.dumps(dict(status='running', input=str(args.shot.resolve()))) + '\n')
    try:
        run_conversion(args, fps, source_fps)
    except BaseException as error:
        status.write_text(json.dumps(dict(status='failed', error=str(error))) + '\n')
        raise
    status.write_text(json.dumps(dict(status='complete')) + '\n')


def run_conversion(args, fps, source_fps):
    start = time.monotonic()
    initial_hashes = code_hashes()
    semantic_model = model_provenance(args)
    source_manifest = []
    frames, scale = load_frames(args.shot, args.width, args.limit, manifest=source_manifest)
    n, h, w = frames.shape[:3]
    print('Loaded %d frames, %dx%d' % (n, w, h), flush=True)
    if args.motion:
        data = json.loads(args.motion.read_text())
        positions = np.asarray(data['positions'], np.float64)
        if positions.ndim == 3:
            if positions.shape[0] != 1:
                raise ValueError('this renderer needs a single camera plane')
            positions = positions[0]
        camera = CameraPath.from_positions(positions[:n] * np.asarray(scale))
        camera_info = dict(source=str(args.motion.resolve()),
                           sha256=hashlib.sha256(args.motion.read_bytes()).hexdigest())
    else:
        camera = estimate_camera(frames)
        camera_info = dict(source='estimated', diagnostics=[
            d.to_dict() if hasattr(d, 'to_dict') else vars(d) for d in camera.diagnostics])
    print('Camera ready; estimating held layers', flush=True)
    masks = np.zeros((n, h, w), bool) if args.no_screen else None
    def progress(i, row):
        if i % 10 == 0:
            print('Analysis', row, flush=True)

    semantic = []
    donor_world = None
    if args.semantic_model is not None:
        from cadence.semantic import infer_screen_masks
        if args.semantic_donor_policy == 'evidence':
            donor_world = np.zeros((n, h, w), bool)
        def record_evidence(index, score):
            if donor_world is not None:
                donor_world[index] = cv2.resize((score <= -1).astype(np.uint8), (w, h),
                                                interpolation=cv2.INTER_NEAREST) > 0
        masks, semantic = infer_screen_masks(
            frames, camera, args.semantic_model, args.semantic_config,
            max_prompts=args.semantic_max_prompts, repo=args.semantic_repo,
            progress=lambda i, n: progress(i, dict(stage='semantic', frame=i, total=n)),
            evidence_callback=record_evidence)
    renderer = LayeredRenderer(frames, camera, masks,
                               donor_world_masks=donor_world,
                               analysis_width=args.analysis_width or None, progress=progress)
    if args.semantic_model is not None:
        renderer.segmentation = semantic
    analysis = dict(camera=camera.matrices, screen=np.packbits(renderer.masks, axis=-1),
                    shape=renderer.masks.shape)
    if donor_world is not None:
        analysis['donor_world'] = np.packbits(donor_world, axis=-1)
    np.savez_compressed(args.out / 'analysis.npz', **analysis)
    print('Segmentation ready: %.3f%% screen-held' % (100 * renderer.masks.mean()), flush=True)
    output_count = math.ceil(n * fps / source_fps)
    pw = min(960, w)
    ph = int(round(h * pw / w)) // 2 * 2
    encoders = []
    lossless_digest = hashlib.sha256()
    report = dict(input=str(args.shot.resolve()), input_frames=n, size=[w, h],
                  input_fps=str(source_fps), output_fps=str(fps), output_frames=output_count,
                  analysis_width=(semantic[0]['analysis_width'] if semantic else min(args.analysis_width or w, w)),
                  segmentation_method='sam2_motion' if args.semantic_model else 'motion',
                  camera=camera_info, segmentation=renderer.segmentation, render=[])
    report['exports'] = dict(preview='8-bit YUV420 H.264 CRF16',
                              preview_size=[w + w % 2, h + h % 2],
                              preview_padding='right/bottom only; analysis and lossless geometry unchanged',
                              lossless='16-bit RGB FFV1' if args.lossless else None,
                              png_frames=bool(args.save_frames))
    report['code_sha256'] = initial_hashes
    report['source_manifest'] = source_manifest
    report['semantic_model'] = semantic_model
    report['donor_policy'] = (args.semantic_donor_policy if args.semantic_model else 'classical_mask')
    if donor_world is not None:
        report['donor_evidence'] = dict(eligible_fraction=float(donor_world.mean()),
            scope='source-only world-favoring motion score <= -1; heuristic evidence, not ground truth')
    report['versions'] = {name: metadata.version(name) for name in ('numpy', 'scipy', 'opencv-python-headless')}
    try:
        video = encoder(args.out / 'converted.mp4', (w, h), fps)
        encoders.append(video)
        comparison = encoder(args.out / 'comparison.mp4', (pw * 2, ph + 32), fps)
        encoders.append(comparison)
        lossless = None
        if args.lossless:
            lossless = lossless_encoder(args.out / 'lossless.mkv', (w, h), fps)
            encoders.append(lossless)
        for k in range(output_count):
            timestamp = float(k * source_fps / fps)
            rendered, info = renderer.render(timestamp, return_info=True)
            info['output_frame'] = k
            report['render'].append(info)
            video.stdin.write(preview(rendered).tobytes())
            if lossless:
                payload = output16(rendered).tobytes()
                lossless_digest.update(payload)
                lossless.stdin.write(payload)
            current = min(int(np.floor(timestamp + 1e-8)), n - 1)
            panels = [cv2.resize(preview(x), (pw, ph), interpolation=cv2.INTER_AREA)
                      for x in (frames[current], rendered)]
            strip = np.zeros((ph + 32, pw * 2, 3), np.uint8)
            strip[32:] = np.hstack(panels)
            for x, label in ((0, 'Source timing'), (pw, 'Layered 60 fps')):
                cv2.putText(strip, label, (x + 12, 23), cv2.FONT_HERSHEY_SIMPLEX,
                            .6, (230, 230, 230), 1, cv2.LINE_AA)
            comparison.stdin.write(strip.tobytes())
            if args.save_frames:
                save16(str(args.out / 'frames' / ('f%05d.png' % k)),
                       output16(rendered))
            if k % 30 == 0:
                print('Output %d/%d, %.1fs' % (k, output_count, time.monotonic() - start), flush=True)
            if k % 60 == 15:
                cv2.imwrite(str(args.out / ('comparison-%04d.jpg' % k)), strip)
            if current > 1:
                renderer.release_before(current - 1)
    finally:
        finish_encoders(encoders)
    if args.lossless:
        report['exports']['lossless_pixel_sha256'] = lossless_digest.hexdigest()
    report['layers'] = renderer.diagnostics
    report['seconds'] = time.monotonic() - start
    report['source_reconstruction_max'] = max(
        float(np.abs(renderer.render(i) - frames[i]).max()) for i in range(n))
    final_hashes = code_hashes()
    report['code_files_changed_during_run'] = [name for name in initial_hashes
                                              if initial_hashes[name] != final_hashes[name]]
    report['status'] = 'complete'
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, default=lambda v:
        v.tolist() if isinstance(v, np.ndarray) else float(v)))
    print('Done: %s (%.1fs)' % (args.out, report['seconds']), flush=True)


if __name__ == '__main__':
    main()
