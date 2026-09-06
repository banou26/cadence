#!/usr/bin/env python3
"""Full-shot layered native experiment. No legacy video-frame fallback.

Motion, instance masks, opaque contours and unobserved background completion are
explicit model assumptions. This is an experimental preview, not an accuracy claim.
"""
import argparse
from collections import OrderedDict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.cels import TransformTrack
from cadence.foreground_color_control import estimate_foreground_colors
from cadence.native_atlas import build_atlas, render_atlas, warp
from probes.recover_observed_backgrounds import reference_geometry
from probes.render_battle_layers import assign_coverage
from probes.render_exposure_control import exposure_schedule, start_encoder, verify_video
from tools.layered import finish_encoders


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def preview_panel(source, result, index, *, native=False):
    h, w = source.shape[:2]
    if not native:
        source = cv2.resize(source, (960, 540), interpolation=cv2.INTER_AREA)
        result = cv2.resize(result, (960, 540), interpolation=cv2.INTER_AREA)
        h, w = 540, 960
    header = np.zeros((64, w * 2, 3), np.uint8)
    for x, text in [(12, 'Original'), (w + 12, 'New layered technique | FULL clip | experimental')]:
        cv2.putText(header, text, (x, 24), cv2.FONT_HERSHEY_SIMPLEX, .58, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(header, 'Frame %d | %.3f s | inferred contours / hidden pixels / weak motion remain assumptions' %
        (index, index / 60), (12, 50), cv2.FONT_HERSHEY_SIMPLEX, .47, (205, 205, 205), 1, cv2.LINE_AA)
    return np.vstack([header, np.hstack([source, result])])


def depth_order(names):
    # Declared prototype depth, not an inferred amodal scene graph.
    early = ['entering_right_human', 'entering_right_bear', 'entering_middle_bear',
             'left_rear_bear', 'right_archer', 'right_bear', 'lower_bear', 'left_edge_bear',
             'left_edge_human', 'hooded_caster', 'central_human']
    ordered = [name for name in early if name in names]
    ordered += [name for name in names if name not in ordered]
    if 'foreground_blond_archer' in ordered:
        ordered.remove('foreground_blond_archer')
        ordered.append('foreground_blond_archer')
    return [names.index(name) for name in ordered]


def source_coefficients(image, background, observed, alpha):
    """Bounded P+Q transfer allows positive light, not just ordinary alpha RGB."""
    q = 1 - alpha
    p = image - q[..., None] * background
    soft = (alpha > 0) & (alpha < 1)
    failed = soft & ((p < 0).any(axis=2) | (p > 255).any(axis=2))
    additive = soft & (p > 255 * alpha[..., None]).any(axis=2)
    if failed.any():
        estimated = estimate_foreground_colors(image, alpha)
        p[failed] = estimated['offset_ml'][failed]
    p[alpha == 0] = 0
    p[alpha == 1] = image[alpha == 1]
    return np.clip(p, 0, 255).astype(np.float32), soft & (~observed | failed | additive)


class FullRenderer:
    def __init__(self, frames, masks, atlas, motion, cameras, matte_directory=None):
        self.frames, self.masks, self.atlas = frames, masks, atlas
        self.motion, self.cameras = motion, cameras
        self.names = list(map(str, motion['group_names']))
        self.order = depth_order(self.names)
        self.camera = TransformTrack(np.arange(len(frames)), cameras)
        self.matte_directory, self.cache = matte_directory, OrderedDict()
        self.preparation = {}
        self.matte_hashes = {}

    def prepare(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        image, masks = self.frames[index], self.masks[index]
        alpha = masks.any(axis=0).astype(np.float32)
        alpha_mode = 'supplied binary opaque instance extent'
        if self.matte_directory is not None:
            path = self.matte_directory / f'source-{index:05d}.npz'
            if not path.exists():
                raise ValueError('full-shot matting must not silently fall back: ' + str(path))
            with np.load(path, allow_pickle=False) as data:
                supplied = data['alpha']
                if supplied.shape != alpha.shape or not np.isfinite(supplied).all() or supplied.min() < 0 or supplied.max() > 1:
                    raise ValueError('malformed native alpha: ' + str(path))
                if 'source_pixel_sha256' in data:
                    expected = str(data['source_pixel_sha256'].item())
                    if expected != self.motion['source_pixel_sha256'][index]:
                        raise ValueError('matte source pixels differ')
                alpha = supplied.copy()
            self.matte_hashes[str(path.resolve())] = sha(path)
            alpha_mode = 'supplied opaque-contour and narrow-edge model; not measured alpha'
        background, observed = render_atlas(self.frames, self.atlas, self.cameras[index], image.shape[:2])
        p, inferred = source_coefficients(image, background, observed, alpha)
        parts = assign_coverage(masks, alpha, self.order)
        # Clear mixed source pixels plus one complete bilinear footprint. This
        # erasure support is not reused as foreground opacity.
        erase = cv2.dilate((alpha > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        result = dict(alpha=alpha, parts=parts, offset=p, inferred=inferred, erase=erase)
        self.preparation[index] = dict(alpha_mode=alpha_mode, inferred_soft_colors=int(inferred.sum()),
                                      soft_pixels=int(((alpha > 0) & (alpha < 1)).sum()))
        self.cache[index] = result
        self.cache.move_to_end(index)
        while len(self.cache) > 5:
            self.cache.popitem(last=False)
        return result

    def render(self, time):
        if not np.isfinite(float(time)) or not 0 <= float(time) < len(self.frames):
            raise ValueError('time outside full source exposure interval')
        n = min(int(time), len(self.frames) - 1)
        shape = self.frames.shape[1:3]
        # The last source exposure has no future observation: hold its endpoint.
        camera = self.camera.at(min(float(time), len(self.frames) - 1))
        background, observed = render_atlas(self.frames, self.atlas, camera, shape)
        relative = camera @ np.linalg.inv(self.cameras[n])
        prepared = self.prepare(n)
        donors, translations, active, matrices = [], [], [], []
        for group in self.order:
            present = bool(prepared['parts'][group].any())
            desired = np.array([np.interp(float(time), np.arange(len(self.frames)),
                self.motion['desired_position_xy'][:, group, axis]) for axis in range(2)])
            delta = desired - self.motion['observed_position_xy'][n, group] if present else np.zeros(2)
            matrix = np.eye(3)
            matrix[:2, 2] = delta
            donors.append(n)
            translations.append(delta.tolist())
            active.append(present)
            matrices.append(matrix)
        # Equal placement reduces the composite to one original-source warp.
        # This is a transform invariant, not a source-timestamp bypass.
        collapsed = all(not present or np.allclose(matrix, relative, rtol=0, atol=1e-9)
                        for present, matrix in zip(active, matrices))
        canvas = warp(self.frames[n], relative, shape)
        footprint = warp(np.ones(shape, np.float32), relative, shape) == 1
        erase = np.zeros(shape, bool) if collapsed else warp(prepared['erase'].astype(np.float32), relative, shape) > 0
        take = erase | ~footprint
        canvas[take] = background[take]
        inferred = take & ~observed
        for group, present, matrix in zip(self.order, active, matrices):
            # Use the actual current source observation of a held drawing. Its
            # measured registration removes within-hold source jitter without
            # reusing background/occluders from an earlier source exposure.
            if collapsed or not present:
                continue
            alpha = prepared['parts'][group]
            p = np.where((alpha > 0)[..., None], prepared['offset'], 0)
            coverage = warp(alpha, matrix, shape)
            contribution = warp(p, matrix, shape)
            canvas = contribution + (1 - coverage[..., None]) * canvas
            moved_inferred = warp(prepared['inferred'].astype(np.float32), matrix, shape) > 0
            inferred = (inferred & (coverage < 1)) | (moved_inferred & (coverage > 0))
        return np.clip(canvas, 0, 255), dict(source=n, layer_donors=donors,
            layer_translations_xy=translations, layer_active=active,
            background_inferred_pixels=int((take & ~observed).sum()),
            inferred_pixels=int(inferred.sum()), placement_collapsed_to_source_warp=collapsed,
            renderer='full_shot_layered', legacy_video_fallback=False)


def run(args):
    if args.out.exists():
        raise ValueError('choose a new output directory')
    camera_report = json.loads(args.camera.read_text())
    placement_report = json.loads((args.placement / 'report.json').read_text())
    if camera_report.get('status') != 'complete' or placement_report.get('status') != 'complete':
        raise ValueError('completed source-bound inputs required')
    paths = sorted(args.source.glob('f*.png'))
    cameras = np.asarray(camera_report['camera']['matrices'])
    with np.load(args.placement / 'placements.npz', allow_pickle=False) as data:
        motion = {key: data[key].copy() for key in data.files}
    if len(paths) != len(cameras) or motion['observed_position_xy'].shape[:2] != (len(paths), len(motion['group_names'])):
        raise ValueError('full source/motion interval mismatch')
    if not np.isfinite(motion['observed_position_xy']).all() or not np.isfinite(motion['desired_position_xy']).all():
        raise ValueError('a full finite model with explicit assumptions is required')
    frames, masks, pixel_hashes = [], [], []
    input_hashes = {str(path.resolve()): sha(path) for path in [args.camera, args.placement / 'report.json', args.placement / 'placements.npz']}
    for index, path in enumerate(paths):
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        expected = camera_report['source_manifest'][index]
        if raw is None or raw.dtype != np.uint16 or hashlib.sha256(raw.tobytes()).hexdigest() != expected['pixel_sha256']:
            raise ValueError('native source differs from camera calibration')
        pixel_hashes.append(expected['pixel_sha256'])
        frames.append(raw.astype(np.float32) / 257)
        mask_path = args.masks / f'source-{index:05d}' / 'masks.npz'
        with np.load(mask_path, allow_pickle=False) as data:
            if not np.array_equal(data['object_ids'], motion['object_ids']) or int(data['source_index']) != index:
                raise ValueError('mask identity/index differs from placement')
            value = data['masks'].copy()
        if value.dtype != bool or value.shape != (len(motion['group_names']), *raw.shape[:2]):
            raise ValueError('mask geometry differs')
        masks.append(value)
        input_hashes[str(mask_path.resolve())] = sha(mask_path)
    for row in placement_report['masks_manifest']:
        if input_hashes.get(str(Path(row['path']).resolve())) != row['sha256']:
            raise ValueError('placement was measured with different masks')
    if args.mattes is not None:
        matte_report_path = args.mattes / 'report.json'
        matte_report = json.loads(matte_report_path.read_text())
        if matte_report.get('status') != 'complete' or matte_report.get('source_indices') != list(range(len(paths))):
            raise ValueError('matting must cover the complete source shot before export')
        for index in range(len(paths)):
            path = args.mattes / f'source-{index:05d}.npz'
            if not path.exists() or sha(path) != matte_report['artifact_sha256'][path.name]:
                raise ValueError('missing or changed native matte: ' + str(path))
        for path, expected in input_hashes.items():
            if '/source-' in path and matte_report['input_sha256'].get(path) != expected:
                raise ValueError('matting was generated with different instance masks')
        input_hashes[str(matte_report_path.resolve())] = sha(matte_report_path)
    frames, masks = np.stack(frames), np.stack(masks)
    motion['source_pixel_sha256'] = pixel_hashes
    args.out.mkdir(parents=True)
    atlas_path = args.atlas or args.out / 'atlas.npz'
    if args.atlas is not None:
        with np.load(atlas_path, allow_pickle=False) as data:
            atlas = {key: data[key].copy() for key in data.files}
        if not np.array_equal(atlas['camera'], cameras):
            raise ValueError('atlas camera mismatch')
        binding = json.loads(atlas_path.with_suffix('.json').read_text())
        expected_masks = [input_hashes[str((args.masks / f'source-{index:05d}' / 'masks.npz').resolve())]
                          for index in range(len(paths))]
        if binding['source_pixel_sha256'] != pixel_hashes or binding['mask_sha256'] != expected_masks:
            raise ValueError('atlas was built from different source pixels or masks')
        input_hashes[str(atlas_path.with_suffix('.json').resolve())] = sha(atlas_path.with_suffix('.json'))
    else:
        reference, shape = reference_geometry(cameras, frames.shape[:3])
        atlas = build_atlas(frames, masks.any(axis=1), cameras, reference, shape,
            progress=lambda n, total, observed: print('background atlas %d/%d rows; %d conditional pixels' % (n, total, observed), flush=True))
        np.savez_compressed(atlas_path, **atlas)
    input_hashes[str(atlas_path.resolve())] = sha(atlas_path)
    renderer = FullRenderer(frames, masks, atlas, motion, cameras, args.mattes)
    rate, source_rate = Fraction(60), Fraction(24000, 1001)
    times = exposure_schedule(len(frames), source_rate, rate)
    producers = [Path(__file__), ROOT / 'cadence/native_atlas.py', ROOT / 'cadence/foreground_color_control.py',
                 ROOT / 'probes/render_battle_layers.py', ROOT / 'probes/render_exposure_control.py']
    producer_hashes = {str(path.relative_to(ROOT)): sha(path) for path in producers}
    report = dict(status='running', quality_accepted=False, artifact_free_target_met=False,
        source=str(args.source.resolve()), source_manifest=camera_report['source_manifest'],
        source_fps=str(source_rate), output_fps=str(rate), output_frames=len(times),
        scope='New full-shot layered renderer on every output; no legacy video frames read or spliced',
        legacy_video_inputs=[], legacy_video_fallback=False, source_rgb_denoised=False,
        automatic_instance_recovery=False, all_visible_instances_covered=False,
        thin_accessories_complete=False, held_alpha_temporally_consistent=False,
        geometry='per-instance translation, artwork observed at current source exposure; no pose morph or crossfade',
        assumptions=placement_report['assumptions'] + ['Supplied semantic contours and declared depth are inferred.',
            'Background donors selected by masked temporal color consensus are conditional on segmentation.',
            'Unobserved background uses fixed-atlas spatial NS completion, explicitly inferred.',
            'Positive bounded P+Q offsets permit inferred additive light; they are not measured foreground RGB.',
            'Source-specific inferred contours can vary within held artwork; temporal matte consistency is not guaranteed.',
            'Source complement retains original observations; separately moving unsegmented objects, accessories and effects remain unresolved.'],
        layer_names=[renderer.names[slot] for slot in renderer.order], input_sha256=input_hashes,
        placement=str(args.placement.resolve()), masks=str(args.masks.resolve()), matte_directory=str(args.mattes) if args.mattes else None,
        atlas=dict(path=str(atlas_path.resolve()), shape=list(atlas['observed'].shape),
                   conditional_observed_pixels=int(atlas['observed'].sum()), inferred_pixels=int(atlas['inferred'].sum())),
        code_sha256=producer_hashes, frame_ledger=[], exports={})
    for path in producers:
        target = args.out / 'producer' / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    h, w = frames.shape[1:3]
    outputs = [('candidate-rgb8.mp4', (w, h), True), ('candidate-preview.mp4', (w, h), False),
               ('comparison.mp4', (1920, 604), False), ('comparison-native.mp4', (w * 2, h + 64), False)]
    processes, digests = [], {}
    try:
        for name, size, rgb in outputs:
            process, _ = start_encoder(args.out / name, size, rate, rgb=rgb)
            processes.append(process)
            digests[name] = hashlib.sha256()
        for index, time in enumerate(times):
            pixels, ledger = renderer.render(time)
            result = np.rint(pixels).astype(np.uint8)
            source = np.rint(frames[ledger['source']]).astype(np.uint8)
            images = [result, result, preview_panel(source, result, index), preview_panel(source, result, index, native=True)]
            for process, (name, _, _), image in zip(processes, outputs, images):
                process.stdin.write(image.tobytes())
                digests[name].update(image.tobytes())
            report['frame_ledger'].append(dict(output=index, source_time=str(time), **ledger))
            if index in [0, 6, 12, 25, 30, 60, 100, 150, 200, len(times) - 1]:
                cv2.imwrite(str(args.out / f'review-{index:05d}.png'), images[2])
            if index % 10 == 0:
                print('new layered frame %d/%d; inferred %d' % (index + 1, len(times), ledger['inferred_pixels']), flush=True)
        finish_encoders(processes)
        processes.clear()
        for name, _, rgb in outputs:
            report['exports'][name] = verify_video(args.out / name, rate, len(times), digests[name].hexdigest() if rgb else None)
        report.update(status='complete', source_preparation=renderer.preparation, matte_sha256=renderer.matte_hashes)
        for path, expected in {**input_hashes, **renderer.matte_hashes}.items():
            if sha(path) != expected:
                raise ValueError('input changed during export: ' + path)
        for name, expected in producer_hashes.items():
            if sha(ROOT / name) != expected:
                raise ValueError('producer changed during export: ' + name)
    except BaseException as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        if processes:
            finish_encoders(processes)
        (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('work/shots/street-busy'))
    parser.add_argument('--camera', type=Path, default=Path('work/video-review/exposure-control-v1/street-busy/report.json'))
    parser.add_argument('--masks', type=Path, required=True)
    parser.add_argument('--placement', type=Path, required=True)
    parser.add_argument('--mattes', type=Path)
    parser.add_argument('--atlas', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    run(args)


if __name__ == '__main__':
    main()
