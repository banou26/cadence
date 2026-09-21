"""Compare originals and saved-layer candidates at24fps; artwork changes require opt-in.

Native diagnostic: common-coverage and newly observed errors precede display quantization.
The H.264 video and8-bit PNG are viewing aids, not60fps or artifact-free results.
"""
import argparse
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from support_diagnostic import digest, integer, picture, verify
from plate_alpha import checkerboard, over_state, read_plate, sample_plate
from layer_files import state_paths
from result_paths import RESULT_ROOT, result_directory, validate_result_directory


LABELS = ('ORIGINAL', 'REFERENCE LAYERS', 'FILLED PLATE (GUESS)')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def review_outputs(output, names, protected):
    """Permit only owned regular files, never source files or linked destinations."""
    output = validate_result_directory(output)
    require(not output.exists() or output.is_dir(), 'review output must be a directory')
    protected = {Path(path).resolve() for path in protected}
    paths = {}
    for name in names:
        require(Path(name).name == name, 'review filenames must be direct children')
        path = output/name
        require(not path.is_symlink(), 'review output may not be a symlink')
        require(path.resolve() not in protected, 'review output overlaps an input file')
        require(not path.exists() or path.is_file(), 'review output must be a regular file')
        require(not path.exists() or path.stat().st_nlink == 1, 'review output may not be a hard link')
        paths[name] = path
    return paths


def manifest_path(directory, manifest_name='layers.json'):
    require(isinstance(manifest_name, (str, Path)), 'manifest must be a local JSON filename')
    name = Path(manifest_name)
    require(not name.is_absolute() and name.name == str(manifest_name) and name.suffix == '.json',
            'manifest must be a local JSON filename')
    path = directory/name
    require(not path.is_symlink() and path.resolve().parent == directory,
            'manifest must be inside its layer directory without symlinks')
    return path


def manifest(directory, manifest_name='layers.json'):
    directory = Path(directory).resolve()
    path = manifest_path(directory, manifest_name)
    raw = path.read_bytes()
    scene = json.loads(raw)
    count = integer(scene['frames'], 1)
    width, height = [integer(value, 1) for value in scene['size']]
    spots = np.asarray(scene['plate']['at'], np.float64)
    require(spots.shape == (count, 2) and np.isfinite(spots).all(), 'invalid camera poses')
    plate = (directory/scene['plate']['file']).resolve()
    require(plate.parent == directory, 'plate must be inside its layer directory')
    bindings, states, placements, ids = {str(path): hashlib.sha256(raw).hexdigest(), str(plate): digest(plate)}, [], {}, set()
    for layer in scene['layers']:
        lid = integer(layer['layer'], 1)
        require(lid not in ids, 'duplicate layer ID')
        ids.add(lid)
        files = state_paths(directory, layer)
        states.extend(files)
        used = set()
        for item in layer['placements']:
            frame, state = integer(item['frame'], 0), integer(item['state'], 0)
            require(frame < count and state < len(files) and frame not in used, 'invalid placement association')
            used.add(frame)
            placements.setdefault(frame, []).append((files[state], integer(item['x']), integer(item['y'])))
    for state in states:
        require(state.resolve().is_relative_to(directory), 'state escapes layer directory')
        bindings[str(state)] = digest(state)
    return scene, plate, states, placements, bindings


def metrics(original, before, after, before_opacity=None, after_opacity=None):
    require(original.shape == before.shape == after.shape and original.ndim == 3
        and original.shape[2] == 3 and all(np.isfinite(a).all() for a in (original, before, after)),
        'finite matching BGR arrays required')
    opacity = [np.ones(original.shape[:2], np.float32) if a is None else a
        for a in (before_opacity, after_opacity)]
    require(all(a.shape == original.shape[:2] and np.isfinite(a).all()
        and np.all((a >= 0) & (a <= 1)) for a in opacity), 'valid matching opacity arrays required')
    known = [a == 1 for a in opacity]
    common = known[0] & known[1]
    old_error, new_error = [np.abs(a-original).max(axis=2) for a in (before, after)]
    old, new = old_error[common], new_error[common]
    added = new_error[~known[0] & known[1]]
    row = dict(pixels=int(common.size), compared_pixels=int(common.sum()),
        before_unknown_pixels=int((~known[0]).sum()), after_unknown_pixels=int((~known[1]).sum()),
        newly_unknown_pixels=int((known[0] & ~known[1]).sum()), newly_observed_pixels=int((~known[0] & known[1]).sum()),
        changed_composite_pixels=int((np.any(before != after, axis=2) | (opacity[0] != opacity[1])).sum()),
        before_error_sum=float(old.sum(dtype=np.float64)), after_error_sum=float(new.sum(dtype=np.float64)),
        before_mean_max_channel_error=float(old.mean(dtype=np.float64)) if old.size else None,
        after_mean_max_channel_error=float(new.mean(dtype=np.float64)) if new.size else None,
        before_max_error=float(old.max()) if old.size else None, after_max_error=float(new.max()) if new.size else None,
        maximum_error_increase=float((new-old).max()) if old.size else None,
        newly_observed_error_sum=float(added.sum(dtype=np.float64)) if added.size else None,
        newly_observed_mean_max_channel_error=float(added.mean(dtype=np.float64)) if added.size else None,
        newly_observed_max_error=float(added.max()) if added.size else None,
        positive_error_increase_sum=float(np.maximum(new-old, 0).sum(dtype=np.float64)))
    for limit in (10, 30):
        a, b = old > limit, new > limit
        row.update({f'before_over{limit}': int(a.sum()), f'after_over{limit}': int(b.sum()),
            f'new_bad_over{limit}': int((~a & b).sum()), f'healed_over{limit}': int((a & ~b).sum()),
            f'newly_observed_over{limit}': int((added > limit).sum())})
    return row


def comparison_frame(images, panel_width=640, *, exact_height=None, labels=LABELS):
    height, width = images[0].shape[:2]
    ph = max(2, 2*round(height*panel_width/width/2)) if exact_height is None else exact_height
    require(len(images) == len(labels), 'image/label count differs')
    output = np.full((ph+32, panel_width*len(images), 3), 24, np.uint8)
    for column, (image, label) in enumerate(zip(images, labels)):
        resized = cv2.resize(image, (panel_width, ph), interpolation=cv2.INTER_AREA)
        output[32:, column*panel_width:(column+1)*panel_width] = np.clip(np.rint(resized), 0, 255).astype(np.uint8)
        if panel_width >= 32:
            tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1., 1)[0][0]
            cv2.putText(output, label, (column*panel_width+6, 23), cv2.FONT_HERSHEY_SIMPLEX,
                min(.6, (panel_width-12)/tw), (240, 240, 240), 1, cv2.LINE_AA)
    return output


def encode(path, frames, shape, count):
    with tempfile.NamedTemporaryFile(prefix='.'+path.stem+'-', suffix=path.suffix,
                                     dir=path.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        result = _encode(staging, frames, shape, count)
        staging.replace(path)
        result['path'] = str(path)
        return result
    finally:
        staging.unlink(missing_ok=True)


def _encode(path, frames, shape, count):
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-s', f'{shape[1]}x{shape[0]}', '-r', '24', '-i', '-', '-an', '-c:v', 'libx264',
        '-crf', '18', '-preset', 'fast', '-tune', 'fastdecode', '-pix_fmt', 'yuv420p',
        '-bf', '0', '-threads', '1', '-movflags', '+faststart', '-video_track_timescale', '24', str(path)]
    with tempfile.TemporaryFile(dir=path.parent) as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
        written = 0
        try:
            for image in frames:
                require(image.dtype == np.uint8 and image.shape == shape and written < count, 'invalid encoded frame')
                raw = np.ascontiguousarray(image).tobytes()
                require(process.stdin.write(raw) == len(raw), 'partial encoder write')
                written += 1
            process.stdin.close()
            code = process.wait(timeout=120)
            log.seek(0)
            require(code == 0, 'ffmpeg failed: '+log.read().decode(errors='replace'))
            require(written == count, 'incomplete comparison frame sequence')
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if not process.stdin.closed:
                try:
                    process.stdin.close()
                except OSError:
                    pass
    probe = ['ffprobe', '-v', 'error', '-count_frames', '-show_entries',
        'stream=codec_type,codec_name,width,height,pix_fmt,avg_frame_rate,time_base,duration_ts,nb_read_frames:'
        'frame=best_effort_timestamp', '-of', 'json', str(path)]
    data = json.loads(subprocess.run(probe, capture_output=True, text=True, check=True, timeout=120).stdout)
    require(len(data['streams']) == 1, 'one comparison video stream required')
    stream = data['streams'][0]
    clock = Fraction(stream['time_base'])
    require(stream['codec_name'] == 'h264' and stream['codec_type'] == 'video' and stream['pix_fmt'] == 'yuv420p'
        and [stream['height'], stream['width'], 3] == list(shape) and int(stream['nb_read_frames']) == count
        and Fraction(stream['avg_frame_rate']) == 24 and int(stream['duration_ts'])*clock == Fraction(count, 24)
        and [int(row['best_effort_timestamp'])*clock for row in data['frames']] == [Fraction(i, 24) for i in range(count)],
        'comparison codec/dimensions/full24fps presentation clock differs')
    return dict(path=str(path), frames=count, fps=24, width=shape[1], height=shape[0],
        duration=str(Fraction(count, 24)), codec='h264', clock_verified=True, command=command)


def run(shot, before, after, output=None, *, panel_width=640, after_label=None,
        allow_artwork_changes=False, hide_baseline=False,
        before_manifest='layers.json', after_manifest='layers.json'):
    output = result_directory(after, output)
    shot, before, after, output = [Path(p).resolve() for p in (shot, before, after, output)]
    require(output in (after, after/'review', RESULT_ROOT/'aligned', RESULT_ROOT/'diagnostics')
        or all(not output.is_relative_to(p) for p in (shot, before, after)),
        'output must be outside inputs or the candidate directory')
    require(type(panel_width) is int and panel_width >= 64 and panel_width % 2 == 0, 'even panel width >=64 required')
    require(type(allow_artwork_changes) is bool and type(hide_baseline) is bool, 'comparison options must be boolean')
    require(after_label is None or isinstance(after_label, str) and bool(after_label.strip())
        and after_label.isascii() and not any(c in after_label for c in '\r\n\t'), 'nonempty single-line ASCII after label required')
    a, b = manifest(before, before_manifest), manifest(after, after_manifest)
    manifest_paths = [manifest_path(directory, name)
        for directory, name in ((before, before_manifest), (after, after_manifest))]
    same_reference = manifest_paths[0] == manifest_paths[1]
    first, second = json.loads(json.dumps(a[0])), json.loads(json.dumps(b[0]))
    first['plate']['file'] = second['plate']['file'] = '<plate>'
    for scene in (first, second):
        for layer in scene['layers']:
            layer.pop('files', None)
    require(first['shot'] == second['shot'] == shot.name and first['frames'] == second['frames']
        and first['size'] == second['size'], 'shot, frame count, and screen size must match')
    state_registries = [{f'{layer["layer"]}:{index}': pack[4][str(path)]
        for layer in pack[0]['layers'] for index, path in enumerate(state_paths(directory, layer))}
        for pack, directory in ((a, before), (b, after))]
    artwork_changed = state_registries[0] != state_registries[1]
    placements_changed = ([(layer['layer'], layer['placements']) for layer in first['layers']]
        != [(layer['layer'], layer['placements']) for layer in second['layers']])
    if not allow_artwork_changes:
        require(first == second, 'only the plate may differ; scene/placements changed')
        require(not artwork_changed, 'saved artwork changed')
    count, (width, height) = first['frames'], first['size']
    sources = sorted(shot.glob('f*.png'))
    require([p.name for p in sources] == [f'f{i:05d}.png' for i in range(count)], 'original frame roster differs')
    bindings = {**a[4], **b[4], **{str(p): digest(p) for p in sources}}
    mask_path = after/'plate-unknown-mask.png'
    if manifest_paths[1].name == 'layers.json' and mask_path.exists():
        bindings[str(mask_path)] = digest(mask_path)
    for name in ('compare_layers.py', 'test_compare_layers.py', 'support_diagnostic.py', 'reconstruct.py', 'plate_alpha.py', 'layer_files.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    verify(bindings)
    plates = [read_plate(pack[1]) for pack in (a, b)]
    same_plate_shape = plates[0][0].shape == plates[1][0].shape
    if not allow_artwork_changes:
        require(same_plate_shape, 'candidate plate dimensions changed')
    same_plate_geometry = same_plate_shape and first['plate']['at'] == second['plate']['at']
    if after_label is None:
        after_label = ('LATEST LAYERS' if same_reference else 'CANDIDATE LAYERS' if allow_artwork_changes else
            'CLAUDE + UNKNOWN MASK' if np.any(plates[1][1] < 1) else LABELS[2])
    labels = (LABELS[0], LABELS[1], after_label)
    video_labels = (labels[0], labels[2]) if hide_baseline else labels
    for state in (*a[2], *b[2]):
        picture(state, 4)
    owned = review_outputs(output, ('comparison.mp4', 'comparison-report.json',
        'worst-new-damage.png', 'plate-before-after.png', 'plate-unknown-detail.png'), bindings)
    output.mkdir(parents=True, exist_ok=True)
    owned['comparison-report.json'].unlink(missing_ok=True)
    owned['plate-unknown-detail.png'].unlink(missing_ok=True)
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    state_image = lru_cache(maxsize=8)(lambda path: picture(path, 4))
    rows, totals, worst, outputs, detail = [], {}, {}, {}, None

    def frames():
        for index, path in enumerate(sources):
            original = picture(path, 3).astype(np.float32)/np.float32(257)
            require(original.shape == (height, width, 3), 'original shape differs from manifest')
            composites = []
            for pack, (plate, alpha) in zip((a, b), plates):
                image, opacity = sample_plate(plate, alpha, *pack[0]['plate']['at'][index], height, width)
                for state, x, y in pack[3].get(index, []):
                    over_state(image, opacity, state_image(state), x, y)
                composites.append((image, opacity))
            row = metrics(original, composites[0][0], composites[1][0], composites[0][1], composites[1][1])
            images = [original, *[checkerboard(*composite) for composite in composites]]
            rows.append(dict(frame=index, **row))
            for key, value in row.items():
                if '_mean_' in key:
                    continue
                if key.endswith('max_error') or key == 'maximum_error_increase':
                    previous = totals.get(key)
                    totals[key] = value if previous is None else previous if value is None else max(previous, value)
                else:
                    totals[key] = (totals.get(key) or 0)+value if value is not None else totals.get(key)
            rank = (row['new_bad_over30'], row['new_bad_over10'], row['positive_error_increase_sum'])
            if not worst or rank > tuple(worst['rank']):
                target = output/'worst-new-damage.png'
                require(cv2.imwrite(str(target), comparison_frame(images, width, exact_height=height, labels=labels)), 'failed to write diagnostic still')
                worst.update(frame=index, rank=list(rank), path=str(target), panel_width=width,
                    has_new_threshold_crossings=bool(row['new_bad_over10'] or row['new_bad_over30']))
            print(f'{shot.name}: {index+1}/{count}', flush=True)
            yield comparison_frame([images[0], images[2]] if hide_baseline else images,
                                   panel_width, labels=video_labels)

    try:
        plate_labels = ('REFERENCE PLATE', after_label)
        overview = output/'plate-before-after.png'
        overview_width = min(1600, max(plate[0].shape[1] for plate in plates))
        require(cv2.imwrite(str(overview), np.concatenate([comparison_frame([checkerboard(*plate)], overview_width, labels=(label,))
            for plate, label in zip(plates, plate_labels)], axis=0)), 'failed to write plate overview')
        outputs[str(overview)] = digest(overview)
        if str(mask_path) in bindings:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            require(mask is not None and mask.dtype in (np.uint8, np.uint16)
                and mask.shape == plates[1][0].shape[:2], 'unknown mask must be plate-sized grayscale8/16bit')
        else:
            mask = plates[1][1] < 1
        ys, xs = np.nonzero(mask)
        if xs.size and same_plate_geometry:
            x0, y0 = max(0, int(xs.min())-32), max(0, int(ys.min())-32)
            x1, y1 = min(mask.shape[1], int(xs.max())+33), min(mask.shape[0], int(ys.max())+33)
            target = output/'plate-unknown-detail.png'
            require(cv2.imwrite(str(target), comparison_frame([checkerboard(p[y0:y1, x0:x1], alpha[y0:y1, x0:x1]) for p, alpha in plates],
                min(960, x1-x0), labels=plate_labels)), 'failed to write plate detail')
            outputs[str(target)] = digest(target)
            detail = dict(path=str(target), bounds_xyxy=[x0, y0, x1, y1],
                mask_path=str(mask_path) if str(mask_path) in bindings else None,
                mask_source='mask file' if str(mask_path) in bindings else 'plate alpha')
        shape = (max(2, 2*round(height*panel_width/width/2))+32, panel_width*len(video_labels), 3)
        movie = encode(owned['comparison.mp4'], frames(), shape, count)
        require(len(rows) == count and sorted(shot.glob('f*.png')) == sources, 'original sequence changed or incomplete')
        verify(bindings)
        for arm in ('before', 'after'):
            totals[arm+'_mean_max_channel_error'] = totals[arm+'_error_sum']/totals['compared_pixels'] if totals['compared_pixels'] else None
        totals['newly_observed_mean_max_channel_error'] = (totals['newly_observed_error_sum']/totals['newly_observed_pixels']
            if totals['newly_observed_pixels'] else None)
        outputs.update({str(path): digest(path) for path in (Path(movie['path']), Path(worst['path']))})
        verify(outputs)
        report = dict(status='complete_native_layer_comparison' if allow_artwork_changes else 'complete_native_plate_comparison',
            comparison_mode='independent_layers' if allow_artwork_changes else 'plate_only',
            artwork_changed=artwork_changed, placements_changed=placements_changed,
            camera_poses_changed=first['plate']['at'] != second['plate']['at'],
            shot=shot.name, frame_count=count, before_manifest=str(manifest_paths[0]), after_manifest=str(manifest_paths[1]),
            frames=rows, totals=totals, movie=movie, worst_new_damage=worst,
            plate_overview=str(overview), plate_detail=detail,
            plate_changed_pixels=int((np.any(plates[0][0] != plates[1][0], axis=2) | (plates[0][1] != plates[1][1])).sum()) if same_plate_geometry else None,
            plate_opacity_changed_pixels=int((plates[0][1] != plates[1][1]).sum()) if same_plate_geometry else None,
            plate_pixel_comparison_available=same_plate_geometry,
            input_bindings=bindings, output_bindings=outputs, labels=list(labels), video_labels=list(video_labels),
            scope=dict(native_only=True, inference=False, retimed=False, fps=24, truth_used=False,
                artifact_free_claim=False, only_plate_allowed_to_differ=not allow_artwork_changes,
                artwork_and_placements_unchanged=not (artwork_changed or placements_changed),
                per_arm_poses_and_artwork=True, baseline_hidden_in_video=hide_baseline,
                historical_baseline=not same_reference,
                reference='same candidate; before/after changes are not historical progress' if same_reference else
                    'separate manifests in the same layer directory' if before == after else 'separate input directory',
                plate_pixel_comparison='unavailable across differing plate dimensions or camera poses; overviews retain each full canvas',
                full_frame_no_border_exclusion=True,
                metric_population='both recomposed opacities exactly1; pixels is full frame, compared_pixels is error denominator',
                newly_observed='before opacity<1 and after==1: absolute after-original errors, not healed; no samples gives null sum/mean/max and zero counts',
                unknown='opacity<1 counted separately before/after; opaque states may restore complete coverage; checkerboard is display only',
                errors='max absolute BGR channel difference in0..255 codes; original grain retained',
                crossings='new bad: before<=threshold and after>threshold; healed: before>threshold and after<=threshold',
                worst_selection='lexicographic new>30, new>10, summed positive error increase; ties earliest',
                media='8-bit display PNG and lossy H.264; metrics precede display quantization',
                plate_sampling='manifest-rounded poses; zero premultiplied RGB and alpha outside plate, so exterior is unknown', plate_evidence_used=False),
            runtime=dict(numpy=np.__version__, opencv=cv2.__version__))
        owned['comparison-report.json'].write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        return report
    finally:
        state_image.cache_clear()
        cv2.setNumThreads(threads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, required=True)
    parser.add_argument('--after', type=Path, default=Path(__file__).resolve().parent/'out/layers-market-pan')
    parser.add_argument('--before', type=Path, help='optional baseline; defaults to the current layers, not a historical result')
    parser.add_argument('--before-manifest', default='layers.json', help='reference JSON filename inside --before')
    parser.add_argument('--after-manifest', default='layers.json', help='candidate JSON filename inside --after')
    parser.add_argument('--out', type=Path, help='reuse this directory; defaults to --after')
    parser.add_argument('--after-label', help='override the candidate label in all comparison media')
    parser.add_argument('--allow-artwork-changes', action='store_true', help='render each arm with its own artwork, placements and camera poses')
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument('--hide-baseline', dest='hide_baseline', action='store_true', default=True,
        help='show only original/current layers in the video (default)')
    baseline.add_argument('--show-baseline', dest='hide_baseline', action='store_false',
        help='also display the reference layers')
    parser.add_argument('--panel-width', type=int, default=640, help='video width per arm, e.g.1920 to preserve1080p source detail')
    args = parser.parse_args()
    run(args.shot, args.before or args.after, args.after, args.out, panel_width=args.panel_width, after_label=args.after_label,
        allow_artwork_changes=args.allow_artwork_changes, hide_baseline=args.hide_baseline,
        before_manifest=args.before_manifest, after_manifest=args.after_manifest)
