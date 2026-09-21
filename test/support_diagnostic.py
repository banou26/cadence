"""Inspect saved extraction coverage on original frames; no extraction or retiming.

./py test/support_diagnostic.py --shot work/shots/s1-day-pan --layers PATH --out NEW
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from reconstruct import sample_map, take
from plate_alpha import over_state, read_plate, sample_plate
from layer_files import state_paths as drawing_paths

WITNESSES = 20


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(bindings):
    for name, expected in bindings.items():
        if digest(name) != expected:
            raise ValueError(f'changed input/output: {name}')


def integer(value, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError('invalid integer')
    return value


def picture(path, channels):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != channels:
        raise ValueError(f'expected uint16 {channels}-channel PNG: {path}')
    return image


def plate_seen(spots, frame_shape, plate_shape):
    """Same whole-sample rule as agreement(), using only geometry and field-of-ones."""
    height, width = frame_shape
    tall, wide = plate_shape
    seen = np.zeros(plate_shape, np.int32)
    ones = np.ones(frame_shape, np.float32)
    for spot in spots:
        x0, y0 = max(0, int(np.floor(spot[0]))), max(0, int(np.floor(spot[1])))
        x1 = min(wide, int(np.floor(spot[0])) + width + 2)
        y1 = min(tall, int(np.floor(spot[1])) + height + 2)
        if x1 > x0 and y1 > y0:
            _, whole = take(ones, *sample_map(spot, x0, x1, y0, y1))
            seen[y0:y1, x0:x1] += whole
    return seen


def screen_support(seen, spot, shape):
    ys, xs = np.indices(shape, dtype=np.float32)
    mx, my = xs + np.float32(spot[0]), ys + np.float32(spot[1])
    def sample(a):
        return cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    coverage = sample(np.ones(seen.shape, np.float32))
    # Require every nonzero interpolation tap to be eligible, not a rounded count.
    high = sample((seen >= WITNESSES).astype(np.float32)) == 1
    return high, coverage > 0.999


def alpha_over(image, opacity, painted, supported, state, x, y):
    over_state(image, opacity, state, x, y)
    height, width = image.shape[:2]
    sh, sw = state.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + sw), min(height, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    crop = state[y0-y:y1-y, x0-x:x1-x]
    alpha = crop[..., 3].astype(np.float32) / np.float32(65535)
    here = np.s_[y0:y1, x0:x1]
    painted[here] = alpha + (1 - alpha) * painted[here]
    supported[here] |= alpha == 1


def error_stats(error, mask):
    values = error[mask & np.isfinite(error)]
    total = int(mask.sum())
    return {'pixels': total, 'comparable_pixels': int(values.size), 'unknown_pixels': total-int(values.size),
            'sum_max_channel_error': float(values.sum(dtype=np.float64)) if values.size else None,
            'max_error': float(values.max()) if values.size else None,
            **{f'over{limit}': int((values > limit).sum()) for limit in (4, 10, 30)}}


def frame_bins(bare_error, result_error, high, painted):
    result = {}
    for enough in (False, True):
        for ink in (False, True):
            mask = (high == enough) & ((painted > 0) == ink)
            name = f"seen_{'ge20' if enough else 'lt20'}_{'painted' if ink else 'unpainted'}"
            result[name] = {'bare': error_stats(bare_error, mask),
                            'recomposed': error_stats(result_error, mask)}
    return result


def run(shot, layers, output=None):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = layers if output is None else Path(output).resolve()
    if (output != layers and layers in output.parents) or output == shot or shot in output.parents:
        raise ValueError('output must be the extraction directory itself or outside both inputs')
    manifest = layers / 'layers.json'
    bindings = {str(manifest): digest(manifest)}
    scene = json.loads(manifest.read_text())
    count = integer(scene['frames'], 1)
    width, height = [integer(n, 1) for n in scene['size']]
    if scene['shot'] != shot.name:
        raise ValueError('shot association mismatch')
    sources = sorted(shot.glob('f*.png'))
    if [p.name for p in sources] != [f'f{i:05d}.png' for i in range(count)]:
        raise ValueError('source frame roster mismatch')
    spots = np.asarray(scene['plate']['at'], dtype=np.float64)
    if spots.shape != (count, 2) or not np.isfinite(spots).all():
        raise ValueError('invalid camera path')
    plate_path = layers / scene['plate']['file']
    if plate_path.resolve().parent != layers:
        raise ValueError('invalid plate path')
    paths, placements, ids, state_paths = [plate_path, *sources], {}, set(), []
    for layer in scene['layers']:
        number = integer(layer['layer'], 1)
        if number in ids:
            raise ValueError('duplicate layer')
        ids.add(number)
        integer(layer['states'], 1)
        states = drawing_paths(layers, layer)
        paths.extend(states)
        state_paths.extend(states)
        frames = set()
        for placement in layer['placements']:
            frame = integer(placement['frame'], 0)
            state = integer(placement['state'], 0)
            if frame >= count or state >= len(states) or frame in frames:
                raise ValueError('invalid frame/state association')
            frames.add(frame)
            x, y = integer(placement['x']), integer(placement['y'])
            placements.setdefault(frame, []).append((states[state], x, y))
    producers = [Path(__file__).resolve(), Path(__file__).with_name('reconstruct.py').resolve(),
                 Path(__file__).with_name('plate_alpha.py').resolve(),
                 Path(__file__).with_name('layer_files.py').resolve(),
                 Path(__file__).with_name('test_support_diagnostic.py').resolve()]
    for path in [*paths, *producers]:
        bindings[str(path)] = digest(path)
    prefix = 'support-' if output == layers else ''
    destinations = [output / f'{prefix}plate-seen.npz', output / f'{prefix}report.json',
                    *(output / f'{prefix}frame-{index:05d}.npz' for index in (0, 22, 23))]
    input_paths = {Path(path).resolve() for path in bindings}
    if any(path.is_symlink() or path.resolve() in input_paths for path in destinations):
        raise ValueError('diagnostic output overlaps a source or follows a symlink')
    output.mkdir(parents=True, exist_ok=True)
    verify(bindings)
    plate, plate_opacity = read_plate(plate_path)
    # Validate even declared-but-unused states, but never load undeclared stale PNGs.
    for path in state_paths:
        picture(path, 4)
    seen = plate_seen(spots, (height, width), plate.shape[:2])
    seen_path = output / f'{prefix}plate-seen.npz'
    np.savez_compressed(seen_path, seen=seen)
    outputs = {str(seen_path): digest(seen_path)}
    state_image = lru_cache(maxsize=16)(lambda path: picture(path, 4))
    frames, totals = [], {}
    for index, path in enumerate(sources):
        source = picture(path, 3)
        if source.shape != (height, width, 3):
            raise ValueError('source dimensions disagree with manifest')
        source = source.astype(np.float32) / np.float32(257)
        bare, bare_opacity = sample_plate(plate, plate_opacity, *spots[index], height, width)
        high, geometry_supported = screen_support(seen, spots[index], (height, width))
        plate_supported = geometry_supported & (bare_opacity == 1)
        composed, supported = bare.copy(), plate_supported.copy()
        opacity = bare_opacity.copy()
        painted = np.zeros((height, width), np.float32)
        for state, x, y in placements.get(index, []):
            alpha_over(composed, opacity, painted, supported, state_image(state), x, y)
        supported &= opacity == 1
        errors = [np.where(valid, np.abs(image-source).max(axis=2), np.nan)
                  for image, valid in ((bare, plate_supported), (composed, supported))]
        bins = frame_bins(*errors, high, painted)
        if sum(row['bare']['pixels'] for row in bins.values()) != height * width:
            raise AssertionError('incomplete pixel denominator')
        frames.append({'frame': index, 'bins': bins,
                       'geometry_unsupported': int((~geometry_supported).sum()),
                       'plate_unsupported': int((~plate_supported).sum()),
                       'recomposed_unsupported': int((~supported).sum())})
        for name, row in bins.items():
            for arm, fields in row.items():
                aggregate = totals.setdefault(name, {}).setdefault(
                    arm, {k: None if k in ('max_error', 'sum_max_channel_error') else 0 for k in fields})
                for key, value in fields.items():
                    if value is None:
                        continue
                    if key == 'max_error':
                        aggregate[key] = max(aggregate[key] or 0, value)
                    else:
                        aggregate[key] = (aggregate[key] or 0) + value
        if index in (0, 22, 23):
            saved = output / f'{prefix}frame-{index:05d}.npz'
            np.savez_compressed(saved, seen_ge20=high, painted_alpha=painted,
                                plate_opacity=bare_opacity, recomposed_opacity=opacity,
                                plate_supported=plate_supported, recomposed_supported=supported,
                                bare_error=errors[0], recomposed_error=errors[1])
            outputs[str(saved)] = digest(saved)
        print(f'{shot.name}: {index + 1}/{count}', flush=True)
    state_image.cache_clear()
    if sorted(shot.glob('f*.png')) != sources:
        raise ValueError('source frame roster changed')
    verify(bindings)
    verify(outputs)
    report = {'status': 'complete_source_only_support_diagnostic', 'shot': shot.name,
              'size': [width, height], 'frame_count': count,
              'frames': frames, 'totals': totals, 'total_pixels': count * height * width,
              'input_bindings': bindings, 'output_bindings': outputs,
              'runtime': {'numpy': np.__version__, 'opencv': cv2.__version__},
              'scope': {'manifest_rounded_poses': True, 'extractor_original_seen': False,
                        'extractor_original_envelope': False, 'retiming': False,
                        'truth_or_artifact_verdict': False, 'full_frame_no_border_exclusion': True,
                        'error_units': 'maximum absolute BGR-channel difference in 0..255 codes',
                        'error_validity': 'only opacity==1 and full sampling support; unknown errors are NaN',
                        'grain': 'original grain retained in comparison, not an artifact verdict',
                        'seen_ge20': 'all nonzero bilinear plate taps have >=20 whole observations',
                        'bare_plate_border': 'constant zero premultiplied RGB and opacity; outside is unknown',
                        'whole_sample_support_rule': 'reconstruct.take cover >0.999',
                        'painted': 'union saved soft alpha >0', 'witnesses': WITNESSES}}
    (output / f'{prefix}report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('shot', 'layers'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--out', type=Path, help='defaults to the layer folder; overwrites diagnostics')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    run(args.shot, args.layers, args.out)
