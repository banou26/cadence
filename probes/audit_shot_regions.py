#!/usr/bin/env python3
"""Audit native candidate frames against source-only local motion witnesses.

The fixed street crops are evaluation regions, never model inputs. Measurements
are conditional diagnostics, not fractional-frame ground truth or an artifact
certificate. Ambiguous pixels, mixed edges, redraws, and unobserved backgrounds
remain unscored. Every image also receives unmasked source-deviation metrics.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.camera import CameraPath
from cadence.io import frame_paths, load16
from cadence.layers import warp_image, warp_validity
from probes.recompose_native_masks import validate_artifact


REGIONS = {
    'right_bear': (1560, 555, 360, 525),
    'lower_bear': (1040, 850, 255, 230),
    'orange_glow': (680, 600, 215, 190),
    'armored_archer': (1310, 775, 220, 240),
    'left_bear': (325, 460, 320, 620),
    'central_character': (800, 620, 365, 460),
    'sky': (950, 30, 700, 220),
    'forest': (1050, 260, 410, 330),
    'left_forest_gap': (180, 747, 112, 195),
}


def observed_witnesses(frames, matrices, index, *, radius=3, required_pairs=2):
    """Return conservative SCREEN/WORLD witnesses at one observed source frame.

    Each neighboring pair compares screen and camera alignment on the same
    valid source pixels. A 7x7 low-pass patch must fit within two RGB levels,
    beat the other model by four levels and a factor of three, and agree with
    at least two distinct neighbors. Contrary decisive pairs remove support.
    These heuristic local witnesses do not establish semantic ownership.
    """
    frames, matrices = np.asarray(frames), np.asarray(matrices)
    if (frames.ndim != 4 or frames.shape[-1] != 3 or not 0 <= index < len(frames)
            or matrices.shape != (len(frames), 3, 3) or radius < 1
            or required_pairs < 1 or not np.isfinite(frames).all()
            or not np.isfinite(matrices).all()):
        raise ValueError('invalid source geometry, matrices, or witness settings')
    height, width = frames.shape[1:3]
    smooth = cv2.GaussianBlur(frames[index].astype(np.float32), (0, 0), 1)
    votes = np.zeros((2, height, width), np.uint8)
    rows = []
    valid_source = np.ones((height, width), bool)
    for neighbor in range(max(0, index - radius), min(len(frames), index + radius + 1)):
        if neighbor == index:
            continue
        other = cv2.GaussianBlur(frames[neighbor].astype(np.float32), (0, 0), 1)
        transform = matrices[index] @ np.linalg.inv(matrices[neighbor])
        aligned = warp_image(other, transform)
        valid = warp_validity(valid_source, transform)
        valid = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        errors = [cv2.blur(np.abs(smooth - item).mean(axis=2), (7, 7))
                  for item in (other, aligned)]
        decisions = [valid & (best <= 2) & (worst >= np.maximum(best + 4, 3 * best))
                     for best, worst in (errors, errors[::-1])]
        for slot, decision in enumerate(decisions):
            votes[slot] += decision
        rows.append(dict(neighbor=neighbor, screen_pixels=int(decisions[0].sum()),
                         world_pixels=int(decisions[1].sum()),
                         common_valid_pixels=int(valid.sum()),
                         screen_mae=float(errors[0][valid].mean()) if valid.any() else None,
                         world_mae=float(errors[1][valid].mean()) if valid.any() else None))
    screen = (votes[0] >= required_pairs) & (votes[1] == 0)
    world = (votes[1] >= required_pairs) & (votes[0] == 0)
    return screen, world, dict(source_index=index, neighbors=rows,
                              screen_pixels=int(screen.sum()), world_pixels=int(world.sum()),
                              unknown_pixels=int((~(screen | world)).sum()),
                              conflicting_pixels=int(((votes[0] > 0) & (votes[1] > 0)).sum()))


def conditional_metrics(actual, expected, support, *, severe_threshold=10):
    """Measure RGB deviations on a declared support, retaining an empty result.

    Severe means maximum absolute channel error above the threshold, on 0..255
    data. Components of at least eight pixels are potential tears, not a visual
    classification. An empty support never reports a zero-error pass.
    """
    actual, expected, support = np.asarray(actual), np.asarray(expected), np.asarray(support)
    if (actual.shape != expected.shape or actual.ndim != 3 or actual.shape[2] != 3
            or support.dtype != bool or support.shape != actual.shape[:2]
            or not np.isfinite(actual).all() or not np.isfinite(expected).all()
            or severe_threshold <= 0):
        raise ValueError('invalid metric images, boolean support, or threshold')
    count = int(support.sum())
    if not count:
        return dict(supported_pixels=0, mae=None, maximum_channel_error=None,
                    severe_pixels=None, severe_fraction=None, severe_components=None)
    error = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
    channel_max = error.max(axis=2)
    severe = support & (channel_max > severe_threshold)
    _, _, stats, _ = cv2.connectedComponentsWithStats(severe.astype(np.uint8), 8)
    return dict(supported_pixels=count, mae=float(error[support].mean()),
                maximum_channel_error=float(channel_max[support].max()),
                severe_pixels=int(severe.sum()), severe_fraction=float(severe.sum() / count),
                severe_components=int((stats[1:, cv2.CC_STAT_AREA] >= 8).sum()))


def frame_timing(report, number):
    """Read source-frame time and classify exact or clamped outputs separately."""
    rows = report.get('frame_reports', [])
    matching = [row for row in rows if row.get('output_index') == number]
    if len(matching) != 1:
        raise ValueError(f'output {number} must have exactly one timing report')
    time = float(matching[0]['time'])
    if not np.isfinite(time) or time < 0:
        raise ValueError('output time must be finite and nonnegative')
    source_rate = Fraction(report.get('source_rate', report.get('input_fps', '24000/1001')))
    output_rate = Fraction(report.get('output_rate', report.get('output_fps', '60')))
    start = report.get('source_range', [0])[0]
    scheduled = float(Fraction(start) + number * source_rate / output_rate)
    exact = abs(time - round(time)) < 1e-9
    return dict(output_index=number, time=time, scheduled_time=scheduled,
                source_index=math.floor(time),
                kind='clamped_source' if abs(time - scheduled) > 1e-8 else
                     'exact_source' if exact else 'interpolated')


def summarize_interpolated(frame_reports):
    """Aggregate conditional metrics only on genuinely interpolated outputs.

    Pixel counts are observations summed across frames, not distinct image
    locations. Empty support remains unknown. This summary has no pass field.
    """
    interpolated = [row for row in frame_reports if row['kind'] == 'interpolated']
    totals = {}
    for row in interpolated:
        for region, candidates in row['metrics'].items():
            for candidate, kinds in candidates.items():
                target = totals.setdefault(region, {}).setdefault(candidate, {})
                for kind, metric in kinds.items():
                    total = target.setdefault(kind, dict(supported_pixel_observations=0,
                        absolute_error_sum=0., severe_pixels=0, severe_components=0,
                        supported_frames=0, maximum_channel_error=0.))
                    count = metric['supported_pixels']
                    if count:
                        total['supported_pixel_observations'] += count
                        total['absolute_error_sum'] += count * metric['mae']
                        total['severe_pixels'] += metric['severe_pixels']
                        total['severe_components'] += metric['severe_components']
                        total['supported_frames'] += 1
                        total['maximum_channel_error'] = max(total['maximum_channel_error'],
                                                               metric['maximum_channel_error'])
    for candidates in totals.values():
        for kinds in candidates.values():
            for total in kinds.values():
                count = total['supported_pixel_observations']
                total['evaluated_frames'] = len(interpolated)
                total['mae'] = total.pop('absolute_error_sum') / count if count else None
                total['severe_fraction'] = total['severe_pixels'] / count if count else None
                if not count:
                    for key in ('severe_pixels', 'severe_components', 'maximum_channel_error'):
                        total[key] = None
    return totals


def verify_source_context(declared_manifest, observed_manifest):
    """Verify every audited source against a declared export manifest, if any.

    A missing manifest returns False, not a provenance pass. A provided but
    incomplete or mismatched manifest raises instead of silently proceeding.
    """
    if declared_manifest is None:
        return False
    if (not isinstance(declared_manifest, list)
            or any(not isinstance(row, dict) or 'name' not in row for row in declared_manifest)):
        raise ValueError('invalid declared source manifest')
    declared = {row['name']: row for row in declared_manifest}
    if len(declared) != len(declared_manifest):
        raise ValueError('duplicate source manifest entries')
    for observed in observed_manifest:
        if declared.get(observed['name']) != observed:
            raise ValueError(f"source pixels do not match declared manifest: {observed['name']}")
    return True


def _read_candidates(specifications):
    result = []
    for specification in specifications:
        label, separator, value = specification.partition('=')
        if (not separator or not re.fullmatch(r'[A-Za-z0-9_-]+', label)
                or label in ('source', 'classical')):
            raise ValueError('candidate must be LABEL=DIRECTORY, with a filename-safe label')
        directory = Path(value).resolve()
        report = json.loads((directory / 'report.json').read_text())
        files = {int(path.stem.rsplit('-', 1)[1]): path
                 for path in directory.glob('candidate-*.png')
                 if re.fullmatch(r'candidate-\d+', path.stem)}
        if not files or any(item['label'] == label for item in result):
            raise ValueError('each candidate needs native PNGs and a unique label')
        result.append(dict(label=label, directory=directory, report=report, files=files))
    return result


def load_extra_witnesses(specifications, source_manifest, camera, shape):
    """Load separately labeled external controls, bound to source, camera and NPZ hash.

    The sibling report must declare the NPZ in ``artifact_sha256`` and its matching
    source manifest. Extra controls never replace the native consensus masks.
    """
    result = []
    for specification in specifications:
        label, separator, value = specification.partition('=')
        if not separator or not re.fullmatch(r'[A-Za-z0-9_-]+', label):
            raise ValueError('extra witnesses must be LABEL=NPZ')
        path = Path(value).resolve()
        report = json.loads((path.parent / 'report.json').read_text())
        if not validate_artifact(report, path):
            raise ValueError('extra witness artifact requires a producer-declared provenance hash')
        with np.load(path) as data:
            indices, screen, world, matrices = (data[key].copy()
                                                for key in ('source_indices', 'screen', 'world', 'camera'))
        if (indices.ndim != 1 or indices.dtype.kind not in 'iu' or len(indices) == 0
                or len(np.unique(indices)) != len(indices) or np.any(indices < 0)
                or np.any(indices >= len(source_manifest)) or screen.dtype != bool or world.dtype != bool
                or screen.shape != (len(indices), *shape) or world.shape != screen.shape
                or not np.array_equal(matrices, camera[indices]) or np.any(screen & world)
                or any(item['label'] == label for item in result)):
            raise ValueError('invalid extra witness geometry, source indices, labels or camera')
        if not verify_source_context(report.get('source_manifest'), [source_manifest[i] for i in indices]):
            raise ValueError('extra witnesses require a matching source manifest')
        result.append(dict(label=label, path=str(path), observation_count=report.get('observation_count'),
                           source_indices=indices.tolist(), screen=screen, world=world))
    return result


def _panel(image, label, width):
    factor = width / image.shape[1]
    image = cv2.resize(np.clip(np.rint(image), 0, 255).astype(np.uint8),
                       (width, round(image.shape[0] * factor)), interpolation=cv2.INTER_AREA)
    top = np.full((30, width, 3), 24, np.uint8)
    cv2.putText(top, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .48, (235, 235, 235), 1,
                cv2.LINE_AA)
    return np.vstack([top, image])


def match_screenshots(paths, candidate):
    """Locate display crops in saved native outputs, reporting ranked NCC only.

    The central 80 percent avoids screenshot clipping at the original frame
    edge. Display resampling and compression prevent an exact pixel identity.
    """
    frames = {number: cv2.cvtColor(load16(str(path)), cv2.COLOR_BGR2GRAY).astype(np.float32) / 257
              for number, path in candidate['files'].items()}
    result = []
    for path in paths:
        screenshot = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if screenshot is None:
            raise ValueError(f'cannot read screenshot {path}')
        trim_y, trim_x = int(.1 * screenshot.shape[0]), int(.1 * screenshot.shape[1])
        cropped = screenshot[trim_y:-trim_y, trim_x:-trim_x]
        ranked = []
        for number, frame in frames.items():
            best = (-1, None, None)
            for scale in np.arange(.59, .611, .002):
                template = cv2.resize(cropped.astype(np.float32), None, fx=scale, fy=scale,
                                      interpolation=cv2.INTER_AREA)
                if template.shape[0] > frame.shape[0] or template.shape[1] > frame.shape[1]:
                    continue
                _, score, _, location = cv2.minMaxLoc(cv2.matchTemplate(frame, template,
                                                                         cv2.TM_CCOEFF_NORMED))
                if score > best[0]:
                    best = score, scale, [location[0] - round(trim_x * scale),
                                           location[1] - round(trim_y * scale)]
            ranked.append(dict(output_index=number, ncc=best[0], scale=best[1],
                               native_origin=best[2], **{'time': frame_timing(candidate['report'], number)['time']}))
        ranked.sort(key=lambda row: row['ncc'], reverse=True)
        result.append(dict(path=str(path), matches=ranked[:3],
                           interpretation='ranked visual correspondence, not exact frame identity'))
    return result


def run(args):
    """Write per-region metrics and consistent source/baseline/candidate sheets."""
    if args.radius < 1:
        raise ValueError('witness radius must be positive')
    candidates = _read_candidates(args.candidate)
    baseline = Path(args.baseline).resolve()
    baseline_report = json.loads((baseline / 'report.json').read_text())
    numbers = sorted(set.intersection(*(set(item['files']) for item in candidates)))
    if args.outputs:
        numbers = [number for number in numbers if number in args.outputs]
    if not numbers:
        raise ValueError('candidates have no common selected native outputs')
    timing = {number: frame_timing(candidates[0]['report'], number) for number in numbers}
    for candidate in candidates[1:]:
        for number in numbers:
            if frame_timing(candidate['report'], number)['time'] != timing[number]['time']:
                raise ValueError('candidate output times differ; compare matching source times')
    names = frame_paths(args.source)
    count = min(len(names), max(row['source_index'] for row in timing.values()) + args.radius + 1)
    source_manifest, loaded = [], []
    for path in names[:count]:
        raw = load16(path)
        source_manifest.append(dict(name=Path(path).name, shape=list(raw.shape), dtype=str(raw.dtype),
                                    pixel_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
        loaded.append(raw.astype(np.float32) / 257)
    frames = np.stack(loaded)
    del loaded
    height, width = frames.shape[1:3]
    with np.load(args.analysis) as data:
        camera = CameraPath(data['camera'][:count])
    if len(camera.matrices) != count:
        raise ValueError('camera does not cover source audit context')
    extras = load_extra_witnesses(getattr(args, 'extra_witnesses', []), source_manifest,
                                  camera.matrices, (height, width))
    regions = dict(whole_frame=(0, 0, width, height))
    regions.update(REGIONS if (width, height) == (1920, 1080) else {})
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(status='running', ground_truth_available=False,
                  interpretation='Conditional source-only local-motion diagnostics; no artifact-free certificate.',
                  support_limits='Two matching neighbors, no contrary decisive neighbor; unknown and mixed boundaries excluded.',
                  source_context=list(range(count)), regions=regions,
                  candidates=[dict(label=item['label'], directory=str(item['directory'])) for item in candidates],
                  source_manifest=source_manifest,
                  baseline_source_manifest_verified=verify_source_context(
                      baseline_report.get('source_manifest'), source_manifest),
                  candidate_source_manifest_verified={item['label']: verify_source_context(
                      item['report'].get('source_manifest'), source_manifest[:max(
                          row['source_index'] for row in timing.values()) + 1]) for item in candidates},
                  extra_witnesses=[{key: value for key, value in item.items() if key not in ('screen', 'world')}
                                     for item in extras],
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  witnesses=[], frames=[])
    witnesses = {}
    for index in sorted({row['source_index'] for row in timing.values()}):
        screen, world, diagnostic = observed_witnesses(frames, camera.matrices, index, radius=args.radius)
        witnesses[index] = screen, world
        report['witnesses'].append(diagnostic)
        overlay = np.clip(np.rint(frames[index]), 0, 255).astype(np.uint8)
        overlay[screen] = np.rint(.4 * overlay[screen] + .6 * np.array([70, 235, 60])).astype(np.uint8)
        overlay[world] = np.rint(.4 * overlay[world] + .6 * np.array([235, 125, 30])).astype(np.uint8)
        cv2.imwrite(str(args.out / f'witnesses-source-{index:05d}.png'), overlay)
    for number in numbers:
        row = timing[number]
        index, time = row['source_index'], row['time']
        source = frames[index]
        screen, world = witnesses[index]
        transform = camera.at(time) @ np.linalg.inv(camera.matrices[index])
        world_expected = warp_image(source, transform)
        world_valid = world & warp_validity(world, transform)
        extra_controls = {}
        for extra in extras:
            if index in extra['source_indices']:
                slot = extra['source_indices'].index(index)
                extra_world = extra['world'][slot]
                extra_controls[extra['label']] = (extra['screen'][slot],
                    extra_world & warp_validity(extra_world, transform))
        before_path = baseline / f'classical-{number:05d}.png'
        if not before_path.exists():
            raise ValueError(f'missing native baseline {before_path}')
        if abs(frame_timing(baseline_report, number)['time'] - time) > 1e-9:
            raise ValueError('baseline time differs from candidate time')
        images = {'source': source, 'classical': load16(str(before_path)).astype(np.float32) / 257}
        images.update({item['label']: load16(str(item['files'][number])).astype(np.float32) / 257
                       for item in candidates})
        if any(image.shape != source.shape for image in images.values()):
            raise ValueError('candidate geometry differs from native sources')
        result = dict(**row, metrics={})
        for region, (x, y, w, h) in regions.items():
            loc = np.s_[y:y+h, x:x+w]
            region_metrics = {}
            for label, actual in images.items():
                if label == 'source':
                    continue
                region_metrics[label] = dict(
                    screen=conditional_metrics(actual[loc], source[loc], screen[loc]),
                    world=conditional_metrics(actual[loc], world_expected[loc], world_valid[loc]),
                    unmasked_source_deviation=conditional_metrics(actual[loc], source[loc],
                                                                   np.ones((h, w), bool)))
                for extra_label, (extra_screen, extra_world_valid) in extra_controls.items():
                    region_metrics[label][f'{extra_label}_screen'] = conditional_metrics(
                        actual[loc], source[loc], extra_screen[loc])
                    region_metrics[label][f'{extra_label}_world'] = conditional_metrics(
                        actual[loc], world_expected[loc], extra_world_valid[loc])
            result['metrics'][region] = region_metrics
            if number in args.sheets:
                panels = [_panel(image[loc], label, 640 if region == 'whole_frame' else 320)
                          for label, image in images.items()]
                cv2.imwrite(str(args.out / f'{region}-{number:05d}.png'), np.hstack(panels))
        report['frames'].append(result)
        print(json.dumps(dict(output=number, kind=row['kind'], time=time,
                              whole_frame=result['metrics']['whole_frame'])), flush=True)
    report['screenshots'] = match_screenshots(args.screenshot, candidates[0]) if args.screenshot else []
    report['interpolated_output_indices'] = [row['output_index'] for row in report['frames']
                                              if row['kind'] == 'interpolated']
    report['interpolated_summary'] = summarize_interpolated(report['frames'])
    report['status'] = 'complete'
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', action='append', required=True, metavar='LABEL=DIRECTORY')
    parser.add_argument('--outputs', type=int, nargs='+')
    parser.add_argument('--sheets', type=int, nargs='+', default=[1, 2, 3, 6])
    parser.add_argument('--radius', type=int, default=3)
    parser.add_argument('--screenshot', type=Path, action='append', default=[])
    parser.add_argument('--extra-witnesses', action='append', default=[], metavar='LABEL=NPZ')
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
