"""Post-render connected-defect audit and magnified current-result review.

Oracle errors select presentation crops only. They never change fitted pixels,
source partitions, candidate settings or renderer behavior.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.hd_entry_fixture import make_hd_entry_case
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_hd_drawing import _pair, _rgb8
from probes.probe_v8_current_fit_residual import load_imported_fit
from probes.probe_v8_observed_residual import (
    _array_hash, _file_hash, actual_residual, add_residual, candidate_frames,
)


def component_summary(reference, candidate, supported, *, tolerance=4.):
    reference, candidate, supported = map(np.asarray, (reference, candidate, supported))
    if (reference.ndim != 3 or reference.shape[2] != 3 or candidate.shape != reference.shape
            or supported.shape != reference.shape[:2] or supported.dtype != bool
            or not np.isfinite(reference).all() or not np.isfinite(candidate).all()
            or isinstance(tolerance, (bool, np.bool_)) or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError('finite paired BGR, boolean support and nonnegative tolerance required')
    error = np.max(np.abs(reference.astype(np.float64)-candidate), axis=2)
    bad = supported & (error > tolerance)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bad.astype(np.uint8), connectivity=8)
    components = []
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        local = labels[y:y+height, x:x+width] == index
        components.append(dict(area=area, box_xywh=[x, y, width, height],
            maximum_error=float(error[y:y+height, x:x+width][local].max())))
    components.sort(key=lambda row: (-row['area'], -row['maximum_error'], row['box_xywh']))
    return dict(pixel_count=int(supported.size), unknown_pixels=int((~supported).sum()),
        pixels_over_tolerance=int(bad.sum()), maximum_all_pixels=float(error.max(initial=0)),
        component_count=len(components), components=components,
        largest_area=components[0]['area'] if components else 0)


def crop_box(box, shape, *, size=(360, 480)):
    """Fixed native-pixel window around a defect, clamped to the actual viewport."""
    height, width = min(size[0], shape[0]), min(size[1], shape[1])
    x, y, w, h = box
    x0 = int(np.clip(x+(w-width)//2, 0, shape[1]-width))
    y0 = int(np.clip(y+(h-height)//2, 0, shape[0]-height))
    return [x0, y0, width, height]


def _write_json(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def run(directory, out, *, video=False):
    directory, out = Path(directory).resolve(), Path(out).resolve()
    report_path = directory/'report.json'
    original = json.loads(report_path.read_text())
    if original['status'] != 'complete' or original['output_frames'] != 121 or original['output_rate'] != 60:
        raise ValueError('completed 121-frame 60fps residual export required')
    freeze_path = directory/original['frozen_render_file']
    if _file_hash(freeze_path) != original['frozen_render_sha256']:
        raise ValueError('candidate freeze has changed')
    frozen = json.loads(freeze_path.read_text())
    binding = original['fit_binding']
    reference = ROOT/'work/decomposition-v8/full-input-covariance/grain'
    drawings, metadata, imported = load_imported_fit(binding['directory'], fit_format=binding['format'],
                                                    source_reference=reference)
    if imported['files'] != binding['files']:
        raise ValueError('imported fit binding differs from completed residual render')
    case = make_hd_entry_case(noise_sigma=metadata['noise_sigma'], screen_shape=tuple(metadata['native_shape']),
                              local_shape=tuple(metadata['local_shape']))
    out.mkdir(parents=True, exist_ok=False)
    inputs = {str(report_path): _file_hash(report_path), str(freeze_path): _file_hash(freeze_path),
              **binding['files']}
    producers = {}
    parent_report_path = directory.parent/'report.json'
    parent_report = json.loads(parent_report_path.read_text())
    inputs[str(parent_report_path)] = _file_hash(parent_report_path)
    original_producers = parent_report['producer_sha256']
    for name in ('probes/audit_residual_artifacts.py', 'eval/test_residual_artifacts.py',
                 *original_producers):
        content = (ROOT/name).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if name in original_producers and digest != original_producers[name]:
            raise ValueError(f'original render producer changed: {name}')
        destination = out/'producers'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as handle:
            handle.write(content)
        producers[name] = digest
    rows, worst, oracle_residual = [], None, None
    for frame, bound in zip(candidate_frames(case, drawings, imported['source_hashes']), frozen['frames'], strict=True):
        if (_array_hash(frame['result']) != bound['result_sha256']
                or _array_hash(frame['supported']) != bound['support_sha256']):
            raise ValueError('current candidate differs from archived pre-oracle render')
        if frame['new_donor']:
            oracle_residual = actual_residual(frame['donor'].image, case.truth.render(frame['donor'].time))
        oracle, _ = add_residual(case.truth.render(frame['time']), oracle_residual)
        row = dict(output_index=frame['index'], **component_summary(oracle, frame['result'], frame['supported']))
        rows.append(row)
        if worst is None or (row['largest_area'], row['maximum_all_pixels']) > (
                worst['largest_area'], worst['maximum_all_pixels']):
            worst = row
            worst_images = (oracle.copy(), frame['result'].copy())
        if frame['index'] % 30 == 0:
            print(f'Connected-defect audit {frame["index"]}/120', flush=True)
    summary = original['evaluation']['summaries']['actual_vs_oracle_grain_hold']
    # The audit must reproduce the original floating-point score before making
    # any new connected-component or video-presentation claim.
    total_bad = sum(row['pixels_over_tolerance'] for row in rows)
    if total_bad != summary['pixels_over_tolerance']:
        raise ValueError('component audit does not reproduce frozen color-violation total')
    box = crop_box(worst['components'][0]['box_xywh'] if worst['components'] else [0, 0, 1, 1], case.screen_shape)
    x, y, width, height = box
    def magnified(pixels):
        return cv2.resize(_rgb8(pixels[y:y+height, x:x+width]), (width*2, height*2), interpolation=cv2.INTER_NEAREST)
    still = _pair(*(magnified(pixels) for pixels in worst_images),
        'Fixture reference + held source grain', 'Current result | 2x nearest-pixel view')
    if not cv2.imwrite(str(out/'largest-defect.png'), still):
        raise RuntimeError('failed to write review image')
    export, preview = None, None
    if video:
        video_path = directory/'result-rgb8.mp4'
        inputs[str(video_path)] = _file_hash(video_path)
        if inputs[str(video_path)] != original['exports']['result']['file_sha256']:
            raise ValueError('current-result RGB master hash differs from completed export')
        decoded_digest = hashlib.sha256()
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError('cannot decode existing current-result RGB master')
        try:
            with CheckedVideo(out/'detail-rgb8.mp4', (height*2+48, width*4), rate=60, expected_frames=121) as writer:
                previous = None
                for index, bound in enumerate(frozen['frames']):
                    ok, image = capture.read()
                    if not ok or image.shape != (*case.screen_shape, 3):
                        raise ValueError('current-result RGB master is incomplete')
                    decoded_digest.update(np.ascontiguousarray(image).tobytes())
                    source_id = bound['donor']
                    if source_id != previous:
                        observation = case.source_observation(source_id)
                        oracle_residual = actual_residual(observation.image, case.truth.render(observation.time))
                        previous = source_id
                    oracle, _ = add_residual(case.truth.render(float(Fraction(index, 60))), oracle_residual)
                    writer.write(_pair(magnified(oracle), magnified(image),
                        'Fixture reference + held source grain', 'Current result | 2x nearest-pixel view'))
                if capture.read()[0]:
                    raise ValueError('current-result RGB master has unexpected extra frames')
            export = writer.report
            if decoded_digest.hexdigest() != original['exports']['result']['decoded_pixel_sha256']:
                raise ValueError('current-result decoder changed archived pixel bytes')
        finally:
            capture.release()
        preview = compatible_preview(out/'detail-rgb8.mp4', out/'detail-preview.mp4')
    if any(_file_hash(path) != digest for path, digest in inputs.items()):
        raise RuntimeError('bound artifact changed during read-only audit')
    if any(_file_hash(ROOT/name) != digest for name, digest in producers.items()):
        raise RuntimeError('audit producer changed during run')
    result = dict(status='complete', input_directory=str(directory), input_hashes=inputs, producers=producers,
        tolerance=4., connectivity=8, rows=rows, total_pixel_instances=sum(row['pixel_count'] for row in rows),
        total_violations=total_bad, unknown_pixel_instances=sum(row['unknown_pixels'] for row in rows),
        largest_component=worst, crop_xywh=box, export=export, preview=preview,
        interpretation='connected error regions, not automatically classified tears or perceptual severity',
        reference='exact fixture query + oracle source-grain hold; not original24fps frame',
        presentation='fixed screen crop selected by largest connected error after rendering;2x nearest-neighbor',
        candidate_pixels_modified=False, oracle_used_to_fit_or_select_candidate=False,
        original_float_color_violation_total_reproduced=True)
    _write_json(out/'report.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'work/decomposition-v8/cross-art-budget1-observed-residual/entry')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    run(args.input, args.out, video=args.video)


if __name__ == '__main__':
    main()
