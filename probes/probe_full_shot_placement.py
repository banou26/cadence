"""Trace local drawing references through every native source in a shot.

Declared windows constrain reference identity, not object masks. Consecutive
SIFT translations and grain-reduced photometry provide local evidence only;
unknown steps split registration runs and are never replaced by a freeze.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.placement import translation_witness
from probes.probe_object_anchors import matched_points, native_features


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def window_mask(shape, box):
    x, y, w, h = np.rint(box).astype(int)
    mask = np.zeros(shape, bool)
    mask[max(0, y):min(shape[0], y + h), max(0, x):min(shape[1], x + w)] = True
    return mask


def photometry(first, second, mask, translation):
    """Test the candidate in target pixels, with complete blur/warp support."""
    matrix = np.column_stack((np.eye(2), translation)).astype(np.float32)
    shape = first.shape[1::-1]
    transported = cv2.warpAffine(mask.astype(np.float32), matrix, shape,
                                flags=cv2.INTER_LINEAR)
    valid = cv2.erode((transported == 1).astype(np.uint8), np.ones((9, 9), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if not valid.any():
        return dict(pixels=0, status='unknown')
    warped = cv2.warpAffine(first, matrix, shape, flags=cv2.INTER_LINEAR)
    a, b = [cv2.GaussianBlur(value, (9, 9), 1.2) for value in (warped, second)]
    residual = np.abs(a - b).max(axis=2)[valid]
    return dict(pixels=int(valid.sum()), median=float(np.median(residual)),
                p90=float(np.percentile(residual, 90)),
                fraction_under3=float(np.mean(residual <= 3)))


def run(source, out, specs):
    if out.exists():
        raise ValueError('new output directory required')
    paths = sorted(source.glob('f*.png'))
    if len(paths) < 2:
        raise ValueError('at least two source frames required')
    out.mkdir(parents=True)
    boxes = {name:np.asarray(box, float) for name, box in specs.items()}
    rows = {name:[] for name in specs}
    points = {}
    manifest = []
    previous = previous_features = previous_masks = None
    for index, path in enumerate(paths):
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16 or raw.ndim != 3 or raw.shape[2] != 3:
            raise ValueError('RGB16 native source required')
        frame = raw.astype(np.float32) / 257
        manifest.append(dict(index=index, name=path.name, file_sha256=sha256(path),
                             pixel_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
        masks = np.stack([window_mask(raw.shape[:2], boxes[name]) for name in specs])
        # Candidate search windows expand without becoming rendering support.
        if index:
            search_masks = np.stack([window_mask(raw.shape[:2],
                boxes[name] + [-100, -70, 200, 140]) for name in specs])
        else:
            search_masks = masks
        features = native_features(frame, search_masks)
        if index:
            for slot, name in enumerate(specs):
                p, q = matched_points(previous_features[slot], features[slot])
                witness = translation_witness(p, q)
                shift = np.asarray(witness['translation_xy'] or [0., 0.])
                evidence = photometry(previous, frame, previous_masks[slot], shift)
                # A proposal may guide a future SEARCH even when unsupported.
                # It is never written as a measured position or render matrix.
                proposal = bool(witness['inliers'] >= 3 and np.linalg.norm(shift) < 150)
                old_box = boxes[name].copy()
                if proposal:
                    boxes[name][:2] += shift
                row = dict(first=index - 1, second=index, **witness, photometry=evidence,
                           search_proposal_applied=proposal, source_reference_window=old_box.tolist(),
                           next_search_window=boxes[name].tolist())
                rows[name].append(row)
                points[f'{name}_{index-1}_{index}_p'] = p
                points[f'{name}_{index-1}_{index}_q'] = q
                print(json.dumps(dict(name=name, first=index-1, second=index,
                    status=witness['status'], shift=witness['translation_xy'],
                    inliers=witness['inliers'], residual=evidence)), flush=True)
            masks = np.stack([window_mask(raw.shape[:2], boxes[name]) for name in specs])
            features = native_features(frame, masks)
        previous, previous_features, previous_masks = frame, features, masks
        if index % 10 == 0 or index == len(paths) - 1:
            thumb = np.clip(frame, 0, 255).astype(np.uint8)
            for slot, name in enumerate(specs):
                x, y, w, h = np.rint(boxes[name]).astype(int)
                cv2.rectangle(thumb, (x,y), (x+w,y+h), (0,255,255), 2)
                cv2.putText(thumb, name, (max(0,x), max(25,y-5)), cv2.FONT_HERSHEY_SIMPLEX,
                            .7, (0,255,255), 2, cv2.LINE_AA)
            cv2.imwrite(str(out / f'reference-{index:03d}.jpg'), thumb)
    np.savez_compressed(out / 'correspondences.npz', **points)
    report = dict(status='complete', quality_accepted=False,
        scope='Full-shot local reference search; not recovered whole-cel placement.',
        source=str(source.resolve()), source_manifest=manifest,
        declared_initial_windows=specs, reference_windows_are_render_masks=False,
        groups=rows, code_sha256={str(path.relative_to(ROOT)):sha256(path) for path in
            [Path(__file__), ROOT/'cadence/placement.py', ROOT/'probes/probe_object_anchors.py']},
        artifacts={'correspondences.npz':sha256(out/'correspondences.npz')})
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--specs', type=Path)
    args = parser.parse_args()
    specs = json.loads(args.specs.read_text()) if args.specs else {
        'central': [860, 690, 150, 300], 'right': [1620, 585, 210, 220]}
    cv2.setNumThreads(4)
    run(args.source, args.out, specs)


if __name__ == '__main__':
    main()
