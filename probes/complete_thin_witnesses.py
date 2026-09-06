#!/usr/bin/env python3
"""Diagnose external thin-mask completion from a real preceding source pair.

No blanket dilation, hole filling, model inference or RGB generation occurs.
Future WORLD observations are reserved for regression evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.io import load16
from cadence.layers import warp_image, warp_validity
from probes.audit_shot_regions import observed_witnesses
from probes.recompose_native_masks import validate_artifact
from tools.layered import load_frames, preview


def digest(path):
    """Return a streamed SHA-256 artifact digest."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def complete_external_thin(mask, eligible, *, maximum_radius=4, maximum_area=4096):
    """Add only thin witnessed exterior components touching the original mask.

``eligible`` is observed pair evidence, not a broadened contour. Completely
enclosed gaps are excluded, as are detached evidence islands and thick regions.
The original mask is never removed or replaced. Thresholds define a bounded
diagnostic, not certified ownership or calibrated confidence.
"""
    mask, eligible = np.asarray(mask), np.asarray(eligible)
    if (mask.dtype != np.bool_ or eligible.dtype != np.bool_ or mask.ndim != 2
            or mask.shape != eligible.shape or maximum_radius <= 0 or maximum_area < 1):
        raise ValueError('matching boolean masks and positive bounds are required')
    exterior = ~binary_fill_holes(mask)
    candidate = eligible & exterior
    adjacency = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
    additions, rows = np.zeros_like(mask), []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        loc = np.s_[y:y + height, x:x + width]
        component = labels[loc] == label
        touches = int((component & adjacency[loc]).sum())
        radius = float(distance_transform_edt(np.pad(component, 1)).max())
        if not touches:
            reason = 'detached_evidence'
        elif area < 6:
            reason = 'isolated_sample'
        elif area > maximum_area or radius > maximum_radius:
            reason = 'not_a_bounded_thin_extension'
        else:
            reason = 'witnessed_thin_extension'
            additions[loc] |= component
        rows.append(dict(bounds=[int(x), int(y), int(width), int(height)], pixels=int(area),
                         attached_pixels=touches, maximum_radius=radius, reason=reason))
    return mask | additions, additions, rows


def native_pair_eligibility(previous, current, previous_to_current, screen, world, *,
                            foreground_exclusion=None, bidirectional=False):
    """Intersect contextual SCREEN witnesses with native pointwise agreement.

The prior witness was measured on 7x7 patches. This narrower check avoids
turning every pixel in a matching patch into foreground ownership. It cannot
resolve every occlusion or flat-color ambiguity; future controls stay separate.
"""
    # The contextual witness already suppresses noise. Blurring this pointwise
    # test leaks foreground color into adjacent background ownership samples.
    screen_error = np.abs(current - previous).mean(axis=2)
    world_error = np.abs(current - warp_image(previous, previous_to_current)).mean(axis=2)
    common = screen & ~world & (screen_error <= 1.5)
    forward_wins = ((world_error >= 4) & (world_error >= screen_error + 3)
                    & (world_error >= 3 * screen_error))
    forward_valid = np.ones(common.shape, bool)
    if foreground_exclusion is not None:
        foreground_exclusion = np.asarray(foreground_exclusion)
        if foreground_exclusion.dtype != np.bool_ or foreground_exclusion.shape != common.shape:
            raise ValueError('foreground exclusion must be a matching boolean source mask')
        forward_valid = warp_validity(~foreground_exclusion, previous_to_current)
    eligible = common & forward_wins & forward_valid
    if bidirectional:
        reverse = np.linalg.inv(previous_to_current)
        reverse_error = np.abs(previous - warp_image(current, reverse)).mean(axis=2)
        reverse_valid = (warp_validity(~foreground_exclusion, reverse)
                         if foreground_exclusion is not None else np.ones(common.shape, bool))
        reverse_wins = ((reverse_error >= 4) & (reverse_error >= screen_error + 3)
                        & (reverse_error >= 3 * screen_error))
        candidate = (forward_valid & forward_wins) | (reverse_valid & reverse_wins)
        counterexample = ((forward_valid & (world_error <= 1.5))
                          | (reverse_valid & (reverse_error <= 1.5)))
        eligible = common & candidate & ~counterexample
        world_error = np.minimum(np.where(forward_valid, world_error, np.inf),
                                 np.where(reverse_valid, reverse_error, np.inf))
    return eligible, screen_error, world_error


def run(args):
    """Save source0-only completion in a full-context candidate and audit it."""
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('output directory must be new or empty')
    code_hash = digest(Path(__file__))
    report = json.loads(args.candidate.read_text())
    if not validate_artifact(report, args.candidate.parent / 'masks.npz'):
        raise ValueError('completion requires a producer-hashed mask artifact')
    manifest = []
    frames, _ = load_frames(args.source, limit=len(report['source_indices']), manifest=manifest)
    if manifest != report['source_manifest']:
        raise ValueError('candidate and observed native source manifests differ')
    with np.load(args.candidate.parent / 'masks.npz') as data:
        masks, camera, indices = data['masks'].copy(), data['camera'].copy(), data['source_indices'].copy()
    if not np.array_equal(indices, np.arange(len(frames))) or masks.shape != frames.shape[:3]:
        raise ValueError('completion requires contiguous source0-based native masks')
    prior_report = json.loads((args.prior.parent / 'report.json').read_text())
    if not validate_artifact(prior_report, args.prior):
        raise ValueError('completion requires producer-hashed preceding witnesses')
    prior_entry = next(row for row in prior_report['frames'] if row['source_index'] == -1)
    previous16 = load16(str(Path(prior_report['context']) / prior_entry['name']))
    if hashlib.sha256(previous16.tobytes()).hexdigest() != prior_entry['pixel_sha256']:
        raise ValueError('observed previous source pixels differ from verified provenance')
    if prior_report['source_manifest'][0] != manifest[0]:
        raise ValueError('preceding pair targets a different source0')
    with np.load(args.prior) as data:
        if not np.array_equal(data['source_indices'], [0]) or not np.array_equal(data['camera'][0], camera[0]):
            raise ValueError('preceding witnesses differ from source0 or native camera')
        prior_screen, prior_world = data['screen'][0], data['world'][0]
    transform = np.asarray(prior_report['selected_previous_to_source'])
    previous = previous16.astype(np.float32) / 257
    eligible, screen_error, world_error = native_pair_eligibility(
        previous, frames[0], transform, prior_screen, prior_world,
        foreground_exclusion=masks[0] if args.guard_known_foreground else None,
        bidirectional=args.bidirectional)
    completed, added, rows = complete_external_thin(masks[0], eligible,
        maximum_radius=args.maximum_radius, maximum_area=args.maximum_area)
    heldout_screen, heldout_world, heldout_report = observed_witnesses(frames, camera, 0)
    future_conflicts = added & heldout_world
    output = masks.copy()
    output[0] = completed
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out / 'masks.npz', masks=output, camera=camera, source_indices=indices)
    np.savez_compressed(args.out / 'diagnostic-maps.npz', added=added, eligible=eligible,
                        heldout_world=heldout_world, heldout_screen=heldout_screen,
                        prior_screen=prior_screen, prior_world=prior_world)
    image = preview(frames[0])
    before, after, change = image.copy(), image.copy(), image.copy()
    for canvas, mask in ((before, masks[0]), (after, completed)):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (30, 235, 235), 1)
    change[added] = (40, 235, 40)
    change[future_conflicts] = (0, 0, 255)
    cv2.imwrite(str(args.out / 'completion-overlay.png'), after)
    cv2.imwrite(str(args.out / 'added-pixels.png'), change)
    cv2.imwrite(str(args.out / 'before-after.jpg'), np.hstack((before, after)))
    result = dict(status='rejected_observed_world_regression' if future_conflicts.any()
                  else 'diagnostic_no_observed_world_conflict', operation='replace-screen',
                  source_indices=indices.tolist(), source_manifest=manifest,
                  parent_report=str(args.candidate.resolve()), parent_report_sha256=digest(args.candidate),
                  prior_witnesses=str(args.prior.resolve()), prior_witnesses_sha256=digest(args.prior),
                  prior_report_sha256=digest(args.prior.parent / 'report.json'),
                  previous_pixel_sha256=prior_entry['pixel_sha256'],
                  prior_screen_used_as_constraint=True, prior_world_used_as_constraint=True,
                  camera_foreground_footprint_veto=args.guard_known_foreground,
                  bidirectional_camera_comparison=args.bidirectional,
                  opposite_direction_world_fit_veto=args.bidirectional,
                  footprint_scope='source0 proposal reused only as an exclusion under the SCREEN hypothesis; '
                                  'its complement is not certified WORLD',
                  future_world_used_as_constraint=False,
                  constraint_preservation_is_not_accuracy=True,
                  inference='attached thin exterior components of native matching prior-pair SCREEN evidence',
                  unchanged_source_indices=indices[1:].tolist(), added_pixels=int(added.sum()),
                  added_prior_world_pixels=int((added & prior_world).sum()),
                  heldout_future_world_pixels=int(heldout_world.sum()),
                  added_heldout_future_world_pixels=int(future_conflicts.sum()),
                  added_heldout_future_screen_pixels=int((added & heldout_screen).sum()),
                  added_without_future_classification=int((added & ~(heldout_screen | heldout_world)).sum()),
                  added_prior_screen_mae=float(screen_error[added].mean()) if added.any() else None,
                  added_prior_world_mae=float(world_error[added].mean()) if added.any() else None,
                  maximum_radius=args.maximum_radius, maximum_area=args.maximum_area,
                  components=rows, heldout_future_evidence=heldout_report,
                  source_pixels_modified=False, generated_rgb=False,
                  scope='conditional exterior support only, not a solved alpha matte or artifact-free output',
                  code_sha256=code_hash,
                  artifact_sha256={name:digest(args.out / name) for name in ('masks.npz', 'diagnostic-maps.npz')})
    (args.out / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key:result[key] for key in ('status', 'added_pixels', 'added_heldout_future_world_pixels',
                                                  'added_without_future_classification')}), flush=True)


def main():
    """Parse one bounded external-contour diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--maximum-radius', type=float, default=4)
    parser.add_argument('--maximum-area', type=int, default=4096)
    parser.add_argument('--guard-known-foreground', action='store_true',
                        help='reject camera comparisons whose cubic footprint samples proposed foreground')
    parser.add_argument('--bidirectional', action='store_true',
                        help='use both observed pair directions and reject valid opposite WORLD fits')
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
