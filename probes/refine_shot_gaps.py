"""Carve observed camera-moving gaps from every tracked object, without RGB edits."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.layers import warp_image, warp_validity
from cadence.object_motion import measure_object_pair
from probes.probe_gap_carve import carve_proposal, transport_world_witnesses
from probes.recompose_native_masks import validate_artifact, validate_candidate_manifest
from tools.layered import load_frames, preview


def pair_witnesses(first, second, first_mask, second_mask, transform):
    """Return strict SCREEN/WORLD patch witnesses in the second source geometry.

    Inputs are pre-smoothed native float BGR frames and boolean tracked supports.
    The caller must establish a held drawing before accepting WORLD evidence;
    local color comparisons alone cannot distinguish a redraw from a world gap.
    SCREEN evidence can conservatively veto carving even on a redrawn pair.
    """
    screen_error = np.abs(second - first).mean(axis=2)
    world_error = np.abs(second - warp_image(first, transform)).mean(axis=2)
    screen_mean, world_mean = (cv2.blur(error, (5, 5))
                               for error in (screen_error, world_error))
    screen_max, world_max = (cv2.dilate(error, np.ones((5, 5), np.uint8))
                             for error in (screen_error, world_error))
    common = first_mask & second_mask & warp_validity(first_mask, transform)
    screen = common & (screen_mean <= 2) & (screen_max <= 4)
    screen &= (world_mean >= screen_mean + 3) & (world_mean >= 3 * screen_mean)
    world = common & (world_mean <= 2) & (world_max <= 4)
    world &= (screen_mean >= world_mean + 3) & (screen_mean >= 3 * world_mean)
    return screen, world


def consensus_witnesses(screen_votes, world_votes):
    """Require two pair observations and exclude any contrary witnessed label."""
    return ((screen_votes >= 2) & (world_votes == 0),
            (world_votes >= 2) & (screen_votes == 0))


def fill_witnessed_holes(mask, screen, world, *, maximum_area=256):
    """Fill small enclosed proposal holes only with SCREEN support and no WORLD vote.

    Open contour gaps, large enclosed regions, and wholly unknown holes remain
    unchanged. Input evidence must be established independently of this fill.
    """
    holes = binary_fill_holes(mask) & ~mask
    count, labels, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    filled = mask.copy()
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area > maximum_area:
            continue
        x, y, width, height = stats[label, :4]
        loc = np.s_[y:y + height, x:x + width]
        component = labels[loc] == label
        if ((world[loc] & component).any()
                or (screen[loc] & component).sum() < max(1, np.ceil(.15 * area))):
            continue
        filled[loc] |= component
    return filled


def refine_object(frames, matrices, masks, *, radius=3, fill_holes=False,
                  extra_screen=None, extra_world=None):
    """Refine one object using held-pair constraints and verified WORLD transport.

    Unknown contour pixels keep their original proposal prior. No label is
    transported through a redraw unless current RGB agrees with at least two
    independently located observed WORLD patches. Heuristic fit thresholds are
    not ground-truth segmentation guarantees.
    """
    if masks.dtype != np.bool_ or masks.shape != frames.shape[:3]:
        raise ValueError('one native boolean mask is required for every source')
    extra_screen = np.zeros_like(masks) if extra_screen is None else np.asarray(extra_screen)
    extra_world = np.zeros_like(masks) if extra_world is None else np.asarray(extra_world)
    if any(value.dtype != np.bool_ or value.shape != masks.shape
           for value in (extra_screen, extra_world)):
        raise ValueError('additional witnesses must be native boolean source maps')
    count = len(frames)
    smooth = [cv2.GaussianBlur(frame, (0, 0), 1) for frame in frames]
    scopes = np.stack([binary_fill_holes(mask) for mask in masks]) if fill_holes else masks
    screen_votes = np.zeros(masks.shape, np.uint16)
    world_votes = np.zeros(masks.shape, np.uint16)
    pair_rows = []
    inverse = np.linalg.inv(matrices)
    for first in range(count):
        for second in range(first + 1, min(count, first + radius + 1)):
            transform = matrices[second] @ inverse[first]
            fit = measure_object_pair(frames[first], frames[second], masks[first],
                                      masks[second], transform)
            pair_rows.append(dict(first=first, second=second, fit=fit))
            for a, b in ((first, second), (second, first)):
                screen, world = pair_witnesses(smooth[a], smooth[b], scopes[a], scopes[b],
                                               matrices[b] @ inverse[a])
                screen_votes[b] += screen
                if fit['hold_space'] == 'screen':
                    world_votes[b] += world
    consensus_screen, world = consensus_witnesses(screen_votes, world_votes)
    # A single direct SCREEN counterexample is enough to prohibit WORLD carving,
    # even when it is not enough to establish repeated SCREEN consensus.
    screen = (screen_votes > 0) | extra_screen
    world &= ~extra_screen
    refined = masks.copy()
    rows = []
    for index in range(count):
        proposal = (fill_witnessed_holes(masks[index], consensus_screen[index] | extra_screen[index],
                                         (world_votes[index] > 0) | extra_world[index])
                    if fill_holes else masks[index])
        donors = np.array([j for j in range(count)
                           if j != index and world[j].any()], dtype=np.int64)
        transported = np.zeros(masks.shape[1:], bool)
        if len(donors) >= 2:
            transported, _ = transport_world_witnesses(frames, matrices, donors,
                                                       world[donors], target=index)
        seeds = (world[index] | transported) & ~screen[index]
        protected = screen[index] & proposal
        refined[index], row = carve_proposal(frames[index], proposal, seeds,
                                             screen_seeds=protected)
        row.update(source_index=index, direct_world_pixels=int(world[index].sum()),
                   filled_hole_pixels=int((proposal & ~masks[index]).sum()),
                   transported_world_pixels=int((transported & masks[index]).sum()),
                   screen_constraint_pixels=int(protected.sum()),
                   consensus_screen_pixels=int(consensus_screen[index].sum()),
                   extra_screen_constraint_pixels=int((extra_screen[index] & proposal).sum()),
                   removed_screen_constraint_pixels=int((protected & ~refined[index]).sum()))
        rows.append(row)
    return refined, screen, world, dict(pairs=pair_rows, frames=rows)


def run(args):
    """Load source-matched joint tracks and export a separate all-object experiment."""
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('use a new or empty output directory')
    provenance = json.loads(args.provenance.read_text())
    artifact_verified = validate_artifact(provenance, args.tracks)
    if not artifact_verified:
        raise ValueError('joint track refinement requires a producer-declared artifact hash')
    with np.load(args.tracks) as data:
        masks = data['object_masks'].copy()
        indices = data['source_indices'].copy()
        matrices = data['camera'].copy()
        object_ids = data['object_ids'].copy()
    if (indices.ndim != 1 or not np.array_equal(indices, np.arange(len(indices)))
            or masks.dtype != np.bool_ or masks.ndim != 4
            or masks.shape[:2] != (len(indices), len(object_ids))):
        raise ValueError('expected consecutive source-zero native object tracks [N,K,H,W]')
    manifest = []
    frames, _ = load_frames(args.source, limit=len(indices), manifest=manifest)
    if masks.shape[2:] != frames.shape[1:3] or matrices.shape != (len(frames), 3, 3):
        raise ValueError('object tracks differ from native source geometry')
    if provenance.get('source_manifest') != manifest:
        raise ValueError('object track provenance must match all original source pixels')
    extra_screen, extra_world = np.zeros(frames.shape[:3], bool), np.zeros(frames.shape[:3], bool)
    extra_provenance = None
    if args.extra_witnesses:
        extra_provenance = json.loads((args.extra_witnesses.parent / 'report.json').read_text())
        if not validate_artifact(extra_provenance, args.extra_witnesses):
            raise ValueError('additional witnesses require an artifact hash')
        with np.load(args.extra_witnesses) as data:
            wi = data['source_indices']
            if (wi.ndim != 1 or wi.dtype.kind not in 'iu' or len(np.unique(wi)) != len(wi)
                    or np.any(wi < 0) or np.any(wi >= len(frames))):
                raise ValueError('additional witness indices must be unique native source indices')
            validate_candidate_manifest(extra_provenance['source_manifest'], manifest, wi)
            if not np.array_equal(data['camera'], matrices[wi]):
                raise ValueError('additional witness camera differs from tracked sources')
            for name, target in (('screen', extra_screen), ('world', extra_world)):
                if data[name].dtype != np.bool_ or data[name].shape != (len(wi), *frames.shape[1:3]):
                    raise ValueError('additional witnesses must match native source geometry')
                target[wi] = data[name]
    args.out.mkdir(parents=True, exist_ok=True)
    refined = np.zeros(frames.shape[:3], bool)
    screen = np.zeros_like(refined)
    world = np.zeros_like(refined)
    rows = []
    for slot, object_id in enumerate(object_ids):
        corrected, sc, wo, row = refine_object(frames, matrices, masks[:, slot], radius=args.radius,
                                               fill_holes=args.fill_witnessed_holes,
                                               extra_screen=extra_screen, extra_world=extra_world)
        refined |= corrected
        screen |= sc
        world |= wo
        row['object_id'] = int(object_id)
        rows.append(row)
        print(json.dumps(dict(object_id=int(object_id),
                              removed_pixels=int((masks[:, slot] & ~corrected).sum()))), flush=True)
    before = np.any(masks, axis=1)
    for index in indices:
        image = preview(frames[index]).copy()
        image[before[index] & ~refined[index]] = (0, 0, 255)
        cv2.imwrite(str(args.out / f'removed-{index:05d}.png'), image)
    np.savez_compressed(args.out / 'masks.npz', masks=refined, source_indices=indices)
    np.savez_compressed(args.out / 'witnesses.npz', screen=screen, world=world, before=before)
    report = dict(status='experimental_requires_visual_review', operation='replace-screen',
                  scope='All-object witnessed gap refinement, no classical fallback or RGB edits',
                  source_manifest=manifest, source_indices=indices.tolist(), objects=rows,
                  candidate_provenance=provenance,
                  tracks_sha256=hashlib.sha256(args.tracks.read_bytes()).hexdigest(),
                  tracks_provenance_hash_verified=artifact_verified,
                  artifact_sha256={'masks.npz': hashlib.sha256((args.out / 'masks.npz').read_bytes()).hexdigest()},
                  removed_pixels_by_source=[int((a & ~b).sum()) for a, b in zip(before, refined)],
                  filled_pixels_by_source=[int((b & ~a).sum()) for a, b in zip(before, refined)],
                  fill_witnessed_holes=args.fill_witnessed_holes,
                  extra_witnesses_used_as_constraints=extra_provenance,
                  extra_world_policy='veto hole filling only, never single-pair WORLD carving',
                  constraint_preservation_is_not_accuracy=True,
                  code_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                               for name in ('probes/refine_shot_gaps.py', 'probes/probe_gap_carve.py',
                                            'cadence/object_motion.py', 'cadence/segmentation.py')})
    (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('tracks', type=Path)
    parser.add_argument('--provenance', type=Path, required=True)
    parser.add_argument('--radius', type=int, default=3)
    parser.add_argument('--fill-witnessed-holes', action='store_true')
    parser.add_argument('--extra-witnesses', type=Path,
                        help='hash-bound observed witnesses; these cease to be held-out controls')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.radius < 1 or args.threads < 1:
        parser.error('radius and threads must be positive')
    cv2.setNumThreads(args.threads)
    run(args)


if __name__ == '__main__':
    main()
