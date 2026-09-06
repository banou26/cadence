"""Source-only whole-shot proposal selection and tracked motion diagnostics.

Neural contours propose ownership. Observed pair fits establish hold space only
on those pairs; neither missing contours nor redraws establish world ownership.
"""
import cv2
import numpy as np

from cadence.object_motion import measure_object_pair
from cadence.semantic import classify_proposal


def measure_shot_pair(first, second, mask_first, mask_second, matrix):
    """Retry resolution-limited pair abstentions at native image resolution.

Thin figures may have no interior textured support after 3x downsampling and
erosion. The retry changes sampling density, never fit or agreement thresholds.
Ambiguous or mixed measured motion is not retried until something passes.
"""
    result = measure_object_pair(first, second, mask_first, mask_second, matrix)
    incomplete = {'insufficient_common_interior', 'insufficient_texture', 'insufficient_spatial_support'}
    if (result['hold_space'] == 'unknown' and result.get('reason') in incomplete
            and first.shape[1] > 640):
        native = measure_object_pair(first, second, mask_first, mask_second, matrix,
                                     max_width=int(first.shape[1]))
        native['bounded_resolution_attempt'] = result
        native['resolution_policy'] = 'native retry of insufficient sampled support; thresholds unchanged'
        return native
    return result


def select_shot_proposals(frames, matrices, seed_index, proposals, score):
    """Rank all automatic contours by motion support, without a stability veto.

Each proposal is ``(native_boolean_mask, metadata)``. The same contour on an
adjacent source is explicitly an identity-motion hypothesis, not a track. At
least one adjacent pair must fit SCREEN, none may fit WORLD, and the bounded
signed evidence must reject substantial camera-following contamination.
Return selected original indices and JSON-compatible decisions for all inputs.
"""
    frames, matrices, score = np.asarray(frames), np.asarray(matrices), np.asarray(score)
    if (frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 2
            or matrices.shape != (len(frames), 3, 3)
            or not 0 <= seed_index < len(frames)
            or score.ndim != 2 or not np.isfinite(score).all()):
        raise ValueError('invalid source, camera, seed or evidence geometry')
    rows, small_masks = [], []
    neighbors = [i for i in (seed_index - 1, seed_index + 1) if 0 <= i < len(frames)]
    for index, (mask, metadata) in enumerate(proposals):
        mask = np.asarray(mask)
        if mask.dtype != np.bool_ or mask.shape != frames.shape[1:3]:
            raise ValueError('proposals must be native boolean masks')
        small = cv2.resize(mask.astype(np.float32), score.shape[::-1], interpolation=cv2.INTER_AREA)
        decision = classify_proposal(small, score)
        row = dict(index=index, metadata=metadata, motion_evidence=decision,
                   selected=False, accepted=False, pair_measurements=[])
        if not decision['accepted']:
            row['reason'] = decision['reason']
        else:
            for neighbor in neighbors:
                first, second = sorted((seed_index, neighbor))
                pair = measure_shot_pair(frames[first], frames[second], mask, mask,
                                         matrices[second] @ np.linalg.inv(matrices[first]))
                row['pair_measurements'].append(dict(first=first, second=second, **pair))
            spaces = [pair['hold_space'] for pair in row['pair_measurements']]
            if 'world' in spaces:
                row['reason'] = 'observed_world_pair'
            elif 'screen' not in spaces:
                row['reason'] = 'no_observed_screen_pair'
            else:
                row.update(accepted=True, reason='observed_screen_pair')
        rows.append(row)
        small_masks.append(small > .5)
    ranking = sorted((i for i, row in enumerate(rows) if row['accepted']),
                     key=lambda i: (rows[i]['motion_evidence']['strong_screen_pixels'],
                                    rows[i]['motion_evidence']['positive_mass']), reverse=True)
    selected, covered = [], np.zeros(score.shape, bool)
    for index in ranking:
        mask, row = small_masks[index], rows[index]
        redundant = any((mask & small_masks[old]).sum() >= .9 * mask.sum()
                        or (mask & small_masks[old]).sum() >= .8 * (mask | small_masks[old]).sum()
                        for old in selected)
        new_support = int((mask & ~covered & (score >= 1)).sum())
        if redundant or new_support < max(6, .1 * row['motion_evidence']['strong_screen_pixels']):
            row['selection_reason'] = 'redundant_object_or_part'
            continue
        row.update(selected=True, selection_reason='additional_screen_support',
                   additional_screen_pixels=new_support)
        selected.append(index)
        covered |= mask
    return selected, rows


def audit_shot_tracks(frames, matrices, object_masks, scores):
    """Audit every tracked object on every adjacent observed source pair.

Object masks have shape ``(objects, sources, height, width)``. Return proposed
SCREEN union, pair-supported subset, unresolved ownership, and diagnostics.
The proposed union is explicitly diagnostic across redraws. Unresolved maps
include unsupported proposed ownership and strong SCREEN evidence missed by
all proposals. Neutral unproposed pixels are not claimed to be known WORLD.
"""
    frames, matrices, masks = np.asarray(frames), np.asarray(matrices), np.asarray(object_masks)
    if (frames.ndim != 4 or masks.ndim != 4 or masks.dtype != np.bool_
            or masks.shape[1:] != frames.shape[:3] or len(scores) != len(frames)
            or matrices.shape != (len(frames), 3, 3)):
        raise ValueError('source, track, camera and evidence geometry must agree')
    candidate = np.any(masks, axis=0)
    supported = np.zeros_like(candidate)
    rows = []
    for object_index, track in enumerate(masks):
        pairs, support = [], np.zeros(len(frames), bool)
        for first in range(len(frames) - 1):
            second = first + 1
            result = measure_shot_pair(frames[first], frames[second], track[first], track[second],
                                       matrices[second] @ np.linalg.inv(matrices[first]))
            pairs.append(dict(first=first, second=second, **result))
            if result['hold_space'] == 'screen':
                support[first:second + 1] = True
        supported |= track & support[:, None, None]
        rows.append(dict(object_index=object_index, pair_supported_sources=np.flatnonzero(support).tolist(),
                         pairs=pairs))
    missed = np.zeros_like(candidate)
    for index, score in enumerate(scores):
        strong = cv2.resize((np.asarray(score) >= 1).astype(np.uint8),
                            frames.shape[2:0:-1], interpolation=cv2.INTER_NEAREST_EXACT) > 0
        missed[index] = strong & ~candidate[index]
    unknown = (candidate & ~supported) | missed
    return candidate, supported, unknown, dict(objects=rows,
        candidate_pixels=[int(mask.sum()) for mask in candidate],
        pair_supported_pixels=[int(mask.sum()) for mask in supported],
        uncovered_strong_screen_pixels=[int(mask.sum()) for mask in missed],
        unknown_pixels=[int(mask.sum()) for mask in unknown],
        neutral_unproposed_pixels='unclassified, not certified world',
        redraw_policy='candidate identity continues, but motion evidence does not cross a redraw')
