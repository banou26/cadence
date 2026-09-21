"""Source-color region proposals; a plate match cannot veto visible clothing.

This is an additive hypothesis, not a semantic ownership certificate. The
inferred foreground cores can themselves be wrong. Ambiguous colors abstain.
"""
from dataclasses import dataclass

import cv2
import numpy as np

import extract
import reconstruct


@dataclass
class Completion:
    alpha: np.ndarray
    added_regions: np.ndarray
    added_ink: np.ndarray
    background: np.ndarray
    report: dict


def region_decisions(centers, foreground, background, candidates, *,
                     color_limit=8., separation=12.):
    """Require both a close foreground exemplar and a separated local BG class."""
    centers = np.asarray(centers, np.float64)
    arrays = (foreground, background, candidates)
    if centers.ndim != 2 or centers.shape[1] != 3 or not np.isfinite(centers).all():
        raise ValueError('finite region color centers required')
    if any(a.dtype != bool or a.shape != centers.shape[:1] for a in arrays):
        raise ValueError('matching boolean region roles required')
    if color_limit < 0 or separation <= 0:
        raise ValueError('nonnegative color limit and positive separation required')
    fg = np.flatnonzero(foreground & ~background)
    bg = np.flatnonzero(background & ~foreground)
    rows, accepted = [], np.zeros(len(centers), bool)
    for index in np.flatnonzero(candidates & ~foreground & ~background):
        if not len(fg) or not len(bg):
            rows.append(dict(region=int(index), accepted=False, reason='missing_competing_seeds'))
            continue
        foreground_distance = float(np.linalg.norm(centers[fg] - centers[index], axis=1).min())
        background_distance = float(np.linalg.norm(centers[bg] - centers[index], axis=1).min())
        keep = foreground_distance <= color_limit and background_distance >= foreground_distance + separation
        accepted[index] = keep
        rows.append(dict(region=int(index), accepted=bool(keep),
                         foreground_distance=foreground_distance,
                         background_distance=background_distance))
    return accepted, rows


def complete(frame, alpha, origin, *, padding=32, core_size=5,
             color_limit=8., separation=12., minimum_region=8):
    """Classify missing flat regions using source FG cores and exterior BG anchors.

    The current state box is a proposal boundary, not an ownership label. Missing
    regions must touch the existing silhouette through source ink, remain wholly
    inside the box, and have positive competing color evidence. No holes are
    filled by geometry alone; only inferred ink within two pixels of an admitted
    region can additionally be proposed. RGB is never changed.
    """
    if frame.dtype != np.uint16 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError('original uint16 BGR frame required')
    x, y = map(int, origin)
    height, width = frame.shape[:2]
    if alpha.dtype != bool or alpha.ndim != 2 or not alpha.any():
        raise ValueError('nonempty boolean source mask required')
    h, w = alpha.shape
    if min(x, y) < 0 or x + w > width or y + h > height:
        raise ValueError('source-bounded state required')
    if padding < 1 or core_size < 1 or core_size % 2 != 1 or minimum_region < 1:
        raise ValueError('positive padding, odd core size, and minimum region required')
    count, regions, lines = reconstruct.flat_regions(frame)
    left, top = max(0, x - padding), max(0, y - padding)
    right, bottom = min(width, x + w + padding), min(height, y + h + padding)
    crop = regions[top:bottom, left:right]
    local_counts = np.bincount(crop.ravel(), minlength=count)
    state_regions = regions[y:y+h, x:x+w]
    inside = np.bincount(state_regions.ravel(), minlength=count)
    totals = np.bincount(regions.ravel(), minlength=count)
    outside = totals - inside
    core = cv2.erode(alpha.astype(np.uint8), np.ones((core_size, core_size), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    core_counts = np.bincount(state_regions[core], minlength=count)
    near = cv2.dilate(alpha.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    adjacent = np.bincount(state_regions[near], minlength=count) > 0
    foreground = (core_counts >= minimum_region) & (core_counts >= .25 * inside)
    background = (outside >= extract.MIN_OUT) & (outside >= extract.OUT_SHARE * totals)
    conflicts = foreground & background
    foreground[conflicts] = False
    background[conflicts] = False
    foreground[0] = background[0] = False
    background &= local_counts >= minimum_region
    centers = np.zeros((count, 3), np.float64)
    colors = frame[top:bottom, left:right].astype(np.float64) / 257.
    for channel in range(3):
        centers[:, channel] = np.bincount(crop.ravel(), weights=colors[..., channel].ravel(),
                                         minlength=count) / np.maximum(local_counts, 1)
    candidates = (inside >= minimum_region) & (outside == 0) & adjacent & ~conflicts
    candidates[0] = False
    accepted, rows = region_decisions(centers, foreground, background, candidates,
                                     color_limit=color_limit, separation=separation)
    added_regions = accepted[state_regions] & ~alpha
    # An ink proposal is local to a newly supported color region, never a bridge
    # between arbitrary mask islands or a fill of a background opening.
    rim = cv2.dilate(added_regions.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    added_ink = rim & lines[y:y+h, x:x+w] & ~alpha
    for row in rows:
        row.update(pixels=int(inside[row['region']]), core_pixels=int(core_counts[row['region']]))
    report = dict(added_region_pixels=int(added_regions.sum()), added_ink_pixels=int(added_ink.sum()),
                  foreground_seeds=int(foreground.sum()), background_seeds=int(background.sum()),
                  conflicting_regions=int(conflicts.sum()), proposed_regions=rows,
                  color_limit=color_limit, separation=separation, core_size=core_size,
                  padding=padding, minimum_region=minimum_region, plate_used=False,
                  region_growth=False, semantic_ownership_certified=False)
    return Completion(alpha | added_regions | added_ink, added_regions, added_ink,
                      background[state_regions], report)
