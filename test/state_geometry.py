"""Pool held silhouettes through the integer placements used to render their RGB.

Camera positions seed the search; they never place a contributed mask. Each state
is one rectangular cut from one original, with no resampling or colour synthesis.
Runs which cannot establish that contract are returned as refusals for the caller
to split or inspect, rather than silently acquiring per-frame replacement pixels.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from extract import Entry


@dataclass
class GeometryResult:
    states: list = field(default_factory=list)
    placements: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)
    refusals: list = field(default_factory=list)


class GeometryRefusal(ValueError):
    def __init__(self, reason, **details):
        super().__init__(reason)
        self.reason = reason
        self.details = details


def _visible_slices(shape, state_shape, x, y):
    height, width = shape
    h, w = state_shape
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    if right <= left or bottom <= top:
        return None
    return ((slice(top, bottom), slice(left, right)),
            (slice(top - y, bottom - y), slice(left - x, right - x)))


def integer_fit(frame, rgb, alpha, x, y, *, search=10,
                ambiguity_codes=0.05, minimum_visible_fraction=0.2):
    """Masked integer SSD with explicit visibility and competing-fit checks.

Missing frame pixels contribute neither error nor evidence. Normalizing by the
visible alpha count prevents clipping from being mistaken for a lower error.
"""
    if not alpha.any():
        raise GeometryRefusal('empty alpha')
    h, w = alpha.shape
    left, top = x - search, y - search
    roi_shape = (h + 2 * search, w + 2 * search)
    roi = np.zeros((*roi_shape, 3), np.float32)
    valid = np.zeros(roi_shape, np.float32)
    overlap = _visible_slices(frame.shape[:2], roi_shape, left, top)
    if overlap is None:
        raise GeometryRefusal('no visible search window')
    target, window = overlap
    scale = 257 if frame.dtype == np.uint16 else 1
    roi[window] = frame[target].astype(np.float32) / scale
    valid[window] = 1
    template = rgb.astype(np.float32) / scale
    mask = alpha.astype(np.float32)
    three = np.repeat(mask[..., None], 3, axis=2)
    counts = cv2.matchTemplate(valid, mask, cv2.TM_CCORR)
    f2 = cv2.matchTemplate(roi * roi, three, cv2.TM_CCORR)
    cross = cv2.matchTemplate(roi, template * three, cv2.TM_CCORR)
    s2 = cv2.matchTemplate(valid, (template * template).sum(axis=2) * mask,
                         cv2.TM_CCORR)
    costs = np.maximum(f2 - 2 * cross + s2, 0) / (3 * np.maximum(counts, 1))
    costs[counts < max(1, int(np.ceil(alpha.sum() * minimum_visible_fraction)))] = np.inf
    order = np.argsort(costs, axis=None, kind='stable')
    if not np.isfinite(costs.flat[order[0]]):
        raise GeometryRefusal('insufficient visible alpha')

    # Template matching uses float accumulators. Recheck close contenders in
    # float64; a fixed top-k could discard the winner after cancellation near zero.
    uncertainty = (64 * np.finfo(np.float32).eps
                   * (np.abs(f2) + 2 * np.abs(cross) + np.abs(s2))
                   / (3 * np.maximum(counts, 1)))
    finite = np.isfinite(costs)
    band = float(costs.flat[order[0]]) + 2 * float(uncertainty[finite].max())
    shortlist = np.union1d(np.flatnonzero(finite & (costs <= band)), order[:2])
    direct = []
    for offset in shortlist:
        oy, ox = np.unravel_index(offset, costs.shape)
        px, py = left + int(ox), top + int(oy)
        overlap = _visible_slices(frame.shape[:2], alpha.shape, px, py)
        if overlap is None or not np.isfinite(costs.flat[offset]):
            continue
        target, source = overlap
        visible = alpha[source]
        residual = (frame[target].astype(np.float64) - rgb[source].astype(np.float64)) / scale
        direct.append((float(np.mean(residual[visible] ** 2)), px, py,
                       int(visible.sum())))
    direct.sort(key=lambda value: (value[0], value[2], value[1]))
    best = direct[0]
    margin = float('inf') if len(direct) == 1 else direct[1][0] - best[0]
    if margin <= ambiguity_codes ** 2:
        raise GeometryRefusal('ambiguous integer placement', best_mse=best[0],
                              competing_mse=direct[1][0], margin=margin)
    return best[1], best[2], {'mse': best[0], 'visible': best[3],
                             'competing_mse_margin': margin}


def pool_in_source(entries, placements, source_origin, source_shape):
    """Bring raw silhouette pixels into the RGB source using fitted translations."""
    height, width = source_shape
    columns, rows = [], []
    hx, hy = source_origin
    for index, x, y, _, _, mask in entries:
        py, px = np.nonzero(mask)
        seat_x, seat_y = placements[index]
        columns.append(px + x - seat_x + hx)
        rows.append(py + y - seat_y + hy)
    xs, ys = np.concatenate(columns), np.concatenate(rows)
    if not len(xs):
        raise GeometryRefusal('empty pooled silhouette')
    absent = (xs < 0) | (ys < 0) | (xs >= width) | (ys >= height)
    if absent.any():
        raise GeometryRefusal('source does not contain pooled silhouette',
                              missing_pixels=int(absent.sum()))
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    alpha = np.zeros((y1 - y0, x1 - x0), bool)
    alpha[ys - y0, xs - x0] = True
    return (x0, y0), alpha


def _identity(frame, rgb, alpha, x, y, shows):
    target, source = _visible_slices(frame.shape[:2], alpha.shape, x, y)
    visible = alpha[source]
    scale = 257 if frame.dtype == np.uint16 else 1
    gap = np.abs(frame[target].astype(np.float32) - rgb[source].astype(np.float32)) / scale
    return {'visible': int(visible.sum()),
            'wrong': int((gap.max(axis=2)[visible] > shows).sum()),
            'mean_error': float(gap[visible].mean())}


def _one_home(frames, entries, run, spots, home, *, search, max_rounds, shows,
              max_wrong, max_wrong_fraction, ambiguity_codes, minimum_visible_fraction):
    at = {entry[0]: entry for entry in entries}
    _, hx, hy, _, _, mask = at[home]
    origin, alpha = (hx, hy), mask.copy()
    visited = set()
    for iteration in range(max_rounds):
        hx, hy = origin
        h, w = alpha.shape
        rgb = frames[home, hy:hy + h, hx:hx + w].copy()
        placements, fits = {}, {}
        for index in run:
            if index == home:
                placements[index] = origin
                fits[index] = {'mse': 0., 'visible': int(alpha.sum()),
                               'competing_mse_margin': None}
                continue
            dx, dy = np.rint(spots[home] - spots[index]).astype(int)
            px, py, fit = integer_fit(frames[index], rgb, alpha, hx + int(dx), hy + int(dy),
                                     search=search, ambiguity_codes=ambiguity_codes,
                                     minimum_visible_fraction=minimum_visible_fraction)
            placements[index], fits[index] = (px, py), fit
        updated_origin, updated_alpha = pool_in_source(
            [at[index] for index in run], placements, origin, frames.shape[1:3])
        if updated_origin == origin and np.array_equal(updated_alpha, alpha):
            break
        signature = (updated_origin, updated_alpha.shape, updated_alpha.tobytes(),
                     tuple(placements[index] for index in run))
        if signature in visited:
            raise GeometryRefusal('mask and placement cycle', rounds=iteration + 1)
        visited.add(signature)
        origin, alpha = updated_origin, updated_alpha
    else:
        raise GeometryRefusal('mask and placement did not converge', rounds=max_rounds)

    identity = {}
    for index in run:
        px, py = placements[index]
        evidence = _identity(frames[index], rgb, alpha, px, py, shows)
        budget = max_wrong
        if max_wrong_fraction is not None:
            budget = min(budget, int(np.floor(evidence['visible'] * max_wrong_fraction)))
        if evidence['wrong'] > budget:
            raise GeometryRefusal('expanded alpha changes drawing', frame=index,
                                  wrong=evidence['wrong'], budget=budget,
                                  visible=evidence['visible'])
        identity[index] = evidence
    return rgb, alpha, placements, {'home': home, 'source_origin': list(origin),
                                    'rounds': iteration + 1, 'alpha_pixels': int(alpha.sum()),
                                    'fits': fits, 'identity': identity}


def states_in_fitted_coordinates(frames, entries: list[Entry], runs, spots, *,
                                 search=10, max_rounds=5, shows=30, max_wrong=1200,
                                 max_wrong_fraction=0.01, ambiguity_codes=0.05,
                                 minimum_visible_fraction=0.2, max_homes=5):
    """Return accepted states/placements and explicit whole-run refusals.

    Input entries must be raw per-frame masks, NOT camera-pooled masks. Membership
    is frozen: this function never joins runs or substitutes pixels to hide errors.
    It may choose a later source when an entering drawing is initially clipped.
    Each returned uint8 alpha is 0/1, matching extract.states_of's contract.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype not in (np.uint8, np.uint16):
        raise ValueError('frames must be N,H,W,3 uint8 or uint16 originals')
    spots = np.asarray(spots, dtype=np.float64)
    if spots.shape != (len(frames), 2) or not np.isfinite(spots).all():
        raise ValueError('spots must contain one finite x,y camera position per original')
    if search < 0 or max_rounds < 1 or max_homes < 1 or shows < 0 or max_wrong < 0:
        raise ValueError('invalid search, iteration, or identity budget')
    if ((max_wrong_fraction is not None and not 0 <= max_wrong_fraction <= 1)
            or not 0 < minimum_visible_fraction <= 1):
        raise ValueError('invalid identity or visibility fraction')
    if ambiguity_codes < 0:
        raise ValueError('ambiguity_codes must be nonnegative')
    height, width = frames.shape[1:3]
    at = {}
    for entry in entries:
        index, x, y, w, h, mask = entry
        if (index in at or index < 0 or index >= len(frames) or x < 0 or y < 0
                or x + w > width or y + h > height or mask.shape != (h, w)
                or mask.dtype != bool or not mask.any()):
            raise ValueError('entries must be unique, nonempty boolean masks inside originals')
        at[index] = entry
    flattened = [index for run in runs for index in run]
    if len(set(flattened)) != len(flattened) or any(index not in at for index in flattened):
        raise ValueError('runs must contain unique frames with raw entries')
    result = GeometryResult()
    for run in runs:
        if not run:
            raise ValueError('empty run')
        if len(run) == 1:
            index, x, y, w, h, mask = at[run[0]]
            number = len(result.states)
            result.states.append((frames[index, y:y + h, x:x + w].copy(), mask.astype(np.uint8)))
            result.placements.append({'frame': index, 'state': number, 'x': x, 'y': y, 'error': 0.})
            result.diagnostics.append({'run': list(run), 'home': index, 'source_origin': [x, y],
                                       'rounds': 0, 'alpha_pixels': int(mask.sum()), 'fits': {},
                                       'identity': {}, 'rejected_homes': []})
            continue
        candidates = sorted(run, key=lambda index: (-int(at[index][5].sum()), index))
        failures = []
        for home in candidates[:max_homes]:
            try:
                rgb, alpha, placements, evidence = _one_home(
                    frames, entries, run, spots, home, search=search, max_rounds=max_rounds,
                    shows=shows, max_wrong=max_wrong, max_wrong_fraction=max_wrong_fraction,
                    ambiguity_codes=ambiguity_codes, minimum_visible_fraction=minimum_visible_fraction)
            except GeometryRefusal as error:
                failures.append({'home': home, 'reason': error.reason, **error.details})
                continue
            number = len(result.states)
            result.states.append((rgb, alpha.astype(np.uint8)))
            for index in run:
                px, py = placements[index]
                result.placements.append({'frame': index, 'state': number, 'x': px, 'y': py,
                                          'error': round(evidence['identity'][index]['mean_error'], 3)})
            result.diagnostics.append({'run': list(run), **evidence, 'rejected_homes': failures})
            break
        else:
            result.refusals.append({'run': list(run), 'attempts': failures})
    result.placements.sort(key=lambda place: place['frame'])
    return result
