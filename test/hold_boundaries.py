"""Preserve established drawing boundaries while testing improved source masks.

This only splits proposed holds. It never certifies a new hold, borrows RGB, or
assumes that a newly extracted layer keeps its previous numerical ID.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from layer_files import state_paths


@dataclass(frozen=True)
class BaselineTrack:
    layer: int
    entries: dict
    states: dict


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _entries_by_frame(entries):
    result = {}
    for entry in entries:
        _require(isinstance(entry, (tuple, list)) and len(entry) == 6, 'invalid layer entry')
        frame, x, y, width, height, mask = entry
        _require(all(_integer(v) for v in entry[:5]) and frame >= 0 and width > 0 and height > 0,
                 'integer frame/corner and positive entry dimensions required')
        _require(isinstance(mask, np.ndarray) and mask.dtype == np.bool_
                 and mask.shape == (height, width) and mask.any(), 'nonempty bool entry mask required')
        _require(frame not in result, 'one entry per frame required')
        result[int(frame)] = entry
    return result


def load_baseline_tracks(root):
    """Read each saved state's visible alpha at its declared source-frame placement."""
    root = Path(root)
    manifest = json.loads((root / 'layers.json').read_text())
    width, height = manifest['size']
    count = manifest['frames']
    _require(all(_integer(v) and v > 0 for v in (width, height, count)), 'invalid source geometry')
    tracks, identifiers = [], set()
    for layer in manifest['layers']:
        number = layer['layer']
        _require(number not in identifiers, 'duplicate baseline layer ID')
        identifiers.add(number)
        drawings = []
        for path in state_paths(root, layer):
            rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            _require(rgba is not None and rgba.dtype in (np.uint8, np.uint16)
                     and rgba.ndim == 3 and rgba.shape[2] == 4, f'invalid state RGBA: {path}')
            drawings.append(rgba[..., 3] > 0)
        entries, states = {}, {}
        for placement in layer['placements']:
            frame, state, x, y = [placement[k] for k in ('frame', 'state', 'x', 'y')]
            _require(all(_integer(v) for v in (frame, state, x, y)) and 0 <= frame < count
                     and 0 <= state < len(drawings), 'invalid baseline placement')
            _require(frame not in states, 'duplicate baseline placement frame')
            states[frame] = state
            mask = drawings[state]
            left, top = max(0, x), max(0, y)
            right, bottom = min(width, x + mask.shape[1]), min(height, y + mask.shape[0])
            if right <= left or bottom <= top:
                continue
            visible = mask[top - y:bottom - y, left - x:right - x]
            if visible.any():
                entries[frame] = (frame, left, top, right - left, bottom - top, visible)
        tracks.append(BaselineTrack(number, entries, states))
    return tracks


def _intersection(first, second):
    _, ax, ay, aw, ah, a = first
    _, bx, by, bw, bh, b = second
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0
    return int(np.count_nonzero(a[top - ay:bottom - ay, left - ax:right - ax]
                               & b[top - by:bottom - by, left - bx:right - bx]))


def _match(entries, baseline_tracks):
    scores, by_id = [], {}
    for track in baseline_tracks:
        _require(_integer(track.layer) and track.layer > 0 and track.layer not in by_id,
                 'unique positive baseline layer IDs required')
        by_id[track.layer] = track
        baseline = _entries_by_frame(track.entries.values())
        _require(all(_integer(frame) and frame >= 0 and _integer(state) and state >= 0
                     for frame, state in track.states.items()), 'invalid baseline state timeline')
        _require(set(baseline) <= set(track.states), 'baseline entries missing state labels')
        common = sorted(set(entries) & set(baseline))
        overlap = sum(_intersection(entries[frame], baseline[frame]) for frame in common)
        candidate_area = sum(int(entries[frame][5].sum()) for frame in common)
        baseline_area = sum(int(baseline[frame][5].sum()) for frame in common)
        scores.append(dict(layer=int(track.layer), shared_frames=len(common), overlap_pixels=overlap,
                           candidate_pixels=candidate_area, baseline_pixels=baseline_area,
                           candidate_coverage=overlap / max(candidate_area, 1),
                           baseline_coverage=overlap / max(baseline_area, 1)))
    ranked = sorted(scores, key=lambda row: (-row['overlap_pixels'], row['layer']))
    if not ranked or ranked[0]['overlap_pixels'] == 0:
        return None, 'unmatched', scores
    primary = ranked[0]
    # A small second character must not disappear into a much larger track's score.
    competitors = [row for row in ranked[1:] if row['overlap_pixels'] > 0
                   and (row['baseline_coverage'] >= .25 or row['candidate_coverage'] >= .25)]
    if competitors:
        return None, 'ambiguous', scores
    if primary['candidate_coverage'] < .5 or primary['baseline_coverage'] < .5:
        return None, 'unmatched', scores
    return by_id[primary['layer']], 'matched', scores


def constrain_holds(entries, candidate_runs, baseline_tracks):
    """Split candidate runs at independently matched baseline boundaries and gaps.

    ``entries`` are unpooled per-frame ``extract.Entry`` tuples. A baseline identity
    needs majority overlap in both directions and no substantial second identity.
    New visibility has no established drawing identity and remains one source frame
    per state. Ambiguous or unmatched tracks also use singleton states rather than
    carrying a potentially unrelated drawing across time.
    """
    at = _entries_by_frame(entries)
    flattened = []
    for run in candidate_runs:
        _require(isinstance(run, (tuple, list)) and len(run) > 0
                 and all(_integer(frame) for frame in run), 'nonempty integer runs required')
        flattened.extend(int(frame) for frame in run)
    _require(flattened == sorted(set(flattened)) and set(flattened) == set(at),
             'runs must partition entries in source-frame order')
    track, status, scores = _match(at, baseline_tracks)
    report = dict(status=status, baseline_layer=None if track is None else int(track.layer),
                  matches=scores, input_runs=len(candidate_runs), input_frames=len(at))
    if track is None:
        result = [[frame] for frame in flattened]
        report.update(output_runs=len(result), new_visibility_frames=[], singleton_fallback=True)
        return result, report

    segments, segment = {}, -1
    previous_frame, previous_state = None, None
    for frame, state in sorted(track.states.items()):
        if previous_frame is None or frame != previous_frame + 1 or state != previous_state:
            segment += 1
        segments[frame] = segment
        previous_frame, previous_state = frame, state
    result, unseen = [], []
    for run in candidate_runs:
        current, previous_token, previous_frame = [], None, None
        for frame in run:
            # No baseline placement is evidence of visibility, not a license to
            # join the drawings on either side of the newly recovered frame.
            token = ('known', segments[frame]) if frame in segments else ('new', frame)
            if current and (token != previous_token or frame != previous_frame + 1):
                result.append(current)
                current = []
            current.append(int(frame))
            if frame not in segments:
                unseen.append(int(frame))
            previous_token, previous_frame = token, frame
        if current:
            result.append(current)
    report.update(output_runs=len(result), new_visibility_frames=unseen, singleton_fallback=False)
    return result, report
