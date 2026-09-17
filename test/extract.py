"""Separate a shot into its layers by alternating between the two things that define each other.

The plate is what stays put; a layer is what does not. Neither can be found first, so this goes
back and forth: build the plate from everything not yet claimed, see what the plate fails to
explain, claim those pixels and everything that belongs with them, build the plate again.

What makes a layer come out whole rather than in pieces is the union: a figure only disagrees with
the plate where it has actually moved, so one frame shows a sliver of it. Over the shot, the
slivers add up to the whole figure, and that union is the layer's extent in every frame.

Written out: the plate, and for each layer one picture per state with where it sits in each frame.
Recomposing from those alone must reproduce the original frames.
"""
import json
import shutil
import sys
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray

from reconstruct import (SHOT, build_plate, camera_path, grow_to_regions, places_of, read_shot,
                         refine, tolerance_of, typical_error, view_of)

OUT = Path(__file__).parent.parent / 'test/out/layers'
PATCH = 400           # pixels: smaller patches are noise, not a layer
GAP = 2               # frames a layer may vanish for and still be the same layer
SEARCH = 10           # pixels: how far a state may have moved between frames
CHANGED = 2.0         # codes of 255: how far content may drift before it is a new state
KEEP = 6              # how many recent states a frame is compared against before a new one
ROUNDS = 3            # times to go back and forth between plate and layers
RUNAWAY = 0.35        # share of a frame beyond which 'a layer' is really a failed separation
EDGE = 40

Patch = tuple[int, int, int, int, NDArray[np.bool_]]
Entry = tuple[int, int, int, int, int, NDArray[np.bool_]]


def strangers_of(frames: NDArray[np.uint16], spots: NDArray[np.float64], plate: MatLike,
                 claimed: list[NDArray[np.bool_]] | None = None) -> list[NDArray[np.bool_]]:
    """Per frame, the pixels the plate cannot account for, plus whatever is already claimed."""
    height, width = frames.shape[1:3]
    found: list[NDArray[np.bool_]] = []
    for index in range(len(frames)):
        window = view_of(plate, spots[index][0], spots[index][1], height, width)
        difference = np.abs(window - frames[index].astype(np.float32)).max(axis=2) / 257
        rough = cast(NDArray[np.bool_], cv2.medianBlur((difference > tolerance_of(window)).astype(np.uint8) * 255, 5) > 0)
        if claimed is not None:
            rough |= claimed[index]
        whole: MatLike = grow_to_regions(frames[index], rough).astype(np.uint8)
        count, parts, stats, _ = cv2.connectedComponentsWithStats(whole, connectivity=8)
        keep = np.isin(parts, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= PATCH])
        found.append(keep)
    return found


def patches_of(mask: NDArray[np.bool_]) -> list[Patch]:
    """The separate things in one frame's leftover mask."""
    count, parts, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    found: list[Patch] = []
    for part in range(1, count):
        if stats[part, cv2.CC_STAT_AREA] < PATCH:
            continue
        x, y = int(stats[part, cv2.CC_STAT_LEFT]), int(stats[part, cv2.CC_STAT_TOP])
        w, h = int(stats[part, cv2.CC_STAT_WIDTH]), int(stats[part, cv2.CC_STAT_HEIGHT])
        found.append((x, y, w, h, cast(NDArray[np.bool_], parts[y:y + h, x:x + w] == part)))
    return found


def track(strangers: list[NDArray[np.bool_]], spots: NDArray[np.float64]) -> list[list[Entry]]:
    """Follow each patch from frame to frame. Patches that overlap on the plate are one layer."""
    tracks: list[list[Entry]] = []
    for index in range(len(strangers)):
        place = spots[index]
        for x, y, w, h, mask in patches_of(strangers[index]):
            px, py = x + place[0], y + place[1]
            for line in tracks:
                last = line[-1]
                if index - last[0] > GAP:
                    continue
                lx, ly = last[1] + spots[last[0]][0], last[2] + spots[last[0]][1]
                if px < lx + last[3] and lx < px + w and py < ly + last[4] and ly < py + h:
                    line.append((index, x, y, w, h, mask))
                    break
            else:
                tracks.append([(index, x, y, w, h, mask)])
    return sorted(tracks, key=len, reverse=True)


def merge(tracks: list[list[Entry]], spots: NDArray[np.float64]) -> list[list[Entry]]:
    """Join tracks that sit on top of each other on the plate.

    A figure breaks into several patches, one per part of it that moved, and each part starts its
    own track. Parts that share a place and a transform are one layer, so they are put back
    together before states are worked out.
    """
    boxes: list[tuple[float, float, float, float]] = []
    for line in tracks:
        corners = [(entry[1] + spots[entry[0]][0], entry[2] + spots[entry[0]][1]) for entry in line]
        left = min(c[0] for c in corners)
        top = min(c[1] for c in corners)
        right = max(c[0] + entry[3] for c, entry in zip(corners, line))
        bottom = max(c[1] + entry[4] for c, entry in zip(corners, line))
        boxes.append((left, top, right, bottom))
    owner = list(range(len(tracks)))

    def root(i: int) -> int:
        while owner[i] != i:
            owner[i] = owner[owner[i]]
            i = owner[i]
        return i

    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            a: tuple[float, float, float, float] = boxes[i]
            b: tuple[float, float, float, float] = boxes[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                owner[root(i)] = root(j)
    joined: dict[int, list[Entry]] = {}
    for index, line in enumerate(tracks):
        joined.setdefault(root(index), []).extend(line)
    return sorted((sorted(line, key=lambda e: e[0]) for line in joined.values()), key=len, reverse=True)


def extents(tracks: list[list[Entry]], spots: NDArray[np.float64],
            shape: tuple[int, int]) -> list[NDArray[np.bool_]]:
    """Everything each layer has ever shown, put back into every frame it appears in.

    One frame shows only the part of a figure that moved; the union over the shot is the figure.
    """
    height, width = shape
    claimed = [np.zeros(shape, bool) for _ in range(len(spots))]
    for line in tracks:
        corners = [(entry[1] + spots[entry[0]][0], entry[2] + spots[entry[0]][1]) for entry in line]
        left = int(np.floor(min(c[0] for c in corners)))
        top = int(np.floor(min(c[1] for c in corners)))
        right = int(np.ceil(max(c[0] + entry[3] for c, entry in zip(corners, line))))
        bottom = int(np.ceil(max(c[1] + entry[4] for c, entry in zip(corners, line))))
        union = np.zeros((bottom - top, right - left), bool)
        for (cx, cy), entry in zip(corners, line):
            x0, y0 = int(round(cx)) - left, int(round(cy)) - top
            union[y0:y0 + entry[4], x0:x0 + entry[3]] |= entry[5]
        for index in {entry[0] for entry in line}:
            x0 = int(round(left - spots[index][0]))
            y0 = int(round(top - spots[index][1]))
            sx, sy = max(0, x0), max(0, y0)
            ex, ey = min(width, x0 + union.shape[1]), min(height, y0 + union.shape[0])
            if ex <= sx or ey <= sy:
                continue
            claimed[index][sy:ey, sx:ex] |= union[sy - y0:ey - y0, sx - x0:ex - x0]
    return claimed


def entries_from(frames: NDArray[np.uint16], tracks: list[list[Entry]], spots: NDArray[np.float64],
                 shape: tuple[int, int]) -> list[list[Entry]]:
    """Re-cut every layer with its full extent, so a state holds the whole figure, not the sliver
    of it that happened to move in that frame."""
    height, width = shape
    rebuilt: list[list[Entry]] = []
    for line in tracks:
        corners = [(entry[1] + spots[entry[0]][0], entry[2] + spots[entry[0]][1]) for entry in line]
        left = int(np.floor(min(c[0] for c in corners)))
        top = int(np.floor(min(c[1] for c in corners)))
        right = int(np.ceil(max(c[0] + entry[3] for c, entry in zip(corners, line))))
        bottom = int(np.ceil(max(c[1] + entry[4] for c, entry in zip(corners, line))))
        union = np.zeros((bottom - top, right - left), bool)
        for (cx, cy), entry in zip(corners, line):
            x0, y0 = int(round(cx)) - left, int(round(cy)) - top
            union[y0:y0 + entry[4], x0:x0 + entry[3]] |= entry[5]
        fresh: list[Entry] = []
        for index in sorted({entry[0] for entry in line}):
            x0 = int(round(left - spots[index][0]))
            y0 = int(round(top - spots[index][1]))
            sx, sy = max(0, x0), max(0, y0)
            ex, ey = min(width, x0 + union.shape[1]), min(height, y0 + union.shape[0])
            if ex <= sx or ey <= sy:
                continue
            piece = union[sy - y0:ey - y0, sx - x0:ex - x0]
            if not piece.any():
                continue
            rows = np.flatnonzero(piece.any(axis=1))
            columns = np.flatnonzero(piece.any(axis=0))
            y1, y2 = int(rows[0]), int(rows[-1]) + 1
            x1, x2 = int(columns[0]), int(columns[-1]) + 1
            fresh.append((index, sx + x1, sy + y1, x2 - x1, y2 - y1,
                          cast(NDArray[np.bool_], piece[y1:y2, x1:x2])))
        if fresh:
            rebuilt.append(fresh)
    return rebuilt


def fit(frame: MatLike, state: MatLike, alpha: NDArray[np.bool_], x: int, y: int) -> tuple[int, int, float]:
    """Put a state back into a frame: where it sits, and how well it still matches there."""
    h, w = state.shape[:2]
    top, left = max(0, y - SEARCH), max(0, x - SEARCH)
    bottom, right = min(frame.shape[0], y + h + SEARCH), min(frame.shape[1], x + w + SEARCH)
    window = frame[top:bottom, left:right].astype(np.float32)
    if window.shape[0] < h or window.shape[1] < w or not alpha.any():
        return x, y, float('inf')
    mask = np.repeat(alpha[..., None].astype(np.float32), 3, axis=2)
    error = cv2.matchTemplate(window, state.astype(np.float32), cv2.TM_SQDIFF, mask=mask)
    error = np.where(np.isfinite(error), error, np.inf)
    _, _, at, _ = cv2.minMaxLoc(error)
    px, py = left + at[0], top + at[1]
    if px < 0 or py < 0 or px + w > frame.shape[1] or py + h > frame.shape[0]:
        return px, py, float('inf')
    piece = frame[py:py + h, px:px + w].astype(np.float32)
    return px, py, float(np.abs(piece - state.astype(np.float32))[alpha].mean() / 257)


def states_of(frames: NDArray[np.uint16], line: list[Entry]
              ) -> tuple[list[list[MatLike]], list[dict[str, float | int]]]:
    """Split one layer into the drawings it holds, and place each frame against them."""
    states: list[list[MatLike]] = []
    placements: list[dict[str, float | int]] = []
    for index, x, y, w, h, mask in line:
        frame = frames[index]
        best: tuple[float, int, int, int] | None = None
        for number in range(max(0, len(states) - KEEP), len(states)):
            px, py, residual = fit(frame, states[number][0], states[number][1].astype(bool), x, y)
            if best is None or residual < best[0]:
                best = (residual, number, px, py)
        if best is not None and best[0] <= CHANGED:
            residual, number, px, py = best
            placements.append({'frame': index, 'state': number, 'x': px, 'y': py, 'error': round(residual, 3)})
            continue
        states.append([frame[y:y + h, x:x + w].copy(), mask.copy().astype(np.uint8)])
        placements.append({'frame': index, 'state': len(states) - 1, 'x': x, 'y': y, 'error': 0.0})
    return states, placements


def compose(plate: MatLike, spot: tuple[float, float], height: int, width: int,
            pieces: list[tuple[MatLike, NDArray[np.bool_], int, int]]) -> MatLike:
    """Rebuild one frame: the plate as seen from here, with every layer's state laid on top."""
    picture = view_of(plate, spot[0], spot[1], height, width)
    for state, alpha, x, y in pieces:
        h, w = state.shape[:2]
        if x < 0 or y < 0 or x + w > width or y + h > height:
            continue
        target = picture[y:y + h, x:x + w]
        picture[y:y + h, x:x + w] = np.where(alpha[..., None], state.astype(np.float32), target)
    return picture


def main() -> None:
    shot = Path(sys.argv[1]) if len(sys.argv) > 1 else SHOT
    _, frames = read_shot(shot)
    height, width = frames.shape[1:3]
    print(f'{shot.name}: {len(frames)} frames of {width} x {height}')

    spots = places_of(camera_path(frames))
    plate, _ = build_plate(frames, spots)
    for _ in range(2):
        spots = refine(frames, spots, plate)
        plate, _ = build_plate(frames, spots)
    print(f'  plate {plate.shape[1]} x {plate.shape[0]}, typical pixel '
          f'{np.median(typical_error(frames, spots, plate)):.2f} codes off its frames')

    claimed: list[NDArray[np.bool_]] | None = None
    tracks: list[list[Entry]] = []
    for round_number in range(ROUNDS):
        strangers = strangers_of(frames, spots, plate, claimed)
        fresh_tracks = merge(track(strangers, spots), spots)
        fresh_claimed = extents(fresh_tracks, spots, (height, width))
        share = float(np.mean([float(np.count_nonzero(m)) / m.size for m in fresh_claimed]))
        print(f'    round {round_number + 1}: {len(fresh_tracks)} layers, claiming {share:.2%} of each frame')
        if share > RUNAWAY:
            # Layers covering most of the frame means the plate never explained this shot, so the
            # split is running away rather than converging. Every frame would come back as its own
            # state, which recomposes perfectly and separates nothing.
            print(f'  the layers are swallowing the frame, so this shot does not separate against one plate')
            if claimed is None:
                raise SystemExit('  nothing usable to write')
            break
        tracks, claimed = fresh_tracks, fresh_claimed
        plate, _ = build_plate(frames, spots, masks=claimed)

    out = OUT.parent / f'layers-{shot.name}'
    if out.exists():
        shutil.rmtree(out)          # stale layers from an earlier run would be read back as real
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / 'layer-0-plate.png'), (plate / 257).astype(np.uint8))

    everything: list[dict[str, object]] = []
    per_frame: dict[int, list[tuple[MatLike, NDArray[np.bool_], int, int]]] = {}
    for number, line in enumerate(entries_from(frames, tracks, spots, (height, width))):
        states, placements = states_of(frames, line)
        folder = out / f'layer-{number + 1}'
        folder.mkdir(parents=True, exist_ok=True)
        for state_number, (state, alpha) in enumerate(states):
            cv2.imwrite(str(folder / f'state-{state_number:03d}.png'),
                        np.dstack([(state / 257).astype(np.uint8), (alpha.astype(bool) * 255).astype(np.uint8)]))
        for placement in placements:
            state, alpha = states[int(placement['state'])]
            per_frame.setdefault(int(placement['frame']), []).append(
                (state, alpha.astype(bool), int(placement['x']), int(placement['y'])))
        everything.append({'layer': number + 1, 'states': len(states), 'placements': placements})
        if number < 8:
            print(f'    layer {number + 1}: {len(states):3} states over {len(placements):3} frames '
                  f'({line[0][0]}-{line[-1][0]})')
    scene = {'shot': shot.name, 'frames': len(frames), 'size': [width, height],
             'plate': {'file': 'layer-0-plate.png',
                       'at': [[round(float(x), 2), round(float(y), 2)] for x, y in spots]},
             'layers': everything}
    (out / 'layers.json').write_text(json.dumps(scene, indent=1))

    print('  recomposing every frame from the layers alone')
    assert claimed is not None
    scores: list[float] = []
    covered: list[float] = []
    hit: list[float] = []
    missed: list[float] = []
    visible: list[float] = []
    for index in range(len(frames)):
        pieces = per_frame.get(index, [])
        picture = compose(plate, (spots[index][0], spots[index][1]), height, width, pieces)
        difference = np.abs(picture - frames[index].astype(np.float32)).max(axis=2) / 257
        scores.append(float(np.median(difference[EDGE:-EDGE, EDGE:-EDGE])))
        visible.append(float((difference[EDGE:-EDGE, EDGE:-EDGE] > 30).mean()))
        painted = np.zeros((height, width), bool)
        for state, alpha, x, y in pieces:
            h, w = state.shape[:2]
            if 0 <= x and 0 <= y and x + w <= width and y + h <= height:
                painted[y:y + h, x:x + w] |= alpha
        outside = claimed[index]
        if outside.any():
            covered.append(float((outside & painted).sum() / outside.sum()))
            if (outside & painted).any():
                hit.append(float(difference[outside & painted].mean()))
            if (outside & ~painted).any():
                missed.append(float(difference[outside & ~painted].mean()))
        if index in (0, len(frames) // 2, len(frames) - 1):
            cv2.imwrite(str(out / f'recomposed-{index:05d}.png'), (picture / 257).astype(np.uint8))
    print(f'  recomposed against the originals: typical pixel {np.median(scores):.2f} codes, worst {max(scores):.2f}')
    print(f'  pixels off by more than 30 codes: {np.mean(visible):.3%} of the frame')
    print(f'  layers cover {np.mean(covered):.1%} of what is not the plate; '
          f'painted {np.mean(hit):.2f} codes off' + (f', unpainted {np.mean(missed):.2f}' if missed else ''))


if __name__ == '__main__':
    main()
