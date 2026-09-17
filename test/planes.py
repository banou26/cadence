"""Separate a shot that holds more than one transform: a plate for each, not just the dominant one.

test/extract.py assumes the whole shot is one panned artwork plus things that sit on it. That holds
for one shot in six here; the rest refuse, because a second plane moves at its own rate and there is
no single plate that can explain them.

This finds the transforms first. Blocks that agree on a motion are one plane; each plane keeps its
own path through the shot and its own plate, built only from the pixels assigned to it. Pixels are
assigned to whichever plane explains them, one flat region at a time.

The test is the same as everywhere else: rebuild each original frame from the planes and compare.

Measured on cart-parallax, which one plate refuses: two planes rebuild it to 2.31 codes for the
typical pixel, against 2.16 for a single plate, so this does NOT yet earn its place. The plane map
shows why: that shot is a character close-up with animation across the frame, not a background and
a foreground moving at two rates, so there is no second plane to find. It is kept because the
machinery is right for a shot that does hold two planes; it has not found one yet.
"""
import sys
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray

from reconstruct import (build_plate, camera_path, fine_peak, flat_regions, read_shot, smooth,
                         tolerance_of, view_of)

OUT = Path(__file__).parent.parent / 'test/out/planes'
BLOCK = 120
SPAN = 40             # pixels: how far a block may sit from the dominant motion
TEXTURE = 4.0         # codes of 255: a block flatter than this has no motion to measure
TOLERANCE = 0.8       # pixels: how close two blocks must agree to be the same plane
LEAST = 8             # blocks: fewer than this is not a plane
SUPPORT = 9
ROUNDS = 3
EDGE = 40

Move = tuple[float, float]


def block_motions(a: MatLike, b: MatLike, seed: Move) -> list[tuple[int, int, float, float]]:
    """Every textured block, matched around the motion the whole frame is already known to have."""
    cx, cy = int(round(seed[0])), int(round(seed[1]))
    # The padding has to cover the seed itself, not just the search around it: a fast pan moves
    # further in one frame than the whole search window is wide.
    margin = SPAN + max(abs(cx), abs(cy)) + 8
    padded = cv2.copyMakeBorder(a, margin, margin, margin, margin, cv2.BORDER_REPLICATE)
    found: list[tuple[int, int, float, float]] = []
    for y in range(0, a.shape[0] - BLOCK + 1, BLOCK):
        for x in range(0, a.shape[1] - BLOCK + 1, BLOCK):
            tile = b[y:y + BLOCK, x:x + BLOCK]
            if tile.std() / 257 < TEXTURE:
                continue
            window = padded[y + margin - cy - SPAN:y + margin - cy + BLOCK + SPAN,
                            x + margin - cx - SPAN:x + margin - cx + BLOCK + SPAN]
            error = cv2.matchTemplate(window, tile, cv2.TM_SQDIFF)
            dx, dy = fine_peak(error, SPAN)
            found.append((x, y, cx + dx, cy + dy))
    return found


def planes_in(found: list[tuple[int, int, float, float]]) -> list[Move]:
    """The motions enough blocks agree on: one per plane, the most populated first."""
    groups: list[list[Move]] = []
    for _, _, dx, dy in found:
        for group in groups:
            centre = np.mean(group, axis=0)
            if abs(dx - centre[0]) <= TOLERANCE and abs(dy - centre[1]) <= TOLERANCE:
                group.append((dx, dy))
                break
        else:
            groups.append([(dx, dy)])
    solid = sorted((g for g in groups if len(g) >= LEAST), key=len, reverse=True)
    return [cast(Move, tuple(float(v) for v in np.mean(g, axis=0))) for g in solid]


def masked_motion(a: MatLike, b: MatLike, mask: NDArray[np.bool_], seed: Move,
                  span: int = 48) -> Move | None:
    """How far one region moved, measured on that region alone.

    Block clustering finds the second plane only when it happens to fill whole blocks; measuring
    the region the first plate cannot explain uses every pixel of it instead.
    """
    if np.count_nonzero(mask) < 4000:
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(columns[0]), int(columns[-1]) + 1
    template = b[y0:y1, x0:x1].astype(np.float32)
    weight = mask[y0:y1, x0:x1].astype(np.float32)
    cx, cy = int(round(seed[0])), int(round(seed[1]))
    margin = span + max(abs(cx), abs(cy)) + 8
    padded = cv2.copyMakeBorder(a.astype(np.float32), margin, margin, margin, margin, cv2.BORDER_REPLICATE)
    window = padded[y0 + margin - cy - span:y1 + margin - cy + span,
                    x0 + margin - cx - span:x1 + margin - cx + span]
    if window.shape[0] <= template.shape[0] or window.shape[1] <= template.shape[1]:
        return None
    error = cv2.matchTemplate(window, template, cv2.TM_SQDIFF, mask=weight)
    error = np.where(np.isfinite(error), error, np.inf)
    dx, dy = fine_peak(error, span)
    return cx + dx, cy + dy


def places_of(path: NDArray[np.float64]) -> NDArray[np.float64]:
    spots = -path
    return spots - spots.min(axis=0)


def assign(frames: NDArray[np.uint16], places: list[NDArray[np.float64]],
           plates: list[MatLike]) -> list[NDArray[np.int32]]:
    """Per frame, which plane explains each pixel, decided one flat region at a time."""
    height, width = frames.shape[1:3]
    labels: list[NDArray[np.int32]] = []
    for index in range(len(frames)):
        frame = frames[index].astype(np.float32)
        costs: list[NDArray[np.float32]] = []
        for plate, spots in zip(plates, places):
            window = view_of(plate, spots[index][0], spots[index][1], height, width)
            difference = np.abs(window - frame).max(axis=2) / 257
            costs.append(cast(NDArray[np.float32],
                              cv2.boxFilter(np.maximum(difference - tolerance_of(window), 0.0), -1,
                                            (SUPPORT, SUPPORT))))
        count, regions, lines = flat_regions(frames[index])
        flat = regions.ravel()
        sizes = np.bincount(flat, minlength=count)
        totals = np.stack([np.bincount(flat, weights=cost.ravel(), minlength=count) for cost in costs])
        choice = np.argmin(totals / np.maximum(sizes, 1), axis=0)
        here = choice[regions].astype(np.int32)
        here[lines] = cv2.medianBlur(here.astype(np.uint8), 5)[lines]
        labels.append(here)
    return labels


def second_path(frames: NDArray[np.uint16], spots: NDArray[np.float64], plate: MatLike,
                labels: list[NDArray[np.int32]] | None) -> NDArray[np.float64]:
    """The path of whatever the first plate cannot explain, measured on that region alone."""
    height, width = frames.shape[1:3]
    masks: list[NDArray[np.bool_]] = []
    for index in range(len(frames)):
        if labels is not None:
            masks.append(cast(NDArray[np.bool_], labels[index] == 1))
            continue
        window = view_of(plate, spots[index][0], spots[index][1], height, width)
        difference = np.abs(window - frames[index].astype(np.float32)).max(axis=2) / 257
        rough = cast(NDArray[np.bool_],
                     cv2.medianBlur((difference > tolerance_of(window)).astype(np.uint8) * 255, 5) > 0)
        masks.append(rough)
    steps = [(0.0, 0.0)]
    carried = (0.0, 0.0)
    for index in range(1, len(frames)):
        both = masks[index] & masks[index - 1]
        seed = (spots[index - 1][0] - spots[index][0], spots[index - 1][1] - spots[index][1])
        found = masked_motion(smooth(frames[index - 1]), smooth(frames[index]), both, seed)
        carried = found if found is not None else carried
        steps.append((steps[-1][0] + carried[0], steps[-1][1] + carried[1]))
    return np.array(steps)


def main() -> None:
    shot = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('work/shots/cart-parallax')
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    _, frames = read_shot(shot)
    height, width = frames.shape[1:3]
    print(f'{shot.name}: {len(frames)} frames of {width} x {height}, looking for {count} planes')

    first = places_of(camera_path(frames))
    plates = [build_plate(frames, first)[0]]
    places = [first]
    labels: list[NDArray[np.int32]] | None = None
    for round_number in range(ROUNDS):
        path = second_path(frames, places[0], plates[0], labels)
        places = [places[0], places_of(path)]
        if round_number == 0:
            print(f'  plane 0 travels x {-(first[:, 0] - first[:, 0].max()).min():+.0f}; '
                  f'plane 1 travels x {path[:, 0].min():+.0f} to {path[:, 0].max():+.0f}, '
                  f'y {path[:, 1].min():+.0f} to {path[:, 1].max():+.0f}')
        if len(plates) < 2:
            plates.append(build_plate(frames, places[1])[0])
        labels = assign(frames, places, plates)
        plates = [build_plate(frames, places[slot], masks=[label != slot for label in labels])[0]
                  for slot in range(2)]
        shares = [float(np.mean([np.count_nonzero(label == slot) / label.size for label in labels]))
                  for slot in range(2)]
        print(f'    round {round_number + 1}: planes hold ' + ', '.join(f'{s:.1%}' for s in shares))

    assert labels is not None
    OUT.mkdir(parents=True, exist_ok=True)
    scores: list[float] = []
    for index in range(len(frames)):
        picture = np.zeros((height, width, 3), np.float32)
        for slot, (plate, spots) in enumerate(zip(plates, places)):
            window = view_of(plate, spots[index][0], spots[index][1], height, width)
            picture = np.where((labels[index] == slot)[..., None], window, picture)
        difference = np.abs(picture - frames[index].astype(np.float32)).max(axis=2) / 257
        scores.append(float(np.median(difference[EDGE:-EDGE, EDGE:-EDGE])))
        if index in (0, len(frames) // 2, len(frames) - 1):
            cv2.imwrite(str(OUT / f'{shot.name}-rebuilt-{index:05d}.png'), (picture / 257).astype(np.uint8))
            tint = np.zeros((height, width, 3), np.uint8)
            for slot, colour in enumerate([(90, 90, 250), (90, 230, 90), (250, 200, 90)][:count]):
                tint[labels[index] == slot] = colour
            cv2.imwrite(str(OUT / f'{shot.name}-planes-{index:05d}.png'),
                        cv2.addWeighted((frames[index] / 257).astype(np.uint8), 0.55, tint, 0.45, 0))
    for slot, plate in enumerate(plates):
        cv2.imwrite(str(OUT / f'{shot.name}-plane-{slot}.png'), (plate / 257).astype(np.uint8))
    print(f'  rebuilt from the planes alone: typical pixel {np.median(scores):.2f} codes, worst {max(scores):.2f}')


if __name__ == '__main__':
    main()
