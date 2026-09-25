"""Take a shot apart into a background plate and the drawings laid over it.

Four things about this material decide the shape of this file.

WHICH PART OF THE PLATE IS NOT BACKGROUND can be asked of the plate itself, with no feedback loop:
count, per plate pixel, how many of the frames that see it agree with its value, and the pixels a
large share of them disagree with are the figures and nothing else. That envelope is settled once
and never grows, which is what stops the runaway the first version of this file had. It unioned
each layer's masks over the whole shot, erased that union from every frame, and left the plate a
hole no frame could fill: 6,502 plate pixels never filled became 160,519 over three rounds, the
layers came to hold the wagon, the market stall, the ground and every position a character had
ever been in, and the recomposition score could not see any of it, because painting background
over identical background is free.

INSIDE the envelope the plate is not evidence by default. A figure that holds its spot for the whole
shot IS the plate's median there, so asking "does this pixel match the plate" answers yes for the
drawing and the split drops it. So the split asks each flat colour region of the frame, in order:
does it reach outside the envelope and match the plate out there, and only then does it match the
plate on ground the frames have contradicted.

A DRAWING IS HELD FOR SEVERAL FRAMES. Nothing changes between two frames of a held drawing, so its
silhouette can be measured on all of them at once and one state written for all of them. This is not
a union over time: it is one drawing measured more than once, which is why it can be done at all.

WHEN THE PLATE IS NOT A BACKGROUND, NONE OF THIS MEANS ANYTHING. If the frames disagree with the
plate over a quarter of it, a single translating plate cannot hold this shot and the run stops
rather than writing a layer that covers most of the frame.

WHAT IS STILL IN A LAYER THAT SHOULD NOT BE, and why no rule here removes it. Layer 1 carries the
covered wagon the group stands in front of, as a bridge across the gap between the left cluster and
the right pair. Four attacks were measured and all four dropped, because each cut a character's face
before it cleared the wagon: repairing the plate behind the figures, a steadiness test at flat region
granularity, the layer's own motion, and occlusion. One fact about this shot explains all four. The
group walks at the camera's own speed and never steps off the cart, so 77,711 plate pixels, 49% of
the envelope, are shown clear by NO frame at any setting, and the wagon's canvas is in that set: no
attempt moved more than 4% of it. Everything the frames can be asked about the wagon is also true of
the hooded figure, who stands in an archway and never steps aside either, so she reads as a fixture
by every statistic available. And the transform half of the rule has nothing to measure here: every
layer is static on the plate, 7.1, 3.5 and 14.3 pixels of travel against the camera's 1762, and the
wagon's own measured motion, 0.134 px, is below plain background's 0.142.

Measured on market-pan against the version this replaces, both scored by test/score.py against the
same reference: the layers paint 4.94% of a frame rather than 8.54%, the scenery they carry falls
from 2.373% of a frame to 0.098%, the old positions they carry from 1.018% to 0.340% against a
ceiling of 1.058%, the plate keeps 0 pixels no frame could fill rather than 154,040, and the whole
shot comes out as 75 drawings rather than 113 states of which 74 were used once. Four of the six
distinct shots in work/shots stop at the refusal above, between 72% and 83% contested.

    ./py test/extract.py <shot>
"""
import argparse
import json
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray

from plate_alpha import mark_missing
from layer_files import state_paths

from reconstruct import (OUT, SHOT, agreement, build_plate, camera_path, crop_to_seen, fill_holes,
                         flat_regions, patch_rim, places_of, read_shot, refine, take, tolerance_of,
                         typical_error, view_of)

WITNESSES = 20        # frames that must see a plate pixel before its agreement counts
CUT = 0.90            # share of those frames that must agree for the pixel to be background
BLOB = 2000           # pixels: a smaller contested blob is a seam, not a figure
CLOSE = (9, 3)        # closing that joins a figure's scattered evidence into one envelope
REFUSE = 0.25         # share of the plate contested beyond which one plate cannot hold this shot

SLACK = 1             # pixels a match may be found away, absorbing the fractional pan
PAD = 12              # margin around the contested crop, so a rolled compare has room

MIN_OUT = 300         # pixels of a region outside the contested area before it can speak for it
OUT_SHARE = 0.25
AGREES = 0.60         # share of that outside part matching the plate for the region to be scenery
INSIDE_AGREES = 0.80  # share matching the plate, for a region with nothing outside to go on

REVEALS = 10          # frames that must show a plate pixel clear before the plate relearns it
ROUNDS = 2            # splits, the second against a plate that has relearned what the first revealed
LASTS = 3             # frames a thing must appear in before it is a layer rather than a speck
PATCH = 400           # pixels: smaller pieces are noise, not a layer
HOLD = 50             # changed pixels below which two frames hold the same drawing
SEARCH = 10           # pixels a state may have moved between frames
MARGIN = 4            # grown around a layer's box for the compare, so the rolled search has room
COVER = 0.999         # share of that box the frame being compared to must see, or it cannot speak
SHOWS = 30            # codes of 255 a pixel must be out by before it counts as visibly wrong
WRONG = 1200          # pixels of the drawing a state may get visibly wrong and still stand in
FULLEST = 0.999       # share of the run's fullest silhouette a member must hold to be its state
TRIES = 5             # members of a run tried as its state
ASKED = 8             # members a candidate state is asked about

Entry = tuple[int, int, int, int, int, NDArray[np.bool_]]
Print = tuple[int, int, NDArray[np.bool_]]   # a layer's footprint: plate corner, and what it covers


def contested_of(seen: NDArray[np.int32], agree: NDArray[np.int32]) -> NDArray[np.bool_]:
    """The part of the plate that is not background, as the frames themselves report it."""
    share = np.where(seen > 0, agree / np.maximum(seen, 1), 1.0)
    raw = (seen >= WITNESSES) & (share < CUT)
    closed = cv2.morphologyEx(raw.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((CLOSE[0], CLOSE[0]), np.uint8), iterations=CLOSE[1])
    count, parts, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    big = np.isin(parts, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= BLOB])
    return fill_holes(big)


def boxes_of(mask: NDArray[np.bool_], pad: int, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return None
    y0 = max(0, int(rows[0]) - pad)
    y1 = min(shape[0], int(rows[-1]) + 1 + pad)
    x0 = max(0, int(columns[0]) - pad)
    x1 = min(shape[1], int(columns[-1]) + 1 + pad)
    return x0, y0, x1, y1


def gap_within(here: MatLike, there: MatLike, slack: int) -> MatLike:
    """Codes between two aligned pictures, letting a pixel match anything within `slack` pixels.

    The pan is not a whole number of pixels, so a steep edge lands between samples and differs in
    every pair. The nearest match in a small window removes that and leaves real change.
    """
    best = np.abs(here - there).max(axis=2)
    for dy in range(-slack, slack + 1):
        for dx in range(-slack, slack + 1):
            if dx == 0 and dy == 0:
                continue
            moved = np.roll(np.roll(there, dy, axis=0), dx, axis=1)
            np.minimum(best, np.abs(here - moved).max(axis=2), out=best)
    return best / 257


def changed_between(frames: NDArray[np.uint16], spots: NDArray[np.float64], target: int, other: int,
                    box: tuple[int, int, int, int], here: MatLike, allow_here: MatLike
                    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Where the same picture, seen from another frame and put back on this one, is not the same.

    Also where that other frame can see this box at all. The two have to travel together: a pixel
    the other frame never saw is reported as unchanged, and a caller that reads only the first half
    counts the camera's own travel as evidence that nothing moved.
    """
    x0, y0, x1, y1 = box
    dx, dy = spots[target] - spots[other]
    xs, ys = np.meshgrid(np.arange(x0, x1, dtype=np.float32) + np.float32(dx),
                         np.arange(y0, y1, dtype=np.float32) + np.float32(dy))
    there, whole = take(frames[other], xs, ys)
    allow = np.maximum(allow_here, tolerance_of(np.maximum(there, 0)))
    return (gap_within(here, there, SLACK) > allow) & whole, whole


def against(frames: NDArray[np.uint16], spots: NDArray[np.float64], index: int, other: int,
            box: tuple[int, int, int, int]) -> tuple[int, float]:
    """Changed pixels in one box between two frames, and the share of that box the other one sees.

    The box is a layer's own rectangle rather than the whole envelope, so a second figure moving
    elsewhere cannot end a this figure's hold. It is grown by MARGIN for the compare and cut back
    after, because the rolled search in `gap_within` wraps at the edges of whatever it is given.
    """
    height, width = frames.shape[1:3]
    x0, y0, x1, y1 = box
    gx0, gy0 = max(0, x0 - MARGIN), max(0, y0 - MARGIN)
    gx1, gy1 = min(width, x1 + MARGIN), min(height, y1 + MARGIN)
    here = frames[index][gy0:gy1, gx0:gx1].astype(np.float32)
    moved, whole = changed_between(frames, spots, index, other, (gx0, gy0, gx1, gy1), here,
                                   tolerance_of(here))
    inner = (slice(y0 - gy0, y1 - gy0), slice(x0 - gx0, x1 - gx0))
    return int(moved[inner].sum()), float(whole[inner].mean())


def nearest_verdict(regions: NDArray[np.int32], verdict: NDArray[np.bool_],
                    unknown: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Give every ink line pixel the verdict of the nearest region it separates."""
    _, found = cv2.distanceTransformWithLabels(unknown.astype(np.uint8), cv2.DIST_L2, 3,
                                               labelType=cv2.DIST_LABEL_PIXEL)
    labels = cast(NDArray[np.int32], found)
    lookup = np.zeros(int(labels.max()) + 1, bool)
    known = ~unknown
    lookup[labels[known]] = verdict[regions[known]]
    return lookup[labels]


def cleaned(mark: NDArray[np.bool_], here: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Close the split, fill what it encloses, drop specks, and keep it inside the contested area."""
    shut = cv2.morphologyEx(mark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    full = fill_holes(shut)
    count, parts, stats, _ = cv2.connectedComponentsWithStats(full.astype(np.uint8), connectivity=8)
    keep = np.isin(parts, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= PATCH])
    return keep & here


def split_frame(frame: MatLike, window: MatLike, here: NDArray[np.bool_], trusted: NDArray[np.bool_]
                ) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """The drawing in one frame: which flat colour regions of the contested area are not background.

    Matching the plate only means background where the plate can be believed. Inside the figures'
    envelope it can be believed exactly where the frames have shown it something else: a plate pixel
    a figure walks across disagrees in those frames, while a plate pixel no figure ever steps off
    agrees with all of them and holds the figure itself. Asking the second kind whether the frame
    matches it answers yes for the drawing, which is how a standing figure is lost.

    A region reaching well outside the envelope is answered out there instead, where the plate is
    background whatever happens inside.
    """
    difference = np.abs(window - frame.astype(np.float32)).max(axis=2) / 257
    matches = difference <= tolerance_of(window)
    explained = matches & trusted
    count, regions, lines = flat_regions(frame)
    flat = regions.ravel()
    sizes = np.bincount(flat, minlength=count).astype(np.float64)
    inside = np.bincount(flat, weights=here.ravel().astype(np.float64), minlength=count)
    agree_in = np.bincount(flat, weights=(explained & here).ravel().astype(np.float64), minlength=count)
    agree_out = np.bincount(flat, weights=(matches & ~here).ravel().astype(np.float64), minlength=count)
    outside = sizes - inside

    speaks = (outside >= MIN_OUT) & (outside >= OUT_SHARE * np.maximum(sizes, 1))
    continues = agree_out / np.maximum(outside, 1) >= AGREES
    settled = agree_in / np.maximum(inside, 1) >= INSIDE_AGREES
    scenery = np.where(speaks, continues, settled)

    drawing = ~scenery
    drawing[0] = False                        # component 0 is the ink line network, never a verdict
    mark = nearest_verdict(regions, drawing, lines) & here
    mark |= lines & here & ~matches           # an ink line the plate cannot explain is the drawing
    return cleaned(mark, here), matches, mark


def local_background_clear(frame: MatLike, window: MatLike,
                           here: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Recover local matching regions anchored in uncontested background.

    A connected low-gradient region can cross unrelated material. Its distant
    disagreement must not veto a matching subset with its own outside witnesses.
    An enclosed matching face has no such anchor and remains unclassified here.
    This supplies relearn observations only; it does not erase drawing masks.
    """
    matches = np.abs(window - frame.astype(np.float32)).max(axis=2) / 257 <= tolerance_of(window)
    _, _, lines = flat_regions(frame)
    count, regions = cv2.connectedComponents((matches & ~lines).astype(np.uint8), connectivity=4)
    sizes = np.bincount(regions.ravel(), minlength=count)
    outside = np.bincount(regions.ravel(), weights=(~here).ravel(), minlength=count)
    anchored = (outside >= MIN_OUT) & (outside >= OUT_SHARE * np.maximum(sizes, 1))
    anchored[0] = False
    clear = anchored[regions] & ~lines
    # Nonmatching flat pixels are negative seeds, so evidence cannot jump across a face.
    clear |= lines & matches & nearest_verdict(regions, anchored, lines)
    return clear & here


def split_shot(frames: NDArray[np.uint16], spots: NDArray[np.float64], plate: MatLike,
               contested: NDArray[np.bool_], trusted: NDArray[np.bool_],
               boxes: list[tuple[int, int, int, int] | None], recovered: NDArray[np.bool_]
               ) -> tuple[list[NDArray[np.bool_]], list[NDArray[np.bool_]], float]:
    """Every frame's drawing, and the share of the painted area that is provably background.

    That share does not read the reference. It is a marked pixel sitting on a plate pixel some frame
    has shown clear, matching that recovered background now: the owner's 'where the character was at
    some point', which is the one kind of leak a plate this shot can build is able to prove.
    """
    height, width = frames.shape[1:3]
    marks: list[NDArray[np.bool_]] = []
    seen_by: list[NDArray[np.bool_]] = []
    painted = drift = 0
    for index in range(len(frames)):
        if boxes[index] is None:
            marks.append(np.zeros((height, width), bool))
            seen_by.append(np.zeros((height, width), bool))
            continue
        at = (spots[index][0], spots[index][1])
        window = view_of(plate, at[0], at[1], height, width)
        here = view_of(contested.astype(np.float32) * 255.0, at[0], at[1], height, width) > 127
        near = view_of(trusted.astype(np.float32) * 255.0, at[0], at[1], height, width) > 127
        mark, matches, raw = split_frame(frames[index], window, here, near)
        marks.append(mark)
        seen_by.append(raw)
        back = view_of(recovered.astype(np.float32) * 255.0, at[0], at[1], height, width) > 127
        painted += int(mark.sum())
        drift += int((mark & back & matches).sum())
    return marks, seen_by, drift / max(painted, 1)


def patches_of(mask: NDArray[np.bool_]) -> list[tuple[int, int, int, int, NDArray[np.bool_]]]:
    count, parts, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    found: list[tuple[int, int, int, int, NDArray[np.bool_]]] = []
    for part in range(1, count):
        if stats[part, cv2.CC_STAT_AREA] < PATCH:
            continue
        x, y = int(stats[part, cv2.CC_STAT_LEFT]), int(stats[part, cv2.CC_STAT_TOP])
        w, h = int(stats[part, cv2.CC_STAT_WIDTH]), int(stats[part, cv2.CC_STAT_HEIGHT])
        found.append((x, y, w, h, cast(NDArray[np.bool_], parts[y:y + h, x:x + w] == part)))
    return found


def covers(shape: Print, x: int, y: int, mask: NDArray[np.bool_]) -> bool:
    """Whether a piece laid on the plate lands on a pixel this layer has already covered."""
    left, top, drawn = shape
    x0, y0 = max(left, x), max(top, y)
    x1 = min(left + drawn.shape[1], x + mask.shape[1])
    y1 = min(top + drawn.shape[0], y + mask.shape[0])
    if x1 <= x0 or y1 <= y0:
        return False
    return bool((drawn[y0 - top:y1 - top, x0 - left:x1 - left]
                 & mask[y0 - y:y1 - y, x0 - x:x1 - x]).any())


def absorb(shape: Print, x: int, y: int, mask: NDArray[np.bool_]) -> Print:
    """This layer's footprint with one more piece drawn into it, on a canvas grown to hold it."""
    left, top, drawn = shape
    nl, nt = min(left, x), min(top, y)
    nr, nb = max(left + drawn.shape[1], x + mask.shape[1]), max(top + drawn.shape[0], y + mask.shape[0])
    grown = drawn
    if (nl, nt, nr, nb) != (left, top, left + drawn.shape[1], top + drawn.shape[0]):
        grown = np.zeros((nb - nt, nr - nl), bool)
        grown[top - nt:top - nt + drawn.shape[0], left - nl:left - nl + drawn.shape[1]] = drawn
    grown[y - nt:y - nt + mask.shape[0], x - nl:x - nl + mask.shape[1]] |= mask
    return nl, nt, grown


def layers_of(marks: list[NDArray[np.bool_]], spots: NDArray[np.float64]) -> list[list[Entry]]:
    """Group the per frame pieces into layers: pieces that share a place on the plate are one thing.

    Pieces are compared where they sit on the plate rather than in the frame, so a pan does not
    break a standing figure into a new layer every frame.

    Sharing a place means covering a pixel the layer has actually covered, not landing in the box
    around its whole travel. A box over a pan is far larger than anything in it, so two figures that
    never touch, one entering left as the other leaves right, fall inside each other's box and become
    one layer. That is the join that put 64 tracks into 2 layers in the shipped extract.py.
    """
    lines: list[list[Entry]] = []
    shapes: list[Print] = []
    for index in range(len(marks)):
        at = (int(round(spots[index][0])), int(round(spots[index][1])))
        for x, y, w, h, mask in patches_of(marks[index]):
            px, py = x + at[0], y + at[1]
            for number, (line, shape) in enumerate(zip(lines, shapes)):
                if covers(shape, px, py, mask):
                    line.append((index, x, y, w, h, mask))
                    shapes[number] = absorb(shape, px, py, mask)
                    break
            else:
                lines.append([(index, x, y, w, h, mask)])
                shapes.append((px, py, mask.copy()))
    return sorted(lines, key=lambda line: len({e[0] for e in line}), reverse=True)


def per_frame(line: list[Entry], shape: tuple[int, int]) -> list[Entry]:
    """One entry per frame: everything this layer holds in that frame, in one box."""
    held: dict[int, NDArray[np.bool_]] = {}
    for index, x, y, w, h, mask in line:
        full = held.setdefault(index, np.zeros(shape, bool))
        full[y:y + h, x:x + w] |= mask
    fresh: list[Entry] = []
    for index in sorted(held):
        full = held[index]
        rows, columns = np.flatnonzero(full.any(axis=1)), np.flatnonzero(full.any(axis=0))
        y1, y2 = int(rows[0]), int(rows[-1]) + 1
        x1, x2 = int(columns[0]), int(columns[-1]) + 1
        fresh.append((index, x1, y1, x2 - x1, y2 - y1, full[y1:y2, x1:x2]))
    return fresh


def layer_box(entry: Entry, box: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
    """This layer's own rectangle in this frame, cut to the part of it inside the envelope."""
    _, x, y, w, h = entry[:5]
    if box is None:
        return None
    bx0, by0, bx1, by1 = box
    sx, sy = max(x, bx0), max(y, by0)
    ex, ey = min(x + w, bx1), min(y + h, by1)
    return (sx, sy, ex, ey) if ex > sx and ey > sy else None


def still_held(frames: NDArray[np.uint16], spots: NDArray[np.float64], index: int, other: int,
               box: tuple[int, int, int, int]) -> bool:
    """Does this frame still hold the drawing another frame holds, and can that frame tell?

    The guard is the whole of it. `changed_between` reports a pixel the other frame never saw as
    unchanged, so a comparison across a pan quietly turns the camera's own travel into agreement:
    anchoring the hold test to a run's first frame without this merged frames 22 to 64 of
    market-pan's layer 1 into a single drawing, 40.66 codes off its state. Where the other frame
    cannot see the box, it has no verdict to give and the run ends instead.
    """
    changed, covered = against(frames, spots, index, other, box)
    return covered >= COVER and changed < HOLD


def in_order(entries: list[Entry], boxes: list[tuple[int, int, int, int] | None],
             frames: NDArray[np.uint16], spots: NDArray[np.float64]) -> list[list[int]]:
    """A first cut at the runs, walking the layer forward and measuring against the run's own start.

    Against the frame before it instead, a change too small to trip the cut on any one pair adds up
    without any bound over a long run.
    """
    runs: list[list[int]] = []
    order = [entry[0] for entry in entries]
    anchor = 0
    for position, entry in enumerate(entries):
        index = entry[0]
        here = layer_box(entry, boxes[index])
        held = (position > 0 and order[position - 1] == index - 1 and here is not None
                and still_held(frames, spots, index, anchor, here))
        if held:
            runs[-1].append(index)
        else:
            runs.append([index])
            anchor = index
    return runs


def gets_wrong(frames: NDArray[np.uint16], state: MatLike, alpha: NDArray[np.bool_],
               entry: Entry) -> int | None:
    """How much of a frame's drawing one state gets visibly wrong, placed as well as it can be.

    None where it cannot be placed in this frame whole, which is not a large number of wrong pixels
    but an absence of an answer: a small layer has fewer pixels than the budget in the first place,
    so an unplaceable state would otherwise read as a clean fit.

    This is the only measure that sees what the shot pays for a run. `changed_between` cannot: its
    allowance grows with local steepness, which is everywhere on a figure made of ink lines, and its
    rolled search matches a line to its own neighbour, so a drawing displaced by a pixel reads as
    identical. Measured on market-pan frames 110 to 116, where the camera has stopped so no phase
    can be blamed: zero changed pixels against frame 107, and 1582 to 1626 pixels of the state more
    than 30 codes wrong.
    """
    index, x, y = entry[0], entry[1], entry[2]
    height, width = frames.shape[1:3]
    h, w = state.shape[:2]
    px, py, _ = fit(frames[index], state, alpha, x, y)
    if px < 0 or py < 0 or px + w > width or py + h > height:
        return None
    piece = frames[index][py:py + h, px:px + w].astype(np.float32)
    gap = np.abs(piece - state.astype(np.float32)).max(axis=2) / 257
    return int((gap > SHOWS)[alpha].sum())


def fits(wrong: int | None) -> bool:
    """Whether a state may stand in for a frame: placeable at all, and wrong in few enough pixels."""
    return wrong is not None and wrong <= WRONG


def home_of(run: list[int], at: dict[int, Entry], frames: NDArray[np.uint16]) -> int:
    """The member of a run to cut its one state from.

    It has to show the whole drawing, so only the members holding the fullest silhouette are
    candidates: a run that starts with a figure entering pools a shape no early frame holds, and a
    state cut from one of those is a sliver stretched over the whole run.

    Which of those candidates is then measured rather than assumed. The largest member can be the
    one the rest of the run has already moved on from, and then every other member pays for it.
    Measured on market-pan over every run of three or more: cutting from the largest member leaves
    10766 pixels of the shot visibly wrong, cutting from the best member 5713, for the same states.
    """
    areas = {index: int(at[index][5].sum()) for index in run}
    top = max(areas.values())
    full = [index for index in run if areas[index] >= FULLEST * top]
    if len(run) < 3 or len(full) < 2:
        return max(run, key=lambda index: areas[index])
    ask = [run[int(k)] for k in np.linspace(0, len(run) - 1, min(len(run), ASKED)).round()]
    try_out = [full[int(k)] for k in np.linspace(0, len(full) - 1, min(len(full), TRIES)).round()]
    scores: dict[int, int] = {}
    for home in dict.fromkeys(try_out):
        _, hx, hy, hw, hh, mask = at[home]
        state = frames[home][hy:hy + hh, hx:hx + hw]
        charge = [gets_wrong(frames, state, mask, at[index]) for index in ask if index != home]
        scores[home] = sum(int(mask.sum()) if wrong is None else wrong for wrong in charge)
    return min(scores, key=lambda index: (scores[index], index))


def against_its_state(run: list[int], entries: list[Entry], spots: NDArray[np.float64],
                      frames: NDArray[np.uint16]) -> list[list[int]]:
    """Cut a run back to the frames the one picture standing in for them actually fits.

    Which picture that is cannot be known until the run is, so it is asked afterwards, exactly as
    `states_of` will ask it: pool the run, cut the state from the member `home_of` picks, and place
    it in every member. The run is grown out from that member in both
    directions for as long as the state still fits, and whatever falls off either end is put
    through the same question, so a run that held three drawings comes back as three.
    """
    shape = cast(tuple[int, int], frames.shape[1:3])
    at = {entry[0]: entry for entry in union_over_hold(entries, [run], spots, shape)}
    home = home_of(run, at, frames)
    _, hx, hy, hw, hh, mask = at[home]
    state = frames[home][hy:hy + hh, hx:hx + hw]
    seat = run.index(home)
    low, high = seat, seat
    while low > 0 and fits(gets_wrong(frames, state, mask, at[run[low - 1]])):
        low -= 1
    while high + 1 < len(run) and fits(gets_wrong(frames, state, mask, at[run[high + 1]])):
        high += 1
    parts = [] if low == 0 else against_its_state(run[:low], entries, spots, frames)
    parts.append(run[low:high + 1])
    if high + 1 < len(run):
        parts.extend(against_its_state(run[high + 1:], entries, spots, frames))
    return parts


def holds_of(entries: list[Entry], boxes: list[tuple[int, int, int, int] | None],
             frames: NDArray[np.uint16], spots: NDArray[np.float64]) -> list[list[int]]:
    """Runs of frames holding the same drawing, measured against the drawing, not the frame before.

    Against the frame before it, a change too small to trip the cut on any one pair adds up without
    any bound over a long run, and the run keeps growing while the drawing walks away from the state
    standing in for it. Measured on market-pan: the hooded figure's frames 88 and 91 show zero
    changed pixels against their predecessor, still zero with SLACK dropped to 0, and 7290 and 7216
    against frame 80 where their run began, where recomposition is 27 and 33 codes off.
    """
    fresh: list[list[int]] = []
    for run in in_order(entries, boxes, frames, spots):
        fresh.extend([run] if len(run) == 1 else against_its_state(run, entries, spots, frames))
    return fresh


def union_over_hold(entries: list[Entry], runs: list[list[int]], spots: NDArray[np.float64],
                    shape: tuple[int, int]) -> list[Entry]:
    """Let every frame of a held drawing contribute to that drawing's shape.

    The drawing is the same picture in all of them, so this is one silhouette measured several times
    rather than a union of different moments: nothing a figure did elsewhere can enter. The pooling
    happens on the plate, on a canvas big enough for the whole run: done in one frame's own
    rectangle it clips everything the camera has panned past, which shreds a figure near the edge
    of the frame down to a strip.
    """
    at = {entry[0]: entry for entry in entries}
    height, width = shape
    fresh: list[Entry] = []
    for run in runs:
        if len(run) == 1:
            fresh.append(at[run[0]])
            continue
        places = {index: (int(round(spots[index][0])), int(round(spots[index][1]))) for index in run}
        left = min(at[i][1] + places[i][0] for i in run)
        top = min(at[i][2] + places[i][1] for i in run)
        right = max(at[i][1] + at[i][3] + places[i][0] for i in run)
        bottom = max(at[i][2] + at[i][4] + places[i][1] for i in run)
        pooled = np.zeros((bottom - top, right - left), bool)
        for index in run:
            _, x, y, w, h, mask = at[index]
            x0, y0 = x + places[index][0] - left, y + places[index][1] - top
            pooled[y0:y0 + h, x0:x0 + w] |= mask
        for index in run:
            x0, y0 = left - places[index][0], top - places[index][1]
            sx, sy = max(0, x0), max(0, y0)
            ex, ey = min(width, x0 + pooled.shape[1]), min(height, y0 + pooled.shape[0])
            piece = np.zeros(shape, bool)
            if ex > sx and ey > sy:
                piece[sy:ey, sx:ex] = pooled[sy - y0:ey - y0, sx - x0:ex - x0]
            if not piece.any():
                fresh.append(at[index])
                continue
            rows, columns = np.flatnonzero(piece.any(axis=1)), np.flatnonzero(piece.any(axis=0))
            y1, y2 = int(rows[0]), int(rows[-1]) + 1
            x1, x2 = int(columns[0]), int(columns[-1]) + 1
            fresh.append((index, x1, y1, x2 - x1, y2 - y1, cast(NDArray[np.bool_], piece[y1:y2, x1:x2])))
    return sorted(fresh, key=lambda e: e[0])


def fit(frame: MatLike, state: MatLike, alpha: NDArray[np.bool_], x: int, y: int) -> tuple[int, int, float]:
    """Put a drawing back into a frame: where it sits, and how well it still matches there."""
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


def states_of(frames: NDArray[np.uint16], entries: list[Entry], runs: list[list[int]]
              ) -> tuple[list[tuple[MatLike, NDArray[np.uint8]]], list[dict[str, float | int]]]:
    """One state per held drawing: a run is one picture, placed in every frame it is held for.

    Cutting per frame and deduplicating afterwards cannot work, because the residual that would
    have to decide it is the shot's own sub-pixel resampling noise. Measured on market-pan: the
    small animal is one run of 95 frames whose pooled silhouettes match at an overlap of 1.000, and
    it still fits itself at 3 to 6 codes frame to frame against a 4 code cut, so 18 states were
    written for one drawing. The run is the evidence, not the residual.

    The picture is cut from the member `home_of` picks, which is the same member the hold test
    measured the run against, so what is written is what was tested.

    A frame that cannot take that state within its own borders keeps its own cut. That is the last
    guard rather than the usual path now: the hold test refuses a frame the state cannot be placed
    in, so such a frame is already a run of its own and on market-pan this fallback never fires.
    """
    at = {entry[0]: entry for entry in entries}
    height, width = frames.shape[1:3]
    states: list[tuple[MatLike, NDArray[np.uint8]]] = []
    placements: list[dict[str, float | int]] = []
    for run in runs:
        members = [index for index in run if index in at]
        if not members:
            continue
        home = home_of(members, at, frames)
        _, x, y, w, h, mask = at[home]
        number = len(states)
        states.append((frames[home][y:y + h, x:x + w].copy(), mask.astype(np.uint8)))
        for index in members:
            _, ox, oy, ow, oh, own = at[index]
            px, py, residual = fit(frames[index], states[number][0], mask, ox, oy)
            if 0 <= px and 0 <= py and px + w <= width and py + h <= height:
                placements.append({'frame': index, 'state': number, 'x': px, 'y': py,
                                   'error': round(residual, 3)})
                continue
            states.append((frames[index][oy:oy + oh, ox:ox + ow].copy(), own.astype(np.uint8)))
            placements.append({'frame': index, 'state': len(states) - 1, 'x': ox, 'y': oy,
                               'error': 0.0})
    return states, placements


def layers_from(frames: NDArray[np.uint16], spots: NDArray[np.float64],
                marks: list[NDArray[np.bool_]],
                boxes: list[tuple[int, int, int, int] | None]
                ) -> list[tuple[list[Entry], list[list[int]]]]:
    """Every layer of the shot, as the frames it holds and the runs those frames fall into."""
    height, width = frames.shape[1:3]
    layers: list[tuple[list[Entry], list[list[int]]]] = []
    for line in layers_of(marks, spots):
        entries = per_frame(line, (height, width))
        if len(entries) < LASTS:
            continue
        runs = holds_of(entries, boxes, frames, spots)
        layers.append((union_over_hold(entries, runs, spots, (height, width)), runs))
        lengths = sorted((len(r) for r in runs), reverse=True)
        print(f'  layer {len(layers)}: {len(entries)} frames in {len(runs)} held drawings, '
              f'run lengths {lengths}', flush=True)
    return layers


def write_out(out: Path, shot: Path, frames: NDArray[np.uint16], spots: NDArray[np.float64],
              plate: MatLike, layers: list[tuple[list[Entry], list[list[int]]]]) -> None:
    out = out.resolve()
    height, width = frames.shape[1:3]
    previous_states = set()
    manifest_path = out / 'layers.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        for layer in previous['layers']:
            for index, path in enumerate(state_paths(out, layer)):
                generated = (out / f"layer-{layer['layer']}-state-{index:03d}.png",
                             out / f"layer-{layer['layer']}" / f'state-{index:03d}.png')
                if path in generated:
                    previous_states.add(path)
    out.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out / 'layer-0-plate.png'), plate):
        raise OSError('failed to write background plate')
    everything: list[dict[str, object]] = []
    current_states = set()
    for entries, runs in layers:
        states, placements = states_of(frames, entries, runs)
        files = []
        for number, (state, alpha) in enumerate(states):
            path = out / f'layer-{len(everything) + 1}-state-{number:03d}.png'
            if not cv2.imwrite(str(path),
                               np.dstack([state, (alpha.astype(bool) * 65535).astype(np.uint16)])):
                raise OSError(f'failed to write drawing: {path}')
            files.append(path.name)
            current_states.add(path)
        everything.append({'layer': len(everything) + 1, 'states': len(states),
                           'files': files, 'placements': placements})
        print(f'    layer {len(everything)}: {len(states)} states over {len(placements)} frames '
              f'({entries[0][0]}-{entries[-1][0]})')
    scene = {'shot': shot.name, 'frames': len(frames), 'size': [width, height],
             'plate': {'file': 'layer-0-plate.png',
                       'at': [[round(float(x), 2), round(float(y), 2)] for x, y in spots]},
             'layers': everything}
    manifest_path.write_text(json.dumps(scene, indent=1))
    for path in previous_states - current_states:
        path.unlink(missing_ok=True)
        if path.parent != out and path.parent.is_dir() and not any(path.parent.iterdir()):
            path.parent.rmdir()


def write_plate_evidence(out: Path, contested: NDArray[np.bool_],
                         filled: NDArray[np.int32] | None, recovered: NDArray[np.bool_],
                         spots: NDArray[np.float64], band: tuple[int, int]) -> None:
    """Keep the first raw-verdict relearn counts separate from guessed plate appearance."""
    clear_seen = np.full(contested.shape, -1, np.int32)
    if filled is not None:
        clear_seen[:, band[0]:band[1]] = filled[:, band[0]:band[1]]
    np.savez_compressed(out / 'plate-evidence.npz', contested=contested,
                        clear_seen=clear_seen, recovered=recovered, spots=spots)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('shot', nargs='?', type=Path, default=SHOT.parent / 'market-pan')
    parser.add_argument('--out', type=Path, help='stable output directory; generated files are overwritten')
    parser.add_argument('--plate-evidence', action='store_true',
                        help='compatibility flag; plate evidence is now always saved for data-coverage alpha')
    args = parser.parse_args()
    shot = args.shot
    out = args.out if args.out is not None else OUT.parent / 'layers-market-pan'
    _, frames = read_shot(shot)
    height, width = frames.shape[1:3]
    print(f'{shot.name}: {len(frames)} frames of {width} x {height}', flush=True)

    spots = places_of(camera_path(frames))
    plate, seen = build_plate(frames, spots)
    for _ in range(2):
        spots = refine(frames, spots, plate)
        plate, seen = build_plate(frames, spots)
    patch_rim(frames, spots, plate, seen)
    plate, seen, spots = crop_to_seen(plate, seen, spots)
    seen, agree = agreement(frames, spots, plate)
    print(f'  plate {plate.shape[1]} x {plate.shape[0]}, typical pixel '
          f'{np.median(typical_error(frames, spots, plate)):.2f} codes off its frames', flush=True)

    contested = contested_of(seen, agree)
    share = float(contested.mean())
    print(f'  contested {int(contested.sum())} plate pixels, {share:.2%} of the plate', flush=True)
    if share > REFUSE:
        print(f'  more than {REFUSE:.0%} of this plate disagrees with itself, so it is not a '
              f'background and the split would mean nothing; nothing written', flush=True)
        return

    columns = np.flatnonzero(contested.any(axis=0))
    band = (int(columns[0]), int(columns[-1]) + 1)

    boxes: list[tuple[int, int, int, int] | None] = []
    for index in range(len(frames)):
        here = view_of(contested.astype(np.float32) * 255.0, spots[index][0], spots[index][1],
                       height, width) > 127
        boxes.append(boxes_of(here, PAD, (height, width)))

    # Where the plate may be believed. Outside the envelope, everywhere. Inside it, only where the
    # frames disagree with it often enough, which is what says the plate holds the ground and
    # something passes over it rather than holding the drawing itself. This cannot separate a figure
    # that never steps aside from a patch of wagon a limb crosses now and then: measured on
    # market-pan the two have the same disagreement counts, 35% of pixels contradicted 8 or more
    # times in both. It is set to keep the standing figure whole and pay for it in background.
    evidence = (seen >= WITNESSES) & (agree / np.maximum(seen, 1) < CUT)
    trusted = ~contested | evidence
    print(f'  the plate is evidence on '
          f'{float((trusted & contested).sum()) / max(int(contested.sum()), 1):.1%} of the envelope; '
          f'the rest no frame ever contradicts', flush=True)

    marks: list[NDArray[np.bool_]] = []
    recovered = np.zeros_like(contested)
    first_clear_seen = None
    for round_number in range(ROUNDS):
        marks, seen_by, drift = split_shot(frames, spots, plate, contested, trusted, boxes, recovered)
        area = float(np.mean([m.mean() for m in marks]))
        print(f'    split {round_number + 1}: {area:.3%} of each frame, of which {drift:.2%} is '
              f'background some frame has shown', flush=True)
        if round_number + 1 == ROUNDS:
            break
        # Relearn the plate behind the figures, but only where enough frames agree there is nothing
        # over it. Taking a pixel back on the word of one frame is how a plate grows a hole the
        # layers then have to paint, and that hole is what put a covered wagon into a layer.
        # A frame shows a plate pixel clear when its own region VERDICT leaves it clear, not when
        # the finished layer mask does. The mask is closed and its holes filled so a cutout comes
        # out whole, and that cleanup is exactly what spans the gap between two clusters of figures,
        # so counting witnesses against it hides the ground between them from the relearn for the
        # whole shot. Measured on market-pan: 54,309 plate pixels relearned against the mask,
        # 72,562 against the verdict, and the pixels no frame ever shows clear fall from 77,711 to
        # 52,992, which is the wagon's rear wheel, the cart rails and the shaft coming back.
        rim = [cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) for m in seen_by]
        patch, filled = build_plate(frames, spots, masks=rim, columns=band, shape=plate.shape[:2])
        if first_clear_seen is None:
            first_clear_seen = filled.copy()
        keep = contested & (filled >= REVEALS)
        plate = plate.copy()
        plate[keep] = patch[keep]
        recovered = keep
        trusted = trusted | recovered
        print(f'    plate relearned behind the figures: {int(keep.sum())} pixels {REVEALS} or more '
              f'frames show clear, {int((contested & (filled == 0)).sum())} none ever does', flush=True)

    write_out(out, shot, frames, spots, plate, layers_from(frames, spots, marks, boxes))
    write_plate_evidence(out, contested, first_clear_seen, recovered, spots, band)
    mark_missing(out)
    print(f'  wrote {out}', flush=True)


if __name__ == '__main__':
    main()
