"""Build an in-between frame from however many layers a pair of frames contains.

A layer here is nothing but a group of pixels that move together. Nothing is named, nothing is
assumed to be a character or a background, and which layer draws on top is decided by measurement.

Frames 2, 3 and 4 share one drawing while the camera keeps panning, so frame 3 can be rebuilt from
2 and 4 and compared against the real thing. That is the only honest answer key an in-between frame
can have.
"""
from itertools import permutations
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray
from scipy import ndimage  # pyright: ignore[reportMissingTypeStubs]

ROOT = Path(__file__).parent.parent
SHOT = ROOT / 'work/shots/s1-day-pan'
OUT = ROOT / 'test/out'
TRIPLES = [(2, 3, 4), (5, 6, 7), (8, 9, 10), (11, 12, 13), (17, 18, 19)]
PAIR = (5, 7)
BLOCK = 120
MARGIN, SPAN = 200, 24
BLUR = 2.0
TOLERANCE = 0.6
TEXTURE = 4.0
SUPPORT = 9
LINE = 25.0
SPECK = 500
EDGE = 40

Move = tuple[float, float]


def read(index: int) -> MatLike:
    frame = cv2.imread(str(SHOT / f'f{index:05d}.png'), cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise SystemExit(f'no frame {index} in {SHOT}')
    return frame


def smooth(frame: MatLike) -> MatLike:
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), BLUR)


def shift(image: MatLike, dx: float, dy: float) -> MatLike:
    h, w = image.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(image, xs - np.float32(dx), ys - np.float32(dy), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def shift_colour(image: MatLike, dx: float, dy: float) -> MatLike:
    return np.stack([shift(image[..., c], dx, dy) for c in range(3)], axis=2)


def peak_offset(low: float, middle: float, high: float) -> float:
    bend = low - 2 * middle + high
    return 0.0 if bend <= 0 else 0.5 * (low - high) / bend


def coarse_motion(a: MatLike, b: MatLike, levels: int = 4, span: int = 16) -> float:
    """Vertical motion of a whole picture, found coarse to fine so fast pans stay in range."""
    tower_a, tower_b = [a], [b]
    for _ in range(levels - 1):
        tower_a.append(cv2.pyrDown(tower_a[-1]))
        tower_b.append(cv2.pyrDown(tower_b[-1]))
    dy = 0.0
    for level in range(levels - 1, -1, -1):
        dy *= 2
        guess = shift(tower_a[level], 0.0, dy)
        error = cv2.matchTemplate(cv2.copyMakeBorder(guess, span, span, 0, 0, cv2.BORDER_REPLICATE),
                                  tower_b[level], cv2.TM_SQDIFF)
        low, _, at, _ = cv2.minMaxLoc(error)
        row = at[1]
        dy += span - row
        if 0 < row < error.shape[0] - 1:
            dy -= peak_offset(float(error[row - 1, 0]), low, float(error[row + 1, 0]))
    return dy


def block_motions(a: MatLike, b: MatLike, seed: float) -> list[Move]:
    """Every textured block, matched around the speed the background is known to move at."""
    padded = cv2.copyMakeBorder(a, MARGIN, MARGIN, MARGIN, MARGIN, cv2.BORDER_REPLICATE)
    centre = int(round(seed))
    found: list[Move] = []
    for y in range(0, a.shape[0] - BLOCK + 1, BLOCK):
        for x in range(0, a.shape[1] - BLOCK + 1, BLOCK):
            if b[y:y + BLOCK, x:x + BLOCK].std() / 257 < TEXTURE:
                continue
            window = padded[y + MARGIN - centre - SPAN:y + MARGIN - centre + BLOCK + SPAN,
                            x + MARGIN - SPAN:x + MARGIN + BLOCK + SPAN]
            error = cv2.matchTemplate(window, b[y:y + BLOCK, x:x + BLOCK], cv2.TM_SQDIFF)
            low, _, at, _ = cv2.minMaxLoc(error)
            column, row = at
            dx, dy = float(SPAN - column), float(centre + SPAN - row)
            if 0 < column < error.shape[1] - 1:
                dx -= peak_offset(float(error[row, column - 1]), low, float(error[row, column + 1]))
            if 0 < row < error.shape[0] - 1:
                dy -= peak_offset(float(error[row - 1, column]), low, float(error[row + 1, column]))
            found.append((dx, dy))
    return found


def layer_motions(a: MatLike, b: MatLike, seed: float, most: int = 3) -> list[Move]:
    """Every motion that enough blocks agree on: one per layer, the most populated first."""
    groups: list[list[Move]] = []
    for dx, dy in block_motions(a, b, seed):
        for group in groups:
            centre = np.mean(group, axis=0)
            if abs(dx - centre[0]) <= TOLERANCE and abs(dy - centre[1]) <= TOLERANCE:
                group.append((dx, dy))
                break
        else:
            groups.append([(dx, dy)])
    solid = sorted((g for g in groups if len(g) >= 10), key=len, reverse=True)
    kept: list[Move] = []
    for group in solid:
        centre = cast(Move, tuple(float(v) for v in np.mean(group, axis=0)))
        if all(abs(centre[1] - other[1]) > 0.8 or abs(centre[0] - other[0]) > 0.8 for other in kept):
            kept.append(centre)
        if len(kept) == most:
            break
    return kept


def flat_regions(frame: MatLike) -> tuple[int, NDArray[np.int32], NDArray[np.bool_]]:
    """Anime is flat colour inside ink lines, so the lines already are the true outlines."""
    grey: MatLike = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) / 257).astype(np.uint8)
    blurred = cv2.GaussianBlur(grey, (0, 0), 1.0)
    steep = [cast(NDArray[np.float32], cv2.Sobel(blurred, cv2.CV_32F, dx, dy, ksize=3))
             for dx, dy in ((1, 0), (0, 1))]
    lines = np.hypot(steep[0], steep[1]) > LINE
    count, regions = cv2.connectedComponents((~lines).astype(np.uint8), connectivity=4)
    return count, cast(NDArray[np.int32], regions), lines


def despeckle(labels: MatLike) -> MatLike:
    """A patch too small to be a layer of its own takes the label around it."""
    cleaned = labels.copy()
    for value in (0, 1):
        mask: MatLike = (labels == value).astype(np.uint8)
        count, parts, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        small = np.isin(parts, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] < SPECK])
        cleaned[small] = 1 - value
    return cleaned


def split_layers(frame: MatLike, a: MatLike, b: MatLike, motions: list[Move]) -> MatLike:
    """Give every pixel the layer whose motion explains it, one whole flat region at a time.

    A region only gets a verdict when its own interior clearly prefers one motion; the rest copy
    the nearest region that did. Regions with no preference are genuinely undecidable: they are
    flat, so every layer predicts the same pixels there and the choice changes nothing.
    """
    costs = np.stack([cv2.boxFilter(np.abs(shift(a, *motion) - b) / 257, -1, (SUPPORT, SUPPORT))
                      for motion in motions])
    count, regions, lines = flat_regions(frame)
    inside = cast(NDArray[np.float64], ndimage.distance_transform_edt(~lines)) > 4  # pyright: ignore[reportUnknownMemberType]
    flat = regions.ravel()
    sizes = np.bincount(flat, weights=inside.ravel().astype(np.float64), minlength=count)
    totals = np.stack([np.bincount(flat, weights=np.where(inside, cost, 0.0).ravel(), minlength=count)
                       for cost in costs])
    per_region = totals / np.maximum(sizes, 1)
    best = np.argmin(per_region, axis=0)
    ranked = np.sort(per_region, axis=0)
    decided = (sizes > 200) & (ranked[1] - ranked[0] > 0.15)
    decided[0] = False                      # component 0 is the ink line network, not a region
    labels = best[regions].astype(np.uint8)
    known = decided[regions]
    nearest = cast(tuple[Any, NDArray[np.int64]],
                   ndimage.distance_transform_edt(~known, return_indices=True))  # pyright: ignore[reportUnknownMemberType]
    rows, columns = nearest[1]
    return despeckle(np.where(known, labels, labels[rows, columns]).astype(np.uint8))


def layer_step(a: MatLike, c: MatLike, labels: MatLike, layer: int, motion: Move) -> float:
    """How far one layer has travelled from the first frame to the frame being rebuilt.

    Measured on that layer's own pixels, so the answer is a time position and needs no idea of
    what the layer is.
    """
    mask = cv2.erode((labels == layer).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    span = motion[1]
    scores: dict[float, float] = {}
    for dy in np.arange(min(0.0, span) - 2, max(0.0, span) + 2, 0.5):
        moved = shift(a, motion[0] * float(dy) / span if span else 0.0, float(dy))
        scores[float(dy)] = float(np.abs(moved - c)[mask].mean())
    best = min(scores, key=lambda k: scores[k])
    low, high = scores.get(best - 0.5), scores.get(best + 0.5)
    if low is not None and high is not None:
        best -= 0.5 * peak_offset(low, scores[best], high)
    return best


def masks_of(labels: MatLike, motions: list[Move], share: float) -> list[NDArray[np.bool_]]:
    return [shift((labels == i).astype(np.float32), dx * share, dy * share) > 0.5
            for i, (dx, dy) in enumerate(motions)]


def compose(first: MatLike, last: MatLike, labels: MatLike, motions: list[Move],
            order: list[int], share: float) -> tuple[MatLike, NDArray[np.bool_]]:
    """Move each layer by its own share of its motion and stack them in the given order.

    Where a layer has moved off a pixel and the layer beneath never had one, the later frame is
    asked: by then the layer on top has moved further, so it may have uncovered it.
    """
    here = masks_of(labels, motions, share)
    picture = np.zeros((*labels.shape, 3), np.float32)
    covered = np.zeros(labels.shape, bool)
    for layer in order:
        dx, dy = motions[layer]
        picture = np.where(here[layer][..., None], shift_colour(first, dx * share, dy * share), picture)
        covered |= here[layer]

    at_last = masks_of(labels, motions, 1.0)
    for position, layer in enumerate(order):
        dx, dy = motions[layer]
        above = np.zeros(labels.shape, bool)
        for other in order[position + 1:]:
            above |= at_last[other]
        available = shift((~above).astype(np.float32), dx * (share - 1), dy * (share - 1)) > 0.5
        fill = ~covered & available
        picture = np.where(fill[..., None], shift_colour(last, dx * (share - 1), dy * (share - 1)), picture)
        covered |= fill
    return picture, ~covered


def blur(image: MatLike) -> MatLike:
    return cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.5)


def error_of(picture: MatLike, truth: MatLike, band: NDArray[np.bool_]) -> tuple[float, float]:
    inner = (slice(EDGE, -EDGE), slice(EDGE, -EDGE))
    error = np.abs(blur(picture) - blur(truth)).mean(axis=2) / 257
    return float(error[inner].mean()), float(error[band].mean())


def rebuild(first_index: int, check_index: int, last_index: int) -> tuple[float, float, float, float] | None:
    """Rebuild a frame that exists, from its neighbours, and score it against the real thing."""
    first, last, truth = read(first_index), read(last_index), read(check_index)
    a, b, c = smooth(first), smooth(last), smooth(truth)
    motions = layer_motions(a, b, coarse_motion(a[:, :400], b[:, :400]))
    if len(motions) < 2:
        return None
    labels = split_layers(first, a, b, motions)
    shares = [layer_step(a, c, labels, i, m) / m[1] for i, m in enumerate(motions) if abs(m[1]) > 1e-6]
    share = float(np.mean(shares))
    band = np.ones(labels.shape, bool)
    band[:EDGE] = band[-EDGE:] = band[:, :EDGE] = band[:, -EDGE:] = False
    single = min(error_of(shift_colour(first, dx * share, dy * share), truth, band)[0] for dx, dy in motions)
    best, holes = None, 1.0
    for order in permutations(range(len(motions))):
        picture, hole = compose(first, last, labels, motions, list(order), share)
        whole = error_of(picture, truth, band)[0]
        if best is None or whole < best:
            best, holes = whole, float(np.count_nonzero(hole)) / hole.size
    assert best is not None
    return abs(motions[0][1] - motions[1][1]), single, best, holes


def export(first_index: int, last_index: int, shares: list[float]) -> None:
    """Write the in-between frames that sit between two source frames."""
    first, last = read(first_index), read(last_index)
    a, b = smooth(first), smooth(last)
    motions = layer_motions(a, b, coarse_motion(a[:, :400], b[:, :400]))
    labels = split_layers(first, a, b, motions)
    order = list(range(len(motions)))
    for share in shares:
        picture, holes = compose(first, last, labels, motions, order, share)
        name = f'between-{first_index}-{last_index}-at-{share:.2f}.png'
        cv2.imwrite(str(OUT / name), (picture / 257).astype(np.uint8))
        print(f'  {name}  holes {np.count_nonzero(holes) / holes.size:.3%}')
    tint = np.zeros((*labels.shape, 3), np.uint8)
    for i, colour in enumerate([(90, 90, 250), (90, 230, 90), (250, 200, 90)][:len(motions)]):
        tint[labels == i] = colour
    cv2.imwrite(str(OUT / 'layers.png'), cv2.addWeighted((first / 257).astype(np.uint8), 0.55, tint, 0.45, 0))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    print('rebuilding a real frame from its neighbours, mean error in 0-255 codes, grain blurred away')
    print('  frames        layers differ   one motion   two layers   gain    holes')
    for first_index, check_index, last_index in TRIPLES:
        result = rebuild(first_index, check_index, last_index)
        if result is None:
            print(f'  {first_index}-{check_index}-{last_index}: only one motion, nothing to separate')
            continue
        gap, single, layered, holes = result
        print(f'  {first_index:2}-{check_index:2}-{last_index:2}      {gap:6.1f} px      {single:6.3f}       {layered:6.3f}'
              f'   {(single - layered) / single:6.1%}   {holes:.2%}')
    print(f'\nin-between frames between {PAIR[0]} and {PAIR[1]}:')
    export(PAIR[0], PAIR[1], [0.2, 0.4, 0.6, 0.8])


if __name__ == '__main__':
    main()
