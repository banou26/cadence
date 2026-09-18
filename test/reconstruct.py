"""Take a shot apart into the sources it was composed from, and put it back together to check.

A layer is a set of pixels that share a transform. Whenever a layer's content changes, that is a
new state of it: a different drawing, held for as long as it lasts. The result is the scene's own
sources, each state written out once, plus where every layer sits in every frame.

Nothing is named. The test of the whole thing is recomposition: rebuild each original frame from
the layers and compare it against the real one.
"""
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray

ROOT = Path(__file__).parent.parent
SHOT = ROOT / 'work/shots/pan-clean'
OUT = ROOT / 'test/out/layers'
BLUR = 2.0
BAND = 256
MISFIT = 6.0          # codes of 255: how far a pixel may sit from its layer and still belong to it
SLOPE = 0.35          # how much more error a pixel on a steep edge is allowed
PATCH = 400           # pixels: smaller patches are noise, not a layer
SETTLE = 3            # times to rebuild the plate with the moving parts taken out

Move = tuple[float, float]


def read_shot(shot: Path) -> tuple[list[str], NDArray[np.uint16]]:
    """Every frame of the shot, held in memory so the passes below are cheap."""
    paths = sorted(shot.glob('f*.png'))
    if not paths:
        raise SystemExit(f'no frames in {shot}')
    first = cv2.imread(str(paths[0]), cv2.IMREAD_UNCHANGED)
    if first is None:
        raise SystemExit(f'cannot read {paths[0]}')
    frames = np.zeros((len(paths), *first.shape), np.uint16)
    for index, path in enumerate(paths):
        frame = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if frame is None or frame.shape != first.shape:
            raise SystemExit(f'{path} does not match the rest of the shot')
        frames[index] = frame
    return [p.stem for p in paths], frames


def smooth(frame: MatLike) -> MatLike:
    return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), BLUR)


def shift(image: MatLike, dx: float, dy: float) -> MatLike:
    h, w = image.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(image, xs - np.float32(dx), ys - np.float32(dy), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def peak_offset(low: float, middle: float, high: float) -> float:
    bend = low - 2 * middle + high
    return 0.0 if bend <= 0 else 0.5 * (low - high) / bend


def fine_peak(error: MatLike, span: int) -> Move:
    """The lowest point of a match surface, to a fraction of a pixel."""
    low, _, at, _ = cv2.minMaxLoc(error)
    column, row = at
    dx, dy = float(span - column), float(span - row)
    if 0 < column < error.shape[1] - 1:
        dx -= peak_offset(float(error[row, column - 1]), low, float(error[row, column + 1]))
    if 0 < row < error.shape[0] - 1:
        dy -= peak_offset(float(error[row - 1, column]), low, float(error[row + 1, column]))
    return dx, dy


def motion_between(a: MatLike, b: MatLike, levels: int = 5, span: int = 12) -> Move:
    """How far a whole picture moved, found coarse to fine so a fast pan stays in range."""
    tower_a, tower_b = [a], [b]
    for _ in range(levels - 1):
        tower_a.append(cv2.pyrDown(tower_a[-1]))
        tower_b.append(cv2.pyrDown(tower_b[-1]))
    dx = dy = 0.0
    for level in range(levels - 1, -1, -1):
        dx, dy = dx * 2, dy * 2
        guess = shift(tower_a[level], dx, dy)
        error = cv2.matchTemplate(cv2.copyMakeBorder(guess, span, span, span, span, cv2.BORDER_REPLICATE),
                                  tower_b[level], cv2.TM_SQDIFF)
        step = fine_peak(error, span)
        dx, dy = dx + step[0], dy + step[1]
    return dx, dy


def camera_path(frames: NDArray[np.uint16]) -> NDArray[np.float64]:
    """Where each frame sits, in the coordinates of the first, following the dominant transform."""
    steps = [(0.0, 0.0)]
    previous = smooth(frames[0])
    for index in range(1, len(frames)):
        current = smooth(frames[index])
        dx, dy = motion_between(previous, current)
        steps.append((steps[-1][0] + dx, steps[-1][1] + dy))
        previous = current
    return np.array(steps)


def places_of(path: NDArray[np.float64]) -> NDArray[np.float64]:
    """Where each frame's top left corner sits on the plate.

    A feature at plate position P shows up in a frame at P plus the camera's travel, so the frame
    starts at minus that travel. Getting this sign backwards stacks the frames mirrored and the
    plate comes out as smear.
    """
    spots = -path
    return spots - spots.min(axis=0)


def sample_map(spot: NDArray[np.float64], x0: int, x1: int, y0: int,
               y1: int) -> tuple[MatLike, MatLike]:
    """Where a plate window reads from in a frame sitting at `spot`."""
    xs, ys = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    return xs - np.float32(spot[0]), ys - np.float32(spot[1])


def take(frame: MatLike, mx: MatLike, my: MatLike,
         keep: MatLike | None = None) -> tuple[MatLike, NDArray[np.bool_]]:
    """One frame resampled onto a plate window, and where that sample is a whole one.

    Whether a sample exists is decided by remapping a field of ones the same way, not by testing
    the sampled colour. cv2.remap interpolates the outermost column against the border, so a frame
    edge arrives darkened but still positive and is then believed. Measured on market-pan: one
    marked column per frame in the agreement counts, and 2,422 plate pixels more than 10 codes
    wrong in the left 1024 columns, worst 172.7, where too few frames overlap to outvote it.
    """
    ones = np.ones(frame.shape[:2], np.float32) if keep is None else keep
    cover = cv2.remap(ones, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    piece = cv2.remap(frame.astype(np.float32), mx, my, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return piece, cover > 0.999


def build_plate(frames: NDArray[np.uint16], spots: NDArray[np.float64],
                masks: list[NDArray[np.bool_]] | None = None,
                columns: tuple[int, int] | None = None,
                shape: tuple[int, int] | None = None) -> tuple[MatLike, NDArray[np.int32]]:
    """The picture the whole shot agrees on, at sub-pixel placement, keeping real samples.

    Each plate pixel takes the sample nearest the middle of what the frames show, rather than an
    average of two: averaging softens every edge, and a soft plate then disagrees with its own
    frames exactly where the artwork is sharpest.

    `columns` restricts the work to a slice of the plate, so rebuilding behind the figures only
    touches the bands they sit in and the rest of the plate cannot change.
    """
    height, width = frames.shape[1:3]
    canvas = ((int(np.ceil(spots[:, 0].max())) + width + 1,
               int(np.ceil(spots[:, 1].max())) + height + 1) if shape is None else (shape[1], shape[0]))
    plate = np.zeros((canvas[1], canvas[0], 3), np.uint16)
    seen = np.zeros((canvas[1], canvas[0]), np.int32)
    low, high = columns if columns is not None else (0, canvas[0])
    for start in range(low, high, BAND):
        stop = min(start + BAND, high)
        members = [i for i, (x, _) in enumerate(spots) if x < stop and x + width > start]
        if not members:
            continue
        stack = np.full((len(members), canvas[1], stop - start, 3), np.nan, np.float32)
        for slot, index in enumerate(members):
            mx, my = sample_map(spots[index], start, stop, 0, canvas[1])
            hold = None
            if masks is not None:
                hold = np.ones((height, width), np.float32)
                hold[masks[index]] = 0.0
            piece, whole = take(frames[index], mx, my, hold)
            stack[slot] = np.where(whole[..., None], piece, np.nan)
        with np.errstate(all='ignore'):
            middle = np.nanmedian(stack, axis=0)
            distance = np.where(np.isnan(stack[..., 0]), np.inf, np.abs(stack - middle).sum(axis=3))
            choice = np.argmin(distance, axis=0)[..., None]
            plate[:, start:stop] = np.nan_to_num(
                np.take_along_axis(stack, choice[None], axis=0)[0]).astype(np.uint16)
        seen[:, start:stop] = np.count_nonzero(~np.isnan(stack[:, :, :, 0]), axis=0)
    return plate, seen


def patch_rim(frames: NDArray[np.uint16], spots: NDArray[np.float64], plate: MatLike,
              seen: NDArray[np.int32]) -> None:
    """Fill plate pixels no frame covers wholly with the nearest real sample instead of black.

    Refusing a part covered sample is right for the median and wrong for the canvas edge, where a
    one pixel rim is covered by nothing else and would stay empty for good.
    """
    tall, wide = plate.shape[:2]
    height, width = frames.shape[1:3]
    for index in range(len(frames)):
        if not (seen == 0).any():
            return
        x0, y0 = int(np.floor(spots[index][0])), int(np.floor(spots[index][1]))
        x1, y1 = min(wide, x0 + width + 2), min(tall, y0 + height + 2)
        mx, my = sample_map(spots[index], x0, x1, y0, y1)
        cover = cv2.remap(np.ones((height, width), np.float32), mx, my, cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        piece = cast(NDArray[np.float32],
                     cv2.remap(frames[index].astype(np.float32), mx, my, cv2.INTER_NEAREST,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0.0))
        want = (seen[y0:y1, x0:x1] == 0) & (cover > 0.5)
        plate[y0:y1, x0:x1][want] = piece[want].astype(np.uint16)
        seen[y0:y1, x0:x1][want] = 1


def crop_to_seen(plate: MatLike, seen: NDArray[np.int32], spots: NDArray[np.float64]
                 ) -> tuple[MatLike, NDArray[np.int32], NDArray[np.float64]]:
    """Cut the canvas back to what the frames actually cover.

    It is laid out a pixel larger than the travel so nothing falls off it, and those rows are
    covered by no frame at all. Left in, they are a permanent hole no method could fill.
    """
    rows = np.flatnonzero((seen > 0).any(axis=1))
    columns = np.flatnonzero((seen > 0).any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(columns[0]), int(columns[-1]) + 1
    return plate[y0:y1, x0:x1], seen[y0:y1, x0:x1], spots - np.array([x0, y0], float)


def agreement(frames: NDArray[np.uint16], spots: NDArray[np.float64],
              plate: MatLike) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Per plate pixel: how many frames see it, and how many of those agree with its value.

    This is the one question about a plate that has no feedback in it. Real background is the same
    in every frame that sees it; anything laid over it is not, whether or not it happens to be the
    median sample there. Measured on market-pan, disagreement marks 2.41% of the plate and the
    picture is exactly the two figures, with the wagon, the stall, the snow and the sky clean.
    """
    allowance = tolerance_of(plate)
    tall, wide = plate.shape[:2]
    seen = np.zeros((tall, wide), np.int32)
    agree = np.zeros((tall, wide), np.int32)
    height, width = frames.shape[1:3]
    for index in range(len(frames)):
        x0, y0 = int(np.floor(spots[index][0])), int(np.floor(spots[index][1]))
        x1, y1 = min(wide, x0 + width + 2), min(tall, y0 + height + 2)
        mx, my = sample_map(spots[index], x0, x1, y0, y1)
        piece, whole = take(frames[index], mx, my)
        gap = np.abs(piece - plate[y0:y1, x0:x1].astype(np.float32)).max(axis=2) / 257
        seen[y0:y1, x0:x1] += whole
        agree[y0:y1, x0:x1] += whole & (gap <= allowance[y0:y1, x0:x1])
    return seen, agree


def fill_holes(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """A mask with everything it encloses filled in."""
    _, holes = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))
    return mask | ~np.isin(holes, edge)


def view_of(plate: MatLike, x: float, y: float, height: int, width: int) -> MatLike:
    """The part of the plate a frame sitting at (x, y) should be showing."""
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return cv2.remap(plate.astype(np.float32), xs + np.float32(x), ys + np.float32(y),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def refine(frames: NDArray[np.uint16], spots: NDArray[np.float64], plate: MatLike,
           span: int = 8) -> NDArray[np.float64]:
    """Re-fit every frame to the plate, so chained pairwise guesses stop accumulating drift."""
    height, width = frames.shape[1:3]
    fixed = spots.copy()
    for index in range(len(frames)):
        x, y = spots[index]
        window = view_of(plate, x - span, y - span, height + 2 * span, width + 2 * span)
        error = cv2.matchTemplate(cv2.cvtColor(window.astype(np.uint16), cv2.COLOR_BGR2GRAY).astype(np.float32),
                                  smooth(frames[index]), cv2.TM_SQDIFF)
        dx, dy = fine_peak(error, span)
        fixed[index] = (x - dx, y - dy)
    return fixed - fixed.min(axis=0)


def tolerance_of(window: MatLike) -> MatLike:
    """How far a pixel may sit from its layer before it counts as something else.

    A pixel on a steep edge moves a long way in value for a fraction of a pixel of error, so the
    allowance has to grow with local steepness. Without it a bare tree against the sky reads as a
    moving object, which it is not.
    """
    grey = cv2.cvtColor(window.astype(np.uint16), cv2.COLOR_BGR2GRAY).astype(np.float32) / 257
    steep = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3))
    return MISFIT + SLOPE * cv2.dilate(steep, np.ones((5, 5), np.uint8))


def flat_regions(frame: MatLike) -> tuple[int, NDArray[np.int32], NDArray[np.bool_]]:
    """Anime is flat colour inside ink lines, so the lines already are the true outlines."""
    grey: MatLike = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) / 257).astype(np.uint8)
    blurred = cv2.GaussianBlur(grey, (0, 0), 1.0)
    steep = [cast(NDArray[np.float32], cv2.Sobel(blurred, cv2.CV_32F, dx, dy, ksize=3))
             for dx, dy in ((1, 0), (0, 1))]
    lines = np.hypot(steep[0], steep[1]) > 25.0
    count, regions = cv2.connectedComponents((~lines).astype(np.uint8), connectivity=4)
    return count, cast(NDArray[np.int32], regions), lines


def grow_to_regions(frame: MatLike, seed: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Grow a patchy seed out to whole flat colour regions, so a shape comes out entire."""
    count, regions, lines = flat_regions(frame)
    flat = regions.ravel()
    hits = np.bincount(flat, weights=seed.ravel().astype(np.float64), minlength=count)
    sizes = np.bincount(flat, minlength=count)
    # A region joins the seed when a quarter of it is already claimed, but a region far larger
    # than what the seed touched is scenery the thing merely stands on, not part of it.
    claimed = (sizes > 0) & (hits / np.maximum(sizes, 1) > 0.25) & (sizes < 6 * np.maximum(hits, 1))
    claimed[0] = False                        # component 0 is the ink line network
    grown = claimed[regions]
    grown |= cv2.dilate(grown.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & lines
    return grown


def strangers(frames: NDArray[np.uint16], spots: NDArray[np.float64],
              plate: MatLike) -> list[NDArray[np.bool_]]:
    """Per frame, the pixels the plate cannot account for: everything that is not that layer."""
    height, width = frames.shape[1:3]
    found: list[NDArray[np.bool_]] = []
    for index in range(len(frames)):
        window = view_of(plate, spots[index][0], spots[index][1], height, width)
        difference = np.abs(window - frames[index].astype(np.float32)).max(axis=2) / 257
        rough = cast(NDArray[np.bool_], cv2.medianBlur((difference > tolerance_of(window)).astype(np.uint8) * 255, 5) > 0)
        whole: MatLike = grow_to_regions(frames[index], rough).astype(np.uint8)
        count, parts, stats, _ = cv2.connectedComponentsWithStats(whole, connectivity=8)
        keep = np.isin(parts, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= PATCH])
        found.append(keep)
    return found


def typical_error(frames: NDArray[np.uint16], spots: NDArray[np.float64], plate: MatLike) -> NDArray[np.float64]:
    """Every frame against the plate, as the error the typical pixel shows.

    The median, not the mean: whatever moves on its own is meant to disagree, and that
    disagreement is the next layer, not a fault in this one.
    """
    height, width = frames.shape[1:3]
    scores: list[float] = []
    for index in range(len(frames)):
        window = view_of(plate, spots[index][0], spots[index][1], height, width)
        difference = np.abs(window - frames[index].astype(np.float32)).max(axis=2)[40:-40, 40:-40] / 257
        scores.append(float(np.median(difference)))
    return np.array(scores)


def main() -> None:
    _, frames = read_shot(SHOT)
    height, width = frames.shape[1:3]
    print(f'{SHOT.name}: {len(frames)} frames of {width} x {height}')

    path = camera_path(frames)
    spots = places_of(path)
    print(f'  dominant transform travels x {path[:, 0].min():+.0f} to {path[:, 0].max():+.0f}, '
          f'y {path[:, 1].min():+.0f} to {path[:, 1].max():+.0f}')

    plate, seen = build_plate(frames, spots)
    for _ in range(2):
        spots = refine(frames, spots, plate)
        plate, seen = build_plate(frames, spots)
    patch_rim(frames, spots, plate, seen)
    plate, seen, spots = crop_to_seen(plate, seen, spots)
    print(f'  plate {plate.shape[1]} x {plate.shape[0]}, typical pixel '
          f'{np.median(typical_error(frames, spots, plate)):.2f} codes off its frames')

    odd = strangers(frames, spots, plate)
    for round_number in range(SETTLE):
        plate, seen = build_plate(frames, spots, masks=odd)
        odd = strangers(frames, spots, plate)
        share = np.array([float(np.count_nonzero(m)) / m.size for m in odd])
        print(f'    settling {round_number + 1}: pixels outside the plate, median {np.median(share):.2%}, '
              f'worst {share.max():.2%}; plate pixels never seen clear {np.count_nonzero(seen == 0)}')

    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / 'layer-0-plate.png'), (plate / 257).astype(np.uint8))
    np.save(OUT / 'plate-spots.npy', spots)
    np.save(OUT / 'plate-seen.npy', seen)
    np.save(OUT / 'strangers.npy', np.stack(odd))
    print('  wrote layer-0-plate.png and the working data for the next stage')


if __name__ == '__main__':
    main()
