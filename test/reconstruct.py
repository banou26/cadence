"""Take a whole shot apart into layers, and write each one out as its own picture.

A layer is a set of pixels that move together across the shot. The biggest one is whatever the
camera is panning over; anything that refuses to sit still against it becomes a layer of its own.
Nothing here is named or assumed: layers are found, counted and written out.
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
MISFIT = 6.0          # codes of 255: how far a pixel may sit from the plate and still belong to it
PATCH = 4000          # pixels: smaller misfitting patches are noise, not a layer
SLOPE = 0.35          # how much more error a pixel on a steep edge is allowed

Move = tuple[float, float]


def frames_in(shot: Path) -> list[Path]:
    return sorted(shot.glob('f*.png'))


def read(path: Path) -> MatLike:
    frame = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise SystemExit(f'cannot read {path}')
    return frame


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


def motion_between(a: MatLike, b: MatLike, levels: int = 5, span: int = 12) -> Move:
    """How far the whole picture moved, found coarse to fine so a fast pan stays in range."""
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
        low, _, at, _ = cv2.minMaxLoc(error)
        column, row = at
        step_x, step_y = float(span - column), float(span - row)
        if 0 < column < error.shape[1] - 1:
            step_x -= peak_offset(float(error[row, column - 1]), low, float(error[row, column + 1]))
        if 0 < row < error.shape[0] - 1:
            step_y -= peak_offset(float(error[row - 1, column]), low, float(error[row + 1, column]))
        dx, dy = dx + step_x, dy + step_y
    return dx, dy


def camera_path(paths: list[Path]) -> NDArray[np.float64]:
    """Where each frame sits, in the coordinates of the first one."""
    steps = [(0.0, 0.0)]
    previous = smooth(read(paths[0]))
    for index in range(1, len(paths)):
        current = smooth(read(paths[index]))
        dx, dy = motion_between(previous, current)
        steps.append((steps[-1][0] + dx, steps[-1][1] + dy))
        previous = current
        if index % 20 == 0:
            print(f'    frame {index:3}: at {steps[-1][0]:+8.1f}, {steps[-1][1]:+6.1f}')
    return np.array(steps)


def places_of(path: NDArray[np.float64]) -> NDArray[np.float64]:
    """Where each frame's top left corner sits on the plate.

    A feature at plate position P shows up in frame i at P plus the camera's travel, so the frame
    starts at minus that travel. Getting this sign backwards stacks the frames mirrored and the
    plate comes out as smear, which is exactly what happened the first time.
    """
    spots = -path
    return spots - spots.min(axis=0)


def build_plate(paths: list[Path], spots: NDArray[np.float64],
                height: int, width: int) -> tuple[MatLike, NDArray[np.int32]]:
    """The picture every frame agrees on, taken pixel by pixel as the value most frames show.

    Each frame is placed at its own sub-pixel position, so a fraction of a pixel of drift does not
    smear the result.
    """
    canvas = int(np.ceil(spots[:, 0].max())) + width + 1, int(np.ceil(spots[:, 1].max())) + height + 1
    plate = np.zeros((canvas[1], canvas[0], 3), np.uint16)
    seen = np.zeros((canvas[1], canvas[0]), np.int32)
    for start in range(0, canvas[0], BAND):
        stop = min(start + BAND, canvas[0])
        members = [i for i, (x, _) in enumerate(spots) if x < stop and x + width > start]
        if not members:
            continue
        stack = np.full((len(members), canvas[1], stop - start, 3), np.nan, np.float32)
        xs, ys = np.meshgrid(np.arange(start, stop, dtype=np.float32), np.arange(canvas[1], dtype=np.float32))
        for slot, index in enumerate(members):
            x, y = spots[index]
            frame = read(paths[index]).astype(np.float32)
            piece = cv2.remap(frame, xs - np.float32(x), ys - np.float32(y), cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(-1.0, -1.0, -1.0))
            stack[slot] = np.where(piece[..., :1] < 0, np.nan, piece)
        with np.errstate(all='ignore'):
            middle = np.nanmedian(stack, axis=0)
            # keep a real sample, the one closest to the middle, rather than an average of two:
            # averaging softens every edge, and a softened plate then disagrees with its own frames
            # exactly where the artwork is sharpest.
            distance = np.where(np.isnan(stack[..., 0]), np.inf, np.abs(stack - middle).sum(axis=3))
            choice = np.argmin(distance, axis=0)[..., None]
            picked = np.take_along_axis(stack, choice[None], axis=0)[0]
            plate[:, start:stop] = np.nan_to_num(picked).astype(np.uint16)
        seen[:, start:stop] = np.count_nonzero(~np.isnan(stack[:, :, :, 0]), axis=0)
    return plate, seen


def refine(paths: list[Path], spots: NDArray[np.float64], plate: MatLike,
           height: int, width: int, span: int = 8) -> NDArray[np.float64]:
    """Re-fit every frame to the plate, so 116 chained guesses stop accumulating drift."""
    fixed = spots.copy()
    for index, frame_path in enumerate(paths):
        x, y = spots[index]
        window = view_of(plate, x - span, y - span, height + 2 * span, width + 2 * span)
        frame = smooth(read(frame_path))
        error = cv2.matchTemplate(cv2.cvtColor(window.astype(np.uint16), cv2.COLOR_BGR2GRAY).astype(np.float32),
                                  frame, cv2.TM_SQDIFF)
        low, _, at, _ = cv2.minMaxLoc(error)
        column, row = at
        dx, dy = float(column - span), float(row - span)
        if 0 < column < error.shape[1] - 1:
            dx += peak_offset(float(error[row, column - 1]), low, float(error[row, column + 1]))
        if 0 < row < error.shape[0] - 1:
            dy += peak_offset(float(error[row - 1, column]), low, float(error[row + 1, column]))
        fixed[index] = (x + dx, y + dy)
    return fixed - fixed.min(axis=0)


def view_of(plate: MatLike, x: float, y: float, height: int, width: int) -> MatLike:
    """The part of the plate a frame sitting at (x, y) should be showing."""
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return cv2.remap(plate.astype(np.float32), xs + np.float32(x), ys + np.float32(y),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def check_plate(paths: list[Path], spots: NDArray[np.float64], plate: MatLike,
                height: int, width: int) -> NDArray[np.float64]:
    """Every frame against the plate it was built from, as the error the typical pixel shows.

    The median, not the mean: whatever moves on its own is meant to disagree with the plate, and
    that disagreement is the next layer, not a fault in this one.
    """
    scores = []
    for index, frame_path in enumerate(paths):
        window = view_of(plate, spots[index][0], spots[index][1], height, width)
        difference = np.abs(window - read(frame_path).astype(np.float32)).max(axis=2)[40:-40, 40:-40] / 257
        scores.append(float(np.median(difference)))
    return np.array(scores)


def grow_to_regions(frame: MatLike, seed: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Grow a patchy seed out to whole flat colour regions.

    A misfit only shows where the moving thing differs enough from what is behind it, which leaves
    holes through the middle of it. Anime is flat colour inside ink lines, so a region the seed
    lands in belongs to the same thing, and the lines give the exact outline.
    """
    grey: MatLike = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) / 257).astype(np.uint8)
    blurred = cv2.GaussianBlur(grey, (0, 0), 1.0)
    steep = [cast(NDArray[np.float32], cv2.Sobel(blurred, cv2.CV_32F, dx, dy, ksize=3))
             for dx, dy in ((1, 0), (0, 1))]
    lines = np.hypot(steep[0], steep[1]) > 25.0
    count, regions = cv2.connectedComponents((~lines).astype(np.uint8), connectivity=4)
    flat = regions.ravel()
    hits = np.bincount(flat, weights=seed.ravel().astype(np.float64), minlength=count)
    sizes = np.bincount(flat, minlength=count)
    claimed = (sizes > 0) & (hits / np.maximum(sizes, 1) > 0.25)
    claimed[0] = False                        # component 0 is the ink line network
    grown = claimed[regions]
    grown |= cv2.dilate(grown.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & lines
    return cast(NDArray[np.bool_], grown)


def misfits(paths: list[Path], spots: NDArray[np.float64], plate: MatLike,
            height: int, width: int) -> list[NDArray[np.bool_]]:
    """Per frame, the pixels the plate cannot explain: everything that is not the panned artwork."""
    found: list[NDArray[np.bool_]] = []
    for index, frame_path in enumerate(paths):
        window = view_of(plate, spots[index][0], spots[index][1], height, width)
        frame = read(frame_path).astype(np.float32)
        difference = np.abs(window - frame).max(axis=2) / 257
        # A pixel sitting on a steep edge moves a long way in value for a fraction of a pixel of
        # error, so what counts as a misfit has to grow with the local steepness. Without this a
        # bare tree against the sky reads as a moving object, which it is not.
        grey = cv2.cvtColor(window.astype(np.uint16), cv2.COLOR_BGR2GRAY).astype(np.float32) / 257
        steep = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3))
        allowed = MISFIT + SLOPE * cv2.dilate(steep, np.ones((5, 5), np.uint8))
        rough = cv2.medianBlur((difference > allowed).astype(np.uint8) * 255, 5) > 0
        whole = grow_to_regions(read(frame_path), rough)
        count, parts, stats, _ = cv2.connectedComponentsWithStats(whole.astype(np.uint8), connectivity=8)
        keep = np.isin(parts, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= PATCH])
        found.append(cast(NDArray[np.bool_], keep))
    return found


def elements(odd: list[NDArray[np.bool_]], spots: NDArray[np.float64]) -> list[list[tuple[int, int, int, int, int]]]:
    """Group the misfitting patches into things: patches that sit in the same place on the plate,
    frame after frame, are one moving element seen repeatedly."""
    groups: list[list[tuple[int, int, int, int, int]]] = []
    for index, mask in enumerate(odd):
        count, parts, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for part in range(1, count):
            if stats[part, cv2.CC_STAT_AREA] < PATCH:
                continue
            x = int(stats[part, cv2.CC_STAT_LEFT] + spots[index][0])
            y = int(stats[part, cv2.CC_STAT_TOP] + spots[index][1])
            w, h = int(stats[part, cv2.CC_STAT_WIDTH]), int(stats[part, cv2.CC_STAT_HEIGHT])
            for group in groups:
                gx, gy, gw, gh, _ = group[-1]
                if x < gx + gw and gx < x + w and y < gy + gh and gy < y + h:
                    group.append((x, y, w, h, index))
                    break
            else:
                groups.append([(x, y, w, h, index)])
    return sorted(groups, key=len, reverse=True)


def cut_out(paths: list[Path], odd: list[NDArray[np.bool_]], spots: NDArray[np.float64],
            group: list[tuple[int, int, int, int, int]], name: str) -> None:
    """Write one element as its own picture, taken from the frame where it shows the most of itself."""
    x, y, w, h, index = max(group, key=lambda g: g[2] * g[3])
    frame = read(paths[index])
    left, top = int(round(x - spots[index][0])), int(round(y - spots[index][1]))
    left, top = max(0, min(left, frame.shape[1] - 1)), max(0, min(top, frame.shape[0] - 1))
    w, h = min(w, frame.shape[1] - left), min(h, frame.shape[0] - top)
    if w <= 0 or h <= 0:
        return
    piece = frame[top:top + h, left:left + w]
    mask = odd[index][top:top + h, left:left + w]
    cut = np.dstack([(piece / 257).astype(np.uint8), (mask * 255).astype(np.uint8)])
    cv2.imwrite(str(OUT / name), cut)


def main() -> None:
    paths = frames_in(SHOT)
    first = read(paths[0])
    height, width = first.shape[:2]
    print(f'{SHOT.name}: {len(paths)} frames of {width} x {height}')

    print('  following the camera')
    path = camera_path(paths)
    print(f'  travel: x {path[:, 0].min():+.0f} to {path[:, 0].max():+.0f}, '
          f'y {path[:, 1].min():+.0f} to {path[:, 1].max():+.0f}')

    print('  building the plate every frame agrees on')
    spots = places_of(path)
    plate, seen = build_plate(paths, spots, height, width)
    for pass_number in (1, 2):
        scores = check_plate(paths, spots, plate, height, width)
        print(f'    before pass {pass_number}: typical pixel is {np.median(scores):.2f} codes off, '
              f'worst frame {scores.max():.2f}')
        spots = refine(paths, spots, plate, height, width)
        plate, seen = build_plate(paths, spots, height, width)
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / 'layer-0-plate.png'), (plate / 257).astype(np.uint8))
    print(f'  plate {plate.shape[1]} x {plate.shape[0]}, every pixel seen by at least '
          f'{int(seen[seen > 0].min())} frames, {np.count_nonzero(seen == 0)} never seen')

    scores = check_plate(paths, spots, plate, height, width)
    print(f'  every frame against the plate: typical pixel {np.median(scores):.2f} codes, '
          f'worst frame {scores.max():.2f} (frame {int(scores.argmax())})')
    if np.median(scores) > 2.0:
        raise SystemExit('  the plate does not reproduce its own frames, stopping rather than building on it')

    print('  looking for anything the plate cannot explain')
    odd = misfits(paths, spots, plate, height, width)
    total = np.array([float(np.count_nonzero(m)) / m.size for m in odd])
    print(f'  misfitting pixels per frame: median {np.median(total):.2%}, worst {total.max():.2%} '
          f'(frame {int(total.argmax())}), frames with any: {np.count_nonzero(total > 0)}')
    marked = read(paths[int(total.argmax())]).copy()
    marked[odd[int(total.argmax())]] = np.array([0, 0, 65535], np.uint16)
    cv2.imwrite(str(OUT / 'misfits-worst-frame.png'), (marked / 257).astype(np.uint8))

    print('  cutting out the things that move on their own')
    groups = elements(odd, spots)
    for number, group in enumerate(groups[:8]):
        x, y, w, h, _ = max(group, key=lambda g: g[2] * g[3])
        name = f'layer-{number + 1}-element.png'
        cut_out(paths, odd, spots, group, name)
        print(f'    {name}: {w} x {h} px, seen in {len(group)} frames, from frame {group[0][4]} to {group[-1][4]}, '
              f'at plate column {x}')
    print(f'  {len(groups)} elements in total, {len([g for g in groups if len(g) >= 5])} of them lasting five frames or more')


if __name__ == '__main__':
    main()
