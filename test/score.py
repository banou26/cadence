"""Score an extracted shot from the files on disk alone. One judge, with its blind spots named.

    ./py test/score.py test/out/layers-market-pan

It reads only what extract.py wrote, so it tests the sources and not the run that made them: the
plate, one PNG per drawing with its transparency, and layers.json saying where each sits in each
frame.

THE FIRST VERSION OF THIS FILE COULD NOT RANK ANYTHING, and that is the reason for the shape of this
one. Painting the whole contested envelope in every frame, which is the failure this work exists to
fix in its purest form, beat every real candidate on recomposition, on pixels over 10 codes, on
pixels over 30 and on what it missed, because painting background over identical background is free.
Its one discriminating column, the share of the painted area a reference calls background, falls
whenever you paint LESS for any reason, so dropping a figure altogether scored best of all.

So the leak is split three ways instead, against a reference plate only allowed to speak where it
knows something:

  scenery   painted background OUTSIDE the disagreement envelope: the wagon, the stall, the snow
  drift     painted background inside it that some frame contradicted: where the drawing WAS
  blind     painted where the reference plate itself holds the drawing. Cannot be judged, and
            HIGHER is better, because it is an absorbed figure being carried by a layer

and one column owes nothing to any reference:

  useless   painted pixels this build's OWN plate already reproduces, so painting them changes
            nothing. Painting the whole envelope scores 39% here and a real answer should not.

The reference is reconstruct.py's own settle loop, which masks each frame's own leftovers rather
than a union of them. It is built once per shot and kept under test/out/reference-<shot>/. It is a
REFERENCE AND NOT GROUND TRUTH: it is made of slivers, so it under states a figure, which is exactly
why `blind` exists rather than counting as leak.

Controls that must come out at both ends print above the candidate on every run. If painting
everything does not report most of the frame as scenery, the judge is broken and nothing under it
means anything.
"""
import json
import sys
from pathlib import Path
from typing import Any, NamedTuple, cast

import cv2
import numpy as np
from cv2.typing import MatLike
from numpy.typing import NDArray

from reconstruct import (ROOT, agreement, build_plate, camera_path, crop_to_seen, patch_rim,
                         places_of, read_shot, refine, strangers, tolerance_of, view_of)

SHOTS = ROOT / 'work/shots'
OUT = ROOT / 'test/out'
EDGE = 40
SAME = 3.0            # codes of 255: how close painted sits to background before it counts as leak
WITNESS = 10          # frames that must have seen a reference pixel before it may speak
SETTLE = 4            # times to rebuild the reference plate with each frame's own leftovers out
CONTESTED = 0.90      # share of frames that must agree before a plate pixel is background
WITNESSES = 20
BLOB = 2000

Piece = tuple[NDArray[np.float32], NDArray[np.bool_], int, int]


class Reference(NamedTuple):
    """The background a shot can be held to, and how much of it is worth believing."""
    spots: NDArray[np.float64]
    plate: NDArray[np.uint16]
    seen: NDArray[np.int32]
    sampled: NDArray[np.int32]
    agree: NDArray[np.int32]
    odd: NDArray[np.uint8]


def as_codes(image: MatLike) -> NDArray[np.float32]:
    """Anything 8 or 16 bit, in codes of 255."""
    return cast(NDArray[np.float32], image.astype(np.float32) / (257.0 if image.dtype == np.uint16 else 1.0))


def read_picture(path: Path) -> MatLike:
    picture = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if picture is None:
        raise SystemExit(f'cannot read {path}')
    return picture


def reference_for(shot: str, frames: NDArray[np.uint16]) -> Reference:
    """The background this shot can be held to, built once and kept."""
    folder = OUT / f'reference-{shot}'
    if (folder / 'odd.npz').exists():
        return Reference(*(np.load(folder / f'{name}.npy')
                           for name in ('spots', 'plate', 'seen', 'sampled', 'agree')),
                         odd=np.load(folder / 'odd.npz')['odd'])
    folder.mkdir(parents=True, exist_ok=True)
    spots = places_of(camera_path(frames))
    plate, seen = build_plate(frames, spots)
    for _ in range(2):
        spots = refine(frames, spots, plate)
        plate, seen = build_plate(frames, spots)
    patch_rim(frames, spots, plate, seen)
    plate, seen, spots = crop_to_seen(plate, seen, spots)
    odd = strangers(frames, spots, plate)
    for _ in range(SETTLE):
        plate, seen = build_plate(frames, spots, masks=odd, shape=plate.shape[:2])
        odd = strangers(frames, spots, plate)
    sampled, agree = agreement(frames, spots, plate)
    held = Reference(spots, cast(NDArray[np.uint16], plate), seen, sampled, agree,
                     np.packbits(np.stack(odd), axis=-1))
    for name in ('spots', 'plate', 'seen', 'sampled', 'agree'):
        np.save(folder / f'{name}.npy', getattr(held, name))
    np.savez_compressed(folder / 'odd.npz', odd=held.odd)
    print(f'  built the reference for {shot} and kept it in {folder}')
    return held


def envelope_of(sampled: NDArray[np.int32],
                agree: NDArray[np.int32]) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Where the frames contradict the plate, and the blobs that makes: the layers' whole stage."""
    share = np.where(sampled > 0, agree / np.maximum(sampled, 1), 1.0)
    contradicted = (sampled >= WITNESSES) & (share < CONTESTED)
    closed = cv2.morphologyEx(contradicted.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((9, 9), np.uint8), iterations=3)
    count, parts, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    big = np.isin(parts, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= BLOB])
    return contradicted, big


def interior_holes(plate: NDArray[np.float32]) -> int:
    """Black plate pixels that are not the rim: a hole the frames left, not the edge of the canvas."""
    black = (plate.max(axis=2) == 0).astype(np.uint8)
    padded = cast(NDArray[np.uint8],
                  cv2.copyMakeBorder(black, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1))
    tall, wide = padded.shape[:2]
    _ = cv2.floodFill(padded, np.zeros((tall + 2, wide + 2), np.uint8), (0, 0), 0)
    return int(np.count_nonzero(padded[1:-1, 1:-1]))


def painted_by(out: Path, layers: list[Any]) -> tuple[dict[int, list[Piece]], list[int]]:
    """Every layer's drawings, read once, keyed by the frame they are placed in."""
    pieces: dict[int, list[Piece]] = {}
    used: list[int] = []
    for layer in layers:
        folder = out / f"layer-{int(cast(int, layer['layer']))}"
        loaded: dict[int, tuple[NDArray[np.float32], NDArray[np.bool_]]] = {}
        for path in sorted(folder.glob('state-*.png')):
            picture = read_picture(path)
            loaded[int(path.stem.split('-')[1])] = (as_codes(picture[..., :3]), picture[..., 3] > 0)
        counts = dict.fromkeys(loaded, 0)
        for placement in cast(list[dict[str, Any]], layer['placements']):
            number = int(placement['state'])
            counts[number] += 1
            state, alpha = loaded[number]
            pieces.setdefault(int(placement['frame']), []).append(
                (state, alpha, int(placement['x']), int(placement['y'])))
        used.extend(counts.values())
    return pieces, used


def shares_of(totals: dict[str, int], frames: int, size: int) -> dict[str, float]:
    total = frames * size
    painted = max(totals['painted'], 1)
    return {'painted': round(totals['painted'] / total, 5),
            'scenery': round(totals['scenery'] / total, 5),
            'drift': round(totals['drift'] / total, 5),
            'blind': round(totals['blind'] / total, 5),
            'leak': round((totals['scenery'] + totals['drift']) / painted, 4),
            'useless': round(totals['useless'] / painted, 4)}


def say(name: str, row: dict[str, float]) -> None:
    print(f"  {name:<24} painted {row['painted']:7.3%} | scenery {row['scenery']:7.3%} "
          f"| drift {row['drift']:7.3%} | blind {row['blind']:7.3%} | leak {row['leak']:6.1%} "
          f"| useless {row['useless']:6.1%}")


def main() -> None:
    out = Path(sys.argv[1])
    scene = cast(dict[str, Any], json.loads((out / 'layers.json').read_text()))
    shot = str(scene['shot'])
    _, frames = read_shot(SHOTS / shot)
    height, width = frames.shape[1:3]

    plate = as_codes(read_picture(out / str(cast(dict[str, Any], scene['plate'])['file'])))
    spots = np.array(cast(dict[str, Any], scene['plate'])['at'], float)
    pieces, used = painted_by(out, cast(list[Any], scene['layers']))

    held = reference_for(shot, frames)
    reference = held.plate.astype(np.float32) / 257
    odd = np.unpackbits(held.odd, axis=-1)[:, :, :width].astype(bool)
    contradicted, envelope = envelope_of(held.sampled, held.agree)
    # A plate pixel can only speak about a leak where the frames have CONTRADICTED it, or where it
    # lies outside the envelope. Inside it, where they never do, the plate holds the drawing, and a
    # frame matching it there is a frame showing the drawing, about which nothing can be judged.
    speaks = (held.seen >= WITNESS) & (contradicted | ~envelope)

    arms = ['everything', 'the whole envelope', "the reference's residual", out.name]
    totals: dict[str, dict[str, int]] = {
        arm: {name: 0 for name in ('painted', 'scenery', 'drift', 'blind', 'useless')}
        for arm in arms}
    middles: list[float] = []
    over10: list[float] = []
    over30: list[float] = []
    missed_hit = missed_all = 0
    missed_error: list[float] = []
    for index in range(len(frames)):
        picture = view_of(plate, spots[index][0], spots[index][1], height, width)
        bare = picture.copy()
        painted = np.zeros((height, width), bool)
        for state, alpha, x, y in pieces.get(index, []):
            h, w = state.shape[:2]
            if x < 0 or y < 0 or x + w > width or y + h > height:
                continue
            spot = picture[y:y + h, x:x + w]
            picture[y:y + h, x:x + w] = np.where(alpha[..., None], state, spot)
            painted[y:y + h, x:x + w] |= alpha
        frame = as_codes(frames[index])
        difference = np.abs(picture - frame).max(axis=2)
        inside = difference[EDGE:-EDGE, EDGE:-EDGE]
        middles.append(float(np.median(inside)))
        over10.append(float((inside > 10).mean()))
        over30.append(float((inside > 30).mean()))

        at = held.spots[index]
        window = view_of(reference, at[0], at[1], height, width)
        can = view_of(speaks.astype(np.float32) * 255.0, at[0], at[1], height, width) > 127
        env = view_of(envelope.astype(np.float32) * 255.0, at[0], at[1], height, width) > 127
        matches = np.abs(window - frame).max(axis=2) <= SAME
        idle = np.abs(bare - frame).max(axis=2) <= tolerance_of(bare)
        for arm, mask in zip(arms, [np.ones((height, width), bool), env, odd[index], painted]):
            proven = mask & can & matches
            totals[arm]['painted'] += int(mask.sum())
            totals[arm]['scenery'] += int((proven & ~env).sum())
            totals[arm]['drift'] += int((proven & env).sum())
            totals[arm]['blind'] += int((mask & env & ~can).sum())
            totals[arm]['useless'] += int((mask & idle).sum())

        missed_all += int(odd[index].sum())
        here = odd[index] & ~painted
        missed_hit += int(here.sum())
        if here.any():
            missed_error.append(float(difference[here].mean()))

    rows = {arm: shares_of(totals[arm], len(frames), height * width) for arm in arms}
    report: dict[str, Any] = dict(rows[out.name])
    report.update({
        'name': out.name,
        'layers': len(cast(list[Any], scene['layers'])),
        'states': len(used),
        'used_once': sum(1 for count in used if count == 1),
        'per_state': round(sum(used) / max(len(used), 1), 2),
        'recompose_median': round(float(np.median(middles)), 3),
        'recompose_worst': round(float(np.max(middles)), 3),
        'over10': round(float(np.mean(over10)), 5),
        'over30': round(float(np.mean(over30)), 5),
        'missed': round(missed_hit / max(missed_all, 1), 4),
        'missed_error': round(float(np.mean(missed_error)) if missed_error else 0.0, 2),
        'plate_hole': interior_holes(plate),
    })
    (out / 'scores.json').write_text(json.dumps(report, indent=1))
    print('controls, which must come out at both ends or nothing under them means anything:')
    for arm in arms[:3]:
        say(arm, rows[arm])
    print(f"{report['name']}: {report['layers']} layers, {report['states']} states, "
          f"{report['used_once']} used once, {report['per_state']} placements per state")
    print(f"  recompose   typical {report['recompose_median']:.2f} codes, "
          f"worst {report['recompose_worst']:.2f}, over 10 {report['over10']:.3%}, "
          f"over 30 {report['over30']:.3%}")
    say(out.name, rows[out.name])
    print(f"  missed      {report['missed']:.2%} of what is not background, "
          f"{report['missed_error']:.1f} codes off there")
    print(f"  plate hole  {report['plate_hole']} interior pixels no frame filled")


if __name__ == '__main__':
    main()
