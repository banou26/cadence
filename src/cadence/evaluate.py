"""Scores of converter outputs against exact truth or against what the source proves. See DESIGN.md, section 4.5."""

import math
from itertools import islice
from typing import Callable, Iterable

import torch
from torch import Tensor

from . import geometry, render
from . import tracks as tracks_
from .io import to_float
from .model import Track

CODES = (4, 12, 24)
WORST = 5


def _image(x: Tensor) -> Tensor:
    return x if x.is_floating_point() else to_float(x)


def _psnr(mse: float) -> float:
    return 10 * math.log10(1 / max(mse, 1e-10))


def error(predicted: Tensor, truth: Tensor, mask: Tensor | None = None) -> dict:
    """How far `predicted` is from `truth` (3, H, W), over the pixels of the bool `mask` (H, W), or all of them.

    `over4`, `over12`, `over24` count the pixels whose largest channel difference is over that many codes (1 code
    is 1/255); `mean` is the mean absolute difference in codes; `psnr` is in dB, 100 at most; `pixels` is how
    many pixels were judged.
    """
    d = (_image(predicted) - _image(truth)).abs() * 255
    if mask is not None:
        d = d[:, mask]
    worst = d.amax(0)
    pixels = worst.numel()
    mse = float((d / 255).square().mean()) if pixels else 0.0
    return {f'over{c}': int((worst > c).sum()) for c in CODES} | {
        'mean': float(d.mean()) if pixels else 0.0,
        'psnr': _psnr(mse),
        'pixels': pixels,
    }


def _total(scores: list[dict]) -> dict:
    pixels = sum(s['pixels'] for s in scores)
    share = [s['pixels'] / max(pixels, 1) for s in scores]
    mse = sum(w * 10 ** (-s['psnr'] / 10) for w, s in zip(share, scores))
    return {f'over{c}': sum(s[f'over{c}'] for s in scores) for c in CODES} | {
        'mean': sum(w * s['mean'] for w, s in zip(share, scores)),
        'psnr': _psnr(mse),
        'pixels': pixels,
    }


def _summary(scores: list[dict], key: str) -> dict:
    ranked = sorted(scores, key=lambda s: (s['over12'], s['over4'], s['mean']), reverse=True)
    return {'total': _total(scores), 'worst': [s[key] for s in ranked[:WORST]], key + 's': scores}


def against_truth(shot, outputs: Iterable[Tensor]) -> dict:
    """A synthetic shot's exact output frames (`shot.truth`) against the converter's outputs in output order.

    The truth stops at the last source frame, so only the first `len(shot.truth)` outputs are compared; fewer is an
    error. Returns the score of every frame, their total and `worst`, the frames with the most pixels over 12 codes
    first.
    """
    pairs = zip(islice(outputs, len(shot.truth)), shot.truth, strict=True)
    scores = [error(o, t) | {'frame': k} for k, (o, t) in enumerate(pairs)]
    return _summary(scores, 'frame')


def noise(frames: Tensor, tracks: list[Track]) -> float:
    """The shot's noise threshold in [0, 1] units, at least 1 code.

    Twice the robust spread (1.4826 median absolute deviation) of the difference between each frame and the frame
    before it moved by the track with the most support, the median over pairs.
    """
    track = max(tracks, key=lambda t: t.support)
    spreads = []
    for n in range(len(frames) - 1):
        a = _image(frames[n + 1])
        b, valid = geometry.warp(_image(frames[n]), track.matrices[n] @ torch.linalg.inv(track.matrices[n + 1]))
        d = (a - b)[:, valid].flatten()
        spreads.append(float(1.4826 * (d - d.median()).abs().median()))
    spreads = sorted(spreads) or [0.0]
    return max(2 * spreads[len(spreads) // 2], 1 / 255)


def held(after: Tensor, before: Tensor, tracks: list[Track], n: int, m: int, tau: float) -> Tensor:
    """Bool (H, W): the pixels of `after` (frame `m`) that `before` (frame `n`) shows under one of the tracks.

    A pixel holds under a track when its position in frame `n` lies within the outer pixel centres and it passes
    the interval test there, widened by `tau`.
    """
    a, b = _image(after), _image(before)
    out = torch.zeros(a.shape[-2:], dtype=torch.bool, device=a.device)
    for track in tracks:
        reading = track.matrices[n] @ torch.linalg.inv(track.matrices[m])
        r, _ = geometry.interval_residual(a, b, reading)
        out |= render.shows(reading, tuple(a.shape[-2:]), a.device) & (r <= tau)
    return out


def _on_matrices(tracks: list[Track], n: int) -> bool:
    return all(torch.allclose(tracks_.sample(t, n), t.matrices[n], atol=1e-6) for t in tracks)


def held_pairs(frames: Tensor, tracks: list[Track], predict: Callable[[int], Tensor]) -> dict:
    """Held pair prediction: `predict(n)` (frame `n` rendered at `t = n + 1`) against frame `n + 1`.

    Judged only where frame `n + 1` holds what frame `n` shows under one of the tracks, with the shot's noise
    threshold, and only on the pairs where every track sits on its measured matrix at `n + 1`; the others (a
    stepped track's holds and steps, where frame `n + 1` is not what the converter should show at `n + 1`) are
    listed as `moved`. Returns that threshold in codes, the judged share of all pixels, the total, every judged
    pair's score with its judged share, and `worst`, the pairs with the most pixels over 12 codes first.
    """
    tau = noise(frames, tracks)
    scores, moved = [], []
    for n in range(len(frames) - 1):
        if not _on_matrices(tracks, n + 1):
            moved.append(n)
            continue
        mask = held(frames[n + 1], frames[n], tracks, n, n + 1, tau)
        scores.append(error(predict(n), frames[n + 1], mask) | {'pair': n, 'judged': float(mask.float().mean())})
    out = _summary(scores, 'pair')
    judged = sum(s['judged'] for s in scores) / max(len(frames) - 1, 1)
    return out | {'noise': tau * 255, 'judged': judged, 'moved': moved}


def identity(frames: Tensor, tracks: list[Track], layers: render.Layers | None = None) -> dict:
    """The output at each whole `t = n` (`render.at`) against source frame `n`.

    Judged on the frames where every track the render uses sits on its measured matrix; the others (inside the
    holds of a stepped track, which the render moves on purpose) are listed as `moved`.
    """
    used = tracks if layers is not None else [t for t in [render.dominant(tracks)] if t is not None]
    scores, moved = [], []
    for n in range(len(frames)):
        if _on_matrices(used, n):
            scores.append(error(render.at(frames, tracks, n, n, layers), frames[n]) | {'frame': n})
        else:
            moved.append(n)
    return _summary(scores, 'frame') | {'moved': moved}


def dropped(frames: Tensor, estimate: Callable[[Tensor], list[Track]],
            convert_at: Callable[[Tensor, list[Track], float], Tensor]) -> dict:
    """The dropped frame holdout, which scores the track interpolation.

    Tracks are estimated on the even frames only, and `convert_at(even frames, their tracks, t)` renders each odd
    frame at its instant `t = j + 0.5` in even frame units. It is compared with the odd frame where that frame holds
    what the even frame before it shows, judged as in `held_pairs` with tracks estimated on all frames, and odd
    frames where those tracks are off their measured matrices are listed as `moved`.
    """
    full = estimate(frames)
    even = frames[0::2]
    tracks = estimate(even)
    tau = noise(frames, full)
    count = (len(frames) - 1) // 2
    scores, moved = [], []
    for j in range(count):
        if not _on_matrices(full, 2 * j + 1):
            moved.append(2 * j + 1)
            continue
        mask = held(frames[2 * j + 1], frames[2 * j], full, 2 * j, 2 * j + 1, tau)
        predicted = convert_at(even, tracks, j + 0.5)
        scores.append(error(predicted, frames[2 * j + 1], mask) | {'frame': 2 * j + 1, 'judged': float(mask.float().mean())})
    out = _summary(scores, 'frame')
    return out | {'noise': tau * 255, 'judged': sum(s['judged'] for s in scores) / max(count, 1), 'moved': moved}
