"""Tracks: the compositing motions of a shot, and their continuous form. See DESIGN.md, section 4.1."""

import functools
import math
import weakref
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.interpolate import PchipInterpolator
from torch import Tensor

from . import geometry
from .model import Track

REST = 4
EQUAL = 1e-3
LUMA = (0.2126, 0.7152, 0.0722)
CELL = 4
LEAST = 0.002
SCALES = 20
SUPPORT = 0.001
STRIDES = (1, 2, 4, 8)
COARSE = 24
MOVES = 0.01
POINTS = 1 << 16
MISSES = 5.0
PRIOR = 0.1
REDRAWN = 0.24
SEED = 0.004
ZOOMED = 0.01
CHAIN = 3


def _card(x: Tensor, device: torch.device) -> Tensor:
    """`x` on `device`: from the host through pinned memory, so the host does not wait for what the card has queued."""
    if x.is_cuda or device.type != 'cuda':
        return x.to(device)
    return x.pin_memory().to(device, non_blocking=True)


@functools.cache
def _scale(f: float, x: float, y: float, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor]:
    """The matrix that scales by `f` and then moves by (x, y), and its inverse, made once."""
    m = torch.tensor([[f, 0, x], [0, f, y], [0, 0, 1]], dtype=dtype, device=device)
    return m, torch.linalg.inv(m)


def _corners(size: tuple[int, int]) -> np.ndarray:
    h, w = size
    return np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=np.float64)


def _to_track(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = np.linalg.solve(matrix, np.c_[points, np.ones(len(points))].T).T
    return p[:, :2] / p[:, 2:]


def _from_corners(track_points: np.ndarray, screen_points: np.ndarray) -> np.ndarray:
    rows, rhs = [], []
    for (u, v), (x, y) in zip(track_points, screen_points):
        rows += [[u, v, 1, 0, 0, 0, -x * u, -x * v], [0, 0, 0, u, v, 1, -y * u, -y * v]]
        rhs += [x, y]
    return np.append(np.linalg.solve(np.array(rows), np.array(rhs)), 1).reshape(3, 3)


_KNOWN: dict = {}


def _once(fn):
    """`fn(track)` made once while the track's matrices live and are not written to: keyed by their identity, version,
    model and size, and dropped when the matrices are freed, so nothing outlives its shot. Callers must not write to
    what it returns."""
    def cached(track: Track):
        key = (fn.__name__, id(track.matrices), track.matrices._version, track.model, track.size)
        if key not in _KNOWN:
            weakref.finalize(track.matrices, _KNOWN.pop, key, None)
            _KNOWN[key] = fn(track)
        return _KNOWN[key]
    return cached


@_once
def runs(track: Track) -> list[tuple[int, int]]:
    """The track's holds as (first frame, last frame): consecutive frames whose matrices are equal."""
    seen = [_to_track(m, _corners(track.size)) for m in track.matrices.cpu().numpy()]
    out, first = [], 0
    for n in range(1, len(seen) + 1):
        if n == len(seen) or np.abs(seen[n] - seen[first]).max() > EQUAL:
            out.append((first, n - 1))
            first = n
    return out


@_once
def knots(track: Track) -> tuple[np.ndarray, np.ndarray]:
    """Times and matrices the continuous track passes through.

    A hold of up to `REST` frames gives one knot at its centre time. A longer hold is a rest and gives one knot
    at each end, so the track stays on it; each end is moved in by half the length of the hold beside it beyond
    one frame, so the step into and out of a rest takes as long as the steps beside it.
    """
    matrices = track.matrices.cpu().numpy()
    held = runs(track)
    times, values = [], []
    for k, (first, last) in enumerate(held):
        if last - first + 1 > REST:
            before = min(held[k - 1][1] - held[k - 1][0], REST - 1) if k else 0
            after = min(held[k + 1][1] - held[k + 1][0], REST - 1) if k + 1 < len(held) else 0
            ends = [first + before / 2, last - after / 2]
        else:
            ends = [(first + last) / 2]
        times += ends
        values += [matrices[first]] * len(ends)
    return np.array(times, dtype=np.float64), np.stack(values)


@_once
def _curve(track: Track) -> tuple:
    times, values = knots(track)
    if track.model in ('identity', 'translation'):
        points = values[:, :2, 2]
    else:
        points = np.stack([_to_track(v, _corners(track.size)) for v in values]).reshape(len(times), -1)
    curve = PchipInterpolator(times, points)
    return curve, curve.derivative()


def sample(track: Track, t: float, ends: bool = False) -> Tensor:
    """The track's matrix at time `t` (in source frames), float64, on the track's device.

    A shape preserving cubic through the knots, so a start or a stop does not overshoot. Past its first and
    last knot the track goes on at the speed it has there for as long as the shot's frames are shown (from half
    a frame before the first to half a frame after the last) and holds beyond, so a shot cut in mid motion moves
    up to the cut. With `ends` it holds at its first and last knot instead: no frame of the shot
    shows what moving on would bring in at the edge, so the outputs past the shot's end frames are those frames. On
    a track that moves every frame the result at a whole `t` is the measured matrix. The curve interpolates where the
    four screen corners sit in track coordinates, which is exact for a translation and well behaved for a zoom or a
    perspective.
    """
    (times, values), device = knots(track), track.matrices.device
    if len(times) == 1:
        return _card(torch.from_numpy(values[0].copy()), device)
    inside = float(np.clip(t, times[0], times[-1]))
    curve, slope = _curve(track)
    at = curve(inside)
    if not ends:
        at = at + (float(np.clip(t, -0.5, len(track.matrices) - 0.5)) - inside) * slope(inside)
    if track.model in ('identity', 'translation'):
        m = np.eye(3)
        m[:2, 2] = at
        return _card(torch.from_numpy(m), device)
    return _card(torch.from_numpy(_from_corners(at.reshape(4, 2), _corners(track.size))), device)


def _misses(track: Track) -> float:
    """The median distance (px, on the screen corners) from each inner knot to `sample`'s cubic through the others."""
    times, values = knots(track)
    seen = np.stack([_to_track(v, _corners(track.size)) for v in values]).reshape(len(times), -1)
    out = [np.abs(PchipInterpolator(np.delete(times, k), np.delete(seen, k, 0))(times[k]) - seen[k]).max()
           for k in range(1, len(times) - 1)]
    return float(np.median(out)) if out else 0.0


class Pair(NamedTuple):
    """The candidate motions of one pair: `matrices` (K, 3, 3) map a pixel of its first frame to its place in the
    second (0 is the identity), `support` (K,) the share of the frame each explains decisively, `decisive` (K, h, w)
    the share of each cell (`CELL` x `CELL` points of every other row and column, so 8 x 8 pixels)."""
    matrices: Tensor
    models: list[str]
    support: Tensor
    decisive: Tensor


def _luma(frames: Tensor) -> Tensor:
    w = _card(torch.tensor(LUMA), frames.device).view(1, 3, 1, 1) / 65535
    return (frames.float() * w).sum(1, keepdim=True)


def _levels(frames: Tensor, chunk: int = 16) -> tuple[Tensor, Tensor]:
    """Luma at full resolution (float16) and at half resolution (float32)."""
    full = torch.cat([_luma(frames[i:i + chunk]).half() for i in range(0, len(frames), chunk)])
    return full, torch.cat([F.avg_pool2d(full[i:i + chunk].float(), 2) for i in range(0, len(frames), chunk)])


def _finer(m: Tensor, f: float = 2.0) -> Tensor:
    s, inverse = _scale(f, (f - 1) / 2, (f - 1) / 2, m.dtype, m.device)
    return s @ m @ inverse


def _highpass(y: Tensor) -> Tensor:
    return y - F.avg_pool2d(y, 9, 1, 4, count_include_pad=False)


def _peaks(a: Tensor, b: Tensor, count: int) -> tuple[Tensor, Tensor]:
    """The `count` highest peaks of the phase correlation of `a` and `b` (B, h, w): shifts (B, count, 2) that move
    a pixel of `a` to its place in `b`, and their heights. Shifts past a third of the window are dropped (-1)."""
    h, w = a.shape[-2:]
    win = torch.hann_window(h, periodic=False, device=a.device)[:, None] * torch.hann_window(w, periodic=False, device=a.device)
    fa = torch.fft.rfft2((a - a.mean((-2, -1), keepdim=True)) * win)
    fb = torch.fft.rfft2((b - b.mean((-2, -1), keepdim=True)) * win)
    cross = fb * fa.conj()
    r = torch.fft.irfft2(cross / (cross.abs() + 1e-12), s=(h, w))
    top = r == F.max_pool2d(F.pad(r[:, None], (2, 2, 2, 2), mode='circular'), 5, 1)[:, 0]
    heights, index = torch.where(top, r, -1.0).flatten(1).topk(count)
    ys, xs = index // w, index % w
    batch = torch.arange(len(r), device=r.device)[:, None]

    def at(dy, dx):
        return r[batch, (ys + dy) % h, (xs + dx) % w]

    def vertex(lo, mid, hi):
        return ((lo - hi) / (2 * (lo - 2 * mid + hi)).clamp(max=-1e-9)).clamp(-0.5, 0.5)

    centre = at(0, 0)
    dx = (xs + vertex(at(0, -1), centre, at(0, 1)) + w / 2) % w - w / 2
    dy = (ys + vertex(at(-1, 0), centre, at(1, 0)) + h / 2) % h - h / 2
    far = (dx.abs() > w / 3) | (dy.abs() > h / 3)
    return torch.stack([dx, dy], -1), torch.where(far, -1.0, heights)


def _windows(h: int, w: int) -> list[tuple[slice, slice, int, float]]:
    """Phase correlation windows of a half resolution frame (whole, 7 rows and 7 columns a quarter of it, 3 x 3 tiles
    of half its size, all overlapping), with how many peaks each gives and the least height."""
    out = [(slice(None), slice(None), 4, 0.02)]
    out += [(slice(k * h // 8, k * h // 8 + h // 4), slice(None), 3, 0.03) for k in range(7)]
    out += [(slice(None), slice(k * w // 8, k * w // 8 + w // 4), 3, 0.03) for k in range(7)]
    out += [(slice(i * h // 4, i * h // 4 + h // 2), slice(j * w // 4, j * w // 4 + w // 2), 2, 0.04)
            for i in range(3) for j in range(3)]
    return out


def _translations(a: Tensor, b: Tensor) -> list[list[tuple[float, float, float]]]:
    """Per pair of half resolution lumas (a[i], b[i]): translation seeds (dx, dy, height), full resolution, per window."""
    a, b, windows = _highpass(a)[:, 0], _highpass(b)[:, 0], _windows(*a.shape[-2:])
    found = torch.cat([torch.cat([s, h[..., None]], -1) for s, h in (_peaks(a[:, rows, cols], b[:, rows, cols], count)
                                                                      for rows, cols, count, _ in windows)], 1)
    least = [x for *_, count, x in windows for _ in range(count)]
    return [[(2 * dx, 2 * dy, v) for (dx, dy, v), x in zip(row, least) if v >= x] for row in found.tolist()]


def _sample(image: Tensor, m: Tensor, step: int = 1) -> tuple[Tensor, Tensor]:
    """`image` (B, C, h, w) read at `m` (B, 3, 3) x, bilinear, edge repeated, for every pixel x on every `step`-th
    row and column; and whether the place lies inside."""
    b, _, h, w = image.shape
    ys, xs = torch.meshgrid(torch.arange(0, h, step, device=image.device, dtype=torch.float64),
                            torch.arange(0, w, step, device=image.device, dtype=torch.float64), indexing='ij')
    m = _card(m.to(torch.float64), image.device)[:, :, :, None, None]
    d = m[:, 2, 0] * xs + m[:, 2, 1] * ys + m[:, 2, 2]
    sx = (m[:, 0, 0] * xs + m[:, 0, 1] * ys + m[:, 0, 2]) / d
    sy = (m[:, 1, 0] * xs + m[:, 1, 1] * ys + m[:, 1, 2]) / d
    grid = torch.stack([sx * 2 / (w - 1) - 1, sy * 2 / (h - 1) - 1], -1).float()
    out = F.grid_sample(image, grid, align_corners=True, padding_mode='border')
    return out, (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)


def _zooms(a: Tensor, b: Tensor, scale: float = 2 / 255) -> list[Tensor]:
    """Per pair of half resolution lumas (a[i], b[i]): a zoom seed at full resolution (3, 3): the best zoom about the
    frame centre on a grid of scales 1 percent apart (up to `SCALES` percent) with the translation that follows it,
    aligned on the whole frame at quarter and then half resolution (loss scale `scale`)."""
    qa, qb = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    ha, hb = _highpass(qa), _highpass(qb)
    c = ((qa.shape[-1] - 1) / 2, (qa.shape[-2] - 1) / 2)
    scales = [math.exp(0.01 * k) for k in range(-SCALES, SCALES + 1)]
    zooms = _card(torch.stack([geometry.about(geometry.similarity(k, 0, 0, 0), *c) for k in scales]), qa.device)
    init = []
    for i in range(len(a)):
        moved, _ = _sample(hb[i:i + 1].expand(len(scales), -1, -1, -1), zooms)
        shifts, heights = _peaks(ha[i:i + 1, 0], moved[:, 0], 1)
        best = heights[:, 0].argmax().view(1)
        m = zooms[best][0].clone()
        m[:2, 2] += m[:2, :2] @ shifts[best, 0][0].double()
        init.append(m)
    found = _align(qa, qb, torch.stack(init), torch.ones_like(qa), 'similarity', scale)
    found = _align(a, b, _finer(found), torch.ones_like(a), 'similarity', scale)
    return list(_finer(found).cpu())


def _update(q: Tensor, model: str, size: tuple[int, int]) -> Tensor:
    (h, w), s = size, max(size) / 2
    q = q.double() / s
    d = torch.eye(3, dtype=torch.float64, device=q.device).repeat(len(q), 1, 1)
    d[:, 0, 2], d[:, 1, 2] = q[:, 0], q[:, 1]
    if model == 'similarity':
        d[:, 0, 0], d[:, 1, 1] = 1 + q[:, 2], 1 + q[:, 2]
        d[:, 0, 1], d[:, 1, 0] = -q[:, 3], q[:, 3]
    c, inverse = _scale(s, (w - 1) / 2, (h - 1) / 2, torch.float64, q.device)
    return c @ d @ inverse


def _align(a: Tensor, b: Tensor, m: Tensor, weight: Tensor, model: str, scale: float, iters: int = 10) -> Tensor:
    """Refine `m` (B, 3, 3), mapping a pixel of `a` (B, 1, h, w) to its place in `b`, by Gauss-Newton on at most `POINTS`
    pixels of `weight` (B, 1, h, w), a Geman-McClure loss whose scale falls from 8 to 1 times `scale` and a brightness
    offset (a fade does not pull the motion). Bicubic reads leave a bias of hundredths of a pixel; `_solve` keeps it."""
    (h, w), s = a.shape[-2:], max(a.shape[-2:]) / 2
    stack = torch.cat([b, F.pad(b[..., 2:] - b[..., :-2], (1, 1)) / 2, F.pad(b[..., 2:, :] - b[..., :-2, :], (0, 0, 1, 1)) / 2], 1)
    at = (weight.flatten(1) > 0.05).any(0).nonzero()[:, 0]
    at = at[::max(1, len(at) // POINTS)]
    ys, xs = (at // w).float(), (at % w).float()
    a, weight = a.flatten(1)[:, at], weight.flatten(1)[:, at]
    m = _card(m.to(torch.float64), a.device).clone()
    offset = torch.zeros(len(m), 1, device=a.device)
    for it in range(iters):
        c = scale * 8 ** (1 - it / max(iters - 1, 1))
        mf = m.float()[:, :, :, None]
        d = mf[:, 2, 0] * xs + mf[:, 2, 1] * ys + mf[:, 2, 2]
        sx = (mf[:, 0, 0] * xs + mf[:, 0, 1] * ys + mf[:, 0, 2]) / d
        sy = (mf[:, 1, 0] * xs + mf[:, 1, 1] * ys + mf[:, 1, 2]) / d
        grid = torch.stack([sx * 2 / (w - 1) - 1, sy * 2 / (h - 1) - 1], -1)[:, None]
        bw, bx, by = F.grid_sample(stack, grid, mode='bicubic', align_corners=True,
                                   padding_mode='border')[:, :, 0].unbind(1)
        valid = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        r = bw + offset - a
        wt = valid * weight / (1 + (r / c) ** 2) ** 2
        xn, yn = (sx - (w - 1) / 2) / s, (sy - (h - 1) / 2) / s
        zoom = [bx * xn + by * yn, by * xn - bx * yn] if model == 'similarity' else []
        jac = torch.stack([bx, by] + zoom + [torch.ones_like(bx)], 1)
        wj = jac * wt[:, None]
        hess = (wj @ jac.transpose(1, 2)).double()
        grad = (wj @ r[:, :, None]).double()
        eye = torch.eye(hess.shape[-1], dtype=hess.dtype, device=hess.device)
        hess = hess + eye * (1e-6 * hess.diagonal(0, 1, 2).mean(-1)[:, None, None] + 1e-12)
        step = -torch.linalg.solve_ex(hess, grad)[0][..., 0]
        m = _update(step[:, :-1], model, (h, w)) @ m
        offset = offset + step[:, -1:].float()
    return m


def _readings(a: Tensor, b: Tensor, ms: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Per candidate (K, 3, 3) mapping a pixel of `a` (1, 1, H, W) to its place in `b`, on every other row and column
    of `a`: the interval residual (K, H / 2, W / 2); what `b` shows there (K, 4, H / 2, W / 2): the ends of its 3 x 3
    range, its value and its 3 x 3 mean (bilinear); and whether the place lies inside `b`."""
    b = b.float()
    shown = torch.cat([-F.max_pool2d(-b, 3, 1, 1), F.max_pool2d(b, 3, 1, 1), b, F.avg_pool2d(b, 3, 1, 1, count_include_pad=False)], 1)
    shown, valid = _sample(shown.expand(len(ms), -1, -1, -1), ms, 2)
    a = a[:, 0, ::2, ::2].float()
    return F.relu(shown[:, 0] - a) + F.relu(a - shown[:, 1]), shown, valid


def _cells(x: Tensor) -> Tensor:
    """Sums of `x` (..., h, w) over cells of `CELL` x `CELL` points, spread back over the points."""
    s = F.avg_pool2d(x.reshape(-1, 1, *x.shape[-2:]), CELL, ceil_mode=True, divisor_override=1)
    return F.interpolate(s, scale_factor=CELL, mode='nearest')[..., :x.shape[-2], :x.shape[-1]].reshape(x.shape)


def _energy(r: Tensor, tau: float) -> Tensor:
    """Per candidate (K, h, w): the Geman-McClure energy (scale `tau`) of the interval residuals `r` over the cell of
    each point, plus `tau^2`, so that twice one is a margin grain does not reach; a shift under a pixel costs none."""
    return _cells(r * r / (1 + (r / tau) ** 2)) + tau ** 2


def _told(d: Tensor, tau: float) -> Tensor:
    """Where two readings whose 3 x 3 means differ by `d` are told apart: by over `2 tau` at the point, or over its cell
    in aggregate, the sum of squares over `(2 tau)^2` plus what grain of up to `tau` in both means adds."""
    return (d.abs() > 2 * tau) | (_cells(d * d) > (4 + 2 * CELL ** 2 / 9) * tau ** 2)


def _decisive(r: Tensor, shown: Tensor, valid: Tensor, energy: Tensor, tau: float) -> Tensor:
    """Bool (K, h, w): the points each candidate explains decisively: within `tau` (interval residual `r`) where every
    other one reads inside the frame, fails and reads over `2 tau` away; or, in a cell no point decides (dark paint),
    where it explains 3/4 of the points and each other one reads it inside, is `_told` apart, over twice its `energy`."""
    e = (r <= tau) & valid
    d = shown[:, None, 3] - shown[None, :, 3]
    other = ~torch.eye(len(r), dtype=torch.bool, device=r.device)[:, :, None, None]
    point = e & (~other | (~e[None] & (d.abs() > 2 * tau) & valid[None])).all(1)
    inside = (_cells((~valid).float()) == 0) & (_cells(point.any(0).float()) == 0)
    cell = (~other | (_told(d, tau) & (energy[None] > 2 * energy[:, None]) & inside[None])).all(1)
    return point | (cell & inside & (_cells(e.float()) >= 0.75 * CELL ** 2))


def _dedupe(ms: Tensor, score: list[float], size: tuple[int, int], within: float) -> list[int]:
    """Indices to keep of matrices no closer than `within` px to one with a higher score: 0 first, then by score."""
    shifts = np.stack([_shift(m, size) for m in ms.cpu()])
    near = np.abs(shifts[:, None] - shifts[None]).max(-1) < within
    keep = [0]
    for k in sorted(range(1, len(ms)), key=lambda k: -score[k]):
        if not near[k, keep].any():
            keep.append(k)
    return keep


def _cover(e: Tensor, least: float = LEAST) -> list[int]:
    """Candidates taken greedily from the identity by how many pixels they explain (`e`, K x h x w) that the ones
    already taken do not, while that gain is at least `least` (over 0) of the frame. The steps run on the card and are
    read once: a candidate taken gains nothing more, so a step that takes one again comes after the cover ends."""
    covered, steps = e[0].clone(), []
    for _ in range(len(e) - 1):
        gain = (e & ~covered).float().mean((1, 2))
        best = gain.argmax(0, keepdim=True)
        steps.append(torch.cat([best.double(), gain[best].double()]))
        covered |= e[best][0]
    found = torch.stack(steps).tolist() if steps else []
    end = next((i for i, (_, g) in enumerate(found) if g < least), len(found))
    return sorted([0] + [int(k) for k, _ in found[:end]])


def _pairs(lum: Tensor, half: Tensor, seeds: list[tuple[Tensor, list[str]]], tau: float, rounds: int = 2,
           chunk: int = 8) -> list[Pair]:
    """Per pair, the candidates of `seeds` that add enough to what the others explain (`_cover`) and explain enough
    decisively (luma `lum`, the weakest dropped first), refined `rounds` times on those pixels at half resolution."""
    out = []
    for first in range(0, len(seeds), chunk):
        todo = [[_card(ms, lum.device), list(models)] for ms, models in seeds[first:first + chunk]]
        for it in range(rounds + 1):
            jobs = []
            for i, item in enumerate(todo):
                ms, models = item[:2]
                a, b = lum[first + i:first + i + 1], lum[first + i + 1:first + i + 2]
                r, shown, valid = _readings(a, b, ms)
                energy = _energy(r, tau)
                keep = _cover((r <= tau) & valid & (energy <= 2 * energy.amin(0)))
                while True:
                    at = _card(torch.tensor(keep), lum.device)
                    ms, models = ms[at], [models[k] for k in keep]
                    r, shown, valid, energy = r[at], shown[at], valid[at], energy[at]
                    d = _decisive(r, shown, valid, energy, tau)
                    support = d.float().mean((1, 2)).tolist()
                    weakest = min(range(1, len(support)), key=support.__getitem__, default=0)
                    if not weakest or support[weakest] >= LEAST:
                        break
                    keep = [k for k in range(len(ms)) if k != weakest]
                item[:] = [ms, models, support, d]
                jobs += [(i, k) for k in range(1, len(ms))]
            if it == rounds:
                break
            for model in ('translation', 'similarity'):
                these = [(i, k) for i, k in jobs if todo[i][1][k] == model]
                if not these:
                    continue
                at = _card(torch.tensor([first + i for i, _ in these]), half.device)
                weight = F.max_pool2d(torch.stack([todo[i][3][k] for i, k in these])[:, None].float(), 3, 1, 1)
                init = _finer(torch.stack([todo[i][0][k] for i, k in these]), 0.5)
                found = _finer(_align(half[at], half[at + 1], init, weight, model, tau / 2), 2.0)
                for (i, k), m in zip(these, found):
                    todo[i][0][k] = m
        for ms, models, score, d in todo:
            out.append(Pair(ms.cpu(), models, torch.tensor(score), F.avg_pool2d(d[:, None].float(), CELL)[:, 0].cpu()))
    return out


def _noise(lum: Tensor, half: Tensor, size: tuple[int, int], count: int = 12) -> tuple[float, bool]:
    """The match threshold of the interval test on luma `lum` (`half` at half resolution), and whether the shot steps,
    from `count` couples of consecutive pairs spread over the shot. A pair moves when seeds other than the identity
    explain over `MOVES` of the frame within 4 codes that it does not. The threshold: the median over the pairs that
    move and differ (held pairs of encoded footage copy their pixels) of the 99.5th percentile of the residual under the
    seed that explains each cell best, on pixels whose 5 x 5 neighbourhood all matches within three thresholds, iterated
    twice from 8 codes. The shot steps when in 3 couples one pair moves and the other does not."""
    starts = np.unique(np.linspace(0, max(len(lum) - 3, 0), count).round().astype(int))
    picks = sorted({p for q in starts for p in (q, q + 1) if p < len(lum) - 1})
    moves, rs = {}, []
    for p, (ms, _) in zip(picks, _seeds(half[picks], half[[p + 1 for p in picks]], size)):
        r, _, valid = _readings(lum[p:p + 1], lum[p + 1:p + 2], ms)
        r = torch.where(valid, r, 1.0)
        moves[p] = len(_cover(r <= 4 / 255, MOVES)) > 1
        if moves[p] and not torch.equal(lum[p], lum[p + 1]):
            rs.append(r.gather(0, _cells(r).argmin(0, keepdim=True))[0])
    tau = 8 / 3 / 255
    for _ in range(2):
        per = []
        for r in rs:
            ok = -F.max_pool2d(-(r <= 3 * tau)[None, None].float(), 5, 1, 2)[0, 0] > 0.5
            per.append(float(r[ok].quantile(0.995)) if ok.any() else 3 * tau)
        tau = float(np.median(per)) if per else tau
    return max(tau, 0.25 / 255), sum(moves[q] != moves.get(q + 1, moves[q]) for q in starts) >= 3


def _seeds(a: Tensor, b: Tensor, size: tuple[int, int], most: int = 12,
           chunk: int = 16) -> list[tuple[Tensor, list[str]]]:
    """Per pair of half resolution lumas (a[i], b[i]): the identity, the `most` highest phase correlation peaks and a
    zoom seed (`_zooms`), with their models, at full resolution; of two within 0.6 px the higher peak is kept."""
    eye, out = torch.eye(3, dtype=torch.float64), []
    for i in range(0, len(a), chunk):
        for shifts, zoom in zip(_translations(a[i:i + chunk], b[i:i + chunk]), _zooms(a[i:i + chunk], b[i:i + chunk])):
            ms = torch.stack([eye] + [geometry.translation(dx, dy) for dx, dy, _ in shifts])
            models, score = ['identity'] + ['translation'] * len(shifts), [math.inf] + [v for *_, v in shifts]
            keep = _dedupe(ms, score, size, 0.6)[:most]
            ms, models, score = torch.cat([ms[keep], zoom[None]]), [models[k] for k in keep] + ['similarity'], [score[k] for k in keep] + [-1.0]
            keep = sorted(_dedupe(ms, score, size, 0.6))
            out.append((ms[keep], [models[k] for k in keep]))
    return out


def _shift(m: Tensor, size: tuple[int, int]) -> np.ndarray:
    """Where a pair motion moves the screen corners, as 8 numbers."""
    c = _corners(size)
    p = np.c_[c, np.ones(4)] @ m.numpy().T
    return (p[:, :2] / p[:, 2:] - c).reshape(-1)


def _motion(shift: np.ndarray, size: tuple[int, int]) -> Tensor:
    c = _corners(size)
    return torch.from_numpy(_from_corners(c, c + shift.reshape(4, 2)))


def _fit(moves: dict[int, np.ndarray], q: int, states: dict[int, str] | None = None,
         most: int = 2) -> tuple[np.ndarray, bool]:
    """The motion expected at pair `q` from the chain's moves, and whether it moves on ones there: a least squares curve
    of degree up to 2 through the `most` nearest moves on each side; on one side the line through them when it moves on
    ones between them (consecutive, or only redraws in `states`), else the nearest move."""
    before = sorted(p for p in moves if p < q)[-most:]
    after = sorted(p for p in moves if p > q)[:most]
    near = before + after
    ones = bool(before and after) or len(near) > 1 and all((states or {}).get(p) == REDRAW
                                                          for p in range(near[0], near[-1]) if p not in near)
    if not ones:
        return moves[before[-1] if before else after[0]], False
    coef = np.polyfit(np.array(near, dtype=np.float64), np.stack([moves[p] for p in near]),
                      min(2 if before and after else 1, len(near) - 1))
    return sum(c * q ** k for k, c in enumerate(coef[::-1])), ones


def _spread_cells(region: Tensor, shape: tuple[int, int], f: int) -> Tensor:
    """Cells (h, w) as weights on a grid of `shape`, each cell covering `f` x `f` of its points."""
    weight = F.interpolate(region[None, None].float(), scale_factor=f, mode='nearest')[0, 0]
    return F.pad(weight, (0, shape[1] - weight.shape[1], 0, shape[0] - weight.shape[0]))


def _carry(region: Tensor, m: Tensor, enter: float = 0.0) -> Tensor:
    """Cells of one frame (h, w) moved to the next by the pixel motion `m` (3, 3); `enter` where nothing lands."""
    out, valid = _sample(region[None, None].float(), _finer(torch.linalg.inv(m)[None], 0.5 / CELL))
    return torch.where(valid[0], out[0, 0], enter)


def _vote(a: Tensor, b: Tensor, region: Tensor, m: Tensor, tau: float, base: Tensor | None = None) -> list[float]:
    """The motion `base` (the identity by default) against `m` on the cells `region` of frame `a` (full resolution luma,
    every other row and column), over the pixels the two tell apart (`_told`): the share each explains (interval
    residual within `tau`), the share of those either explains where the value of `base` is the closer (1 where none),
    and the share of `region` that shows texture (a 3 x 3 range over `2 tau`) where `m` reads it inside frame `b`."""
    r, shown, valid = _readings(a, b, torch.stack([torch.eye(3, dtype=torch.float64) if base is None else base, m]))
    weight = _spread_cells(_card(region, a.device), r.shape[-2:], CELL)
    told = weight * _told(shown[0, 3] - shown[1, 3], tau) * valid[1] * valid[0]
    e = ((r <= tau) & valid).float()
    either, x = told * torch.maximum(e[0], e[1]), a[0, 0, ::2, ::2].float()
    closer = ((x - shown[0, 2]).abs() <= (x - shown[1, 2]).abs()).float()
    told, base, own, near, either, shows, area = torch.stack([
        told.sum(), (told * e[0]).sum(), (told * e[1]).sum(), (either * closer).sum(), either.sum(),
        (weight * valid[1] * (shown[1, 1] - shown[1, 0] > 2 * tau)).sum(), weight.sum()]).tolist()
    return [base / max(told, 1e-9), own / max(told, 1e-9), near / either if either else 1.0, shows / max(area, 1e-9)]


def _explains(lum: Tensor, q: int, region: Tensor, ms: Tensor, tau: float) -> Tensor:
    """Per motion of `ms` (K, 3, 3), in one reading of pair `q`: the share of the told pixels of `region` it explains
    against the identity (the second number of `_vote`)."""
    eye = torch.eye(3, dtype=torch.float64)[None]
    r, shown, valid = _readings(lum[q:q + 1], lum[q + 1:q + 2], torch.cat([eye, ms]))
    told = _spread_cells(_card(region, lum.device), r.shape[-2:], CELL) * _told(shown[:1, 3] - shown[1:, 3], tau)
    told = told * valid[1:] * valid[:1]
    return (told * ((r[1:] <= tau) & valid[1:])).sum((1, 2)) / told.sum((1, 2)).clamp(min=1e-9)


HOLD, MOVE, REDRAW = 'hold', 'move', 'redraw'


class Chain(NamedTuple):
    """A track followed over the pairs from one seed. Per pair from its first to its last: `states` (hold, move or
    redraw), `picks` the candidate of each move, `regions` the cells of the pair's first frame that show it."""
    states: dict[int, str]
    picks: dict[int, int]
    regions: dict[int, Tensor]


def _follow(lum: Tensor, pairs: list[Pair], p0: int, k0: int, used: set, tau: float, size: tuple[int, int],
            strict: bool, gap: int = 4, still: int = 8) -> Chain:
    """The chain from candidate `k0` of pair `p0`, forwards then backwards, on the track's region (its decisive cells,
    carried along). At each pair the unused candidate closest to the expected motion (`_fit`), within 1 px plus 5
    percent of it on ones (else 2 px plus 100 percent: steps vary; with `strict` further off only where `_speeds`), is
    voted on that region against the identity (`_vote`): it holds when the identity explains three quarters of the told
    pixels and predicts them no worse, moves when the candidate explains most, else is redrawn, unless a candidate moving
    back against the expected motion explains more (a snap back ends the chain before that pair). It stops after `gap`
    redraws in a row, `still` pairs without a move, or where its region is down to a tenth of the seed's (a sliver
    leaving the frame must not pick up what moves there). It starts and ends with a move, or with redraws that reach the
    end of the shot."""
    eye, moves = torch.eye(3, dtype=torch.float64), {p0: _shift(pairs[p0].matrices[k0], size)}
    states, picks, regions = {p0: MOVE}, {p0: k0}, {p0: pairs[p0].decisive[k0]}
    least = max(1.0, 0.1 * float(pairs[p0].decisive[k0].sum()))
    for step in (1, -1):
        region = _carry(pairs[p0].decisive[k0], pairs[p0].matrices[k0]) if step == 1 else pairs[p0].decisive[k0]
        q, misses, last = p0 + step, 0, p0
        while 0 <= q < len(pairs) and misses < gap and abs(q - last) <= still and float(region.sum()) > least:
            (expected, ones), nearest = _fit(moves, q, states), moves[min(moves, key=lambda p: abs(p - q))]
            tol, wide = 1 + 0.05 * np.abs(expected).max(), 2 + np.abs(expected).max()
            seen = region if step == 1 else _carry(region, torch.linalg.inv(_motion(expected, size)))
            off = {c: np.abs(_shift(pairs[q].matrices[c], size) - expected).max()
                   for c in range(1, len(pairs[q].matrices)) if (q, c) not in used}
            cands = [c for c in sorted(off, key=off.get)[:1] if off[c] < (tol if ones or strict else wide)
                     or strict and _speeds(lum, q, seen, pairs[q].matrices[c], expected, nearest, tol, tau)]
            m = pairs[q].matrices[cands[0]] if cands else _motion(expected, size)
            vote = _vote(lum[q:q + 1], lum[q + 1:q + 2], seen, m, tau)
            held = vote[2] >= 0.5 and vote[0] >= 0.75
            if held:
                states[q], motion, misses = HOLD, eye, 0
            elif cands and vote[1] >= 0.5:
                states[q], picks[q], motion, misses, last = MOVE, cands[0], m, 0, q
                moves[q] = _shift(motion, size)
            else:
                back = [c for c in range(1, len(pairs[q].matrices))
                        if _shift(pairs[q].matrices[c], size) @ expected < -0.5 * expected @ expected]
                if back and _explains(lum, q, seen, pairs[q].matrices[back], tau).max() >= max(0.5, vote[1]):
                    break
                states[q], motion = REDRAW, _motion(expected, size)
                misses += 1
            if step == -1:
                region = _carry(region, torch.linalg.inv(motion))
            if q in picks:
                region = torch.maximum(region * 0.9, pairs[q].decisive[picks[q]])
            regions[q] = region
            if step == 1:
                region = _carry(region, motion)
            q += step
    for down, edge in ((True, len(pairs) - 1), (False, 0)):
        cut = sorted(states, reverse=down)[:[states[q] for q in sorted(states, reverse=down)].index(MOVE)]
        for q in cut if cut and (cut[0] != edge or any(states[q] != REDRAW for q in cut)) else []:
            del states[q]
    return Chain(dict(sorted(states.items())), picks, regions)


def _speeds(lum: Tensor, q: int, region: Tensor, m: Tensor, expected: np.ndarray, nearest: np.ndarray, tol: float,
            tau: float) -> bool:
    """Whether `m` is the move `nearest` (a `_shift`) at another speed, a quarter of it or more along it (a stop is no
    change of speed: ep-a190's 100 px slide did not slow to the drift of the whole frame) and within `tol` across it (a
    drawing redrawn aside is none either), that the frames on the cells `region` of pair `q` prefer to the trend
    `expected`: the trend is the closer on under a third of the told pixels either explains, and a tenth of the region
    shows texture (on ep-a381's soft ground a few pixels preferred a piece of a zoom to the trend)."""
    d = _shift(m, tuple(lum.shape[-2:]))
    along = d @ nearest / max(nearest @ nearest, 1e-9)
    if along < 0.25 or np.abs(d - along * nearest).max() >= tol:
        return False
    v = _vote(lum[q:q + 1], lum[q + 1:q + 2], region, m, tau, _motion(expected, tuple(lum.shape[-2:])))
    return v[2] < 1 / 3 and v[3] >= 0.1


def _agree(a: Chain, b: Chain, pairs: list[Pair], size: tuple[int, int], gap: int = 10) -> bool:
    """Whether two chains follow one track: their moves agree within 1 px plus 5 percent on 80 percent of the pairs
    where both move, or the first move of the later one lies on the line of the earlier one's moves (`_fit`, within
    2 px plus 10 percent where either moves on ones, else plus the motion: a drawing that steps does not continue a
    pan), `gap` pairs apart at most."""
    ma = {q: _shift(pairs[q].matrices[k], size) for q, k in a.picks.items()}
    mb = {q: _shift(pairs[q].matrices[k], size) for q, k in b.picks.items()}
    both = set(ma) & set(mb)
    if both:
        return np.mean([np.abs(ma[q] - mb[q]).max() < 1 + 0.05 * np.abs(ma[q]).max() for q in both]) >= 0.8
    first, later = (ma, mb) if min(ma) < min(mb) else (mb, ma)
    if min(later) - max(first) > gap:
        return False
    q = min(later)
    expected, ones = _fit(first, q)
    return np.abs(later[q] - expected).max() < 2 + (0.1 if ones or q + 1 in later else 1.0) * np.abs(expected).max()


def _join(a: Chain, b: Chain) -> Chain:
    """Two chains as one, `a`'s states first; pairs between them are redraws."""
    states = {q: REDRAW for q in range(min(*a.states, *b.states), max(*a.states, *b.states) + 1)} | b.states | a.states
    picks = {q: (a.picks if q in a.picks else b.picks)[q] for q, st in states.items() if st == MOVE}
    return Chain(states, picks, b.regions | a.regions)


def _merge(chains: list[Chain], pairs: list[Pair], size: tuple[int, int]) -> list[Chain]:
    """Chains that follow one track (`_agree`) joined (`_join`), the stronger first."""
    out = list(chains)
    for i in range(len(out) - 1, -1, -1):
        for j in range(len(out) - 1, i, -1):
            if _agree(out[i], out[j], pairs, size):
                out[i] = _join(out[i], out.pop(j))
    return out


def _chains(lum: Tensor, pairs: list[Pair], tau: float, size: tuple[int, int], strict: bool,
            moves: int = CHAIN) -> list[Chain]:
    """The chains of the shot, the strongest seeds first; a candidate a chain moves with is not used again. A chain
    needs `moves` moves, and more moves than redraws (what moves only where the drawing changes is not a track).
    `strict` is for a shot linked on consecutive frames that does not step: no frame of its pairs is judged later, and a
    track on ones there may change speed by 15 px from one pair to the next (a tilt easing out)."""
    used, out = set(), []
    for _, p, k in sorted(((float(s), p, k) for p, pr in enumerate(pairs) for k, s in enumerate(pr.support)
                           if k and float(s) >= SEED), reverse=True):
        if (p, k) in used:
            continue
        chain = _follow(lum, pairs, p, k, used, tau, size, strict)
        used.add((p, k))
        if len(chain.picks) >= moves and len(chain.picks) > list(chain.states.values()).count(REDRAW):
            used.update(chain.picks.items())
            out.append(chain)
    return _merge(out, pairs, size)


def _owned(lum: Tensor, pairs: list[Pair], chain: Chain, q: int, others: list[Tensor], tau: float,
           size: tuple[int, int]) -> float:
    """Of the pixels where the 3 x 3 means of the track's reading and the identity's are over `2 tau` apart, the share
    its reading explains among those neither the identity (where it moves) nor the motions `others` of the other
    tracks explain. Its reading: the identity where it holds, its pick where it moves, else its trend (`_fit`)."""
    state = chain.states[q]
    own = pairs[q].matrices[chain.picks[q]] if state == MOVE else _motion(
        _fit({p: _shift(pairs[p].matrices[k], size) for p, k in chain.picks.items()}, q)[0], size)
    r, shown, valid = _readings(lum[q:q + 1], lum[q + 1:q + 2], torch.stack([own, pairs[q].matrices[0]] + others))
    told = ((shown[0, 3] - shown[1, 3]).abs() > 2 * tau) & valid[0] & valid[1]
    e = (r <= tau) & valid
    mine, claimed = (e[1], e[2:].any(0)) if state == HOLD else (e[0], e[1:].any(0))
    return float((told & mine).sum() / (told & (mine | ~claimed)).sum().clamp(min=1))


def _rigid(lum: Tensor, pairs: list[Pair], chain: Chain, others: list[list[Tensor]], tau: float,
           size: tuple[int, int], ratio: float = 0.8) -> bool:
    """Whether a chain that holds somewhere steps rigidly: the median of `_owned` over its steps (moves and redraws) is
    at least `ratio` times the median over its holds. A chain that never holds is rigid."""
    share = {q: _owned(lum, pairs, chain, q, others[q], tau, size) for q in chain.states}
    held = [x for q, x in share.items() if chain.states[q] == HOLD]
    steps = [x for q, x in share.items() if chain.states[q] != HOLD]
    return not held or float(np.median(steps)) >= ratio * float(np.median(held))


def _measure(frames: Tensor, qs: list[int], init: list[Tensor], regions: list[Tensor], model: str, tau: float,
             chunk: int = 4, span: list[int] | None = None) -> list[Tensor]:
    """The motions from frame q to q + span (1 by default) for q in `qs`, refined at full resolution from `init` on the
    cells `regions` (weighted by them), with the threshold `tau` as the loss scale."""
    span, out, (h, w) = span or [1] * len(qs), [], frames.shape[-2:]
    for i in range(0, len(qs), chunk):
        a = _luma(torch.stack([frames[q] for q in qs[i:i + chunk]]))
        b = _luma(torch.stack([frames[q + s] for q, s in zip(qs[i:i + chunk], span[i:i + chunk])]))
        weight = torch.stack([_spread_cells(_card(x, frames.device), (h, w), 2 * CELL) for x in regions[i:i + chunk]])[:, None]
        out += list(_align(a, b, torch.stack(init[i:i + chunk]), weight, model, tau, 6).cpu())
    return out


def _refined(lum: Tensor, q: int, region: Tensor, m: Tensor, model: str, tau: float) -> Tensor:
    """`m` refined on the cells `region` of pair `q` (luma `lum`) at half resolution, as `_pairs` refines."""
    a, b = F.avg_pool2d(lum[q:q + 2].float(), 2).split(1)
    weight = _spread_cells(_card(region, lum.device), a.shape[-2:], CELL)[None, None]
    return _finer(_align(a, b, _finer(m[None], 0.5), weight, model, tau / 2), 2.0)[0].cpu()


def _judge(lum: Tensor, q: int, region: Tensor, m: Tensor, expected: np.ndarray, seen: float, tau: float,
           size: tuple[int, int]) -> str | None:
    """How the track goes on at pair `q` (luma `lum`), voted on its cells `region` (`_vote`): None where it holds or `m`
    does not explain most told pixels, decided first (a guessed `m` that carries a held region out of the frame does
    not hide it); REDRAW, at `expected`, where the region shows under 0.85 `seen` of texture inside the frame (hidden,
    or leaving it); MOVE by `m` within a pixel of `expected` or where the frames prefer it (closer on two thirds of the
    told pixels), else REDRAW: a measure the frames hardly tell from the trend is not trusted."""
    a, b = lum[q:q + 1], lum[q + 1:q + 2]
    vote, off = _vote(a, b, region, m, tau), np.abs(_shift(m, size) - expected).max()
    if vote[2] >= 0.5 and vote[0] >= 0.75 or vote[1] < 0.5:
        return None
    if vote[3] < 0.85 * seen:
        return REDRAW
    return MOVE if off <= 1 or _vote(a, b, region, m, tau, _motion(expected, size))[2] < 1 / 3 else REDRAW


def _free(full: Tensor, a: int, b: int, others: list[Tensor], tau: float) -> Tensor:
    """Bool (H / 2, W / 2): the points of frame `a` with texture (a 3 x 3 range over `2 tau`) that the identity does not
    explain to frame `b` (interval residual within `tau`) and no motion of a track of `others` (matrices per frame)
    explains to a neighbouring frame (within `2 tau` where it reads inside: a drawing redrawn at one of them)."""
    x = full[a:a + 1, :, ::2, ::2].float()
    r, _, valid = _readings(full[a:a + 1], full[b:b + 1], torch.eye(3, dtype=torch.float64)[None])
    free = ((F.max_pool2d(x, 3, 1, 1) + F.max_pool2d(-x, 3, 1, 1))[0, 0] > 2 * tau) & ~((r[0] <= tau) & valid[0])
    for e in [e for e in (a - 1, a + 1) if others and 0 <= e < len(full)]:
        r, _, valid = _readings(full[a:a + 1], full[e:e + 1],
                                torch.stack([m[e].cpu() @ torch.linalg.inv(m[a].cpu()) for m in others]))
        free = free & ~((r <= 2 * tau) & valid).any(0)
    return free


def _search(full: Tensor, a: int, b: int, start: Tensor, region: Tensor, others: list[Tensor], model: str, tau: float,
            least: int = 2000) -> tuple[np.ndarray, Tensor] | None:
    """The motion (a `_shift`) from frame `a` to frame `b` of the `_free` points of the cells `region` of frame `a`, with
    those points' share of each cell, found without trusting the pixel motion `start`: the least robust difference at
    quarter resolution over shifts after it within 3 px plus its own (from standing still to twice as far), refined on
    `model` at half and full resolution. None where the frames cannot tell: under `least` points (8000 pixels) are free,
    the least is on the window's edge (refined from there, a step past it gave a wrong one that every part agreed on),
    three parts of the points (along their wider spread) do not agree within half a pixel plus 2 percent, or it lies
    over a pixel from `start` and the frames do not prefer it (`_vote`: of the pixels that tell the two apart, `start`
    is the closer on a third or more; on stripes along the motion nothing tells them apart)."""
    size = tuple(full.shape[-2:])
    cells = _spread_cells(_card(region, full.device), ((size[0] + 1) // 2, (size[1] + 1) // 2), CELL)
    free = _free(full, a, b, others, tau) & (cells > 0.5)
    ys, xs = free.nonzero(as_tuple=True)
    if len(ys) < least:
        return None
    s, start = _shift(start, size), _card(start, full.device)
    reach = math.ceil((3 + np.abs(s).max()) / 4)
    qa, qb = F.avg_pool2d(full[[a, b]].float(), 4)[:, 0]
    (h, w), at = qa.shape, slice(None, None, max(1, len(ys) // 16384))
    x, y = 2 * xs[at].double() + 0.5, 2 * ys[at].double() + 0.5
    d = start[2, 0] * x + start[2, 1] * y + start[2, 2]
    sx, sy = (start[0, 0] * x + start[0, 1] * y + start[0, 2]) / d, (start[1, 0] * x + start[1, 1] * y + start[1, 2]) / d
    px, py = ((x - 1.5) / 4).round().long().clamp(0, w - 1), ((y - 1.5) / 4).round().long().clamp(0, h - 1)
    grid = torch.tensor([(i, j) for j in range(-reach, reach + 1) for i in range(-reach, reach + 1)], device=full.device)

    def cost(shifts: Tensor) -> Tensor:
        gx, gy = ((sx - 1.5) / 4).round().long() + shifts[:, :1], ((sy - 1.5) / 4).round().long() + shifts[:, 1:]
        inside = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
        diff = qb[gy.clamp(0, h - 1), gx.clamp(0, w - 1)] - qa[py, px]
        mean = (inside * diff * diff / (1 + (diff / (2 * tau)) ** 2)).sum(1) / inside.sum(1).clamp(min=1)
        return torch.where(inside.sum(1) >= len(px) / 2, mean, torch.inf)
    best = int(torch.cat([cost(shifts) for shifts in grid.split(512)]).argmin())
    order = (ys if ys.float().std() >= xs.float().std() else xs).argsort()
    parts = [free] + [torch.zeros_like(free).index_put_((ys[p], xs[p]), torch.tensor(True, device=full.device))
                      for p in order.tensor_split(3)]
    weight = F.interpolate(torch.stack(parts)[:, None].float(), scale_factor=2)[..., :size[0], :size[1]]
    m = (_card(geometry.translation(*(4 * grid[best]).tolist()), full.device) @ start)[None].repeat(4, 1, 1)
    for f in (2, 1):
        ab = F.avg_pool2d(full[[a, b]].float(), f).expand(-1, 4, -1, -1).transpose(0, 1)
        m = _finer(_align(ab[:, :1], ab[:, 1:], _finer(m, 1 / f), F.max_pool2d(weight, f), model, tau / f), f)
    found, cells = [_shift(x, size) for x in m.cpu()], F.avg_pool2d(free[None, None].float(), CELL)[0, 0].cpu()
    agree = max(np.abs(x - y).max() for x in found[1:] for y in found[1:]) <= 0.5 + 0.02 * np.abs(found[0]).max()
    if not agree or grid[best].abs().max() == reach or np.abs(found[0] - s).max() > 1 and _vote(
            full[a:a + 1], full[b:b + 1], cells, m[0].cpu(), tau, start.cpu())[2] >= 1 / 3:
        return None
    return found[0], cells


def _motions(frames: Tensor, full: Tensor, chain: Chain, pairs: list[Pair], tau: float,
             stride: int, others: list[Tensor] = ()) -> tuple[list[Tensor], dict[int, str], str, dict[int, Tensor]]:
    """Per pair of consecutive frames, the track's motion and state, and the cells of its first frame that show it: the
    chain's pairs, `stride` frames apart, spread over the frames they span along the curve through its moves (`_fit`);
    the frames of a redraw moving over a pixel a frame judged one by one (on consecutive frames only past the chain's
    first and last move, where nothing measured them: shot 243's trees were given the last move, 2.5 and 5.7 px short;
    nearest a move first); a chain that starts or ends on ones extended frame by frame while the frames say it moves or
    is hidden, on its region less what the identity explains decisively against the trend (a drawing held in front,
    that the region slides under, does not hold it). A frame judged is measured from its trend (past the moves refined
    first at half resolution, `_refined`, where that moves it 2 px at most: at full resolution grain fixed to the screen
    held ep-a92's dark wall back; a refinement that went further left a region of 13 cells for another plane, ep-a33) and
    voted on (`_judge` on luma `full`; hidden where its region shows less texture than its moves and its 8 nearest moves
    do); where that is not a move within a pixel of the trend it is searched (`_search` from the trend) on what neither
    the identity nor a moving track of `others` (matrices per frame, solved before) explains, in its region and what the
    trend brought into the frame since: a step the search finds is a move, elsewhere the guess stays. On consecutive
    frames a move on ones over 1 px plus 5 percent off the curve through the moves around it, that holds under half the
    cells its nearest move holds (`_holds`), is a redraw at the candidate within that tolerance of the curve that holds
    the most of its cells (the parts of its drawing that held). A redraw takes the trend of the moves around it, past
    them its own. The model is similarity when most moves are, else translation, every motion on it."""
    size = tuple(frames.shape[-2:])
    models = [pairs[q].models[k] for q, k in chain.picks.items()]
    model = 'similarity' if 2 * models.count('similarity') > len(models) else 'translation'
    coarse = {q: _shift(pairs[q].matrices[k], size) for q, k in chain.picks.items()}
    marks, kept = dict(chain.states), {}
    for q in [q for q in sorted(chain.picks) if stride == 1 and HOLD not in (marks.get(q - 1, HOLD), marks.get(q + 1, HOLD))]:
        curve = _fit({p: v for p, v in coarse.items() if p != q}, q)[0]
        tol, near = 1 + 0.05 * np.abs(curve).max(), min((p for p in coarse if p != q), key=lambda p: abs(p - q))
        if np.abs(coarse[q] - curve).max() <= tol or 2 * _holds(full, q, chain.regions[q], pairs[q].matrices[
                chain.picks[q]], tau) >= _holds(full, near, chain.regions[near], pairs[near].matrices[chain.picks[near]], tau):
            continue
        del coarse[q]
        marks[q] = REDRAW
        held = max([(_holds(full, q, chain.regions[q], m, tau), _shift(m, size)) for m in pairs[q].matrices[1:]
                    if np.abs(_shift(m, size) - curve).max() <= tol], key=lambda x: x[0], default=(0, None))
        if held[0] > 0:
            kept[q] = held[1]
    span, first, last = range(min(chain.states), max(chain.states) + 1), min(coarse), max(coarse)
    steps = [np.zeros(8) if marks[c] == HOLD else coarse[c] if c in coarse else kept.get(c, _fit(coarse, c)[0])
             if first < c < last else coarse[first if c < first else last] for c in span]
    spread, states, regions = {}, {}, {}
    for q in range(len(frames) - 1):
        c = min(q // stride, len(pairs) - 1)
        if c not in marks:
            continue
        x = (q + 0.5) / stride - 0.5
        states[q], spread[q] = marks[c], (_fit(coarse, x)[0] if c in coarse and stride > 1 else steps[c - span[0]]) / stride
        if q % stride == 0 and q < stride * len(pairs) and c in chain.regions:
            regions[q] = chain.regions[c]
        elif q - 1 in regions:
            regions[q] = _carry(regions[q - 1], _motion(spread[q - 1], size))
    moves, shares = {q: spread[q] for q in states if states[q] == MOVE}, {}

    def seen(near: list[int]) -> float:
        for p in set(near) - set(shares):
            shares[p] = _vote(full[p:p + 1], full[p + 1:p + 2], regions[p], _motion(moves[p], size), tau)[3]
        return float(np.median([shares[p] for p in near]))
    every = seen(list(moves)[::max(1, len(moves) // 8)])

    def judge(q: int, region: Tensor, texture: float) -> tuple:
        expected = _fit(moves, q, most=4)[0]
        init = _motion(expected, size)
        near = init if min(moves) < q < max(moves) else _refined(full, q, region, init, model, tau)
        m = _measure(frames, [q], [near if np.abs(_shift(near, size) - expected).max() <= 2 else init], [region], model, tau)[0]
        state, move = _judge(full, q, region, m, expected, texture, tau, size), _shift(m, size)
        if state == MOVE and np.abs(move - expected).max() <= 1:
            return state, move, expected, region
        found = _search(full, q, q + 1, _motion(expected, size), wide.get(q, region),
                        [o for o in others if not torch.equal(o[q], o[q + 1])], model, tau)
        return (state, move, expected, region) if found is None else (MOVE, found[0], expected, found[1])
    wide = {}
    left = [q for q in states if states[q] == REDRAW and np.abs(spread[q]).max() >= 1
            and (stride > 1 or not min(moves) < q < max(moves))]
    while left:
        q = min(left, key=lambda q: min(abs(q - p) for p in moves))
        left.remove(q)
        state, move, _, _ = judge(q, regions[q], every)
        if state == MOVE:
            states[q], moves[q] = MOVE, move
    for step in (-1, 1):
        q = (min(states) if step == -1 else max(states)) + step
        ones = q - step in moves and _fit(moves, q, states)[1]
        while ones and 0 <= q < len(frames) - 1:
            trend = _motion(_fit(moves, q, most=4)[0], size)
            r, shown, valid = _readings(full[q:q + 1], full[q + 1:q + 2],
                                        torch.stack([torch.eye(3, dtype=torch.float64), trend]))
            held = 1 - F.avg_pool2d(_decisive(r, shown, valid, _energy(r, tau), tau)[:1].float(), CELL)[0].cpu()
            trend = torch.linalg.matrix_power(trend, step)
            wide[q] = _carry(wide.get(q - step, regions[q - step]), trend, 1.0) * held
            state, move, spread[q], region = judge(q, _carry(regions[q - step], trend) * held,
                                                   min(every, seen(sorted(moves, key=lambda p: abs(p - q))[:8])))
            if state is None:
                break
            states[q], regions[q] = state, region
            if state == MOVE:
                moves[q] = move
            q += step
    inferred = {q: kept[q] if q in kept else _fit(moves, q)[0] if min(moves) < q < max(moves) else spread[q]
                for q in states if states[q] == REDRAW}
    return [torch.from_numpy(_project(_motion((moves | inferred)[q], size).numpy(), model, size)) if q in moves or
            q in inferred else torch.eye(3, dtype=torch.float64) for q in range(len(frames) - 1)], states, model, regions


def _solve(frames: Tensor, full: Tensor, chain: Chain, pairs: list[Pair], tau: float, stride: int,
           others: list[Tensor] = (), baselines: tuple[int, ...] = (1, 2, 4)) -> tuple[list[Tensor], str, dict[int, str], dict[int, Tensor]]:
    """The track's matrix at every frame, one per run of held frames: the least correction (linear in where the corners
    land) to its pair motions (`_motions`) that fits motions measured on its region between frames `baselines` apart
    within its span where it is not redrawn (within 1 px plus 5 percent of the chained ones), its pair motions where it
    is redrawn and, weighed `PRIOR`, where it moves (so nothing unmeasured zigzags). The first frame's is the identity.
    With its model and the states and regions of `_motions` (`others` as there)."""
    size = tuple(frames.shape[-2:])
    motions, states, model, regions = _motions(frames, full, chain, pairs, tau, stride, others)
    count = len(motions) + 1
    run = np.cumsum([0] + [states.get(q, HOLD) != HOLD for q in range(count - 1)])
    chained = [torch.eye(3, dtype=torch.float64)]
    for m in motions:
        chained.append(m @ chained[-1])
    measured = [(q, q + 1, m, 1.0 if states[q] == REDRAW else PRIOR) for q, m in enumerate(motions)
                if states.get(q, HOLD) != HOLD]
    todo = [(n, n + b) for b in baselines for n in range(count - b) if run[n] != run[n + b] and n in regions
            and all(states.get(q) in (HOLD, MOVE) for q in range(n, n + b))]
    if todo:
        init = [chained[e] @ torch.linalg.inv(chained[n]) for n, e in todo]
        found = _measure(frames, [n for n, _ in todo], init, [regions[n] for n, _ in todo], model, tau,
                         span=[e - n for n, e in todo])
        measured += [(n, e, m, 1.0) for (n, e), m, m0 in zip(todo, found, init)
                     if np.abs(_shift(m, size) - _shift(m0, size)).max() < 1 + 0.05 * np.abs(_shift(m0, size)).max()]
    u, runs_ = _corners(size), int(run[-1]) + 1
    guess = np.stack([_to_track(np.linalg.inv(chained[n].numpy()), u) for n in np.searchsorted(run, range(runs_))])
    rows = np.zeros((8 * len(measured), 8 * runs_))
    for i, (n, e, m, w) in enumerate(measured):
        rows[8 * i:8 * i + 8, 8 * run[e]:8 * run[e] + 8] += w * np.eye(8)
        rows[8 * i:8 * i + 8, 8 * run[n]:8 * run[n] + 8] -= w * np.kron(np.eye(4), m.numpy()[:2, :2])
    rhs = np.concatenate([w * np.tile(m.numpy()[:2, 2], 4) for *_, m, w in measured] or [np.zeros(0)]) - rows @ guess.ravel()
    x = guess + np.concatenate([np.zeros(8), np.linalg.lstsq(rows[:, 8:], rhs, rcond=None)[0]]).reshape(runs_, 4, 2)
    return [torch.from_numpy(_project(_from_corners(u, x[run[n]]), model, size)) for n in range(count)], model, states, regions


def _strict(full: Tensor, q: int, m: Tensor, tau: float) -> tuple[Tensor, Tensor, Tensor]:
    """For the motion `m` of pair `q`, per point of frame q (every other row and column): whether it shows texture (a
    3 x 3 range over `2 tau`) and reads inside frame q + 1, whether it passes the interval test, and whether its luma
    lies over `tau` outside what frame q + 1 shows within a quarter pixel of the read."""
    near = torch.stack([geometry.translation(dx, dy) @ m for dx in (-0.25, 0, 0.25) for dy in (-0.25, 0, 0.25)])
    r, shown, valid = _readings(full[q:q + 1], full[q + 1:q + 2], near)
    a = full[q:q + 1, :, ::2, ::2].float()
    texture = (F.max_pool2d(a, 3, 1, 1) + F.max_pool2d(-a, 3, 1, 1))[0, 0] > 2 * tau
    off = (shown[:, 2].amin(0) - a[0, 0] > tau) | (a[0, 0] - shown[:, 2].amax(0) > tau)
    return valid.all(0) & texture, r[4] <= tau, off


def _holds(full: Tensor, q: int, region: Tensor, m: Tensor, tau: float) -> float:
    """How many cells of `region` (weighted) the motion `m` of pair `q` reproduces (`_strict`): cells half of whose
    points show texture, of which a tenth at most fail the interval test or lie off what frame q + 1 shows."""
    seen, passed, off = _strict(full, q, m, tau)
    n = _cells(seen.float())
    held = (n >= CELL ** 2 / 2) & (_cells((seen & (off | ~passed)).float()) <= 0.1 * n)
    return float((_spread_cells(_card(region, full.device), seen.shape, CELL) * held).sum()) / CELL ** 2


def _redrawn(full: Tensor, matrices: list[Tensor], states: dict[int, str], regions: dict[int, Tensor], tau: float,
             most: int = 16) -> float:
    """How much of its content a track's steps do not reproduce: over up to `most` measured moves, the median share of
    its region's points with texture that pass the interval test (as a retraced drawing does) and lie off what the next
    frame shows (`_strict`)."""
    qs = [q for q in states if states[q] == MOVE and q in regions]
    shares = []
    for q in qs[::max(1, len(qs) // most)]:
        seen, passed, off = _strict(full, q, matrices[q + 1] @ torch.linalg.inv(matrices[q]), tau)
        w = _spread_cells(_card(regions[q], full.device), seen.shape, CELL) * seen * passed
        shares.append(float((w * off).sum() / w.sum().clamp(min=1e-9)))
    return float(np.median(shares)) if shares else 0.0


def _zoomed(full: Tensor, matrices: list[Tensor], states: dict[int, str], regions: dict[int, Tensor], tau: float,
            most: int = 8) -> float:
    """How far from 1 the scale of a similarity refined on a track's region from its move lies, at the median over up to
    `most` measured moves: a translation fits a piece of a zoom whose seed a figure held in front pins to scale 1."""
    qs = [q for q in states if states[q] == MOVE and q in regions]
    out = []
    for q in qs[::max(1, len(qs) // most)]:
        m = _refined(full, q, regions[q], matrices[q + 1] @ torch.linalg.inv(matrices[q]), 'similarity', tau)
        out.append(abs(float(torch.linalg.det(m[:2, :2])) ** 0.5 - 1))
    return float(np.median(out)) if out else 0.0


def _project(m: np.ndarray, model: str, size: tuple[int, int]) -> np.ndarray:
    """The matrix of the model closest to `m` on where they put the screen corners."""
    u = _corners(size)
    p = np.c_[u, np.ones(4)] @ m.T
    x = p[:, :2] / p[:, 2:]
    out = np.eye(3)
    if model == 'translation':
        out[:2, 2] = (x - u).mean(0)
        return out
    rows = np.zeros((8, 4))
    rows[0::2] = np.c_[u[:, 0], -u[:, 1], np.ones(4), np.zeros(4)]
    rows[1::2] = np.c_[u[:, 1], u[:, 0], np.zeros(4), np.ones(4)]
    a, b, tx, ty = np.linalg.lstsq(rows, x.reshape(-1), rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty], [0, 0, 1]])


class Candidates(NamedTuple):
    """The first stage of `estimate` (`candidates`): luma at full resolution, the match threshold, whether the shot
    steps, the stride of the frames it links and the candidate motions of each pair of them."""
    full: Tensor
    tau: float
    stepped: bool
    stride: int
    pairs: list[Pair]


def candidates(frames: Tensor) -> Candidates:
    """The first stage of `estimate` on `frames` (two or more)."""
    size = tuple(frames.shape[-2:])
    full, half = _levels(frames)
    tau, stepped = _noise(full, half, size)
    stride = 1 if stepped else max(s for s in STRIDES if s == 1 or (len(frames) - 1) // s >= COARSE)
    low = half[::stride]
    return Candidates(full, tau, stepped, stride, _pairs(full[::stride], low, _seeds(low[:-1], low[1:], size), tau))


def _support(pairs: list[Pair], picks: dict[int, int]) -> float:
    """A chain's support: the supports of its candidates `picks[p]` of pairs `p`, summed exactly over the number of
    pairs, so fewer or weaker picks never give more. A moving track's support is this alone; `reach` bounds it."""
    return math.fsum(float(pairs[p].support[k]) for p, k in picks.items()) / len(pairs)


def reach(first: Candidates) -> float:
    """The most support a moving track `estimate` finds from `first` can have: `_support` of the strongest candidate
    other than the identity of every pair. A chain picks one such candidate a pair at most and no pair changes after
    `candidates`; what lets a track's support count anything else must change this in the same commit."""
    return _support(first.pairs, {p: 1 + int(pr.support[1:].argmax()) for p, pr in enumerate(first.pairs)
                                  if len(pr.support) > 1})


def estimate(frames: Tensor, first: Candidates | None = None) -> list[Track]:
    """Every compositing motion of a shot. See DESIGN.md, section 4.1.

    `frames` (N, 3, H, W) `uint16` on the GPU. Returns the identity track and every track followed over at least
    `CHAIN` rigid moves (so a shot of `CHAIN` frames or fewer has none), linked on frames `STRIDES` apart unless the shot
    steps or is short, whose steps are rigid (`_rigid`) and reproduce its content (`_redrawn`), whose knots predict each
    other (`_misses`), that is no translation of a piece of a zoom (`_zoomed`) and whose mean decisive share is at least
    `SUPPORT`, the largest support first. Two tracks that move alike (`_alike`) are one, their chains joined and solved
    again. A track's matrix at the first frame is the identity; where it holds its matrices are exactly equal. Where its
    content is redrawn or hidden, its motion is inferred from its moves or the parts of it that held, never taken from
    whatever else moved; a step it does not measure as a move within a pixel of its trend is searched on what neither the
    identity nor the tracks found before explain. The identity's support leaves out the pairs where a moving track
    holds on its own region. `first` is the frames' `candidates`, when made already.
    """
    count, size, device = len(frames), tuple(frames.shape[-2:]), frames.device
    still = torch.eye(3, dtype=torch.float64, device=device).repeat(count, 1, 1)
    if count < 2:
        return [Track(still, 'identity', size, 0.0)]
    full, tau, stepped, stride, pairs = first or candidates(frames)
    lum = full[::stride]
    held, chains, kept = np.zeros(len(pairs), dtype=bool), _chains(lum, pairs, tau, size, stride == 1 and not stepped), []
    solved = lambda chain, others: _kept(frames, full, chain, pairs, tau, stride, [t.matrices.cpu() for *_, t in others])
    for chain in chains:
        others = [[pairs[q].matrices[c.picks[q]] for c in chains if c is not chain and q in c.picks] for q in range(len(pairs))]
        if _support(pairs, chain.picks) >= SUPPORT and _rigid(lum, pairs, chain, others, tau, size):
            kept += [k for k in [solved(chain, kept)] if k]
    for i in range(len(kept) - 1, -1, -1):
        for j in range(len(kept) - 1, i, -1):
            if _alike(kept[i][1], kept[j][1], size):
                joined = solved(_join(kept[i][0], kept[j][0]), [k for n, k in enumerate(kept) if n not in (i, j)])
                if joined:
                    kept[i] = joined
                    kept.pop(j)
    for chain, matrices, _ in kept:
        held |= np.array([q in chain.regions and torch.equal(matrices[stride * q], matrices[stride * q + stride])
                          for q in range(len(pairs))])
    identity = float(np.mean([0.0 if held[p] else float(pr.support[0]) for p, pr in enumerate(pairs)]))
    return sorted([Track(still, 'identity', size, identity)] + [t for *_, t in kept], key=lambda t: -t.support)


def _kept(frames: Tensor, full: Tensor, chain: Chain, pairs: list[Pair], tau: float, stride: int,
          done: list[Tensor]) -> tuple[Chain, list[Tensor], Track] | None:
    """`chain` solved (`_solve`, after the tracks `done`) as a track, with its matrices; None where its knots do not
    predict each other, it does not reproduce its content or it is a translation of a piece of a zoom."""
    matrices, model, states, regions = _solve(frames, full, chain, pairs, tau, stride, done)
    track = Track(torch.stack(matrices).to(frames.device), model, tuple(frames.shape[-2:]), _support(pairs, chain.picks))
    if (_misses(track) > MISSES or _redrawn(full, matrices, states, regions, tau) > REDRAWN
            or model == 'translation' and _zoomed(full, matrices, states, regions, tau) > ZOOMED):
        return None
    return chain, matrices, track


def _alike(a: list[Tensor], b: list[Tensor], size: tuple[int, int]) -> bool:
    """Whether two solved tracks (matrices per frame) are one motion the linking split: on 80 percent of the frames
    where both move (at least `CHAIN`) their steps lie within 1 px plus 5 percent of each other, as `_agree` asks of
    two chains, and so do their whole motions over each run of frames where both move, so that two planes a pixel a
    frame apart part."""
    pa, pb = (np.stack([_shift(m, size) for m in ms]) for ms in (a, b))
    sa, sb = np.diff(pa, axis=0), np.diff(pb, axis=0)
    moves = (np.abs(sa).max(-1) > EQUAL) & (np.abs(sb).max(-1) > EQUAL)
    if moves.sum() < CHAIN or np.mean(np.abs(sa - sb).max(-1)[moves] < 1 + 0.05 * np.abs(sa).max(-1)[moves]) < 0.8:
        return False
    run = np.cumsum(np.r_[0, ~moves])
    for at in (np.flatnonzero(run == r) for r in np.unique(run[:-1][moves])):
        da, db = pa[at[-1]] - pa[at[0]], pb[at[-1]] - pb[at[0]]
        if np.abs(da - db).max() >= 1 + 0.05 * np.abs(da).max():
            return False
    return True
