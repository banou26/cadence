"""Tracks: the compositing motions of a shot, and their continuous form. See DESIGN.md, section 4.1."""

import functools
from typing import NamedTuple

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import torch
import torch.nn.functional as F
from scipy.interpolate import PchipInterpolator
from torch import Tensor

from . import geometry
from .model import Track

REST = 4
EQUAL = 1e-3
LUMA = (0.2126, 0.7152, 0.0722)
MODELS = ('identity', 'translation', 'similarity', 'homography')
CELL = 8
SUPPORT = 0.001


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


def runs(track: Track) -> list[tuple[int, int]]:
    """The track's holds as (first frame, last frame): consecutive frames whose matrices are equal."""
    corners = _corners(track.size)
    seen = [_to_track(m, corners) for m in track.matrices.cpu().numpy()]
    out, first = [], 0
    for n in range(1, len(seen) + 1):
        if n == len(seen) or np.abs(seen[n] - seen[first]).max() > EQUAL:
            out.append((first, n - 1))
            first = n
    return out


def knots(track: Track) -> tuple[np.ndarray, np.ndarray]:
    """Times and matrices the continuous track passes through.

    A hold of up to `REST` frames gives one knot at its centre time. A longer hold is a rest and gives
    one at each end, so the track stays on it.
    """
    matrices = track.matrices.cpu().numpy()
    times, values = [], []
    for first, last in runs(track):
        ends = [first, last] if last - first + 1 > REST else [(first + last) / 2]
        times += ends
        values += [matrices[first]] * len(ends)
    return np.array(times, dtype=np.float64), np.stack(values)


def sample(track: Track, t: float) -> Tensor:
    """The track's matrix at time `t` (in source frames), float64, on the track's device.

    A shape preserving cubic through the knots, so a start or a stop does not overshoot. Before the
    first knot and after the last the track holds still. On a track that moves every frame the result
    at a whole `t` is the measured matrix. The curve interpolates where the four screen corners sit in
    track coordinates, which is exact for a translation and well behaved for a zoom or a perspective.
    """
    times, values = knots(track)
    device = track.matrices.device
    if len(times) == 1 or t <= times[0]:
        return torch.from_numpy(values[0]).to(device)
    if t >= times[-1]:
        return torch.from_numpy(values[-1]).to(device)
    if track.model in ('identity', 'translation'):
        offset = PchipInterpolator(times, values[:, :2, 2])(t)
        m = np.eye(3)
        m[:2, 2] = offset
        return torch.from_numpy(m).to(device)
    screen = _corners(track.size)
    seen = np.stack([_to_track(v, screen) for v in values])
    at = PchipInterpolator(times, seen.reshape(len(times), -1))(t).reshape(4, 2)
    return torch.from_numpy(_from_corners(at, screen)).to(device)


class Pair(NamedTuple):
    """The candidate motions of one consecutive pair and the pixels each explains decisively.

    `matrices` (K, 3, 3) map a pixel of frame n to its position in frame n + 1; candidate 0 is the identity.
    `decisive` (K, h, w) is the share of each `CELL` x `CELL` cell that follows the candidate and no other.
    """
    matrices: Tensor
    models: list[str]
    support: Tensor
    decisive: Tensor


def _luma(frames: Tensor) -> Tensor:
    w = torch.tensor(LUMA, device=frames.device).view(1, 3, 1, 1) / 65535
    return (frames.float() * w).sum(1, keepdim=True)


def _levels(frames: Tensor, chunk: int = 16) -> tuple[Tensor, Tensor]:
    half, quarter = [], []
    for i in range(0, len(frames), chunk):
        y = F.avg_pool2d(_luma(frames[i:i + chunk]), 2)
        half.append(y)
        quarter.append(F.avg_pool2d(y, 2))
    return torch.cat(half), torch.cat(quarter)


def _finer(m: Tensor, f: float = 2.0) -> Tensor:
    s = torch.tensor([[f, 0, (f - 1) / 2], [0, f, (f - 1) / 2], [0, 0, 1]], dtype=m.dtype, device=m.device)
    return s @ m @ torch.linalg.inv(s)


def _spread(m1: Tensor, m2: Tensor, size: tuple[int, int]) -> Tensor:
    """Largest distance in pixels between where two matrices (..., 3, 3) put the screen corners."""
    h, w = size
    c = torch.tensor([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], dtype=m1.dtype, device=m1.device)
    p1 = c @ m1.transpose(-1, -2)
    p2 = c @ m2.transpose(-1, -2)
    return (p1[..., :2] / p1[..., 2:] - p2[..., :2] / p2[..., 2:]).norm(dim=-1).amax(-1)


def _peaks(a: Tensor, b: Tensor, count: int) -> tuple[Tensor, Tensor]:
    h, w = a.shape[-2:]
    win = torch.hann_window(h, periodic=False, device=a.device)[:, None] * torch.hann_window(w, periodic=False, device=a.device)
    fa = torch.fft.rfft2((a - a.mean((-2, -1), keepdim=True)) * win)
    fb = torch.fft.rfft2((b - b.mean((-2, -1), keepdim=True)) * win)
    cross = fb * fa.conj()
    r = torch.fft.irfft2(cross / (cross.abs() + 1e-12), s=(h, w))
    top = r == F.max_pool2d(r[:, None], 5, 1, 2)[:, 0]
    heights, index = torch.where(top, r, -1.0).flatten(1).topk(count)
    ys, xs = index // w, index % w
    batch = torch.arange(len(r), device=r.device)[:, None]

    def at(dy, dx):
        return r[batch, (ys + dy) % h, (xs + dx) % w]

    def vertex(lo, mid, hi):
        return ((lo - hi) / (2 * (lo - 2 * mid + hi)).clamp(max=-1e-9)).clamp(-0.5, 0.5)

    centre = at(0, 0)
    dx = xs + vertex(at(0, -1), centre, at(0, 1))
    dy = ys + vertex(at(-1, 0), centre, at(1, 0))
    dx = (dx + w / 2) % w - w / 2
    dy = (dy + h / 2) % h - h / 2
    return torch.stack([dx, dy], -1), heights


def _windows(h: int, w: int, device) -> Tensor:
    """Weights (10, 1, h, w): the whole frame, then the 3 x 3 overlapping tiles of `_shifts`."""
    out = torch.zeros(10, 1, h, w, device=device)
    out[0] = 1
    for i in range(3):
        for j in range(3):
            out[1 + 3 * i + j, :, i * h // 4:i * h // 4 + h // 2, j * w // 4:j * w // 4 + w // 2] = 1
    return out


def _shifts(quarter: Tensor) -> tuple[Tensor, Tensor]:
    """Phase correlation peaks of every consecutive pair: 4 over the whole frame, then 2 on each of the 3 x 3
    overlapping tiles, in the order of `_windows`."""
    hp = quarter - F.avg_pool2d(quarter, 9, 1, 4, count_include_pad=False)
    a, b = hp[:-1, 0], hp[1:, 0]
    h, w = a.shape[-2:]
    shifts, heights = _peaks(a, b, 4)
    out_s, out_h = [shifts], [torch.where(heights >= 0.025, heights, -1.0)]
    for i in range(3):
        for j in range(3):
            y0, x0 = i * h // 4, j * w // 4
            s, v = _peaks(a[:, y0:y0 + h // 2, x0:x0 + w // 2], b[:, y0:y0 + h // 2, x0:x0 + w // 2], 2)
            out_s.append(s)
            out_h.append(torch.where(v >= 0.05, v, -1.0))
    return torch.cat(out_s, 1), torch.cat(out_h, 1)


def _jacobian(bx: Tensor, by: Tensor, xn: Tensor, yn: Tensor, model: str) -> list[Tensor]:
    if model == 'translation':
        return [bx, by]
    radial = bx * xn + by * yn
    if model == 'similarity':
        return [bx, by, radial, by * xn - bx * yn]
    return [bx * xn, bx * yn, bx, by * xn, by * yn, by, -radial * xn, -radial * yn]


def _update(q: Tensor, model: str, size: tuple[int, int]) -> Tensor:
    h, w = size
    s = max(h, w) / 2
    hm = torch.zeros(len(q), 8, dtype=torch.float64, device=q.device)
    q = q.double() / s
    if model == 'translation':
        hm[:, 2], hm[:, 5] = q[:, 0], q[:, 1]
    elif model == 'similarity':
        hm[:, 2], hm[:, 5] = q[:, 0], q[:, 1]
        hm[:, 0], hm[:, 4] = q[:, 2], q[:, 2]
        hm[:, 1], hm[:, 3] = -q[:, 3], q[:, 3]
    else:
        hm = q
    d = torch.cat([hm, torch.zeros_like(hm[:, :1])], 1).reshape(-1, 3, 3) + torch.eye(3, dtype=hm.dtype, device=hm.device)
    c = torch.tensor([[s, 0, (w - 1) / 2], [0, s, (h - 1) / 2], [0, 0, 1]], dtype=hm.dtype, device=hm.device)
    return c @ d @ torch.linalg.inv(c)


def _align(a: Tensor, b: Tensor, m: Tensor, model: str, iters: int = 8, weight: Tensor | None = None,
           floor: float = 1 / 255) -> tuple[Tensor, Tensor]:
    """Refine `m` (B, 3, 3), which maps a pixel of `a` (B, 1, h, w) to its position in `b`, by robust Gauss-Newton.

    Returns the refined matrices and the share of `a`'s pixels that agree under them (summed robust weights).
    """
    bsz, _, h, w = a.shape
    s = max(h, w) / 2
    gx = F.pad(b[..., 2:] - b[..., :-2], (1, 1)) / 2
    gy = F.pad(b[..., 2:, :] - b[..., :-2, :], (0, 0, 1, 1)) / 2
    stack = torch.cat([b, gx, gy], 1)
    ys, xs = torch.meshgrid(torch.arange(h, device=a.device, dtype=torch.float32),
                            torch.arange(w, device=a.device, dtype=torch.float32), indexing='ij')
    m = m.to(torch.float64).clone()
    agree = torch.zeros(bsz, device=a.device)
    for it in range(iters):
        mf = m.float()[:, :, :, None, None]
        d = mf[:, 2, 0] * xs + mf[:, 2, 1] * ys + mf[:, 2, 2]
        sx = (mf[:, 0, 0] * xs + mf[:, 0, 1] * ys + mf[:, 0, 2]) / d
        sy = (mf[:, 1, 0] * xs + mf[:, 1, 1] * ys + mf[:, 1, 2]) / d
        grid = torch.stack([sx * 2 / (w - 1) - 1, sy * 2 / (h - 1) - 1], -1)
        bw, bx, by = F.grid_sample(stack, grid, align_corners=True, padding_mode='border').unbind(1)
        valid = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        if weight is not None:
            valid = valid & (weight[:, 0] > 0)
        r = bw - a[:, 0]
        rv = torch.where(valid, r.abs(), torch.nan).flatten(1)[:, ::7]
        c = (0.85 ** it * 2.4 / 0.3186 * rv.nanquantile(0.25, 1)).nan_to_num(floor).clamp(min=floor)[:, None, None]
        wt = valid / (1 + (r / c) ** 2) ** 2
        if weight is not None:
            wt = wt * weight[:, 0]
        agree = wt.flatten(1).sum(1) / (h * w)
        jac = torch.stack(_jacobian(bx, by, (sx - (w - 1) / 2) / s, (sy - (h - 1) / 2) / s, model), 1).flatten(2)
        wj = jac * wt.flatten(1)[:, None]
        hess = (wj @ jac.transpose(1, 2)).double()
        grad = (wj @ r.flatten(1)[:, :, None]).double()
        eye = torch.eye(hess.shape[-1], dtype=hess.dtype, device=hess.device)
        step = -torch.linalg.solve(hess + 1e-6 * eye * (hess.diagonal(0, 1, 2).mean(-1)[:, None, None] + 1e-12), grad)[..., 0]
        m = _update(step, model, (h, w)) @ m
    return m, agree


def _batched(fn, items: int, chunk: int):
    out = [fn(i, min(i + chunk, items)) for i in range(0, items, chunk)]
    return [torch.cat(parts) for parts in zip(*out)]


def _dedupe(ms: Tensor, score: Tensor, size: tuple[int, int], within: float, most: int = 64) -> list[int]:
    ms, score = ms.cpu(), score.cpu()
    near = (_spread(ms[:, None], ms[None], size) < within).numpy()
    chosen = []
    for k in torch.argsort(score, descending=True).tolist():
        if len(chosen) < most and not near[k, chosen].any():
            chosen.append(k)
    return sorted(chosen)


def _aligned(a: Tensor, b: Tensor, pair: Tensor, ms: Tensor, model: str, iters: int, window: Tensor,
             chunk: int = 32) -> Tensor:
    windows = _windows(*a.shape[-2:], a.device)

    def run(i, j):
        return _align(a[pair[i:j]], b[pair[i:j]], ms[i:j], model, iters, windows[window[i:j]])[:1]
    return _batched(run, len(ms), chunk)[0]


def _candidates(half: Tensor, quarter: Tensor, most: int = 8) -> list[tuple[Tensor, list[str], Tensor]]:
    """Per pair: candidate matrices at full resolution (identity first), their models and peak heights."""
    n = len(half) - 1
    qsize, hsize = tuple(quarter.shape[-2:]), tuple(half.shape[-2:])
    shifts, heights = _shifts(quarter)
    eye = torch.eye(3, dtype=torch.float64, device=half.device)
    tile = [0] * 5 + [1 + k // 2 for k in range(18)]
    pair, ms, hs, window = [], [], [], []
    for p in range(n):
        init = eye.repeat(len(shifts[p]) + 1, 1, 1)
        init[1:, 0, 2] = shifts[p, :, 0].double()
        init[1:, 1, 2] = shifts[p, :, 1].double()
        score = torch.cat([heights.new_zeros(1), heights[p]])
        for k in _dedupe(init, score, qsize, 0.3, most):
            if float(score[k]) >= 0:
                pair.append(p)
                ms.append(init[k])
                hs.append(float(score[k]))
                window.append(tile[k])
    pair, window = torch.tensor(pair, device=half.device), torch.tensor(window, device=half.device)
    hs = torch.tensor(hs)
    ms = _aligned(quarter[:-1], quarter[1:], pair, torch.stack(ms), 'translation', 6, window)
    ms = _aligned(half[:-1], half[1:], pair, _finer(ms), 'translation', 6, window)
    out, seeds = [], []
    for p in range(n):
        idx = (pair == p).nonzero()[:, 0].cpu()
        idx = idx[torch.argsort(hs[idx], descending=True)]
        cand = torch.cat([eye[None], ms[idx]])
        keep = _dedupe(cand, torch.cat([torch.ones(1) * 2, hs[idx]]), hsize, 0.5)
        out.append((cand[keep], ['identity'] + ['translation'] * (len(keep) - 1), torch.cat([torch.ones(1) * 2, hs[idx]])[keep]))
        seeds += [(p, cand[k]) for k in keep[:3]]
        seeds += [(p, geometry.about(geometry.similarity(z, 0.0, 0, 0, eye.device), (hsize[1] - 1) / 2,
                                     (hsize[0] - 1) / 2)) for z in (0.96, 1.04)]
    at = torch.tensor([p for p, _ in seeds], device=half.device)
    whole = torch.zeros_like(at)
    sims = _aligned(quarter[:-1], quarter[1:], at, _finer(torch.stack([m for _, m in seeds]), 0.5), 'similarity', 25,
                    whole)
    sims = _aligned(half[:-1], half[1:], at, _finer(sims), 'similarity', 8, whole)
    for (p, _), m in zip(seeds, sims):
        cand, models, score = out[p]
        if float(_spread(cand, m[None], hsize).min()) >= 0.5:
            out[p] = (torch.cat([cand, m[None]]), models + ['similarity'], torch.cat([score, torch.zeros(1)]))
    return [(_finer(cand), models, score) for cand, models, score in out]


def _noise(frames: Tensor, candidates) -> float:
    """The noise of the shot: per pair, the robust spread of the difference under the candidate that explains
    it best (the smallest spread), the median over pairs. Read on every fourth row and column."""
    sigmas = []
    for p, (ms, _, _) in enumerate(candidates):
        a = frames[p, :, ::4, ::4].float() / 65535
        b = frames[p + 1].float() / 65535
        sub = torch.tensor([[4, 0, 0], [0, 4, 0], [0, 0, 1]], dtype=ms.dtype, device=ms.device)
        best = np.inf
        for m in ms:
            bw, valid = geometry.sample(b, m @ sub, tuple(a.shape[-2:]))
            d = (a - bw)[:, valid]
            d = (d - d.median(1, keepdim=True).values).abs()
            best = min(best, float(d.quantile(0.25, 1).mean() / 0.3186)) if d.shape[1] < 2 ** 24 else best
        sigmas.append(best)
    return float(np.median(sigmas))


def _decide(frames: Tensor, candidates, tau: float, least: float) -> list[Pair]:
    """Per pair, the candidates that each explain enough pixels no other candidate explains.

    A pixel is explained by a candidate when the interval test passes within `tau`; a pixel the candidate moves
    out of the frame is not. Candidates are taken greedily by how many pixels they add to what the identity and
    the candidates already taken explain, so near duplicates drop out, then any whose decisive share is under
    `least` is dropped.
    """
    pairs = []
    for p, (ms, models, _) in enumerate(candidates):
        a = frames[p].float() / 65535
        b = frames[p + 1].float() / 65535
        explained = []
        for m in ms:
            r, valid = geometry.interval_residual(a, b, m)
            explained.append((r <= tau) & valid)
        explained = torch.stack(explained)
        alive, covered = [0], explained[0].clone()
        while len(alive) < len(ms):
            rest = [k for k in range(len(ms)) if k not in alive]
            gain = (explained[rest] & ~covered).float().mean((1, 2))
            best = int(gain.argmax())
            if float(gain[best]) < least:
                break
            alive.append(rest[best])
            covered |= explained[rest[best]]
        alive.sort()
        while True:
            e = explained[alive]
            decisive = e & (e.sum(0) == 1)
            support = decisive.float().mean((1, 2))
            weakest = int(support[1:].argmin()) + 1 if len(alive) > 1 else 0
            if weakest == 0 or float(support[weakest]) >= least:
                break
            alive.pop(weakest)
        cells = F.avg_pool2d(decisive[:, None].float(), CELL)[:, 0]
        pairs.append(Pair(ms[alive], [models[k] for k in alive], support, cells))
    return pairs


def _polish(half: Tensor, pairs: list[Pair], sigma: float) -> list[tuple[Tensor, list[str], Tensor]]:
    """Candidates re-aligned on their own decisive pixels, for a second `_decide`."""
    out = [(pr.matrices.clone(), list(pr.models), pr.support.clone()) for pr in pairs]
    size = (2 * half.shape[-2], 2 * half.shape[-1])
    for model in ('translation', 'similarity'):
        items = [(p, k) for p, pr in enumerate(pairs) for k in range(1, len(pr.matrices)) if pr.models[k] == model]
        if not items:
            continue
        found, _ = _measure(half, size, [p for p, _ in items], [p + 1 for p, _ in items],
                            [pairs[p].matrices[k] for p, k in items], [pairs[p].decisive[k] for p, k in items], model,
                            sigma)
        for (p, k), m in zip(items, found):
            if float(_spread(m, out[p][0][k].cpu(), size)) < 3:
                out[p][0][k] = m.to(out[p][0].device)
    return out


@functools.cache
def _points(h: int, w: int, device: str) -> Tensor:
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing='ij')
    return torch.stack([xs, ys, torch.ones_like(xs)]).reshape(3, -1).to(device)


def _carry(region: Tensor, m: Tensor) -> Tensor:
    """Cell maps read through pixel matrices (K, 3, 3) or (3, 3): output cell x shows `region` at m x, 0 outside."""
    h, w = region.shape[-2:]
    mc = _finer(m.reshape(-1, 3, 3), 1 / CELL).float()
    q = mc @ _points(h, w, str(region.device))
    sx, sy = (q[:, 0] / q[:, 2]).reshape(-1, h, w), (q[:, 1] / q[:, 2]).reshape(-1, h, w)
    grid = torch.stack([sx * 2 / (w - 1) - 1, sy * 2 / (h - 1) - 1], -1)
    out = F.grid_sample(region.reshape(1, 1, h, w).expand(len(mc), 1, h, w), grid, align_corners=True, padding_mode='zeros')[:, 0]
    out = out * ((sx >= -0.5) & (sx <= w - 0.5) & (sy >= -0.5) & (sy <= h - 0.5))
    return out if m.dim() == 3 else out[0]


def _predict(moves: list[tuple[int, Tensor]]) -> Tensor:
    """The next move: extrapolated on ones, the median of the last three steps when the track steps."""
    (p1, m1) = moves[-1]
    if len(moves) > 1 and abs(moves[-2][0] - p1) == 1:
        m = m1.clone()
        m[:2, 2] += m1[:2, 2] - moves[-2][1][:2, 2]
        return m
    return torch.stack([m for _, m in moves[-3:]]).median(0).values


def _link(pairs: list[Pair], p0: int, k0: int, used: set, size: tuple[int, int],
          least: float = 0.0005, moves: int = 3, apart: int = 4, gaps: int = 8) -> list[int]:
    """Follow the candidate `k0` of pair `p0` forwards and backwards: per pair the candidate the track takes
    (0 is a hold), or -1 where it has no decisive support (a gap), and per pair the track's region (cells of
    the pair's first frame weighted by how surely they show the track's content), None where never reached.

    A candidate continues the track when enough of its decisive cells lie where the track's content is
    (recall or precision against the track's region carried along) and its motion is close to the predicted one.
    """
    n = len(pairs)
    eye = torch.eye(3, dtype=torch.float64, device=pairs[0].matrices.device)
    cells = pairs[0].decisive[0].numel()
    choice = [-1] * n
    choice[p0] = k0
    regions = [None] * n
    regions[p0] = pairs[p0].decisive[k0]
    found = 1
    for step in (1, -1):
        region = pairs[p0].decisive[k0].float()
        history = [(p0, pairs[p0].matrices[k0])]
        here_m = pairs[p0].matrices[k0]
        misses, p = 0, p0
        while 0 <= p + step < n and misses < gaps and (found >= moves or abs(p + step - history[-1][0]) <= apart):
            q = p + step
            pr = pairs[q]
            p = q
            if len(pr.matrices) == 1 and pr.support[0] > 0.5:
                if step == 1:
                    region = _carry(region, torch.linalg.inv(here_m))
                choice[q] = 0
                regions[q] = region
                here_m = pr.matrices[0]
                continue
            pred = _predict(history)
            if step == 1:
                seen = _carry(region, torch.linalg.inv(here_m)).expand(len(pr.matrices), -1, -1)
            else:
                seen = _carry(region, pr.matrices)
            mass = (seen * pr.decisive).sum((1, 2))
            recall = mass / seen.sum((1, 2)).clamp(min=1e-6)
            precision = mass / pr.decisive.sum((1, 2)).clamp(min=1e-6)
            speed = float(_spread(pred, eye, size))
            ones = len(history) > 1 and abs(history[-2][0] - history[-1][0]) == 1 and abs(q - history[-1][0]) == 1
            fit = torch.exp(-(_spread(pr.matrices, pred[None], size) / (2 + (0.1 if ones else 0.25) * speed)) ** 2)
            if not ones:
                fit[0] = 1.0
            ok = (mass >= least * cells) & ((recall >= 0.02) | (precision >= 0.1)) & (fit >= 0.1)
            ok[0] &= recall[0] >= 0.3
            score = torch.where(ok, fit * (recall + precision), -1.0).tolist()
            for k in range(1, len(score)):
                if (q, k) in used:
                    score[k] = -1
            k = int(np.argmax(score))
            if score[k] < 0:
                misses += 1
                here_m = pred
                region = seen[0] if step == 1 else _carry(region, pred)
                regions[q] = region
                continue
            misses = 0
            choice[q] = k
            here_m = pr.matrices[k]
            region = seen[k]
            if k > 0:
                found += 1
                history.append((q, here_m))
                region = 0.5 * region + 0.5 * pr.decisive[k]
            regions[q] = region
    return choice, regions


def _stretches(choice: list[int], moves: int, apart: int = 4) -> list[int]:
    """Keep only moves in stretches of at least `moves` moves no more than `apart` pairs apart; others are gaps."""
    at = [p for p, c in enumerate(choice) if c > 0]
    groups, out = [], list(choice)
    for p in at:
        if groups and p - groups[-1][-1] <= apart:
            groups[-1].append(p)
        else:
            groups.append([p])
    for g in groups:
        if len(g) < moves:
            for p in g:
                out[p] = -1
    return out


def _tracks(pairs: list[Pair], size: tuple[int, int], seed: float = 0.005, moves: int = 5,
            apart: int = 4) -> list[tuple[list[int], list]]:
    """Link the pairs' candidates into tracks, the strongest seeds first: per track its choices and regions."""
    eye = torch.eye(3, dtype=torch.float64, device=pairs[0].matrices.device)
    used = set()
    seeds = sorted(((float(s), p, k) for p, pr in enumerate(pairs) for k, s in enumerate(pr.support) if k > 0),
                   reverse=True)
    out = []
    for s, p, k in seeds:
        if s < seed:
            break
        if (p, k) in used:
            continue
        m = pairs[p].matrices[k]
        tol = 2 + 0.4 * float(_spread(m, eye, size))
        near = [q for q in range(max(p - apart, 0), min(p + apart + 1, len(pairs))) if q != p
                and len(pairs[q].matrices) > 1 and float(_spread(pairs[q].matrices[1:], m[None], size).min()) < tol]
        used.add((p, k))
        if not near:
            continue
        choice, regions = _link(pairs, p, k, used, size, moves=moves, apart=apart)
        choice = _stretches(choice, moves, apart)
        if sum(c > 0 for c in choice) >= moves:
            used.update((q, c) for q, c in enumerate(choice) if c > 0)
            out.append((choice, regions))
    return out


def _filled(motions: list[Tensor | None], size: tuple[int, int]) -> list[Tensor]:
    """Gaps take the motion interpolated between their nearest known neighbours (corner displacements, linear);
    gaps at either end repeat the nearest known motion."""
    known = [p for p, m in enumerate(motions) if m is not None]
    if not known:
        return [torch.eye(3, dtype=torch.float64)] * len(motions)
    corners = _corners(size)
    shifts = np.stack([_to_track(np.linalg.inv(motions[p].cpu().numpy()), corners) - corners for p in known])
    out = []
    for p, m in enumerate(motions):
        if m is not None:
            out.append(m.cpu())
            continue
        d = np.stack([np.interp(p, known, shifts[:, i, j]) for i in range(4) for j in range(2)]).reshape(4, 2)
        out.append(torch.from_numpy(_from_corners(corners, corners + d)))
    return out


def _chain(motions: list[Tensor]) -> list[Tensor]:
    ms = [torch.eye(3, dtype=torch.float64)]
    for a in motions:
        ms.append(a @ ms[-1])
    return ms


def _project(m: np.ndarray, model: str, size: tuple[int, int]) -> np.ndarray:
    """The closest matrix of the model, fitted on where `m` puts the screen corners."""
    if model == 'homography':
        return m / m[2, 2]
    u = _corners(size)
    x = _to_track(np.linalg.inv(m), u)
    out = np.eye(3)
    if model in ('identity', 'translation'):
        out[:2, 2] = (x - u).mean(0)
        return out
    rows = np.zeros((8, 4))
    rows[0::2] = np.c_[u[:, 0], -u[:, 1], np.ones(4), np.zeros(4)]
    rows[1::2] = np.c_[u[:, 1], u[:, 0], np.zeros(4), np.ones(4)]
    a, b, tx, ty = np.linalg.lstsq(rows, x.reshape(-1), rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty], [0, 0, 1]])


def _level(source: Tensor, index: list[int]) -> Tensor:
    return torch.cat([_luma(source[k:k + 1]) for k in index]) if source.dtype == torch.uint16 else source[index]


def _measure(source: Tensor, size: tuple[int, int], starts: list[int], ends: list[int], init: list[Tensor],
             weights: list[Tensor], model: str, sigma: float, chunk: int = 8) -> tuple[Tensor, Tensor]:
    """Robust alignment of frame pairs (start, end) on weighted pixels of the start frame, on `source`: the
    `uint16` frames (full resolution) or a luma level. The robust scale never goes under 3 noise spreads of that
    level. Returns full resolution matrices and the share of the weight that agrees."""
    f = size[0] / source.shape[-2]
    out, share = [], []
    for i in range(0, len(starts), chunk):
        a, b = _level(source, starts[i:i + chunk]), _level(source, ends[i:i + chunk])
        w = F.interpolate(torch.stack(weights[i:i + chunk])[:, None].float(), size=tuple(a.shape[-2:]),
                          mode='bilinear', align_corners=False)
        m0 = _finer(torch.stack(init[i:i + chunk]).to(a.device), 1 / f)
        m, agree = _align(a, b, m0, model, 8 if model == 'translation' else 20, w, 3 * sigma / f)
        out.append(_finer(m, f))
        share.append(agree * a.shape[-2] * a.shape[-1] / w.flatten(1).sum(1).clamp(min=1e-6))
    return torch.cat(out).cpu(), torch.cat(share).cpu()


def _still(source: Tensor, size: tuple[int, int], starts: list[int], motions: list[Tensor], weights: list[Tensor],
           sigma: float, chunk: int = 8) -> list[bool]:
    """Per pair: whether the identity explains the weighted pixels as well as the measured motion does."""
    f = size[0] / source.shape[-2]
    out = []
    for i in range(0, len(starts), chunk):
        s = starts[i:i + chunk]
        a, b = _level(source, s), _level(source, [k + 1 for k in s])
        w = F.interpolate(torch.stack(weights[i:i + chunk])[:, None].float(), size=tuple(a.shape[-2:]),
                          mode='bilinear', align_corners=False)
        m = _finer(torch.stack(motions[i:i + chunk]).to(a.device), 1 / f)
        moved = torch.stack([geometry.sample(b[k], m[k])[0] for k in range(len(s))])
        scale = 3 * sigma / f

        def energy(r):
            return (w * r ** 2 / (1 + (r / scale) ** 2)).flatten(1).sum(1) / w.flatten(1).sum(1).clamp(min=1e-6)

        e_still, e_moved = energy(a - b), energy(a - moved)
        out += (e_still <= 1.1 * e_moved + 1e-12).tolist()
    return out


def _solve(guess: list[Tensor], holds: list[bool], measured: list[tuple[int, int, np.ndarray, float]],
           size: tuple[int, int], model: str, smooth: float = 0.05, anchor: float = 1e-3) -> list[np.ndarray]:
    """Track matrices for every frame from motions measured between frames at several baselines.

    Frames joined by a hold share one matrix. A gap is bridged by longer baselines, a weak prior of constant
    velocity and a weaker pull toward `guess` (the chained per pair motions). Measurements far from the first
    solution are dropped and the solve repeated. The first frame's matrix is the identity.
    """
    count = len(guess)
    run = [0]
    for h in holds:
        run.append(run[-1] if h else run[-1] + 1)
    runs = run[-1] + 1
    if runs == 1:
        return [np.eye(3)] * count
    run = np.array(run)
    centre = np.array([np.mean(np.nonzero(run == r)[0]) for r in range(runs)])
    u = _corners(size)
    start = np.array([_to_track(np.linalg.inv(guess[np.nonzero(run == r)[0][0]].numpy()), u) for r in range(runs)])
    keep = [(n, b, a, w) for n, b, a, w in measured if run[n] != run[n + b]]
    var = np.arange(runs * 8).reshape(runs, 4, 2)
    x = start
    for attempt in range(2):
        rows, cols, vals, rhs = [], [], [], []

        def add(cs, vs, value):
            rows.append(np.full(len(cs), len(rhs)))
            cols.append(np.array(cs))
            vals.append(np.array(vs, dtype=np.float64))
            rhs.append(value)

        for n, b, a, w in keep:
            sw = np.sqrt(w)
            for k in range(4):
                for j in range(2):
                    add([var[run[n + b], k, j], var[run[n], k, 0], var[run[n], k, 1]],
                        [sw, -sw * a[j, 0], -sw * a[j, 1]], sw * a[j, 2])
        for r in range(1, runs - 1):
            d0, d1 = centre[r] - centre[r - 1], centre[r + 1] - centre[r]
            for k in range(4):
                for j in range(2):
                    add([var[r + 1, k, j], var[r, k, j], var[r - 1, k, j]],
                        [smooth / d1, -smooth / d1 - smooth / d0, smooth / d0], 0.0)
        for r in range(runs):
            for k in range(4):
                for j in range(2):
                    add([var[r, k, j]], [anchor], anchor * start[r, k, j])
        rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        rhs = np.array(rhs)
        fixed = cols < 8
        np.subtract.at(rhs, rows[fixed], vals[fixed] * u.reshape(-1)[cols[fixed]])
        a_mat = scipy.sparse.csr_matrix((vals[~fixed], (rows[~fixed], cols[~fixed] - 8)), shape=(len(rhs), runs * 8 - 8))
        sol = scipy.sparse.linalg.spsolve((a_mat.T @ a_mat).tocsc(), a_mat.T @ rhs)
        x = np.concatenate([u[None], sol.reshape(runs - 1, 4, 2)])
        if attempt == 0 and keep:
            err = np.array([np.abs(x[run[n + b]] - (x[run[n]] @ a[:2, :2].T + a[:2, 2])).max() for n, b, a, _ in keep])
            keep = [m for m, e in zip(keep, err) if e <= max(1.0, 4 * np.median(err))]
    return [_project(_from_corners(u, x[run[n]]), model, size) for n in range(count)]


def _refine(frames: Tensor, pairs: list[Pair], choice: list[int], regions: list, sigma: float, model: str,
            baselines: tuple[int, ...] = (1, 2, 4)) -> tuple[list[np.ndarray], list[bool]]:
    """A linked track's matrices: motions re-measured on its own pixels, holds tested, positions solved jointly."""
    n = len(choice)
    eye = torch.eye(3, dtype=torch.float64)
    motions = [pairs[p].matrices[c].cpu() if c > 0 else (eye if c == 0 else None) for p, c in enumerate(choice)]
    seen = [p for p in range(n) if choice[p] >= 0]
    size = tuple(frames.shape[-2:])
    measured, share = _measure(frames, size, seen, [p + 1 for p in seen], [motions[p] for p in seen],
                               [regions[p] for p in seen], model, sigma)
    loose = 0.2 if model == 'similarity' else 0.0
    for p, m, sh in zip(seen, measured, share):
        if float(_spread(m, motions[p], size)) < 1.5 + loose * float(_spread(motions[p], eye, size)) and sh > 0.2:
            motions[p] = m
    holds = [False] * n
    for p, still in zip(seen, _still(frames, size, seen, [motions[p] for p in seen], [regions[p] for p in seen], sigma)):
        if still:
            holds[p] = True
            motions[p] = eye
    chained = _chain(_filled(motions, size))
    starts, ends, init = [], [], []
    for b in baselines:
        for p in range(n + 1 - b):
            if min(choice[p:p + b]) >= 0 and not all(holds[p:p + b]):
                starts.append(p)
                ends.append(p + b)
                init.append(chained[p + b] @ torch.linalg.inv(chained[p]))
    found, share = _measure(frames, size, starts, ends, init, [regions[p] for p in starts], model, sigma)
    kept = []
    for s, e, m0, m, sh in zip(starts, ends, init, found, share):
        if float(_spread(m, m0, size)) < 1.5 and sh > 0.2:
            kept.append((s, e - s, m.numpy(), float(sh)))
    return _solve(chained, holds, kept, size, model), holds


def estimate(frames: Tensor) -> list[Track]:
    """Every compositing motion of a shot. See DESIGN.md, section 4.1.

    `frames` (N, 3, H, W) `uint16` on the GPU. Returns the tracks with coherent support (linked over at least five
    moves, a mean decisive share of at least `SUPPORT`), the largest support first, and always an identity track
    (its support may be 0). A track holds exactly (equal matrices) on every pair where
    the identity explains its pixels as well as its measured motion does; its matrix at the first frame is the
    identity. Where a track has no decisive support its motion is bridged from its neighbours, never taken from
    whatever else moved in that pair.
    """
    count, size, device = len(frames), tuple(frames.shape[-2:]), frames.device
    still = torch.eye(3, dtype=torch.float64, device=device).repeat(count, 1, 1)
    if count < 2:
        return [Track(still, 'identity', size, 0.0)]
    half, quarter = _levels(frames)
    candidates = _candidates(half, quarter)
    sigma = _noise(frames, candidates)
    pairs = _decide(frames, candidates, 3 * sigma, 0.002)
    pairs = _decide(frames, _polish(half, pairs, sigma), 3 * sigma, 0.002)
    del quarter, candidates
    linked = _tracks(pairs, size)
    holding = [sum(c[p] == 0 for c, _ in linked) for p in range(count - 1)]
    tracks = [Track(still, 'identity', size,
                    float(np.mean([float(pr.support[0]) if holding[p] == 0 else 0.0 for p, pr in enumerate(pairs)])))]
    for choice, regions in linked:
        moved = [pairs[p].models[c] for p, c in enumerate(choice) if c > 0]
        model = 'similarity' if 2 * moved.count('similarity') > len(moved) else 'translation'
        matrices, _ = _refine(frames, pairs, choice, regions, sigma, model)
        support = float(np.mean([float(pairs[p].support[c]) if c > 0 else 0.0 for p, c in enumerate(choice)]))
        if support < SUPPORT:
            continue
        tracks.append(Track(torch.from_numpy(np.stack(matrices)).to(device), model, size, support))
    return sorted(tracks, key=lambda t: -t.support)
