"""Tracks: the compositing motions of a shot, and their continuous form. See DESIGN.md, section 4.1."""

import math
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
        m = np.eye(3)
        m[:2, 2] = PchipInterpolator(times, values[:, :2, 2])(t)
        return torch.from_numpy(m).to(device)
    screen = _corners(track.size)
    seen = np.stack([_to_track(v, screen) for v in values])
    at = PchipInterpolator(times, seen.reshape(len(times), -1))(t).reshape(4, 2)
    return torch.from_numpy(_from_corners(at, screen)).to(device)


class Pair(NamedTuple):
    """The candidate motions of one consecutive pair at half resolution.

    `matrices` (K, 3, 3) map a pixel of frame n to its position in frame n + 1, at full resolution; candidate 0
    is the identity. `support` (K,) is the share of the frame each explains decisively, `decisive` (K, h, w) the
    share of each `CELL` x `CELL` cell.
    """
    matrices: Tensor
    models: list[str]
    support: Tensor
    decisive: Tensor


def _luma(frames: Tensor) -> Tensor:
    w = torch.tensor(LUMA, device=frames.device).view(1, 3, 1, 1) / 65535
    return (frames.float() * w).sum(1, keepdim=True)


def _levels(frames: Tensor, chunk: int = 16) -> tuple[Tensor, Tensor]:
    """Luma at full resolution (float16) and at half resolution (float32)."""
    full = torch.cat([_luma(frames[i:i + chunk]).half() for i in range(0, len(frames), chunk)])
    return full, torch.cat([F.avg_pool2d(full[i:i + chunk].float(), 2) for i in range(0, len(frames), chunk)])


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
    """Phase correlation windows of a half resolution frame: the whole frame, 7 overlapping rows and 7 overlapping
    columns a quarter of its height or width, 3 x 3 overlapping tiles of half its size; with how many peaks each
    gives and the least height."""
    out = [(slice(None), slice(None), 4, 0.02)]
    out += [(slice(k * h // 8, k * h // 8 + h // 4), slice(None), 3, 0.03) for k in range(7)]
    out += [(slice(None), slice(k * w // 8, k * w // 8 + w // 4), 3, 0.03) for k in range(7)]
    out += [(slice(i * h // 4, i * h // 4 + h // 2), slice(j * w // 4, j * w // 4 + w // 2), 2, 0.04)
            for i in range(3) for j in range(3)]
    return out


def _translations(half: Tensor, pairs: list[int]) -> list[list[tuple[float, float, float]]]:
    """Per pair: translation seeds (dx, dy, height) at full resolution from the peaks of every window."""
    hp = _highpass(half[pairs[0]:pairs[-1] + 2])
    a, b = hp[:-1, 0], hp[1:, 0]
    out = [[] for _ in pairs]
    for rows, cols, count, least in _windows(*a.shape[-2:]):
        shifts, heights = _peaks(a[:, rows, cols], b[:, rows, cols], count)
        for i in range(len(pairs)):
            out[i] += [(2 * float(s[0]), 2 * float(s[1]), float(v)) for s, v in zip(shifts[i], heights[i]) if v >= least]
    return out


def _zoom(scale: float, h: int, w: int, device) -> Tensor:
    cx, cy = (w - 1) / 2, (h - 1) / 2
    return torch.tensor([[scale, 0, cx * (1 - scale)], [0, scale, cy * (1 - scale)], [0, 0, 1]], dtype=torch.float64,
                        device=device)


def _sample(image: Tensor, m: Tensor, step: int = 1) -> tuple[Tensor, Tensor]:
    """`image` (B, C, h, w) read at `m` (B, 3, 3) x, bilinear, edge repeated, for every pixel x on every `step`-th
    row and column; and whether the place lies inside."""
    b, _, h, w = image.shape
    ys, xs = torch.meshgrid(torch.arange(0, h, step, device=image.device, dtype=torch.float64),
                            torch.arange(0, w, step, device=image.device, dtype=torch.float64), indexing='ij')
    m = m.to(image.device, torch.float64)[:, :, :, None, None]
    d = m[:, 2, 0] * xs + m[:, 2, 1] * ys + m[:, 2, 2]
    sx = (m[:, 0, 0] * xs + m[:, 0, 1] * ys + m[:, 0, 2]) / d
    sy = (m[:, 1, 0] * xs + m[:, 1, 1] * ys + m[:, 1, 2]) / d
    grid = torch.stack([sx * 2 / (w - 1) - 1, sy * 2 / (h - 1) - 1], -1).float()
    out = F.grid_sample(image, grid, align_corners=True, padding_mode='border')
    return out, (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)


def _zooms(half: Tensor, pairs: list[int], scale: float = 2 / 255) -> list[Tensor]:
    """Per pair: a zoom seed at full resolution (3, 3): the best zoom about the frame centre on a grid of scales 1
    percent apart (up to `SCALES` percent) with the translation that follows it, aligned on the whole frame at
    quarter and then half resolution (loss scale `scale`)."""
    q = F.avg_pool2d(half[pairs[0]:pairs[-1] + 2], 2)
    hp = _highpass(q)
    h, w = q.shape[-2:]
    scales = [math.exp(0.01 * k) for k in range(-SCALES, SCALES + 1)]
    zooms = torch.stack([_zoom(s, h, w, q.device) for s in scales])
    init = []
    for i in range(len(pairs)):
        moved, _ = _sample(hp[i + 1:i + 2].expand(len(scales), -1, -1, -1), zooms)
        shifts, heights = _peaks(hp[i:i + 1, 0].expand(len(scales), -1, -1), moved[:, 0], 1)
        best = int(heights[:, 0].argmax())
        m = zooms[best].clone()
        m[:2, 2] += m[:2, :2] @ shifts[best, 0].double()
        init.append(m)
    found = _align(q[:-1], q[1:], torch.stack(init), torch.ones_like(q[1:]), 'similarity', scale)
    h2 = half[pairs[0]:pairs[-1] + 2]
    found = _align(h2[:-1], h2[1:], _finer(found), torch.ones_like(h2[1:]), 'similarity', scale)
    return list(_finer(found).cpu())


def _jacobian(bx: Tensor, by: Tensor, xn: Tensor, yn: Tensor, model: str) -> list[Tensor]:
    if model == 'translation':
        return [bx, by]
    return [bx, by, bx * xn + by * yn, by * xn - bx * yn]


def _update(q: Tensor, model: str, size: tuple[int, int]) -> Tensor:
    h, w = size
    s = max(h, w) / 2
    q = q.double() / s
    d = torch.eye(3, dtype=torch.float64, device=q.device).repeat(len(q), 1, 1)
    d[:, 0, 2], d[:, 1, 2] = q[:, 0], q[:, 1]
    if model == 'similarity':
        d[:, 0, 0] += q[:, 2]
        d[:, 1, 1] += q[:, 2]
        d[:, 0, 1], d[:, 1, 0] = -q[:, 3], q[:, 3]
    c = torch.tensor([[s, 0, (w - 1) / 2], [0, s, (h - 1) / 2], [0, 0, 1]], dtype=torch.float64, device=q.device)
    return c @ d @ torch.linalg.inv(c)


def _align(a: Tensor, b: Tensor, m: Tensor, weight: Tensor, model: str, scale: float, iters: int = 10,
           lanczos: bool = False) -> Tensor:
    """Refine `m` (B, 3, 3), which maps a pixel of `a` (B, 1, h, w) to its place in `b`, by Gauss-Newton on the
    pixels of `weight` (B, 1, h, w), with a Geman-McClure loss whose scale falls from 8 to 1 times `scale`. An
    offset in brightness between the two is solved with it, so a slow fade does not pull the motion. `b` is read
    bicubic, or with the renderer's kernel when `lanczos` (slower; bicubic leaves a bias of a few hundredths of a
    pixel that depends on the sub pixel phase)."""
    _, _, h, w = a.shape
    s = max(h, w) / 2
    gx = F.pad(b[..., 2:] - b[..., :-2], (1, 1)) / 2
    gy = F.pad(b[..., 2:, :] - b[..., :-2, :], (0, 0, 1, 1)) / 2
    stack = torch.cat([b, gx, gy], 1)
    ys, xs = torch.meshgrid(torch.arange(h, device=a.device, dtype=torch.float32),
                            torch.arange(w, device=a.device, dtype=torch.float32), indexing='ij')
    m = m.to(a.device, torch.float64).clone()
    offset = torch.zeros(len(m), 1, 1, device=a.device)
    for it in range(iters):
        c = scale * 8 ** (1 - it / max(iters - 1, 1))
        mf = m.float()[:, :, :, None, None]
        d = mf[:, 2, 0] * xs + mf[:, 2, 1] * ys + mf[:, 2, 2]
        sx = (mf[:, 0, 0] * xs + mf[:, 0, 1] * ys + mf[:, 0, 2]) / d
        sy = (mf[:, 1, 0] * xs + mf[:, 1, 1] * ys + mf[:, 1, 2]) / d
        if lanczos:
            bw, bx, by = torch.stack([geometry.warp(x, mm)[0] for x, mm in zip(stack, m)]).unbind(1)
        else:
            grid = torch.stack([sx * 2 / (w - 1) - 1, sy * 2 / (h - 1) - 1], -1)
            bw, bx, by = F.grid_sample(stack, grid, mode='bicubic', align_corners=True, padding_mode='border').unbind(1)
        valid = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        r = bw + offset - a[:, 0]
        wt = (valid * weight[:, 0] / (1 + (r / c) ** 2) ** 2).flatten(1)
        jac = _jacobian(bx, by, (sx - (w - 1) / 2) / s, (sy - (h - 1) / 2) / s, model)
        jac = torch.stack(jac + [torch.ones_like(bx)], 1).flatten(2)
        wj = jac * wt[:, None]
        hess = (wj @ jac.transpose(1, 2)).double()
        grad = (wj @ r.flatten(1)[:, :, None]).double()
        eye = torch.eye(hess.shape[-1], dtype=hess.dtype, device=hess.device)
        hess = hess + eye * (1e-6 * hess.diagonal(0, 1, 2).mean(-1)[:, None, None] + 1e-12)
        step = -torch.linalg.solve(hess, grad)[..., 0]
        m = _update(step[:, :-1], model, (h, w)) @ m
        offset = offset + step[:, -1:, None].float()
    return m


def _readings(a: Tensor, b: Tensor, ms: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Per candidate (K, 3, 3) mapping a pixel of `a` (1, 1, H, W, full resolution luma) to its place in `b`, on
    every other row and column of `a`: the interval residual (K, H / 2, W / 2); what `b` shows there (K, 4, H / 2,
    W / 2): the low and high ends of its 3 x 3 range, its value and its 3 x 3 mean (bilinear); and whether the
    place lies inside `b`."""
    b = b.float()
    shown = torch.cat([-F.max_pool2d(-b, 3, 1, 1), F.max_pool2d(b, 3, 1, 1), b, F.avg_pool2d(b, 3, 1, 1, count_include_pad=False)], 1)
    shown, valid = _sample(shown.expand(len(ms), -1, -1, -1), ms, 2)
    a = a[:, 0, ::2, ::2].float()
    return F.relu(shown[:, 0] - a) + F.relu(a - shown[:, 1]), shown, valid


def _apart(shown: Tensor, k: int, j: int) -> Tensor:
    """How far apart two readings are: the difference of the 3 x 3 means they show, in which grain fixed to the
    screen averages out while what moves does not."""
    return (shown[k, 3] - shown[j, 3]).abs()


def _decisive(r: Tensor, shown: Tensor, valid: Tensor, tau: float) -> Tensor:
    """Bool (K, h, w): the pixels each candidate explains (interval residual within `tau`) where every other one
    reads inside the frame, fails and reads over `2 tau` away (`_apart`)."""
    e = (r <= tau) & valid
    out = e.clone()
    for k in range(len(r)):
        for j in range(len(r)):
            if j != k:
                out[k] &= ~e[j] & (_apart(shown, k, j) > 2 * tau) & valid[j]
    return out


def _dedupe(ms: Tensor, score: list[float], size: tuple[int, int], within: float) -> list[int]:
    """Indices to keep of matrices no closer than `within` px to one with a higher score: 0 first, then by score."""
    near = (_spread(ms[:, None], ms[None], size) < within).cpu().numpy()
    keep = [0]
    for k in sorted(range(1, len(ms)), key=lambda k: -score[k]):
        if not near[k, keep].any():
            keep.append(k)
    return keep


def _cover(e: Tensor) -> list[int]:
    """Candidates taken greedily from the identity by how many pixels they explain (`e`, K x h x w) that the ones
    already taken do not, while that gain is at least `LEAST` of the frame."""
    taken, covered = [0], e[0].clone()
    while len(taken) < len(e):
        rest = [k for k in range(len(e)) if k not in taken]
        gain = (e[rest] & ~covered).float().mean((1, 2))
        best = int(gain.argmax())
        if float(gain[best]) < LEAST:
            break
        taken.append(rest[best])
        covered |= e[rest[best]]
    return sorted(taken)


def _pairs(lum: Tensor, half: Tensor, seeds: list[tuple[Tensor, list[str], list[float]]], tau: float,
           rounds: int = 2, chunk: int = 8) -> list[Pair]:
    """Per pair, the candidates (from `seeds`) that add enough to what the others explain (`_cover`) and explain
    enough of the frame decisively (full resolution luma `lum`), each refined on its own decisive pixels at half
    resolution (`half`), `rounds` times. A zoom that refines to within half a pixel of a translation becomes one."""
    size = tuple(lum.shape[-2:])
    out = []
    for first in range(0, len(seeds), chunk):
        todo = [[ms.to(lum.device), list(models), list(score)] for ms, models, score in seeds[first:first + chunk]]
        for it in range(rounds + 1):
            jobs = []
            for i, item in enumerate(todo):
                ms, models, score = item[:3]
                a, b = lum[first + i:first + i + 1], lum[first + i + 1:first + i + 2]
                keep = sorted(_dedupe(ms, score, size, 0.6))
                r, _, valid = _readings(a, b, ms[keep])
                keep = [keep[k] for k in _cover((r <= tau) & valid)]
                ms, models = ms[keep], [models[k] for k in keep]
                r, shown, valid = _readings(a, b, ms)
                d = _decisive(r, shown, valid, tau)
                while len(ms) > 1:
                    support = d.float().mean((1, 2))
                    weakest = int(support[1:].argmin()) + 1
                    if float(support[weakest]) >= LEAST:
                        break
                    keep = [k for k in range(len(ms)) if k != weakest]
                    ms, models = ms[keep], [models[k] for k in keep]
                    r, shown, valid = r[keep], shown[keep], valid[keep]
                    d = _decisive(r, shown, valid, tau)
                item[:] = [ms, models, [float(x) for x in d.float().mean((1, 2))], d]
                jobs += [(i, k) for k in range(1, len(ms))]
            if it == rounds:
                break
            for model in ('translation', 'similarity'):
                these = [(i, k) for i, k in jobs if todo[i][1][k] == model]
                if not these:
                    continue
                at = torch.tensor([first + i for i, _ in these], device=half.device)
                weight = F.max_pool2d(torch.stack([todo[i][3][k] for i, k in these])[:, None].float(), 3, 1, 1)
                init = _finer(torch.stack([todo[i][0][k] for i, k in these]), 0.5)
                found = _finer(_align(half[at], half[at + 1], init, weight, model, tau / 2), 2.0)
                for (i, k), m in zip(these, found):
                    flat = torch.from_numpy(_project(m.cpu().numpy(), 'translation', size)).to(m.device)
                    if model == 'similarity' and float(_spread(m, flat, size)) < 0.5:
                        m, todo[i][1][k] = flat, 'translation'
                    todo[i][0][k] = m
        for ms, models, score, d in todo:
            out.append(Pair(ms.cpu(), models, torch.tensor(score), F.avg_pool2d(d[:, None].float(), CELL)[:, 0].cpu()))
    return out


def _noise(lum: Tensor, seeds: list[tuple[Tensor, list[str], list[float]]], count: int = 12) -> float:
    """The match threshold of the interval test on full resolution luma `lum`: per pair, the 99.5th percentile of the
    interval residual under the seed that explains each pixel best, of the seeds a greedy cover keeps (`_cover`
    within 4 codes, so stray seeds cannot explain grain), over the pixels whose 5 x 5 neighbourhood all matches
    within three thresholds (what none explains set aside); the median over `count` pairs spread over the shot,
    iterated twice from 8 codes. Pairs whose frames are identical say nothing about the noise and are left out."""
    differ = [p for p in range(len(seeds)) if not torch.equal(lum[p], lum[p + 1])]
    if not differ:
        return 0.25 / 255
    rs = []
    for p in [differ[k] for k in np.unique(np.linspace(0, len(differ) - 1, count).round().astype(int))]:
        r, _, valid = _readings(lum[p:p + 1], lum[p + 1:p + 2], seeds[p][0].to(lum.device))
        r = torch.where(valid, r, 1.0)
        rs.append(r[_cover(r <= 4 / 255)].amin(0))
    tau = 8 / 3 / 255
    for _ in range(2):
        per = []
        for r in rs:
            ok = -F.max_pool2d(-(r <= 3 * tau)[None, None].float(), 5, 1, 2)[0, 0] > 0.5
            per.append(float(r[ok].quantile(0.995)) if ok.any() else 3 * tau)
        tau = float(np.median(per))
    return max(tau, 0.25 / 255)


def _seeds(half: Tensor, size: tuple[int, int], most: int = 12, chunk: int = 16) -> list[tuple[Tensor, list[str], list[float]]]:
    """Per pair: the identity, translation seeds from phase correlation peaks (the `most` highest) and a zoom seed
    (`_zooms`); at full resolution, with their peak heights (-1 for the zoom), near duplicates removed."""
    eye = torch.eye(3, dtype=torch.float64)
    out = []
    for i in range(0, len(half) - 1, chunk):
        pairs = list(range(i, min(i + chunk, len(half) - 1)))
        for shifts, zoom in zip(_translations(half, pairs), _zooms(half, pairs)):
            ms, models, score = [eye], ['identity'], [math.inf]
            for dx, dy, v in shifts:
                m = eye.clone()
                m[0, 2], m[1, 2] = dx, dy
                ms.append(m)
                models.append('translation')
                score.append(v)
            ms = torch.stack(ms)
            keep = _dedupe(ms, score, size, 0.6)[:most]
            ms, models, score = torch.cat([ms[keep], zoom[None]]), [models[k] for k in keep] + ['similarity'], [score[k] for k in keep] + [-1.0]
            keep = sorted(_dedupe(ms, score, size, 0.6))
            out.append((ms[keep], [models[k] for k in keep], [score[k] for k in keep]))
    return out


def _shift(m: Tensor, size: tuple[int, int]) -> np.ndarray:
    """Where a pair motion moves the screen corners, as 8 numbers."""
    c = _corners(size)
    p = np.c_[c, np.ones(4)] @ m.numpy().T
    return (p[:, :2] / p[:, 2:] - c).reshape(-1)


def _motion(shift: np.ndarray, size: tuple[int, int]) -> Tensor:
    c = _corners(size)
    return torch.from_numpy(_from_corners(c, c + shift.reshape(4, 2)))


def _fit(moves: dict[int, np.ndarray], q: int, most: int = 2) -> tuple[np.ndarray, bool]:
    """The motion expected at pair `q` from the chain's moves, and whether the chain moves on ones there. With moves
    on both sides: a curve of degree up to 2 in pair index through the `most` nearest on each side (velocity
    changes continuously). On one side only: the line through the two nearest when they are on consecutive pairs,
    else the nearest move."""
    before = sorted(p for p in moves if p < q)[-most:]
    after = sorted(p for p in moves if p > q)[:most]
    if before and after:
        near, ones = before + after, True
    else:
        near = before[-2:] if before else after[:2]
        ones = len(near) == 2 and near[1] - near[0] == 1
        if not ones:
            return moves[before[-1] if before else after[0]], False
    coef = np.polyfit(np.array(near, dtype=np.float64), np.stack([moves[p] for p in near]), min(2, len(near) - 1))
    return sum(c * q ** k for k, c in enumerate(coef[::-1])), ones


def _carry(region: Tensor, m: Tensor) -> Tensor:
    """Cells of one frame (h, w) moved to the next by the pixel motion `m` (3, 3); 0 where nothing lands."""
    out, valid = _sample(region[None, None].float(), _finer(torch.linalg.inv(m)[None], 0.5 / CELL))
    return out[0, 0] * valid[0]


def _vote(a: Tensor, b: Tensor, region: Tensor, m: Tensor, tau: float) -> list[float]:
    """The identity against the motion `m` over the cells `region` of frame `a` (full resolution luma, read on every
    other row and column), on the pixels where the two read over `2 tau` apart (`_apart`, the told pixels): the share
    the identity explains (interval residual within `tau`), the share `m` explains, and the share of those either
    explains where the identity's value is the closer."""
    r, shown, valid = _readings(a, b, torch.stack([torch.eye(3, dtype=torch.float64), m]).to(a.device))
    weight = F.interpolate(region.to(a.device)[None, None], scale_factor=CELL, mode='nearest')[0, 0]
    weight = F.pad(weight, (0, r.shape[-1] - weight.shape[-1], 0, r.shape[-2] - weight.shape[-2]))
    told = weight * (_apart(shown, 0, 1) > 2 * tau) * valid[1] * valid[0]
    total = float(told.sum())
    if total <= 0:
        return [1.0, 1.0, 1.0]
    e = ((r <= tau) & valid).float()
    x = a[0, 0, ::2, ::2].float()
    either = told * torch.maximum(e[0], e[1])
    closer = ((x - shown[0, 2]).abs() <= (x - shown[1, 2]).abs()).float()
    return [float((told * e[0]).sum()) / total, float((told * e[1]).sum()) / total,
            float((either * closer).sum()) / max(float(either.sum()), 1e-9)]


HOLD, MOVE, REDRAW = 'hold', 'move', 'redraw'


class Chain(NamedTuple):
    """A track followed over the pairs from one seed. Per pair from its first to its last: `states` (hold, move or
    redraw), `picks` the candidate of each move, and `regions` the cells of the pair's first frame that show the
    track."""
    states: dict[int, str]
    picks: dict[int, int]
    regions: dict[int, Tensor]


def _follow(lum: Tensor, pairs: list[Pair], p0: int, k0: int, used: set, tau: float, size: tuple[int, int],
            gap: int = 4, still: int = 8) -> Chain:
    """The chain from candidate `k0` of pair `p0`, forwards then backwards, on the track's region (its decisive
    cells, carried along). At each pair, of the unused candidates within 1 px plus 10 percent of the expected motion
    (`_fit`) on ones (the nearest moves consecutive, or only redraws between them; else 2 px plus 100 percent), the one whose decisive cells sit most on that region (overlap
    squared over its own mass) is voted on that region against the identity (`_vote`). The pair holds when the
    identity explains most of the told pixels and predicts them no worse than the candidate (or the expected motion
    when there is none); it moves when the candidate explains most of them and predicts them better; else the
    track's content is redrawn there. It stops after `gap` redraws in a row or `still` pairs without a move; it
    starts and ends with a move."""
    eye = torch.eye(3, dtype=torch.float64)
    moves = {p0: _shift(pairs[p0].matrices[k0], size)}
    states, picks, regions = {p0: MOVE}, {p0: k0}, {p0: pairs[p0].decisive[k0]}
    for step in (1, -1):
        region = pairs[p0].decisive[k0]
        if step == 1:
            region = _carry(region, pairs[p0].matrices[k0])
        q, misses, last = p0 + step, 0, p0
        while 0 <= q < len(pairs) and misses < gap and abs(q - last) <= still and float(region.sum()) > 1:
            expected, ones = _fit(moves, q)
            near = sorted(moves, key=lambda p: abs(p - q))[:2]
            ones = ones or (len(near) == 2 and all(states.get(p) == REDRAW for p in range(min(near) + 1, max(near))))
            tol = (1 + 0.1 * np.abs(expected).max()) if ones else (2 + np.abs(expected).max())
            seen = region if step == 1 else _carry(region, torch.linalg.inv(_motion(expected, size)))
            cands = [c for c in range(1, len(pairs[q].matrices)) if (q, c) not in used and
                     np.abs(_shift(pairs[q].matrices[c], size) - expected).max() < tol]
            overlap = [float((seen * pairs[q].decisive[c]).sum()) ** 2 / float(pairs[q].decisive[c].sum()) for c in cands]
            cands = [cands[int(np.argmax(overlap))]] if cands else []
            m = pairs[q].matrices[cands[0]] if cands else _motion(expected, size)
            vote = _vote(lum[q:q + 1], lum[q + 1:q + 2], seen, m, tau)
            if vote[2] >= 0.5 and vote[0] >= 0.5:
                states[q], motion = HOLD, eye
                misses = 0
            elif cands and vote[1] >= 0.5 and vote[2] < 0.5:
                states[q], picks[q], motion = MOVE, cands[0], m
                moves[q] = _shift(motion, size)
                misses, last = 0, q
            else:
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
    _smooth(states, picks, moves)
    ends = sorted(states)
    while states[ends[-1]] != MOVE:
        del states[ends.pop()]
    while states[ends[0]] != MOVE:
        del states[ends.pop(0)]
    return Chain(dict(sorted(states.items())), picks, regions)


def _smooth(states: dict[int, str], picks: dict[int, int], moves: dict[int, np.ndarray]) -> None:
    """Turn into redraws, in place, the moves on ones (a move on each side) that leave the line through their
    neighbouring moves (`_fit`) by over 1 px plus 5 percent of its motion, the farthest first."""
    while True:
        worst, far = None, 0.0
        for q in moves:
            if states.get(q - 1) == MOVE and states.get(q + 1) == MOVE:
                expected, _ = _fit({p: m for p, m in moves.items() if p != q}, q)
                off = np.abs(moves[q] - expected).max() / (1 + 0.05 * np.abs(expected).max())
                if off > max(far, 1.0):
                    worst, far = q, off
        if worst is None:
            return
        states[worst] = REDRAW
        del picks[worst], moves[worst]


def _agree(a: Chain, b: Chain, pairs: list[Pair], size: tuple[int, int], gap: int = 10) -> bool:
    """Whether two chains follow one track: their moves agree within 1 px plus 5 percent on at least 80 percent of
    the pairs where both move, or,
    when they never move on the same pair, the first moves of the later one (up to 3) lie on the line of the
    earlier one's moves (`_fit`, within 1 px plus 10 percent on ones, else 2 px plus the motion), `gap` pairs
    apart at most."""
    ma = {q: _shift(pairs[q].matrices[k], size) for q, k in a.picks.items()}
    mb = {q: _shift(pairs[q].matrices[k], size) for q, k in b.picks.items()}
    both = set(ma) & set(mb)
    if both:
        return np.mean([np.abs(ma[q] - mb[q]).max() < 1 + 0.05 * np.abs(ma[q]).max() for q in both]) >= 0.8
    first, later = (ma, mb) if min(ma) < min(mb) else (mb, ma)
    if min(later) - max(first) > gap:
        return False
    for q in sorted(later)[:3]:
        expected, ones = _fit(first, q)
        if np.abs(later[q] - expected).max() >= (1 + 0.1 * np.abs(expected).max() if ones else 2 + np.abs(expected).max()):
            return False
    return True


def _merge(chains: list[Chain], pairs: list[Pair], size: tuple[int, int]) -> list[Chain]:
    """Chains that follow one track (`_agree`) joined into one, the stronger first: its states win where both have
    one, except a move over a redraw or a hold; pairs between them are redraws; moves that leave the line of
    their neighbours on ones become redraws (`_smooth`)."""
    out = list(chains)
    joined = True
    while joined:
        joined = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                if _agree(out[i], out[j], pairs, size):
                    a, b = out[i], out[j]
                    states = {q: REDRAW for q in range(min(min(a.states), min(b.states)), max(max(a.states), max(b.states)) + 1)}
                    states.update(b.states)
                    states.update({q: st for q, st in a.states.items() if not (st != MOVE and b.states.get(q) == MOVE)})
                    picks = {q: (a.picks if q in a.picks else b.picks)[q] for q, st in states.items() if st == MOVE}
                    moves = {q: _shift(pairs[q].matrices[k], size) for q, k in picks.items()}
                    _smooth(states, picks, moves)
                    out[i] = Chain(states, picks, b.regions | a.regions)
                    del out[j]
                    joined = True
                    break
            if joined:
                break
    return out


def _chains(lum: Tensor, pairs: list[Pair], tau: float, size: tuple[int, int], seed: float = 0.004,
            moves: int = 3) -> list[Chain]:
    """The chains of the shot, the strongest seeds first; a candidate a chain moves with is not used again. A chain
    needs `moves` moves."""
    used = set()
    out = []
    for s, p, k in sorted(((float(s), p, k) for p, pr in enumerate(pairs) for k, s in enumerate(pr.support) if k),
                          reverse=True):
        if s < seed:
            break
        if (p, k) in used:
            continue
        chain = _follow(lum, pairs, p, k, used, tau, size)
        used.add((p, k))
        if len(chain.picks) >= moves:
            used.update(chain.picks.items())
            out.append(chain)
    return _merge(out, pairs, size)


def _owned(lum: Tensor, pairs: list[Pair], chain: Chain, q: int, others: list[Tensor], tau: float,
           size: tuple[int, int]) -> float:
    """The share of the track's told pixels at pair `q` (on its region, where its reading and the identity's are
    over `2 tau` apart, `_apart`) that its reading explains, among those the motions `others` of the tracks already kept at
    that pair do not: its own content, occlusions by those tracks set aside. Its reading is the identity where it
    holds, its pick where it moves and the expected motion (`_fit`) where it is redrawn."""
    eye = torch.eye(3, dtype=torch.float64)
    state = chain.states[q]
    if state == MOVE:
        own = pairs[q].matrices[chain.picks[q]]
    else:
        own = _motion(_fit({p: _shift(pairs[p].matrices[k], size) for p, k in chain.picks.items()}, q)[0], size)
    r, shown, valid = _readings(lum[q:q + 1], lum[q + 1:q + 2], torch.stack([own, eye] + others).to(lum.device))
    weight = F.interpolate(chain.regions[q].to(lum.device)[None, None], scale_factor=CELL, mode='nearest')[0, 0]
    weight = F.pad(weight, (0, r.shape[-1] - weight.shape[-1], 0, r.shape[-2] - weight.shape[-2]))
    told = weight * (_apart(shown, 0, 1) > 2 * tau) * valid[0] * valid[1]
    e = (r <= tau) & valid
    mine, claimed = (e[1], e[2:].any(0)) if state == HOLD else (e[0], e[1:].any(0))
    return float((told * mine).sum() / (told * (mine | ~claimed)).sum().clamp(min=1e-9))


def _rigid(lum: Tensor, pairs: list[Pair], chain: Chain, kept: list[list[Tensor]], tau: float, size: tuple[int, int],
           ratio: float = 0.8) -> bool:
    """Whether a chain that holds somewhere steps rigidly: the median over its steps (moves and redraws) of the share
    of its own content its reading explains (`_owned`, `kept` the motions per pair of the tracks already kept) is at
    least `ratio` times the median over its holds. A chain that never holds is rigid."""
    share = {q: _owned(lum, pairs, chain, q, kept[q], tau, size) for q in chain.states}
    held = [x for q, x in share.items() if chain.states[q] == HOLD]
    steps = [x for q, x in share.items() if chain.states[q] != HOLD]
    return not held or float(np.median(steps)) >= ratio * float(np.median(held))


def _measure(frames: Tensor, qs: list[int], init: list[Tensor], regions: list[Tensor], model: str, tau: float,
             chunk: int = 4, span: list[int] | None = None) -> list[Tensor]:
    """The motions from frame q to frame q + span (1 by default) for q in `qs`, refined at full resolution from
    `init` with the renderer's kernel, on the pixels of their cells `regions` (weighted by them), with the threshold
    `tau` as the loss scale."""
    span = span or [1] * len(qs)
    out = []
    h, w = frames.shape[-2:]
    for i in range(0, len(qs), chunk):
        a = _luma(torch.stack([frames[q] for q in qs[i:i + chunk]]))
        b = _luma(torch.stack([frames[q + s] for q, s in zip(qs[i:i + chunk], span[i:i + chunk])]))
        weight = F.interpolate(torch.stack(regions[i:i + chunk])[:, None].to(frames.device), scale_factor=2 * CELL)
        weight = F.pad(weight, (0, w - weight.shape[-1], 0, h - weight.shape[-2]))
        out += list(_align(a, b, torch.stack(init[i:i + chunk]), weight, model, tau, 6, lanczos=True).cpu())
    return out


def _still(frames: Tensor, q: int, m: Tensor, region: Tensor, tau: float) -> bool:
    """Whether the identity explains frame `q + 1` from frame `q` on the cells `region` no worse than the motion
    `m` does (robust energies at full resolution, within 5 percent)."""
    a = _luma(frames[q:q + 1])[0, 0]
    b = _luma(frames[q + 1:q + 2])[0]
    moved, valid = geometry.warp(b, m)
    weight = F.interpolate(region[None, None].to(a.device), scale_factor=2 * CELL)[0, 0]
    weight = F.pad(weight, (0, a.shape[-1] - weight.shape[-1], 0, a.shape[-2] - weight.shape[-2])) * valid
    c = tau

    def energy(r: Tensor) -> float:
        return float((weight * r * r / (1 + (r / c) ** 2)).sum())
    return energy(b[0] - a) <= 1.05 * energy(moved[0] - a)


def _motions(frames: Tensor, chain: Chain, pairs: list[Pair], tau: float) -> tuple[list[Tensor], dict[int, str], str]:
    """Per pair, the track's motion and state: where it moves the pick refined at full resolution on the cells
    where it is decisive (`_measure`), the identity where it holds and outside the chain, and where it is redrawn
    the motion of the curve through its nearest moves (`_fit`). A chain that starts or ends on ones goes on as long
    as its content keeps moving (`_still`), however slowly, along the line of its moves. With the model:
    similarity when most moves are, else translation; every motion is projected on it."""
    size = tuple(frames.shape[-2:])
    eye = torch.eye(3, dtype=torch.float64)
    models = [pairs[q].models[k] for q, k in chain.picks.items()]
    model = 'similarity' if 2 * models.count('similarity') > len(models) else 'translation'
    qs = sorted(chain.picks)
    init = [torch.from_numpy(_project(pairs[q].matrices[chain.picks[q]].numpy(), model, size)) for q in qs]
    found = _measure(frames, qs, init, [pairs[q].decisive[chain.picks[q]] for q in qs], model, tau)
    moves = {q: _shift(m, size) for q, m in zip(qs, found)}
    states = dict(chain.states)
    for step, end in ((-1, qs[0]), (1, qs[-1])):
        region = chain.regions[end] if step == -1 else _carry(chain.regions[end], found[-1])
        q = end + step
        while 0 <= q < len(pairs) and end - step in moves and float(region.sum()) > 1:
            expected, _ = _fit(moves, q)
            m = _measure(frames, [q], [_motion(expected, size)], [region], model, tau)[0]
            if _still(frames, q, m, region, tau) or np.abs(_shift(m, size) - expected).max() > 2 + 0.1 * np.abs(expected).max():
                break
            states[q], moves[q], chain.regions[q] = MOVE, _shift(m, size), region
            region = _carry(region, m) if step == 1 else _carry(region, torch.linalg.inv(m))
            q += step
    out = []
    for q in range(len(pairs)):
        state = states.get(q, HOLD)
        shift = moves[q] if state == MOVE else _fit(moves, q)[0] if state == REDRAW else None
        out.append(eye if shift is None else torch.from_numpy(_project(_motion(shift, size).numpy(), model, size)))
    return out, states, model


def _solve(frames: Tensor, chain: Chain, pairs: list[Pair], tau: float, baselines: tuple[int, ...] = (2, 4)) -> tuple[list[Tensor], str]:
    """The track's matrix at every frame, one per run of held frames, solved jointly in least squares from its pair
    motions (`_motions`) and from motions measured on its region between frames `baselines` apart wherever it is
    not redrawn in between (kept within 1 px plus 5 percent of the chained pair motions), so it does not drift. Where the screen corners land is linear in the measurements; a
    measurement far from the first solution is dropped and the solve repeated. The first frame's matrix is the
    identity."""
    size = tuple(frames.shape[-2:])
    motions, states, model = _motions(frames, chain, pairs, tau)
    count = len(motions) + 1
    run = np.cumsum([0] + [states.get(q, HOLD) != HOLD for q in range(count - 1)])
    chained = [torch.eye(3, dtype=torch.float64)]
    for m in motions:
        chained.append(m @ chained[-1])
    measured = [(q, q + 1, m) for q, m in enumerate(motions) if run[q] != run[q + 1]]
    todo = [(n, n + b) for b in baselines for n in range(count - b) if run[n] != run[n + b] and n in chain.regions
            and all(states.get(q, HOLD) in (HOLD, MOVE) for q in range(n, n + b))]
    if todo:
        init = [chained[e] @ torch.linalg.inv(chained[n]) for n, e in todo]
        found = _measure(frames, [n for n, _ in todo], init, [chain.regions[n] for n, _ in todo], model, tau,
                         span=[e - n for n, e in todo])
        measured += [(n, e, m) for (n, e), m, m0 in zip(todo, found, init)
                     if np.abs(_shift(m, size) - _shift(m0, size)).max() < 1 + 0.05 * np.abs(_shift(m0, size)).max()]
    u = _corners(size)
    runs_ = int(run[-1]) + 1
    keep = measured
    for attempt in range(2):
        rows, rhs = [], []
        for n, e, m in keep:
            a = m.numpy()
            for k in range(4):
                for j in range(2):
                    row = np.zeros(8 * runs_)
                    row[8 * run[e] + 2 * k + j] = 1
                    row[8 * run[n] + 2 * k:8 * run[n] + 2 * k + 2] -= a[j, :2]
                    rows.append(row)
                    rhs.append(a[j, 2])
        rows, rhs = np.array(rows), np.array(rhs)
        rhs = rhs - rows[:, :8] @ u.reshape(-1)
        x = np.concatenate([u.reshape(-1), np.linalg.lstsq(rows[:, 8:], rhs, rcond=None)[0]]).reshape(runs_, 4, 2)
        err = [np.abs(x[run[e]] - (x[run[n]] @ m.numpy()[:2, :2].T + m.numpy()[:2, 2])).max() for n, e, m in keep]
        keep = [k for k, r in zip(keep, err) if r <= max(0.25, 4 * float(np.median(err)))]
    return [torch.from_numpy(_project(_from_corners(u, x[run[n]]), model, size)) for n in range(count)], model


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


def estimate(frames: Tensor) -> list[Track]:
    """Every compositing motion of a shot. See DESIGN.md, section 4.1.

    `frames` (N, 3, H, W) `uint16` on the GPU. Returns the identity track and every track followed over at least 3
    rigid moves whose steps are rigid (`_rigid`) and whose mean decisive share is at least `SUPPORT` (twice that
    for a track that holds somewhere: a stepped drawing is rarely a camera), the largest support first. A track's matrix at the first frame is the identity; frames where it holds carry exactly equal
    matrices, and it holds before its first move and after its last. Where its content is redrawn, its motion is
    inferred from its neighbouring moves, never taken from whatever else moved.
    """
    count, size, device = len(frames), tuple(frames.shape[-2:]), frames.device
    still = torch.eye(3, dtype=torch.float64, device=device).repeat(count, 1, 1)
    if count < 2:
        return [Track(still, 'identity', size, 0.0)]
    lum, half = _levels(frames)
    seeds = _seeds(half, size)
    tau = _noise(lum, seeds)
    pairs = _pairs(lum, half, seeds, tau)
    held = np.zeros(count - 1, dtype=bool)
    kept = [[] for _ in range(count - 1)]
    tracks = []
    for chain in _chains(lum, pairs, tau, size):
        support = sum(float(pairs[p].support[k]) for p, k in chain.picks.items()) / (count - 1)
        stepped = HOLD in chain.states.values()
        if support < SUPPORT * (2 if stepped else 1) or not _rigid(lum, pairs, chain, kept, tau, size):
            continue
        matrices, model = _solve(frames, chain, pairs, tau)
        for q in range(count - 1):
            m = matrices[q + 1] @ torch.linalg.inv(matrices[q])
            if chain.states.get(q) != HOLD and not torch.equal(matrices[q + 1], matrices[q]):
                kept[q].append(m)
        held |= np.array([chain.states.get(q) == HOLD for q in range(count - 1)])
        tracks.append(Track(torch.stack(matrices).to(device), model, size, support))
    identity = float(np.mean([0.0 if held[p] else float(pr.support[0]) for p, pr in enumerate(pairs)]))
    return sorted([Track(still, 'identity', size, identity)] + tracks, key=lambda t: -t.support)
