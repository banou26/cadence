"""How far a frame that fills the edge of a moved output sits from the frame it continues, at the seam."""

import math
from collections import OrderedDict
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from . import geometry
from .model import Track

BAND = 16
PIECE = 64
SEARCH = 6
SIGMAS = (3.0, 1.5, 0.7)
TRUST = 200
SEEN = 1.0


def _gauss(sigma: float, device) -> tuple[Tensor, int]:
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum(), r


def _grad(y: Tensor) -> tuple[Tensor, Tensor]:
    p = F.pad(y[None, None], (1, 1, 1, 1), mode='replicate')[0, 0]
    return (p[1:-1, 2:] - p[1:-1, :-2]) / 2, (p[2:, 1:-1] - p[:-2, 1:-1]) / 2


def _read(img: Tensor, a: Tensor, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """`img` (H, W) read bilinear at `a` @ (x, y, 1), and whether each point lies within its outer pixel centres."""
    h, w = img.shape
    d = a[2, 0] * x + a[2, 1] * y + a[2, 2]
    sx, sy = (a[0, 0] * x + a[0, 1] * y + a[0, 2]) / d, (a[1, 0] * x + a[1, 1] * y + a[1, 2]) / d
    inside = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    g = torch.stack([sx * 2 / (w - 1) - 1, sy * 2 / (h - 1) - 1], -1).float().reshape(1, -1, x.shape[-1], 2)
    v = F.grid_sample(img[None, None], g, mode='bilinear', padding_mode='border', align_corners=True)
    return v.reshape(x.shape), inside


class Seam:
    """The displacement of the frames that fill a moved shot's edge against the frame they continue there.

    Along each side, frame `n`'s outer BAND px are cut into pieces PIECE px long. Frame `m`, placed on them by the
    track (M(m) M(n)^-1), is fitted to frame `n` per piece on the mean of the three channels in 8 bit codes: an integer
    search over +-SEARCH px on the picture blurred at SIGMAS[0], then Gauss-Newton steps at SIGMAS[1] and SIGMAS[2],
    each piece's mean difference taken out first (a change of tone between the frames is not a shift). The shift
    is kept only in the directions where frame `n`'s piece has gradient to measure by: an eigenvalue of its structure
    tensor at the finest scale over TRUST tau^2 for the shot's noise tau in codes (`noise()`, asked once, when the
    first piece is read: a shift error under 0.1 px). A piece m
    covers under half of, or with no such direction, reads nothing; nor does a piece whose mean mismatch at no shift
    (the tone taken out, at SIGMAS[2]) is not over SEEN tau: whatever shift fits it best, frame m continues frame n
    there within the shot's noise, the difference the converter itself calls a match, and no line a looker can follow
    breaks there (the synthetic pan of test_episode at 25 fps, decoded from a lossy file: 1.2 px fitted to a mismatch
    of 1.1 codes, noise 3; every fault the looks named reads 5.6 codes or more, edge2's rows). Measured on the 193
    moved shots of runs 1898 to 1904 (edge2, 8 Dec 2026): a shift put in by hand is found within 0.25 px on 99.5% of
    the pieces where the picture continues, and a tone raised 3 codes moves no reading."""

    def __init__(self, frames: Tensor, track: Track, noise: Callable[[], float], kept: int = 32):
        self.frames, self.track, self.noise, self.tau, self.kept = frames, track, noise, None, kept
        self.lumas, self.readings, self.raws = OrderedDict(), {}, {}
        h, w = frames.shape[-2:]
        self.size = (h, w)

    def _luma(self, i: int, sigma: float) -> Tensor:
        key = (i, sigma)
        if key not in self.lumas:
            frame = self.frames[i]
            y = (frame if frame.is_floating_point() else frame.float() / 65535).float().mean(0) * 255
            k, r = _gauss(sigma, y.device)
            y = F.conv2d(F.pad(y[None, None], (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1))
            self.lumas[key] = F.conv2d(F.pad(y, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1))[0, 0]
            if len(self.lumas) > self.kept:
                self.lumas.popitem(last=False)
        self.lumas.move_to_end(key)
        return self.lumas[key]

    def _band(self, side: int) -> tuple[Tensor, Tensor, list[int]]:
        """Frame `n`'s band along `side` (0 left, 1 right, 2 top, 3 bottom): x and y (pieces, PIECE, BAND) and the
        pieces' starts along the seam."""
        h, w = self.size
        long = h if side < 2 else w
        starts = list(range(0, long - PIECE + 1, PIECE))
        if starts[-1] + PIECE < long:
            starts.append(long - PIECE)
        dev = self.frames.device
        along = (torch.tensor(starts, device=dev, dtype=torch.float64)[:, None, None]
                 + torch.arange(PIECE, device=dev, dtype=torch.float64)[None, :, None]).expand(-1, PIECE, BAND)
        c = torch.arange(BAND, device=dev, dtype=torch.float64)
        inward = (c, w - 1 - c, c, h - 1 - c)[side][None, None, :].expand(len(starts), PIECE, BAND)
        x, y = (inward, along) if side < 2 else (along, inward)
        return x.contiguous(), y.contiguous(), starts

    def reading(self, n: int, m: int, side: int) -> tuple[list[int], Tensor, Tensor]:
        """The pieces' starts along `side`, the length of each one's shift of `m` against `n` (px, NaN where it reads
        nothing) and each one's mean mismatch at no shift (codes)."""
        key = (n, m, side)
        if key in self.readings:
            return self.readings[key]
        self.tau = self.noise() if self.tau is None else self.tau
        a = (self.track.matrices[m] @ geometry.inv(self.track.matrices[n])).double()
        x, y, starts = self._band(side)
        count, dev = len(starts), x.device
        ix, iy = x.long(), y.long()
        nv, mb = self._luma(n, SIGMAS[0])[iy, ix], self._luma(m, SIGMAS[0])
        s = torch.arange(-SEARCH, SEARCH + 1, device=dev, dtype=torch.float64)
        sx, sy = (v.flatten() for v in torch.meshgrid(s, s, indexing='xy'))
        k = len(sx)
        mv, inside = _read(mb, a, (x[None] + sx[:, None, None, None]).reshape(k * count, PIECE, BAND),
                           (y[None] + sy[:, None, None, None]).reshape(k * count, PIECE, BAND))
        mv, wv = mv.reshape(k, count, PIECE, BAND), inside.reshape(k, count, PIECE, BAND).float()
        cnt = wv.sum((2, 3)).clamp(min=1)
        ssd = (wv * (mv - nv) ** 2).sum((2, 3)) / cnt - ((wv * (mv - nv)).sum((2, 3)) / cnt) ** 2
        ssd = torch.where(wv.sum((2, 3)) >= 0.5 * PIECE * BAND, ssd, torch.full_like(ssd, math.inf))
        score = ssd * (1 + 0.01 * (sx ** 2 + sy ** 2)).float()[:, None]
        best = score.argmin(0)
        d, ok = torch.stack([sx[best], sy[best]], -1), torch.isfinite(score.min(0).values)
        for sigma, steps in ((SIGMAS[1], 3), (SIGMAS[2], 4)):
            yn = self._luma(n, sigma)
            gxf, gyf = _grad(yn)
            nv, ms = yn[iy, ix], self._luma(m, sigma)
            gx0, gy0 = gxf[iy, ix], gyf[iy, ix]
            for _ in range(steps):
                mv, inside = _read(ms, a, x + d[:, 0, None, None], y + d[:, 1, None, None])
                wv = inside.float()
                c = wv.sum((1, 2), keepdim=True).clamp(min=1)
                r = mv - nv
                r = r - (wv * r).sum((1, 2), keepdim=True) / c
                gx = gx0 - (wv * gx0).sum((1, 2), keepdim=True) / c
                gy = gy0 - (wv * gy0).sum((1, 2), keepdim=True) / c
                g = torch.stack([(wv * gx * gx).sum((1, 2)), (wv * gx * gy).sum((1, 2)), (wv * gx * gy).sum((1, 2)),
                                 (wv * gy * gy).sum((1, 2))], -1).reshape(count, 2, 2).double()
                b = torch.stack([(wv * gx * r).sum((1, 2)), (wv * gy * r).sum((1, 2))], -1).double()
                lam, vec = torch.linalg.eigh(g)
                keep = lam > torch.maximum(lam[:, 1:] * 1e-3, torch.full_like(lam, 1e-6))
                coef = torch.where(keep, (vec.transpose(1, 2) @ b[..., None])[..., 0] / lam.clamp(min=1e-9), 0)
                d = d + (-(vec @ coef[..., None])[..., 0]).clamp(-2, 2)
        trusted = lam > TRUST * self.tau ** 2
        proj = (vec.transpose(1, 2) @ d[..., None])[..., 0]
        d = (vec @ torch.where(trusted, proj, 0)[..., None])[..., 0]
        mv, inside = _read(ms, a, x, y)
        wv = inside.float()
        c = wv.sum((1, 2)).clamp(min=1)
        r = mv - nv
        r = r - ((wv * r).sum((1, 2)) / c)[:, None, None]
        miss = (wv * r.abs()).sum((1, 2)) / c
        seen = ok & (wv.mean((1, 2)) >= 0.5) & trusted.any(1)
        valid = seen & (miss > SEEN * self.tau)
        self.raws[key] = torch.where(seen, d.norm(dim=1), torch.nan)
        self.readings[key] = starts, torch.where(valid, d.norm(dim=1), torch.nan), miss
        return self.readings[key]

    def off(self, fills: tuple, deep: int) -> tuple[float, int, int, int, int] | None:
        """The largest reading among the pieces at least `deep` px deep that the fills of one output (`render.at`'s
        'fills') reach, as (px, depth, m, side, the piece's start along the seam), or None when no such piece reads.
        A piece's depth is how far the fill reaches into the frame there, in px from its nearest edge, counted over
        the fill's pixels whose place in frame `n` lies along the piece."""
        n, _, back, taken = fills
        h, w = self.size
        best = None
        for m, side, take in taken:
            rows, cols = torch.where(take)
            depth = torch.minimum(torch.minimum(rows, h - 1 - rows), torch.minimum(cols, w - 1 - cols)) + 1
            if not len(depth) or int(depth.max()) < deep:
                continue
            sx, sy = geometry.grid(self.track.matrices[n] @ back, self.size, take.device)
            along = (sy if side < 2 else sx)[rows, cols]
            starts, read, _ = self.reading(n, m, side)
            st = torch.tensor(starts, device=take.device, dtype=along.dtype)
            inp = (along[None] >= st[:, None]) & (along[None] < st[:, None] + PIECE)
            reach = torch.where(inp, depth[None], 0).amax(1)
            hit = (reach >= deep) & ~torch.isnan(read)
            if not bool(hit.any()):
                continue
            j = int(torch.where(hit, read, -1.0).argmax())
            if best is None or float(read[j]) > best[0]:
                best = (float(read[j]), int(reach[j]), m, side, starts[j])
        return best

    def pieces(self, fills: tuple, deep: int = 1) -> list[list]:
        """Every piece that the fills of one output (`render.at`'s 'fills') reach, whatever its depth, as [m, side,
        start, depth, reading, mismatch]: the reading without the term (px, None where the piece reads nothing for
        want of cover or gradient) and the mismatch at no shift (codes), so that a level of depth and of the term can
        be chosen later (`cli.edge`: a piece counts when its depth is at least the level, its reading over OFF and its
        mismatch over SEEN tau). Only the fills that reach `deep` px are read (each (n, m, side) read costs a search)."""
        n, _, back, taken = fills
        h, w = self.size
        out = []
        for m, side, take in taken:
            rows, cols = torch.where(take)
            if not len(rows):
                continue
            depth = torch.minimum(torch.minimum(rows, h - 1 - rows), torch.minimum(cols, w - 1 - cols)) + 1
            if int(depth.max()) < deep:
                continue
            sx, sy = geometry.grid(self.track.matrices[n] @ back, self.size, take.device)
            along = (sy if side < 2 else sx)[rows, cols]
            starts, _, miss = self.reading(n, m, side)
            raw = self.raws[n, m, side]
            st = torch.tensor(starts, device=take.device, dtype=along.dtype)
            inp = (along[None] >= st[:, None]) & (along[None] < st[:, None] + PIECE)
            reach = torch.where(inp, depth[None], 0).amax(1).tolist()
            raw, miss = raw.tolist(), miss.tolist()
            out += [[m, side, starts[j], reach[j], None if math.isnan(raw[j]) else round(raw[j], 4), round(miss[j], 3)]
                    for j in range(len(starts)) if reach[j] > 0]
        return out
