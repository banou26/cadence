"""A still part carried with the picture: frame structure that stays in place on screen (within a pixel a frame) over a
lasting run of source frames while the leading track moves, shown moved in an output. The reading of the check
`still` (DESIGN.md 4.5).

For source frame `n` of a shot (uint16, N x 3 x H x W) and its leading track (`cli._lead`), a pixel is PINNED where
- the frame is sharp there (`sharp`): within a pixel of a step over `evaluate.NEAR` between two neighbours, so that
  moving the picture by a pixel changes it by more than NEAR (a defocused edge spread over several pixels has none);
- its WIN x WIN window of luma stays in place within a pixel (the 3 x 3 range of the reference's interval test) from
  each frame to the next, a normalised correlation of FIT or more, over a run of LASTING frames or more through `n`,
  looked for SPAN frames on either side inside the shot. A correlation is blind to gain and offset, so credits that
  fade in and a picture that dims under a bar stay in place for it;
- the run contradicts the lead wherever the lead visibly moves it: on every frame pair of the run whose step moves the
  pixel `evaluate.REACH` px or more across the local structure, and on DECISIVE of them at least, the next frame moved
  back by that step correlates GAP less than in place. Where the pair's step is at most REACH px at the frame's corners
  (a slow pan) the step from `n` to the frame of the run is read instead, against frame `n`.
Every displacement but the slow pair's test at the frame's corners is read as the part of it the window's structure
can show (`visible`): on a straight edge the part across it, elsewhere all of it. A line moved along itself looks the
same to the window and to the eye, and a drawing that follows the camera contradicts it only on the pairs where it is
redrawn, never on all of them.

At an output at `t` (frame `n` its nearest), a pinned pixel is COUNTED where frame `n` covers the output under the lead
moved to `t`, the lead brought what the output shows there from FLOOR px or more away (visibly), the output lies over
NEAR from frame `n`'s pixel there, and it is EDGE px or more from the frame's edge (strips at the edge are the edge
check's). Counted pixels are judged inside the GRAPHIC REGIONS of frame `n` and the SPAN frames before it read so far:
every BLOCK px square that holds BLOCK pinned pixels or more (as many as a line across it), not a speck of a few pixels
that happens to stay in place.

Measured by the studies overlay1 and overlay2 (19 Dec 2026, on the PC `out/agents/overlay1/report.md`,
`overlay2/report.md`) on the seven reference episodes: the letterbox of Wistoria 18:45 (1913-s684) is counted on 215 of
its 256 outputs inside the shot, the credits of Re:Zero 0:07 (1911-s004) on every output from 7.4, those carried 2.3 px
too, where `carried blob` reads 48, under its bound of 50 (`cli.CARRIED`). Those counts are of the outputs inside the
shot (the study read none past its ends); with them, of the two outputs past each shot's ends one is counted (128.2 and
70.2: 216 of 258 for the letterbox; still1-repair's golden run, 20 Dec 2026).
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from . import evaluate, geometry, layers
from . import tracks as tracks_
from .model import Track

# The window of the place test and of the structure tensor (px).
WIN = 7
# In place: same structure over 24 codes of contrast under a few codes of noise correlates above 0.97 (overlay1); 0.9
# leaves room for the encoder.
FIT = 0.9
# Proven: the window moved by the lead's step correlates this much less than in place.
GAP = 0.2
# A run of 6 source frames is longer than a drawing's hold on fours (drawings are held 2, 3 or 4 frames).
LASTING = 6
SPAN = 6
DECISIVE = 2
# Counted at a visible carry of a pixel or more; the row also counts from half a pixel (lyrics and a caption carried
# 0.8 px on slow pans: overlay1), for a later bound.
FLOOR = 1.0
HALF = 0.5
# The band at the frame's edge left to the edge check (`cli.Policy.edge_deep` by default: the owner's decision of
# 11 Dec that strips of a few rows there are not damage; without it 1909-s757 counted its bottom rows). Fixed: it does
# not follow `--edge-depth`.
EDGE = 8
# A graphic region: a square of BLOCK px holding BLOCK pinned pixels (specks of 20 to 60 px reached the window bound
# without it, overlay1).
BLOCK = 63
KEYS = ('pinned', 'pinned blob', 'pinned carry', 'pinned half blob', 'pinned anywhere blob')


def luma(frame: Tensor) -> Tensor:
    """Frame (3 x H x W, uint16 or float) as luma in [0, 1] (H x W)."""
    x = frame.float() / 65535 if frame.dtype == torch.uint16 else frame.float()
    return (x * torch.tensor(tracks_.LUMA, device=x.device, dtype=x.dtype)[:, None, None]).sum(0)


def _box(x: Tensor) -> Tensor:
    return F.avg_pool2d(x[None, None], WIN, 1, WIN // 2, count_include_pad=False)[0, 0]


def _stats(a: Tensor) -> tuple[Tensor, Tensor]:
    ma = _box(a)
    return ma, (_box(a * a) - ma * ma).clamp(min=0)


def _ncc(a: Tensor, ma: Tensor, va: Tensor, b: Tensor) -> Tensor:
    mb = _box(b)
    vb = (_box(b * b) - mb * mb).clamp(min=0)
    return (_box(a * b) - ma * mb) / (va * vb).clamp(min=1e-12).sqrt()


def _shifted(b: Tensor, dy: int, dx: int) -> Tensor:
    h, w = b.shape
    pad = F.pad(b[None, None], (1, 1, 1, 1), mode='replicate')[0, 0]
    return pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]


def _place(a: Tensor, ma: Tensor, va: Tensor, b: Tensor) -> Tensor:
    """The best correlation of `a`'s window with `b`'s at the same place moved a pixel or less."""
    best = None
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            c = _ncc(a, ma, va, _shifted(b, dy, dx))
            best = c if best is None else torch.maximum(best, c)
    return best


def tensor(y: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The structure tensor of luma `y` summed over the WIN x WIN window (jxx, jxy, jyy) and its larger eigenvalue."""
    p = F.pad(y[None, None], (1, 1, 1, 1), mode='replicate')[0, 0]
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) / 2
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) / 2
    jxx, jxy, jyy = _box(gx * gx), _box(gx * gy), _box(gy * gy)
    return jxx, jxy, jyy, (jxx + jyy + ((jxx - jyy) ** 2 + 4 * jxy * jxy).sqrt()) / 2


def visible(dx: Tensor, dy: Tensor, j: tuple) -> Tensor:
    """The part of the displacement (dx, dy) that the structure `j` (`tensor`) can show: sqrt(d' J d / l1)."""
    jxx, jxy, jyy, l1 = j
    return ((jxx * dx * dx + 2 * jxy * dx * dy + jyy * dy * dy) / l1.clamp(min=1e-12)).clamp(min=0).sqrt()


def _far(step: Tensor, size: tuple[int, int], j: tuple) -> Tensor:
    """Where `step` moves a pixel REACH px or more across the structure `j`."""
    sx, sy = geometry.grid(step, size, j[0].device)
    xs, ys = geometry.grid(torch.eye(3, device=j[0].device, dtype=torch.float64), size, j[0].device)
    return visible((sx - xs).float(), (sy - ys).float(), j) >= evaluate.REACH


def sharp(frame: Tensor) -> Tensor:
    """Bool (H x W): within a pixel of a step over NEAR (any channel) between two pixels side by side or one above
    the other."""
    x = frame.float() / 65535 if frame.dtype == torch.uint16 else frame.float()
    dx = (x[:, :, 1:] - x[:, :, :-1]).abs().amax(0) > evaluate.NEAR
    dy = (x[:, 1:, :] - x[:, :-1, :]).abs().amax(0) > evaluate.NEAR
    step = torch.zeros(x.shape[-2:], dtype=torch.bool, device=x.device)
    step[:, 1:] |= dx
    step[:, :-1] |= dx
    step[1:, :] |= dy
    step[:-1, :] |= dy
    return F.max_pool2d(step[None, None].float(), 3, 1, 1)[0, 0] > 0


def region(pin: Tensor) -> Tensor:
    """Bool (H x W): every BLOCK x BLOCK square that holds at least BLOCK of the pinned pixels `pin`."""
    def count(mask: Tensor) -> Tensor:
        # One extra zero at the top and left makes the integral image half open, including at the frame edge.
        r = BLOCK // 2
        padded = F.pad(mask.int(), (r + 1, r, r + 1, r))
        sums = padded.cumsum(0, dtype=torch.int32).cumsum(1, dtype=torch.int32)
        rows = sums[BLOCK:] - sums[:-BLOCK]
        return rows[:, BLOCK:] - rows[:, :-BLOCK]

    return count(count(pin) >= BLOCK) > 0


def _most(mask: Tensor) -> int:
    """The most pixels of `mask` in one `evaluate.WINDOW` px window, the window cut by the frame's edge counted as
    the mean of what it holds (the studies' count, kept so the row is theirs to the pixel)."""
    k = evaluate.WINDOW
    return round(float(F.avg_pool2d(mask[None, None].float(), k, 1, k // 2, count_include_pad=False).max()) * k * k)


class Reader:
    """The reading of one moved attempt: `reader(image, n, t)` gives the row fields (KEYS) of the output `image` at
    `t` (float, 3 x H x W, as written before any hold) of frame `n`, outputs asked in time order. `frames` are the
    shot's (uint16), `lead` its leading track, `ends` the render's (`tracks.sample`). What a frame needs is read once:
    each frame's luma and each pair's maps while within SPAN + 1 frames of the frame asked, each frame's pinned map and
    region for the outputs of that frame and the SPAN frames after it. The outputs past the shot's first and last frame
    (`t` under 0 or over N - 1: an episode gives a shot those from -0.5 to N - 0.5) are frame 0 or N - 1 moved by the
    track gone on at its end speed (`tracks.sample`), up to half a step, and are read as the others, from that frame,
    whose run and proof are those of the outputs beside it inside the shot. With `ends` the track holds there: they
    are their frame unmoved, carry nothing, and are not read."""

    def __init__(self, frames: Tensor, lead: Track, ends: bool = False):
        self.frames, self.lead, self.ends = frames, lead, ends
        self.size = tuple(frames.shape[-2:])
        self.ys, self.pairs, self.regions, self.n = {}, {}, {}, None

    def _luma(self, m: int) -> Tensor:
        if m not in self.ys:
            self.ys[m] = luma(self.frames[m])
        return self.ys[m]

    def _step(self, n: int, m: int) -> Tensor:
        return self.lead.matrices[m] @ geometry.inv(self.lead.matrices[n])

    def _pair(self, k: int) -> tuple[Tensor, Tensor, Tensor]:
        """Between frames k and k + 1: where the structure stays in place within a pixel, where in addition the lead's
        step moves it REACH px or more across and frame k + 1 moved back by it correlates GAP less, and where that
        step moves it REACH px or more across."""
        if k not in self.pairs:
            a, b = self._luma(k), self._luma(k + 1)
            ma, va = _stats(a)
            place = _place(a, ma, va, b)
            step = self._step(k, k + 1)
            far = _far(step, self.size, tensor(a))
            told = far & (_ncc(a, ma, va, geometry.warp(b, step)[0]) <= place - GAP) if far.any() else far
            self.pairs[k] = (place >= FIT, told & (place >= FIT), far)
        return self.pairs[k]

    def pins(self, n: int) -> Tensor:
        """Frame `n`'s pinned pixels (bool, H x W)."""
        a = self._luma(n)
        ma, va = _stats(a)
        jn = tensor(a)
        corners = geometry.corners(self.size, self.lead.matrices.device)
        run = torch.ones(self.size, dtype=torch.int32, device=a.device)
        decisive, tested = torch.zeros_like(run), torch.zeros_like(run)
        structure = sharp(self.frames[n])
        for direction in (1, -1):
            alive = structure.clone()
            for j in range(1, SPAN + 1):
                m = n + direction * j
                if not 0 <= m < len(self.frames):
                    break
                place, told, far = self._pair(min(m, m - direction))
                alive = alive & place
                run += alive.int()
                step = self._step(m - direction, m)
                # At exactly REACH only edges perfectly perpendicular to the move can show the full step.
                if float((geometry.apply(step, corners) - corners).norm(dim=-1).max()) <= evaluate.REACH:
                    whole = self._step(n, m)
                    told = far = _far(whole, self.size, jn)
                    if far.any():
                        b = self._luma(m)
                        here = _place(a, ma, va, b)
                        told = far & (here >= FIT) & (_ncc(a, ma, va, geometry.warp(b, whole)[0]) <= here - GAP)
                decisive += (alive & told).int()
                tested += (alive & far).int()
                if not alive.any():
                    break
        return structure & (run >= LASTING) & (decisive >= DECISIVE) & (decisive == tested)

    def read(self, image: Tensor, n: int, t: float) -> tuple[Tensor, Tensor, Tensor]:
        """The graphic regions of frame `n` and the frames before it, the visible carry of every pixel at `t`, and
        frame `n`'s pinned pixels the output shows moved at any carry (each bool or float, H x W)."""
        if self.n != n:
            self.n = n
            for cache in (self.ys, self.pairs):
                for k in [k for k in cache if abs(k - n) > SPAN + 1]:
                    del cache[k]
            self.pin = self.pins(n)
            self.regions = {m: r for m, r in self.regions.items() if 0 <= n - m <= SPAN} | {n: region(self.pin)}
            self.union = torch.stack(list(self.regions.values())).any(0)
            self.tensor = tensor(self._luma(n))
        size, device = self.size, image.device
        a = self.lead.matrices[n] @ geometry.inv(tracks_.sample(self.lead, t, self.ends))
        sx, sy = geometry.grid(a, size, device)
        xs, ys = geometry.grid(torch.eye(3, device=device, dtype=torch.float64), size, device)
        carry = visible((sx - xs).float(), (sy - ys).float(), self.tensor)
        h, w = size
        inside = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
        inside[:EDGE] = inside[-EDGE:] = False
        inside[:, :EDGE] = inside[:, -EDGE:] = False
        seen = (image.float() - self.frames[n].float() / 65535).abs().amax(0) > evaluate.NEAR
        return self.union, carry, self.pin & inside & seen

    def __call__(self, image: Tensor, n: int, t: float) -> dict:
        if self.ends and not 0 < t < len(self.frames) - 1:
            return dict.fromkeys(KEYS, 0) | {'pinned carry': 0.0}
        union, carry, base = self.read(image, n, t)
        counted = base & (carry >= FLOOR)
        held = counted & union
        return {'pinned': int(held.sum()), 'pinned blob': _most(held) if held.any() else 0,
                'pinned carry': float(carry[held].max()) if held.any() else 0.0,
                'pinned half blob': _most(base & (carry >= HALF) & union),
                'pinned anywhere blob': _most(counted) if counted.any() else 0}


def _complete_regions(changed: Tensor, seen: Tensor, safe: Tensor) -> Tensor:
    """Take a connected change only if it touches a carried stroke and every pixel can stay in place."""
    labels, count = layers.components(changed, eight=True)
    take = torch.zeros(count + 1, dtype=torch.bool, device=labels.device)
    take[labels[seen].long()] = True
    take[labels[changed & ~safe].long()] = False
    take[0] = False
    return take[labels.long()]


def local_hold(reader: Reader, image: Tensor, n: int, t: float, tau: float, limit: int) -> tuple[Tensor, dict]:
    """Restore stationary strokes on an in-between translation of less than one pixel.

    Copy only pixels of frame n at their own coordinates. A pin or a neighbouring pixel proven
    stationary can support a rim the width of the resampling kernel, within NEAR of the other
    bracketing frame's range. Never split a connected change over NEAR, including across a diagonal.
    Thus every exterior neighbour of a restored pixel differs from the source by at most NEAR.
    Report any remaining carried patch for the caller's whole-output fallback.
    """
    frames, lead = reader.frames, reader.lead
    if lead.model != 'translation' or not 0 < t < len(frames) - 1 or t == n:
        return image, {}
    motion = lead.matrices[n] @ geometry.inv(tracks_.sample(lead, t, reader.ends))
    if not geometry.is_translation(motion) or not 0 < float(motion[:2, 2].norm()) < FLOOR:
        return image, {}
    union, _, base = reader.read(image, n, t)
    seen = base & union
    if not seen.any() or (before := _most(seen)) <= limit:
        return image, {}

    here = frames[n].float() / 65535
    b = n + (1 if t > n else -1)
    other = frames[b].float() / 65535
    residual, _ = geometry.interval_residual(here, other, torch.eye(3, dtype=torch.float64, device=image.device))
    moved, valid = geometry.interval_residual(here, other, lead.matrices[b] @ geometry.inv(lead.matrices[n]))
    close = layers.dilate(reader.pin & union, geometry.LOBES)
    still = close & valid & (residual <= tau) & (moved > 2 * tau)
    rim = close | layers.dilate(still, geometry.LOBES)
    safe = union & (residual <= evaluate.NEAR) & (rim | (layers.dilate(close, geometry.LOBES) & (residual <= tau)))
    safe[:EDGE] = safe[-EDGE:] = False
    safe[:, :EDGE] = safe[:, -EDGE:] = False
    changed = (image - here).abs().amax(0) > evaluate.NEAR
    keep = _complete_regions(changed, seen, safe)
    remaining = seen & ~keep
    row = {'local before': before, 'local pixels': int(keep.sum()),
           'local remaining': _most(remaining) if remaining.any() else 0}
    return torch.where(keep[None], here, image), row
