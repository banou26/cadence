"""Synthetic shots with exact ground truth, composited by the shot model. See DESIGN.md, sections 3 and 4.5.

The art is procedural and evaluated at continuous track coordinates, so every layer of every source frame and
every truth frame is drawn afresh at its own transform, never resampled from another image. A pixel averages
SUB x SUB point samples, each with a coverage ramp one sample wide so an edge moves continuously, filtered by a
box and a Gaussian of BLUR px before it is taken to the pixel grid. Lengths are given for 1080 lines and scale
with the frame height; ink and the finest texture are in pixels.
"""

import math
from functools import cache, lru_cache
from typing import Callable, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .io import to_u16
from .model import Layer, Track

SCENES = ('still', 'pan', 'tilt', 'follow', 'follow_world', 'multiplane', 'stepped_zoom', 'stepped_parallax')
SUB = 3
BLUR = 0.6
INK = 2.5
FINEST = 5.0
GRAIN = 1 / 255
BAND = 1 << 22
INK_RGB = (0.11, 0.09, 0.13)


def _taps() -> list[float]:
    radius = math.ceil(3 * BLUR * SUB)
    g = np.exp(-0.5 * (np.arange(-radius, radius + 1) / (BLUR * SUB)) ** 2)
    return np.convolve(g / g.sum(), np.full(SUB, 1 / SUB)).tolist()


TAPS = _taps()
HALF = (len(TAPS) - 1) // 2


class SynthShot(NamedTuple):
    """A synthetic shot and its exact ground truth.

    `frames` (N, 3, H, W) uint16 is the 24 fps input with grain, `clean` the same frames without it. `truth[k]` is
    the grain free frame at `times[k]` (= 0.4 k, every k with 0.4 k <= N - 1): the drawings of the nearest frame
    `n = round(t)` placed by each track's true continuous matrix at t. For a track that steps, frame n shows the
    true matrix at the centre time of its run of equal matrices. `tracks` are listed back to front. `layers(n)`
    gives frame n's layers, one per track in the same order, drawn on demand (the last few are cached, so treat the
    tensors as read only). `clean[n]` is the composite of `layers(n)` to rounding; for a shot made with `post`, the
    frames and the truth are composited before the filter, so that holds only away from the edges of the layers.
    """
    name: str
    frames: Tensor
    clean: Tensor
    truth: Tensor
    times: Tensor
    tracks: list[Track]
    layers: Callable[[int], list[Layer]]


class _Element(NamedTuple):
    timing: np.ndarray
    box: Callable[[int], tuple[float, float, float, float] | None]
    draw: Callable[[Tensor, float, int], tuple[Tensor, Tensor]]


class _Plane(NamedTuple):
    model: str
    path: Callable[[float], np.ndarray]
    shown: np.ndarray
    elements: list[_Element]


@cache
def _rgb(colour: tuple[float, float, float], device: torch.device) -> Tensor:
    return torch.tensor(colour, dtype=torch.float32, device=device)[:, None, None]


def _jitter(rng: np.random.Generator, colour: tuple, amount: float = 0.03) -> tuple[float, float, float]:
    return tuple(float(c) for c in np.clip(np.array(colour) + rng.uniform(-amount, amount, 3), 0.06, 0.92))


def _near(colour: tuple, codes: tuple) -> tuple[float, float, float]:
    return tuple(c + e / 255 for c, e in zip(colour, codes))


def _translate(x: float, y: float) -> np.ndarray:
    m = np.eye(3)
    m[0, 2], m[1, 2] = x, y
    return m


def _zoom(scale: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[scale, 0, cx * (1 - scale)], [0, scale, cy * (1 - scale)], [0, 0, 1]])


def _runs(lengths: list[int], n: int) -> tuple[np.ndarray, np.ndarray]:
    index, centre, first = np.zeros(n, int), np.zeros(n), 0
    for k, length in enumerate(lengths):
        last = min(first + length, n) - 1
        index[first:last + 1], centre[first:last + 1] = k, (first + last) / 2
        first = last + 1
        if first >= n:
            break
    return index, centre


def _region(path: Callable, size: tuple[int, int], n: int, margin: float = 16.0) -> tuple[float, ...]:
    h, w = size
    corners = np.array([[-margin, w - 1 + margin, -margin, w - 1 + margin],
                        [-margin, -margin, h - 1 + margin, h - 1 + margin], [1, 1, 1, 1]])
    points = []
    for t in np.linspace(0, max(n - 1, 0), 4 * n + 1):
        p = np.linalg.solve(path(t), corners)
        points.append(p[:2] / p[2])
    p = np.concatenate(points, 1)
    return float(p[0].min()), float(p[1].min()), float(p[0].max()), float(p[1].max())


# Shapes: signed distances in track units, negative inside, each (1, h, w).

def _local(u: Tensor, c: tuple, angle: float) -> tuple[Tensor, Tensor]:
    x, y = u[0:1] - c[0], u[1:2] - c[1]
    if angle == 0:
        return x, y
    cs, sn = math.cos(angle), math.sin(angle)
    return cs * x + sn * y, cs * y - sn * x


def _circle(u: Tensor, c: tuple, r: float) -> Tensor:
    return torch.hypot(u[0:1] - c[0], u[1:2] - c[1]) - r


def _box_distance(x: Tensor, y: Tensor, a, b) -> Tensor:
    qx, qy = x.abs() - a, y.abs() - b
    return torch.hypot(qx.clamp(min=0), qy.clamp(min=0)) + torch.maximum(qx, qy).clamp(max=0)


def _ellipse_distance(x: Tensor, y: Tensor, a, b, centre) -> Tensor:
    k0 = torch.hypot(x / a, y / b)
    k1 = torch.hypot(x / (a * a), y / (b * b))
    return torch.where(k1 > 1e-6, k0 * (k0 - 1) / k1.clamp(min=1e-6), centre)


def _box(u: Tensor, c: tuple, half: tuple, angle: float = 0.0, radius: float = 0.0) -> Tensor:
    x, y = _local(u, c, angle)
    return _box_distance(x, y, half[0] - radius, half[1] - radius) - radius


def _ellipse(u: Tensor, c: tuple, radii: tuple, angle: float = 0.0) -> Tensor:
    return _ellipse_distance(*_local(u, c, angle), *radii, -min(radii))


def _segment(u: Tensor, a: tuple, b: tuple, r: float) -> Tensor:
    bx, by = b[0] - a[0], b[1] - a[1]
    px, py = u[0:1] - a[0], u[1:2] - a[1]
    k = ((px * bx + py * by) / (bx * bx + by * by)).clamp(0, 1)
    return torch.hypot(px - bx * k, py - by * k) - r


def _cover(d: Tensor, px: float) -> Tensor:
    """Coverage of the inside of `d`, ramped over one point sample (px / SUB track units)."""
    return (0.5 - d * (SUB / px)).clamp(0, 1)


def _soft(d: Tensor, width: float) -> Tensor:
    x = (0.5 - d / width).clamp(0, 1)
    return x * x * (3 - 2 * x)


def _over(top: tuple[Tensor, Tensor], under: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
    return top[0] + top[1] * under[0], top[1] * under[1]


def _opaque(alpha: Tensor, colour: Tensor) -> tuple[Tensor, Tensor]:
    return alpha * colour, 1 - alpha


def _inked(parts: list[tuple[Tensor, tuple]], lines: list[Tensor], px: float) -> tuple[Tensor, Tensor]:
    """Cel parts back to front, each a flat fill with an ink outline, then inner ink lines on top."""
    ink, out = _rgb(INK_RGB, parts[0][0].device), None
    for d, colour in parts:
        fill, edge = _cover(d, px), _cover(d.abs() - INK / 2, px)
        top = (edge * ink + (1 - edge) * fill * _rgb(colour, d.device), (1 - edge) * (1 - fill))
        out = top if out is None else _over(top, out)
    for d in lines:
        out = _over(_opaque(_cover(d, px), ink), out)
    return out


# Textures: functions of track coordinates u (2, h, w) and the pixel size px, giving a colour offset.

def _noise(rng: np.random.Generator, region: tuple, octaves: list[tuple[float, float]], device) -> Callable:
    """Soft value noise summed over (wavelength, amplitude) octaves: random lattice values, bicubic between them.

    Each octave has its own random rotation and a lattice table covering `region`, so it never repeats.
    """
    x0, y0, x1, y1 = region
    tables = []
    for wavelength, amplitude in octaves:
        a = rng.uniform(0, 2 * math.pi)
        cs, sn = math.cos(a) / wavelength, math.sin(a) / wavelength
        dx, dy = np.array([0, x1 - x0, 0, x1 - x0]), np.array([0, 0, y1 - y0, y1 - y0])
        vx, vy = cs * dx - sn * dy, sn * dx + cs * dy
        ox, oy = vx.min() - 3, vy.min() - 3
        nx, ny = math.ceil(vx.max() - ox) + 4, math.ceil(vy.max() - oy) + 4
        table = torch.from_numpy(rng.uniform(-1, 1, (1, 1, ny, nx)).astype(np.float32)).to(device)
        tables.append((table, cs, sn, ox, oy, amplitude))

    def field(u: Tensor, px: float = 1.0) -> Tensor:
        x, y, out = u[0] - x0, u[1] - y0, 0
        for table, cs, sn, ox, oy, amplitude in tables:
            ny, nx = table.shape[-2:]
            g = torch.stack([(cs * x - sn * y - ox) * (2 / (nx - 1)) - 1, (sn * x + cs * y - oy) * (2 / (ny - 1)) - 1], -1)
            out = out + amplitude * F.grid_sample(table, g[None], 'bicubic', 'border', align_corners=True)[0]
        return out
    return field


def _scales(top: float, s: float) -> list[float]:
    """Cell sizes from `top` (px at 1080 lines) halving down to the finest texture, about FINEST px at any size."""
    sizes = [top * s]
    while sizes[-1] / 2 >= FINEST:
        sizes.append(sizes[-1] / 2)
    return sizes


def _patches(rng: np.random.Generator, region: tuple, sizes: list[float], spread: float, boxes: float,
             device, fill: float = 0.75, decay: float = 0.7) -> Callable:
    """Hard edged dabs of paint at many scales, each adding its colour offset to those under it.

    For each cell size two grids of cells half a cell apart; a cell holds, with chance `fill`, one ellipse (a box
    with chance `boxes`) at a random angle that stays inside its cell and is at least 2.5 units across, with a colour
    offset whose lightness is
    within +-`spread` (times `decay` per halving of the cell) and whose hue moves a sixth of that.
    """
    x0, y0, x1, y1 = region
    grids = []
    for k, c in enumerate(sizes):
        amount = spread * decay ** k
        for half in (0.0, 0.5):
            ox, oy = x0 - (1 + half) * c, y0 - (1 + half) * c
            shape = (math.ceil((y1 - oy) / c) + 1, math.ceil((x1 - ox) / c) + 1)
            reach = rng.uniform(0.2, 0.48, shape) * c
            aspect = rng.uniform(0.35, 1.0, shape)
            box = rng.random(shape) < boxes
            a = np.where(box, reach / np.hypot(1, aspect), reach)
            b = np.maximum(a * aspect, np.minimum(a, 1.25))
            jitter = rng.uniform(-1, 1, (2, *shape)) * np.maximum(c / 2 - np.where(box, np.hypot(a, b), a), 0)
            angle = rng.uniform(0, math.pi, shape)
            on = rng.random(shape) < fill
            colour = rng.uniform(-amount, amount, shape) + rng.uniform(-amount / 6, amount / 6, (3, *shape))
            table = np.concatenate([jitter, [a, b, np.cos(angle), np.sin(angle), box, on], colour])
            grids.append((c, ox, oy, torch.from_numpy(table.astype(np.float32)).to(device)))

    def field(u: Tensor, px: float) -> Tensor:
        out = torch.zeros(3, *u.shape[1:], device=u.device)
        for c, ox, oy, table in grids:
            fx, fy = (u[0] - ox) / c, (u[1] - oy) / c
            ix, iy = fx.floor().clamp(0, table.shape[2] - 1), fy.floor().clamp(0, table.shape[1] - 1)
            q = table[:, iy.long(), ix.long()]
            dx, dy = (fx - ix - 0.5) * c - q[0], (fy - iy - 0.5) * c - q[1]
            x, y = q[4] * dx + q[5] * dy, q[4] * dy - q[5] * dx
            d = torch.where(q[6] > 0, _box_distance(x, y, q[2], q[3]), _ellipse_distance(x, y, q[2], q[3], -q[3]))
            cover = _cover(d, px) * q[7]
            out = out + cover * q[8:]
        return out
    return field


def _skyline(rng: np.random.Generator, scale: float, height: float) -> Callable:
    k = 2 * math.pi / (scale * rng.uniform(0.3, 1.5, 4))
    a = height * rng.dirichlet(np.ones(4))
    phase = rng.uniform(0, 2 * math.pi, 4)

    def line(x: Tensor) -> tuple[Tensor, Tensor]:
        y = sum(float(a[i]) * torch.sin(float(k[i]) * x + float(phase[i])) for i in range(4))
        slope = sum(float(a[i] * k[i]) * torch.cos(float(k[i]) * x + float(phase[i])) for i in range(4))
        return y, slope
    return line


def _land(timing, region, base, height, line, colour, texture, shade, bottom=None) -> _Element:
    """Land below a skyline `line` around `base`, down to `bottom` (the region's bottom when None)."""
    end = region[3] if bottom is None else bottom

    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        y, slope = line(u[0:1])
        alpha = _cover(torch.maximum((base + y - u[1:2]) * torch.rsqrt(1 + slope * slope), u[1:2] - end), px)
        return _opaque(alpha, (_rgb(colour, u.device) + texture(u, px)).clamp(0.02, 0.98) - shade(d))
    return _Element(timing, lambda d: (region[0], base - height - 2, region[2], end + 2), draw)


PAINT = {
    'sky': (0.42, 0.62, 0.86), 'haze': (0.80, 0.86, 0.90), 'far': (0.46, 0.58, 0.66), 'near': (0.36, 0.50, 0.40),
    'ground': (0.56, 0.47, 0.36), 'roof': (0.36, 0.28, 0.30), 'glass': (0.28, 0.36, 0.46), 'lit': (0.92, 0.82, 0.55),
    'lamp': (0.92, 0.70, 0.40), 'lamp_rim': (0.78, 0.34, 0.22),
}
WALLS = ((0.80, 0.72, 0.60), (0.66, 0.52, 0.44), (0.72, 0.74, 0.70), (0.58, 0.60, 0.68), (0.84, 0.80, 0.70))
FOLK = (
    {'shirt': (0.84, 0.34, 0.30), 'pants': (0.26, 0.30, 0.46), 'skin': (0.92, 0.78, 0.66), 'hair': (0.30, 0.20, 0.18)},
    {'shirt': (0.30, 0.60, 0.50), 'pants': (0.46, 0.36, 0.26), 'skin': (0.88, 0.72, 0.60), 'hair': (0.15, 0.15, 0.22)},
    {'shirt': (0.90, 0.80, 0.40), 'pants': (0.36, 0.26, 0.40), 'skin': (0.90, 0.76, 0.62), 'hair': (0.55, 0.30, 0.18)},
)


def _colours(rng: np.random.Generator) -> dict:
    return {k: _jitter(rng, v) for k, v in PAINT.items()}


def _landscape(rng, region, size, n, device, colours, horizon, ground, heights=None, hills=True, lamps=True,
               dark=None) -> list[_Element]:
    """A painting: flat sky turning into a gradient, soft far hills, a near tree line of hard edged leaves, a ground
    band of stones, buildings with stained walls and sharp windows, lamps with radial gradients. `dark` darkens
    every drawing of frame n by `dark[n]`."""
    h = size[0]
    s = h / 1080
    x0, y0, x1, y1 = region
    timing = np.zeros(n, int) if dark is None else np.arange(n)
    shade = (lambda d: 0.0) if dark is None else (lambda d: float(dark[d]))
    top = horizon - 0.4 * h

    def sky(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        g = ((u[1:2] - top) / (horizon - top)).clamp(0, 1)
        g = g * g * (3 - 2 * g)
        a, b = _rgb(colours['sky'], u.device), _rgb(colours['haze'], u.device)
        return a + (b - a) * g - shade(d), torch.zeros_like(g)

    out = [_Element(timing, lambda d: None, sky)]
    if hills:
        far = _noise(rng, region, [(w * s, 0.05 / (1 + i)) for i, w in enumerate((160, 60, 24))], device)
        tint = _rgb((0.6, 0.8, 0.5), device)
        out.append(_land(timing, region, horizon + 0.02 * h, 0.16 * h, _skyline(rng, h, 0.16 * h), colours['far'],
                         lambda u, px: tint * far(u), shade, horizon + 0.2 * h))
        leaves = _patches(rng, region, _scales(120, s), 0.24, 0.0, device)
        out.append(_land(timing, region, horizon + 0.08 * h, 0.1 * h, _skyline(rng, h, 0.1 * h), colours['near'],
                         leaves, shade, ground + 0.03 * h))
    stones = _patches(rng, region, _scales(90, s), 0.2, 0.5, device)
    out.append(_land(timing, region, ground, 0.012 * h, _skyline(rng, h, 0.012 * h), colours['ground'], stones, shade))
    if heights:
        x = x0 + rng.uniform(0, 0.1) * h
        while x < x1:
            width = rng.uniform(0.12, 0.3) * h
            out.append(_building(rng, timing, x + width / 2, ground, width, rng.uniform(*heights) * h, h, colours,
                                 shade, device))
            x += width + rng.uniform(0.02, 0.15) * h
    if lamps:
        for x in np.arange(x0 + rng.uniform(0, 0.4) * h, x1, 0.45 * h):
            out.append(_lamp(timing, (float(x), ground - rng.uniform(0.25, 0.45) * h), rng.uniform(0.02, 0.035) * h,
                             colours, shade))
    return out


def _building(rng, timing, cx, ground, width, height, h, colours, shade, device) -> _Element:
    wall = _jitter(rng, WALLS[rng.integers(len(WALLS))])
    roof, cell = 0.03 * h, (0.07 * h, 0.09 * h)
    nx, ny = max(1, int((width - 0.04 * h) // cell[0])), max(1, int((height - roof - 0.12 * h) // cell[1]))
    ox, oy = cx - (nx - 1) * cell[0] / 2, ground - height + roof + 0.05 * h + cell[1] / 2
    key = float(rng.integers(5))
    centre, half = (cx, ground - height / 2 + 0.01 * h), (width / 2, height / 2 + 0.01 * h)
    box = (cx - width / 2 - 3, ground - height - 3, cx + width / 2 + 3, ground + 0.03 * h)
    stains = _patches(rng, box, _scales(40, h / 1080), 0.08, 0.8, device)

    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        body = _box(u, centre, half, radius=0.6)
        ix = ((u[0:1] - ox) / cell[0]).round().clamp(0, nx - 1)
        iy = ((u[1:2] - oy) / cell[1]).round().clamp(0, ny - 1)
        panes = torch.stack([u[0] - ox - ix[0] * cell[0], u[1] - oy - iy[0] * cell[1]])
        window = torch.maximum(_box(panes, (0, 0), (0.3 * cell[0], 0.3 * cell[1]), radius=0.5), body)
        lit = ((ix * 7 + iy * 3 + key) % 5 == 0).float()
        dev = u.device
        glass = _rgb(colours['glass'], dev) + (_rgb(colours['lit'], dev) - _rgb(colours['glass'], dev)) * lit
        top = torch.maximum(_box(u, (cx, ground - height + roof / 2), (width / 2 + 1, roof / 2)), body)
        out = _opaque(_cover(body, px), (_rgb(wall, dev) + stains(u, px)).clamp(0.02, 0.98))
        out = _over(_opaque(_cover(top, px), _rgb(colours['roof'], dev)), out)
        out = _over(_opaque(_cover(window, px), glass), out)
        return out[0] - shade(d) * (1 - out[1]), out[1]
    return _Element(timing, lambda d: box, draw)


def _lamp(timing, c, r, colours, shade) -> _Element:
    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        d2 = ((u[0:1] - c[0]) ** 2 + (u[1:2] - c[1]) ** 2) / (r * r)
        a, b = _rgb(colours['lamp'], u.device), _rgb(colours['lamp_rim'], u.device)
        out = _opaque(_cover(_circle(u, c, r), px), a + (b - a) * d2.clamp(max=1))
        string = _opaque(_cover(_segment(u, (c[0], c[1] - r), (c[0], c[1] - 3 * r), 0.8), px), _rgb(INK_RGB, u.device))
        out = _over(out, string)
        return out[0] - shade(d) * (1 - out[1]), out[1]
    return _Element(timing, lambda d: (c[0] - r - 2, c[1] - 3 * r - 2, c[0] + r + 2, c[1] + r + 2), draw)


def _trees(rng, region, size, n, device, colour, spacing, width, edge, foliage) -> list[_Element]:
    """A painting of tree trunks and leaf masses with defocused edges `edge` (px at 1080) and gaps between."""
    h = size[0]
    s = h / 1080
    x0, y0, x1, y1 = region
    still = np.zeros(n, int)
    texture = _noise(rng, region, [(w * s, 0.06 / (1 + i)) for i, w in enumerate((200, 90, 40))], device)
    out = []
    x = x0 + rng.uniform(0, spacing) * h
    while x < x1 + spacing * h:
        half = rng.uniform(*width) * h / 2
        soft, lean, c = rng.uniform(*edge) * s, rng.uniform(-0.06, 0.06), _jitter(rng, colour, 0.05)
        out.append(_trunk(still, (float(x), (y0 + y1) / 2), half, (y1 - y0) / 2 + 2 * h * 0.1, lean, soft, c, texture))
        if foliage:
            cy, r = y0 + rng.uniform(0.0, 0.3) * h, rng.uniform(0.15, 0.3) * h
            out.append(_leaves(still, (float(x + rng.uniform(-0.2, 0.2) * h), cy), (1.6 * r, r),
                               rng.uniform(*edge) * s, _jitter(rng, (0.24, 0.42, 0.28), 0.05), texture))
        x += rng.uniform(0.7, 1.3) * spacing * h
    return out


def _trunk(timing, c, half_width, half_height, lean, soft, colour, texture) -> _Element:
    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        alpha = _soft(_box(u, c, (half_width, half_height), lean), soft)
        shading = 1 + 0.25 * ((u[0:1] - c[0]) / half_width).clamp(-1, 1)
        return _opaque(alpha, _rgb(colour, u.device) * shading + 0.5 * texture(u) * _rgb(colour, u.device))
    reach = half_width + abs(lean) * half_height + soft
    return _Element(timing, lambda d: (c[0] - reach, c[1] - half_height - soft, c[0] + reach, c[1] + half_height + soft),
                    draw)


def _leaves(timing, c, radii, soft, colour, texture) -> _Element:
    hole = (c[0] + 0.3 * radii[0], c[1] + 0.1 * radii[1])

    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        shape = torch.maximum(_ellipse(u, c, radii, 0.2), -_ellipse(u, hole, (0.3 * radii[1], 0.25 * radii[1])))
        return _opaque(_soft(shape, soft), _rgb(colour, u.device) * (1 + texture(u)))
    return _Element(timing, lambda d: (c[0] - radii[0] - soft, c[1] - radii[0] - soft, c[0] + radii[0] + soft,
                                       c[1] + radii[0] + soft), draw)


def _figure(timing, place, height, folk, swing) -> _Element:
    """A figure cel. `place(d)` gives drawing d's feet (x, y) and its pose phase."""
    shirt, pants = folk['shirt'], folk['pants']
    shirt_dark, pants_dark = tuple(0.75 * v for v in shirt), tuple(0.75 * v for v in pants)

    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        x, y, phase = place(d)
        a, h = swing * math.sin(phase), height
        hip, shoulder = (x, y - 0.47 * h), (x, y - 0.75 * h)

        def end(o, angle, length):
            return o[0] + length * math.sin(angle), o[1] + length * math.cos(angle)

        torso = _box(u, (x, y - 0.61 * h), (0.12 * h, 0.17 * h), 0.05 * a, 0.06 * h)
        parts = [
            (_segment(u, hip, end(hip, -0.6 * a, 0.45 * h), 0.055 * h), pants_dark),
            (_segment(u, shoulder, end(shoulder, a, 0.3 * h), 0.04 * h), shirt_dark),
            (torso, shirt),
            (_segment(u, hip, end(hip, 0.6 * a, 0.45 * h), 0.055 * h), pants),
            (_segment(u, shoulder, end(shoulder, -a, 0.3 * h), 0.04 * h), shirt),
            (_circle(u, (x + 0.01 * h, y - 0.88 * h), 0.1 * h), folk['skin']),
            (_ellipse(u, (x - 0.015 * h, y - 0.935 * h), (0.105 * h, 0.065 * h), -0.25 + 0.2 * a), folk['hair']),
        ]
        lines = [
            torch.maximum(_segment(u, (x - 0.12 * h, y - 0.5 * h), (x + 0.12 * h, y - 0.5 * h), 0.9), torso),
            _circle(u, (x + 0.055 * h, y - 0.87 * h), max(0.012 * h, 1.0)),
        ]
        return _inked(parts, lines, px)

    def box(d: int) -> tuple[float, ...]:
        x, y, _ = place(d)
        return x - 0.5 * height, y - 1.06 * height, x + 0.5 * height, y + 0.1 * height
    return _Element(timing, box, draw)


def _cart(timing, place, size, wood) -> _Element:
    """A cart cel whose wheels are rings that show what lies behind through them."""
    dark = tuple(0.6 * v for v in wood)

    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        x, y = place(d)
        body = _box(u, (x, y - 0.5 * size), (0.6 * size, 0.22 * size), 0.0, 0.04 * size)
        parts = [(body, wood)]
        for side in (-1, 1):
            c = (x + side * 0.36 * size, y - 0.2 * size)
            parts.append((_circle(u, c, 0.2 * size).abs() - 0.045 * size, dark))
            parts.append((_circle(u, c, 0.05 * size), dark))
        lines = [torch.maximum(_segment(u, (x - 0.6 * size, y - k * size), (x + 0.6 * size, y - k * size), 0.9), body)
                 for k in (0.43, 0.57)]
        return _inked(parts, lines, px)

    def box(d: int) -> tuple[float, ...]:
        x, y = place(d)
        return x - 0.66 * size, y - 0.76 * size, x + 0.66 * size, y + 0.05 * size
    return _Element(timing, box, draw)


def _sign(timing, hang, drop, size, colour, swing) -> _Element:
    """A sign with a round hole through it, hanging `drop` below `hang` and swung by `swing(d)` radians."""
    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        a = swing(d)
        cs, sn = math.cos(a), math.sin(a)

        def at(lx: float, ly: float) -> tuple[float, float]:
            return hang[0] + cs * lx - sn * (drop + ly), hang[1] + sn * lx + cs * (drop + ly)

        c = at(0, 0)
        board = torch.maximum(_box(u, c, (0.5 * size, 0.35 * size), a, 0.08 * size), -_circle(u, c, 0.17 * size))
        lines = [_segment(u, hang, at(0, -0.35 * size), 1.0)]
        lines += [torch.maximum(_segment(u, at(k * size, -0.25 * size), at(k * size, 0.25 * size), 0.8), board)
                  for k in (-0.32, 0.32)]
        return _inked([(board, colour)], lines, px)
    reach = 0.3 * drop + 0.7 * size
    return _Element(timing, lambda d: (hang[0] - reach, hang[1], hang[0] + reach, hang[1] + drop + 0.7 * size), draw)


def _banner(timing, c, size, colour, swing) -> _Element:
    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        a = swing(d)
        flag = _box(u, c, (0.7 * size, 0.25 * size), a, 0.05 * size)
        lines = [torch.maximum(_segment(u, (c[0] - size, c[1] + k * size), (c[0] + size, c[1] + k * size + a * size), 0.8),
                               flag) for k in (-0.08, 0.08)]
        return _inked([(flag, colour)], lines, px)
    return _Element(timing, lambda d: (c[0] - 0.9 * size, c[1] - 0.6 * size, c[0] + 0.9 * size, c[1] + 0.6 * size), draw)


def _bow(timing, a, b, bend, thick, wood) -> _Element:
    """A bow: a wooden limb bowed `bend` away from the chord from `a` to `b`, and its string, an ink line 2 px wide
    from `a` to `b`."""
    length = math.dist(a, b)
    nx, ny = (b[1] - a[1]) / length, (a[0] - b[0]) / length
    radius = (length * length / 4 + bend * bend) / (2 * bend)
    centre = ((a[0] + b[0]) / 2 - nx * (radius - bend), (a[1] + b[1]) / 2 - ny * (radius - bend))

    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        beyond = (u[0:1] - a[0]) * nx + (u[1:2] - a[1]) * ny
        limb = torch.maximum(_circle(u, centre, radius).abs() - thick / 2, -beyond)
        return _inked([(limb, wood)], [_segment(u, a, b, 1.0)], px)
    reach = bend + thick + INK + 2
    return _Element(timing, lambda d: (min(a[0], b[0]) - reach, min(a[1], b[1]) - reach, max(a[0], b[0]) + reach,
                                       max(a[1], b[1]) + reach), draw)


def _bump(r2: Tensor) -> Tensor:
    return (1 - r2).clamp(min=0) ** 3


def _glow(timing, c, radius, colour, strength) -> _Element:
    """A screen blended glow: colour G on top, transmission 1 - G per channel."""
    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        g = float(strength[d]) * _rgb(colour, u.device) * _bump(((u[0:1] - c[0]) ** 2 + (u[1:2] - c[1]) ** 2) / radius ** 2)
        return g, 1 - g
    return _Element(timing, lambda d: (c[0] - radius, c[1] - radius, c[0] + radius, c[1] + radius), draw)


def _flake(timing, place, radius, alpha, colour) -> _Element:
    def draw(u: Tensor, px: float, d: int) -> tuple[Tensor, Tensor]:
        x, y = place(d)
        return _opaque(alpha * _bump(((u[0:1] - x) ** 2 + (u[1:2] - y) ** 2) / radius ** 2), _rgb(colour, u.device))

    def box(d: int) -> tuple[float, ...]:
        x, y = place(d)
        return x - radius, y - radius, x + radius, y + radius
    return _Element(timing, box, draw)


def _still(rng, size, n, device) -> list[_Plane]:
    h, w = size
    path = lambda t: np.eye(3)
    art = _landscape(rng, _region(path, size, n), size, n, device, _colours(rng), 0.55 * h, 0.78 * h, (0.2, 0.45))
    twos = np.arange(n) // 2
    art += [_figure(twos, lambda d: (0.3 * w, 0.95 * h, 0.9 * d), 0.5 * h, FOLK[0], 0.25),
            _figure(twos, lambda d: (0.68 * w, 0.93 * h, 1.3 * d + 1), 0.45 * h, FOLK[1], 0.3)]
    return [_Plane('identity', path, np.arange(n, dtype=float), art)]


def _eased(t: float, speed: float, a: float, b: float, c: float) -> float:
    """Distance at t of a move that eases in on [0, a], keeps `speed` on [a, b] and eases out to a stop at c."""
    t = min(max(t, 0.0), c)
    if t < a:
        return speed * (t / 2 - a / (2 * math.pi) * math.sin(math.pi * t / a))
    if t < b:
        return speed * (a / 2 + t - a)
    return speed * (a / 2 + b - a + (t - b) / 2 + (c - b) / (2 * math.pi) * math.sin(math.pi * (t - b) / (c - b)))


def _pan(rng, size, n, device) -> list[_Plane]:
    h, w = size
    s, end = h / 1080, max(n - 1, 1)
    path = lambda t: _translate(-_eased(t, 25 * s, 0.25 * end, 0.5 * end, 0.75 * end), 0)
    art = _landscape(rng, _region(path, size, n), size, n, device, _colours(rng), 0.55 * h, 0.8 * h, (0.25, 0.5))
    travel = -path(end)[0, 2]
    art += [_cart(np.zeros(n, int), lambda d: (0.3 * w + 0.5 * travel, 0.92 * h), 0.3 * h, _jitter(rng, (0.62, 0.42, 0.26))),
            _figure(np.arange(n) // 3, lambda d: (0.72 * w + 24 * s * d, 0.95 * h, d * math.pi / 2), 0.42 * h, FOLK[0], 0.45)]
    return [_Plane('translation', path, np.arange(n, dtype=float), art)]


def _tilt(rng, size, n, device) -> list[_Plane]:
    h, w = size
    s, end = h / 1080, max(n - 1, 1)
    path = lambda t: _translate(0, -s * (3 * t + 29 * t ** 3 / end ** 2))
    region = _region(path, size, n)
    art = _landscape(rng, region, size, n, device, _colours(rng), 0.5 * h, region[3] - 0.3 * h,
                     ((region[3] - 0.65 * h) / h, (region[3] - 0.45 * h) / h), hills=False)
    art.append(_figure(np.arange(n) // 3, lambda d: (0.4 * w + 10 * s * d, 1.45 * h, d * math.pi / 2), 0.95 * h,
                       FOLK[2], 0.3))
    return [_Plane('translation', path, np.arange(n, dtype=float), art)]


def _follow(rng, size, n, device) -> list[_Plane]:
    """A street sliding 11.5 px a frame under cels that hold still on screen: a figure on twos and ones, a sign
    with a hole over the textured band in a fill close to its mean colour, a banner close to the sky's colour, a
    held bow whose string is a 2 px line across sky and texture, and a glow on ones. The street darkens 10 codes."""
    h, w = size
    s = h / 1080
    path = lambda t: _translate(-11.5 * s * t, 0)
    colours = _colours(rng)
    dark = 10 / 255 * np.arange(n) / max(n - 1, 1)
    backdrop = _landscape(rng, _region(path, size, n), size, n, device, colours, 0.36 * h, 0.8 * h, (0.3, 0.5),
                          lamps=False, dark=dark)
    a = n // 6 * 2
    stretch = [2] * (a // 2) + [1] * max(4, n // 6) + [2] * n
    sway = rng.uniform(0, 2 * math.pi, 3)
    cels = [
        _figure(_runs(stretch, n)[0], lambda d: (0.24 * w + 3 * s * (d % 3), 0.98 * h, 1.1 * d), 0.55 * h, FOLK[1], 0.35),
        _sign(np.arange(n) // 3, (0.6 * w, 0.45 * h), 0.45 * h, 0.22 * h, _near(colours['ground'], (3, -2, -3)),
              lambda d: 0.08 * math.sin(1.4 * d + sway[0])),
        _banner(np.arange(n) // 2, (0.42 * w, 0.13 * h), 0.18 * h, _near(colours['sky'], (4, -3, 3)),
                lambda d: 0.06 * math.sin(1.7 * d + sway[1])),
        _bow(np.zeros(n, int), (0.86 * w, 0.2 * h), (0.9 * w, 0.86 * h), 0.07 * h, 0.014 * h, (0.55, 0.36, 0.2)),
        _glow(np.arange(n), (0.7 * w, 0.55 * h), 0.35 * h, (0.45, 0.32, 0.12), rng.uniform(0.55, 1.0, n)),
    ]
    return [_Plane('translation', path, np.arange(n, dtype=float), backdrop),
            _Plane('identity', lambda t: np.eye(3), np.arange(n, dtype=float), cels)]


def _follow_world(rng, size, n, device) -> list[_Plane]:
    """A street panning 16 px a frame on ones, a figure standing in the street (on the street's track) and a figure
    held still on screen, both redrawn on threes."""
    h, w = size
    s = h / 1080
    speed = 16 * s
    path = lambda t: _translate(-speed * t, 0)
    backdrop = _landscape(rng, _region(path, size, n), size, n, device, _colours(rng), 0.45 * h, 0.82 * h,
                          (0.25, 0.45), lamps=False)
    threes = np.arange(n) // 3
    middle = 0.62 * w + speed * (n - 1) / 2
    world = _figure(threes, lambda d: (middle, 0.97 * h, 1.3 * d), 0.5 * h, FOLK[2], 0.4)
    screen = _figure(threes, lambda d: (0.2 * w, 1.0 * h, 1.1 * d + 2), 0.62 * h, FOLK[0], 0.3)
    return [_Plane('translation', path, np.arange(n, dtype=float), backdrop + [world]),
            _Plane('identity', lambda t: np.eye(3), np.arange(n, dtype=float), [screen])]


def _multiplane(rng, size, n, device) -> list[_Plane]:
    h, w = size
    s = h / 1080
    paths = [lambda t, v=v: _translate(-v * s * t, 0) for v in (5.25, 9.25, 22.75)]
    regions = [_region(p, size, n) for p in paths]
    planes = [
        _landscape(rng, regions[0], size, n, device, _colours(rng), 0.6 * h, 0.86 * h, None, lamps=False),
        _trees(rng, regions[1], size, n, device, (0.36, 0.30, 0.26), 0.45, (0.05, 0.09), (10, 25), True),
        _trees(rng, regions[2], size, n, device, (0.17, 0.15, 0.14), 0.9, (0.12, 0.2), (25, 40), False),
    ]
    flakes = []
    for _ in range(60):
        x0, y0, phase = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, 2 * math.pi)
        fall, r = rng.uniform(3, 9) * s, max(rng.uniform(4, 10) * s, 1.5)
        place = lambda d, x0=x0, y0=y0, fall=fall, r=r, phase=phase: (
            x0 + 6 * s * math.sin(0.4 * d + phase), (y0 + fall * d) % (h + 2 * r) - r)
        flakes.append(_flake(np.arange(n), place, r, rng.uniform(0.5, 0.85), (0.92, 0.93, 0.95)))
    out = [_Plane('translation', p, np.arange(n, dtype=float), art) for p, art in zip(paths, planes)]
    return out + [_Plane('identity', lambda t: np.eye(3), np.arange(n, dtype=float), flakes)]


def _stepped_zoom(rng, size, n, device) -> list[_Plane]:
    h, w = size
    cx, cy = 0.32 * w, 0.42 * h
    path = lambda t: _zoom(1.015 ** t, cx, cy)
    index, centre = _runs([3] * math.ceil(n / 6) + [2] * n, n)
    art = _landscape(rng, _region(path, size, n), size, n, device, _colours(rng), 0.55 * h, 0.8 * h, (0.25, 0.5))
    art.append(_figure(index, lambda d: (cx + 0.12 * w, 0.92 * h, 1.2 * d), 0.42 * h, FOLK[0], 0.35))
    return [_Plane('similarity', path, centre, art)]


def _stepped_parallax(rng, size, n, device) -> list[_Plane]:
    h, w = size
    s = h / 1080
    index, centre = _runs([3] * n, n)
    phase = rng.uniform(0, 2 * math.pi, 3)
    paths = [lambda t, v=v, a=a, p=p: _translate(-v * s * t, a * s * math.sin(2 * math.pi * t / 16 + p))
             for v, a, p in zip((4, 12, 24), (5, 9, 14), phase)]
    regions = [_region(p, size, n) for p in paths]
    still = np.zeros(n, int)
    backdrop = _landscape(rng, regions[0], size, n, device, _colours(rng), 0.5 * h, 0.72 * h, (0.15, 0.35))
    carts = [_cart(still, lambda d, x=float(x): (x, 0.86 * h), 0.32 * h, _jitter(rng, (0.62, 0.42, 0.26)))
             for x in np.arange(regions[1][0] + 0.3 * w, regions[1][2], 0.7 * w)]
    front = [_figure(still, lambda d, x=float(x): (x, 1.04 * h, 0.0), 0.5 * h, FOLK[2], 0.2)
             for x in np.arange(regions[2][0] + 0.15 * w, regions[2][2], 0.55 * w)]
    middle = regions[2][0] + 0.15 * w + 0.55 * w * (len(front) // 2) + 0.27 * w
    front.append(_figure(index // 2, lambda d: (middle, 1.02 * h, 1.3 * d), 0.55 * h, FOLK[0], 0.45))
    return [_Plane('translation', p, centre, art) for p, art in zip(paths, [backdrop, carts, front])]


BUILDERS = {'still': _still, 'pan': _pan, 'tilt': _tilt, 'follow': _follow, 'follow_world': _follow_world,
            'multiplane': _multiplane, 'stepped_zoom': _stepped_zoom, 'stepped_parallax': _stepped_parallax}


def _scene(name: str, size: tuple[int, int], n: int, seed: int, device) -> list[_Plane]:
    return BUILDERS[name](np.random.default_rng([seed, SCENES.index(name)]), size, n, device)


def _drawings(plane: _Plane, n: int) -> tuple[int, ...]:
    """Which drawing of each of the plane's elements frame n shows."""
    return tuple(int(e.timing[n]) for e in plane.elements)


def _window(box, m: np.ndarray, i0: int, rows: int, cols: int) -> tuple[slice, slice] | None:
    if box is None:
        return slice(None), slice(None)
    x0, y0, x1, y1 = box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4
    p = m @ np.array([[x0, x1, x0, x1], [y0, y0, y1, y1], [1, 1, 1, 1]])
    sx, sy = p[0] / p[2], p[1] / p[2]
    c0, c1 = max(0, math.floor(SUB * sx.min() + HALF)), min(cols, math.ceil(SUB * sx.max() + HALF) + 1)
    r0, r1 = max(0, math.floor(SUB * (sy.min() - i0) + HALF)), min(rows, math.ceil(SUB * (sy.max() - i0) + HALF) + 1)
    return None if c0 >= c1 or r0 >= r1 else (slice(r0, r1), slice(c0, c1))


def _pool(x: Tensor, rows: int, cols: int) -> Tensor:
    """Filter and take to the pixel grid, in float64 so a constant (a flat fill, T = 0 or 1) stays exact."""
    x = x.double()
    v = sum(w * x[:, k:k + SUB * (rows - 1) + 1:SUB] for k, w in enumerate(TAPS))
    return sum(w * v[..., k:k + SUB * (cols - 1) + 1:SUB] for k, w in enumerate(TAPS)).float()


def _bands(h: int, w: int) -> list[tuple[int, int]]:
    band = max(1, BAND // (SUB * SUB * w))
    return [(i0, min(band, h - i0)) for i0 in range(0, h, band)]


def _sampled(plane: _Plane, drawings: tuple[int, ...], m: np.ndarray, width: int, i0: int, out_rows: int,
             device) -> tuple[Tensor, Tensor]:
    """The drawings placed by matrix m as point samples, before the filter, for output rows i0 .. i0 + out_rows."""
    inv = np.linalg.inv(m)
    px = math.sqrt(abs(np.linalg.det(inv[:2, :2])))
    rows, cols = SUB * (out_rows - 1) + len(TAPS), SUB * (width - 1) + len(TAPS)
    xs = (torch.arange(cols, dtype=torch.float64, device=device) - HALF) / SUB
    ys = i0 + (torch.arange(rows, dtype=torch.float64, device=device) - HALF) / SUB
    y, x = torch.meshgrid(ys, xs, indexing='ij')
    u = torch.stack([inv[0, 0] * x + inv[0, 1] * y + inv[0, 2], inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]]).float()
    p = torch.zeros(3, rows, cols, device=device)
    t = torch.ones(1, rows, cols, device=device)
    for e, d in zip(plane.elements, drawings):
        window = _window(e.box(d), m, i0, rows, cols)
        if window is None:
            continue
        r, c = window
        pe, te = e.draw(u[:, r, c], px, d)
        if te.shape[0] > t.shape[0]:
            t = t.repeat(3, 1, 1)
        p[:, r, c] = pe + te * p[:, r, c]
        t[:, r, c] = te * t[:, r, c]
    return p, t


def _draw(plane: _Plane, drawings: tuple[int, ...], m: np.ndarray, size: tuple[int, int], device) -> tuple[Tensor, Tensor]:
    """The layer (colour, transmission) of the plane's `drawings` placed by matrix m, on the screen grid."""
    h, w = size
    colour, transmission = [], []
    for i0, rows in _bands(h, w):
        p, t = _sampled(plane, drawings, m, w, i0, rows, device)
        colour.append(_pool(p, rows, w))
        transmission.append(_pool(t, rows, w))
    channels = max(x.shape[0] for x in transmission)
    t = torch.cat([x.expand(channels, -1, -1) for x in transmission], 1)
    if not t.any():
        t = torch.zeros(1, 1, 1, device=device)
    return torch.cat(colour, 1), t.expand(3, h, w)


def _flattened(parts: list[tuple[_Plane, tuple[int, ...], np.ndarray]], size: tuple[int, int], device) -> Tensor:
    """The planes (plane, drawings, matrix), back to front, composited point sample by point sample and only then
    filtered to the pixel grid: a frame composited at a higher resolution, then scaled down and softened."""
    h, w = size
    out = []
    for i0, rows in _bands(h, w):
        image = None
        for plane, drawings, m in parts:
            p, t = _sampled(plane, drawings, m, w, i0, rows, device)
            image = p if image is None else p + t * image
        out.append(_pool(image, rows, w))
    return torch.cat(out, 1)


def _composite(layers: list[tuple[Tensor, Tensor]]) -> Tensor:
    out = None
    for colour, transmission in layers:
        out = colour if out is None else colour + transmission * out
    return out


def _layers(planes: list[_Plane], shown: list[list[np.ndarray]], size: tuple[int, int], device) -> Callable:
    @lru_cache(maxsize=4 * len(planes))
    def drawn(g: int, drawings: tuple[int, ...], m: bytes) -> tuple[Tensor, Tensor]:
        return _draw(planes[g], drawings, np.frombuffer(m).reshape(3, 3), size, device)

    def layers(n: int) -> list[Layer]:
        return [Layer(g, *drawn(g, _drawings(p, n), shown[g][n].tobytes())) for g, p in enumerate(planes)]
    return layers


def make(scene: str, size: tuple[int, int] = (270, 480), frames: int = 24, seed: int = 0,
         device: str = 'cuda', post: bool = False) -> SynthShot:
    """Build synthetic shot `scene` (one of SCENES) of `frames` source frames at `size` (H, W), on `device`.

    With `post` the frames and the truth are composited point sample by point sample before they are filtered to
    the pixel grid, the way a studio composites at a higher resolution and then scales down, so the layers (still
    those of the ideal composite) explain them only approximately in a band of a pixel or two at their edges.
    Deterministic for a given scene, size, frame count, seed, device and `post`.
    """
    h, w = size
    planes = _scene(scene, size, frames, seed, device)
    shown = [[p.path(float(p.shown[n])) for n in range(frames)] for p in planes]
    layers = _layers(planes, shown, size, device)
    generator = torch.Generator(device=device).manual_seed(seed)
    clean = torch.empty((frames, 3, h, w), dtype=torch.uint16, device=device)
    grained, support = torch.empty_like(clean), np.zeros(len(planes))
    for n in range(frames):
        row = layers(n)
        if post:
            c = _flattened([(p, _drawings(p, n), shown[g][n]) for g, p in enumerate(planes)], size, device)
        else:
            c = _composite([(l.colour, l.transmission) for l in row])
        clean[n] = to_u16(c)
        grained[n] = to_u16(c + GRAIN * torch.randn(c.shape, generator=generator, device=device))
        front = torch.ones(3, h, w, device=device)
        for l in reversed(row):
            support[l.track] += float((front * (1 - l.transmission)).mean()) / frames
            front = front * l.transmission
    times = torch.arange(5 * (frames - 1) // 2 + 1, dtype=torch.float64) * 2 / 5
    truth = torch.empty((len(times), 3, h, w), dtype=torch.uint16, device=device)
    for k, t in enumerate(times.tolist()):
        n = min(frames - 1, math.floor(t + 0.5))
        parts = [(p, _drawings(p, n), p.path(t)) for p in planes]
        truth[k] = to_u16(_flattened(parts, size, device) if post else
                          _composite([_draw(*part, size, device) for part in parts]))
    tracks = [Track(torch.from_numpy(np.stack(shown[g])).to(device), p.model, (h, w), float(support[g]))
              for g, p in enumerate(planes)]
    return SynthShot(scene, grained, clean, truth, times.to(device), tracks, layers)
