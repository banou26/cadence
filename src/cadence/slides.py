"""Slides: held drawings that travel, moved along the path through the places of their drawings.

An experiment the owner asked for (`convert --glide`), off by default, on the layers of DESIGN.md, section 4.2.
"""

import math
from typing import Callable, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import Tensor

from . import geometry, io, plates, render
from . import layers as layers_
from . import tracks as tracks_
from .model import Layer, Slide, Track

SOLID = 0.999
LEAST = 4000
MOST = 0.25
REACH = 192
LINK = 0.75
TRAVEL = 4.0
HELD = 0.8
RING = 30
GLOW = 30 / 255
GAP = 1
OVER = 50
MARGIN = geometry.LOBES
KEEP = 4
HOLE = 100


class Piece(NamedTuple):
    """A connected piece of a front layer's matte (transmission under SOLID): its box (y0, y1, x0, x1) on the
    screen, its alpha (1 - transmission) inside the box and zero on the other pieces there, and the frame edges it
    touches ('t', 'b', 'l', 'r')."""
    box: tuple[int, int, int, int]
    alpha: Tensor
    edges: str


class Step(NamedTuple):
    """How a piece of one frame is placed in the next: the shift (dx, dy) that lays it best on `piece` of the next
    frame, and how well (`iou`, the overlap of the two mattes over their union where both lie inside the frame)."""
    piece: int
    dx: float
    dy: float
    iou: float


def _labels(alpha: Tensor) -> tuple[Tensor, int]:
    """The pieces of a front matte as labels (H, W; 0 outside the matte): parts of the matte under 2 GAP px apart
    are one piece, so a whisker or a speck of ink cut off by a pixel of see-through goes with its drawing."""
    matte = alpha > 1 - SOLID
    labels, count = ndimage.label(layers_.dilate(matte, GAP).cpu().numpy(), structure=[[1, 1, 1]] * 3)
    return torch.where(matte, torch.from_numpy(labels).to(alpha.device), 0), count


def pieces(alpha: Tensor, least: int = LEAST, most: float = MOST) -> list[Piece]:
    """The pieces of a front matte (`alpha`, H x W, 1 - transmission; `_labels`) of at least `least` pixels and at
    most `most` of the frame, largest first."""
    h, w = alpha.shape
    labels, count = _labels(alpha)
    if not count:
        return []
    sizes = torch.bincount(labels.flatten(), minlength=count + 1)
    out = []
    for k, (ys, xs) in enumerate(ndimage.find_objects(labels.cpu().numpy(), count), 1):
        if ys is None:
            continue
        if not least <= int(sizes[k]) <= most * h * w:
            continue
        own = labels[ys, xs] == k
        edges = ''.join(e for e, on in zip('tblr', (ys.start == 0, ys.stop == h, xs.start == 0, xs.stop == w)) if on)
        out.append(Piece((ys.start, ys.stop, xs.start, xs.stop), torch.where(own, alpha[ys, xs], 0.0), edges))
    return sorted(out, key=lambda p: -float(p.alpha.sum()))


def _canvas(piece: Piece, box: tuple[int, int, int, int]) -> Tensor:
    y0, y1, x0, x1 = piece.box
    out = torch.zeros(box[1] - box[0], box[3] - box[2], device=piece.alpha.device)
    out[y0 - box[0]:y1 - box[0], x0 - box[2]:x1 - box[2]] = piece.alpha.float()
    return out


def _correlate(a: Tensor, b: Tensor) -> Tensor:
    """Per shift s (circular, the canvas being large enough), sum over x of a(x) b(x + s)."""
    return torch.fft.irfft2(torch.fft.rfft2(b) * torch.fft.rfft2(a).conj(), s=a.shape)


def place(a: Piece, b: Piece, size: tuple[int, int], reach: int = REACH) -> tuple[float, float, float]:
    """The shift (dx, dy) within `reach` px that lays piece `a` best on piece `b`, and the overlap there: the soft
    intersection of the two alphas over their union, counted only where both lie inside the frame (an edge of the
    frame cuts both the same way). Sub pixel by a parabola through the neighbours of the best whole shift."""
    h, w = size
    box = (min(a.box[0], b.box[0]) - reach, max(a.box[1], b.box[1]) + reach,
           min(a.box[2], b.box[2]) - reach, max(a.box[3], b.box[3]) + reach)
    ca, cb = _canvas(a, box), _canvas(b, box)
    ys = torch.arange(box[0], box[1], device=ca.device)[:, None]
    xs = torch.arange(box[2], box[3], device=ca.device)[None]
    inside = ((ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)).float()
    both = _correlate(ca, cb)
    union = _correlate(ca, inside) + _correlate(inside, cb) - both
    iou = both / union.clamp(min=1.0)
    hh, ww = iou.shape
    dy = (torch.arange(hh, device=iou.device) + hh // 2) % hh - hh // 2
    dx = (torch.arange(ww, device=iou.device) + ww // 2) % ww - ww // 2
    near = (dy.abs()[:, None] <= reach) & (dx.abs()[None] <= reach)
    best = int(torch.where(near, iou, -1.0).flatten().argmax())
    i, j = best // ww, best % ww

    def vertex(lo: float, mid: float, hi: float) -> float:
        d = lo - 2 * mid + hi
        return 0.0 if d >= -1e-9 else max(-0.5, min(0.5, (lo - hi) / (2 * d)))
    fy = vertex(float(iou[i - 1, j]), float(iou[i, j]), float(iou[(i + 1) % hh, j]))
    fx = vertex(float(iou[i, j - 1]), float(iou[i, j]), float(iou[i, (j + 1) % ww]))
    sx, sy = int(dx[j]), int(dy[i])
    return (sx + fx if sx or sy else 0.0), (sy + fy if sx or sy else 0.0), float(iou[i, j])


def link(a: Piece, after: list[Piece], size: tuple[int, int], reach: int = REACH) -> Step | None:
    """Where piece `a` goes in the next frame: the step to the piece of `after` it lays best on, None when no piece
    of `after` lies within `reach` px of it."""
    best = None
    for k, b in enumerate(after):
        if b.box[0] > a.box[1] + reach or a.box[0] > b.box[1] + reach or b.box[2] > a.box[3] + reach or a.box[2] > b.box[3] + reach:
            continue
        dx, dy, iou = place(a, b, size, reach)
        if best is None or iou > best.iou:
            best = Step(k, dx, dy, iou)
    return best


class Drawing(NamedTuple):
    """One thing followed through a shot: its piece in each frame from `first` on, the step from each frame's piece
    to the next one's, and its place in each frame (the steps added up from (0, 0); equal through a hold)."""
    first: int
    pieces: list[Piece]
    steps: list[Step]
    places: list[tuple[float, float]]


def follow(alphas: list[Tensor], size: tuple[int, int]) -> list[Drawing]:
    """The things the front mattes `alphas` (one per frame) show, followed from frame to frame: each piece goes on
    as the piece of the next frame it lays best on, when that overlap is at least LINK and the shift is inside
    REACH (each piece of the next frame goes on from one piece at most, the best laid one). A thing ends where its
    piece lays on nothing well enough: a drawing that changes too much, or that joins another."""
    found = [pieces(a) for a in alphas]
    chains: list[list] = []
    open_: dict[int, int] = {}
    for n in range(len(found) - 1):
        best: dict[int, tuple[int, Step]] = {}
        for k, p in enumerate(found[n]):
            s = link(p, found[n + 1], size)
            if s is None or s.iou < LINK or max(abs(s.dx), abs(s.dy)) >= REACH - 1:
                continue
            if s.piece not in best or s.iou > best[s.piece][1].iou:
                best[s.piece] = (k, s)
        nxt = {}
        for target, (k, s) in best.items():
            c = open_.get(k)
            if c is None:
                c = len(chains)
                chains.append([n, [found[n][k]], []])
            chains[c][1].append(found[n + 1][target])
            chains[c][2].append(s)
            nxt[target] = c
        open_ = nxt
    out = []
    for first, ps, steps in chains:
        places = [(0.0, 0.0)]
        for s in steps:
            places.append((places[-1][0] + s.dx, places[-1][1] + s.dy))
        out.append(Drawing(first, ps, steps, places))
    return out


def _mask(piece: Piece, size: tuple[int, int]) -> Tensor:
    y0, y1, x0, x1 = piece.box
    out = torch.zeros(size, dtype=torch.bool, device=piece.alpha.device)
    out[y0:y1, x0:x1] = piece.alpha > 0
    return out


def _filled(piece: Piece, size: tuple[int, int]) -> Tensor:
    """`_mask` with its holes of under HOLE pixels: specks of see-through inside a drawing are its paint (fur the
    layers stage left in the back layer), so they glide with it."""
    y0, y1, x0, x1 = piece.box
    mask = (piece.alpha > 0).cpu().numpy()
    labels, count = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
    small = (np.bincount(labels.ravel(), minlength=count + 1) < HOLE)[labels] & (labels > 0)
    out = torch.zeros(size, dtype=torch.bool, device=piece.alpha.device)
    out[y0:y1, x0:x1] = torch.from_numpy(mask | small).to(piece.alpha.device)
    return out


def _moved(mask: Tensor, dx: float, dy: float) -> Tensor:
    """`mask` (H, W) moved by (dx, dy) rounded to whole pixels; nothing comes in from outside."""
    h, w = mask.shape
    sx, sy = round(dx), round(dy)
    out = torch.zeros_like(mask)
    if abs(sx) < w and abs(sy) < h:
        out[max(sy, 0):h + min(sy, 0), max(sx, 0):w + min(sx, 0)] = mask[max(-sy, 0):h - max(sy, 0), max(-sx, 0):w - max(sx, 0)]
    return out


def big(alpha: Tensor, least: int = LEAST) -> Tensor:
    """Bool (H, W): the pieces of a front matte (`_labels`) of at least `least` pixels, of any size: the drawings,
    not the specks of paint the front also holds."""
    labels, count = _labels(alpha)
    keep = torch.bincount(labels.flatten(), minlength=count + 1) >= least
    keep[0] = False
    return keep[labels]


class Glide(NamedTuple):
    """What `glide` decided for one followed thing: its frames (first, last), its redraw steps (frame, dx, dy,
    overlap, and the pixels of it the step and holding still explain: `_moves`), how each axis is sampled, whether
    it glides and why (not), and, for one that glides, its track."""
    frames: tuple[int, int]
    steps: list[tuple[int, float, float, float, int, int]]
    axes: dict[str, str]
    glides: bool
    why: str
    track: Slide | None


def _moves(frames: Tensor, d: Drawing, tau: float) -> list[tuple[int, int]]:
    """Per step of a followed thing: of the pixels of its solid part in the later frame, how many its step explains
    and holding still does not, and how many holding still explains and its step does not (the interval test of
    DESIGN.md, within `tau`); (0, 0) for a step that does not move it."""
    out, eye = [], torch.eye(3, dtype=torch.float64, device=frames.device)
    for k, s in enumerate(d.steps):
        if not (s.dx or s.dy):
            out.append((0, 0))
            continue
        a, b, (y0, y1, x0, x1) = io.to_float(frames[d.first + k + 1]), io.to_float(frames[d.first + k]), d.pieces[k + 1].box
        solid = torch.zeros(a.shape[-2:], dtype=torch.bool, device=a.device)
        solid[y0:y1, x0:x1] = d.pieces[k + 1].alpha >= SOLID
        step = geometry.translation(-s.dx, -s.dy, a.device)
        moved, valid = geometry.interval_residual(a, b, step)
        held = geometry.interval_residual(a, b, eye)[0]
        told = solid & valid
        out.append((int((told & (moved <= tau) & (held > tau)).sum()), int((told & (held <= tau) & (moved > tau)).sum())))
    return out


def _knots(holds: list[tuple[int, int]], places: list[float], side: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """One axis of the path of a thing the frame's edge on its `side` (1: the far end of the axis, -1: the near end)
    cuts, from its holds (first, last frame) and its place along the axis in each: at every redraw instant the place
    further out of the two drawings that meet there, and the thing's first and last place at its ends. Going straight
    from one to the next (`tracks.sample`), a drawing is never shown further in than it was drawn (the part past the
    edge is in no frame) and its place is continuous at every redraw: one coming in reaches its place at the end of
    its hold, one going out starts its hold there."""
    times = (holds[0][0] - 0.5, *(last + 0.5 for _, last in holds))
    return times, (places[0], *(side * max(side * a, side * b) for a, b in zip(places, places[1:])), places[-1])


def _axis(side: int | None, shifts: list[float], ends: tuple[str, str]) -> str:
    if side is None:
        return 'held: the frame cuts it at both ends'
    ways = sorted({'in' if v * side < 0 else 'out' for v in shifts if v})
    return f'{" and ".join(ways) or "still"}, {ends[side > 0]} edge' if side else 'centred'


def _decide(d: Drawing, told: list[tuple[int, int]], back: Track, bigs: Callable[[int], Tensor],
            light: Callable[[int], Tensor], size: tuple[int, int]) -> Glide:
    """Whether a followed thing glides, and its track. A step moves it only where holding still explains at most
    HELD of what the step explains (`told`, from `_moves`): otherwise part of it holds (a figure in front of a bear
    that travels, a body under a head that turns, a silhouette that grows in place) and that redraw keeps its source
    timing. Its steps then travel TRAVEL px a redraw on average. The light the front carries in a RING px ring around
    it (`light`, the lighting field of a frame) spreads at most GLOW (p95 less p5, in any channel and frame): that light
    stays where it is, so a glow's halo would be left behind (street-busy's fireball: 54 codes, bears 2 to 22). Along
    an axis no frame edge cuts it passes through
    each drawing's place at the centre of its hold (`tracks.sample`); along one the edge at one end cuts (in any of
    its frames) it is never shown further in than drawn (`_knots`); along one cut at both ends it does not move. At
    every output instant of its frames it lays over at most OVER pixels of the other drawings of the front."""
    count, last = len(back.matrices), d.first + len(d.pieces) - 1
    steps = [(d.first + k, s.dx, s.dy, s.iou, *m) for k, (s, m) in enumerate(zip(d.steps, told)) if s.dx or s.dy]
    frames = (d.first, last)
    cut = set(''.join(p.edges for p in d.pieces))
    sides = [None if {lo, hi} <= cut else (hi in cut) - (lo in cut) for lo, hi in ('lr', 'tb')]
    shifts = [(s.dx * (sides[0] is not None), s.dy * (sides[1] is not None)) if h <= HELD * m else (0.0, 0.0)
              for s, (m, h) in zip(d.steps, told)]
    axes = {name: _axis(side, [v[k] for v in shifts], ends) for k, (name, side, ends) in
            enumerate(zip('xy', sides, (('left', 'right'), ('top', 'bottom'))))}
    lengths = [math.hypot(*v) for v in shifts if any(v)]
    travel, kept = sum(lengths) / max(len(lengths), 1), len(steps) - len(lengths)
    kept = f'; at {kept} of its {len(steps)} redraws part of it holds still, so they step' if kept else ''
    if travel < TRAVEL:
        return Glide(frames, steps, axes, False, f'travels {travel:.1f} px a redraw, under {TRAVEL:g}{kept}', None)
    spread = 0.0
    for k, p in enumerate(d.pieces):
        mask = _mask(p, size)
        v = light(d.first + k)[:, layers_.dilate(mask, RING) & ~mask]
        spread = max(spread, float((v.quantile(0.95, 1) - v.quantile(0.05, 1)).max()) if v.numel() else 0.0)
    if spread > GLOW:
        return Glide(frames, steps, axes, False, f'lights what lies around it: the light spreads {spread * 255:.0f} codes '
                     f'in {RING} px around it, over {GLOW * 255:.0f}, and it stays where it is', None)
    places = [(0.0, 0.0)]
    for dx, dy in shifts:
        places.append((places[-1][0] + dx, places[-1][1] + dy))
    place = [places[min(max(n - d.first, 0), len(places) - 1)] for n in range(count)]
    matrices = torch.stack([geometry.translation(x, y, back.matrices.device) for x, y in place])
    holds = [(max(a, d.first), min(b, last)) for a, b in tracks_.runs(Track(matrices, 'translation', size))
             if a <= last and b >= d.first]
    track = Slide(matrices, 'translation', size, 0.0, tuple((k, *_knots(holds, [place[a][k] for a, _ in holds], side))
                                                            for k, side in enumerate(sides) if side))
    worst = 0
    for t in render.times(count):
        t = min(max(t, 0.0), count - 1.0)
        n = render.nearest(t, count)
        if not d.first <= n <= last:
            continue
        dx, dy = (tracks_.sample(track, t)[:2, 2] - track.matrices[n][:2, 2]).tolist()
        source = _mask(d.pieces[n - d.first], size)
        worst = max(worst, int((_moved(source, dx, dy) & bigs(n) & ~source).sum()))
    why = f'would lay over {worst} pixels of other drawings, over {OVER}' if worst > OVER else ''
    return Glide(frames, steps, axes, not why, (why or f'glides, {travel:.1f} px a redraw') + kept, None if why else track)


def shown(back: Track, clears: list[Tensor]) -> plates.Plate:
    """The points of the backdrop's track some frame shows clear of the front (`clears`, per frame the pixels at least
    MARGIN px from every front matte): a plate whose `known` says it (its colour is not used)."""
    origin, (hp, wp) = plates.extent(back)
    known = torch.zeros(hp, wp, dtype=torch.bool, device=clears[0].device)
    for m, clear in enumerate(clears):
        there, inside = geometry.sample(clear[None].float(), plates.onto(origin, back.matrices[m]), (hp, wp), 'nearest')
        known |= inside & (there[0] > 0.5)
    return plates.Plate(known[None].float(), known, origin)


def _cells(front: Layer) -> Tensor:
    """The lighting grid (`layers.lighting`) of a front layer, read outside its matte (transmission under SOLID)."""
    return layers_.lighting(front.colour, ~layers_.dilate(front.transmission.amin(0) < SOLID, 3))


def _box(x: Tensor, r: int) -> Tensor:
    return F.avg_pool2d(F.avg_pool2d(x[None], (2 * r + 1, 1), 1, (r, 0)), (1, 2 * r + 1), 1, (0, r))[0]


def _invent(image: Tensor, hole: Tensor, known: Tensor) -> Tensor:
    """`image` (3, H, W) with its `hole` (bool, H, W) drawn in from the `known` pixels around it, from the edge of
    what is known inward: the pixels within r px of it take the mean of what is known within r px, r doubling."""
    done, r = known & ~hole, 1
    while (hole & ~done).any() and r <= max(hole.shape):
        weight, total = _box(done[None].float(), r), _box(image * done, r)
        new = hole & ~done & (weight[0] > 0)
        image, done, r = torch.where(new, total / weight.clamp(min=1e-12), image), done | new, 2 * r
    return image


def glide(frames: Tensor, tracks: list[Track], split: Callable[..., list[Layer]]
          ) -> tuple[Callable[..., list[Layer]], list[Track]]:
    """The layers of `split` (a backdrop and a front, `layers.split`) with every held drawing that travels moved
    along the path through the places of its drawings, and the tracks they need.

    The front's pieces are followed through the shot (`follow`). One that glides (`_decide`) gets a track of its
    own (a `Slide`), a translation through the measured place of each of its drawings: along an axis no frame edge
    cuts, it passes through each drawing's place at the centre of its hold (`tracks.sample`), along one an edge cuts,
    it is never shown further in than drawn (`_knots`), and either way at a redraw the outgoing and the incoming
    drawing stand at one place of the path. Its layer is its piece of the front, cut out whole (`_filled`), so it is shown
    unchanged and only while its frame is the nearest one. The layers of a frame, back to
    front: the backdrop; the specks of the front (pieces under LEAST pixels), so a gliding drawing covers them, as
    it does in the frames; one layer per gliding thing (empty where it is not in the frame); the rest of the front
    (the drawings that hold) with the lighting field, last; where nothing glides, the layers of `split`. Returns
    the layers and `tracks` with the gliding things' tracks added after them. The layers carry `drawings`, what was
    decided for every thing followed, as plain data (`report`).

    Under the gliding drawings, and MARGIN px around, the back layer is the variant's own, not `split`'s: each point
    of the backdrop's track from the frame nearest in time, over the whole shot, that shows it at least MARGIN px from
    every front matte, moved along the track and the lighting taken off; where no frame shows it, drawn in from the
    backdrop known around it (`_invent`). The front is rebuilt over it, so every frame recomposes. `free(t)`, which the
    layers also carry, is what `evaluate.made_up` takes: the output pixels at `t` that show that backdrop or the soft
    edge of a gliding drawing, where no solid paint lies over them; each call appends [t, those pixels, those of them
    no frame shows] to the layers' `vouched`.
    """
    count, size = len(frames), tuple(frames.shape[-2:])
    back = tracks[split(0)[0].track]
    alphas, cells = [], []
    for n in range(count):
        front = split(n)[-1]
        alphas.append((1 - front.transmission[0]).half())
        cells.append(_cells(front))
    light = lambda m: layers_.field(cells[m], size)
    found: dict[int, Tensor] = {}

    def bigs(m: int) -> Tensor:
        if m not in found:
            found[m] = big(alphas[m])
        return found[m]
    drawings = follow(alphas, size)
    tau = layers_.noise(frames, back)
    decided = [_decide(d, _moves(frames, d, tau), back, bigs, light, size) for d in drawings]
    clears = [~layers_.dilate(a > 1 - SOLID, MARGIN) for a in alphas]
    del found, alphas
    moving = [(g, d) for g, d in zip(decided, drawings) if g.glides]
    if not moving:
        def same(n: int, without: frozenset = frozenset()) -> list[Layer]:
            return split(n, without)
        same.drawings = report(decided)
        return same, list(tracks)
    seen, every = shown(back, clears), list(tracks) + [g.track for g, _ in moving]
    cache: dict[tuple[int, frozenset], tuple[list[Layer], Tensor, Tensor]] = {}

    def drawn(n: int) -> list[Tensor | None]:
        return [_filled(d.pieces[n - d.first], size) if d.first <= n < d.first + len(d.pieces) else None
                for _, d in moving]

    def backing(n: int, base: list[Layer], without: frozenset) -> tuple[Tensor, Tensor, Tensor]:
        """Frame `n`'s back colour, the pixels of it under the gliding drawings that come from other frames or are
        invented, and those invented."""
        masks, none = [m for m in drawn(n) if m is not None], torch.zeros(size, dtype=torch.bool, device=frames.device)
        need = layers_.dilate(torch.stack(masks).any(0), MARGIN) if masks else none
        got = own = need & (base[-1].transmission.amin(0) >= SOLID) & ~torch.stack(masks + [none]).any(0)
        behind = torch.where(own, io.to_float(frames[n]) - light(n), base[0].colour)
        todo = need & ~own & plates.view(seen, back.matrices[n], size)[1]
        for m in sorted(range(count), key=lambda m: (abs(m - n), m)):
            if not todo.any():
                break
            if m == n or m in without:
                continue
            a = back.matrices[m] @ torch.linalg.inv(back.matrices[n])
            clear, _ = geometry.sample(clears[m][None].float(), a, size, 'nearest')
            take = todo & (clear[0] > 0.5) & render.shows(a, size, frames.device)
            if take.any():
                behind = torch.where(take, geometry.warp(io.to_float(frames[m]) - light(m), a)[0], behind)
                todo, got = todo & ~take, got | take
        unseen = need & ~got
        return _invent(behind, unseen, got | clears[n]) if unseen.any() else behind, need & ~own, unseen

    def layers(n: int, without: frozenset = frozenset()) -> list[Layer]:
        """Frame `n`'s layers, back to front. Frames in `without` are not read to complete the back layer."""
        if (n, without) not in cache:
            base = split(n, without)
            (behind, taken, unseen), front = backing(n, base, without), base[-1]
            transmission = front.transmission
            colour, lit = front.colour + transmission * (base[0].colour - behind), light(n)
            low = (transmission.amin(0) < SOLID) & ~big(1 - transmission[0])
            masks = drawn(n)
            under = low | torch.stack([m for m in masks if m is not None] or [low]).any(0)
            out = [base[0]._replace(colour=behind),
                   Layer(front.track, torch.where(low, colour - lit, 0.0), torch.where(low, transmission, 1.0))]
            zero, one = colour.new_zeros(()).expand_as(colour), colour.new_ones(()).expand_as(colour)
            hole = transmission[0] >= SOLID
            for k, m in enumerate(masks):
                out.append(Layer(len(tracks) + k, zero, one) if m is None else
                           Layer(len(tracks) + k, torch.where(m, torch.where(hole, io.to_float(frames[n]), colour) - lit, 0.0),
                                 torch.where(m & ~hole, transmission, torch.where(m, 0.0, 1.0))))
            out.append(Layer(front.track, torch.where(under, lit, colour), torch.where(under, 1.0, transmission)))
            while len(cache) >= KEEP:
                cache.pop(next(iter(cache)))
            cache[n, without] = out, taken, unseen
        return cache[n, without][0]

    def free(t: float) -> Tensor:
        n = render.nearest(t, count)
        layers(n)
        out, taken, unseen = cache[n, frozenset()]
        a = back.matrices[n] @ torch.linalg.inv(tracks_.sample(back, t))
        moved = lambda mask: geometry.sample(mask[None].float(), a, size, 'nearest')[0][0] > 0.5
        solid = (out[1].transmission.amax(0) <= 1 - SOLID) | (out[-1].transmission.amax(0) <= 1 - SOLID)
        soft = torch.zeros_like(solid)
        for layer in out[2:-1]:
            track = every[layer.track]
            dx, dy = (tracks_.sample(track, t)[:2, 2] - track.matrices[n][:2, 2]).tolist()
            solid |= _moved(layer.transmission.amax(0) <= 1 - SOLID, dx, dy)
            soft |= _moved(layer.transmission.amin(0) < SOLID, dx, dy)
        vouched = ~solid & layers_.dilate(moved(taken) | soft, 1)
        layers.vouched.append([t, int(vouched.sum()), int((vouched & moved(unseen)).sum())])
        return vouched

    layers.drawings, layers.free, layers.vouched = report(decided), free, []
    return layers, every


def report(decided: list[Glide]) -> list[dict]:
    """Per thing followed, as JSON data: its frames, whether it glides and why (not), per axis how it is sampled
    ('centred'; or, along an axis a frame edge cuts, which edge and whether its redraws go in, out or both), and its
    path: per redraw the frame it leaves, the shift in px, the overlap of the two drawings, and the pixels of it the
    shift and holding still explain (`_moves`)."""
    return [{'frames': list(g.frames), 'glides': g.glides, 'why': g.why, 'axes': g.axes,
             'path': [[n, round(dx, 1), round(dy, 1), round(iou, 3), m, h] for n, dx, dy, iou, m, h in g.steps]}
            for g in decided]
