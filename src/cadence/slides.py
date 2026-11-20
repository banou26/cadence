"""Slides: drawings that travel glide from each drawing's place to the next, the places measured by an optical flow
model.

An experiment the owner asked for (`convert --glide`), off by default, on the layers of DESIGN.md, section 4.2.
"""

import math
from typing import Callable, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch import Tensor

from . import geometry, io, plates, render
from . import layers as layers_
from . import tracks as tracks_
from .model import Layer, Track

STILL = 2.0
AGREE = 3.0
JUMP = 6.0
LIKE = 0.4
LEAST = 30
MEASURE = 10
TRAVEL = 8.0
EMBED = 8
RING = 30
GLOW = 100 / 255
RIM = 3
SOLID = 0.999
MARGIN = geometry.LOBES
KEEP = 4
UPDATES = 20

Flow = Callable[[int], Tensor]


class Part(NamedTuple):
    """One drawing through one hold, frames `first` to `last`, on the flow grid: how many pixels, its displacement in
    px from the drawing before and to the drawing after (medians of the trusted flow over it; None where under MEASURE
    of its pixels have one), and the frame edges it touches ('t', 'b', 'l', 'r')."""
    first: int
    last: int
    size: int
    before: tuple[float, float] | None
    after: tuple[float, float] | None
    edges: str


def raft(frames: Tensor) -> Flow:
    """`flow(n)` (2, 2, h, w): where each pixel of frame `n` goes in frame `n + 1`, and each pixel of `n + 1` in `n`,
    in px of the full size, from RAFT (torchvision's `raft_large` with its pretrained weights) at half size, or at
    full size below 256 lines (the model needs 128)."""
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
    model = raft_large(weights=Raft_Large_Weights.DEFAULT).eval().to(frames.device)
    step = 2 if min(frames.shape[-2:]) >= 256 else 1
    h, w = (s // step for s in frames.shape[-2:])
    ph, pw = -h % 8, -w % 8

    def small(n: int) -> Tensor:
        x = F.interpolate(io.to_float(frames[n])[None], size=(h, w), mode='bilinear', antialias=True) * 2 - 1
        return F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), mode='replicate')

    @torch.no_grad()
    def flow(n: int) -> Tensor:
        a, b = small(n), small(n + 1)
        out = model(torch.cat([a, b]), torch.cat([b, a]), num_flow_updates=UPDATES)[-1]
        return out[..., ph // 2:ph // 2 + h, pw // 2:pw // 2 + w] * step
    return flow


def _read(f: Tensor, at: Tensor) -> tuple[Tensor, Tensor]:
    """`f` (C, h, w) read bilinearly at each pixel moved by `at` (2, h, w, in pixels of the grid), and where that
    lies inside the grid."""
    h, w = f.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=f.device), torch.arange(w, device=f.device), indexing='ij')
    x, y = x + at[0], y + at[1]
    g = torch.stack([x / max(w - 1, 1) * 2 - 1, y / max(h - 1, 1) * 2 - 1], -1)[None].to(f.dtype)
    inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    return F.grid_sample(f[None], g, align_corners=True, padding_mode='border')[0], inside


def holds(fl: Tensor, scale: float) -> tuple[Tensor, Tensor, Tensor]:
    """From the flows `fl` (count - 1, 2: forward and backward, 2, h, w; `Flow`), per frame and pixel of the flow
    grid the first and the last frame of the hold its content is in (int16, count x h x w): the run of pairs over which
    it moves under STILL px both ways. And per pair and direction where the flow is trusted (bool, count - 1 x 2 x h x
    w): it leads inside the frame, and the other direction read there comes back within AGREE px. `scale`: full size
    px a grid pixel."""
    count, (h, w) = len(fl) + 1, fl.shape[-2:]
    trust = torch.zeros(count - 1, 2, h, w, dtype=torch.bool, device=fl.device)
    still = torch.zeros(count - 1, h, w, dtype=torch.bool, device=fl.device)
    for n in range(count - 1):
        f = fl[n].float()
        still[n] = (f.norm(dim=1) < STILL).all(0)
        for k in (0, 1):
            back, inside = _read(f[1 - k], f[k] / scale)
            trust[n, k] = inside & ((f[k] + back).norm(dim=0) < AGREE)
    first = torch.zeros(count, h, w, dtype=torch.int16, device=fl.device)
    last = torch.full_like(first, count - 1)
    for n in range(1, count):
        first[n] = torch.where(still[n - 1], first[n - 1], n)
    for n in range(count - 2, -1, -1):
        last[n] = torch.where(still[n], last[n + 1], n)
    return first, last, trust


def _median(region: Tensor, end: tuple[Tensor, Tensor] | None) -> tuple[float, float] | None:
    if end is None or int((region & end[1]).sum()) < MEASURE:
        return None
    return tuple(end[0][:, region & end[1]].median(1).values.tolist())


def _mean(p: Part) -> tuple[float, float] | None:
    seen = [d for d in (p.before, p.after) if d is not None]
    return tuple(sum(v) / len(seen) for v in zip(*seen)) if seen else None


def _like(u: tuple[float, float] | None, v: tuple[float, float] | None) -> bool:
    """Whether two displacements are one drawing's: within JUMP px or LIKE of the larger."""
    return u is not None and v is not None and math.dist(u, v) <= max(JUMP, LIKE * max(math.hypot(*u), math.hypot(*v)))


def _hosts(here: Tensor, found: list[Part]) -> dict[int, int]:
    """Per part a frame shows (`here`, its labels on the flow grid), the part whose path it follows: the largest
    larger part it touches that moves like it (`_like`, on the mean of what is measured into and out of each), or that
    is over EMBED times its size and holds over a third of its outline (a piece of a drawing whose flow followed
    something else); and that one's, and so on; else itself. So an arm redrawn a little further than its body, or on its
    own timing (a head on twos over a body on threes), stays on its drawing."""
    pairs = torch.cat([torch.stack([here[:, :-1], here[:, 1:]], -1).reshape(-1, 2), torch.stack([here[:-1], here[1:]], -1).reshape(-1, 2)])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs, counts = torch.unique(torch.cat([pairs, pairs.flip(1)]), dim=0, return_counts=True)
    outline: dict[int, int] = {}
    for (i, _), c in zip(pairs.tolist(), counts.tolist()):
        outline[i] = outline.get(i, 0) + c
    host = {}
    for (i, j), c in zip(pairs.tolist(), counts.tolist()):
        if i < 0 or j < 0 or found[j].size <= found[i].size:
            continue
        held = found[j].size > EMBED * found[i].size and c > outline[i] / 3
        if (held or _like(_mean(found[i]), _mean(found[j]))) and (i not in host or found[j].size > found[host[i]].size):
            host[i] = j
    out = {}
    for i in [i for i in here.unique().tolist() if i >= 0]:
        j = i
        while j in host:
            j = host[j]
        out[i] = j
    return out


def _split(mask: Tensor, ends: list[tuple[Tensor, Tensor] | None]) -> Tensor:
    """The drawings among one hold's pixels (`mask`, bool h x w) as labels (int, 0 outside). `ends`: the displacement
    (2, h, w) from the drawing before and to the drawing after, with where it is trusted (None at the shot's ends).
    Two neighbours are one piece when an end is trusted at both and agrees within JUMP px, and none trusted at both
    differs by more (so two drawings that meet where the flow is not trusted stay two; a hold as long as the shot has
    no ends, and its pieces are its connected regions); pieces under LEAST pixels go, and every other pixel of the
    hold joins the nearest piece of the hold it is connected to (a drawing most of whose flow is not trusted, as it
    leaves the frame, is not torn into the pieces where it is)."""
    h, w = mask.shape
    index = torch.arange(h * w, device=mask.device).reshape(h, w)
    pairs = []
    for dy, dx in ((0, 1), (1, 0)):
        a, b = (slice(0, h - dy), slice(0, w - dx)), (slice(dy, h), slice(dx, w))
        agree, differ = torch.zeros_like(mask[a]), torch.zeros_like(mask[a])
        for d, ok in (e for e in ends if e is not None):
            both, far = ok[a] & ok[b], (d[:, a[0], a[1]] - d[:, b[0], b[1]]).norm(dim=0) > JUMP
            agree, differ = agree | both & ~far, differ | both & far
        joined = mask[a] & mask[b] & agree & ~differ
        pairs.append(torch.stack([index[a][joined], index[b][joined]]))
    edges = torch.cat(pairs, 1).cpu().numpy()
    _, lab = connected_components(coo_matrix((np.ones(edges.shape[1]), edges), shape=(h * w, h * w)), directed=False)
    lab = lab.reshape(h, w) + 1 if any(ends) else ndimage.label(mask.cpu().numpy())[0]
    lab = np.where(mask.cpu().numpy() & (np.bincount(lab.ravel())[lab] >= LEAST), lab, 0)
    if not lab.any():
        return torch.zeros_like(mask, dtype=torch.int64)
    region = ndimage.label(mask.cpu().numpy(), structure=np.ones((3, 3)))[0]
    iy, ix = ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
    lab = torch.from_numpy(np.where((region > 0) & (region[iy, ix] == region), lab[iy, ix], 0)).to(mask.device)
    return lab


def parts(fl: Tensor, first: Tensor, last: Tensor, trust: Tensor, scale: float) -> tuple[Tensor, list[Part]]:
    """The drawings of every hold of two frames or more (`_split`) as `Part`s, and per frame the part each pixel of
    the flow grid shows (int32, count x h x w; -1 where none). The shot's first and last frame, when a redraw follows
    or precedes them, are the end of a hold the shot cut: their pixels whose trusted flow lands on a part of the frame
    next to them are a hold of their own."""
    count, (h, w) = len(fl) + 1, fl.shape[-2:]
    labels = torch.full((count, h, w), -1, dtype=torch.int32, device=fl.device)
    found = []

    def add(a: int, b: int, mask: Tensor) -> None:
        ends = [(-fl[a - 1, 1].float(), trust[a - 1, 1]) if a else None, (fl[b, 0].float(), trust[b, 0]) if b < count - 1 else None]
        lab = _split(mask, ends)
        for k in [i for i in lab.unique().tolist() if i > 0]:
            region = lab == k
            ys, xs = region.nonzero(as_tuple=True)
            edges = ''.join(e for e, on in zip('tblr', (ys.min() == 0, ys.max() == h - 1, xs.min() == 0, xs.max() == w - 1)) if on)
            labels[a:b + 1, region] = len(found)
            found.append(Part(a, b, len(ys), *(_median(region, e) for e in ends), edges))
    for a in range(count):
        starts = (first[a] == a) & (last[a] > a)
        for b in torch.unique(last[a][starts]).tolist():
            add(a, b, starts & (last[a] == b))
    gy, gx = torch.meshgrid(torch.arange(h, device=fl.device), torch.arange(w, device=fl.device), indexing='ij')
    for n, k, m in ((0, 0, 1), (count - 1, 1, count - 2)) if count > 1 else ():
        f = fl[min(n, m), k].float() / scale
        u, v = (gx + f[0]).round().long().clamp(0, w - 1), (gy + f[1]).round().long().clamp(0, h - 1)
        add(n, n, (first[n] == last[n]) & trust[min(n, m), k] & (labels[m][v, u] >= 0))
    return labels, found


def links(fl: Tensor, labels: Tensor, found: list[Part], trust: Tensor, scale: float
          ) -> tuple[dict[int, tuple[int, tuple[float, float]]], dict[tuple[int, int], int]]:
    """Which part each part is redrawn as at the redraw after its hold, and the displacement there: {part: (next,
    (dx, dy))}. Each trusted pixel of a part that ends at a redraw votes, by its flow, for the part it lands on in the
    next frame, and each of a part that starts there, by its backward flow, for the part it comes from; the pairs
    with the most votes are linked first, each part once on either side, when a fifth of the smaller voted for the
    pair. The displacement is the median of their votes' flows.

    Also, per pair of parts (a, b), how many pixels of `b`, carried by their flow (trusted or not) across the redraw,
    land on `a` instead of on what `b` is redrawn as: `a` covers `b` there."""
    count, (h, w) = len(labels), labels.shape[-2:]
    size = torch.tensor([p.size for p in found], device=fl.device)
    ends, starts = (torch.tensor([getattr(p, k) for p in found], device=fl.device) for k in ('last', 'first'))
    gy, gx = torch.meshgrid(torch.arange(h, device=fl.device), torch.arange(w, device=fl.device), indexing='ij')
    nexts, over = {}, {}
    for b in range(count - 1 if found else 0):
        votes = []
        for k, (src, dst) in enumerate(((labels[b], labels[b + 1]), (labels[b + 1], labels[b]))):
            f = fl[b, k].float()
            mine, theirs = (ends, starts) if k == 0 else (starts, ends)
            u, v = (gx + f[0] / scale).round().long(), (gy + f[1] / scale).round().long()
            to = torch.where((u >= 0) & (u < w) & (v >= 0) & (v < h), dst[v.clamp(0, h - 1), u.clamp(0, w - 1)].long(), -1)
            ok = (src >= 0) & (mine[src.clamp(min=0).long()] == b + k)
            hit = (to >= 0) & (theirs[to.clamp(min=0)] == b + 1 - k)
            votes.append((src.long(), to, f * (1 - 2 * k), ok, hit))
        pairs = [torch.stack([s[ok & hit & trust[b, k]], t[ok & hit & trust[b, k]]][::1 - 2 * k], 1)
                 for k, (s, t, _, ok, hit) in enumerate(votes)]
        if not sum(len(p) for p in pairs):
            continue
        found_pairs, tally = torch.unique(torch.cat(pairs), dim=0, return_counts=True)
        taken = set()
        for (x, y), c in sorted(zip(found_pairs.tolist(), tally.tolist()), key=lambda r: -r[1]):
            if x in nexts or ('in', y) in taken or c < max(MEASURE, 0.2 * min(int(size[x]), int(size[y]))):
                continue
            values = [d[:, ok & hit & trust[b, k] & (s == (x, y)[k]) & (t == (y, x)[k])] for k, (s, t, d, ok, hit) in enumerate(votes)]
            nexts[x] = y, tuple(torch.cat(values, 1).median(1).values.tolist())
            taken.add(('in', y))
        succ = {x: y for x, (y, _) in nexts.items() if found[x].last == b}
        prev = {y: x for x, y in succ.items()}
        for k, (s, t, _, ok, hit) in enumerate(votes):
            partner = torch.full((len(found),), -2, dtype=torch.long, device=fl.device)
            for x, y in (succ if k == 0 else prev).items():
                partner[x] = y
            cover = ok & (t >= 0) & (t != partner[s.clamp(min=0)]) & (t != s)
            for (a, c), v in zip(*torch.unique(torch.stack([t[cover], s[cover]], 1), dim=0, return_counts=True)):
                over[a.item(), c.item()] = over.get((a.item(), c.item()), 0) + v.item()
    return nexts, over


def _knot(d: tuple[float, float], before: str, after: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """At a redraw that moves a drawing by `d` (px), the offset from its place of the drawing after it, and of the
    drawing before it, there: both at one place half way, except that a drawing an edge cuts (`before` and `after`:
    the edges that cut them) is never shown further in than it was drawn. Along an axis where that leaves no place,
    neither moves."""
    out = []
    for v, (near, far) in zip(d, ('lr', 'tb')):
        lo = max([-v] * (far in before) + [0.0] * (far in after), default=-math.inf)
        hi = min([-v] * (near in before) + [0.0] * (near in after), default=math.inf)
        k = min(max(-v / 2, lo), hi)
        out.append((k, k + v) if lo <= hi else (0.0, 0.0))
    return (out[0][0], out[1][0]), (out[0][1], out[1][1])


def paths(found: list[Part], nexts: dict, count: int) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Per part, its offset in px from where it is drawn at the start of its hold (half a frame before its first frame)
    and at its end (half a frame after its last), so that at each redraw the drawings before and after stand at one
    place (`_knot`); it goes straight from one to the other. A redraw that moves it under TRAVEL px does not move it.
    A part that is not redrawn from another (it comes in, or its link was lost) takes the displacement measured into
    it, else the one out of it, for the redraw it lacks, as if the drawing before were cut by its edges; the same at
    its end. A hold the shot's first or last frame (of `count`) cuts goes at the speed of the hold beside it."""
    prevs = {y: (x, d) for x, (y, d) in nexts.items()}
    far = lambda d: d is not None and math.hypot(*d) >= TRAVEL
    span = lambda q: q.last - q.first + 1
    out = []
    for i, p in enumerate(found):
        x, d = prevs.get(i, (i, p.before or (nexts.get(i, (0, p.after))[1])))
        start = _knot(d, found[x].edges, p.edges)[0] if far(d) else (0.0, 0.0)
        y, d = nexts.get(i, (i, p.after or prevs.get(i, (0, p.before))[1]))
        end = _knot(d, p.edges, found[y].edges)[1] if far(d) else (0.0, 0.0)
        if p.first == 0 and i not in prevs and i in nexts:
            start = tuple(b - (b - a) * span(p) / span(found[y]) for a, b in zip(start, end))
        if p.last == count - 1 and i not in nexts and i in prevs:
            end = tuple(a + (b - a) * span(p) / span(found[x]) for a, b in zip(start, end))
        out.append((start, end))
    return out


def offset(p: Part, path: tuple, t: float) -> tuple[float, float]:
    """Part `p`'s offset in px at time `t` along its `path` (`paths`)."""
    s = min(max((t - p.first + 0.5) / (p.last - p.first + 1), 0.0), 1.0)
    return tuple(a + (b - a) * s for a, b in zip(*path))


def shown(back: Track, clears: list[Tensor]) -> plates.Plate:
    """The points of the backdrop's track some frame shows clear of the drawings (`clears`, per frame): a plate whose
    `known` says it (its colour is not used)."""
    origin, (hp, wp) = plates.extent(back)
    known = torch.zeros(hp, wp, dtype=torch.bool, device=clears[0].device)
    for m, clear in enumerate(clears):
        there, inside = geometry.sample(clear[None].float(), plates.onto(origin, back.matrices[m]), (hp, wp), 'nearest')
        known |= inside & (there[0] > 0.5)
    return plates.Plate(known[None].float(), known, origin)


def _glows(mask: Tensor, lift: Tensor, ring: int) -> bool:
    """Whether a part (`mask`, on the flow grid) is a glow's core: over a quarter of the RING around it is front of the
    split in no part, and that lifts what lies behind by over GLOW on average (`lift`, NaN elsewhere: the frame less
    the back layer, its largest channel). Its halo would stay while it glides (street-busy: the fireball's parts 144
    to 177 codes over 55 to 86% of their ring, every other part of over 3000 pixels 87 codes at most)."""
    around = lift[layers_.dilate(mask, ring) & ~mask]
    junk = around[~around.isnan()]
    return len(junk) > around.numel() / 4 and float(junk.mean()) > GLOW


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


def _crop(paint: Tensor, colour: Tensor, transmission: Tensor) -> tuple[tuple[int, int], Tensor]:
    """A part's paint as a crop: its top left corner (y, x) on the screen and (4, h, w) premultiplied colour and
    transmission, MARGIN px of nothing (transmission 1) around it, inside the screen or out."""
    ys, xs = paint.nonzero(as_tuple=True)
    y0, y1, x0, x1 = int(ys.min()) - MARGIN, int(ys.max()) + 1 + MARGIN, int(xs.min()) - MARGIN, int(xs.max()) + 1 + MARGIN
    out = torch.zeros(4, y1 - y0, x1 - x0, device=paint.device)
    out[3] = 1
    h, w = paint.shape
    a, b, c, d = max(y0, 0), min(y1, h), max(x0, 0), min(x1, w)
    inside = paint[a:b, c:d]
    out[:3, a - y0:b - y0, c - x0:d - x0] = torch.where(inside, colour[:, a:b, c:d], 0.0)
    out[3, a - y0:b - y0, c - x0:d - x0] = torch.where(inside, transmission[a:b, c:d], 1.0)
    return (y0, x0), out


def _paste(image: Tensor, corner: tuple[int, int], crop: Tensor, by: tuple[float, float]) -> Tensor:
    """`image` (3, H, W) with `crop` (`_crop`) laid over it at `corner` moved by `by` (dx, dy) px."""
    ix, iy = math.floor(by[0]), math.floor(by[1])
    if by[0] != ix or by[1] != iy:
        crop = geometry.warp(crop, geometry.translation(ix - by[0], iy - by[1], crop.device))[0]
    (h, w), (ch, cw) = image.shape[-2:], crop.shape[-2:]
    y, x = corner[0] + iy, corner[1] + ix
    a, b, c, d = max(y, 0), min(y + ch, h), max(x, 0), min(x + cw, w)
    if a < b and c < d:
        part = crop[:, a - y:b - y, c - x:d - x]
        image[:, a:b, c:d] = part[:3] + part[3:].clamp(0, 1) * image[:, a:b, c:d]
    return image


def _stamp(size: tuple[int, int], corner: tuple[int, int], crop: Tensor, by: tuple[float, float]) -> Tensor:
    """Bool (H, W): where the crop's paint (transmission under SOLID) lies when moved by `by`, to the nearest px."""
    out = torch.zeros(size, dtype=torch.bool, device=crop.device)
    y, x = corner[0] + round(by[1]), corner[1] + round(by[0])
    (h, w), (ch, cw) = size, crop.shape[-2:]
    a, b, c, d = max(y, 0), min(y + ch, h), max(x, 0), min(x + cw, w)
    if a < b and c < d:
        out[a:b, c:d] = crop[3, a - y:b - y, c - x:d - x] < SOLID
    return out


def _chains(count: int, nexts: dict) -> list[int]:
    """Per part, the first part of the chain of redraws it is in (`links`): one id per drawing followed."""
    prevs = {y: x for x, (y, _) in nexts.items()}
    out = []
    for i in range(count):
        while i in prevs:
            i = prevs[i]
        out.append(i)
    return out


def glide(frames: Tensor, tracks: list[Track], split: Callable[..., list[Layer]], flow: Flow | None = None
          ) -> Callable[..., list[Layer]]:
    """The layers of `split` (a backdrop and a front, `layers.split`), with the variant's own render: every drawing
    that travels glides, through each of its holds, from half way between it and the drawing before to half way
    between it and the drawing after.

    The drawings and their places come from the optical flow (`flow`, by default `raft`) between consecutive
    frames, never from pixels it makes: the holds of each pixel (`holds`), the drawings in each hold (`parts`), what
    each is redrawn as and how far it moves there (`links`), and its path (`paths`; a frame edge that cuts it, and a
    redraw under TRAVEL px, as said there). Each drawing is shown whole, as its own frame has it (its soft rim from
    the split's front), only while that frame is the nearest one, moved as one rigid thing; a piece that moves like
    the drawing it touches, or lies inside it, goes with it (`_hosts`); the core of a glow holds (`_glows`). The
    drawings of a frame are laid back to front as the frames show them cover each other (`links`).

    Under the drawings that glide, and MARGIN px around, the back layer is the variant's own: each point of the
    backdrop's track from the frame nearest in time, over the whole shot, that shows it at least MARGIN px from every
    drawing (the pixels the flow proves move with the backdrop, in no part), moved along the track and the lighting
    taken off; where no frame shows it, drawn in from the backdrop known around it (`_invent`). The front's specks
    that are in no part lie under the drawings, and the lighting stays where it is.

    The returned `layers(n, without)` are `split`'s, for the scores of the layers. They carry: `at(t, n=None)`, the
    variant's output at `t` from frame `n` (by default the nearest); `free(t)`, what `evaluate.made_up` takes: the
    output pixels at `t` that show a drawing that glides or the backdrop the variant draws, which no track of the
    shot explains (each call appends [t, those pixels, those of them no frame shows] to `vouched`); and `drawings`,
    per drawing followed that travels (`report`)."""
    count, size, device = len(frames), tuple(frames.shape[-2:]), frames.device
    back = tracks[split(0)[0].track]
    flow = flow or raft(frames)
    fl = torch.stack([flow(n).half() for n in range(count - 1)])
    del flow
    scale = size[1] / fl.shape[-1]
    first, last, trust = holds(fl, scale)
    labels, found = parts(fl, first, last, trust, scale)
    del first, last
    nexts, over = links(fl, labels, found, trust, scale)
    ways = paths(found, nexts, count)
    gliding = [any(v for v in start + end) for start, end in ways]
    chains = _chains(len(found), nexts)

    def same(n: int, without: frozenset = frozenset()) -> list[Layer]:
        return split(n, without)
    same.drawings, same.vouched = report(found, nexts, gliding, chains), []
    if not any(gliding):
        return same
    up = lambda x: F.interpolate(x[None, None].float(), size=size, mode='nearest')[0, 0] > 0.5
    grid = torch.meshgrid(*(torch.arange(s, device=device) for s in fl.shape[-2:]), indexing='ij')
    pos = torch.stack(grid[::-1], -1).double() * scale + (scale - 1) / 2

    def clear(m: int, front: Layer) -> Tensor:
        """Frame `m`'s pixels at least MARGIN px from every drawing: the flow proves they move with the backdrop, they
        are in no part, and the split's front does not hold them (a glow over the backdrop moves with it)."""
        ok = torch.zeros(fl.shape[-2:], dtype=torch.bool, device=device)
        for k, o in ((0, m + 1), (1, m - 1)):
            if 0 <= o < count:
                f = fl[m if k == 0 else o, k].float()
                a = back.matrices[o] @ torch.linalg.inv(back.matrices[m])
                carried = (geometry.apply(a, pos) - pos).permute(2, 0, 1)
                ok |= trust[m if k == 0 else o, k] & ((f - carried).norm(dim=0) < AGREE)
        return ~layers_.dilate(~up(ok & (labels[m] < 0)) | (front.transmission.amin(0) < SOLID), MARGIN)

    def lifted(m: int, base: list[Layer]) -> Tensor:
        """Frame `m`'s lift over the back layer (`_glows`) on the flow grid, where the split's front in no part is."""
        pool = lambda x: F.avg_pool2d(x[None], round(scale))[0]
        lift = pool((io.to_float(frames[m]) - base[0].colour).amax(0, keepdim=True))[0]
        return torch.where((pool(base[-1].transmission.amin(0, keepdim=True))[0] < SOLID) & (labels[m] < 0), lift, torch.nan)
    clears, cells, lifts = zip(*[(clear(m, base[-1]), _cells(base[-1]), lifted(m, base))
                                 for m, base in ((m, split(m)) for m in range(count))])
    lit = [i for i, p in enumerate(found) if gliding[i] and _glows(labels[p.first] == i, lifts[p.first], round(RING / scale))]
    for i in {k for k, c in enumerate(chains) if c in {chains[j] for j in lit}}:
        gliding[i], ways[i] = False, ((0.0, 0.0), (0.0, 0.0))
    same.drawings = report(found, nexts, gliding, chains)
    if not any(gliding):
        return same
    seen = shown(back, clears)
    light = lambda m: layers_.field(cells[m], size)
    depth: dict[tuple[int, int], int] = {}
    for (a, b), v in over.items():
        depth[chains[a], chains[b]] = depth.get((chains[a], chains[b]), 0) + v

    def behind(n: int, base: list[Layer], paint: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Frame `n`'s back colour, the pixels of it under the gliding drawings (`paint`) that come from other
        frames or are invented, and those invented."""
        need = layers_.dilate(paint, MARGIN)
        own = need & ~paint & (base[-1].transmission.amin(0) >= SOLID)
        colour, got = torch.where(own, io.to_float(frames[n]) - light(n), base[0].colour), own
        todo = need & ~own & plates.view(seen, back.matrices[n], size)[1]
        for m in sorted(range(count), key=lambda m: (abs(m - n), m)):
            if not todo.any():
                break
            if m == n:
                continue
            a = back.matrices[m] @ torch.linalg.inv(back.matrices[n])
            there, _ = geometry.sample(clears[m][None].float(), a, size, 'nearest')
            take = todo & (there[0] > 0.5) & render.shows(a, size, device)
            if take.any():
                colour = torch.where(take, geometry.warp(io.to_float(frames[m]) - light(m), a)[0], colour)
                todo, got = todo & ~take, got | take
        unseen = need & ~got
        return _invent(colour, unseen, got | clears[n]) if unseen.any() else colour, need & ~own, unseen

    cache: dict[int, tuple] = {}

    def state(n: int) -> tuple:
        """Frame `n`'s base layers (its back colour, then the front's specks in no part and the lighting), its drawings
        back to front as (the part whose path they follow, corner, crop), each one crop so no seam opens inside it, and
        the back's pixels from other frames and those invented."""
        if n not in cache:
            base = split(n)
            front, lit, a = base[-1], light(n), io.to_float(frames[n])
            trans, here = front.transmission, labels[n]
            root, masks = _hosts(here, found), {}
            for i in [i for i in here.unique().tolist() if i >= 0]:
                masks[root[i]] = masks.get(root[i], False) | (here == i)
            masks = {r: up(m) for r, m in masks.items()}
            anyone = torch.stack(list(masks.values())).any(0) if masks else torch.zeros(size, dtype=torch.bool, device=device)
            soft = trans.amin(0) < SOLID
            paints, rest = {}, soft.clone()
            for r, m in masks.items():
                core = m & ~layers_.dilate(~m, RIM) if gliding[r] else torch.zeros_like(soft)
                paints[r] = core, (layers_.dilate(m, RIM) & ~anyone | m) & soft & ~core
                rest &= ~(paints[r][0] | paints[r][1])
            moving = torch.stack([p[0] | p[1] for r, p in paints.items() if gliding[r]] or [torch.zeros_like(soft)]).any(0)
            colour, taken, unseen = behind(n, base, moving)
            painted = front.colour + trans * (base[0].colour - colour) - trans * lit
            low = Layer(front.track, torch.where(rest, painted + trans * lit, lit), torch.where(rest, trans, 1.0))
            kept = [r for r, p in paints.items() if (p[0] | p[1]).any()]
            ahead = lambda c, d: depth.get((c, d), 0) > depth.get((d, c), 0) + 2
            rank = {r: sum(ahead(chains[r], chains[s]) - ahead(chains[s], chains[r]) for s in kept) for r in kept}
            order = []
            for r in sorted(kept, key=rank.get):
                core, rim = paints[r]
                corner, crop = _crop(core | rim, torch.where(core, a, painted), torch.where(core, 0.0, trans[0]))
                order.append((r, corner, crop))
            while len(cache) >= KEEP:
                cache.pop(next(iter(cache)))
            cache[n] = [base[0]._replace(colour=colour), low], order, taken, unseen
        return cache[n]

    def at(t: float, n: int | None = None) -> Tensor:
        n = render.nearest(t, count) if n is None else n
        image = render.at(frames, tracks, n, t, lambda m: state(m)[0])
        for i, corner, crop in state(n)[1]:
            image = _paste(image, corner, crop, offset(found[i], ways[i], t))
        return image.clamp(0, 1)

    def free(t: float) -> Tensor:
        n = render.nearest(t, count)
        _, order, taken, unseen = state(n)
        a = back.matrices[n] @ torch.linalg.inv(tracks_.sample(back, t))
        moved = lambda mask: geometry.sample(mask[None].float(), a, size, 'nearest')[0][0] > 0.5
        glided = torch.zeros(size, dtype=torch.bool, device=device)
        for i, corner, crop in order:
            if gliding[i]:
                glided |= _stamp(size, corner, crop, offset(found[i], ways[i], t))
        vouched = layers_.dilate(moved(taken) | glided, 1)
        same.vouched.append([t, int(vouched.sum()), int((vouched & moved(unseen)).sum())])
        return vouched

    same.at, same.free = at, free
    return same


def report(found: list[Part], nexts: dict, gliding: list[bool], chains: list[int]) -> list[dict]:
    """Per drawing followed (a chain of parts, `links`) that a redraw moves TRAVEL px or more, as JSON data: its
    frames, whether it glides, and per redraw the frame it leaves and the displacement in px."""
    rows: dict[int, dict] = {}
    for i, p in enumerate(found):
        row = rows.setdefault(chains[i], {'frames': [p.first, p.last], 'glides': False, 'path': []})
        row['frames'] = [min(row['frames'][0], p.first), max(row['frames'][1], p.last)]
        row['glides'] |= gliding[i]
        if i in nexts:
            row['path'].append([p.last, *(round(v, 1) for v in nexts[i][1])])
    return [r for r in rows.values() if any(math.hypot(dx, dy) >= TRAVEL for _, dx, dy in r['path'])]
