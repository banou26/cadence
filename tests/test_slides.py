import math
from pathlib import Path
from typing import NamedTuple

import pytest
import torch

from cadence import evaluate, render, slides
from cadence import geometry as g
from cadence.io import to_float, to_u16
from cadence.layers import dilate
from cadence.model import Layer, Track
from test_layers import SIZE, backdrop, box, cel, disc, pixels

FILL = (0.95, 0.15, 0.1)
HAND = (0.1, 0.8, 0.2)
EYE = (0.1, 0.2, 0.95)
MARK = (0.9, 0.1, 0.9)
SUN = (1.0, 0.9, 0.3)
HALO = 150


class Case(NamedTuple):
    frames: torch.Tensor
    tracks: list
    split: object
    flow: object


class Drawn(NamedTuple):
    """A drawing redrawn every `every` frames: drawing k (shown in frames k * every - phase to k * every + every - 1 -
    phase) stands at `place(k)` (None: not shown) and is `shape(k, x, y)` (colour, cover)."""
    place: object
    shape: object
    every: int = 3
    phase: int = 0


def bear(device, colour=FILL, eye=EYE, r=30):
    """A disc with a hand whose angle changes with each drawing and a 6 px eye of its own colour left of its centre."""
    def shape(k, x, y):
        body, cover = cel(device, [disc(x, y, r)], fill=colour)
        hand, held = cel(device, [disc(x + r * math.cos(1.3 * k), y + r * math.sin(1.3 * k), 9)], fill=HAND, ink=0)
        dot, seen = cel(device, [box(x - 18, y - 13, x - 12, y - 7)], fill=eye, ink=0)
        colour_, cover = body * (1 - held) + hand, torch.maximum(cover, held)
        return dot + (1 - seen) * colour_, torch.maximum(cover, seen)
    return shape


def shot(device, drawings, speed=4.0, count=15, light=0.0, glow=0.0, porous=0):
    """A backdrop sliding `speed` px a frame to the right under `drawings` (back to front), its exact layers as the
    split and its exact flow: each pixel of a drawing goes where its drawing goes, the rest with the backdrop.
    `light` is added to the whole frame, held by the front; `glow` is the cover of a yellow halo the front holds
    around the first drawing. `porous`: the split leaves see-through specks every that many px inside the front, their
    paint in the back layer (as on fur)."""
    backs, fronts, covers = [], [], []
    for n in range(count):
        colour, cover, masks = torch.zeros(3, *SIZE, device=device), torch.zeros(SIZE, device=device), []
        for d in drawings:
            at = d.place((n + d.phase) // d.every)
            if at is None:
                masks.append(None)
                continue
            c, v = d.shape((n + d.phase) // d.every, *at)
            colour, cover = c + (1 - v) * colour, v + (1 - v) * cover
            masks.append(v > 0.5)
        if glow:
            y, x = pixels(device)
            cx, cy = drawings[0].place((n + drawings[0].phase) // drawings[0].every)
            halo = glow * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / HALO ** 2).float()
            colour, cover = colour + (1 - cover) * halo * torch.tensor(SUN, device=device)[:, None, None], cover + (1 - cover) * halo
        colour = colour + (1 - cover) * light
        backs.append(0.7 * backdrop(device, n, speed=(speed, 0.0)))
        fronts.append((colour, 1 - cover.expand(3, -1, -1)))
        covers.append(masks)
    frames = to_u16(torch.stack([c + t * b for b, (c, t) in zip(backs, fronts)]))
    eye = torch.eye(3, dtype=torch.float64, device=device)
    tracks = [Track(torch.stack([g.translation(speed * n, 0.0, device) for n in range(count)]), 'translation', SIZE, 0.6),
              Track(eye.repeat(count, 1, 1), 'identity', SIZE, 0.3)]

    def split(n, without=frozenset()):
        colour, trans = fronts[n]
        if porous:
            yy, xx = (torch.arange(s, device=device) for s in SIZE)
            hole = (yy[:, None] % porous == 3) & (xx[None] % porous == 3) & ~dilate(trans[0] > 0, 3)
            return [Layer(0, torch.where(hole, colour, backs[n]), torch.zeros_like(trans)),
                    Layer(1, torch.where(hole, 0.0, colour), torch.where(hole, 1.0, trans))]
        return [Layer(0, backs[n], torch.zeros_like(trans)), Layer(1, colour, trans)]

    def flow(n):
        out = torch.zeros(2, 2, *SIZE, device=device)
        out[0, 0], out[1, 0] = speed, -speed
        for d, here, there in zip(drawings, covers[n], covers[n + 1]):
            a, b = d.place((n + d.phase) // d.every), d.place((n + 1 + d.phase) // d.every)
            if here is not None:
                out[0, :, here] = torch.tensor([b[0] - a[0], b[1] - a[1]] if b else [0.0, 0.0], device=device)[:, None]
            if there is not None:
                out[1, :, there] = torch.tensor([a[0] - b[0], a[1] - b[1]] if a else [0.0, 0.0], device=device)[:, None]
        return out
    return Case(frames, tracks, split, flow)


def spot(image, colour, size=16):
    """The centroid (x, y) of the pixels within 0.15 of `colour`, None unless there are `size` of them (an eye whole)."""
    near = ((image - torch.tensor(colour, device=image.device)[:, None, None]).abs() < 0.15).all(0)
    if int(near.sum()) < size:
        return None
    y, x = near.nonzero().double().mean(0).tolist()
    return x, y


def outputs(case, layers=None):
    count = len(case.frames)
    draw = (lambda t: layers.at(t)) if layers else (lambda t: render.at(case.frames, case.tracks, render.nearest(t, count), t, case.split))
    return [draw(t) for t in render.times(count)]


def steps(images, colour):
    """The moves (dx, dy) of a spot of `colour` between consecutive outputs that both show it whole."""
    seen = [spot(i, colour) for i in images]
    return [(b[0] - a[0], b[1] - a[1]) for a, b in zip(seen, seen[1:]) if a and b]


def test_a_flow_is_trusted_only_where_the_other_direction_brings_it_back(device):
    flow = torch.zeros(1, 2, 2, 8, 8, device=device)
    flow[0, 0, 0], flow[0, 1, 0], flow[0, 1, 1, :, 4:] = 2.0, -2.0, 9.0
    trust = slides.holds(flow, 1.0)[2]
    assert trust[0, 0, :, :2].all() and not trust[0, 0, :, 2:].any()


WALL = (140.0, 45.0, 176.0, 140.0)


def crossing(device):
    """A drawing redrawn on threes, 40 px to the left at each redraw, from over the right edge to past the left one,
    changing its hand at each redraw, behind a green box that holds in front; the shot cuts its first hold."""
    walker = Drawn(lambda k: (300.0 - 40 * k, 80.0), bear(device), phase=2)
    wall = Drawn(lambda k: (0.0, 0.0), lambda k, x, y: cel(device, [box(*WALL)], fill=HAND), 30)
    return shot(device, [walker, wall], count=30)


def test_a_drawing_that_crosses_the_frame_glides_from_its_first_output_to_its_last(device):
    case = crossing(device)
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    [row] = layers.drawings
    assert row["glides"] and row["frames"] == [0, 24] and all(abs(dx + 40) < 1 and abs(dy) < 1 for _, dx, dy in row['path'])
    glided, today = steps(outputs(case, layers), EYE), steps(outputs(case), EYE)
    assert len(glided) > 35 and all(-8.5 < dx < -2 and abs(dy) < 1 for dx, dy in glided)
    assert min(dx for dx, _ in today) < -35
    shows = [bool(((o - torch.tensor(FILL, device=device)[:, None, None]).abs() < 0.06).all(0).any()) for o in outputs(case, layers)]
    first, last = shows.index(True), len(shows) - 1 - shows[::-1].index(True)
    assert all(shows[first:last + 1]) and first == 0
    left = [int(((o - torch.tensor(FILL, device=device)[:, None, None]).abs() < 0.06).all(0).any(0).nonzero().min()) for o in outputs(case, layers)[:3]]
    assert left[0] > left[1] + 2 > left[2] + 4


def test_a_held_drawing_in_front_stays_where_it_is_and_hides_the_one_that_glides_behind_it(device):
    case = crossing(device)
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    x0, y0, x1, y1 = (int(v) for v in WALL)
    inside = (slice(None), slice(y0 + 1, y1), slice(x0 + 1, x1))
    for t, image in zip(render.times(30), outputs(case, layers)):
        assert (image[inside] - to_float(case.frames[render.nearest(t, 30)])[inside]).abs().max() < 0.02


def test_two_drawings_in_one_piece_of_the_front_each_glide_their_own_way(device):
    left = Drawn(lambda k: (170.0 - 24 * k, 70.0 + 6 * k), bear(device))
    right = Drawn(lambda k: (220.0 + 24 * k, 88.0 - 6 * k), bear(device, colour=(0.95, 0.85, 0.2), eye=MARK))
    case = shot(device, [left, right], count=12)
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    images = outputs(case, layers)
    a, b = steps(images, EYE), steps(images, MARK)
    assert len(a) > 20 and len(b) > 20
    assert all(-6 < dx < -2 and 0 < dy < 2 for dx, dy in a) and all(2 < dx < 6 and -2 < dy < 0 for dx, dy in b)


def test_drawings_redrawn_in_place_or_under_travel_px_away_do_not_move_and_nothing_changes(device):
    case = shot(device, [Drawn(lambda k: (200.0, 80.0), bear(device)), Drawn(lambda k: (90.0 - 3 * k, 80.0), bear(device))])
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    assert layers.drawings == [] and not hasattr(layers, 'at')
    assert all(torch.equal(x.colour, y.colour) for x, y in zip(layers(4), case.split(4)))


def together(case, layers, a, b):
    """Per output that shows both, how far the spot of colour `b` stands from that of `a` beyond where its own frame
    has it: 0 for two pieces that move as one."""
    out = []
    for t, image in zip(render.times(len(case.frames)), outputs(case, layers)):
        frame = to_float(case.frames[render.nearest(t, len(case.frames))])
        p = [spot(x, c) for x in (image, frame) for c in (a, b)]
        if all(p):
            out.append(math.dist((p[1][0] - p[0][0], p[1][1] - p[0][1]), (p[3][0] - p[2][0], p[3][1] - p[2][1])))
    return out


def hat(device, colour=(0.9, 0.9, 0.2)):
    return lambda k, x, y: (lambda c, m: (m[0] + (1 - m[1]) * c[0], torch.maximum(c[1], m[1])))(
        cel(device, [box(x - 15, y - 10, x + 15, y + 10)], fill=colour), cel(device, [box(x - 3, y - 3, x + 3, y + 3)], fill=MARK, ink=0))


def test_a_piece_redrawn_on_its_own_timing_stays_on_its_drawing(device):
    body = Drawn(lambda k: (250.0 - 30 * k, 90.0), bear(device))
    top = Drawn(lambda k: (250.0 - 20 * k, 52.0), hat(device), every=2)
    case = shot(device, [body, top])
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    gaps = together(case, layers, EYE, MARK)
    assert len(gaps) > 30 and max(gaps) < 1 and len(steps(outputs(case, layers), EYE)) > 30


def test_a_piece_of_a_drawing_whose_flow_follows_something_else_stays_on_it(device):
    case = shot(device, [Drawn(lambda k: (250.0 - 30 * k, 90.0), lambda k, x, y: (lambda c, m: (m[0] + (1 - m[1]) * c[0], torch.maximum(c[1], m[1])))(
        bear(device)(k, x, y), cel(device, [box(x + 4, y + 4, x + 16, y + 16)], fill=MARK, ink=0)))])
    patch = lambda n: (lambda x: (slice(94, 106), slice(int(x) + 4, int(x) + 16)))(250.0 - 30 * (n // 3))

    def flow(n):
        out = case.flow(n)
        if n % 3 == 2:
            out[0][(slice(None), *patch(n))], out[1][(slice(None), *patch(n + 1))] = 4.0, -4.0
            out[0][1][patch(n)], out[1][1][patch(n + 1)] = 0.0, 0.0
        return out
    layers = slides.glide(case.frames, case.tracks, case.split, flow)
    gaps = together(case, layers, EYE, MARK)
    assert len(gaps) > 30 and max(gaps) < 1


def test_a_drawing_whose_halves_a_redraw_moves_a_little_differently_glides_as_one(device):
    case = shot(device, [Drawn(lambda k: (250.0 - 30 * k, 90.0), lambda k, x, y: (lambda c, m: (m[0] + (1 - m[1]) * c[0], torch.maximum(c[1], m[1])))(
        bear(device)(k, x, y), cel(device, [box(x + 10, y - 3, x + 16, y + 3)], fill=MARK, ink=0)))])

    def flow(n):
        out = case.flow(n)
        if n % 3 == 2:
            x = 250 - 30 * (n // 3)
            out[0, 0, :, x:][out[0, 0, :, x:] == -30.0] = -38.0
        return out
    gaps = together(case, slides.glide(case.frames, case.tracks, case.split, flow), EYE, MARK)
    assert len(gaps) > 30 and max(gaps) < 1


def test_no_seam_opens_between_two_parts_of_a_drawing_that_glide_together(device):
    case = shot(device, [Drawn(lambda k: (250.0 - 28 * k, 90.0), bear(device))])

    def flow(n):
        out = case.flow(n)
        if n % 3 == 2:
            right = torch.arange(SIZE[1], device=device)[None]
            out[0, 0][(out[0, 0] == -28.0) & (right >= 250 - 28 * (n // 3))] = -36.0
            out[1, 0][(out[1, 0] == 28.0) & (right >= 250 - 28 * (n // 3 + 1))] = 36.0
        return out
    layers = slides.glide(case.frames, case.tracks, case.split, flow)
    for t, image in zip(render.times(15), outputs(case, layers)):
        frame = to_float(case.frames[render.nearest(t, 15)])
        (x0, y0), (x1, y1) = spot(frame, EYE), spot(image, EYE)
        inside = torch.roll(red(frame) & ~dilate(~red(frame), 5), (round(y1 - y0), round(x1 - x0)), (0, 1))
        assert red(image)[inside].all()


def test_a_drawing_whose_flow_is_mostly_not_trusted_glides_whole(device):
    case = shot(device, [Drawn(lambda k: (250.0 - 30 * k, 90.0), bear(device))])

    def flow(n):
        out = case.flow(n)
        if n % 3 == 2:
            keep = out[1, 0, 75:95, 230 - 30 * (n // 3) - 10:230 - 30 * (n // 3) + 10].clone()
            out[1, 1] += 50.0
            out[1, 0, 75:95, 230 - 30 * (n // 3) - 10:230 - 30 * (n // 3) + 10] = keep
            out[1, 1, 75:95, 230 - 30 * (n // 3) - 10:230 - 30 * (n // 3) + 10] = 0.0
        return out
    layers = slides.glide(case.frames, case.tracks, case.split, flow)
    red = lambda image: ((image - torch.tensor(FILL, device=device)[:, None, None]).abs() < 0.06).all(0)
    for t, image in zip(render.times(15), outputs(case, layers)):
        frame = to_float(case.frames[render.nearest(t, 15)])
        (x0, y0), (x1, y1) = spot(frame, EYE), spot(image, EYE)
        moved = torch.roll(red(frame), (round(y1 - y0), round(x1 - x0)), (0, 1))
        assert float(red(image)[moved].float().mean()) > 0.9
    assert all(-6 < dx < -0.5 and abs(dy) < 1 for dx, dy in steps(outputs(case, layers), EYE))


def test_where_two_gliding_drawings_overlap_the_one_the_frames_show_in_front_stays_in_front(device):
    back = Drawn(lambda k: (60.0 + 36 * k, 84.0), bear(device, colour=(0.95, 0.85, 0.2), eye=MARK))
    front = Drawn(lambda k: (260.0 - 36 * k, 76.0), bear(device))
    case = shot(device, [back, front], count=18)
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    red = lambda image: int(((image - torch.tensor(FILL, device=device)[:, None, None]).abs() < 0.06).all(0).sum())
    images = outputs(case, layers)
    assert all(red(image) >= red(to_float(case.frames[render.nearest(t, 18)])) - 30 for t, image in zip(render.times(18), images))
    assert len(steps(images, EYE)) > 30 and len(steps(images, MARK)) > 15


def edge(device, places, speed, first=0):
    """A red disc of radius 55 redrawn on threes at x = `places(k)` from drawing `first` on, cut by the frame's right
    edge, over a backdrop sliding `speed` px a frame: its row, and where it begins on the left in each output that
    shows it, glided and today. No output from a frame whose drawing the edge cuts shows it further in than that
    frame does, and at each redraw both drawings begin at one place."""
    plain = lambda k, x, y: cel(device, [disc(x, y, 55)], fill=FILL)
    case = shot(device, [Drawn(lambda k: (places(k), 80.0) if k >= first else None, plain)], speed=speed)
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    [row] = layers.drawings
    left = lambda image: (lambda c: int(c.min()) if len(c) else None)(
        ((image - torch.tensor(FILL, device=device)[:, None, None]).abs() < 0.06).all(0).any(0).nonzero())
    for b in range(3 * first + 2, 12, 3):
        before, after = layers.at(b + 0.499), layers.at(b + 0.501)
        assert abs(left(before) - left(after)) <= 1 < abs(left(to_float(case.frames[b])) - left(to_float(case.frames[b + 1])))
    glided = [left(o) for o in outputs(case, layers)]
    sources = [left(to_float(case.frames[render.nearest(t, 15)])) for t in render.times(15)]
    cut = [bool((case.split(render.nearest(t, 15))[1].transmission[0, :, -1] < 1).any()) for t in render.times(15)]
    assert any(cut) and all(x >= x0 - 1 for x, x0, c in zip(glided, sources, cut) if c)
    return row, [x for x in glided if x is not None], [x for x in sources if x is not None]


def test_a_drawing_that_comes_in_over_an_edge_is_never_shown_further_in_than_drawn(device):
    row, glided, today = edge(device, lambda k: 320.0 - 16 * k, 6.0)
    assert row['glides'] and all(b <= a for a, b in zip(glided, glided[1:]))
    assert max(a - b for a, b in zip(glided, glided[1:])) <= 4 < 15 < max(a - b for a, b in zip(today, today[1:]))


def test_a_drawing_that_goes_out_over_an_edge_glides_out(device):
    row, glided, today = edge(device, lambda k: 256.0 + 16 * k, -6.0, first=1)
    assert row['glides'] and row['frames'] == [3, 14] and all(b >= a for a, b in zip(glided, glided[1:]))
    assert max(b - a for a, b in zip(glided, glided[1:])) <= 4 < 15 < max(b - a for a, b in zip(today, today[1:]))


def test_a_drawing_the_frame_cuts_at_both_ends_of_an_axis_does_not_move_along_it(device):
    wide = lambda k, x, y: cel(device, [box(-20.0, y, SIZE[1] + 20.0, y + 30), disc(x, y, 25)], fill=FILL)
    case = shot(device, [Drawn(lambda k: (100.0 + 14 * k, 60.0), wide)])
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    assert layers.drawings[0]['glides'] is False and abs(layers.drawings[0]['path'][0][1] - 14) < 1


def red(image):
    return ((image - torch.tensor(FILL, device=image.device)[:, None, None]).abs() < 0.06).all(0)


def square(device, speed, count, step):
    walk = lambda k: (240.0 - step * k, 87.0)
    return shot(device, [Drawn(walk, lambda k, x, y: cel(device, [box(x - 40, y - 40, x + 40, y + 40)], fill=FILL))],
                speed=speed, count=count)


def test_the_backdrop_a_gliding_drawing_uncovers_is_the_backdrop_other_frames_show(device):
    case, t, n = square(device, 4.5, 18, 30), 5.2, 5
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    image, today = layers.at(t), render.at(case.frames, case.tracks, n, t, case.split)
    red = lambda x: ((x - torch.tensor(FILL, device=device)[:, None, None]).abs() < 0.06).all(0)
    bare = red(today) & ~dilate(red(image), 3)
    truth = 0.7 * backdrop(device, t, speed=(4.5, 0.0))
    assert bare.sum() > 400 and float((image - truth)[:, bare].abs().max()) < 3 / 255


def test_backdrop_that_frames_show_only_under_a_glow_is_drawn_in_from_around(device):
    case, t, n = square(device, 4.5, 18, 30), 5.2, 5
    y, x = pixels(device)

    def split(m, without=frozenset()):
        back, front = case.split(m)
        haze = 0.6 * ((x - 4.5 * m - 180).abs() < 60).float() * (m != n)
        grey = torch.where(front.transmission < 1, 0.5, back.colour)
        return [back._replace(colour=grey), front._replace(colour=front.colour + front.transmission * (
            haze * torch.tensor(SUN, device=device)[:, None, None] + (1 - haze) * (back.colour - grey)), transmission=front.transmission * (1 - haze))]
    frames = to_u16(torch.stack([split(m)[1].colour + split(m)[1].transmission * split(m)[0].colour for m in range(18)]))
    layers = slides.glide(frames, case.tracks, split, case.flow)
    image = layers.at(t)
    bare = red(render.at(case.frames, case.tracks, n, t, case.split)) & ~dilate(red(image), 3)
    truth = 0.7 * backdrop(device, t, speed=(4.5, 0.0))
    assert bare.sum() > 400 and float((image - truth)[:, bare].abs().mean()) < 0.09


def test_what_no_frame_shows_is_declared(device):
    case = square(device, 4.0, 6, 14)
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    x = torch.arange(SIZE[1], device=device)[None].expand(*SIZE)
    covered = lambda m, u: (u >= 240 - 14 * (m // 3) - 40 - 4 * m - slides.MARGIN) & (u <= 240 - 14 * (m // 3) + 40 - 4 * m + slides.MARGIN)
    total = 0
    for t in render.times(6):
        layers.at(t)
        unseen = torch.stack([covered(m, x - 4.0 * t) for m in range(6)]).all(0)
        free = layers.free(t)
        total += layers.vouched[-1][2]
        assert 0 < layers.vouched[-1][2] <= int((dilate(unseen, 12) & free).sum())
    assert total > 300


def written(case, layers):
    out = {}
    evaluate.made_up(case.frames, case.tracks, layers.at, out=lambda t, image: out.__setitem__(t, image), free=layers.free)
    return out


def test_the_last_guard_leaves_a_gliding_drawing_where_its_path_puts_it(device):
    case = crossing(device)
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    red = lambda image: ((image - torch.tensor(FILL, device=device)[:, None, None]).abs() < 0.06).all(0)
    for t, image in written(case, layers).items():
        drawn = layers.at(t)
        inside = red(drawn) & ~dilate(~red(drawn), 1)
        assert torch.equal(image[:, inside], drawn[:, inside])
    assert sum(v for _, v, _ in layers.vouched) > 0


def test_see_through_specks_inside_a_gliding_drawing_glide_with_it(device):
    case = shot(device, [Drawn(lambda k: (230.0 - 14 * k, 90.0 - 3 * k), bear(device))], porous=5)
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    red = lambda image: ((image - torch.tensor(FILL, device=device)[:, None, None]).abs() < 0.06).all(0)
    for t in render.times(15):
        n = render.nearest(t, 15)
        here = red(to_float(case.frames[n]))
        specks = here & (case.split(n)[1].transmission[0] == 1)
        image = layers.at(t)
        (x0, y0), (x1, y1) = spot(to_float(case.frames[n]), EYE), spot(image, EYE)
        moved = torch.roll(specks, (round(y1 - y0), round(x1 - x0)), (0, 1))
        assert specks.sum() > 60 and float(red(image)[moved].float().mean()) > 0.9


def test_the_lighting_stays_where_it_is_and_lights_what_the_drawing_uncovers(device):
    case = shot(device, [Drawn(lambda k: (230.0 - 14 * k, 90.0 - 3 * k), bear(device))], light=0.06)
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    t, n = 2.6, 3
    image = layers.at(t)
    near = lambda x: ((x - torch.tensor(FILL, device=device)[:, None, None]).abs() < 0.06).all(0)
    bare = near(to_float(case.frames[n])) & ~dilate(near(image), 4)
    assert bare.sum() > 50
    assert float((image - 0.7 * backdrop(device, t, speed=(4.0, 0.0)) - 0.06)[:, bare].abs().mean()) < 1.5 / 255


def test_the_core_of_a_glow_holds(device):
    case = shot(device, [Drawn(lambda k: (230.0 - 14 * k, 90.0 - 3 * k), bear(device))], glow=0.95)
    layers = slides.glide(case.frames, case.tracks, case.split, case.flow)
    assert [r['glides'] for r in layers.drawings] == [False]


WEIGHTS = Path(torch.hub.get_dir()) / 'checkpoints' / 'raft_large_C_T_SKHT_V2-ff5fadd5.pth'


@pytest.mark.skipif(not WEIGHTS.exists(), reason='RAFT weights not cached')
def test_with_the_flow_model_a_drawing_that_travels_glides(device):
    case = shot(device, [Drawn(lambda k: (250.0 - 30 * k, 80.0), bear(device, r=36))], speed=3.0)
    layers = slides.glide(case.frames, case.tracks, case.split)
    [row] = [r for r in layers.drawings if r['glides']]
    assert all(abs(dx + 30) < 4 and abs(dy) < 4 for _, dx, dy in row['path'])
    moves = steps(outputs(case, layers), EYE)
    assert len(moves) > 25 and all(-8 < dx < -0.5 for dx, _ in moves)
