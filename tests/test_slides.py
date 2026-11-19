import math
from typing import NamedTuple

import torch

from cadence import geometry as g
from cadence import render, slides
from cadence.io import to_float, to_u16
from cadence.layers import dilate
from cadence.model import Layer, Track
from test_layers import SIZE, backdrop, box, cel, disc, pixels

COUNT = 15
STEP = (-14.0, -3.0)
FILL = (0.95, 0.15, 0.1)
HAND = (0.1, 0.8, 0.2)
SPECK = (0.2, 0.9, 0.9)
HALO = 150


class Case(NamedTuple):
    frames: torch.Tensor
    tracks: list
    split: object


def shot(device, places, speed=6.0, shape=None, count=COUNT, light=0.0, speck=None, glow=0.0):
    """A backdrop sliding `speed` px a frame to the right (darkened, so the red body stands out) under a held
    drawing redrawn on threes: drawing k, a red disc with a green hand whose angle changes with k, stands at
    `places(k)`. `shape(k, x, y)`, when given, draws drawing k instead. `light` is added to the whole frame and
    held by the front, as the layers carry a flash; `glow` adds a halo of that height around the drawing, which
    the front holds too. `speck` (x, y, last frame): a 3 px cyan speck of the front there, under the drawing, up to
    that frame. Its exact layers are the split."""
    backs, fronts = [], []
    for n in range(count):
        k = n // 3
        x, y = places(k)
        if shape is None:
            body, cover = cel(device, [disc(x, y, 40)], fill=FILL)
            hand, held = cel(device, [disc(x + 50 * math.cos(1.3 * k), y + 50 * math.sin(1.3 * k), 12)], fill=HAND, ink=0)
            colour, cover = body * (1 - held) + hand, torch.maximum(cover, held)
        else:
            colour, cover = shape(k, x, y)
        if speck is not None and n <= speck[2]:
            x0, y0 = speck[:2]
            dot, there = cel(device, [lambda u, v: torch.maximum((u - x0).abs() - 1.5, (v - y0).abs() - 1.5)], fill=SPECK, ink=0)
            colour, cover = colour + (1 - cover) * dot, cover + (1 - cover) * there
        backs.append(0.7 * backdrop(device, n, speed=(speed, 0.0)))
        u, v = pixels(device)
        halo = light + glow * torch.exp(-((u - x) ** 2 + (v - y) ** 2) / HALO ** 2).float()
        fronts.append((colour + (1 - cover) * halo, 1 - cover.expand(3, -1, -1)))
    frames = to_u16(torch.stack([c + t * b for b, (c, t) in zip(backs, fronts)]))
    eye = torch.eye(3, dtype=torch.float64, device=device)
    tracks = [Track(torch.stack([g.translation(speed * n, 0.0, device) for n in range(count)]), 'translation', SIZE, 0.6),
              Track(eye.repeat(count, 1, 1), 'identity', SIZE, 0.3)]

    def split(n, without=frozenset()):
        return [Layer(0, backs[n], torch.zeros_like(backs[n])), Layer(1, *fronts[n])]
    return Case(frames, tracks, split)


def travelling(k):
    return 230.0 + STEP[0] * k, 90.0 + STEP[1] * k


def body(image):
    """Where the red body stands in an image: the centroid of the pixels within 0.06 of its fill colour."""
    near = ((image - torch.tensor(FILL, device=image.device)[:, None, None]).abs() < 0.06).all(0)
    y, x = near.nonzero().double().mean(0).tolist()
    return x, y


def outputs(case, tracks, layers):
    count = len(case.frames)
    return [render.at(case.frames, tracks, render.nearest(t, count), t, layers) for t in render.times(count)]


def test_a_drawing_redrawn_on_threes_that_travels_glides_and_meets_its_next_drawing_at_the_redraw(device):
    case = shot(device, travelling)
    layers, tracks = slides.glide(case.frames, case.tracks, case.split)
    [row] = [d for d in layers.drawings if d['glides']]
    assert row['frames'] == [0, COUNT - 1] and len(tracks) == 3 and tracks[2].model == 'translation'
    assert row['axes'] == {'x': 'centred', 'y': 'centred'} and [n for n, *_ in row['path']] == [2, 5, 8, 11]
    assert all(abs(dx - STEP[0]) < 1 and abs(dy - STEP[1]) < 1 for _, dx, dy, *_ in row['path'])
    for b in (2, 5, 8, 11):
        before = body(render.at(case.frames, tracks, b, b + 0.499, layers))
        after = body(render.at(case.frames, tracks, b + 1, b + 0.501, layers))
        assert math.dist(before, after) < 1
        assert math.dist(body(to_float(case.frames[b])), body(to_float(case.frames[b + 1]))) > 13
    for n in (1, 4, 7, 10, 13):
        assert math.dist(body(render.at(case.frames, tracks, n, float(n), layers)), body(to_float(case.frames[n]))) < 0.5
    xs = [body(o)[0] for o in outputs(case, tracks, layers)]
    assert all(b - a < 0.3 for a, b in zip(xs, xs[1:])) and max(a - b for a, b in zip(xs, xs[1:])) < 3
    today = [body(o)[0] for o in outputs(case, case.tracks, case.split)]
    assert max(a - b for a, b in zip(today, today[1:])) > 13


def test_the_glided_layers_recompose_every_frame(device):
    case = shot(device, travelling)
    layers, _ = slides.glide(case.frames, case.tracks, case.split)
    for n in range(COUNT):
        image = None
        for layer in layers(n):
            image = layer.colour if image is None else layer.colour + layer.transmission * image
        assert (image - to_float(case.frames[n])).abs().max() < 1e-4


def unchanged(case):
    layers, tracks = slides.glide(case.frames, case.tracks, case.split)
    assert len(tracks) == 2 and not any(d['glides'] for d in layers.drawings)
    assert all(torch.equal(a, b) for a, b in zip(outputs(case, tracks, layers), outputs(case, case.tracks, case.split)))
    return layers.drawings


def test_a_drawing_redrawn_in_place_does_not_move(device):
    [row] = unchanged(shot(device, lambda k: (200.0, 80.0)))
    assert row['frames'] == [0, COUNT - 1] and row['path'] == [] and row['why'].startswith('travels 0.0 px')


def test_a_drawing_whose_travel_cannot_be_measured_holds_as_today(device):
    def shape(k, x, y):
        if k % 2:
            return cel(device, [lambda u, v: torch.maximum((u - x).abs() - 75, (v - y).abs() - 16)], fill=FILL)
        return cel(device, [disc(x, y, 40)], fill=FILL)
    assert all(d['frames'][1] - d['frames'][0] == 2 for d in unchanged(shot(device, travelling, shape=shape)))


def test_a_drawing_that_would_uncover_backdrop_no_frame_shows_holds(device):
    [row] = unchanged(shot(device, travelling, speed=0.0, count=6))
    assert row['why'].startswith('would uncover') and len(row['path']) == 1


def left(image):
    """Where the red body begins on the left: the first column with a pixel within 0.06 of its fill colour (None
    without one)."""
    near = ((image - torch.tensor(FILL, device=image.device)[:, None, None]).abs() < 0.06).all(0).any(0).nonzero()
    return int(near.min()) if len(near) else None


def cut(device, places, speed, first=0):
    """A red disc of radius 55 redrawn on threes at x = `places(k)` from drawing `first` on, which the frame's right
    edge cuts, over a backdrop sliding `speed` px a frame: its row, and where it begins (`left`) in each output that
    shows it, glided and today. No output shows it further in (left) than its frame does, and at each redraw both
    drawings begin at one place."""
    plain = lambda k, x, y: cel(device, [disc(x, y, 55 if k >= first else -1)], fill=FILL)
    case = shot(device, lambda k: (places(k), 80.0), speed=speed, shape=plain)
    layers, tracks = slides.glide(case.frames, case.tracks, case.split)
    [row] = layers.drawings
    for b in range(3 * first + 2, 12, 3):
        before, after = render.at(case.frames, tracks, b, b + 0.499, layers), render.at(case.frames, tracks, b + 1, b + 0.501, layers)
        assert abs(left(before) - left(after)) <= 1 < abs(left(to_float(case.frames[b])) - left(to_float(case.frames[b + 1])))
    glided = [left(o) for o in outputs(case, tracks, layers)]
    sources = [left(to_float(case.frames[render.nearest(t, COUNT)])) for t in render.times(COUNT)]
    assert all(x0 is None or x >= x0 - 1 for x, x0 in zip(glided, sources))
    return row, [x for x in glided if x is not None], [x for x in (left(o) for o in outputs(case, case.tracks, case.split)) if x is not None]


def test_a_drawing_that_comes_in_over_an_edge_glides_in_from_where_the_last_one_stood(device):
    row, glided, today = cut(device, lambda k: 320.0 - 16 * k, 6.0)
    assert row['glides'] and row['axes'] == {'x': 'in, right edge', 'y': 'centred'}
    assert glided[:7] == today[:7] and all(b <= a for a, b in zip(glided, glided[1:]))
    assert max(a - b for a, b in zip(glided, glided[1:])) <= 3 < 15 < max(a - b for a, b in zip(today, today[1:]))


def test_a_drawing_that_goes_out_over_an_edge_glides_out_to_where_the_next_one_stands(device):
    row, glided, today = cut(device, lambda k: 256.0 + 16 * k, -6.0, first=1)
    assert row['glides'] and row['axes'] == {'x': 'out, right edge', 'y': 'centred'} and row['frames'] == [3, COUNT - 1]
    assert abs(glided[0] - today[0]) <= 2 and glided[-9:] == today[-9:] and all(b >= a for a, b in zip(glided, glided[1:]))
    assert max(b - a for a, b in zip(glided, glided[1:])) <= 3 < 15 < max(b - a for a, b in zip(today, today[1:]))


def test_a_drawing_the_frame_cuts_at_both_ends_of_an_axis_does_not_move_along_it(device):
    wide = lambda k, x, y: cel(device, [box(-20.0, y, SIZE[1] + 20.0, y + 30), disc(x, y, 25)], fill=FILL)
    [row] = unchanged(shot(device, lambda k: (100.0 + 14 * k, 60.0), shape=wide))
    assert row['axes']['x'].startswith('held') and abs(row['path'][0][1] - 14) < 1


def test_a_thing_part_of_which_holds_while_the_rest_travels_holds(device):
    def shape(k, x, y):
        moving, cover = cel(device, [disc(x, y, 40)], fill=FILL)
        held, there = cel(device, [disc(150.0, 80.0, 45)], fill=HAND)
        return held + (1 - there) * moving, torch.maximum(cover, there)
    [row] = unchanged(shot(device, lambda k: (230.0 - 14 * k, 80.0), shape=shape))
    assert 'part of it holds still' in row['why'] and len(row['path']) == 4
    assert all(h > slides.HELD * m for *_, m, h in row['path'])


def test_a_fragment_a_pixel_from_its_drawing_is_part_of_it(device):
    alpha = cel(device, [disc(160, 80, 40)])[1]
    alpha[78:83, 202:206] = 1
    [piece] = slides.pieces(alpha)
    assert float(piece.alpha.sum()) > float(alpha[:, :202].sum()) + 19


def test_the_lighting_stays_where_it_is_and_lights_what_the_drawing_uncovers(device):
    case = shot(device, travelling, light=0.06)
    layers, tracks = slides.glide(case.frames, case.tracks, case.split)
    t, n = 2.6, 3
    image = render.at(case.frames, tracks, n, t, layers)
    behind = render.at(case.frames, tracks, n, t, lambda m: layers(m)[:1])
    near = lambda x: ((x - torch.tensor(FILL, device=device)[:, None, None]).abs() < 0.06).all(0)
    bare = near(to_float(case.frames[n])) & ~dilate(near(image), 4)
    assert bare.sum() > 50 and float((image - behind - 0.06)[:, bare].abs().mean()) < 1 / 255


def test_a_drawing_that_lights_what_lies_around_it_holds(device):
    [row] = unchanged(shot(device, travelling, glow=0.3))
    assert row['why'].startswith('lights what lies around it') and len(row['path']) == 4


def test_a_gliding_drawing_covers_the_specks_of_the_front_it_passes(device):
    case = shot(device, travelling, speck=(170.0, 87.0, 5))
    layers, tracks = slides.glide(case.frames, case.tracks, case.split)
    cyan = lambda image: ((image[:, 86:89, 169:172] - torch.tensor(SPECK, device=device)[:, None, None]).abs() < 0.1).all(0).sum()
    assert len(tracks) == 3 and cyan(to_float(case.frames[5])) == 9 and cyan(render.at(case.frames, tracks, 5, 5.49, layers)) == 0


def test_a_drawing_that_would_pass_over_another_drawing_holds(device):
    def shape(k, x, y):
        moving, cover = cel(device, [disc(x, y, 40)], fill=FILL)
        held, there = cel(device, [disc(139.0, 80.0, 37)], fill=HAND)
        return moving + (1 - cover) * held, torch.maximum(cover, there)
    rows = unchanged(shot(device, lambda k: (250.0 - 30 * k, 80.0), shape=shape, count=6))
    assert [r['why'].split(' ')[:3] for r in rows if r['path']] == [['would', 'lay', 'over']]
