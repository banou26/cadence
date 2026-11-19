import math
from typing import NamedTuple

import torch

from cadence import geometry as g
from cadence import render, slides
from cadence.io import to_float, to_u16
from cadence.layers import dilate
from cadence.model import Layer, Track
from test_layers import SIZE, backdrop, cel, disc

COUNT = 15
STEP = (-14.0, -3.0)
FILL = (0.95, 0.15, 0.1)
HAND = (0.1, 0.8, 0.2)
SPECK = (0.2, 0.9, 0.9)


class Case(NamedTuple):
    frames: torch.Tensor
    tracks: list
    split: object


def shot(device, places, speed=6.0, shape=None, count=COUNT, light=0.0, speck=None):
    """A backdrop sliding `speed` px a frame to the right (darkened, so the red body stands out) under a held
    drawing redrawn on threes: drawing k, a red disc with a green hand whose angle changes with k, stands at
    `places(k)`. `shape(k, x, y)`, when given, draws drawing k instead. `light` is added to the whole frame and
    held by the front, as the layers carry a flash. `speck` (x, y, last frame): a 3 px cyan speck of the front
    there, under the drawing, up to that frame. Its exact layers are the split."""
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
        fronts.append((colour + (1 - cover) * light, 1 - cover.expand(3, -1, -1)))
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
    assert [n for n, *_ in row['path']] == [2, 5, 8, 11]
    assert all(abs(dx - STEP[0]) < 1 and abs(dy - STEP[1]) < 1 for _, dx, dy, _ in row['path'])
    for b in (2, 5, 8, 11):
        before = body(render.at(case.frames, tracks, b, b + 0.499, layers))
        after = body(render.at(case.frames, tracks, b + 1, b + 0.501, layers))
        assert math.dist(before, after) < 1
        assert math.dist(body(to_float(case.frames[b])), body(to_float(case.frames[b + 1]))) > 13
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


def test_a_drawing_the_frame_cuts_across_its_travel_glides_only_along_the_edge(device):
    plain = lambda k, x, y: cel(device, [disc(x, y, 40)], fill=FILL)
    case = shot(device, lambda k: (230.0 + STEP[0] * k, 130.0 + STEP[1] * k), shape=plain)
    layers, tracks = slides.glide(case.frames, case.tracks, case.split)
    [row] = layers.drawings
    assert row['glides'] and 'along x only' in row['why'] and len(row['path']) == 4
    glided, today = [body(o) for o in outputs(case, tracks, layers)], [body(o) for o in outputs(case, case.tracks, case.split)]
    assert max(a[0] - b[0] for a, b in zip(glided, glided[1:])) < 3 < 13 < max(a[0] - b[0] for a, b in zip(today, today[1:]))
    assert all(abs(a[1] - b[1]) < 0.05 for a, b in zip(glided, today))
    [row] = unchanged(shot(device, lambda k: (300.0 + STEP[0] * k, 130.0 + STEP[1] * k), shape=plain))
    assert row['why'] == "cut by the frame's edge across both axes of its travel"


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
