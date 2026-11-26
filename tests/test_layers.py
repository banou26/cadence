import math
import time
import weakref
from typing import NamedTuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import ndimage

from cadence import geometry as g
from cadence import layers, render, synth
from cadence import tracks as tracks_
from cadence.io import to_float
from cadence.model import Track

SIZE = (160, 320)
COUNT = 10
SPEED = (-9.3, 0.35)
SS = 4
INK = (0.10, 0.08, 0.12)
FILL = (0.85, 0.55, 0.45)
CODE = 1 / 255


class Scene(NamedTuple):
    frames: torch.Tensor
    alpha: torch.Tensor
    backdrop: torch.Tensor
    tracks: list
    thr: float


def pixels(device, ss=1):
    h, w = SIZE
    off = (torch.arange(ss, device=device, dtype=torch.float64) + 0.5) / ss - 0.5
    y = (torch.arange(h, device=device, dtype=torch.float64)[:, None] + off).reshape(-1)
    x = (torch.arange(w, device=device, dtype=torch.float64)[:, None] + off).reshape(-1)
    return torch.meshgrid(y, x, indexing='ij')


def texture(u, v, flat_from=None, seed=3):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for c in range(3):
        value = torch.full_like(u, 0.5)
        for _ in range(8):
            f = 0.04 + 0.2 * float(torch.rand(1, generator=gen))
            a = 2 * math.pi * float(torch.rand(1, generator=gen))
            p = 2 * math.pi * float(torch.rand(1, generator=gen))
            value = value + 0.045 * torch.cos(2 * math.pi * f * (u * math.cos(a) + v * math.sin(a)) + p)
        out.append(value)
    tex = torch.stack(out)
    if flat_from is not None:
        k = ((u - flat_from) / 6).clamp(0, 1)
        tex = tex * (1 - k) + torch.tensor([0.35, 0.5, 0.62], device=u.device, dtype=u.dtype)[:, None, None] * k
    return tex


def backdrop(device, n, flat_from=None, speed=SPEED):
    y, x = pixels(device)
    return texture(x - speed[0] * n, y - speed[1] * n, flat_from).float()


def disc(cx, cy, r):
    return lambda x, y: torch.hypot(x - cx, y - cy) - r


def box(x0, y0, x1, y1):
    return lambda x, y: torch.maximum(torch.maximum(x0 - x, x - x1), torch.maximum(y0 - y, y - y1))


def ring(cx, cy, r, hole):
    return lambda x, y: torch.maximum(torch.hypot(x - cx, y - cy) - r, hole - torch.hypot(x - cx, y - cy))


def line(x0, y0, x1, y1, width):
    def sd(x, y):
        dx, dy = x1 - x0, y1 - y0
        t = (((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy)).clamp(0, 1)
        return torch.hypot(x - x0 - t * dx, y - y0 - t * dy) - width / 2
    return sd


def cel(device, shapes, dx=0.0, dy=0.0, fill=FILL, ink=2.0):
    """Premultiplied colour (3, H, W) and coverage (H, W) of shapes filled and outlined with `ink` px of ink."""
    y, x = pixels(device, SS)
    sd = torch.stack([s(x - dx, y - dy) for s in shapes]).amin(0)
    inside = sd < 0
    inked = inside & (sd > -ink) if ink else torch.zeros_like(inside)
    colour = torch.where(inked, torch.tensor(INK, device=device, dtype=torch.float64)[:, None, None],
                         torch.tensor(fill, device=device, dtype=torch.float64)[:, None, None]) * inside
    pool = lambda t: F.avg_pool2d(t[None].float(), SS)[0]
    return pool(colour), pool(inside[None].double())[0]


def scene(device, shapes=(), moves=lambda n: (0.0, 0.0), flat_from=None, fill=FILL, ink=2.0, light=lambda n: 1.0,
          glow=None, grain=1.0, count=COUNT, seed=0, world=None, slide=lambda n: n) -> Scene:
    """A backdrop sliding by SPEED px a frame under one cel held still on screen, moved by `moves(n)` per frame.
    `world(n)`, when given, is a cel of the backdrop's own (its premultiplied colour and coverage at frame n), drawn
    on the backdrop before the held cel. `slide(n)` is how many frames of SPEED the backdrop has slid at frame n."""
    gen = torch.Generator().manual_seed(seed)
    frames, alphas, backs = [], [], []
    for n in range(count):
        b = backdrop(device, slide(n), flat_from)
        if world is not None:
            pw, aw = world(n)
            b = pw + (1 - aw) * b
        p, a = cel(device, shapes, *moves(n), fill, ink) if shapes else (torch.zeros_like(b), torch.zeros_like(b[0]))
        image = p + (1 - a) * b
        if glow is not None:
            image = image + glow * (1 - image)
        image = image * light(n) + grain * CODE * torch.randn(image.shape, generator=gen).to(device)
        frames.append((image.clamp(0, 1) * 65535).round().to(torch.uint16))
        alphas.append(a)
        backs.append(b)
    eye = torch.eye(3, dtype=torch.float64, device=device)
    matrices = torch.stack([g.translation(SPEED[0] * slide(n), SPEED[1] * slide(n), device) for n in range(count)])
    tracks = [Track(matrices, 'translation', SIZE, 0.6), Track(eye.repeat(count, 1, 1), 'identity', SIZE, 0.3)]
    frames = torch.stack(frames)
    return Scene(frames, torch.stack(alphas), torch.stack(backs), tracks, layers.noise(frames, tracks[0]))


def run(s: Scene, n_frames=None) -> list:
    """Every frame's (back, front) layers."""
    lay = layers.split(s.frames, s.tracks)
    assert lay is not None
    return [lay(n) for n in range(len(s.frames))]


def fronts(out: list) -> list:
    return [front.transmission.amax(0) < 0.5 for _, front in out]


def distance(mask: torch.Tensor) -> torch.Tensor:
    """Distance in pixels from each pixel to the other side of `mask`'s edge."""
    m = mask.cpu().numpy()
    d = torch.from_numpy(ndimage.distance_transform_edt(m) + ndimage.distance_transform_edt(~m))
    return d.to(mask.device)


def errors(s: Scene, est: torch.Tensor, n: int) -> dict:
    """Missed and extra front pixels against the true mask, more than 2 px from its edge and within 2 px."""
    true = s.alpha[n] >= 0.5
    away = distance(true) > 2
    return {'missed away': int((true & ~est & away).sum()), 'extra away': int((~true & est & away).sum()),
            'missed edge': int((true & ~est & ~away).sum()), 'extra edge': int((~true & est & ~away).sum()),
            'area': int(true.sum())}


def flips(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a ^ b).sum())


@pytest.fixture(scope='module')
def held(device):
    s = scene(device, [disc(160, 80, 40)], count=16)
    return s, run(s)


MIDDLE = range(2, 14)


def test_noise_threshold_is_measured_between_3_and_8_codes_on_grain_of_one_code(device, held):
    s, _ = held
    assert 3.5 * CODE < s.thr < 7.5 * CODE
    clear = ~F.max_pool2d((s.alpha.amax(0) > 0)[None, None].float(), 7, 1, 3)[0, 0].bool()
    residuals = []
    for n in range(0, 15, 3):
        step = s.tracks[0].matrices[n + 1] @ torch.linalg.inv(s.tracks[0].matrices[n])
        r, inside = g.interval_residual(to_float(s.frames[n]), to_float(s.frames[n + 1]), step)
        residuals.append(r[inside & clear])
    q = float(torch.cat(residuals).quantile(0.995))
    assert 0.6 * q < s.thr < 1.6 * q
    assert layers.noise(scene(device, grain=0.2, count=6).frames, s.tracks[0]) == pytest.approx(3 * CODE)


def test_flat_backdrop_is_undecided_and_textured_backdrop_follows(device):
    s = scene(device, flat_from=170.0, count=8)
    y, x = pixels(device)
    for n in (3, 4):
        ev = layers.evidence(s.frames, s.tracks[0], n, s.thr)
        u = x - SPEED[0] * n
        flat = (u > 170 + 6 - SPEED[0] + 3) & (x < SIZE[1] - 12)
        textured = (u < 170 + SPEED[0] - 6) & (x > 12) & (x < SIZE[1] - 12)
        assert int(flat.sum()) > 5000 and int(textured.sum()) > 5000
        assert float(ev.either[flat].float().mean()) > 0.97
        assert float(ev.front[flat].float().mean()) < 0.002
        assert float(ev.once[textured].float().mean()) > 0.8
        assert float(ev.front[textured].float().mean()) < 0.002


def test_sliding_texture_is_proven_back_to_both_neighbours(device):
    s = scene(device, count=8)
    y, x = pixels(device)
    inner = (x > 12) & (x < SIZE[1] - 12)
    for n in (3, 4):
        ev = layers.evidence(s.frames, s.tracks[0], n, s.thr)
        assert float(ev.back[inner].float().mean()) > 0.9


def test_a_shot_with_nothing_in_front_has_no_front(device):
    s = scene(device, flat_from=170.0, count=8)
    lay = layers.split(s.frames, s.tracks)
    for back, front in [] if lay is None else [lay(n) for n in range(len(s.frames))]:
        assert back.track == 0
        assert int((front.transmission.amax(0) < 0.5).sum()) == 0


def test_front_mask_matches_a_held_cel(held):
    s, out = held
    est = fronts(out)
    for n in MIDDLE:
        e = errors(s, est[n], n)
        assert e['missed away'] <= 5 and e['extra away'] <= 40, (n, e)
        assert e['missed edge'] <= 20 and e['extra edge'] <= 50, (n, e)


def edge_error(s: Scene, out: list, n: int) -> tuple[float, float]:
    """Mean transmission error over the antialiased edge of frame `n`, and the same for a hard 0 / 1 label."""
    a = s.alpha[n]
    edge = (a > 0.1) & (a < 0.9)
    assert int(edge.sum()) > 200
    t = out[n][1].transmission.mean(0)
    return float((t - (1 - a))[edge].abs().mean()), float(((a < 0.5).float() - (1 - a))[edge].abs().mean())


def test_transmission_follows_coverage_at_an_antialiased_edge(held):
    s, out = held
    for n in (4, 8, 12):
        err, control = edge_error(s, out, n)
        assert err < 0.02 and err < 0.1 * control, (n, err, control)


def test_layers_recompose_every_frame_exactly(held):
    s, out = held
    for n, (back, front) in enumerate(out):
        assert back.track == 0 and front.track == 1
        assert torch.equal(back.transmission, torch.zeros_like(back.transmission))
        assert float(front.transmission.amin()) >= 0 and float(front.transmission.amax()) <= 1
        image = front.colour + front.transmission * back.colour
        assert float((image - to_float(s.frames[n])).abs().max()) < 1e-6, n


def test_back_layer_away_from_the_front_is_the_source_pixel(held):
    s, out = held
    far = (distance(s.alpha[0] > 0) > 12) & (s.alpha[0] == 0)
    for n in (4, 9):
        light = out[n][1].colour
        detail = light - F.avg_pool2d(light[None], 9, 1, 4, count_include_pad=False)[0]
        assert float(detail[:, far].std()) < 0.2 * CODE, n


def test_labels_hold_steady_over_a_hold(held):
    s, out = held
    est = fronts(out)
    away = distance(s.alpha[0] >= 0.5) > 2
    for n in range(3, 13):
        changed = est[n - 1] ^ est[n]
        assert int((changed & away).sum()) <= 25 and int(changed.sum()) <= 100, n


@pytest.mark.xfail(strict=True, reason='a flat backdrop region that slides up to a cel is undecided, and once the '
                   'cel\'s outline is most of the decided pixels around it the region is labelled front (and the hold '
                   'average carries that back in time), so the texture beside it slides under a still edge')
def test_flat_backdrop_that_slides_up_to_a_cel_stays_back(device):
    s = scene(device, [disc(160, 80, 40)], flat_from=280.0, count=16)
    est = fronts(run(s))
    for n in range(3, 15):
        assert errors(s, est[n], n)['extra away'] <= 100, n


def test_light_let_through_inside_a_front_holds_no_backdrop_in_other_frames(device):
    """The flat stretch above, labelled front once it reaches the cel, lets light through in scattered pixels inside:
    those are no pockets, or their hold is carried along the links of flat paint onto the backdrop of the frames before
    it arrives (a70: a speckled pillar edge). Measured: 115 to 227 px held over 6 px from the cel in frames 0 to 7."""
    s = scene(device, [disc(160, 80, 40)], flat_from=280.0, count=16)
    for n, (_, front) in enumerate(run(s)[:8]):
        away = (distance(s.alpha[n] > 0) > 6) & (s.alpha[n] == 0)
        assert int(((front.transmission.amax(0) == 0) & away).sum()) <= 10, n


def test_a_held_edge_does_not_crawl(held):
    s, out = held
    est = fronts(out)
    for n in range(3, 13):
        assert flips(est[n - 1], est[n]) <= 25, n


def test_a_held_edge_has_one_label_and_transmission_over_its_hold(held):
    s, out = held
    band = layers.dilate((s.alpha[0] > 0) & (s.alpha[0] < 1), 3)
    first = out[0][1].transmission[:, band]
    sure = (first - 0.5).abs() >= 0.002
    for n in range(1, len(out)):
        t = out[n][1].transmission[:, band]
        assert torch.equal((t < 0.5)[sure], (first < 0.5)[sure]) and float((t - first).abs().max()) < 0.002, n


def shaking(device):
    return scene(device, [disc(160, 80, 40)], moves=lambda n: (0.45 * (-1) ** n, 0.3 * (n % 3 - 1)), count=12)


def test_a_held_cel_that_shakes_by_a_fraction_of_a_pixel_is_found_whole(device):
    s = shaking(device)
    est = fronts(run(s))
    for n in range(2, 10):
        e = errors(s, est[n], n)
        assert e['missed away'] <= 5 and e['extra away'] <= 40 and e['missed edge'] <= 70, (n, e)
        assert flips(est[n - 1], est[n]) <= 40, n


@pytest.mark.xfail(strict=True, reason='a cel that shakes by a fraction of a pixel gets one transmission per hold, '
                   'averaged over its shaken positions, so its antialiased edge is off by about 0.3 in every frame')
def test_a_shaking_cel_has_its_own_antialiased_edge_in_every_frame(device):
    s = shaking(device)
    out = run(s)
    for n in range(2, 10):
        a = s.alpha[n]
        edge = (a > 0.1) & (a < 0.9)
        err = float((out[n][1].transmission.mean(0) - (1 - a))[edge].abs().mean())
        assert err < 0.15, (n, err)


def test_back_layer_under_the_front_is_the_backdrop_from_a_neighbour_or_the_frames_that_surely_show_it(device, held):
    s, _ = held
    lay = layers.split(s.frames, s.tracks)
    n = 7
    inner = (s.alpha[n] >= 0.5) & (distance(s.alpha[n] >= 0.5) > 4)
    cover = F.max_pool2d((s.alpha[n] > 0)[None, None].float(), 9, 1, 4)[0, 0].bool()
    shown = torch.zeros_like(inner)
    for k in (-2, -1, 1, 2):
        shown |= ~cover.roll(-round(SPEED[0] * k), 1)
    shown &= inner
    truth = s.backdrop[n]
    assert int(shown.sum()) > 800 and int((inner & ~shown).sum()) > 2000
    near = lay(n)[0].colour
    err = (near - truth).abs().amax(0)
    assert float(err[shown].mean()) < 2 * CODE and float(err[shown].quantile(0.99)) < 5 * CODE
    far = lay(n, frozenset({n - 2, n - 1, n + 1, n + 2}))[0].colour
    err = (far - truth).abs().amax(0)
    assert float(err[inner].mean()) < 1.5 * CODE and float(err[inner].quantile(0.99)) < 4 * CODE
    assert float((far - near)[:, shown].std()) > 0.5 * CODE


def test_lighting_takes_a_flash_without_flipping_labels(device):
    s = scene(device, [disc(160, 80, 40)], light=lambda n: 1.1 if n == 8 else 1.0, count=12)
    out = run(s)
    est = fronts(out)
    e = errors(s, est[8], 8)
    assert e['missed away'] <= 5 and e['extra away'] <= 40 and e['extra edge'] <= 50, e
    assert flips(est[7], est[8]) + flips(est[8], est[9]) <= 2 * flips(est[6], est[7]) + 60
    far = (distance(s.alpha[8] > 0) > 6) & (s.alpha[8] == 0)
    flash = float((0.1 * s.backdrop[8]).amax(0)[far].mean())
    assert float(out[8][1].colour[:, far].mean()) > 0.7 * flash
    assert float((out[8][0].colour - s.backdrop[8]).abs().amax(0)[far].mean()) < 0.35 * flash


def test_slow_darkening_keeps_the_front_mask(device):
    s = scene(device, [disc(160, 80, 40)], light=lambda n: 1 - 0.02 * n, count=16)
    est = fronts(run(s))
    for n in MIDDLE:
        e = errors(s, est[n], n)
        assert e['missed away'] <= 5 and e['extra away'] <= 70, (n, e)
        assert e['missed edge'] <= 60 and e['extra edge'] <= 110, (n, e)


def test_a_cel_redrawn_on_threes_is_found_at_every_frame_and_steady_in_its_holds(device):
    s = scene(device, [disc(150, 80, 40)], moves=lambda n: (14.0 * (n // 3), 0.0), count=16)
    est = fronts(run(s))
    for n in range(1, 15):
        e = errors(s, est[n], n)
        assert e['missed away'] <= 5 and e['extra away'] <= 30 and e['extra edge'] <= 60, (n, e)
        if n % 3 and n > 1:
            assert flips(est[n - 1], est[n]) <= 100, n


@pytest.mark.parametrize('name, bound', [('follow', 0.0030), ('follow_world', 0.0015)])
def test_drawings_redrawn_on_twos_and_threes_are_not_carried_across_a_redraw(device, name, bound):
    """Held drawings on twos, threes and ones over a sliding street, some in flat paint close to the street's; in
    follow_world one more drawing moves with the street. Measured, share of output pixels over 4 codes from the truth:
    follow 0.28%, 0.42% when flat paint that matches across a redraw links the two drawings, 0.37% when a front label
    is carried through frames with no front near, 0.36% when a reading may land half a pixel off, 0.33% when the plate
    is rebuilt from the labels once instead of twice (flat paint beside a held line, which the first plate does not
    know, stays front), 0.31% when the transmission is solved only in the band around the front's edge, 0.30% when
    the frame's own term counts inside the front too; follow_world 0.11%, 0.22% when held or moved is decided per
    pixel and not per piece (the drawing that moves with the street is partly held), 0.25% when a neighbour's pixel
    proven to move with the street may not complete the back layer for being unlike the plate."""
    shot = synth.make(name, (540, 960), 36, 0, device)
    lay = layers.split(shot.frames, shot.tracks)
    over = []
    for k, t in enumerate(shot.times.tolist()):
        out = render.at(shot.frames, shot.tracks, render.nearest(t, 36), t, lay)
        over.append(float(((out - to_float(shot.truth[k])).abs().amax(0) > 4 * CODE).float().mean()))
    assert sum(over) / len(over) < bound, sum(over) / len(over)


def test_a_speck_one_neighbour_shows_does_not_slide_out_from_under_a_held_cel(device):
    """A spark in frame 8 alone, too small to be front: frame 7's back layer must not take it as the backdrop it
    completes under the cel's edge, or it slides out at 7.4. Measured: 0.66 off the truth without the check."""
    blank = torch.zeros(3, *SIZE, device=device), torch.zeros(SIZE, device=device)
    spark = lambda n: cel(device, [box(106, 77, 112, 83)], fill=(0.95, 0.95, 0.9), ink=0) if n == 8 else blank
    s = scene(device, [disc(160, 80, 40)], world=spark, count=16)
    out = render.at(s.frames, s.tracks, 7, 7.4, layers.split(s.frames, s.tracks))
    p, a = cel(device, [disc(160, 80, 40)])
    y, x = pixels(device)
    strip = (x >= 112) & (x <= 117) & (y >= 77) & (y <= 83)
    err = (out - p - (1 - a) * backdrop(device, 7.4)).abs().amax(0)[strip]
    assert float(err.max()) < 8 * CODE, float(err.max())


MAGENTA = (1.0, 0.0, 1.0)


def test_paint_the_frames_near_no_longer_show_never_reaches_the_output(device):
    """A flat patch of the backdrop carries a magenta drawing in frames 0 to 9 only, so the plate there is magenta while
    frames 10 on show the flat patch, unlike the plate: no output from frame 12 on, whose frames two apart show none,
    may show magenta where the strip beside a held cel is completed."""
    flat = (0.35, 0.5, 0.62)

    def world(n):
        patch, a = cel(device, [box(280, 30, 380, 130)], SPEED[0] * n, SPEED[1] * n, flat, 0)
        if n > 9:
            return patch, a
        paint, b = cel(device, [box(302, 60, 325, 100)], SPEED[0] * n, SPEED[1] * n, MAGENTA, 0)
        return paint + (1 - b) * patch, b + (1 - b) * a
    s = scene(device, [disc(160, 80, 40)], world=world, count=16)
    lay = layers.split(s.frames, s.tracks)
    magenta = lambda image: int(((image - torch.tensor(MAGENTA, device=device)[:, None, None]).abs().sum(0) < 0.6).sum())
    assert max(magenta(to_float(f)) for f in s.frames[10:]) == 0
    assert magenta(render.at(s.frames, s.tracks, 5, 5.4, lay)) > 300
    for t in (11.6, 12.4, 12.6, 13.4, 13.6, 14.4):
        assert magenta(render.at(s.frames, s.tracks, render.nearest(t, 16), t, lay)) == 0, t


def test_a_point_entering_at_the_border_under_a_held_bar_is_never_made_up(device):
    """The backdrop enters at the right border, where the next frame hides it under a held bar: between the bar and the
    border every output pixel at n + 0.4 is what frame n or n + 1 shows there, held or moved with the backdrop, never
    a value only frames further away show."""
    s = scene(device, [box(296, 20, 308, 140)], count=12)
    lay = layers.split(s.frames, s.tracks)
    eye = torch.eye(3, dtype=torch.float64, device=device)
    for n in (4, 7):
        out = render.at(s.frames, s.tracks, n, n + 0.4, lay)
        at = s.tracks[0].matrices[n] @ g.translation(SPEED[0] * 0.4, SPEED[1] * 0.4, device)
        off = torch.stack([g.interval_residual(out, to_float(s.frames[m]), step)[0] for m in (n, n + 1)
                           for step in (eye, s.tracks[0].matrices[m] @ torch.linalg.inv(at))]).amin(0)
        assert float(off[30:130, 312:320].max()) < s.thr, n


def test_the_front_is_the_best_supported_track_that_is_not_the_backdrop(device):
    """Two moving tracks and a still one (ep-a331: the third track carried 0.1% of the frame): the held cel is found on
    the still track when it has more support than the second moving track."""
    s = scene(device, [disc(160, 80, 40)], count=12)
    other = torch.stack([g.translation(0.0, 0.0 if n < 6 else 3.0 * (n - 5), device) for n in range(12)])
    lay = layers.split(s.frames, [s.tracks[0], Track(other, 'translation', SIZE, 0.001), s.tracks[1]])
    for n in (3, 8):
        back, front = lay(n)
        assert back.track == 0 and front.track == 2, n
        assert errors(s, front.transmission.amax(0) < 0.5, n)['missed away'] <= 5, n


PAINTED = (-2.0, 0.2)


def paintings(device, shape, count=12, back=None, speed=PAINTED) -> Scene:
    """A textured painting moving `speed` px a frame over another sliding SPEED px a frame (`back(n)`, the textured
    backdrop by default), both rigid, `shape` the front one's outline in its own coordinates. Tracks: the bigger
    layer's first (more support), then the other one, then the identity."""
    y, x = pixels(device)
    ys, xs = pixels(device, SS)
    gen, frames, alphas = torch.Generator().manual_seed(0), [], []
    for n in range(count):
        a = F.avg_pool2d((shape(xs - speed[0] * n, ys - speed[1] * n) < 0)[None, None].float(), SS)[0, 0]
        b = backdrop(device, n) if back is None else back(n)
        image = a * texture(x - speed[0] * n, y - speed[1] * n, seed=9).float() + (1 - a) * b
        frames.append(((image + CODE * torch.randn(image.shape, generator=gen).to(device)).clamp(0, 1) * 65535).round()
                      .to(torch.uint16))
        alphas.append(a)
    move = lambda speed: torch.stack([g.translation(speed[0] * n, speed[1] * n, device) for n in range(count)])
    big = float(torch.stack(alphas).mean()) > 0.5
    front = Track(move(speed), 'translation', SIZE, 0.6 if big else 0.2)
    back = Track(move(SPEED), 'translation', SIZE, 0.2 if big else 0.6)
    eye = torch.eye(3, dtype=torch.float64, device=device).repeat(count, 1, 1)
    tracks = ([front, back] if big else [back, front]) + [Track(eye, 'identity', SIZE, 0.01)]
    frames = torch.stack(frames)
    return Scene(frames, torch.stack(alphas), None, tracks, layers.noise(frames, tracks[0]))


@pytest.mark.parametrize('big', [False, True])
def test_of_two_sliding_paintings_the_one_whose_outline_moves_with_it_is_in_front(device, big):
    """A small painting over a big one, and a big one (three quarters of the frame) over a small sliver of another
    (s1-day-pan: a close figure over a blurred background, the figure's layer 10% of the frame in support, the
    background's 2.6%): the front is the one whose outline travels with it, whichever has more support. Measured: the
    pixels proven to follow the sliver keep their place about as well under the big painting's motion as under their
    own (s1-day-pan 0.95 against the 1.5 needed), so the big one stayed the backdrop and the sliver was put in front."""
    s = paintings(device, box(80, -1e3, 1e4, 1e3) if big else disc(160, 80, 40))
    front = 0 if big else 1
    for n, (back_layer, front_layer) in enumerate(run(s)[2:10], 2):
        assert (back_layer.track, front_layer.track) == (1 - front, front), n
        e = errors(s, front_layer.transmission.amax(0) < 0.5, n)
        assert e['missed away'] <= 0.01 * e['area'] and e['extra away'] <= 200, (n, e)


def test_soft_backdrop_beside_a_moving_painting_is_not_held_with_it(device):
    """A soft sky (under a code a pixel) sliding behind a textured painting on a track of its own: the frames cannot
    tell the sky from moving with the painting, so it matched under the painting's step too, and that link carried the
    painting's label along the painting's track onto the sky of other frames, where it held opaque specks (s1-day-pan,
    20% of a crop of sky in frame 16: their edges made up 0.76% of the picture, a sparkle over the trees and the sky).
    Measured, 6 px or more from the painting: 257 to 280 sky pixels held a frame with the link, 23 to 56 without
    (those the neighbours prove to hold, where the painting covers the next frame's reading)."""
    s = paintings(device, disc(160, 80, 40), back=lambda n: soft_sky(device, n)[0])
    held = []
    for n, (_, front) in enumerate(run(s)[2:10], 2):
        away = (distance(s.alpha[n] > 0.01) > 6) & (s.alpha[n] == 0)
        held.append(int(((front.transmission.amax(0) < 0.5) & away).sum()))
    assert max(held) <= 100, held


def test_two_paintings_at_nearly_one_speed_keep_the_order_their_support_gives(device):
    """The big painting in front of the small one again, but 2.3 px a frame apart: no pair votes, so the order stays
    today's, the big one behind. ep-a457 converts today with its two layers 1.2 px a frame apart; counting every pair,
    its outline votes 94 to 40 to swap them."""
    s = paintings(device, box(80, -1e3, 1e4, 1e3), speed=(-7.0, 0.3))
    lay = layers.split(s.frames, s.tracks)
    assert [lay(n)[0].track for n in (3, 8)] == [0, 0]


TILT = (0.1, -30.0)
UNDER = (0.2, -20.0)


def cape(device, n, hole=False):
    """A tall flat cel with a zigzag ink outline and ink strokes across it every 24 px, on a layer sliding TILT px a
    frame and redrawn every third frame 10 px lower in its own place, so that across a redraw it travels with the
    backdrop's step (s1-day-pan: the figure redrawn 22 to 26 px aside while the two tracks part by about 23): its
    premultiplied colour (3, H, W), coverage and ink (H, W) at frame `n`. With `hole`, a round hole rimmed with ink
    through it every 80 px of its height."""
    y, x = pixels(device, SS)
    u, v = x - TILT[0] * n, y - TILT[1] * n + (TILT[1] - UNDER[1]) * (n // 3)
    zig = 16 * ((v / 40) % 2 - 1).abs()
    inside = (u > 100 + zig) & (u < 240 - zig)
    ink = inside & ((u < 102.5 + zig) | (u > 237.5 - zig) | (v % 24 < 2))
    if hole:
        r = torch.hypot(u - 170, v % 80 - 40)
        inside = inside & (r >= 14)
        ink = inside & (ink | (r < 16.5))
    colour = torch.where(ink, torch.tensor(INK, device=device, dtype=torch.float64)[:, None, None],
                         torch.tensor(FILL, device=device, dtype=torch.float64)[:, None, None]) * inside
    pool = lambda t: F.avg_pool2d(t[None].float(), SS)[0]
    return pool(colour), pool(inside[None].double())[0], pool(ink[None].double())[0]


def capes(device, hole=False):
    """The cape over texture sliding UNDER px a frame, both upward, so rows enter at the bottom and leave at the top:
    beside a redraw the rows at the edge are shown only by the other drawing. The scene and its layers."""
    y, x = pixels(device)
    gen, frames, alphas = torch.Generator().manual_seed(0), [], []
    for n in range(12):
        p, a, _ = cape(device, n, hole)
        image = p + (1 - a) * texture(x - UNDER[0] * n, y - UNDER[1] * n).float()
        frames.append(((image + CODE * torch.randn(image.shape, generator=gen).to(device)).clamp(0, 1) * 65535).round()
                      .to(torch.uint16))
        alphas.append(a)
    move = lambda speed: torch.stack([g.translation(speed[0] * n, speed[1] * n, device) for n in range(12)])
    eye = torch.eye(3, dtype=torch.float64, device=device).repeat(12, 1, 1)
    tracks = [Track(move(UNDER), 'translation', SIZE, 0.5), Track(move(TILT), 'translation', SIZE, 0.4),
              Track(eye, 'identity', SIZE, 0.01)]
    s = Scene(torch.stack(frames), torch.stack(alphas), None, tracks, 0.0)
    return s, layers.split(s.frames, s.tracks)


@pytest.fixture(scope='module')
def caped(device):
    s, lay = capes(device)
    return s, [lay(n)[1].transmission.amax(0) < 0.5 for n in range(12)]


def test_the_flat_inside_of_a_figure_redrawn_on_a_moving_layer_has_no_hole(device, caped):
    """In the rows only the other drawing shows, the backdrop's reading passes on the new drawing's strokes by chance,
    and those proofs voted the flat paint between them back (s1-day-pan: a hole of 18k px in her cape). Measured:
    2008 to 9270 of about 12500 flat pixels back in the frames beside a redraw."""
    s, fronts = caped
    for n in range(1, 11):
        flat = (s.alpha[n] >= 0.5) & (distance(s.alpha[n] >= 0.5) > 3) & ~layers.dilate(cape(device, n)[2] > 0.01, 2)
        assert int((flat & ~fronts[n]).sum()) <= 20, n


def test_strokes_keep_their_label_in_the_rows_only_the_other_drawing_shows(device, caped):
    """The strokes there too, while the backdrop beside the figure stays back. Measured: 217 to 1017 of about 1250
    stroke pixels back in the frames beside a redraw; 31 backdrop pixels over 8 px from the figure held at most (78
    when a neighbour is judged redrawn against a neighbour that is itself across a redraw)."""
    s, fronts = caped
    for n in range(1, 11):
        beside = (s.alpha[n] == 0) & (distance(s.alpha[n] > 0) > 8)
        assert int(((cape(device, n)[2] > 0.99) & ~fronts[n]).sum()) <= 10 and int((beside & fronts[n]).sum()) <= 40, n


@pytest.mark.xfail(strict=True, reason='a redraw neighbour proves no backdrop motion, so the part of a hole only it '
                   'shows is decided by a plate that hardly knows the points seen through a small moving hole')
def test_backdrop_seen_through_a_hole_in_a_redrawn_moving_figure_glides_with_the_backdrop(device):
    """Measured, pixels of the holes over 8 codes off the truth at n + 0.4 over frames 1 to 10: 1765 before the
    redraw rule, 5978 with it (on a variant, 15% and 55% of the holes' pixels labelled front)."""
    s, lay = capes(device, hole=True)
    y, x = pixels(device)
    wrong = 0
    for n in range(1, 11):
        p, a, _ = cape(device, n + 0.4, True)
        hole = cape(device, n + 0.4)[1] - a > 0.99
        truth = p + (1 - a) * texture(x - UNDER[0] * (n + 0.4), y - UNDER[1] * (n + 0.4)).float()
        err = (render.at(s.frames, s.tracks, n, n + 0.4, lay) - truth).abs().amax(0)
        wrong += int((err[hole & (distance(hole) > 2)] > 8 * CODE).sum())
    assert wrong <= 2500, wrong


def outline(device, with_back: list[bool]) -> tuple[list, Track, Track]:
    """The proof of two layers side by side that both move, the backdrop 6 px a frame and the front 1, and the edge
    between them carried by the backdrop's motion on the pairs `with_back` marks, by the front's on the others."""
    x = torch.arange(160, device=device)[None].expand(48, 160)
    edges, none = [60], torch.zeros(48, 160, dtype=torch.bool, device=device)
    for back in with_back:
        edges.append(edges[-1] + (6 if back else 1))
    move = lambda v: torch.stack([g.translation(v * n, 0.0, device) for n in range(len(edges))])
    proof = [layers.Evidence(x < e, x >= e, x >= e, none, none) for e in edges]
    return proof, Track(move(6.0), 'translation', (48, 160), 0.5), Track(move(1.0), 'translation', (48, 160), 0.1)


@pytest.mark.parametrize('with_back, ahead', [([True] * 4 + [False], True), ([True] * 3 + [False] * 2, False)])
def test_the_outline_swaps_two_moving_layers_only_on_a_clear_majority_of_pairs(device, with_back, ahead):
    """4 pairs to 1 on which the edge travels with the backdrop put it in front; 3 to 2 is no clear majority, and the
    proof of what follows the front, which reads the same under either motion here, keeps today's order."""
    assert layers._ahead(*outline(device, with_back)) == ahead


def stripes(device, speed, soft, count=12):
    """Vertical stripes 12 px wide, edges blurred by `soft` px (0: box filtered), sliding `speed` px a frame under a
    held cel, with grain of one code."""
    h, w = SIZE
    x = (torch.arange(w * SS, device=device, dtype=torch.float64) + 0.5) / SS - 0.5
    k = torch.exp(-0.5 * (torch.arange(-4 * SS, 4 * SS + 1, device=device, dtype=torch.float64) / max(soft * SS, 1e-3)) ** 2)
    lo, hi = (torch.tensor(c, device=device)[:, None, None] for c in ((0.25, 0.3, 0.4), (0.7, 0.6, 0.5)))
    gen, frames, alphas = torch.Generator().manual_seed(0), [], []
    for n in range(count):
        on = F.conv1d((((x - speed * n) % 24) < 12).double()[None, None], (k / k.sum())[None, None], padding=4 * SS)
        b = (lo + (hi - lo) * F.avg_pool1d(on, SS)[0].float()).expand(3, h, w)
        p, a = cel(device, [disc(160, 80, 40)], fill=(0.3, 0.6, 0.3))
        image = p + (1 - a) * b + CODE * torch.randn((3, h, w), generator=gen).to(device)
        frames.append((image.clamp(0, 1) * 65535).round().to(torch.uint16))
        alphas.append(a)
    matrices = torch.stack([g.translation(speed * n, 0.0, device) for n in range(count)])
    eye = torch.eye(3, dtype=torch.float64, device=device)
    tracks = [Track(matrices, 'translation', SIZE, 0.6), Track(eye.repeat(count, 1, 1), 'identity', SIZE, 0.3)]
    frames = torch.stack(frames)
    return Scene(frames, torch.stack(alphas), None, tracks, layers.noise(frames, tracks[0]))


def test_soft_edges_at_half_pixel_phase_stay_back_and_a_held_cel_is_front(device):
    """Stripes sliding 9.5 px a frame, so consecutive frames sit half a pixel apart in phase, edges blurred by half a
    pixel: a reading a quarter pixel wide misses their true match (lost), and the plate keeps them back."""
    s = stripes(device, -9.5, 0.5)
    est = fronts(run(s))
    for n in (3, 6, 9):
        e = errors(s, est[n], n)
        assert e['missed away'] <= 5 and e['extra away'] == 0, (n, e)


@pytest.mark.xfail(strict=True, reason='measured: box filtered edges at half pixel phase fail the reading a quarter pixel '
                   'wide and become front (7300 px a frame); a half pixel reading keeps them back (61 px), but costs the '
                   'follow truth (0.36% against 0.32%) and ep-a331 (largest made up patch 134 against 118)')
def test_box_filtered_edges_at_half_pixel_phase_stay_back(device):
    s = stripes(device, -9.5, 0.0)
    est = fronts(run(s))
    for n in (3, 9):
        assert errors(s, est[n], n)['extra away'] <= 100, n


def test_a_cel_on_ones_is_found_by_the_plate(device):
    s = scene(device, [disc(160, 80, 40)], moves=lambda n: (4.3 * n - 30, 1.1 * n - 8), count=16)
    est = fronts(run(s))
    for n in MIDDLE:
        e = errors(s, est[n], n)
        assert e['missed away'] <= 5 and e['extra away'] <= 150 and e['extra edge'] <= 250, (n, e)


def test_a_thin_line_is_front(device):
    s = scene(device, [line(100, 40, 220, 120, 2.0)], fill=INK, ink=0, count=12)
    est = fronts(run(s))
    for n in range(2, 10):
        true = s.alpha[n] >= 0.5
        assert int((true & ~est[n]).sum()) <= 0.03 * int(true.sum()), n
        assert int((est[n] & (distance(true) > 3) & ~true).sum()) <= 20, n


def hole_share(device, s: Scene, out: list, radius: float = 15) -> list[float]:
    y, x = pixels(device)
    hole = torch.hypot(x - 160, y - 80) < radius
    return [float((front.transmission.amax(0) < 0.5)[hole].float().mean()) for _, front in out]


def test_a_hole_over_textured_backdrop_stays_open(device):
    s = scene(device, [ring(160, 80, 50, 18)], count=16)
    for n, share in enumerate(hole_share(device, s, run(s))):
        assert share < 0.05 or n in (0, 15), (n, share)


def test_a_hole_over_flat_backdrop_is_kept_whole(device):
    s = scene(device, [ring(160, 80, 50, 18)], flat_from=-1e9, count=12)
    out = run(s)
    for n, share in enumerate(hole_share(device, s, out)):
        assert share < 0.05 or share > 0.95, (n, share)
    for n, (back, front) in enumerate(out):
        assert float((front.colour + front.transmission * back.colour - to_float(s.frames[n])).abs().max()) < 1e-6


def test_a_soft_glow_is_not_front(device):
    y, x = pixels(device)
    glow = 0.3 * torch.exp(-((x - 240) ** 2 + (y - 70) ** 2) / (2 * 22.0 ** 2)).float()
    glow = glow * torch.tensor([1.0, 0.8, 0.5], device=device)[:, None, None]
    s = scene(device, [disc(90, 80, 35)], glow=glow, count=12)
    est = fronts(run(s))
    region = (glow[0] > 0.03) & (distance(s.alpha[0] > 0) > 6) & ~(s.alpha[0] > 0)
    assert int(region.sum()) > 3000
    for n in range(2, 10):
        assert float(est[n][region].float().mean()) < 0.01, n


def test_a_drawing_that_moves_with_the_backdrop_stays_in_the_back_layer(device):
    """In the frame after each redraw the drawing's grown flat ring matches the old drawing in place and reads as
    held, but most of the drawing moved with the backdrop, so the whole piece stays back. Measured: up to 15% of its
    inside front, 5.7% on average, when held or moved is decided per pixel."""
    def standing(n):
        return cel(device, [disc(130 + 6 * (n // 3 % 2), 80, 26 + 6 * (n // 3 % 2))], SPEED[0] * n, SPEED[1] * n,
                   fill=(0.3, 0.55, 0.8))
    s = scene(device, [disc(250, 80, 30)], world=standing, count=12)
    est = fronts(run(s))
    shares = []
    for n in range(1, 11):
        inner = (standing(n)[1] >= 0.5) & (distance(standing(n)[1] >= 0.5) > 2)
        assert int(inner.sum()) > 1500
        shares.append(float(est[n][inner].float().mean()))
        assert errors(s, est[n], n)['missed away'] <= 5, n
    assert max(shares) < 0.15 and sum(shares) / len(shares) < 0.05, shares


def test_a_fill_close_to_the_backdrop_colour_is_front_up_to_its_edge(device):
    s = scene(device, [disc(160, 80, 40)], fill=(0.53, 0.5, 0.48), ink=0, count=16)
    out = run(s)
    est = fronts(out)
    for n in MIDDLE:
        assert errors(s, est[n], n)['missed away'] <= 50, n
        assert edge_error(s, out, n)[0] < 0.03, n


def test_the_flat_inside_of_a_held_drawing_beside_a_band_of_its_colour_holds_with_it(device):
    """A flat dark drawing over texture, its lower half on a flat band of the backdrop in the same colour: its flat
    inside is one region with the band, whose long edges outvote the drawing's arc. Measured: labelled back there and
    slid with the backdrop, 38 to 86 of the 1333 pixels of its upper part over 8 codes off the truth at n + 0.4."""
    dark = (0.20, 0.16, 0.24)
    band = lambda n: cel(device, [box(-1000, 60, 2000, 140)], SPEED[0] * n, SPEED[1] * n, dark, 0)
    s = scene(device, [disc(160, 62, 34)], world=band, fill=dark, ink=0, count=20)
    lay = layers.split(s.frames, s.tracks)
    p, a = cel(device, [disc(160, 62, 34)], fill=dark, ink=0)
    y, _ = pixels(device)
    cap = (a > 0.99) & (y < 56)
    for n in (4, 9, 15):
        pw, aw = band(n + 0.4)
        truth = p + (1 - a) * (pw + (1 - aw) * backdrop(device, n + 0.4))
        err = (render.at(s.frames, s.tracks, n, n + 0.4, lay) - truth).abs().amax(0)
        assert int((err[cap] > 8 * CODE).sum()) <= 5, n


def test_a_redrawn_drawing_reads_its_own_distances_to_held_and_moved_paint(device, monkeypatch):
    """The drawing above, redrawn 60 px aside at frame 10: its flat cap stays front after the redraw, so each frame
    reads its own distances to held and moved paint, whichever thread finishes first (the first asked answers last
    here). Measured: with frame 0's in every frame, 59 of the cap's 1333 pixels were labelled back from frame 12 on,
    while the render's error stayed under 5 pixels."""
    plain, calls = layers.nearer, []

    def late(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        calls.append(None)
        time.sleep(0.01 * max(0, 20 - len(calls)))
        return plain(a, b)
    monkeypatch.setattr(layers, 'nearer', late)
    monkeypatch.setattr(layers, 'THREADS', 20)
    dark = (0.20, 0.16, 0.24)
    band = lambda n: cel(device, [box(-1000, 60, 2000, 140)], SPEED[0] * n, SPEED[1] * n, dark, 0)
    at = lambda n: (60.0 * (n >= 10), 0.0)
    s = scene(device, [disc(160, 62, 34)], moves=at, world=band, fill=dark, ink=0, count=20)
    lay = layers.split(s.frames, s.tracks)
    y, _ = pixels(device)
    for n in (4, 12, 15, 18):
        cap = (cel(device, [disc(160, 62, 34)], *at(n), fill=dark, ink=0)[1] > 0.99) & (y < 56)
        assert int((lay(n)[1].transmission.amax(0)[cap] >= 0.5).sum()) <= 5, n


def test_a_wide_cel_keeps_the_outline_that_runs_along_the_slide(device):
    s = scene(device, [box(60, 50, 260, 110)], count=16)
    est = fronts(run(s))
    for n in MIDDLE:
        e = errors(s, est[n], n)
        assert e['missed away'] <= 5 and e['extra away'] <= 40 and e['missed edge'] <= 50, (n, e)


def test_a_held_drawing_is_opaque_inside_in_every_frame(device):
    redrawn = scene(device, [disc(150, 80, 40)], moves=lambda n: (14.0 * (n // 3), 0.0), count=16)
    for s in (shaking(device), redrawn):
        out = run(s)
        for n in range(1, len(out) - 1):
            inside = (s.alpha[n] >= 0.5) & (distance(s.alpha[n] >= 0.5) > 3)
            assert float(out[n][1].transmission[:, inside].max()) == 0.0, n


def test_wide_cels_in_a_short_shot_keep_their_middle(device):
    s = scene(device, [box(100, 30, 157, 130), box(163, 30, 220, 130)], count=10)
    est = fronts(run(s))
    for n in range(2, 8):
        assert errors(s, est[n], n)['missed away'] <= 50, n


def test_a_narrow_gap_over_texture_stays_open(device):
    s = scene(device, [box(100, 30, 157, 130), box(163, 30, 220, 130)], count=16)
    out = run(s)
    y, x = pixels(device)
    gap = (x >= 159) & (x <= 161) & (y > 40) & (y < 120)
    for n in MIDDLE:
        assert float(fronts(out)[n][gap].float().mean()) < 0.1, n


def test_a_pocket_narrower_than_half_a_step_holds_whole_between_frames(device):
    s = scene(device, [box(100, 30, 157, 130), box(160, 30, 220, 130)], count=16)
    lay = layers.split(s.frames, s.tracks)
    y, x = pixels(device)
    pocket = (x >= 158) & (x <= 159) & (y > 34) & (y < 126)
    for n in MIDDLE:
        assert float(lay(n)[1].transmission[:, pocket].max()) == 0.0, n
        for t in (n - 0.4, n + 0.4):
            out = render.at(s.frames, s.tracks, n, t, lay)
            assert float((out - to_float(s.frames[n]))[:, pocket].abs().max()) < 1e-5, (n, t)


def test_backdrop_between_a_cel_and_the_frame_edge_is_back(device):
    s = scene(device, [box(14, 30, 80, 130)], count=16)
    est = fronts(run(s))
    y, x = pixels(device)
    strip = (x >= 2) & (x <= 9) & (y > 40) & (y < 120)
    for n in MIDDLE:
        assert float(est[n][strip].float().mean()) < 0.1, n


def test_a_hole_stays_open_in_a_short_shot(device):
    s = scene(device, [ring(160, 80, 50, 18)], count=10)
    shares = hole_share(device, s, run(s))
    assert max(shares[2:8]) < 0.05, shares


def test_the_first_and_last_frames_have_no_band_of_extra_front(held):
    s, out = held
    est = fronts(out)
    for n in (0, len(est) - 1):
        assert errors(s, est[n], n)['extra away'] <= 40, n


def soft(device, shapes, width, fill):
    """Premultiplied colour (3, H, W) and coverage (H, W) of shapes filled flat, their edge a ramp `width` px wide."""
    y, x = pixels(device)
    a = (0.5 - torch.stack([s(x, y) for s in shapes]).amin(0) / width).clamp(0, 1)
    return (torch.tensor(fill, device=device, dtype=torch.float64)[:, None, None] * a).float(), a.float()


def off(s: Scene, lay, n: int, t: float, truth: torch.Tensor, region: torch.Tensor) -> int:
    """Pixels of `region` that the output at `t` from frame `n` shows over 8 codes off `truth`."""
    return int(((render.at(s.frames, s.tracks, n, t, lay) - truth).abs().amax(0)[region] > 8 * CODE).sum())


DARK = (0.2, 0.2, 0.22)


def beside(device, shape, slide, count, frames, strip):
    """The most pixels of `strip` over 8 codes off the truth at n - 0.4 and n + 0.4, over `frames`, for a flat dark cel
    held over a backdrop that has slid `slide(t)` frames of SPEED at time t."""
    s = scene(device, shape, fill=DARK, count=count, slide=slide)
    lay = layers.split(s.frames, s.tracks)
    p, a = cel(device, shape, fill=DARK)
    return max(off(s, lay, n, t, p + (1 - a) * backdrop(device, slide(t)), strip) for n in frames for t in (n - 0.4, n + 0.4))


def test_backdrop_beside_a_flat_cel_at_the_frame_edge_moves(device):
    """A flat cel held at the right edge, open there, hides the backdrop that slides out beside it for most of the
    shot. Its flat inside, undecided in every frame, must not become the plate, or the backdrop the frames show beside
    it is unlike the plate, never sure, and completed with the cel's colour (a70: a sleeve at the frame edge, the
    bookshelf above a hand). Measured: 494 px off with undecided pixels in the first plate, 13 without."""
    y, x = pixels(device)
    strip = (x >= 128) & (x <= 146) & (y >= 40) & (y <= 120)
    assert beside(device, [box(150, 30, 400, 130)], lambda t: t, 16, range(10, 15), strip) <= 20


def test_a_cel_seen_while_the_camera_holds_does_not_become_the_backdrop(device):
    """The camera holds for ten frames, then slides: in a hold nothing can be told from the cel, so such a frame gives
    the plates nothing, or the cel becomes the backdrop where it stood and the backdrop that slides out beside it later
    is unlike the plate (a70: the hand held in the camera's rests). Measured: 46 px off with hold frames, 13 without."""
    y, x = pixels(device)
    strip = (x >= 120) & (x <= 146) & (y >= 40) & (y <= 120)
    assert beside(device, [box(150, 30, 400, 130)], lambda t: max(t - 9, 0.0), 18, range(12, 16), strip) <= 20


def test_a_slot_between_held_cels_that_the_frames_prove_moving_moves(device):
    """A slot along a fast slide between two held cels, narrower than half a step: its rows next to the cels read
    points no frame surely shows, but its middle follows the backdrop to both neighbours, so the slot is not held
    whole. Measured: 64 px off when a pocket with such pixels holds, 1000 when they are held too."""
    y, x = pixels(device)
    middle = (x >= 60) & (x <= 260) & (y >= 78) & (y <= 82)
    shape = [box(40, 20, 280, 73), box(40, 87, 280, 140)]
    assert beside(device, shape, lambda t: t * 30 / -SPEED[0], 12, range(2, 10), middle) <= 20


def test_no_pixel_proven_to_move_with_the_backdrop_is_held(device):
    """A pixel that moved with the backdrop to both neighbours is backdrop, whatever the plate, the vote of its region
    or its pocket say: the front layer never holds it opaque. Beside a soft held glow it reads points no frame surely
    shows. Measured: up to 33 such pixels a frame held without the rule."""
    glow = soft(device, [disc(200, 70, 20)], 30, (0.6, 0.6, 0.4))[0]
    s = scene(device, [disc(70, 80, 30)], glow=glow, count=12)
    lay = layers.split(s.frames, s.tracks)
    for n in range(1, 11):
        back = layers.evidence(s.frames, s.tracks[0], n, s.thr, s.tracks[1]).back
        assert int((back & (lay(n)[1].transmission.amax(0) == 0)).sum()) == 0, n


def test_the_soft_rim_of_a_held_drawing_holds_with_it(device):
    """A held drawing whose edge is a ramp 6 px wide over the sliding backdrop: the rim belongs to the drawing, its
    transmission solved from the backdrop sliding under it, so the rim holds and the backdrop through it moves (s4: a
    rim 2 to 4 px wide of an out of focus cape held while its inside moved). Measured: 74 to 121 px off when the
    transmission is solved only in the band 3 px around the front's edge."""
    pr, ar = soft(device, [disc(160, 80, 40)], 6, (0.85, 0.55, 0.45))
    gen = torch.Generator().manual_seed(0)
    frames = torch.stack([((pr + (1 - ar) * backdrop(device, n) + CODE * torch.randn(3, *SIZE, generator=gen).to(device))
                           .clamp(0, 1) * 65535).round().to(torch.uint16) for n in range(12)])
    s = scene(device, count=12)._replace(frames=frames)
    lay = layers.split(s.frames, s.tracks)
    rim = (ar > 0.02) & (ar < 0.98)
    worst = [off(s, lay, n, t, pr + (1 - ar) * backdrop(device, t), rim) for n in range(2, 10) for t in (n - 0.4, n + 0.4)]
    assert max(worst) <= 20, str(worst)


def soft_sky(device, n):
    """A soft backdrop (under a code a pixel) slid `n` frames of SPEED, as a world cel over the whole frame."""
    y, x = pixels(device)
    u, v = x - SPEED[0] * n, y - SPEED[1] * n
    value = 0.45 + sum(0.06 * torch.cos(2 * math.pi * f * (u * math.cos(a) + v * math.sin(a)))
                       for f, a in ((0.011, 0.3), (0.017, 2.1), (0.007, 4.0)))
    return torch.stack([value * 0.6, value * 0.8, value]).float(), torch.ones_like(value).float()


@pytest.mark.xfail(strict=True, reason='neighbours cannot tell soft paint sliding 3.65 px a frame from holding '
                   'still, so the sky is voted front with the drawing: 100% held. Read on frames 2 to 8 apart (9e99d1a) it '
                   'moved, but those proofs slid drawings that travel by redraws and put a redrawn drawing into the plate '
                   '(a torn face at street-busy 0.4, a light bar in ep-a331), and ep-a120 and ep-a121 still had nothing to '
                   'gain (0.11 and 0.13% of the picture changed)')
def test_soft_paint_that_slides_slowly_moves(device):
    """A soft sky sliding 3.65 px a frame behind a held drawing (ep-a121) moves."""
    rate = 3.65 / math.hypot(*SPEED)
    s = scene(device, [disc(160, 80, 40)], world=lambda n: soft_sky(device, rate * n), count=16,
              slide=lambda n: rate * n)
    for n, front in enumerate(fronts(run(s))[2:14], 2):
        away = (distance(s.alpha[n] > 0) > 6) & (s.alpha[n] == 0)
        assert float(front[away].float().mean()) < 0.05, n


def test_a_soft_flake_riding_the_backdrop_moves_whole(device):
    """A pale flake with a soft rim 8 px wide, painted on the backdrop and redrawn on twos: across a redraw part of it
    reads as held, most of it moves, and it moves whole (ep-s0: a starburst flake torn). Measured: up to 326 of its
    pixels held a frame when held or moved is decided per pixel."""
    flake = lambda n: soft(device, [disc(250 + 0.8 * SPEED[0] * n, 60 + 0.8 * SPEED[1] * n, 10 + 4 * (n // 2 % 2))], 8,
                           (0.95, 0.95, 0.9))
    s = scene(device, [disc(80, 80, 35)], world=flake, count=12, slide=lambda n: 0.8 * n)
    for n, front in enumerate(fronts(run(s))[2:10], 2):
        assert int((front & (flake(n)[1] > 0.05)).sum()) == 0, n


TALL = (240, 320)
SNOW = ((60, 30, 4), (250, 60, 4), (150, 120, 5), (290, 170, 4), (110, 200, 4), (200, 20, 3))


def tall(device) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.meshgrid(*(torch.arange(s, device=device, dtype=torch.float64) for s in TALL), indexing='ij')


def tilt(n: float) -> float:
    """How far a backdrop tilting down 8 px a frame, 2 px faster each frame, has slid at frame `n`."""
    k = int(n)
    return k * (7 + k) + (n - k) * (8 + 2 * k)


def canopy(device, n: int, at: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A flat canopy outlined in ink 2 px wide, its edges ramps 2 px wide, riding a backdrop slid `at` px down, scaled
    0.4% a frame about its left side, so its right outline drifts about 1 px a frame against the backdrop (ep-a38's
    wagon): its premultiplied colour and coverage as frame `n` draws it, and its signed distance."""
    y, x = tall(device)
    s = 1 - 0.004 * n
    qx, qy = (30 + (x - 30) / s - 155).abs() - 100, (40 + (y - at - 40) / s - 40).abs() - 5
    sd = (torch.hypot(qx.clamp(min=0), qy.clamp(min=0)) + torch.maximum(qx, qy).clamp(max=0) - 25) * s
    inside, inner = (0.5 - sd / 2).clamp(0, 1), (0.5 - sd / 2 - 1).clamp(0, 1)
    rgb = lambda c: torch.tensor(c, device=device, dtype=torch.float64)[:, None, None]
    return (rgb((0.55, 0.68, 0.8)) * inner + rgb(INK) * (inside - inner)).float(), inside.float(), sd


def snow(device, n: int, places=SNOW) -> torch.Tensor:
    """The coverage of soft flakes falling 2.5 px a frame on screen at frame `n`."""
    y, x = tall(device)
    return torch.stack([(1 - (torch.hypot(x - fx, y - fy - 2.5 * n) - r) / 3).clamp(0, 1) for fx, fy, r in places]).amax(0).float()


@pytest.mark.xfail(strict=True, reason='lost paint unlike the plate is front, so the outline of a cel that drifts '
                   'against the track is held in a band. Taking lost paint that one neighbour finds riding the '
                   'backdrop out of the front (58d69a3, taken back) also took held drawings redrawn by about the '
                   'backdrop\'s step (a notch in ep-a518\'s coat at o78309 and o78311, a streak in ep-a362 at '
                   'o61406); asking both neighbours still held 190 and 84 px here in frames 3 and 4')
def test_a_cel_that_drifts_a_pixel_a_frame_on_the_backdrop_moves_with_it_and_the_snow_holds(device):
    """Frames 3 to 8 of 12, away from the shot's ends and 16 px from any flake. Measured with lost paint unlike the plate
    front even where it rides the backdrop: 81 to 481 px held within 6 px of the outline a frame, 192 to 454 px of an
    output over 24 codes off the truth."""
    gen = torch.Generator().manual_seed(0)
    y, x = tall(device)
    night = lambda at: (texture(x, y - at) - 0.1).float()
    frames = []
    for n in range(12):
        p, a, _ = canopy(device, n, tilt(n))
        image = (p + (1 - a) * night(tilt(n))) * (1 - snow(device, n)) + 0.92 * snow(device, n)
        frames.append(((image + CODE * torch.randn(image.shape, generator=gen).to(device)).clamp(0, 1) * 65535).round()
                      .to(torch.uint16))
    frames, eye = torch.stack(frames), torch.eye(3, dtype=torch.float64, device=device)
    tracks = [Track(torch.stack([g.translation(0.0, float(tilt(n)), device) for n in range(12)]), 'translation', TALL, 0.6),
              Track(eye.repeat(12, 1, 1), 'identity', TALL, 0.05)]
    lay = layers.split(frames, tracks)
    for n in range(3, 9):
        front, near = lay(n)[1].transmission.amax(0) < 0.5, layers.dilate(snow(device, n) > 0, 16)
        assert int((front & (canopy(device, n, tilt(n))[2].abs() < 6) & ~near).sum()) == 0, n
        assert float(front[snow(device, n) > 0.5].float().mean()) > 0.95, n
        for t in (n - 0.4, n + 0.4):
            at = float(tracks_.sample(tracks[0], t)[1, 2])
            p, a, sd = canopy(device, n, at)
            err = (render.at(frames, tracks, n, t, lay) - p - (1 - a) * night(at)).abs().amax(0)
            assert int((err[(sd < 6) & ~near] > 24 * CODE).sum()) == 0, (n, t)


@pytest.mark.xfail(strict=True, reason='flat paint beside a flake matches where it stands while the backdrop\'s reading '
                   'lands on the flake in the neighbour, so it is proven front; the label is carried along the flat band '
                   'and the rows the band reads past the frame\'s bottom are held as unseen (ep-a38\'s snow bank, 0 of 156 '
                   'held pixels proven to move: the gate is blind to it)')
def test_a_pale_band_leaving_by_the_bottom_beside_a_flake_is_not_held_in_a_block(device):
    """Measured: 46 to 199 px of the band held 3 px or more from a flake a frame, frames 0 to 6."""
    gen = torch.Generator().manual_seed(1)
    y, x = tall(device)
    flakes = ((150, 196, 5), (60, 170, 4), (250, 120, 4))
    band = lambda n: ((y - tilt(n) - 150).clamp(0, 1) * (190 - y + tilt(n)).clamp(0, 1)).float()
    frames = []
    for n in range(10):
        image = (texture(x, y - tilt(n)) - 0.1).float() * (1 - band(n)) + torch.tensor([0.82, 0.85, 0.9], device=device)[:, None, None] * band(n)
        image = image * (1 - snow(device, n, flakes)) + 0.95 * snow(device, n, flakes)
        frames.append(((image + CODE * torch.randn(image.shape, generator=gen).to(device)).clamp(0, 1) * 65535).round()
                      .to(torch.uint16))
    eye = torch.eye(3, dtype=torch.float64, device=device)
    tracks = [Track(torch.stack([g.translation(0.0, float(tilt(n)), device) for n in range(10)]), 'translation', TALL, 0.6),
              Track(eye.repeat(10, 1, 1), 'identity', TALL, 0.05)]
    lay = layers.split(torch.stack(frames), tracks)
    for n in range(7):
        held = (lay(n)[1].transmission.amax(0) < 0.5) & (band(n) > 0.5) & ~layers.dilate(snow(device, n, flakes) > 0, 3)
        assert int(held.sum()) <= 10, n


def test_held_credit_text_over_a_soft_moving_sky_stays_whole(device):
    """Thin soft strokes held over a soft sky sliding 9.3 px a frame (the end credits, ep-a532): the text keeps its
    source timing. Measured: at most 3 of its pixels over 8 codes off the truth an output."""
    y, x = pixels(device)
    strokes = [line(60 + 14 * i, 60, 60 + 14 * i + 8 * (i % 2), 100, 2.5) for i in range(14)] + [line(60, 80, 250, 80, 2.0)]
    cover = (0.5 - torch.stack([s(x, y) for s in strokes]).amin(0) / 1.5).clamp(0, 1).float()
    ink = torch.tensor((0.92, 0.9, 0.85), device=device)[:, None, None]
    gen = torch.Generator().manual_seed(0)
    frames = [cover * ink + (1 - cover) * soft_sky(device, n)[0] + CODE * torch.randn(3, *SIZE, generator=gen).to(device)
              for n in range(14)]
    s = scene(device, count=14)._replace(frames=torch.stack([(f.clamp(0, 1) * 65535).round().to(torch.uint16) for f in frames]))
    lay = layers.split(s.frames, s.tracks)
    for n in range(2, 12):
        for t in (n - 0.4, n + 0.4):
            err = (render.at(s.frames, s.tracks, n, t, lay) - cover * ink - (1 - cover) * soft_sky(device, t)[0]).abs().amax(0)
            assert int((err[cover > 0.05] > 8 * CODE).sum()) <= 10, (n, t)


def shaded(device, n):
    """A drawing filled with soft shading inside an ink outline, redrawn on twos two backdrop steps further each time
    (it travels with the backdrop by redraws): its premultiplied colour and coverage at frame `n`."""
    y, x = pixels(device, SS)
    cx, cy = 230 + 2 * SPEED[0] * (n // 2), 80 + 2 * SPEED[1] * (n // 2)
    d = torch.hypot(x - cx, y - cy)
    c = torch.where(d > 38, 0.1, 0.55 + 0.12 * torch.cos(2 * math.pi * (x - cx) / 120) + 0.05 * (y - cy) / 40)
    pool = lambda t: F.avg_pool2d(t[None].float(), SS)[0]
    return pool(torch.stack([c * 0.8, c * 0.85, c]) * (d < 40)), pool((d < 40)[None].double())[0]


@pytest.mark.parametrize('sky', [False, True])
def test_a_soft_drawing_that_travels_by_redraws_holds_in_every_frame(device, sky):
    """A drawing with soft shading, redrawn on twos two backdrop steps further each time, over the textured backdrop or
    a soft sky sliding 3.65 px a frame: frames two apart can see its shading follow the backdrop, but its travel is
    drawn and it holds between redraws. Measured with motion proven on frames 2 to 8 apart (9e99d1a): 92 and 396 px of
    it slid in the last two frames (texture), up to 249 px in frames 5 to 7 (soft sky)."""
    rate = 3.65 / math.hypot(*SPEED) if sky else 1.0
    gen = torch.Generator().manual_seed(0)
    frames, alphas = [], []
    for n in range(14):
        b = soft_sky(device, rate * n)[0] if sky else backdrop(device, n)
        p, a = shaded(device, n)
        image = p + (1 - a) * b + CODE * torch.randn(b.shape, generator=gen).to(device)
        frames.append((image.clamp(0, 1) * 65535).round().to(torch.uint16))
        alphas.append(a)
    s = scene(device, count=14, slide=lambda n: rate * n)._replace(frames=torch.stack(frames), alpha=torch.stack(alphas))
    for n, front in enumerate(fronts(run(s))):
        assert errors(s, front, n)['missed away'] <= 20, n


def lit_trees(device, n, t):
    """Dark trees painted on the backdrop at `t`, under the screened light of a held fireball (centre (40, 80), its own
    core opaque) whose light is redrawn on twos, as frame `n` shows it."""
    trees, cover = cel(device, [disc(60 + 70 * i, 70 + 25 * (i % 2), 14 + 4 * (i % 3)) for i in range(7)],
                       SPEED[0] * t, SPEED[1] * t, fill=(0.08, 0.1, 0.12), ink=0)
    p, a = cel(device, [disc(40, 80, 16)], fill=(1.0, 0.9, 0.5), ink=0)
    y, x = pixels(device)
    glow = (0.55 + 0.15 * (n // 2 % 2)) * torch.exp(-((x - 40) ** 2 + (y - 80) ** 2) / (2 * 45.0 ** 2)).float()
    base = p + (1 - a) * (trees + (1 - cover) * backdrop(device, t))
    return base + glow * torch.tensor([1.0, 0.6, 0.2], device=device)[:, None, None] * (1 - base), cover, glow


@pytest.mark.xfail(strict=True, reason='the held light changes what the trees show under the moved reading by more '
                   'than a lighting field of 40 px cells removes, so their flat insides read as held: 568 to 1568 tree '
                   'pixels held a frame (a lighting field per reading, a 16 px field kept on the front, a match on '
                   'detail for the moved reading: none solved it without breaking another test or ep-a328)')
def test_trees_under_a_held_light_move_whole(device):
    """Dark trees slide under the light of a held fireball redrawn on twos: the light stays, the trees move whole
    (street-busy: the fir inside the fireball's glow torn, some of it held with the light while the rest moved)."""
    gen = torch.Generator().manual_seed(0)
    noisy = lambda image: ((image + CODE * torch.randn(3, *SIZE, generator=gen).to(device)).clamp(0, 1) * 65535)
    frames = torch.stack([noisy(lit_trees(device, n, n)[0]).round().to(torch.uint16) for n in range(14)])
    s = scene(device, [disc(40, 80, 16)], count=14)._replace(frames=frames)
    lay = layers.split(s.frames, s.tracks)
    for n in range(2, 12):
        _, cover, glow = lit_trees(device, n, n)
        inside = (cover > 0.5) & (distance(cover > 0.5) > 2) & (glow > 0.08) & (distance(s.alpha[n] > 0) > 4)
        assert int(((lay(n)[1].transmission.amax(0) < 0.5) & inside).sum()) <= 10, n


def test_a_back_pixel_completed_under_a_light_is_lit_as_the_frame_is_around_it(device):
    """A soft glow over the held disc and the sliding backdrop, on in frames 8 to 15 of 24 only: the plate holds the
    paint unlit, so what completes the back layer under the pieces of lit paint the frames hold must be shown under the
    light the frame itself has around, never as the plate has it (ep-a304, ep-a328: blue hairlines and cracks of unlit
    plate through trees under a fire and a green glow; in an episode's pieces ep-a304's stuck patch 88 of 100 and its
    strip 4.05% of 5, 67 and 2.5% with the light put back). Measured: px under the glow over 40 codes too dark in
    red, summed over the instants: 1033 without, 375 with."""
    y, x = pixels(device)
    p, a = cel(device, [disc(160, 80, 40)])
    glow = 0.6 * torch.exp(-((x - 215) ** 2 + (y - 80) ** 2) / (2 * 22.0 ** 2)).float()
    glow = glow * torch.tensor([1.0, 0.8, 0.5], device=device)[:, None, None]
    lit = lambda image: image + glow * (1 - image)
    gen = torch.Generator().manual_seed(0)
    noisy = lambda image: ((image + CODE * torch.randn(3, *SIZE, generator=gen).to(device)).clamp(0, 1) * 65535)
    plain = [p + (1 - a) * backdrop(device, n) for n in range(24)]
    frames = torch.stack([noisy(lit(b) if 8 <= n <= 15 else b).round().to(torch.uint16) for n, b in enumerate(plain)])
    s = scene(device, [disc(160, 80, 40)], count=24)._replace(frames=frames)
    lay = layers.split(s.frames, s.tracks)
    dark = [int((((lit(p + (1 - a) * backdrop(device, t)) - render.at(s.frames, s.tracks, n, t, lay))[0] > 40 * CODE)
                 & (glow[0] > 0.2)).sum()) for n in range(9, 15) for t in (n - 0.4, n + 0.4)]
    assert sum(dark) <= 600, str(dark)


def test_the_plate_is_relit_with_the_gain_the_frame_shows_and_only_under_a_light(device):
    """`_relit`: left of column 160 the frame shows its own back pixels, the plate under a light of gain 0.4 and 0.5 of
    colour (ep-a304's fire: gains of 0.03 to 0.6); right of it nothing is the frame's own. Within LIGHT px of the edge
    the plate comes back as that light shows it; farther no own pixel tells. A plate 12 codes off the frame is the
    plate's own error and no light (ep-a38: strip 0.89% to 1.11% when over two thresholds counted as one)."""
    y, x = pixels(device)
    plate, seen = backdrop(device, 0), x < 160
    lit, glows = layers._relit(plate, 0.5 + 0.4 * plate, seen, 5 * CODE)
    near = (x >= 160) & (x < 166)
    assert bool(glows[near].all()) and not bool(glows[x >= 170].any())
    assert float((lit - 0.5 - 0.4 * plate).abs().amax(0)[near].max()) < 6 * CODE
    assert not bool(layers._relit(plate, plate + 12 * CODE, seen, 5 * CODE)[1].any())


def test_a_drawing_whose_place_no_other_frame_shows_holds_at_its_last_frame_before_a_redraw(device):
    """A flat outlined drawing in frame 0 alone, redrawn at frame 1 as a wider one that covers its place in every frame
    after: no neighbour and no plate can tell it, so it keeps its source timing. Street-busy's bear at frame 0 was held
    by a vote of 50.5% front in the 47k px undecided region around it, and a change of a few hundred proofs elsewhere
    tore its face at 0.4 s (16% of it front). Measured: 78 px of the drawing off at 0.4 when the region votes."""
    gen = torch.Generator().manual_seed(0)
    first, wide = cel(device, [disc(110, 80, 34)], fill=(0.85, 0.75, 0.7)), cel(device, [box(66, 36, 154, 124)])
    frames = []
    for n in range(8):
        p, a = first if n == 0 else wide
        image = p + (1 - a[None]) * backdrop(device, n) + CODE * torch.randn(3, *SIZE, generator=gen).to(device)
        frames.append((image.clamp(0, 1) * 65535).round().to(torch.uint16))
    s = scene(device, count=8)._replace(frames=torch.stack(frames))
    inner = (first[1] >= 0.5) & (distance(first[1] >= 0.5) > 2)
    out = render.at(s.frames, s.tracks, 0, 0.4, layers.split(s.frames, s.tracks))
    assert int(((out - to_float(s.frames[0])).abs().amax(0)[inner] > 8 * CODE).sum()) <= 20


def test_the_old_edge_of_a_drawing_that_jumps_at_a_redraw_shows_in_no_output(device):
    """A soft-edged drawing held on threes that jumps 24 px at each redraw while the backdrop slides 28: the plate holds
    the drawing, so some frames label only part of it while their transmission, averaged over the hold, covers it. Such
    a frame counted as surely showing the backdrop there and gave the drawing's old edge to the band a jump uncovers, a
    light line for one output (ep-a518: a coat's rim on 1041 px over the shot, 49 with the frame's own transmission
    asked). Counted outside the drawing at n - 0.4 and n + 0.4: pixels over 8 codes off the truth that are not the
    frame's own either (a held pixel steps as the source does). Measured: 2702 from the labels alone, 629."""
    drawing = lambda n: soft(device, [box(200 - 24 * (n // 3), 30, 260 - 24 * (n // 3), 130)], 6, (0.8, 0.78, 0.7))
    gen = torch.Generator().manual_seed(0)
    frames = []
    for n in range(15):
        p, a = drawing(n)
        image = p + (1 - a) * backdrop(device, n) + CODE * torch.randn(3, *SIZE, generator=gen).to(device)
        frames.append((image.clamp(0, 1) * 65535).round().to(torch.uint16))
    s = scene(device, count=15)._replace(frames=torch.stack(frames))
    lay = layers.split(s.frames, s.tracks)
    ghosts = 0
    for n in range(2, 13):
        p, a = drawing(n)
        outs = [(render.at(s.frames, s.tracks, n, t, lay), p + (1 - a) * backdrop(device, t)) for t in (n - 0.4, n + 0.4)]
        ghosts += max(int((((out - truth).abs().amax(0) > 8 * CODE) & (a < 0.02)
                           & ((out - to_float(s.frames[n])).abs().amax(0) >= 2 * CODE)).sum()) for out, truth in outs)
    assert ghosts <= 1200, ghosts


def masks(device) -> list[torch.Tensor]:
    """Random masks of a few densities, blobs, and the degenerate ones: empty, full, one pixel at the border."""
    gen = torch.Generator().manual_seed(7)
    one = torch.zeros(9, 13, dtype=torch.bool)
    one[0, 12] = True
    out = [torch.zeros(9, 13, dtype=torch.bool), torch.ones(9, 13, dtype=torch.bool), one]
    out += [torch.rand(47, 61, generator=gen) < p for p in (0.05, 0.3, 0.5, 0.7)]
    out.append(F.interpolate(torch.rand(1, 1, 12, 20, generator=gen), (96, 160), mode='bicubic')[0, 0] > 0.55)
    return [m.to(device) for m in out]


def same_pieces(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two label maps cut the image into the same pieces: the same zeros, one label of each for the other."""
    pairs = np.unique(np.stack([a.ravel(), b.ravel()]), axis=1)
    return np.array_equal(a == 0, b == 0) and pairs.shape[1] == len(np.unique(a)) == len(np.unique(b))


def test_components_are_the_pieces_scipy_labels(device):
    for m in masks(device):
        for eight in (False, True):
            labels, count = layers.components(m, eight)
            want, many = ndimage.label(m.cpu().numpy(), np.ones((3, 3)) if eight else None)
            assert labels.device == m.device and count == many and same_pieces(labels.cpu().numpy(), want)


def test_a_held_speck_touching_moved_paint_by_a_corner_is_one_piece_with_it(device):
    z = torch.zeros(12, 12, dtype=torch.bool, device=device)
    held, moved = z.clone(), z.clone()
    held[2:4, 2:4] = True
    moved[4:8, 4:8] = True
    assert not layers._moving(held, moved, layers.Evidence(held, z, moved, z, z)).any()


def test_nearer_compares_exact_distances_and_a_tie_is_not_nearer(device):
    gen = torch.Generator().manual_seed(3)
    h, w = 23, 31
    y, x = np.indices((h, w))

    def far(m: np.ndarray) -> np.ndarray:
        fy, fx = np.nonzero(m)
        return ((y[..., None] - fy) ** 2 + (x[..., None] - fx) ** 2).min(-1) if len(fy) else np.full((h, w), np.inf)
    mirror = torch.zeros(h, w, dtype=torch.bool)
    mirror[5, 3] = True
    cases = [(torch.rand(h, w, generator=gen) < p, torch.rand(h, w, generator=gen) < q)
             for p, q in ((0.02, 0.02), (0.1, 0.01), (0.3, 0.3))]
    cases += [(mirror, mirror.flip(1)), (mirror, torch.zeros_like(mirror)), (torch.zeros_like(mirror), mirror)]
    for a, b in cases:
        got = layers.nearer(a.to(device), b.to(device))
        assert got.device.type == torch.device(device).type
        assert np.array_equal(got.cpu().numpy(), far(a.numpy()) < far(b.numpy()))


def test_nearest_is_the_label_scipy_finds_within_reach_ties_included(device):
    tie = torch.zeros(9, 13, dtype=torch.int32)
    tie[:4, :6], tie[:4, 7:], tie[5:, :6], tie[5:, 7:] = 1, 2, 3, 4
    diagonal = torch.zeros(5, 5, dtype=torch.int32)
    diagonal[0, 2], diagonal[2, 0] = 1, 2
    maps = [layers.components(m)[0] for m in masks(device)] + [tie.to(device), diagonal.to(device)]
    for labels in maps:
        lab = labels.cpu().numpy()
        want = np.zeros_like(lab)
        if lab.any():
            gap, (iy, ix) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
            want = np.where(gap <= layers.REACH, lab[iy, ix], 0)
        assert np.array_equal(layers.nearest(labels, layers.REACH).cpu().numpy(), want)


def test_layers_made_with_threads_are_the_layers_made_in_turn(device, monkeypatch):
    s = scene(device, [disc(160, 80, 40), box(30, 20, 90, 60)], moves=lambda n: (0.0, 3.0 * (n // 3)), count=8)
    together = run(s)
    monkeypatch.setattr(layers, 'THREADS', 1)
    for a, b in zip(together, run(s)):
        assert all(torch.equal(x.colour, y.colour) and torch.equal(x.transmission, y.transmission) for x, y in zip(a, b))


def test_the_distances_to_held_and_moved_paint_are_let_go_after_the_rounds(device, monkeypatch):
    """Kept to the end of the build, they added 0.28 GiB to ep-a38's peak on the card (7.25 against 6.97 GiB)."""
    made, plain, links = [], layers.nearer, layers._links

    def kept(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        made.append(weakref.ref(out := plain(a, b)))
        return out

    def gone(*args):
        assert made and all(r() is None for r in made)
        return links(*args)
    monkeypatch.setattr(layers, 'nearer', kept)
    monkeypatch.setattr(layers, '_links', gone)
    run(scene(device, [disc(160, 80, 40)], count=8))
