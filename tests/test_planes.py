import math
from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F
from scipy import ndimage

from cadence import evaluate
from cadence import geometry as g
from cadence import planes, plates, render, synth
from cadence import tracks as tracks_
from cadence.model import Track

SIZE = (96, 144)
COUNT = 18
HELD = [n for n in range(COUNT) if n % 6 == 3]
USE = [n for n in range(COUNT) if n not in HELD]
CODE = 1 / 255


class Scene(NamedTuple):
    frames: torch.Tensor
    clean: torch.Tensor
    snow: torch.Tensor
    tracks: list
    transmission: torch.Tensor
    flakes: torch.Tensor
    at: object


def texture(u, v, seed):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for c in range(3):
        value = torch.full_like(u, 0.3 + 0.4 * float(torch.rand(1, generator=gen)))
        for _ in range(6):
            f = 1 / (5 + 11 * float(torch.rand(1, generator=gen)))
            a = 2 * math.pi * float(torch.rand(1, generator=gen))
            p = 2 * math.pi * float(torch.rand(1, generator=gen))
            value = value + 0.05 * torch.cos(2 * math.pi * f * (u * math.cos(a) + v * math.sin(a)) + p)
        out.append(value)
    return torch.stack(out).float()


def shapes(u, v, seed, soft):
    """Soft edged vertical bars and discs, opacity in [0, 1]."""
    gen = torch.Generator().manual_seed(seed)
    alpha = torch.zeros_like(u)
    for k in range(5):
        x = -60 + 70 * k + 30 * float(torch.rand(1, generator=gen))
        half = 5 + 6 * float(torch.rand(1, generator=gen))
        d = half - (u - x).abs()
        if k % 2:
            d = torch.minimum(d, 14 - ((u - x) ** 2 + (v - 40 - 20 * float(torch.rand(1, generator=gen))) ** 2).sqrt())
        x_ = (d / soft + 0.5).clamp(0, 1)
        alpha = torch.maximum(alpha, x_ * x_ * (3 - 2 * x_))
    return alpha.float()[None]


def draw(speeds, device, snow=0, seed=0, soft=(4.0, 2.0), flake=(1.8, 1.0), rest=None, alphas={}):
    """Frames of planes back to front sliding at `speeds` (px a frame), each plane's content drawn exactly at its
    position; plane `rest[0]` comes to rest at frame `rest[1]`, plane k's opacity is `alphas[k](u, v)` when given.
    Particles on ones over everything when `snow` (radius and soft rim `flake`), and grain. `at(t)` is the clean
    composite and the planes' transmissions at any time."""
    h, w = SIZE
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float64, device=device),
                          torch.arange(w, dtype=torch.float64, device=device), indexing='ij')
    gen = torch.Generator(device=device).manual_seed(seed)
    moved = lambda k, t: min(t, rest[1]) if rest and rest[0] == k else t

    def at(t):
        image, ts = None, []
        for k, (sx, sy) in enumerate(speeds):
            u, v = x - sx * moved(k, t), y - sy * moved(k, t)
            colour = texture(u, v, 10 + k)
            alpha = torch.ones_like(colour[:1]) if k == 0 else shapes(u, v, 20 + k, soft[k - 1])
            alpha = alphas[k](u, v) if k in alphas else alpha
            image = alpha * colour if image is None else alpha * colour + (1 - alpha) * image
            ts.append(1 - alpha)
        return image, torch.stack(ts)

    clean, trans = map(torch.stack, zip(*[at(n) for n in range(COUNT)]))
    flakes = []
    for n in range(COUNT):
        mask = torch.zeros(h, w, device=device)
        for _ in range(snow):
            cx, cy = float(torch.rand(1, generator=gen, device=device)) * w, float(torch.rand(1, generator=gen, device=device)) * h
            mask = torch.maximum(mask, ((flake[0] - ((x - cx) ** 2 + (y - cy) ** 2).sqrt()) / flake[1]).clamp(0, 1).float())
        flakes.append(0.85 * mask)
    flakes = torch.stack(flakes)
    snowy = flakes[:, None] * 0.95 + (1 - flakes[:, None]) * clean
    noise = CODE * torch.randn(snowy.shape, generator=gen, device=device)
    tracks = [Track(torch.stack([g.translation(sx * moved(k, n), sy * moved(k, n), device) for n in range(COUNT)]),
                    'translation', SIZE, 0.5) for k, (sx, sy) in enumerate(speeds)]
    return Scene((snowy + noise).clamp(0, 1), clean, flakes > 0.05, tracks, trans, flakes, at)


THREE = ((-0.7, 0.11), (-2.3, 0.11), (-4.9, 0.11))


@pytest.fixture(scope='module')
def two(device):
    scene = draw(((-0.8, 0.13), (-3.7, 0.13)), device, soft=(9.0,))
    return scene, planes.solve(scene.frames, scene.tracks, USE)


@pytest.fixture(scope='module')
def three(device):
    scene = draw(THREE, device, snow=25)
    unseen = scene.frames.clone()
    unseen[HELD] = torch.nan
    return scene, planes.solve(unseen, scene.tracks, USE)


def predicted(scene, solved, n):
    return planes.view(solved, scene.tracks, [t.matrices[n] for t in scene.tracks], SIZE)


def transmission_error(scene, solved, k, band=False):
    errors = []
    for n in range(COUNT):
        shown = {i: t for i, _, t in planes._shown(solved, scene.tracks, [t.matrices[n] for t in scene.tracks], SIZE)}
        truth = scene.transmission[n, k]
        where = ((truth > 0.02) & (truth < 0.98)) if band else torch.ones_like(truth, dtype=torch.bool)
        errors.append((shown[k] - truth).abs()[where].mean())
    return float(torch.stack(errors).mean())


def test_two_planes_with_soft_edges_are_recovered(two):
    scene, solved = two
    assert solved.order == [0, 1]
    assert transmission_error(scene, solved, 1) < 0.02
    assert transmission_error(scene, solved, 1, band=True) < 0.03


def test_three_planes_with_snow_are_recovered(three):
    scene, solved = three
    assert solved.order == [0, 1, 2]
    for k in (1, 2):
        assert transmission_error(scene, solved, k) < 0.03
        assert transmission_error(scene, solved, k, band=True) < 0.04


def test_the_fit_never_reads_a_held_out_frame(three):
    _, solved = three
    assert all(torch.isfinite(x).all() for x in solved.colour + solved.transmission)


def test_held_out_frames_are_predicted_far_better_than_the_moved_previous_frame(three):
    scene, solved = three
    for n in HELD:
        ours = (predicted(scene, solved, n) - scene.clean[n]).abs().amax(0)[8:-8, 8:-8]
        back = scene.tracks[0]
        control, _ = g.warp(scene.frames[n - 1], back.matrices[n - 1] @ torch.linalg.inv(back.matrices[n]))
        control = (control - scene.clean[n]).abs().amax(0)[8:-8, 8:-8]
        assert (ours > 4 * CODE).float().mean() < 0.01
        assert (ours > 12 * CODE).float().mean() < 0.002
        assert (control > 12 * CODE).float().mean() > 0.2


def test_the_snow_stays_out_of_the_plates(three):
    scene, solved = three
    for n in (4, 7, 11):
        flakes = scene.snow[n]
        assert (scene.frames[n] - scene.clean[n]).abs().amax(0)[flakes].mean() > 40 * CODE
        assert (predicted(scene, solved, n) - scene.clean[n]).abs().amax(0)[flakes].mean() < 2 * CODE


def recomposed(layers):
    image = None
    for layer in layers:
        image = layer.colour if image is None else layer.colour + layer.transmission * image
    return image


def test_the_layers_recompose_each_frame_exactly(three):
    scene, solved = three
    split = planes.layers(scene.frames, scene.tracks, solved)
    for n in (0, 3, 10, COUNT - 1):
        layers = split(n)
        assert [l.track for l in layers] == solved.order
        assert all(l.colour.shape == (3, *SIZE) and l.transmission.shape == (3, *SIZE) for l in layers)
        assert (recomposed(layers) - scene.frames[n]).abs().max() < 1e-5


def test_a_pixel_showing_one_plane_alone_carries_the_source_pixel(three):
    scene, solved = three
    split = planes.layers(scene.frames, scene.tracks, solved)
    for n in (2, 9):
        layers = split(n)
        front = layers[-1].transmission[0] == 0
        assert front.float().mean() > 0.05
        assert (layers[-1].colour[:, front] - scene.frames[n][:, front]).abs().max() < 1e-6
        back = (layers[1].transmission[0] > 1 - 1e-6) & (layers[2].transmission[0] > 1 - 1e-6)
        assert back.float().mean() > 0.05
        assert (layers[0].colour[:, back] - scene.frames[n][:, back]).abs().max() < 1e-6


def painted(scene, alphas):
    """The true plates of a `draw` scene whose plane k has opacity `alphas[k](u, v)`."""
    colour, transmission, origin = [], [], []
    for k, track in enumerate(scene.tracks):
        o, (hp, wp) = plates.extent(track)
        v, u = torch.meshgrid(torch.arange(hp, dtype=torch.float64, device=track.matrices.device) + o[1],
                              torch.arange(wp, dtype=torch.float64, device=track.matrices.device) + o[0], indexing='ij')
        alpha = alphas[k](u, v)
        colour.append(alpha * texture(u, v, 10 + k))
        transmission.append(1 - alpha)
        origin.append(o)
    return planes.Planes(list(range(len(colour))), colour, transmission, origin)


def blank(solved, device):
    """`solved` with the blank plate of a track that never moves after its own."""
    return planes.Planes(solved.order, solved.colour + [torch.zeros(3, 1, 1, device=device)],
                         solved.transmission + [torch.ones(1, 1, 1, device=device)], solved.origin + [(0.0, 0.0)])


@pytest.mark.parametrize('snow, flake, wrong, held, over', [
    (0, (2.5, 1.0), 0.3, False, 0.02), (40, (2.5, 1.0), 0.0, True, 0.02), (40, (2.5, 1.0), 0.0, False, 0.02),
    (6, (10.0, 10.0), 0.0, True, 0.001)])
def test_paint_a_fast_plane_hid_comes_from_the_frames_that_show_it_never_their_particles(device, snow, flake, wrong,
                                                                                        held, over):
    scene = draw(((-2.5, 0.1), (-12.0, 0.1)), device, snow=snow, soft=(1.0,), flake=flake)
    solved = painted(scene, [lambda u, v: torch.ones_like(u).float()[None], lambda u, v: shapes(u, v, 21, 1.0)])
    solved.colour[0] = (solved.colour[0] + wrong).clamp(0, 1)
    tracks = scene.tracks + [still(device)] * held
    split = planes.layers(scene.frames, tracks, blank(solved, device))
    e = []
    for n in range(2, COUNT - 2):
        for t in (n - 0.4, n + 0.4):
            clean, ts = scene.at(t)
            strip = (scene.transmission[n, 1, 0] < 0.02) & (-F.max_pool2d(-(ts[1] > 0.98).float(), 3, 1, 1)[0] > 0.5)
            strip &= F.max_pool2d(scene.snow[n][None, None].float(), 15, 1, 7)[0, 0] == 0
            e.append((output(scene.frames, tracks, split, t) - clean).abs().amax(0)[strip])
    e = torch.cat(e)
    assert len(e) > 3000
    assert e.mean() < 3 * CODE and (e > 24 * CODE).float().mean() < over


def test_a_large_soft_glow_keeps_source_timing_while_the_edges_under_it_move_on(device):
    scene = draw(((-0.7, 0.11), (-3.1, 0.11)), device, soft=(2.0,))
    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device), torch.arange(SIZE[1], device=device), indexing='ij')
    glows = torch.stack([0.3 * (n % 3 == 1) * torch.exp(-((x - 64.0) ** 2 + (y - 48.0) ** 2) / (2 * 12.0 ** 2)) for n in range(COUNT)])
    frames = (scene.frames + glows[:, None]).clamp(0, 1)
    tracks = scene.tracks + [still(device)]
    solved = painted(scene, [lambda u, v: torch.ones_like(u).float()[None], lambda u, v: shapes(u, v, 21, 2.0)])
    split = planes.layers(frames, tracks, blank(solved, device))
    e, held = [], []
    for n in range(2, COUNT - 2):
        for t in (n - 0.4, n + 0.4):
            expect = scene.at(t)[0] + glows[n]
            inside = glows[n - n % 3 + 1] > 0.05
            e.append((output(frames, tracks, split, t) - expect).abs().amax(0)[inside])
            held.append((frames[n] - expect).abs().amax(0)[inside])
    e, held = torch.cat(e), torch.cat(held)
    assert held.mean() > 6 * CODE and (held > 12 * CODE).float().mean() > 0.2
    assert e.mean() < 2 * CODE and (e > 12 * CODE).float().mean() < 0.01


def test_two_fits_of_one_shot_give_the_same_plates_and_outputs(two, device):
    scene, solved = two
    again = planes.solve(scene.frames, scene.tracks, USE)
    assert all(torch.equal(a, b) for a, b in zip(solved.colour + solved.transmission, again.colour + again.transmission))
    tracks = scene.tracks + [still(device)]
    first, second = (planes.layers(scene.frames, tracks, blank(s, device)) for s in (solved, again))
    assert all(torch.equal(output(scene.frames, tracks, first, t), output(scene.frames, tracks, second, t)) for t in (4.4, 9.6))


def test_a_crop_past_the_plate_repeats_its_edge(device):
    x = torch.rand(4, 20, 30, device=device)
    boxes = [(-5, -3, 12, 9), (25, 15, 10, 8), (3, 4, 10, 10), (40, -9, 6, 5)]
    for (x0, y0, w, h), crop in zip(boxes, planes._crops(x, boxes)):
        rows, columns = torch.arange(y0, y0 + h).clamp(0, 19), torch.arange(x0, x0 + w).clamp(0, 29)
        assert torch.equal(crop, x[:, rows[:, None].to(device), columns.to(device)])


def test_a_frames_layers_do_not_depend_on_what_was_kept_or_asked_before(three, device, monkeypatch):
    scene, solved = three
    tracks = scene.tracks + [still(device)]
    every = planes.layers(scene.frames, tracks, solved)
    expect = {n: every(n) for n in range(COUNT)}
    monkeypatch.setattr(planes, 'DECISIONS', 1)
    few = planes.layers(scene.frames, tracks, solved)
    for n in (9, 0, 17, 3, 12, 5, 9, 16):
        assert all(torch.equal(a.colour, b.colour) and torch.equal(a.transmission, b.transmission)
                   for a, b in zip(few(n), expect[n]))


def test_the_wrong_depth_order_fits_worse(two, device):
    scene, solved = two
    wrong = planes.solve(scene.frames, scene.tracks, USE, order=[1, 0])

    def held_error(s):
        return sum(float((predicted(scene, s, n) - scene.clean[n]).abs().mean()) for n in HELD)

    assert held_error(wrong) > 3 * held_error(solved)


def test_the_depth_order_comes_from_the_frames_not_the_speeds(device):
    scene = draw(((-0.7, 0.11), (-4.4, 0.11), (-1.9, 0.11)), device)
    assert planes._guess(scene.tracks) == [0, 2, 1]
    assert planes.solve(scene.frames, scene.tracks, USE).order == [0, 1, 2]


def test_a_slow_front_over_a_fast_back_is_put_in_front(device):
    scene = draw(((-3.7, 0.13), (-0.8, 0.13)), device, soft=(9.0,))
    assert planes._guess(scene.tracks) == [1, 0]
    assert planes.solve(scene.frames, scene.tracks, USE).order == [0, 1]


def test_a_fast_plane_that_comes_to_rest_is_put_in_front_of_one_faster_on_average(device):
    holes = lambda u, v: 1 - shapes(u, v, 21, 3.0)
    trunk = lambda u, v: ((16 - (u - 120).abs()) / 4 + 0.5).clamp(0, 1).float()[None]
    scene = draw(((-0.6, 0.1), (-3.0, 0.1), (-8.0, 0.1)), device, snow=25, rest=(2, 5), alphas={1: holes, 2: trunk})
    assert planes._guess(scene.tracks) == [0, 2, 1]
    assert planes.solve(scene.frames, scene.tracks, USE).order == [0, 1, 2]


def test_an_order_the_votes_propose_is_kept_only_when_it_fits_better(two, device, monkeypatch):
    scene, _ = two
    monkeypatch.setattr(planes, '_votes', lambda *_: torch.tensor([[0.0, 1.0], [0.0, 0.0]], device=device))
    assert planes._ordered(planes._votes(), [0, 1]) == [1, 0]
    assert planes.solve(scene.frames, scene.tracks, USE).order == [0, 1]


def test_view_reads_each_plate_at_its_origin_as_the_reference_warp_does(device):
    gen = torch.Generator(device=device).manual_seed(5)
    smooth = lambda c: F.avg_pool2d(torch.rand((1, c, 70, 110), generator=gen, device=device), 9, 1, 4)[0]
    t = 0.1 + 0.8 * smooth(1)
    colour = [smooth(3), (0.2 + 0.6 * smooth(3)) * (1 - t)]
    transmission = [torch.zeros_like(t), t]
    solved = planes.Planes([0, 1], colour, transmission, [(-6.0, -4.0), (-9.0, -5.0)])
    size = (48, 80)
    for m in (g.translation(2.3, -1.6, device), g.about(g.similarity(1.03, 0.04, 1.2, -0.7, device), 40, 24)):
        matrices = [m, g.translation(-0.6, 0.4, device) @ m]
        expect = None
        for k in (0, 1):
            v, _ = g.warp(torch.cat([colour[k], transmission[k]]), plates.off(solved.origin[k], matrices[k]), size)
            expect = v[:3] if expect is None else v[:3] + v[3:] * expect
        assert (planes.view(solved, [], matrices, size) - expect).abs().max() < 1e-5


def test_coarse_plates_land_where_the_finer_level_reads_them(device):
    track = Track(torch.stack([g.translation(-3.3 * n, 0.4 * n, device) for n in range(5)]), 'translation', (64, 96))

    def plate(f):
        (ox, oy), shape = plates.extent(planes._scaled(track, f))
        v, u = torch.meshgrid(torch.arange(shape[0], dtype=torch.float64) + oy,
                              torch.arange(shape[1], dtype=torch.float64) + ox, indexing='ij')
        u, v = f * u + (f - 1) / 2, f * v + (f - 1) / 2
        return (ox, oy), shape, (0.2 + 0.004 * u + 0.003 * v).float().to(device)

    (coarse_origin, _, coarse), (fine_origin, shape, fine) = plate(2), plate(1)
    z = planes._logit(coarse)[None].expand(4, -1, -1)
    up = planes._upsampled({0: z}, {0: coarse_origin}, {0: fine_origin}, {0: shape}, 2)[0]
    assert (torch.sigmoid(up) - fine)[:, 3:-3, 3:-3].abs().max() < 1e-4


def still(device, count=COUNT, size=SIZE):
    return Track(torch.eye(3, dtype=torch.float64, device=device).repeat(count, 1, 1), 'identity', size, 0.0)


def output(frames, tracks, split, t):
    return render.at(frames, tracks, render.nearest(t, len(frames)), t, split)


def kept(split, n):
    return 1 - split(n)[-1].transmission[0]


def test_the_front_planes_of_the_synthetic_multiplane_shot_are_recovered_and_its_snow_keeps_source_timing(device):
    size = (270, 480)
    shot = synth.make('multiplane', size, 24, 0, device)
    solved = planes.solve(shot.frames, shot.tracks, [n for n in range(24) if n % 6 != 3])
    assert solved.order == [0, 1, 2]
    assert solved.transmission[3].shape[-2:] == (1, 1) and float(solved.transmission[3].min()) == 1.0
    error = 0.0
    for n in range(24):
        shown = {k: t for k, _, t in planes._shown(solved, shot.tracks, [t.matrices[n] for t in shot.tracks], size)}
        error += float((shown[2] - shot.layers(n)[2].transmission[:1]).abs().mean()) / 24
    assert error < 0.01
    over = {}
    for name, tracks in (('still', shot.tracks), ('none', shot.tracks[:3])):
        split = planes.layers(shot.frames, tracks, solved)
        between = [(k, t) for k, t in enumerate(shot.times.tolist()) if t != round(t)][::3]
        over[name] = sum(float(((output(shot.frames, tracks, split, t) - shot.truth[k] / 65535).abs().amax(0) > 12 * CODE)
                               .float().mean()) for k, t in between) / len(between)
    assert over['still'] < 0.002
    assert over['none'] > 3 * over['still']


def test_with_a_still_track_the_layers_still_recompose_each_frame_exactly(three, device):
    scene, solved = three
    tracks = scene.tracks + [still(device)]
    split = planes.layers(scene.frames, tracks, solved)
    for n in (0, 3, 10, COUNT - 1):
        layers = split(n)
        assert [l.track for l in layers] == solved.order + [3]
        assert (recomposed(layers) - scene.frames[n]).abs().max() < 1e-5


def test_particles_in_front_of_a_fast_plane_hold_their_place_inside_a_source_frame(three, device):
    scene, solved = three
    errors = {}
    for name, tracks in (('still', scene.tracks + [still(device)]), ('none', scene.tracks)):
        split = planes.layers(scene.frames, tracks, solved)
        e = []
        for n in range(1, COUNT - 1):
            flakes = scene.snow[n] & (scene.transmission[n, 2, 0] < 0.02)
            e.append((output(scene.frames, tracks, split, n + 0.4) - scene.frames[n]).abs().amax(0)[flakes])
        errors[name] = torch.cat(e)
    assert len(errors['still']) > 100
    assert errors["still"].mean() < 12 * CODE
    assert errors["none"].mean() > 3 * errors["still"].mean()


def test_one_moving_plane_under_particles_solves_with_the_still_track(device):
    scene = draw(((-3.1, 0.13),), device, snow=25)
    tracks = scene.tracks + [still(device)]
    solved = planes.solve(scene.frames, tracks, USE)
    assert solved.order == [0]
    split = planes.layers(scene.frames, tracks, solved)
    inner = torch.zeros(SIZE, dtype=torch.bool, device=device)
    inner[8:-8, 8:-8] = True
    held, moved = [], []
    for n in range(1, COUNT - 1):
        assert (recomposed(split(n)) - scene.frames[n]).abs().max() < 1e-5
        flakes = F.max_pool2d(scene.snow[n][None, None].float(), 5, 1, 2)[0, 0] > 0
        out = output(scene.frames, tracks, split, n + 0.4)
        held.append((out - scene.frames[n]).abs().amax(0)[scene.snow[n]])
        expect, _ = g.warp(scene.clean[n], g.translation(3.1 * 0.4, -0.13 * 0.4, device))
        moved.append((out - expect).abs().amax(0)[inner & ~flakes])
    assert torch.cat(held).mean() < 12 * CODE
    assert torch.cat(moved).mean() < 3 * CODE


def test_large_soft_particles_are_kept_whole_between_frames(device):
    scene = draw(((-0.7, 0.11), (-2.3, 0.11), (-6.1, 0.11)), device, snow=6, flake=(8.0, 5.0))
    tracks = scene.tracks + [still(device)]
    split = planes.layers(scene.frames, tracks, planes.solve(scene.frames, tracks, USE))
    worst = []
    for n in range(1, COUNT - 1):
        alpha = scene.flakes[n]
        pieces, count = ndimage.label((alpha > 0.05).cpu().numpy())
        pieces = torch.from_numpy(pieces).to(device)
        for t in (n - 0.4, n + 0.4):
            held = alpha * 0.95 + (1 - alpha) * scene.at(t)[0]
            e = (output(scene.frames, tracks, split, t) - held).abs().amax(0)
            for k in range(1, count + 1):
                ys, xs = torch.nonzero(pieces == k, as_tuple=True)
                if min(ys.min(), xs.min()) >= 8 and ys.max() < SIZE[0] - 8 and xs.max() < SIZE[1] - 8:
                    worst.append(float(e[(pieces == k) & (alpha > 0.6)].max()))
    assert len(worst) > 50
    assert max(worst) < 80 * CODE and sum(worst) / len(worst) < 20 * CODE


def moves_by(after, before, mask, candidates):
    """The candidate motion (dx, dy) under which `before` moved predicts `after` best on `mask`: a motion check that
    needs no model."""
    errors = [float((after - g.warp(before, g.translation(-dx, -dy, before.device))[0]).abs().amax(0)[mask].mean())
              for dx, dy in candidates]
    return candidates[errors.index(min(errors))]


def test_a_plane_whose_track_is_withheld_keeps_source_timing(device):
    speeds = ((-0.6, 0.12), (-4.4, 0.12), (-2.0, 0.12))
    scene = draw(speeds, device)
    candidates = [(0.0, 0.0)] + [(0.4 * sx, 0.4 * sy) for sx, sy in speeds]
    inner = torch.zeros(SIZE, dtype=torch.bool, device=device)
    inner[8:-8, 8:-8] = True
    for name, tracks in (('still', scene.tracks[1:] + [still(device)]), ('none', scene.tracks[1:])):
        solved = planes.solve(scene.frames, tracks, USE)
        split = planes.layers(scene.frames, tracks, solved)
        for n in (4, 8, 13):
            moved = output(scene.frames, tracks, split, n + 0.4)
            alone = (scene.transmission[n, 1, 0] > 0.98) & (scene.transmission[n, 2, 0] > 0.98) & inner
            front = (scene.transmission[n, 2, 0] < 0.02) & inner
            assert alone.float().mean() > 0.1 and front.float().mean() > 0.1
            assert moves_by(moved, scene.frames[n], front, candidates) == candidates[3]
            repetition = (moved - scene.frames[n]).abs().amax(0)[alone]
            if name == 'still':
                assert moves_by(moved, scene.frames[n], alone, candidates) == (0.0, 0.0)
                assert repetition.mean() < 2 * CODE and (repetition > 12 * CODE).float().mean() < 0.01
            else:
                assert moves_by(moved, scene.frames[n], alone, candidates) != (0.0, 0.0)
                assert repetition.mean() > 4 * CODE


def test_grain_moves_with_its_plane_and_the_still_layer_takes_little_without_particles(two, device):
    scene, solved = two
    tracks = scene.tracks + [still(device)]
    split = planes.layers(scene.frames, tracks, solved)
    share = sum(float(kept(split, n).mean()) for n in range(COUNT)) / COUNT
    assert share < 0.005
    for n in (2, 9):
        layers = split(n)
        moving = (kept(split, n) == 0) & (layers[-1].colour.abs().amax(0) == 0)
        for layer, alone in ((layers[1], layers[1].transmission[0] == 0), (layers[0], layers[1].transmission[0] == 1)):
            assert (alone & moving).float().mean() > 0.02
            assert (layer.colour[:, alone & moving] - scene.frames[n][:, alone & moving]).abs().max() < 1e-6


def zooming(device):
    """Three plates zooming about different points at different rates, stepping together on threes (the frames of a
    hold, grain included, are exact copies): the frames, the tracks and the plates."""
    gen = torch.Generator(device=device).manual_seed(3)
    centres = [3 * (n // 3) + 1 for n in range(COUNT)]
    tracks, colours, transmissions, origins = [], [], [], []
    for k, (rate, cx, cy) in enumerate(((1.004, 60.0, 40.0), (1.012, 85.0, 52.0), (1.024, 70.0, 45.0))):
        track = Track(torch.stack([g.about(g.similarity(rate ** c, 0.0, 0.0, 0.0, device), cx, cy) for c in centres]),
                      'similarity', SIZE, 0.5)
        origin, (hp, wp) = plates.extent(track)
        v, u = torch.meshgrid(torch.arange(hp, dtype=torch.float64, device=device) + origin[1],
                              torch.arange(wp, dtype=torch.float64, device=device) + origin[0], indexing='ij')
        alpha = torch.ones((1, hp, wp), device=device) if k == 0 else shapes(u, v, 20 + k, 3.0)
        tracks.append(track)
        colours.append(alpha * texture(u, v, 10 + k))
        transmissions.append(1 - alpha)
        origins.append(origin)
    truth = planes.Planes([0, 1, 2], colours, transmissions, origins)
    grain = CODE * torch.randn((COUNT // 3 + 1, 3, *SIZE), generator=gen, device=device)
    frames = torch.stack([planes.view(truth, tracks, [t.matrices[n] for t in tracks], SIZE) + grain[n // 3] for n in range(COUNT)])
    return frames.clamp(0, 1), tracks, truth


def test_planes_that_zoom_on_steps_solve_and_step_together(device):
    frames, tracks, truth = zooming(device)
    assert all(len(tracks_.runs(t)) == COUNT // 3 for t in tracks)
    solved = planes.solve(frames, tracks, USE)
    with_still = tracks + [still(device)]
    split = planes.layers(frames, with_still, solved)
    for t in render.times(COUNT)[1:-2]:
        expect = planes.view(truth, tracks, [tracks_.sample(track, t) for track in tracks], SIZE)
        e = (output(frames, with_still, split, t) - expect).abs().amax(0)[8:-8, 8:-8]
        assert (e > 12 * CODE).float().mean() < 0.01, t
        n = render.nearest(t, COUNT)
        other = n + 1 if n % 3 < 2 else n - 1
        assert torch.equal(render.at(frames, with_still, n, t, split), render.at(frames, with_still, other, t, split))


def defocused(centre, half, soft):
    """Opacity of an opaque bar about `centre`, `half` px each side, its rim falling off smoothly over `soft` px."""
    def alpha(u, v):
        x = ((half - (u - centre).abs()) / soft + 0.5).clamp(0, 1)
        return (x * x * (3 - 2 * x)).float()[None]
    return alpha


@pytest.mark.parametrize('enters', [False, True])
def test_a_plane_that_leaves_or_enters_the_frame_keeps_its_soft_rim_though_its_track_rests_beyond(device, enters):
    scene = draw(((-0.8, 0.1), (-20.0, 0.1)), device, alphas={1: defocused(80, 30, 8)})
    matrices = scene.tracks[1].matrices.clone()
    matrices[6:] = matrices[5]
    at = (lambda n: COUNT - 1 - n) if enters else (lambda n: n)
    turn = torch.tensor([at(n) for n in range(COUNT)], device=device)
    frames = scene.frames[turn]
    tracks = [t._replace(matrices=m[turn]) for t, m in ((scene.tracks[0], scene.tracks[0].matrices), (scene.tracks[1], matrices))]
    tracks.append(still(device))
    solved = planes.solve(frames, tracks, [at(n) for n in USE])
    rim = []
    for n in range(6):
        shown = {k: t for k, _, t in planes._shown(solved, tracks, [t.matrices[at(n)] for t in tracks], SIZE)}
        truth = scene.transmission[n, 1]
        rim.append((shown[1] - truth).abs()[(truth > 0.02) & (truth < 0.98)])
    assert float(torch.cat(rim).mean()) < 0.05
    split = planes.layers(frames, tracks, solved)
    edge, gone = [], []
    for n in list(range(1, 5)) + list(range(7, COUNT - 1)):
        for t in (n - 0.4, n + 0.4):
            clean, ts = scene.at(t)
            e = (output(frames, tracks, split, at(t)) - clean).abs().amax(0)
            if n < 5:
                edge.append(e[F.max_pool2d(((ts[1] > 0.02) & (ts[1] < 0.98)).float()[None], 5, 1, 2)[0, 0] > 0])
            else:
                gone.append(e[:, :24].flatten())
    edge, gone = torch.cat(edge), torch.cat(gone)
    assert edge.mean() < 4 * CODE and (edge > 12 * CODE).float().mean() < 0.1
    assert gone.mean() < 2 * CODE


def test_a_painting_is_read_from_the_frames_its_track_moves_through_not_from_a_rest_after(device):
    matrices = torch.stack([g.translation(-20.0 * min(n, 5), 0.0, device) for n in range(COUNT)])
    track = Track(matrices, 'translation', SIZE)
    frames = torch.full((COUNT, 3, *SIZE), 0.2, device=device)
    frames[6:] = 0.7
    mode = planes._median(frames, None, track, list(range(COUNT)), *plates.extent(track))
    assert float((mode[:3] - 0.2).abs()[:, mode[3] > 0.5].max()) < 1e-6


def test_paint_that_provably_moves_with_its_plane_is_never_held_with_a_particle_beside_it(device):
    scene = draw(((-6.2, 0.13),), device)
    solved = painted(scene, [lambda u, v: torch.ones_like(u).float()[None]])
    off = (solved.colour[0] - 0.1).clamp(min=0)
    patch = torch.zeros_like(off[:1], dtype=torch.bool)
    (ox, oy), n = solved.origin[0], 9
    x0 = 75 - round(float(scene.tracks[0].matrices[n][0, 2])) - round(ox)
    y0 = 40 - round(float(scene.tracks[0].matrices[n][1, 2])) - round(oy)
    patch[:, y0:y0 + 10, x0:x0 + 6] = True
    solved = solved._replace(colour=[torch.where(patch, off, solved.colour[0])])
    frames = scene.frames.clone()
    frames[n, :, 40:50, 60:75] += 0.3
    tracks = scene.tracks + [still(device)]
    split = planes.layers(frames, tracks, blank(solved, device))
    assert float(kept(split, n)[40:50, 62:73].mean()) > 0.9
    tau = evaluate.noise(frames, tracks)
    moving = evaluate.follows(frames, tracks, n, tau)
    assert int(moving[0][40:50, 75:81].sum()) > 20
    for t in (n - 0.4, n + 0.4):
        stuck = evaluate.stuck(output(frames, tracks, split, t), frames, tracks, n, t, tau, moving)
        assert int(stuck[38:52, 72:84].sum()) == 0


def test_the_fit_does_not_depend_on_how_small_its_gradients_are_as_on_large_frames(two, monkeypatch):
    scene, solved = two
    loss = planes._loss
    monkeypatch.setattr(planes, '_loss', lambda image, truth: 1e-4 * loss(image, truth))
    monkeypatch.setattr(planes, 'PULL', 1e-4 * planes.PULL)
    small = planes.solve(scene.frames, scene.tracks, USE)
    assert float((small.transmission[1] - solved.transmission[1]).abs().mean()) < 0.002


def credits(device, speed=-0.8, fade=False, redraw=False):
    """A textured painting sliding `speed` px a frame (and 0.1 down) under still white strokes like a line of text and,
    with `redraw`, a flat disc with a dark rim redrawn on threes (4 px up or down at each redraw); with `fade` the
    strokes fade in from nothing. Frames, tracks (the painting's, then the still one), the strokes' mask, the disc's
    masks per frame, and `at(n, t, bare)`: frame n's strokes (none when bare) and disc over the painting at time t."""
    h, w = SIZE
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float64, device=device),
                          torch.arange(w, dtype=torch.float64, device=device), indexing='ij')
    strokes = torch.zeros(SIZE, dtype=torch.bool, device=device)
    for i in range(6):
        x0 = 14 + 13 * i
        strokes[22:38, x0 + 3 * (i % 2):x0 + 2 + 3 * (i % 2)] = True
        for y0 in (22 + 3 * (i % 3), 34 - 2 * (i % 2)):
            strokes[y0:y0 + 2, x0:x0 + 8] = True
    r = lambda n: ((x - 100) ** 2 + (y - 70 - 4 * ((n // 3) % 2)) ** 2).sqrt()
    disc = lambda n: (r(n) < 14) & redraw

    def at(n, t, bare=False):
        image = texture(x - speed * t, y - 0.1 * t, 10)
        rim = torch.where(r(n) > 12.5, 0.08, torch.tensor([0.8, 0.5, 0.3], device=device)[:, None, None].double())
        a = strokes * (n / (COUNT - 1) if fade else 1.0) * (not bare)
        return (a * 0.95 + (1 - a) * torch.where(disc(n), rim, image)).float()

    gen = torch.Generator(device=device).manual_seed(4)
    frames = torch.stack([at(n, n) for n in range(COUNT)]) + CODE * torch.randn((COUNT, 3, *SIZE), generator=gen, device=device)
    track = Track(torch.stack([g.translation(speed * n, 0.1 * n, device) for n in range(COUNT)]), 'translation', SIZE, 0.5)
    return frames.clamp(0, 1), [track, still(device)], strokes, torch.stack([disc(n) for n in range(COUNT)]), at


def between(n):
    return [t for t in (max(n - 0.4, 0.0), min(n + 0.4, COUNT - 1.0)) if t != n]


@pytest.mark.parametrize('speed, fade', [(-0.8, False), (-0.8, True), (-8.0, False)])
def test_still_strokes_over_a_sliding_painting_never_move_while_the_painting_does(device, speed, fade):
    frames, tracks, strokes, _, at = credits(device, speed, fade)
    split = planes.layers(frames, tracks, planes.solve(frames, tracks, USE))
    away = F.max_pool2d(strokes[None, None].float(), 9, 1, 4)[0, 0] == 0
    away[:12], away[-12:], away[:, :24], away[:, -24:] = False, False, False, False
    worst, moved, ns = 0.0, 0, range(COUNT) if abs(speed) < 1 else range(3, COUNT - 3)  # a fast plate's ends are seen by a frame or two
    for n in ns:
        for t in between(n):
            out = output(frames, tracks, split, t)
            held, glides = ((out - x).abs().amax(0)[strokes] for x in (frames[n], at(n, t)))
            contrast = (at(n, n) - at(n, n, True)).abs().amax(0)[strokes]
            worst = max(worst, float((torch.minimum(held, glides) - 0.1 * contrast).max()))  # at(n, t) has no grain
            moved += moves_by(out, frames[n], away, [(0.0, 0.0), (speed * (t - n), 0.1 * (t - n))]) != (0.0, 0.0)
    assert worst < 6 * CODE
    assert moved == sum(len(between(n)) for n in ns)


def test_a_drawing_redrawn_on_threes_over_a_slow_painting_holds_and_takes_none_of_its_paint(device):
    frames, tracks, _, discs, _ = credits(device, redraw=True)
    split = planes.layers(frames, tracks, planes.solve(frames, tracks, USE))
    worst = max(float((output(frames, tracks, split, t) - frames[n]).abs().amax(0)[discs[n]].max())
                for n in range(COUNT) for t in between(n))
    assert worst < 4 * CODE


def test_two_paintings_each_move_at_their_own_rate(device):
    scene = draw(((-0.3, 0.05), (-0.8, 0.05)), device, soft=(2.0,))
    tracks = scene.tracks + [still(device)]
    split = planes.layers(scene.frames, tracks, planes.solve(scene.frames, tracks, USE))
    inner = torch.zeros(SIZE, dtype=torch.bool, device=device)
    inner[8:-8, 8:-8] = True
    for n in range(2, COUNT - 2):
        for t in between(n):
            d = t - n
            candidates = [(0.0, 0.0), (-0.3 * d, 0.05 * d), (-0.8 * d, 0.05 * d)]
            out = output(scene.frames, tracks, split, t)
            assert moves_by(out, scene.frames[n], (scene.transmission[n, 1, 0] > 0.98) & inner, candidates) == candidates[1]
            assert moves_by(out, scene.frames[n], (scene.transmission[n, 1, 0] < 0.02) & inner, candidates) == candidates[2]


@pytest.mark.parametrize('snow', [0, 15])
def test_soft_paint_that_holds_still_beside_a_sliding_painting_stays_still(device, snow):
    h, w = SIZE
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float64, device=device),
                          torch.arange(w, dtype=torch.float64, device=device), indexing='ij')
    soft = F.avg_pool2d(texture(x, y, 11)[None], 9, 1, 4, count_include_pad=False)[0]
    gen = torch.Generator(device=device).manual_seed(6)
    at = torch.rand((COUNT, snow, 2, 1, 1), generator=gen, device=device) * torch.tensor([w, 40.0], device=device)[:, None, None]
    flakes = (0.5 * (1.2 - ((x - at[:, :, 0]) ** 2 + (y - at[:, :, 1]) ** 2).sqrt() / 2.5).clamp(0, 1)).sum(1).clamp(max=0.5).float()
    frames = torch.stack([torch.where(y < 44, soft, texture(x + 0.8 * n, y, 10)) for n in range(COUNT)])
    frames = flakes[:, None] * 0.9 + (1 - flakes[:, None]) * frames
    frames = (frames + CODE * torch.randn(frames.shape, generator=gen, device=device)).clamp(0, 1)
    tracks = [Track(torch.stack([g.translation(-0.8 * n, 0.0, device) for n in range(COUNT)]), 'translation', SIZE, 0.5),
              still(device)]
    split = planes.layers(frames, tracks, planes.solve(frames, tracks, USE))
    top, bottom = torch.zeros(SIZE, dtype=torch.bool, device=device), torch.zeros(SIZE, dtype=torch.bool, device=device)
    top[8:36, 8:-8], bottom[52:-8, 8:-8] = True, True
    for n in range(COUNT):
        away = top & (F.max_pool2d(flakes[n][None, None], 15, 1, 7)[0, 0] == 0)
        for t in between(n):
            out, step = output(frames, tracks, split, t), (-0.8 * (t - n), 0.0)
            assert float((out - frames[n]).abs().amax(0)[away].max()) < CODE
            assert moves_by(out, frames[n], bottom, [(0.0, 0.0), step]) == step


def test_a_fast_painting_whose_contrast_changes_moves_whole_as_its_neighbours_prove(device):
    h, w = SIZE
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float64, device=device),
                          torch.arange(w, dtype=torch.float64, device=device), indexing='ij')
    gen = torch.Generator(device=device).manual_seed(7)
    paint = [texture(x + 3.1 * n, y - 0.1 * n, 10) for n in range(COUNT)]
    frames = torch.stack([p.mean((1, 2), keepdim=True) + (0.5 + n / (COUNT - 1)) * (p - p.mean((1, 2), keepdim=True))
                          for n, p in enumerate(paint)])
    frames = (frames + CODE * torch.randn(frames.shape, generator=gen, device=device)).clamp(0, 1)
    tracks = [Track(torch.stack([g.translation(-3.1 * n, 0.1 * n, device) for n in range(COUNT)]), 'translation', SIZE, 0.5),
              still(device)]
    split = planes.layers(frames, tracks, planes.solve(frames, tracks, USE))
    assert max(float(kept(split, n)[8:-8, 8:-8].mean()) for n in range(COUNT)) < 0.02
