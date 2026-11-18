import math
from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F

from cadence import geometry as g
from cadence import planes, plates, synth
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


def draw(speeds, device, snow=0, seed=0, soft=(4.0, 2.0)):
    """Frames of planes back to front sliding at `speeds` (px a frame), each plane's content drawn exactly at its
    position. Particles on ones over everything when `snow`, and grain."""
    h, w = SIZE
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float64, device=device),
                          torch.arange(w, dtype=torch.float64, device=device), indexing='ij')
    gen = torch.Generator(device=device).manual_seed(seed)
    clean, flakes, trans = [], [], []
    for n in range(COUNT):
        image, ts = None, []
        for k, (sx, sy) in enumerate(speeds):
            u, v = x - sx * n, y - sy * n
            colour = texture(u, v, 10 + k)
            alpha = torch.ones_like(colour[:1]) if k == 0 else shapes(u, v, 20 + k, soft[k - 1])
            image = alpha * colour if image is None else alpha * colour + (1 - alpha) * image
            ts.append(1 - alpha)
        clean.append(image)
        trans.append(torch.stack(ts))
        mask = torch.zeros(h, w, device=device)
        for _ in range(snow):
            cx, cy = float(torch.rand(1, generator=gen, device=device)) * w, float(torch.rand(1, generator=gen, device=device)) * h
            mask = torch.maximum(mask, (1.8 - ((x - cx) ** 2 + (y - cy) ** 2).sqrt()).clamp(0, 1).float())
        flakes.append(0.85 * mask[None])
    clean = torch.stack(clean)
    snowy = torch.stack([f * 0.95 + (1 - f) * c for f, c in zip(flakes, clean)])
    noise = CODE * torch.randn(snowy.shape, generator=gen, device=device)
    tracks = [Track(torch.stack([g.translation(sx * n, sy * n, device) for n in range(COUNT)]), 'translation', SIZE, 0.5)
              for sx, sy in speeds]
    return Scene((snowy + noise).clamp(0, 1), clean, torch.stack(flakes)[:, 0] > 0.05, tracks, torch.stack(trans))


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
        plain = planes._shown(solved, scene.tracks, [t.matrices[n] for t in scene.tracks], SIZE)
        front = layers[-1].transmission[0] == 0
        assert front.float().mean() > 0.05
        assert (layers[-1].colour[:, front] - scene.frames[n][:, front]).abs().max() < 1e-6
        for layer, (_, colour, _) in zip(layers[:-1], plain[:-1]):
            assert torch.equal(layer.colour[:, front], colour[:, front])
        back = (layers[1].transmission[0] > 1 - 1e-6) & (layers[2].transmission[0] > 1 - 1e-6)
        assert back.float().mean() > 0.05
        assert (layers[0].colour[:, back] - scene.frames[n][:, back]).abs().max() < 1e-6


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


def test_the_front_planes_of_the_synthetic_multiplane_shot_are_recovered(device):
    size = (270, 480)
    shot = synth.make('multiplane', size, 24, 0, device)
    solved = planes.solve(shot.frames, shot.tracks, [n for n in range(24) if n % 6 != 3])
    assert solved.order == [0, 1, 2, 3]
    error = {2: 0.0, 3: 0.0}
    for n in range(24):
        shown = {k: t for k, _, t in planes._shown(solved, shot.tracks, [t.matrices[n] for t in shot.tracks], size)}
        for k in error:
            error[k] += float((shown[k] - shot.layers(n)[k].transmission[:1]).abs().mean()) / 24
    assert error[2] < 0.01
    assert error[3] < 0.003
