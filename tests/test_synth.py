import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cadence import geometry as g
from cadence import render, synth
from cadence import tracks as tr
from cadence.io import to_float, to_u16

SIZE = (108, 192)
FRAMES = 24
S = SIZE[0] / 1080
STEPPED = ('stepped_zoom', 'stepped_parallax')
MODELS = {
    'still': ['identity'], 'pan': ['translation'], 'tilt': ['translation'], 'follow': ['translation', 'identity'],
    'follow_world': ['translation', 'identity'], 'multiplane': ['translation'] * 3 + ['identity'],
    'stepped_zoom': ['similarity'], 'stepped_parallax': ['translation'] * 3,
}


@pytest.fixture(scope='module')
def shots(device):
    return {name: synth.make(name, SIZE, FRAMES, 0, device) for name in synth.SCENES}


def composite(layers):
    out = torch.zeros_like(layers[0].colour)
    for layer in layers:
        out = layer.colour + layer.transmission * out
    return out


def codes(x):
    return x * 255


def every(shot):
    return [shot.layers(n) for n in range(len(shot.frames))]


def test_every_scene_builds_on_the_device_with_the_stated_shapes(shots, device):
    count = 5 * (FRAMES - 1) // 2 + 1
    assert set(shots) == set(MODELS)
    for name, shot in shots.items():
        assert shot.name == name
        assert shot.frames.shape == shot.clean.shape == (FRAMES, 3, *SIZE)
        assert shot.truth.shape == (count, 3, *SIZE)
        assert {shot.frames.dtype, shot.clean.dtype, shot.truth.dtype} == {torch.uint16}
        assert shot.frames.device.type == torch.device(device).type
        assert shot.times.dtype == torch.float64
        assert torch.allclose(shot.times.cpu(), 0.4 * torch.arange(count, dtype=torch.float64))
        assert shot.times[-1] <= FRAMES - 1 < shot.times[-1] + 0.4
        assert [t.model for t in shot.tracks] == MODELS[name]
        for t in shot.tracks:
            assert t.matrices.shape == (FRAMES, 3, 3) and t.matrices.dtype == torch.float64 and t.size == SIZE
        for row in every(shot):
            assert [layer.track for layer in row] == list(range(len(shot.tracks)))
            assert all(x.shape == (3, *SIZE) and x.dtype == torch.float32 for layer in row for x in layer[1:])
        assert sum(t.support for t in shot.tracks) == pytest.approx(1, abs=1e-5)
        assert all(t.support > 0.001 for t in shot.tracks), name


def test_every_scene_is_deterministic_by_seed(device):
    for name in synth.SCENES:
        a, b = synth.make(name, SIZE, 7, 0, device), synth.make(name, SIZE, 7, 0, device)
        assert torch.equal(a.frames, b.frames) and torch.equal(a.truth, b.truth), name
        assert not torch.equal(a.clean, synth.make(name, SIZE, 7, 1, device).clean), name


def test_clean_is_the_composite_of_the_layers(shots):
    for name, shot in shots.items():
        for n, row in enumerate(every(shot)):
            assert (to_u16(composite(row)).int() - shot.clean[n].int()).abs().max() <= 1, (name, n)


def test_layers_drawn_again_are_the_same(shots):
    shot = shots['multiplane']
    first = [[x.clone() for x in layer[1:]] for layer in shot.layers(0)]
    for n in range(1, FRAMES):
        shot.layers(n)
    again = shot.layers(0)
    assert all(torch.equal(a, b) for kept, layer in zip(first, again) for a, b in zip(kept, layer[1:]))


def test_truth_at_a_whole_time_is_the_source_frame_when_nothing_steps(shots):
    for name, shot in shots.items():
        if name in STEPPED:
            continue
        whole = [(k, int(t)) for k, t in enumerate(shot.times.tolist()) if t == int(t)]
        assert len(whole) == (FRAMES - 1) // 2 + 1
        for k, n in whole:
            assert torch.equal(shot.truth[k], shot.clean[n]), (name, n)


def front_cover(layers, track):
    c = torch.ones(layers[0].colour.shape[-2:], device=layers[0].colour.device)
    for layer in layers[track + 1:]:
        c = c * layer.transmission.amin(0)
    return c


def residual(a, b, m, front_a, front_b):
    """Interval residual in codes of `a` against `b` under m, where nothing covers the track in either frame."""
    r, valid = g.interval_residual(to_float(a), to_float(b), m)
    covered_b, _ = g.sample(-F.max_pool2d(-front_b[None, None], 3, 1, 1)[0, 0], m)
    return codes(r[valid & (front_a > 0.999) & (covered_b > 0.999)])


@pytest.mark.parametrize('name, pairs', [
    ('pan', lambda n: n % 3 != 2), ('tilt', lambda n: n % 3 != 2), ('follow', lambda n: True),
    ('follow_world', lambda n: n % 3 != 2), ('multiplane', lambda n: True), ('stepped_parallax', lambda n: n % 3 == 2),
])
def test_a_painting_moved_by_its_track_predicts_the_next_frame_where_nothing_covers_it(shots, name, pairs):
    shot = shots[name]
    m_all = shot.tracks[0].matrices
    for n in range(FRAMES - 1):
        if not pairs(n):
            continue
        m = m_all[n + 1] @ torch.linalg.inv(m_all[n])
        fa, fb = front_cover(shot.layers(n), 0), front_cover(shot.layers(n + 1), 0)
        r = residual(shot.clean[n], shot.clean[n + 1], m, fa, fb)
        assert r.numel() > 0.25 * SIZE[0] * SIZE[1]
        assert torch.quantile(r, 0.99) < 1, (name, n)
        wrong = residual(shot.clean[n], shot.clean[n + 1], g.translation(2, 0, m.device) @ m, fa, fb)
        assert (wrong > 1).float().mean() > 0.02, (name, n)


def test_truth_between_frames_shows_the_drawings_of_the_nearest_frame_on_the_true_path(shots, device):
    shot, plane = shots['pan'], synth._scene('pan', SIZE, FRAMES, 0, device)[0]
    m_all, ones = shot.tracks[0].matrices, torch.ones(SIZE, device=device)
    sides = set()
    for k, t in enumerate(shot.times.tolist()):
        before = math.floor(t)
        if t == before or before + 1 >= FRAMES:
            continue
        n = render.nearest(t, FRAMES)
        other = before + 1 if n == before else before
        true = torch.from_numpy(plane.path(t)).to(device)
        near = residual(shot.truth[k], shot.clean[n], m_all[n] @ torch.linalg.inv(true), ones, ones)
        assert torch.quantile(near, 0.99) < 1, t
        far = residual(shot.truth[k], shot.clean[other], m_all[other] @ torch.linalg.inv(true), ones, ones)
        assert (int((far > 10).sum()) > 50) == (before % 3 == 2), t
        sides.add(n > t)
    assert sides == {False, True}


def test_a_held_drawing_is_identical_across_its_hold_in_its_tracks_coordinates(shots, device):
    still = shots['still']
    for n in range(FRAMES - 1):
        same = torch.equal(still.layers(n)[0].colour, still.layers(n + 1)[0].colour)
        assert same == (n % 2 == 0), n
    for name in ('pan', 'tilt', 'follow_world'):
        shot, plane = shots[name], synth._scene(name, SIZE, FRAMES, 0, device)[0]
        for n in range(FRAMES - 1):
            m = shot.tracks[0].matrices[n + 1].cpu().numpy()
            moved, _ = synth._draw(plane, synth._drawings(plane, n), m, SIZE, device)
            assert torch.equal(moved, shot.layers(n + 1)[0].colour) == (n % 3 != 2), (name, n)


def test_follow_world_holds_one_cel_on_screen_and_moves_one_with_the_street_both_on_threes(shots, device):
    shot = shots['follow_world']
    for n in range(FRAMES - 1):
        a, b = shot.layers(n)[1], shot.layers(n + 1)[1]
        assert torch.equal(a.transmission, b.transmission) == (n % 3 != 2), n
    plane = synth._scene('follow_world', SIZE, FRAMES, 0, device)[0]
    street = plane._replace(elements=plane.elements[:-1])
    m = shot.tracks[0].matrices[0].cpu().numpy()
    without, _ = synth._draw(street, synth._drawings(street, 0), m, SIZE, device)
    cel = (without - shot.layers(0)[0].colour).abs().amax(0) > 0.1
    assert cel.float().mean() > 0.02


def test_a_stepped_track_holds_exactly_and_shows_the_true_matrix_at_each_run_centre(shots):
    lengths = {'stepped_zoom': [3] * 4 + [2] * 6, 'stepped_parallax': [3] * 8}
    for name in STEPPED:
        shot = shots[name]
        for track, layers in zip(shot.tracks, zip(*every(shot))):
            runs = tr.runs(track)
            assert [last - first + 1 for first, last in runs] == lengths[name]
            for first, last in runs:
                for n in range(first, last + 1):
                    assert torch.equal(track.matrices[n], track.matrices[first])
                    assert torch.equal(layers[n].colour, layers[first].colour)
                    assert torch.equal(layers[n].transmission, layers[first].transmission)
                assert torch.allclose(tr.sample(track, (first + last) / 2), track.matrices[first], atol=1e-9)
        centres = [(first + last) / 2 for first, last in tr.runs(shot.tracks[0])]
        checked = 0
        for k, t in enumerate(shot.times.tolist()):
            if t == int(t):
                assert torch.equal(shot.truth[k], shot.clean[int(t)]) == (t in centres), (name, t)
                checked += t in centres
        assert checked >= 2


def test_speeds_are_given_for_1080_lines(shots):
    def steps(name, track=0, axis=0):
        m = shots[name].tracks[track].matrices
        return (m[1:, axis, 2] - m[:-1, axis, 2]).tolist()

    assert min(steps('pan')) == pytest.approx(-25 * S) and steps('pan')[-4:] == [0.0] * 4
    tilt = steps('tilt', axis=1)
    assert -3.2 * S < tilt[0] < -3 * S and tilt[-1] < -80 * S and all(b < a for a, b in zip(tilt, tilt[1:]))
    assert steps('follow') == pytest.approx([-11.5 * S] * (FRAMES - 1))
    assert steps('follow_world') == pytest.approx([-16 * S] * (FRAMES - 1))
    for track, speed in enumerate((5.25, 9.25, 22.75)):
        assert steps('multiplane', track) == pytest.approx([-speed * S] * (FRAMES - 1))
    for track, speed in enumerate((4, 12, 24)):
        assert steps('stepped_parallax', track)[2::3] == pytest.approx([-3 * speed * S] * 7)
    zoom = shots['stepped_zoom'].tracks[0].matrices[:, 0, 0]
    assert float(zoom[4] / zoom[1]) == pytest.approx(1.015 ** 3)
    assert float(zoom[18] / zoom[16]) == pytest.approx(1.015 ** 2)


def test_follow_darkens_the_backdrop_and_glows_per_channel_on_ones(shots):
    shot = shots['follow']
    sky = (front_cover(shot.layers(0), 0) == 1) & (front_cover(shot.layers(FRAMES - 1), 0) == 1)
    sky[int(0.15 * SIZE[0]):] = False
    drop = codes(to_float(shot.clean[0]) - to_float(shot.clean[-1]))[:, sky]
    assert sky.sum() > 100 and float(drop.mean()) == pytest.approx(10, abs=0.3) and float(drop.std()) < 0.3
    identity = [row[1] for row in every(shot)]
    assert any((t.transmission[0] - t.transmission[2]).abs().max() > 0.05 for t in identity)
    assert all(not torch.equal(a.colour, b.colour) for a, b in zip(identity, identity[1:]))


def gradients(frames, over):
    """Share of pixels whose largest forward difference, over channels and both axes, is over `over` codes."""
    f = codes(to_float(frames))
    dx = (f[..., :, 1:] - f[..., :, :-1]).abs()[..., :-1, :]
    dy = (f[..., 1:, :] - f[..., :-1, :]).abs()[..., :, :-1]
    return float((torch.maximum(dx, dy).amax(-3) > over).float().mean())


def test_follow_is_as_textured_as_the_street_it_stands_for_and_repetition_shows_it(device):
    shot = synth.make('follow', (1080, 1920), 6, 0, device)
    assert 0.15 < gradients(shot.clean, 4) < 0.45 and 0.025 < gradients(shot.clean, 16) < 0.12
    assert gradients(shot.clean[..., :200, :], 4) < 0.03
    over = [codes(to_float(shot.truth[k]) - to_float(shot.clean[render.nearest(t, 6)])).abs().amax(0) > 12
            for k, t in enumerate(shot.times.tolist())]
    assert float(torch.stack(over).float().mean()) > 0.08


def alone(plane, element, n, size, device):
    one = plane._replace(elements=[element])
    return synth._draw(one, synth._drawings(one, n), np.eye(3), size, device)


def outside(transparent):
    """The transparent pixels connected to the frame's border."""
    border = torch.ones_like(transparent)
    border[1:-1, 1:-1] = False
    reached = transparent & border
    for _ in range(transparent.numel()):
        grown = F.max_pool2d(reached[None, None].float(), 3, 1, 1)[0, 0].bool() & transparent
        if torch.equal(grown, reached):
            return reached
        reached = grown
    raise AssertionError('flood fill did not settle')


def test_follow_has_a_sign_like_the_ground_with_a_hole_and_a_held_bow_with_a_two_pixel_string(device):
    size = (432, 768)
    back, cels = synth._scene('follow', size, FRAMES, 0, device)
    sign, bow = cels.elements[1], cels.elements[3]
    ground, _ = synth._draw(back, synth._drawings(back, 0), back.path(0.0), size, device)
    band = codes(ground[:, int(0.85 * size[0]):int(0.98 * size[0])].flatten(1))
    colour, transmission = alone(cels, sign, 0, size, device)
    flat = (F.max_pool2d(colour[None], 3, 1, 1) + F.max_pool2d(-colour[None], 3, 1, 1))[0].amax(0) < 1e-4
    fill = flat & (transmission[0] < 1e-4) & (colour.amax(0) > 0.2)
    assert fill.sum() > 1000 and int(torch.nonzero(fill)[:, 0].min()) > 0.8 * size[0]
    assert (codes(colour[:, fill]).mean(1) - band.mean(1)).abs().max() < 6 and float(band.std(1).min()) > 8
    _, front = synth._draw(cels, synth._drawings(cels, 0), np.eye(3), size, device)
    covered = front.amax(0) < 0.5
    spread = codes(F.max_pool2d(ground[None], 3, 1, 1) + F.max_pool2d(-ground[None], 3, 1, 1))[0].amax(0)
    assert float((covered & (spread > 8)).float().mean()) > 0.01
    assert float((covered & (spread < 1)).float().mean()) > 0.005
    transparent = transmission[0] > 0.99
    assert (transparent & ~outside(transparent)).sum() > 300
    _, first = alone(cels, bow, 0, size, device)
    _, last = alone(cels, bow, FRAMES - 1, size, device)
    assert torch.equal(first, last)
    (ax, ay), (bx, by) = (0.86 * size[1], 0.2 * size[0]), (0.9 * size[1], 0.86 * size[0])
    for k in (0.4, 0.5, 0.6):
        row = round(ay + k * (by - ay))
        x = round(ax + (row - ay) * (bx - ax) / (by - ay))
        across = float((1 - first[0, row, x - 5:x + 6]).sum())
        assert across == pytest.approx(2 * math.hypot(bx - ax, by - ay) / (by - ay), abs=0.1), k


def test_post_composites_before_the_filter_so_the_layers_explain_frames_only_away_from_edges(device):
    ideal = synth.make('follow', SIZE, 6, 0, device)
    post = synth.make('follow', SIZE, 6, 0, device, post=True)
    whole = [k for k, t in enumerate(post.times.tolist()) if t == int(t)]
    assert all(torch.equal(post.truth[k], post.clean[int(post.times[k])]) for k in whole)
    worst = 0
    for n in range(6):
        row = post.layers(n)
        assert all(torch.equal(a, b) for p, q in zip(row, ideal.layers(n)) for a, b in zip(p[1:], q[1:]))
        t = row[1].transmission
        spread = F.max_pool2d(t[None], 7, 1, 3)[0] + F.max_pool2d(-t[None], 7, 1, 3)[0]
        away = spread.amax(0) < 1e-3
        d = (to_u16(composite(row)).int() - post.clean[n].int()).abs().amax(0)
        assert float(away.float().mean()) > 0.4 and int(d[away].max()) <= 1, n
        assert float((d > 2 * 257).float().mean()) < 0.05, n
        worst = max(worst, int(d.max()))
    assert worst > 4 * 257


@pytest.mark.skipif(not torch.cuda.is_available(), reason='measures GPU memory')
def test_layers_are_drawn_on_demand_so_memory_does_not_grow_with_the_frame_count(device):
    def extra(frames):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        shot = synth.make('multiplane', (270, 480), frames, 0, 'cuda')
        kept = sum(x.numel() * x.element_size() for x in (shot.frames, shot.clean, shot.truth))
        return torch.cuda.max_memory_allocated() - base - kept

    assert abs(extra(48) - extra(12)) < 64 * 2 ** 20


def test_the_noise_is_gaussian_with_a_spread_of_one_code_and_new_each_frame(shots):
    shot = shots['pan']
    grain = (shot.frames.double() - shot.clean.double()) / 257
    assert abs(float(grain.std()) - 1) < 0.02 and abs(float(grain.mean())) < 0.02
    assert float((grain.abs() < 1).double().mean()) == pytest.approx(0.6827, abs=0.01)
    assert float((grain.abs() < 2).double().mean()) == pytest.approx(0.9545, abs=0.01)
    a, b = grain[0].flatten(), grain[1].flatten()
    assert abs(float(torch.corrcoef(torch.stack([a, b]))[0, 1])) < 0.03


def test_a_drawing_sits_where_its_matrix_maps_it_with_pixel_centres_on_whole_coordinates(device):
    flake = synth._flake(np.zeros(1, int), lambda d: (50.25, 40.5), 6.0, 0.8, (1.0, 1.0, 1.0))
    m = synth._translate(0.37, -0.21) @ synth._zoom(1.2, 20, 10)
    _, t = synth._draw(synth._Plane('similarity', None, np.zeros(1), [flake]), (0,), m, SIZE, device)
    cover = 1 - t[0].double()
    y, x = torch.meshgrid(*(torch.arange(k, dtype=torch.float64, device=device) for k in SIZE), indexing='ij')
    expected = m @ np.array([50.25, 40.5, 1])
    assert float((cover * x).sum() / cover.sum()) == pytest.approx(expected[0], abs=0.01)
    assert float((cover * y).sum() / cover.sum()) == pytest.approx(expected[1], abs=0.01)


def test_the_boxes_that_skip_work_never_cut_a_drawing(device):
    for name in synth.SCENES:
        for plane in synth._scene(name, SIZE, FRAMES, 0, device):
            whole = plane._replace(elements=[e._replace(box=lambda d: None) for e in plane.elements])
            for n in (0, FRAMES - 1):
                m, drawings = plane.path(float(plane.shown[n])), synth._drawings(plane, n)
                boxed, full = (synth._draw(p, drawings, m, SIZE, device) for p in (plane, whole))
                assert torch.equal(boxed[0], full[0]) and torch.equal(boxed[1], full[1]), (name, n)


def test_cel_edges_are_antialiased_and_move_continuously(device):
    plane = synth._scene('stepped_parallax', SIZE, FRAMES, 0, device)[1]
    start, previous, jumps = plane.path(plane.shown[0]), None, []
    for k in range(25):
        _, t = synth._draw(plane, synth._drawings(plane, 0), synth._translate(k / 12, 0) @ start, SIZE, device)
        if previous is not None:
            jumps.append(float((t[0] - previous).abs().max()))
        previous = t[0]
    edge = (previous > 0.02) & (previous < 0.98)
    assert edge.sum() > 200
    assert max(jumps) < 0.08
