import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cadence import geometry as g
from cadence import synth
from cadence import tracks as tr
from cadence.io import to_float, to_u16

SIZE = (108, 192)
FRAMES = 24
S = SIZE[0] / 1080
STEPPED = ('stepped_zoom', 'stepped_parallax')
MODELS = {
    'still': ['identity'], 'pan': ['translation'], 'tilt': ['translation'], 'follow': ['translation', 'identity'],
    'multiplane': ['translation'] * 3 + ['identity'], 'stepped_zoom': ['similarity'],
    'stepped_parallax': ['translation'] * 3,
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
        assert len(shot.layers) == FRAMES
        assert all([layer.track for layer in row] == list(range(len(shot.tracks))) for row in shot.layers)
        assert sum(t.support for t in shot.tracks) == pytest.approx(1, abs=1e-5)
        assert all(t.support > 0.001 for t in shot.tracks), name


def test_every_scene_is_deterministic_by_seed(device):
    for name in synth.SCENES:
        a, b = synth.make(name, SIZE, 7, 0, device), synth.make(name, SIZE, 7, 0, device)
        assert torch.equal(a.frames, b.frames) and torch.equal(a.truth, b.truth), name
        assert not torch.equal(a.clean, synth.make(name, SIZE, 7, 1, device).clean), name


def test_clean_is_the_composite_of_the_layers(shots):
    for name, shot in shots.items():
        for n, row in enumerate(shot.layers):
            assert (to_u16(composite(row)).int() - shot.clean[n].int()).abs().max() <= 1, (name, n)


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
    ('multiplane', lambda n: True), ('stepped_parallax', lambda n: n % 3 == 2),
])
def test_a_painting_moved_by_its_track_predicts_the_next_frame_where_nothing_covers_it(shots, name, pairs):
    shot = shots[name]
    m_all = shot.tracks[0].matrices
    for n in range(FRAMES - 1):
        if not pairs(n):
            continue
        m = m_all[n + 1] @ torch.linalg.inv(m_all[n])
        fa, fb = front_cover(shot.layers[n], 0), front_cover(shot.layers[n + 1], 0)
        r = residual(shot.clean[n], shot.clean[n + 1], m, fa, fb)
        assert r.numel() > 0.25 * SIZE[0] * SIZE[1]
        assert torch.quantile(r, 0.99) < 1, (name, n)
        wrong = residual(shot.clean[n], shot.clean[n + 1], g.translation(2, 0, m.device) @ m, fa, fb)
        assert (wrong > 1).float().mean() > 0.02, (name, n)


def test_truth_between_frames_shows_the_drawings_of_the_frame_before_on_the_true_path(shots, device):
    shot, plane = shots['pan'], synth._scene('pan', SIZE, FRAMES, 0, device)[0]
    m_all, ones = shot.tracks[0].matrices, torch.ones(SIZE, device=device)
    for k, t in enumerate(shot.times.tolist()):
        n = math.floor(t)
        if t == n or n + 1 >= FRAMES:
            continue
        true = torch.from_numpy(plane.path(t)).to(device)
        before = residual(shot.truth[k], shot.clean[n], m_all[n] @ torch.linalg.inv(true), ones, ones)
        assert torch.quantile(before, 0.99) < 1, t
        after = residual(shot.truth[k], shot.clean[n + 1], m_all[n + 1] @ torch.linalg.inv(true), ones, ones)
        assert (int((after > 10).sum()) > 50) == (n % 3 == 2), t


def test_a_held_drawing_is_identical_across_its_hold_in_its_tracks_coordinates(shots, device):
    still = shots['still'].layers
    for n in range(FRAMES - 1):
        same = torch.equal(still[n][0].colour, still[n + 1][0].colour)
        assert same == (n % 2 == 0), n
    for name in ('pan', 'tilt'):
        shot, plane = shots[name], synth._scene(name, SIZE, FRAMES, 0, device)[0]
        for n in range(FRAMES - 1):
            moved, _ = synth._draw(plane, n, shot.tracks[0].matrices[n + 1].cpu().numpy(), SIZE, device)
            assert torch.equal(moved, shot.layers[n + 1][0].colour) == (n % 3 != 2), (name, n)


def test_a_stepped_track_holds_exactly_and_shows_the_true_matrix_at_each_run_centre(shots):
    lengths = {'stepped_zoom': [3] * 4 + [2] * 6, 'stepped_parallax': [3] * 8}
    for name in STEPPED:
        shot = shots[name]
        for track, layers in zip(shot.tracks, zip(*shot.layers)):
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
    for track, speed in enumerate((5.25, 9.25, 22.75)):
        assert steps('multiplane', track) == pytest.approx([-speed * S] * (FRAMES - 1))
    for track, speed in enumerate((4, 12, 24)):
        assert steps('stepped_parallax', track)[2::3] == pytest.approx([-3 * speed * S] * 7)
    zoom = shots['stepped_zoom'].tracks[0].matrices[:, 0, 0]
    assert float(zoom[4] / zoom[1]) == pytest.approx(1.015 ** 3)
    assert float(zoom[18] / zoom[16]) == pytest.approx(1.015 ** 2)


def test_follow_darkens_the_backdrop_and_glows_per_channel_on_ones(shots):
    shot = shots['follow']
    sky = (front_cover(shot.layers[0], 0) == 1) & (front_cover(shot.layers[-1], 0) == 1)
    sky[int(0.15 * SIZE[0]):] = False
    drop = codes(to_float(shot.clean[0]) - to_float(shot.clean[-1]))[:, sky]
    assert sky.sum() > 100 and float(drop.mean()) == pytest.approx(10, abs=0.3) and float(drop.std()) < 0.3
    identity = [row[1] for row in shot.layers]
    assert any((t.transmission[0] - t.transmission[2]).abs().max() > 0.05 for t in identity)
    assert all(not torch.equal(a.colour, b.colour) for a, b in zip(identity, identity[1:]))


def test_grain_is_gaussian_with_a_spread_of_one_code_and_new_each_frame(shots):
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
    _, t = synth._draw(synth._Plane('similarity', None, np.zeros(1), [flake]), 0, m, SIZE, device)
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
                m = plane.path(float(plane.shown[n]))
                boxed, full = synth._draw(plane, n, m, SIZE, device), synth._draw(whole, n, m, SIZE, device)
                assert torch.equal(boxed[0], full[0]) and torch.equal(boxed[1], full[1]), (name, n)


def test_cel_edges_are_antialiased_and_move_continuously(device):
    plane = synth._scene('stepped_parallax', SIZE, FRAMES, 0, device)[1]
    start, previous, jumps = plane.path(plane.shown[0]), None, []
    for k in range(25):
        _, t = synth._draw(plane, 0, synth._translate(k / 12, 0) @ start, SIZE, device)
        if previous is not None:
            jumps.append(float((t[0] - previous).abs().max()))
        previous = t[0]
    edge = (previous > 0.02) & (previous < 0.98)
    assert edge.sum() > 200
    assert max(jumps) < 0.08
