import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cadence import geometry as g
from cadence import tracks

SIZE = (240, 384)


def texture(h, w, device, seed):
    gen = torch.Generator().manual_seed(seed)
    out = torch.zeros(3, h, w)
    for cell, weight in ((48, 0.5), (12, 0.3), (3, 0.2)):
        coarse = torch.rand(1, 3, h // cell + 3, w // cell + 3, generator=gen)
        out += weight * F.interpolate(coarse, (h, w), mode='bicubic', align_corners=True)[0]
    return (0.1 + 0.8 * out).clamp(0, 1).to(device)


def frames_of(layers, count, device, noise=1.0, seed=0):
    """Composite `layers` (texture, mask or None, matrices) back to front; screen x shows texture at M(n)^-1 x."""
    gen = torch.Generator().manual_seed(seed + 100)
    out = []
    for n in range(count):
        frame = None
        for tex, mask, ms in layers:
            look, _ = g.warp(tex, torch.linalg.inv(ms[n]), SIZE)
            if frame is None:
                frame = look
            else:
                cover, _ = g.sample(mask[None], torch.linalg.inv(ms[n]), SIZE)
                frame = cover * look + (1 - cover) * frame
        frame = frame + noise / 255 * torch.randn(frame.shape, generator=gen).to(device)
        out.append((frame.clamp(0, 1) * 65535).round().to(torch.uint16))
    return torch.stack(out)


def offset(dx, dy, ms):
    return [g.translation(dx, dy) @ m for m in ms]


def spread(m1, m2, size):
    """Largest distance in pixels between where two stacks of matrices put the screen corners."""
    h, w = size
    c = torch.tensor([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1]], dtype=m1.dtype)
    p1, p2 = c @ m1.transpose(-1, -2), c @ m2.transpose(-1, -2)
    return (p1[..., :2] / p1[..., 2:] - p2[..., :2] / p2[..., 2:]).norm(dim=-1).amax(-1)


def relative(t):
    m = t.matrices.cpu()
    return torch.stack([mm @ torch.linalg.inv(m[0]) for mm in m])


def error(t, truth):
    return float(spread(relative(t), torch.stack([m @ torch.linalg.inv(truth[0]) for m in truth]), SIZE).max())


def moving(result):
    return [t for t in result if t.model != 'identity']


def identity_of(result):
    found = [t for t in result if t.model == 'identity']
    assert len(found) == 1
    return found[0]


def pan(speeds, dy=0.0):
    ms, x = [], 0.0
    for v in [0.0] + list(speeds):
        x += v
        ms.append(g.translation(x, dy * len(ms)))
    return ms


def test_one_layer_on_ones_is_one_track_to_a_twentieth_of_a_pixel(device):
    truth = offset(-200, -40, pan([-6.3 - 0.4 * k for k in range(11)], 0.37))
    tex = texture(400, 900, device, 1)
    result = tracks.estimate(frames_of([(tex, None, truth)], 12, device))
    assert len(moving(result)) == 1
    track = moving(result)[0]
    assert track.model == 'translation' and track.size == SIZE
    assert error(track, truth) < 0.05
    assert result[0] is track and identity_of(result).support < 0.01


def test_two_layers_at_different_speeds_are_two_tracks(device):
    back = offset(-150, -30, pan([-4.0] * 11))
    front = offset(-60, -30, pan([7.5] * 11))
    mask = torch.zeros(400, 700, device=device)
    mask[60:240, 220:420] = 1
    tex_b, tex_f = texture(400, 900, device, 2), texture(400, 700, device, 3)
    result = tracks.estimate(frames_of([(tex_b, None, back), (tex_f, mask, front)], 12, device))
    found = moving(result)
    assert len(found) == 2
    for truth in (back, front):
        errors = sorted(error(t, truth) for t in found)
        assert errors[0] < 0.01 and errors[1] > 10


def test_a_held_layer_over_a_sliding_one_is_the_identity_track(device):
    back = offset(-150, -30, pan([-9.0] * 9))
    held = [g.translation(-80, -40)] * 10
    mask = torch.zeros(300, 500, device=device)
    mask[70:230, 120:380] = 1
    tex_b, tex_f = texture(400, 900, device, 4), texture(300, 500, device, 5)
    result = tracks.estimate(frames_of([(tex_b, None, back), (tex_f, mask, held)], 10, device))
    assert len(moving(result)) == 1
    assert error(moving(result)[0], back) < 0.05
    assert identity_of(result).support > 0.05


@pytest.mark.parametrize('count', [18, 51])
def test_a_stepped_layer_holds_exactly_and_steps_where_it_steps(device, count):
    """Also on a shot long enough to be linked on frames apart: one that steps is linked on consecutive frames."""
    xs = [-15.0 * (n // 3) - 0.4 * (n // 3) ** 2 for n in range(count)]
    truth = [g.translation(x - 120, -30) for x in xs]
    tex = texture(400, 1500, device, 6)
    result = tracks.estimate(frames_of([(tex, None, truth)], count, device))
    assert len(moving(result)) == 1
    track = moving(result)[0]
    assert tracks.runs(track) == [(3 * k, min(3 * k + 2, count - 1)) for k in range((count + 2) // 3)]
    assert error(track, truth) < 0.05
    assert result[0] is track and identity_of(result).support < 0.01, 'what holds with a stepped track is not still'


def test_a_zoom_is_a_similarity_track(device):
    cx, cy = (SIZE[1] - 1) / 2, (SIZE[0] - 1) / 2
    truth = [g.translation(-100, -60) @ g.about(g.similarity(1.012 ** n, 0.0, 0, 0), cx + 100, cy + 60)
             for n in range(10)]
    tex = texture(400, 600, device, 7)
    result = tracks.estimate(frames_of([(tex, None, truth)], 10, device))
    assert len(moving(result)) == 1
    track = moving(result)[0]
    assert track.model == 'similarity'
    assert error(track, truth) < 0.1


def test_a_slow_stepped_zoom_is_one_zoom_not_local_slides(device):
    """Zoom steps of a third of a percent move the corners a pixel or two, where local translations also fit."""
    size = (540, 960)
    cx, cy = 400.0, 230.0
    truth = [g.about(g.similarity(1.0035 ** (n // 3), 0.0, 0, 0), cx, cy) for n in range(15)]
    tex = texture(900, 1500, device, 25)
    frames = []
    for n, m in enumerate(truth):
        look, _ = g.warp(tex, torch.linalg.inv(g.translation(-250, -180) @ m), size)
        noise = torch.randn(look.shape, generator=torch.Generator().manual_seed(n)).to(device) / 255
        frames.append(((look + noise).clamp(0, 1) * 65535).round().to(torch.uint16))
    result = tracks.estimate(torch.stack(frames))
    assert len(moving(result)) == 1 and moving(result)[0].model == 'similarity'
    assert tracks.runs(moving(result)[0]) == [(3 * k, 3 * k + 2) for k in range(5)]


def test_a_redrawn_cel_jumping_aside_is_not_followed(device):
    camera = offset(-150, -30, pan([-8.0] * 13))
    cel = [m @ g.translation(20.0 if n >= 7 else 0.0, 0) for n, m in enumerate(offset(90, 30, pan([-8.0] * 13)))]
    mask = torch.zeros(400, 900, device=device)
    mask[30:400, 250:610] = 1
    tex_b, tex_f = texture(400, 900, device, 8), texture(400, 900, device, 9)
    result = tracks.estimate(frames_of([(tex_b, None, camera), (tex_f, mask, cel)], 14, device))
    assert len(moving(result)) == 1
    assert error(moving(result)[0], camera) < 0.1


def test_flat_paint_decides_nothing(device):
    flat = torch.full((3, 400, 900), 0.4, device=device)
    result = tracks.estimate(frames_of([(flat, None, offset(-150, -30, pan([-6.0] * 7)))], 8, device))
    assert len(result) == 1 and result[0].model == 'identity'
    assert torch.equal(result[0].matrices, torch.eye(3, dtype=torch.float64, device=device).repeat(8, 1, 1))
    half = texture(400, 900, device, 11)
    half[:, 200:] = 0.4
    result = tracks.estimate(frames_of([(half, None, offset(-150, -30, pan([-6.0] * 7)))], 8, device))
    assert len(moving(result)) == 1
    assert identity_of(result).support < 0.01 and moving(result)[0].support < 0.6


def test_grain_fixed_to_the_screen_does_not_vote_for_holding_still(device):
    tex = texture(400, 900, device, 12)
    tex[:, :, 450:] = 0.45
    truth = offset(-150, -30, pan([-7.0] * 9))
    clean = frames_of([(tex, None, truth)], 10, device, noise=0.0).float()
    grain = 2.0 * 65535 / 255 * torch.randn(clean.shape[1:], generator=torch.Generator().manual_seed(3)).to(device)
    frames = (clean + grain).clamp(0, 65535).round().to(torch.uint16)
    result = tracks.estimate(frames)
    assert len(moving(result)) == 1 and error(moving(result)[0], truth) < 0.05
    assert identity_of(result).support < 0.01


@pytest.mark.parametrize('fast', [False, True])
def test_a_redrawn_drawing_on_ones_takes_its_step_from_its_neighbours(device, fast):
    """Every third pair the drawing is redrawn aside: far outside the expected motion when slow, within it when fast."""
    if fast:
        truth = [g.translation(-30.0 * n - 0.5 * n * n - 20, -60) for n in range(14)]
        aside = [g.translation(0, 4.0 * ((n + 1) // 3)) for n in range(14)]
    else:
        truth = [g.translation(-150, -2.0 * n - 0.5 * n * n - 60) for n in range(14)]
        aside = [g.translation(20.0 * ((n + 1) // 3), 0) for n in range(14)]
    tex = texture(700, 900, device, 13)
    frames = frames_of([(tex, None, [m @ a for m, a in zip(truth, aside)])], 14, device)
    result = tracks.estimate(frames)
    assert len(moving(result)) == 1
    assert error(moving(result)[0], truth) < 0.15


@pytest.mark.parametrize('redrawn', [1.0, 0.5])
def test_steps_that_carry_a_redraw_stay_on_the_identity(device, redrawn):
    """A cel stepping on threes whose drawing changes at every step, wholly or its top half: the steps are not rigid."""
    back = texture(400, 900, device, 14)
    cel = texture(400, 900, device, 19)
    mask = torch.zeros(400, 900, device=device)
    mask[100:300, 250:500] = 1
    frames = []
    for n in range(18):
        drawn = cel.clone()
        rows = int(100 + 200 * redrawn)
        drawn[:, 100:rows] = texture(400, 900, device, 20 + n // 3)[:, 100:rows]
        step = g.translation(-150 + 14.0 * (n // 3), -60)
        frames.append(frames_of([(back, None, [g.translation(-150, -60)]), (drawn, mask, [step])], 1, device, seed=n)[0])
    result = tracks.estimate(torch.stack(frames))
    assert moving(result) == []


def test_a_stepped_layer_over_a_slow_pan_holds_where_it_holds(device):
    back = offset(-150, -30, pan([-2.0] * 17))
    front = [g.translation(-60 - 15.0 * (n // 3), -40) for n in range(18)]
    mask = torch.zeros(400, 900, device=device)
    mask[100:300, 200:500] = 1
    tex_b, tex_f = texture(400, 900, device, 21), texture(400, 900, device, 22)
    result = tracks.estimate(frames_of([(tex_b, None, back), (tex_f, mask, front)], 18, device))
    found = moving(result)
    assert len(found) == 2
    stepped = min(found, key=lambda t: error(t, front))
    assert tracks.runs(stepped) == [(3 * k, 3 * k + 2) for k in range(6)] and error(stepped, front) < 0.1


def test_a_small_drawing_stepping_over_a_pan_stays_with_the_drawings(device):
    back = offset(-150, -30, pan([-5.0] * 17))
    cel = [g.translation(-60 - 12.0 * (n // 3), -40) for n in range(18)]
    mask = torch.zeros(400, 900, device=device)
    mask[200:224, 160:184] = 1
    tex_b, tex_f = texture(400, 900, device, 23), texture(400, 900, device, 24)
    result = tracks.estimate(frames_of([(tex_b, None, back), (tex_f, mask, cel)], 18, device))
    assert len(moving(result)) == 1 and error(moving(result)[0], back) < 0.1


def test_a_stepped_layer_with_a_shake_on_ones_still_holds(device):
    shake = [g.translation(0.4 * math.sin(2.1 * n), 0.4 * math.cos(1.3 * n)) for n in range(18)]
    xs = [-15.0 * (n // 3) for n in range(18)]
    truth = [g.translation(x - 120, -30) for x in xs]
    tex = texture(400, 900, device, 15)
    result = tracks.estimate(frames_of([(tex, None, [s @ m for s, m in zip(shake, truth)])], 18, device))
    assert len(moving(result)) == 1
    assert tracks.runs(moving(result)[0]) == [(3 * k, 3 * k + 2) for k in range(6)]


def threshold(frames):
    lum, half = tracks._levels(frames)
    return tracks._noise(lum, half, tuple(frames.shape[-2:]))[0]


def test_exact_copies_on_holds_leave_the_threshold_sane(device):
    xs = [-15.0 * (n // 3) for n in range(18)]
    tex = texture(400, 900, device, 16)
    frames = frames_of([(tex, None, [g.translation(x - 120, -30) for x in xs])], 18, device, noise=3.0)
    copies = torch.stack([frames[3 * (n // 3)] for n in range(18)])
    assert threshold(copies) > 0.5 * threshold(frames)
    result = tracks.estimate(copies)
    assert len(moving(result)) == 1
    assert tracks.runs(moving(result)[0]) == [(3 * k, 3 * k + 2) for k in range(6)]


def test_the_threshold_of_a_stepped_scene_comes_from_its_steps(device):
    """Held frames that differ by a tenth of the grain (as encoded holds do) do not set the threshold of a shot that
    steps on threes: it is measured on the pairs that move."""
    xs = [-15.0 * (n // 3) for n in range(18)]
    frames = frames_of([(texture(400, 900, device, 16), None, [g.translation(x - 120, -30) for x in xs])], 18, device,
                       noise=3.0)
    quiet = frames.clone()
    gen = torch.Generator().manual_seed(9)
    for n in [n for n in range(18) if n % 3]:
        tiny = 0.3 * 257 * torch.randn(quiet[n].shape, generator=gen).to(device)
        quiet[n] = (quiet[n - 1].float() + tiny).round().clamp(0, 65535).to(torch.uint16)
    assert threshold(quiet) > 0.8 * threshold(frames)


def test_a_pan_that_stops_for_good_leaves_the_still_frames_to_the_identity(device):
    """A pan of 8 px a frame over 12 frames that then holds still for 60: its chain ends 8 pairs after its last move, so
    the still frames after it are carried by the identity, not by the pan holding on its own region."""
    truth = offset(-60, -60, pan([-8.0] * 12 + [0.0] * 60))
    result = tracks.estimate(frames_of([(texture(400, 900, device, 80), None, truth)], 73, device))
    assert len(moving(result)) == 1 and identity_of(result).support > 0.5


def test_a_track_broken_by_a_long_redraw_is_one_track(device):
    truth = offset(-150, -30, pan([-7.0] * 17))
    tex = texture(400, 900, device, 17)
    frames = frames_of([(tex, None, truth)], 18, device)
    for n in range(6, 10):
        frames[n] = frames_of([(texture(400, 900, device, 40 + n), None, [truth[n]])], 1, device, seed=n)[0]
    result = tracks.estimate(frames)
    assert len(moving(result)) == 1
    assert error(moving(result)[0], truth) < 0.1


def test_a_single_frame_is_the_identity(device):
    tex = texture(400, 900, device, 10)
    result = tracks.estimate(frames_of([(tex, None, [g.translation(-150, -30)])], 1, device))
    assert len(result) == 1 and result[0][1:] == ('identity', SIZE, 0.0)
    assert torch.equal(result[0].matrices, torch.eye(3, dtype=torch.float64, device=device)[None])


def corners_error(track, truth, size):
    est = relative(track)
    truth = truth.cpu()
    true = torch.stack([m @ torch.linalg.inv(truth[0]) for m in truth])
    return float(spread(est, true, size).max())


OPEN = pytest.mark.xfail(reason='the front plane (defocused flat trunks) is not found, see out/agents/tracks2/progress.txt')


@pytest.mark.parametrize('scene', ['pan', 'tilt', 'follow', 'follow_world', 'stepped_parallax', 'stepped_zoom',
                                   pytest.param('multiplane', marks=OPEN)])
def test_synthetic_scenes(device, scene):
    synth = pytest.importorskip('cadence.synth')
    shot = synth.make(scene, (540, 960), 24, 0, device)
    result = tracks.estimate(shot.frames)
    size = tuple(shot.frames.shape[-2:])
    assert len(moving(result)) == len(moving(shot.tracks)), 'one track per motion, no duplicates'
    for truth in shot.tracks:
        if truth.model == 'identity':
            continue
        best = min(result, key=lambda t: corners_error(t, truth.matrices, size))
        print(f'{scene} {truth.model} support {truth.support:.3f}: {corners_error(best, truth.matrices, size):.3f} px')
        assert corners_error(best, truth.matrices, size) < 0.2, scene
        assert tracks.runs(best)[-1][0] <= tracks.runs(truth)[-1][0] + 1, 'comes to rest where the truth does'
        if scene.startswith('stepped'):
            assert tracks.runs(best) == tracks.runs(truth)


def speeds(track):
    m = track.matrices.cpu()
    return (m[1:, :2, 2] - m[:-1, :2, 2]).numpy()


def planes(vs, device, n=97):
    """Frames of planes at speeds `vs`, back to front (the front ones in strips), under a dark flat front plane that
    sweeps past at the start."""
    layers = []
    for i, v in enumerate(vs):
        w = int(400 + abs(v) * n)
        mask = None if i == 0 else torch.zeros(400, w, device=device)
        for x in range(0, w, 50 + 30 * i) if i else ():
            mask[:, x:x + 24] = 1
        layers.append((texture(400, w, device, 30 + i), mask, offset(-10, -60, pan([v] * (n - 1)))))
    cover = torch.zeros(400, 900, device=device)
    cover[:, 400:720] = 1
    layers.append((torch.full((3, 400, 900), 0.06, device=device), cover, offset(-400, -60, pan([-36.0] * (n - 1)))))
    return frames_of(layers, n, device)


def moves(track):
    s = speeds(track)
    return s[np.abs(s).max(1) > 0]


def nearest(found, v):
    return min(found, key=lambda t: abs(float(np.median(moves(t)[:, 0])) - v))


def test_planes_a_few_pixels_apart_are_linked_over_a_long_shot(device):
    """Planes 3.5 px a frame apart, linked on frames 4 apart (on consecutive frames their candidates merge and the
    chains swap planes), all hidden at the start under the front plane: each is one track over the whole shot at its
    own speed, the hidden part included."""
    found = moving(tracks.estimate(planes((-2.0, -5.5, -9.0), device)))
    assert len(found) == 3
    for v in (-2.0, -5.5, -9.0):
        assert abs(speeds(nearest(found, v)) - [v, 0.0]).max() < 0.25


def test_a_plane_slower_than_a_pixel_a_frame_keeps_its_trend_where_snow_hides_it(device):
    """Planes at 0.8, 2.3 and 5.3 px a frame under falling snow, linked on frames 4 apart: where a coarse pair of the
    slowest reads as a redraw, its frames are not judged one by one (a pair does not tell under a pixel of motion from
    holding still, and the plane beside it pulls the measure); they keep its trend."""
    found = moving(tracks.estimate(snowing(planes((-0.8, -2.3, -5.3), device))))
    assert abs(speeds(nearest(found, -0.8)) - [-0.8, 0.0]).max() < 0.25


def test_a_shake_that_bends_the_coarse_line_near_the_ends_is_measured_there(device):
    """A pan on ones linked on frames 4 apart, whose shake makes the line through two coarse moves next to either end of
    the shot miss the next one by 4 px: the chain stops there and the ends are measured, not guessed for 24 frames at
    the speed of one shaken move."""
    n = 97
    shake = {20: 0.1, 24: -0.6, 28: 0.6, 32: -0.2}
    shake |= {96 - k: v for k, v in shake.items()} | {0: 0.0, 96: 0.0}
    dy = np.interp(np.arange(n), sorted(shake), [shake[k] for k in sorted(shake)])
    truth = [g.translation(0, float(y)) @ m for y, m in zip(dy, offset(-60, -60, pan([-11.5] * (n - 1))))]
    found = moving(tracks.estimate(frames_of([(texture(400, 1600, device, 62), None, truth)], n, device)))
    assert len(found) == 1 and error(found[0], truth) < 0.1


@pytest.mark.parametrize('kind', ['shake', 'ease'])
def test_where_coarse_pairs_are_redraws_every_frame_that_shows_the_pan_is_measured(device, kind):
    """Linked on frames 4 apart, a pan some of whose coarse pairs read as redraws (a shake of half a pixel on ones; an
    ease from 18 to 24 px a frame at both ends, which the line through the coarse moves misses) is judged on the frames
    there: each pair is measured where it shows, not given the constant speed of the nearest coarse move."""
    n = 97
    if kind == 'shake':
        speeds, shake = [-11.5] * (n - 1), [g.translation(0.5 * math.sin(2.3 * k), 0.5 * math.cos(3.1 * k)) for k in range(n)]
    else:
        speeds, shake = [-24 + 6 * math.exp(-k / 3) + 6 * math.exp((k + 2 - n) / 3) for k in range(n - 1)], [torch.eye(3)] * n
    truth = [s.double() @ m for s, m in zip(shake, offset(-60, -60, pan(speeds)))]
    tex = texture(400, 1600 if kind == 'shake' else 2800, device, 64 if kind == 'shake' else 63)
    found = moving(tracks.estimate(frames_of([(tex, None, truth)], n, device)))
    assert len(found) == 1 and error(found[0], truth) < 0.2


def test_a_long_eased_pan_comes_to_rest_where_it_does(device):
    """Linked on frames 4 apart, a pan that eases into a rest is spread over the frames along a curve, so it slows down
    and stops where it does rather than a few frames early."""
    shot = pytest.importorskip('cadence.synth').make('pan', (270, 480), 97, 0, device)
    pan = min(moving(tracks.estimate(shot.frames)), key=lambda t: corners_error(t, shot.tracks[0].matrices, (270, 480)))
    assert corners_error(pan, shot.tracks[0].matrices, (270, 480)) < 0.25
    assert abs(tracks.runs(pan)[-1][0] - tracks.runs(shot.tracks[0])[-1][0]) <= 1


def snowing(frames, seed=5):
    """Falling snow over the frames: flakes of 1.5 to 3.5 px falling 3 to 9 px a frame and swaying."""
    gen = torch.Generator().manual_seed(seed)
    x0, y0 = torch.rand(60, generator=gen) * SIZE[1], torch.rand(60, generator=gen) * SIZE[0]
    r, fall = 1.5 + 2 * torch.rand(60, generator=gen), 3 + 6 * torch.rand(60, generator=gen)
    ys, xs = torch.meshgrid(torch.arange(SIZE[0], dtype=torch.float32), torch.arange(SIZE[1], dtype=torch.float32),
                            indexing='ij')
    out = []
    for k, frame in enumerate(frames.float() / 65535):
        snow = torch.zeros(SIZE)
        for x, y, rr in zip(x0 + 4 * torch.sin(0.3 * k + y0), (y0 + fall * k) % SIZE[0], r):
            snow = torch.maximum(snow, torch.exp(-((xs - x) ** 2 + (ys - y) ** 2) / rr ** 2))
        out.append(((frame + 0.2 * snow.to(frame.device)).clamp(0, 1) * 65535).round().to(torch.uint16))
    return torch.stack(out)


@pytest.mark.parametrize('flat', [False, True])
def test_a_dark_low_contrast_slow_plane_under_snow(device, flat):
    """A dark painting (luma 5 to 36 codes) moving a pixel a frame under falling snow, with grain of 1.5 codes: no
    single pixel tells its motion from holding still, its cells do. The same plane flat tells nothing."""
    n = 97
    paint = 0.08 + 0.15 * (texture(400, 600, device, 41) - 0.5)
    if flat:
        paint = torch.full_like(paint, 0.08)
    found = moving(tracks.estimate(snowing(frames_of([(paint, None, offset(-60, -60, pan([-1.0] * (n - 1))))], n,
                                                     device, noise=1.5))))
    if flat:
        assert found == []
    else:
        assert len(found) == 1 and abs(speeds(found[0]) - [-1.0, 0.0]).max() < 0.1


def test_a_band_leaving_the_frame_under_snow_ends_where_it_leaves(device):
    """A band of low contrast paint crosses the frame at 20 px a frame and leaves it at frame 19, over a backdrop at 2
    px a frame, under falling snow: its track keeps its speed to the end, and neither its chain nor its measures take
    up the snow on the sliver of it still in the frame."""
    n = 49
    band = 0.15 + 0.3 * (texture(400, 900, device, 71) - 0.5)
    mask = torch.zeros(400, 900, device=device)
    mask[:, 300:420] = 1
    frames = snowing(frames_of([(texture(400, 900, device, 70), None, offset(-60, -60, pan([-2.0] * (n - 1)))),
                                (band, mask, offset(-40, -60, pan([-20.0] * (n - 1))))], n, device))
    found = moving(tracks.estimate(frames))
    assert len(found) == 2
    for v in (-2.0, -20.0):
        assert abs(moves(nearest(found, v)) - [v, 0.0]).max() < 0.25
    assert tracks.runs(nearest(found, -20.0))[-1][0] <= 20


def test_a_pan_that_stops_dead_holds_where_it_stops(device):
    """Linked on consecutive frames, a tilt that speeds up to 60 px a frame and stops dead at frame 30: the frames past
    its chain show it held, so it holds there; it is not carried on at its guessed speed, whose step would carry its
    region out of the frame (which reads as hidden)."""
    k0, n = 30, 43
    speeds = [-60.0 * (0.08 + 0.92 * k / (k0 - 1)) for k in range(k0)] + [0.0] * (n - 1 - k0)
    truth = [g.translation(-40, -40 + float(y)) for y in np.cumsum([0.0] + speeds)]
    found = moving(tracks.estimate(frames_of([(texture(1300, 464, device, 90), None, truth)], n, device)))
    assert len(found) == 1 and error(found[0], truth) < 0.1


def test_a_measure_the_frames_do_not_prefer_is_not_trusted_over_the_trend(device):
    """At a pair where a track moves, a measured motion over a pixel off its trend is taken only where the frames prefer
    it: on paint with no structure across the motion (vertical stripes) a measure 1.5 px off in y is not, one 0.8 px off
    is; on textured paint that moves 1.5 px down, the measure is."""
    stripes = texture(400, 900, device, 72).mean(1, keepdim=True).expand(-1, 400, -1)
    size, tau = SIZE, 2 / 255
    trend = tracks._shift(g.translation(-20.0, 0.0), size)
    for tex, dy, off, state in ((stripes, 0.0, 1.5, tracks.REDRAW), (stripes, 0.0, 0.8, tracks.MOVE),
                                (texture(400, 900, device, 73), 1.5, 1.5, tracks.MOVE)):
        frames = frames_of([(tex, None, [g.translation(-60, -60), g.translation(-80, -60 + dy)])], 2, device)
        lum = tracks._levels(frames)[0]
        region = torch.ones(SIZE[0] // 8, SIZE[1] // 8)
        assert tracks._judge(lum, 0, region, g.translation(-20.0, off), trend, 0.0, tau, size) == state


def test_a_slide_that_snaps_back_is_not_a_track(device):
    """A front plane slides up 30 px a frame for three frames and snaps back, six times, over a back plane that does
    the same 15 percent slower: a motion that resets is not one track, nothing moves."""
    n = 18
    back = [g.translation(-60, -40 - 25.5 * (k % 3)) for k in range(n)]
    front = [g.translation(-60, -40 - 30.0 * (k % 3)) for k in range(n)]
    mask = torch.zeros(400, 900, device=device)
    mask[100:300, 120:300] = 1
    frames = frames_of([(texture(400, 900, device, 50), None, back), (texture(400, 900, device, 51), mask, front)], n,
                       device)
    assert moving(tracks.estimate(frames)) == []


def test_a_cel_whose_holds_no_curve_predicts_is_left_as_it_is(device):
    """A cel stepping on threes by 12 and 25 px in turn: rigid, but a hold dropped from the curve through the others
    lands 6 px away, so the curve would not show where it is between them."""
    xs = np.cumsum([0] + [12, 25] * 3)
    truth = [g.translation(-150 - float(xs[k // 3]), -30) for k in range(18)]
    found = moving(tracks.estimate(frames_of([(texture(400, 900, device, 52), None, truth)], 18, device)))
    assert found == []


def test_a_tilt_whose_paint_thins_out_is_measured_to_where_it_stops(device):
    """Linked on frames 4 apart, a tilt that eases to a stop over flat dark paint whose detail thins out along it (a
    forest giving way to the night sky): past its chain each frame shows less detail than the track does on average,
    but no less than the frames just before, and the trend through those frames follows the ease, so it is measured to
    where it stops, not carried on at the speed of its last linked pair."""
    n = 97
    speeds = [12.0] * 40 + [12 - 0.6 * k for k in range(1, 11)] + [6.0 - k for k in range(1, 7)]
    truth = [g.translation(-40, -40 - float(y)) for y in np.cumsum([0.0] + speeds + [0.0] * (n - 1 - len(speeds)))]
    thins = torch.linspace(0.4, 0.7, 900, device=device)[:, None]
    detail = torch.sigmoid((texture(900, 500, device, 92)[:1] - thins) / 0.02)
    paint = 0.12 + detail * (texture(900, 500, device, 91) - 0.3)
    found = moving(tracks.estimate(frames_of([(paint, None, truth)], n, device, noise=0.0)))
    assert len(found) == 1 and error(found[0], truth) < 0.2


def retraced(tex, seed, amount=1.0):
    """`tex` (C, H, W) drawn again: every line moved by a smooth random offset of up to `amount` px."""
    gen = torch.Generator().manual_seed(seed)
    h, w = tex.shape[-2:]
    shift = F.interpolate(torch.rand(1, 2, h // 24 + 3, w // 24 + 3, generator=gen) * 2 - 1, (h, w), mode='bicubic',
                          align_corners=True)[0].permute(1, 2, 0).to(tex.device) * amount
    ys, xs = torch.meshgrid(torch.arange(h, device=tex.device), torch.arange(w, device=tex.device), indexing='ij')
    grid = torch.stack([(xs + shift[..., 0]) * 2 / (w - 1) - 1, (ys + shift[..., 1]) * 2 / (h - 1) - 1], -1)
    return F.grid_sample(tex[None], grid[None].float(), align_corners=True, padding_mode='border')[0]


@pytest.mark.parametrize('n', [41, 97])
def test_a_slow_pan_under_a_drawing_retraced_on_threes(device, n):
    """A backdrop panning a quarter of a pixel a frame under a drawing that holds still and is retraced every third
    frame (the shot steps): no pair of close frames tells the pan from holding still, frames 8 apart do."""
    back = offset(-60, -60, pan([-0.25] * (n - 1)))
    mask = torch.zeros(400, 900, device=device)
    mask[90:330, 160:380] = 1
    figure, tex = texture(400, 900, device, 95), texture(400, 900, device, 96)
    frames = torch.cat([frames_of([(tex, None, [back[k]]), (retraced(figure, k // 3), mask, [g.translation(-60, -60)])],
                                  1, device, seed=k) for k in range(n)])
    found = moving(tracks.estimate(frames))
    assert len(found) == 1 and abs(speeds(found[0]) - [-0.25, 0.0]).max() < 0.05


def test_where_nothing_moves_the_identity_keeps_the_support_of_the_close_pairs(device):
    """A still backdrop under a drawing redrawn on threes: frames 8 apart find no motion either, and the identity's
    support is the one read on the shot's own pairs, two in three of which hold (not the one read 8 apart)."""
    mask = torch.zeros(400, 900, device=device)
    mask[90:330, 160:380] = 1
    eye = [g.translation(-60, -60)]
    frames = torch.cat([frames_of([(texture(400, 900, device, 96), None, eye), (texture(400, 900, device, 200 + k // 3),
                                                                               mask, eye)], 1, device, seed=k)
                        for k in range(41)])
    result = tracks.estimate(frames)
    assert moving(result) == [] and identity_of(result).support > 0.5


@pytest.mark.parametrize('redrawn', [False, True])
def test_a_figure_retraced_at_every_step_is_animation_a_slid_cel_is_a_track(device, redrawn):
    """A figure stepping 4 px on threes over a still backdrop. When half of it is drawn again at every step, its lines a
    pixel off, the interval test still follows it but the step does not reproduce it: it stays with the drawings. The
    same figure slid as one cel is a stepped track."""
    back, figure = texture(400, 900, device, 93), texture(400, 900, device, 94)
    mask = torch.zeros(400, 900, device=device)
    mask[120:300, 300:520] = 1
    frames = []
    for n in range(18):
        drawn = figure.clone()
        if redrawn:
            drawn[:, 120:210] = retraced(figure, n // 3)[:, 120:210]
        step = [g.translation(-150 - 4.0 * (n // 3), -60)]
        frames.append(frames_of([(back, None, [g.translation(-150, -60)]), (drawn, mask, step)], 1, device, seed=n)[0])
    found = moving(tracks.estimate(torch.stack(frames)))
    assert len(found) == (0 if redrawn else 1)


def test_a_step_is_judged_on_the_lines_of_a_cel_not_on_its_flat_paint(device):
    """A cel of flat tones with dark lines where they meet, its lines retraced a pixel off at a step: flat paint looks
    the same under any step, so only the points with texture tell that the step does not reproduce the drawing."""
    h, w = SIZE
    gen = torch.Generator().manual_seed(95)
    tone = (F.interpolate(torch.rand(1, 1, h // 64 + 3, w // 64 + 3, generator=gen), (h, w), mode='bicubic',
                          align_corners=True)[0] * 4).floor().clamp(0, 3)
    line = (F.max_pool2d(tone[None], 3, 1, 1) != -F.max_pool2d(-tone[None], 3, 1, 1))[0].float()
    cel = ((0.25 + 0.15 * tone) * (1 - line) + 0.05 * line).expand(3, -1, -1).to(device)
    eye, step = torch.eye(3, dtype=torch.float64), g.translation(-4.0, 0.0)
    shares = []
    for later in (cel, retraced(cel, 7)):
        frames = torch.cat([frames_of([(cel, None, [eye])], 1, device), frames_of([(later, None, [step])], 1, device, seed=1)])
        region = torch.ones(h // 8, w // 8)
        shares.append(tracks._redrawn(tracks._levels(frames)[0], [eye, step], {0: tracks.MOVE}, {0: region}, 3 / 255))
    assert shares[0] < 0.05 and shares[1] > tracks.REDRAWN


def test_a_pan_on_ones_does_not_continue_a_drawing_that_steps():
    """A pan cut into two chains (pairs 0-8 and 10-14) and a weaker drawing stepping on threes (moves at 4 and 7) whose
    last step lies 6 px from the later half's first move, inside the wide tolerance of a stepped chain: the later half
    moves on ones, so it does not continue the drawing, and the two halves of the pan are one track."""
    eye, pan = torch.eye(3, dtype=torch.float64), g.translation(-18.0, 5.0)
    pairs = [tracks.Pair(torch.stack([eye, pan, g.translation(-12.0, 8.0), g.translation(-30.0, 4.0)]),
                         ['identity'] + ['translation'] * 3, torch.zeros(4), torch.zeros(4, 1, 1)) for _ in range(15)]

    def chain(states, picks):
        return tracks.Chain(states, picks, {q: torch.zeros(1, 1) for q in states})
    first = chain({q: tracks.MOVE for q in range(9)}, {q: 1 for q in range(9)})
    later = chain({q: tracks.MOVE for q in range(10, 15)}, {q: 1 for q in range(10, 15)})
    drawing = chain({4: tracks.MOVE, 5: tracks.HOLD, 6: tracks.HOLD, 7: tracks.MOVE}, {4: 3, 7: 2})
    merged = tracks._merge([first, later, drawing], pairs, SIZE)
    assert len(merged) == 2 and any(0 in c.picks and 14 in c.picks for c in merged)


def test_a_pan_that_is_a_seed_on_half_the_pairs_eight_frames_apart_is_one_track(device, monkeypatch):
    """A pan on ones that close frames do not show (no seed) and that is a seed on three of six pairs 8 frames apart (on
    the others its peak is under its bound, as soft clouds are; three moves and three redraws are no track): the trend
    refined on the track's region is a candidate on the other pairs, so the pan is one track over the whole shot."""
    truth = offset(-150, -30, pan([-2.0] * 48))
    frames = frames_of([(texture(400, 900, device, 60), None, truth)], 49, device)
    pairs = tracks._pairs

    def few(lum, half, seeds, tau, **kw):
        keep = {1, 2, 3} if len(seeds) == 6 else set()
        return pairs(lum, half, [s if p in keep else (s[0][:1], s[1][:1]) for p, s in enumerate(seeds)], tau, **kw)
    monkeypatch.setattr(tracks, '_pairs', few)
    found = moving(tracks.estimate(frames))
    assert len(found) == 1 and error(found[0], truth) < 0.1


def test_a_trend_refined_off_the_line_lands_at_the_speed_of_the_nearest_move(device):
    """A pan on ones at -10 px a pair whose second move was read 1.2 px fast, then three pairs with no seed: the line
    through the two moves misses the pan by 2.4 px and more, the trend refined on the region lands at the speed of the
    nearest move, and the chain moves on those pairs at the pan's speed."""
    truth = offset(-150, -30, pan([-10.0] * 8))
    frames = frames_of([(texture(400, 900, device, 61), None, truth)], 9, device)
    lum, half = tracks._levels(frames)
    tau = tracks._noise(lum, half, SIZE)[0]
    pairs = tracks._pairs(lum, half, tracks._seeds(half[:-1], half[1:], SIZE), tau)
    k = [int(np.argmin([abs(float(m[0, 2]) + 10) for m in pr.matrices])) for pr in pairs]
    pairs[2].matrices[k[2]] = g.translation(-11.2, 0.0)
    for q in (3, 4, 5):
        pairs[q] = tracks.Pair(pairs[q].matrices[:1], pairs[q].models[:1], pairs[q].support[:1], pairs[q].decisive[:1])
    chain = tracks._follow(lum, pairs, 1, k[1], set(), tau, SIZE, True, False)
    assert all(chain.states.get(q) == tracks.MOVE for q in (3, 4, 5))
    assert all(abs(float(pairs[q].matrices[chain.picks[q]][0, 2]) + 10) < 0.25 for q in (3, 4, 5))


def test_a_pan_that_ends_on_redraws_is_extended_to_the_end_of_the_shot(device, monkeypatch):
    """A pan on ones whose seed is under its bound on pairs 8, 9 and 11 to 16 (its chain ends on a move after two
    redraws, at pair 10): past the chain each frame is measured while it shows the pan moving, so the pan is one track
    to the end of the shot, not held for its last seven frames."""
    truth = offset(-150, -30, pan([-9.0] * 17))
    frames = frames_of([(texture(400, 900, device, 62), None, truth)], 18, device)
    pairs = tracks._pairs

    def few(lum, half, seeds, tau, **kw):
        gone = {8, 9, 11, 12, 13, 14, 15, 16}
        return pairs(lum, half, [(s[0][:1], s[1][:1]) if p in gone else s for p, s in enumerate(seeds)], tau, **kw)
    monkeypatch.setattr(tracks, '_pairs', few)
    found = moving(tracks.estimate(frames))
    assert len(found) == 1 and error(found[0], truth) < 0.1


def a_pair(device, side):
    """Luma of two frames over a still textured backdrop in which a square of `side` px of another painting slides -10
    px, the threshold, their pair with the identity as its only candidate, and the cells of the square."""
    mask = torch.zeros(400, 900, device=device)
    mask[100:100 + side, 200:200 + side] = 1
    eye = g.translation(-60, -60)
    frames = frames_of([(texture(400, 900, device, 63), None, [eye, eye]),
                        (texture(400, 900, device, 64), mask, [eye, g.translation(-70, -60)])], 2, device)
    lum, half = tracks._levels(frames)
    tau = tracks._noise(lum, half, SIZE)[0]
    region = torch.zeros(SIZE[0] // 8, SIZE[1] // 8)
    region[5:5 + side // 8, 18:18 + side // 8] = 1
    eye = torch.eye(3, dtype=torch.float64)
    return lum, half, tau, tracks._pairs(lum, half, [(eye[None], ['identity'])], tau)[0], region


def test_a_refined_trend_is_a_candidate_only_where_it_explains_as_much_as_a_seed(device):
    """The trend of a chain refined on its region is a new candidate where it explains decisively twice the share a seed
    needs (a square of 160 px moved), not where it explains less (a square of 28 px: 0.005 of the frame, more than one
    seed needs; junk proposals on ep-a344's blurred trees explained up to 0.006, the real ones 0.009 and more)."""
    trend = tracks._shift(g.translation(-10.0, 0.0), SIZE)
    for side, found in ((28, False), (160, True)):
        lum, _, tau, pair, region = a_pair(device, side)
        got = tracks._proposed(lum, pair, 0, region, (trend, trend), 1.5, 'translation', tau, set())
        assert (got is not None) == found and (not found or len(got[0].matrices) == 2)


def test_a_refined_trend_takes_the_seed_it_lands_on(device):
    """A trend 1.5 px off a seed, refined, lands on it: the seed is the candidate (no copy of it is added), unless another
    chain moves with it."""
    lum, half, tau, _, region = a_pair(device, 160)
    ms = torch.stack([torch.eye(3, dtype=torch.float64), g.translation(-10.0, 0.0)])
    pair = tracks._pairs(lum, half, [(ms, ['identity', 'translation'])], tau)[0]
    trend = tracks._shift(g.translation(-11.5, 0.0), SIZE)
    got = tracks._proposed(lum, pair, 0, region, (trend, trend), 1.6, 'translation', tau, set())
    assert got is not None and got[1] == 1 and len(got[0].matrices) == 2
    assert tracks._proposed(lum, pair, 0, region, (trend, trend), 1.6, 'translation', tau, {1}) is None


def test_a_chain_of_one_move_takes_no_refined_trend(device):
    """From a single move there is no trend to refine: where the next pair's seed is missing and the paint moves 2 px
    faster (inside the wide tolerance of a chain that is not on ones), the pair is not a move at that speed."""
    truth = offset(-150, -30, pan([-10.0, -12.0]))
    frames = frames_of([(texture(400, 900, device, 65), None, truth)], 3, device)
    lum, half = tracks._levels(frames)
    tau = tracks._noise(lum, half, SIZE)[0]
    pairs = tracks._pairs(lum, half, tracks._seeds(half[:-1], half[1:], SIZE), tau)
    pairs[1] = tracks.Pair(pairs[1].matrices[:1], pairs[1].models[:1], pairs[1].support[:1], pairs[1].decisive[:1])
    k = int(np.argmin([abs(float(m[0, 2]) + 10) for m in pairs[0].matrices]))
    chain = tracks._follow(lum, pairs, 0, k, set(), tau, SIZE, True, False)
    assert chain.states.get(1) != tracks.MOVE


def test_a_refined_trend_is_not_pulled_by_grain_fixed_to_the_screen(device):
    """Soft paint (a tenth of the usual contrast) panning 10 px under grain of 2 codes fixed to the screen: the trend,
    refined as candidates are (at half resolution, where the grain averages out), lands on the paint's motion."""
    truth = offset(-150, -30, pan([-10.0]))
    clean = frames_of([(0.3 + 0.1 * (texture(400, 900, device, 66) - 0.5), None, truth)], 2, device, noise=0.0).float()
    grain = 2.0 * 65535 / 255 * torch.randn(clean.shape[1:], generator=torch.Generator().manual_seed(3)).to(device)
    lum, half = tracks._levels((clean + grain).clamp(0, 65535).round().to(torch.uint16))
    tau = tracks._noise(lum, half, SIZE)[0]
    pair = tracks._pairs(lum, half, [(torch.eye(3, dtype=torch.float64)[None], ['identity'])], tau)[0]
    trend = tracks._shift(g.translation(-11.0, 0.0), SIZE)
    got = tracks._proposed(lum, pair, 0, torch.ones(SIZE[0] // 8, SIZE[1] // 8), (trend, trend), 1.6, 'translation',
                           tau, set())
    assert got is not None and abs(float(got[0].matrices[got[1]][0, 2]) + 10) < 0.1


def test_a_coarse_redraw_takes_the_trend_not_the_slide_of_a_drawing_in_front(device, monkeypatch):
    """Soft paint panning 3 px a frame that only pairs 8 frames apart show, the pair over frames 8 to 16 a redraw (no
    seed, as soft paint under its bound), and over frames 9 to 15 a sharp drawing over most of the frame sliding 1 px a
    frame: those frames take the trend of the moves around them, not the drawing's slide (ep-a120: a cloud track slowed
    to 0.9 px a frame under a head slid on threes, where frames judged one by one took the head's steps)."""
    truth = offset(-150, -30, pan([3.0] * 32))
    mask = torch.zeros(400, 900, device=device)
    mask[20:380, 315:880] = 1
    slide = [g.translation(-200.0 + n - 9 if 9 <= n <= 15 else 5000.0, -60.0) for n in range(33)]
    frames = frames_of([(0.4 + 0.3 * (texture(400, 900, device, 70) - 0.5), None, truth),
                        (texture(400, 900, device, 71), mask, slide)], 33, device)
    pairs = tracks._pairs

    def few(lum, half, seeds, tau, **kw):
        keep = {0, 2, 3} if len(seeds) == 4 else set()
        return pairs(lum, half, [s if p in keep else (s[0][:1], s[1][:1]) for p, s in enumerate(seeds)], tau, **kw)
    monkeypatch.setattr(tracks, '_pairs', few)
    monkeypatch.setattr(tracks, '_proposed', lambda *args: None)
    found = moving(tracks.estimate(frames))
    assert len(found) == 1 and error(found[0], truth) < 1


def test_a_short_tilt_that_slows_down_sharply_is_one_track(device):
    """A tilt on ones short enough to be linked on consecutive frames speeds up to 60 px a frame, then drops to 40 between
    two pairs: the line through its moves misses the next one by 18 px, and the frames, read under it, show the move."""
    v = [-5.0 - 2.75 * k for k in range(20)] + [-58.0, -60.0, -60.0, -59.0, -40.0, -32.0, -25.0, -19.0, -14.0, -10.0, -7.0,
                                                -4.0]
    truth = [g.translation(-40, -40 + float(y)) for y in np.cumsum([0.0] + v)]
    found = moving(tracks.estimate(frames_of([(texture(1300, 464, device, 90), None, truth)], len(truth), device)))
    assert len(found) == 1 and error(found[0], truth) < 0.1


def test_a_candidate_off_the_trend_the_frames_do_not_prefer_is_no_move(device):
    """A chain of one move at -10 px whose region covers the whole frame, over a cel on 60 percent of it sliding at -16: where
    its own seed is missing, the cel's motion explains most of the region, but the trend is the closer on 40 percent of
    it, so on a short shot on ones the pair is not a move at the cel's speed."""
    mask = torch.zeros(400, 900, device=device)
    mask[:, 300:900] = 1
    frames = frames_of([(texture(400, 900, device, 67), None, offset(-150, -30, pan([-10.0] * 2))),
                        (texture(400, 900, device, 68), mask, offset(-150, -30, pan([-16.0] * 2)))], 3, device)
    lum, half = tracks._levels(frames)
    tau = tracks._noise(lum, half, SIZE)[0]
    pairs = tracks._pairs(lum, half, tracks._seeds(half[:-1], half[1:], SIZE), tau)
    near = [[abs(float(m[0, 2]) - v) for m in pr.matrices] for pr, v in zip(pairs, (-10, -10))]
    k, front = int(np.argmin(near[0])), int(np.argmin([abs(float(m[0, 2]) + 16) for m in pairs[1].matrices]))
    assert near[0][k] < 0.5 and abs(float(pairs[1].matrices[front][0, 2]) + 16) < 0.5
    decisive = pairs[0].decisive.clone()
    decisive[k] = 1.0
    pairs[0] = pairs[0]._replace(decisive=decisive)
    pairs[1] = tracks.Pair(pairs[1].matrices[[0, front]], [pairs[1].models[0], pairs[1].models[front]],
                           pairs[1].support[[0, front]], pairs[1].decisive[[0, front]])
    assert tracks._follow(lum, pairs, 0, k, set(), tau, SIZE, False, True).states.get(1) != tracks.MOVE


def no_seeds_on(gone, count):
    """A `_pairs` that drops every candidate but the identity on the pairs `gone` of the linking with `count` pairs."""
    pairs = tracks._pairs

    def few(lum, half, seeds, tau, **kw):
        drop = gone if len(seeds) == count else set()
        return pairs(lum, half, [(s[0][:1], s[1][:1]) if p in drop else s for p, s in enumerate(seeds)], tau, **kw)
    return few


def test_past_its_chain_a_pan_is_not_held_by_a_drawing_held_in_front(device, monkeypatch):
    """A pan of 9 px a frame under a drawing that holds still over the left two thirds of the frame, its seeds under their
    bound on the last twelve pairs: past its chain each frame is measured while the pan shows moving, and its region
    carried along, which slides under the drawing, does not make the pan hold where the drawing does."""
    truth = offset(-150, -30, pan([-9.0] * 29))
    mask = torch.zeros(400, 900, device=device)
    mask[:, 100:400] = 1
    frames = frames_of([(texture(400, 900, device, 74), None, truth), (texture(400, 900, device, 75), mask,
                                                                         [g.translation(-150, -30)] * 30)], 30, device)
    monkeypatch.setattr(tracks, '_pairs', no_seeds_on(set(range(17, 29)), 29))
    found = moving(tracks.estimate(frames))
    assert len(found) == 1 and error(found[0], truth) < 0.1


def test_a_chain_ends_before_a_snap_back(device):
    """A pan of 10 px a frame that snaps back 30 px over one pair and goes on: following it from its second pair, the
    pair where a motion against its trend explains its region ends the chain there (a reset is not a redraw)."""
    xs = [0.0, 10.0, 20.0, 30.0, 0.0, 10.0, 20.0, 30.0]
    truth = [g.translation(-150 + x, -30) for x in xs]
    frames = frames_of([(texture(400, 900, device, 77), None, truth)], len(xs), device)
    lum, half = tracks._levels(frames)
    tau = tracks._noise(lum, half, SIZE)[0]
    pairs = tracks._pairs(lum, half, tracks._seeds(half[:-1], half[1:], SIZE), tau)
    k = int(np.argmin([abs(float(m[0, 2]) - 10) for m in pairs[1].matrices]))
    assert max(tracks._follow(lum, pairs, 1, k, set(), tau, SIZE, False, False).states) == 2


@pytest.mark.parametrize('soft, move, taken', [(False, 12.0, True), (False, 5.0, True), (False, 1.2, False),
                                                (True, 12.0, False)])
def test_a_change_of_speed_off_the_line(device, soft, move, taken):
    """In a short shot on ones, a candidate far off the trend of a chain whose nearest move is 12 px down and right, and
    that the frames prefer, is that move at another speed: at 0.42 of it (s1-day-pan's tilt eases in from 6.4 to 2.7 px
    a frame), not at a tenth (a stop: ep-a190's 100 px slide did not slow to the 1.8 px drift of the whole frame), and
    not on soft ground that shows texture on 2 percent of the region, where a few pixels prefer it (ep-a381: pieces of
    a zoom over soft ground were linked as a translation of a corner)."""
    paint = texture(400, 900, device, 82)
    if soft:
        coarse = torch.rand(1, 3, 11, 21, generator=torch.Generator().manual_seed(82))
        paint = 0.3 + 0.15 * (F.interpolate(coarse, (400, 900), mode='bicubic', align_corners=True)[0].to(device) - 0.5)
    frames = frames_of([(paint, None, [g.translation(-150, -60), g.translation(-150 - move, -60 - move)])], 2, device)
    trend, nearest = (tracks._shift(g.translation(-12.0, v), SIZE) for v in (-7.0, -12.0))
    region = torch.ones(SIZE[0] // 8, SIZE[1] // 8)
    m = g.translation(-move, -move)
    assert tracks._speeds(tracks._levels(frames)[0], 0, region, m, trend, nearest, 1.6, 2 / 255) == taken


def test_a_short_shot_that_rests_and_then_moves_does_not_jump(device):
    """A short shot on ones (linked on consecutive frames) whose backdrop slides (-30, 40) px under flat paint at its
    first pair, the strongest seed of the shot, and that then drifts (2.5, 1.25) px a frame as one image (ep-a190): the
    drift is no change of speed of the slide, so the track rests at the first pair and drifts after."""
    drift = (2.5, 1.25)
    front = [g.translation(-150 + drift[0] * max(k - 1, 0), -30 + drift[1] * max(k - 1, 0)) for k in range(12)]
    back = [g.translation(-30.0 if k else 0.0, 40.0 if k else 0.0) @ f for k, f in enumerate(front)]
    mask = torch.zeros(400, 900, device=device)
    mask[:, :330] = 1
    paint = 0.4 + 0.3 * (texture(400, 900, device, 80) - 0.5)
    frames = frames_of([(paint, None, back), (torch.full((3, 400, 900), 0.35, device=device), mask, front)], 12, device)
    found = moving(tracks.estimate(frames))
    assert len(found) == 1 and abs(speeds(found[0])[0]).max() < 0.1 and abs(speeds(found[0])[1:] - drift).max() < 0.1
