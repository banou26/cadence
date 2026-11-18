import math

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


def relative(t):
    m = t.matrices.cpu()
    return torch.stack([mm @ torch.linalg.inv(m[0]) for mm in m])


def error(t, truth):
    return float(tracks._spread(relative(t), torch.stack([m @ torch.linalg.inv(truth[0]) for m in truth]), SIZE).max())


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
        assert errors[0] < 0.1 and errors[1] > 10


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


def test_a_stepped_layer_holds_exactly_and_steps_where_it_steps(device):
    xs = [-15.0 * (n // 3) - 0.4 * (n // 3) ** 2 for n in range(18)]
    truth = [g.translation(x - 120, -30) for x in xs]
    tex = texture(400, 900, device, 6)
    result = tracks.estimate(frames_of([(tex, None, truth)], 18, device))
    assert len(moving(result)) == 1
    track = moving(result)[0]
    assert tracks.runs(track) == [(3 * k, 3 * k + 2) for k in range(6)]
    assert error(track, truth) < 0.05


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


def test_a_single_frame_is_the_identity(device):
    tex = texture(400, 900, device, 10)
    result = tracks.estimate(frames_of([(tex, None, [g.translation(-150, -30)])], 1, device))
    assert len(result) == 1 and result[0][1:] == ('identity', SIZE, 0.0)
    assert torch.equal(result[0].matrices, torch.eye(3, dtype=torch.float64, device=device)[None])


def corners_error(track, truth, size):
    est = relative(track)
    truth = truth.cpu()
    true = torch.stack([m @ torch.linalg.inv(truth[0]) for m in truth])
    return float(tracks._spread(est, true, size).max())


OPEN = pytest.mark.xfail(reason='not reliably solved yet, see out/agents/tracks/progress.txt')


@pytest.mark.parametrize('scene', ['pan', 'tilt', 'follow', pytest.param('stepped_parallax', marks=OPEN),
                                   pytest.param('multiplane', marks=OPEN), pytest.param('stepped_zoom', marks=OPEN)])
def test_synthetic_scenes(device, scene):
    synth = pytest.importorskip('cadence.synth')
    shot = synth.make(scene, (540, 960), 24, 0, device)
    result = tracks.estimate(shot.frames)
    size = tuple(shot.frames.shape[-2:])
    for truth in shot.tracks:
        if truth.model == 'identity':
            continue
        best = min(corners_error(t, truth.matrices, size) for t in result)
        print(f'{scene} {truth.model} support {truth.support:.3f}: {best:.3f} px')
        assert best < 0.25, f'{scene}: {best:.3f} px'
