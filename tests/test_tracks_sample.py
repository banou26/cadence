import math

import numpy as np
import torch

from cadence import geometry as g
from cadence import tracks
from cadence.model import Track

SIZE = (108, 192)


def track_of(matrices, model):
    return Track(torch.stack(matrices), model, SIZE)


def test_a_track_on_ones_passes_through_every_frame():
    t = track_of([g.translation(-25.0 * n + 0.1 * n * n, 0.3 * n) for n in range(8)], 'translation')
    for n in range(8):
        assert torch.allclose(tracks.sample(t, n), t.matrices[n], atol=1e-9)
    mid = tracks.sample(t, 3.4)
    assert t.matrices[4][0, 2] < mid[0, 2] < t.matrices[3][0, 2]


def test_constant_speed_is_interpolated_exactly():
    t = track_of([g.translation(-11.5 * n, 0) for n in range(6)], 'translation')
    assert abs(float(tracks.sample(t, 2.4)[0, 2]) + 11.5 * 2.4) < 1e-9


def test_a_stepped_track_passes_through_the_centre_of_each_hold():
    steps = [0.0, 0.0, 0.0, 30.0, 30.0, 30.0, 60.0, 60.0, 60.0]
    t = track_of([g.translation(x, 0) for x in steps], 'translation')
    assert tracks.runs(t) == [(0, 2), (3, 5), (6, 8)]
    assert float(tracks.sample(t, 1.0)[0, 2]) == 0.0
    assert float(tracks.sample(t, 4.0)[0, 2]) == 30.0
    assert abs(float(tracks.sample(t, 2.5)[0, 2]) - 15.0) < 1e-9
    xs = [float(tracks.sample(t, 1 + 0.1 * k)[0, 2]) for k in range(61)]
    assert all(b >= a for a, b in zip(xs, xs[1:]))


def test_a_rest_holds_still_and_nothing_overshoots():
    xs = [0.0] * 7 + [10.0, 20.0, 30.0] + [30.0] * 6
    t = track_of([g.translation(x, 0) for x in xs], 'translation')
    assert all(float(tracks.sample(t, 0.5 * k)[0, 2]) == 0.0 for k in range(13))
    assert all(0.0 <= float(tracks.sample(t, 6 + 0.05 * k)[0, 2]) <= 30.0 for k in range(80))
    assert float(tracks.sample(t, 14.3)[0, 2]) == 30.0


def test_past_its_ends_the_track_moves_on_while_its_frames_are_shown_and_then_holds():
    t = track_of([g.translation(-5.0 * n, 0) for n in range(4)], 'translation')
    assert abs(float(tracks.sample(t, -0.4)[0, 2]) - 2.0) < 1e-9
    assert abs(float(tracks.sample(t, 3.3)[0, 2]) + 16.5) < 1e-9
    assert torch.equal(tracks.sample(t, -3.0), tracks.sample(t, -0.5)) and abs(float(tracks.sample(t, -0.5)[0, 2]) - 2.5) < 1e-9
    assert torch.equal(tracks.sample(t, 9.0), tracks.sample(t, 3.5))
    stepped = track_of([g.translation(x, 0) for x in (0.0, 0.0, 0.0, 30.0, 30.0, 30.0, 60.0, 60.0, 60.0)], 'translation')
    assert abs(float(tracks.sample(stepped, 0.0)[0, 2]) + 10.0) < 1e-9 and abs(float(tracks.sample(stepped, 8.0)[0, 2]) - 70.0) < 1e-9
    rested = track_of([g.translation(x, 0) for x in [0.0] * 7 + [10.0, 20.0, 30.0]], 'translation')
    assert float(tracks.sample(rested, -0.5)[0, 2]) == 0.0


def test_a_zoom_about_the_centre_stays_centred_between_frames():
    cx, cy = (SIZE[1] - 1) / 2, (SIZE[0] - 1) / 2
    t = track_of([g.about(g.similarity(1.03 ** n, 0, 0, 0), cx, cy) for n in range(6)], 'similarity')
    m = tracks.sample(t, 2.5)
    centre = g.apply(m, torch.tensor([[cx, cy]], dtype=torch.float64))[0]
    assert (centre - torch.tensor([cx, cy], dtype=torch.float64)).abs().max() < 1e-6
    scale = float(m[0, 0] / m[2, 2])
    assert 1.03 ** 2 < scale < 1.03 ** 3 and abs(float(m[0, 1])) < 1e-9
    assert torch.allclose(tracks.sample(t, 3.0), t.matrices[3], atol=1e-9)


def test_steps_into_and_out_of_a_rest_take_as_long_as_the_steps_beside_them():
    xs = [0.0] * 7 + [30.0] * 3 + [60.0] * 3 + [90.0] * 7
    t = track_of([g.translation(x, 0) for x in xs], 'translation')
    assert float(tracks.sample(t, 4.9)[0, 2]) == 0.0
    assert float(tracks.sample(t, 5.5)[0, 2]) > 0.0
    assert abs(float(tracks.sample(t, 8.0)[0, 2]) - 30.0) < 1e-9
    assert float(tracks.sample(t, 13.5)[0, 2]) < 90.0
    assert float(tracks.sample(t, 14.0)[0, 2]) == 90.0


def test_a_knot_of_a_smooth_track_is_where_the_others_put_it():
    """Eased pans, steps on threes then twos and an accelerating zoom predict their own knots within a pixel; steps of
    12 and 25 px in turn miss by about 6."""
    cx, cy = (SIZE[1] - 1) / 2, (SIZE[0] - 1) / 2
    eased = [g.translation(-30 * (1 - math.cos(math.pi * n / 15)), 0) for n in range(16)]
    hold = [n // 3 if n < 9 else 3 + (n - 9) // 2 for n in range(17)]
    zoom = [g.about(g.similarity(1.004 ** k * 1.003 ** (k * k), 0, 0, 0), cx, cy) for k in hold]
    steps = [g.translation(-14.0 * k - 0.5 * k * k, 0) for k in hold]
    xs = np.cumsum([0] + [12, 25] * 3)
    shuttle = [g.translation(-float(xs[n // 3]), 0) for n in range(21)]
    for ms, model in ((eased, 'translation'), (steps, 'translation'), (zoom, 'similarity')):
        assert tracks._misses(track_of(ms, model)) < 1
    assert tracks._misses(track_of(shuttle, 'translation')) > 5


def test_a_cached_curve_is_the_curve_made_afresh_and_goes_with_its_matrices():
    def afresh(t: Track, x: float) -> torch.Tensor:
        tracks._KNOWN.clear()
        return tracks.sample(t, x)
    cx, cy = (SIZE[1] - 1) / 2, (SIZE[0] - 1) / 2
    pan = track_of([g.translation(-25.0 * n + 0.1 * n * n, 0.3 * n) for n in range(8)], 'translation')
    zoom = track_of([g.about(g.similarity(1.03 ** (n // 2), 0.01 * n, 2.0 * n, 0), cx, cy) for n in range(8)], 'similarity')
    times = [-0.7, 0.0, 1.3, 2.5, 4.0, 6.6, 7.9]
    tried = [pan, zoom, pan._replace(model='similarity'), zoom._replace(size=(SIZE[0] + 2, SIZE[1]))]
    want = [[afresh(t, x) for x in times] for t in tried]
    for k, x in enumerate(times):
        for t, w in zip(tried, want):
            assert torch.equal(tracks.sample(t, x), w[k])
    pan.matrices[4:] = pan.matrices[3]
    assert torch.equal(tracks.sample(pan, 5.0), pan.matrices[3])
    before = len(tracks._KNOWN)
    tracks.sample(zoom._replace(matrices=zoom.matrices.clone()), 2.5)
    assert len(tracks._KNOWN) == before


def test_with_ends_before_its_first_knot_and_after_its_last_the_track_holds_there():
    t = track_of([g.translation(-5.0 * n, 0) for n in range(4)], 'translation')
    assert torch.equal(tracks.sample(t, -0.4, ends=True), t.matrices[0].double()) and torch.equal(tracks.sample(t, -3.0, ends=True), tracks.sample(t, 0.0, ends=True))
    assert abs(float(tracks.sample(t, 3.3, ends=True)[0, 2]) + 15.0) < 1e-9 and torch.equal(tracks.sample(t, 9.0, ends=True), tracks.sample(t, 3.0, ends=True))
    stepped = track_of([g.translation(x, 0) for x in (0.0, 0.0, 0.0, 30.0, 30.0, 30.0, 60.0, 60.0, 60.0)], 'translation')
    assert float(tracks.sample(stepped, 0.0, ends=True)[0, 2]) == 0.0 and float(tracks.sample(stepped, 1.0, ends=True)[0, 2]) == 0.0
    assert float(tracks.sample(stepped, 8.0, ends=True)[0, 2]) == 60.0 and 0.0 < float(tracks.sample(stepped, 2.0, ends=True)[0, 2]) < 30.0
    rested = track_of([g.translation(x, 0) for x in [0.0] * 7 + [10.0, 20.0, 30.0]], 'translation')
    assert float(tracks.sample(rested, -0.5, ends=True)[0, 2]) == 0.0 and float(tracks.sample(rested, 9.5, ends=True)[0, 2]) == 30.0
