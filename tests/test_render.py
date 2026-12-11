import math

import pytest
import torch

from cadence import evaluate, render, synth, tracks
from cadence import geometry as g
from cadence.io import to_float
from cadence.model import Layer, Track

SIZE = (72, 112)


def track_of(matrices, model='translation', support=1.0):
    return Track(torch.stack(matrices), model, SIZE, support)


def pattern(u, v):
    gen = torch.Generator().manual_seed(7)
    freq = (torch.rand(3, 3, 2, generator=gen) - 0.5) * 0.16
    phase = torch.rand(3, 3, generator=gen) * 2 * math.pi
    channels = []
    for c in range(3):
        value = torch.full_like(u, 0.5)
        for k in range(3):
            value = value + 0.12 * torch.cos(2 * math.pi * (freq[c, k, 0] * u + freq[c, k, 1] * v) + phase[c, k])
        channels.append(value)
    return torch.stack(channels).float()


def coords(matrix, device):
    return g.grid(torch.linalg.inv(matrix), SIZE, device)


def picture(matrix, device, tag=0.0):
    return pattern(*coords(matrix, device)) + tag


def shot(track, device, tag=0.0):
    return torch.stack([picture(m, device, tag * n) for n, m in enumerate(track.matrices)])


def test_times_are_exact_and_five_per_two_frames():
    t = render.times(6)
    assert len(t) == 15 and len(render.times(2)) == 5 and len(render.times(7)) == 18
    assert t[:6] == [0.0, 0.4, 0.8, 1.2, 1.6, 2.0]
    assert t[5] == 2.0 and t[10] == 4.0 and all(x < 6 for x in t)
    assert len(render.times(10, 24, 60)) == 25
    assert [math.floor(x) for x in render.times(1000)][::5] == list(range(0, 1000, 2))


def test_the_nearest_frame_is_shown_from_half_a_frame_before_to_half_a_frame_after():
    assert [render.nearest(t, 4) for t in (0.0, 0.4, 0.49, 0.5, 0.8, 1.2, 2.5, 2.9, 3.0, 3.4, 3.6, 7.0)] == \
        [0, 0, 0, 1, 1, 1, 3, 3, 3, 3, 3, 3]
    assert [render.nearest(t, 1000) for t in render.times(1000)][:6] == [0, 0, 1, 1, 2, 2]


def test_single_is_the_source_at_whole_t_and_the_moved_picture_between(device):
    track = track_of([g.translation(-7.3 * n, 1.1 * n) for n in range(5)])
    frames = shot(track, device)
    for n in range(5):
        assert torch.equal(render.single(frames, track, n), frames[n])
    for t in (0.4, 1.2, 2.8, 3.6):
        truth = picture(tracks.sample(track, t), device)
        out = render.single(frames, track, t)
        assert (out - truth)[:, 8:-8, 8:-8].abs().max() < 2e-3
        assert (frames[render.nearest(t, 5)] - truth)[:, 4:-4, 4:-4].abs().max() > 0.02


def test_single_reads_the_nearest_frame(device):
    track = track_of([g.translation(-4.0 * n, 0) for n in range(4)])
    frames = shot(track, device, tag=0.05)
    for t, n in ((0.4, 0), (0.6, 1), (1.6, 2), (2.2, 2)):
        truth = picture(tracks.sample(track, t), device) + 0.05 * n
        assert (render.single(frames, track, t) - truth)[:, 8:-8, 8:-8].abs().max() < 2e-3, t


def test_single_reads_uint16_frames(device):
    track = track_of([g.translation(-5.5 * n, 0) for n in range(3)])
    frames = (shot(track, device).clamp(0, 1) * 65535).round().to(torch.uint16)
    assert torch.equal(render.single(frames, track, 1.0), to_float(frames[1]))


def test_border_pixels_come_from_the_nearest_frame_in_time(device):
    track = track_of([g.translation(x, 0) for x in (0.0, 0.0, 60.0, 0.0, 0.0)])
    frames = shot(track, device, tag=0.01)
    out = render.single(frames, track, 1.6)
    width = math.ceil(60 - float(tracks.sample(track, 1.6)[0, 2]))
    assert width > 4
    truth = picture(tracks.sample(track, 1.6), device)
    assert (out - truth - 0.01 * 1)[:, :, -width:].abs().max() < 2e-3
    assert (out - truth - 0.01 * 2)[:, :, 4:-width - 4].abs().max() < 2e-3


def test_the_warp_handed_on_is_the_frame_moved_alone_and_the_only_one_kept(device):
    """`warped` holds one image, the frame just moved by its track before any border is filled: the fill does not write
    into it, and what an earlier render left there is dropped, so nothing of another frame, instant or shot stays."""
    track = track_of([g.translation(-7.5 * n, 0) for n in range(6)])
    frames = shot(track, device)
    warped = {'earlier': None}
    out = render.at(frames, [track], 2, 2.4, warped=warped)
    moved, _ = g.warp(frames[2], track.matrices[2] @ torch.linalg.inv(tracks.sample(track, 2.4)))
    assert list(warped) == [(2, 2.4, id(track))] and torch.equal(warped[2, 2.4, id(track)], moved)
    assert (out - moved).abs().amax() > 0.02


def test_border_pixels_look_backwards_on_a_stepped_track(device):
    track = track_of([g.translation(x, 0) for x in [0.0] * 3 + [-30.0] * 3 + [-60.0] * 3])
    frames = shot(track, device, tag=0.01)
    out = render.single(frames, track, 3.0)
    offset = float(tracks.sample(track, 3.0)[0, 2])
    width = math.ceil(offset + 30)
    assert width >= 5
    truth = picture(tracks.sample(track, 3.0), device)
    assert (out - truth - 0.01 * 2)[:, :, :width].abs().max() < 2e-3
    assert (out - truth - 0.01 * 3)[:, :, width + 4:-4].abs().max() < 2e-3


def zoomed(count):
    h, w = SIZE
    return track_of([g.about(g.similarity(1.4 * 1.01 ** n, 0.2 + 0.01 * n, -12.0 * n, 0.5 * n), 0.3 * w, 0.4 * h)
                     for n in range(count)], 'similarity')


def test_frames_are_read_at_m_n_times_m_t_inverse_on_a_track_that_does_not_commute(device):
    track = zoomed(5)
    frames = shot(track, device)
    for t in (0.4, 2.8, 3.6):
        truth = picture(tracks.sample(track, t), device)
        assert (render.single(frames, track, t) - truth)[:, 8:-8, 8:-2].abs().max() < 2 / 255


def test_at_is_what_convert_writes(device):
    track = track_of([g.translation(-3.3 * n, 0) for n in range(3)])
    columns = torch.arange(SIZE[1], device=device)
    frames = torch.stack([((columns + 3.3 * n) % 24 < 12).float().expand(3, *SIZE) for n in range(3)])

    def layers(n):
        return [Layer(0, frames[n], torch.zeros_like(frames[n]))]

    for given in (None, layers):
        for t, out in zip(render.times(3), render.convert(frames, [track], given), strict=True):
            assert (render.at(frames, [track], render.nearest(t, 3), t, given) - to_float(out)).abs().max() < 1 / 65535


def test_a_point_no_frame_shows_keeps_the_source_pixel(device):
    track = track_of([g.translation(-6.0 * n, 0) for n in range(4)])
    frames = shot(track, device)
    out = render.at(frames[:3], [track], 2, 3.0)
    assert torch.equal(out[:, :, :-6], frames[2][:, :, 6:])
    assert torch.equal(out[:, :, -6:], frames[2][:, :, -6:])
    layered = render.at(frames[:3], [track], 2, 3.0, lambda n: [Layer(0, frames[n], torch.zeros_like(frames[n]))])
    assert torch.equal(layered[:, :, -6:], frames[2][:, :, -6:]) and torch.equal(layered[:, :, :-6], out[:, :, :-6])
    full = render.at(frames, [track], 2, 3.0)
    assert torch.equal(full, frames[3])


def test_a_point_no_near_frame_shows_is_not_looked_for_in_every_frame(device, monkeypatch):
    track = track_of([g.translation(-6.0 * n, 0) for n in range(40)])
    frames = shot(track, device)
    tried, shows = [], render.shows
    monkeypatch.setattr(render, 'shows', lambda *args: tried.append(1) or shows(*args))
    out = render.at(frames, [track], 39, 39.4)
    assert len(tried) <= render.FAR + 2
    assert torch.equal(out[:, :, -2:], frames[39][:, :, -2:])


def before(frames, track, t):
    """The moved output as it was made before a band was asked to agree: every bare pixel from the nearest frame that
    shows it, else frame n's own."""
    n = render.nearest(t, len(frames))
    a = track.matrices[n] @ torch.linalg.inv(tracks.sample(track, t))
    image, _ = g.warp(frames[n], a)
    missing = ~render.shows(a, SIZE, frames.device)
    image, missing = render._fill(image, missing, lambda m: frames[m], len(frames), track, n, t)
    return torch.where(missing, frames[n], image)


def bare(track, t, device, m=None):
    """The output pixels frame `nearest(t)` does not show, or with `m` those frame `m` shows."""
    n = render.nearest(t, len(track.matrices)) if m is None else m
    shown = render.shows(track.matrices[n] @ torch.linalg.inv(tracks.sample(track, t)), SIZE, device)
    return shown if m is not None else ~shown


def diagonal(count):
    return track_of([g.translation(-6.3 * n, 1.7 * n) for n in range(count)])


def zoom_out(count):
    h, w = SIZE
    return track_of([g.about(g.similarity(0.96 ** n, 0.0, 0.0, 0.0), 0.45 * w, 0.55 * h) for n in range(count)],
                    'similarity')


@pytest.mark.parametrize('move', [diagonal, zoom_out])
def test_a_band_shown_alike_by_another_frame_is_filled_from_it_to_the_bit_as_before(move, device):
    track = move(8)
    gen = torch.Generator(device=device).manual_seed(3)
    frames = torch.stack([picture(m, device) + (torch.rand(3, *SIZE, generator=gen, device=device) - 0.5) * 4 / 255
                          for m in track.matrices])
    filled = 0
    for t in [t for t in render.times(8) if t < 7]:
        out, edge = render.single(frames, track, t), bare(track, t, device)
        assert torch.equal(out, before(frames, track, t)), t
        filled += int(edge.sum())
        assert not edge.any() or (out - picture(tracks.sample(track, t), device))[:, edge].abs().median() < 4 / 255
    assert filled > 2000


def test_a_band_is_not_filled_from_a_flash(device):
    track, light = track_of([g.translation(-6.3 * n, 0) for n in range(9)]), lambda n: 0.25 * (n % 2)
    frames = torch.stack([picture(m, device) + light(n) for n, m in enumerate(track.matrices)])
    for t in (2.4, 3.6, 4.4, 5.6):
        n, edge = render.nearest(t, 9), bare(track, t, device)
        truth = picture(tracks.sample(track, t), device) + light(n)
        assert edge.sum() > 200 and (render.single(frames, track, t) - truth)[:, edge].abs().max() < 2e-3, t
        assert (before(frames, track, t) - truth)[:, edge].abs().max() > 0.2


def near(track, t, m, device, reach=0.0):
    return render.shows(track.matrices[m] @ torch.linalg.inv(tracks.sample(track, t)), SIZE, device, reach)


def past_half(track, t, device):
    """The output pixels over half a pixel past frame `nearest(t)`."""
    n = render.nearest(t, len(track.matrices))
    return ~near(track, t, n, device, render.HALF)


def test_what_no_frame_continues_is_handed_on_for_the_gate_and_no_pixel_changes(device):
    level = track_of([g.translation(-6.3 * n, 0) for n in range(9)])
    slant = track_of([g.translation(-6.3 * n, 4.1 * n) for n in range(9)])
    for track, some in ((level, False), (slant, True)):
        frames, edge = shot(track, device), {}
        out = render.at(frames, [track], 2, 2.4, edge=edge)
        unseen = past_half(track, 2.4, device)
        for m in range(9):
            if m != 2:
                unseen &= ~near(track, 2.4, m, device, render.HALF)
        assert torch.equal(edge['bare'], unseen) and bool(unseen.any()) == some
        assert torch.equal(out, render.at(frames, [track], 2, 2.4))
    # a diagonal move leaves corner blocks no frame shows: past frame 2 one way, short of frame 1 or 3 the other
    rows, cols = torch.where(edge['bare'])
    h, w = SIZE
    assert bool((torch.minimum(rows, h - 1 - rows) < 5).all() and (torch.minimum(cols, w - 1 - cols) < 5).all())


def test_what_only_other_pictures_show_is_bare_though_the_moved_edge_is_put_there(device):
    track = track_of([g.translation(-6.3 * n, 0) for n in range(9)])
    frames = torch.stack([picture(m, device) + (0.0 if n == 2 else 0.25) for n, m in enumerate(track.matrices)])
    edge = {}
    out = render.at(frames, [track], 2, 2.4, edge=edge)
    moved, _ = g.warp(frames[2], track.matrices[2] @ torch.linalg.inv(tracks.sample(track, 2.4)))
    past = past_half(track, 2.4, device)
    # every other frame is a flash: none continues frame 2, so all it does not show is bare, as the gate counts it,
    # though the moved edge fills it, as it did before the count
    assert int(past.sum()) > 200 and torch.equal(edge['bare'], past)
    assert torch.equal(out[:, past], moved.clamp(0, 1)[:, past]) and edge['fills'][3] == []


def test_the_fills_handed_on_are_the_frames_that_gave_each_edge_pixel_and_their_side(device):
    track = diagonal(8)
    frames = shot(track, device, tag=0.01)
    edge = {}
    out = render.at(frames, [track], 3, 3.4, edge=edge)
    n, t, back, fills = edge['fills']
    assert (n, t) == (3, 3.4) and torch.equal(back, torch.linalg.inv(tracks.sample(track, 3.4)))
    given = torch.zeros(SIZE, dtype=torch.bool, device=device)
    for m, side, take in fills:
        a = track.matrices[m] @ back
        assert not (given & take).any() and torch.equal(out[:, take], g.warp(frames[m], a)[0].clamp(0, 1)[:, take])
        given |= take
        rows, cols = torch.where(take)
        assert side == (1 if bool((cols >= SIZE[1] - 8).all()) else 2), (m, side)
    some = torch.zeros_like(given)
    for m in range(8):
        some |= near(track, 3.4, m, device) if m != 3 else some
    # every pixel past frame 3 that a frame shows is given by one, and no bare pixel is
    assert torch.equal(given, ~near(track, 3.4, 3, device) & some) and not (given & edge['bare']).any()
    assert {side for _, side, _ in fills} == {1, 2} and len(fills) >= 2


@pytest.mark.parametrize('speed', [-3.0, -6.0])
def test_a_strip_under_a_pixel_and_a_half_deep_holds_the_frames_own_edge_though_another_frame_shows_it(speed, device):
    """With `own` (the policy's fill, P); without it the strip is filled from the frames that show it."""
    track = track_of([g.translation(speed * n, 0) for n in range(9)])
    frames = torch.stack([picture(m, device, 0.03 * (n != 2)) for n, m in enumerate(track.matrices)])
    read = {}
    out = render.at(frames, [track], 2, 2.4, edge=read, own=True)
    a = track.matrices[2] @ torch.linalg.inv(tracks.sample(track, 2.4))
    moved, edge = g.warp(frames[2], a)[0].clamp(0, 1), ~near(track, 2.4, 2, device)
    third, _ = g.warp(frames[3], track.matrices[3] @ torch.linalg.inv(tracks.sample(track, 2.4)))
    assert edge.any() and torch.equal(out[:, ~edge], moved[:, ~edge])
    if speed == -3.0:
        # 1.2 px past frame 2: frame 3 shows it (in its own tone), frame 2's moved edge holds it
        assert read['fills'][3] == [] and not read['bare'].any()
        assert torch.equal(out[:, edge], moved[:, edge]) and (third - moved)[:, edge].abs().amax() > 0.02
        # without `own` frame 3 fills it, as before
        plain = render.at(frames, [track], 2, 2.4)
        assert (plain - third.clamp(0, 1))[:, edge].abs().amax() < 1e-6
    else:
        # 2.4 px: as before, from frame 3
        assert [(m, side) for m, side, _ in read['fills'][3]] == [(3, 1)]
        assert (out - third.clamp(0, 1))[:, edge].abs().amax() < 1e-6


def test_a_band_where_the_picture_fades_into_mist_holds_the_moved_edge(device):
    track = diagonal(8)
    frames = torch.stack([0.5 + 0.2 * (picture(m, device) - 0.5) + 0.035 * max(0, n - 3)
                          for n, m in enumerate(track.matrices)])
    a = track.matrices[3] @ torch.linalg.inv(tracks.sample(track, 3.4))
    edge, moved = bare(track, 3.4, device) & bare(track, 3.4, device, 4), g.warp(frames[3], a)[0]
    out = render.single(frames, track, 3.4)
    assert edge.sum() > 200 and torch.equal(out[:, edge], moved[:, edge])
    assert torch.equal(out[:, ~bare(track, 3.4, device)], moved[:, ~bare(track, 3.4, device)])
    assert (before(frames, track, 3.4) - moved)[:, edge].mean() > 0.01


INKS = torch.tensor([[0.9, 0.15, 0.1], [0.1, 0.15, 0.9]])


def test_a_figure_redrawn_in_the_band_is_taken_only_from_a_frame_of_its_drawing_and_each_side_alone(device):
    track = diagonal(9)

    def drawn(matrix, drawing):  # drawings A and B on ones at frame 3's right edge, B in other inks of the same mean
        u, v = coords(matrix, device)
        alpha = disc(u, v, 128.0, 30.0, radius=14.0)
        return alpha * INKS[drawing].to(device)[:, None, None] + (1 - alpha) * pattern(u, v)

    frames = torch.stack([drawn(m, n % 2) for n, m in enumerate(track.matrices)])
    out, old, edge = render.single(frames, track, 3.4), before(frames, track, 3.4), bare(track, 3.4, device)
    right, top = edge.clone(), edge.clone()
    right[:, :-4], right[60:], top[:, -12:], top[:, :12] = False, False, False, False
    assert right.sum() > 150 and top.sum() > 50
    fifth, _ = g.warp(frames[5], track.matrices[5] @ torch.linalg.inv(tracks.sample(track, 3.4)))
    assert (out - fifth)[:, right].abs().max() < 2e-3 and (old - fifth)[:, right].abs().max() > 0.3
    assert torch.equal(out[:, top], old[:, top])


def disc(u, v, cx, cy, radius=14.0, soft=1.5):
    return torch.sigmoid((radius - torch.sqrt((u - cx) ** 2 + (v - cy) ** 2)) / soft).float()


GLOW = torch.tensor([0.9, 0.5, 0.2])
OPACITY = torch.tensor([1.0, 1.0, 0.6])


def front_parts(matrix, device):
    u, v = coords(matrix, device)
    alpha = torch.maximum(disc(u, v, 50.0, 36.0), torch.exp(-(u / 4) ** 2).float())
    return alpha * GLOW.to(device)[:, None, None], 1 - alpha * OPACITY.to(device)[:, None, None]


def layered(device, back=None):
    back = back or track_of([g.translation(-12.0 * n, 0.7 * n) for n in range(5)])
    front = track_of([g.translation(3.2 * n, -1.3 * n) for n in range(5)])

    def layers(n):
        colour, transmission = front_parts(front.matrices[n], device)
        empty = torch.zeros(3, *SIZE, device=device)
        return [Layer(0, picture(back.matrices[n], device), empty), Layer(1, colour, transmission)]

    def truth(t):
        colour, transmission = front_parts(tracks.sample(front, t), device)
        return colour + transmission * picture(tracks.sample(back, t), device)

    frames = torch.stack([truth(n) for n in range(5)])
    return [back, front], layers, frames, truth


def test_composite_recomposes_the_frame_at_whole_t(device):
    tracks_, layers, frames, _ = layered(device)
    for n in range(5):
        image, missing = render.composite(layers(n), tracks_, n, n)
        assert (image - frames[n]).abs().max() < 1e-6 and not missing.any()


def test_composite_moves_back_and_front_by_their_own_tracks(device):
    tracks_, layers, frames, truth = layered(device)
    for t in (0.6, 1.4, 3.2):
        n = math.floor(t)
        image, missing = render.composite(layers(n), tracks_, n, t)
        shift = tracks.sample(tracks_[0], t)[:2, 2] - tracks_[0].matrices[n][:2, 2]
        cols, rows = math.ceil(-float(shift[0])), math.ceil(float(shift[1]))
        assert missing[:, -cols:].all() and missing[:rows].all() and not missing[rows:, :-cols].any()
        expected = truth(t)
        assert (image - expected)[:, 4:-4, 8:-cols - 4].abs().max() < 3e-3
        assert (frames[n] - expected)[:, 4:-4, 4:-cols - 4].abs().max() > 0.02
        assert cols >= 2
        full = render.at(frames, tracks_, n, t, layers)
        assert (full - expected)[:, 4:-4, -cols:].abs().max() < 3e-3
        front = math.ceil(float(tracks.sample(tracks_[1], t)[0, 2] - tracks_[1].matrices[n][0, 2]))
        assert (full - expected)[:, 4:-4, :front].abs().max() < 1e-2
        assert t > 3 or (image - expected)[:, 4:-4, :front].abs().max() > 0.05
        assert torch.equal(full[:, rows:-2, front:-cols], image[:, rows:-2, front:-cols])


def test_each_layer_is_read_at_m_n_times_m_t_inverse(device):
    tracks_, layers, frames, truth = layered(device, zoomed(5))
    for t in (0.4, 2.8, 3.6):
        image = render.at(frames, tracks_, render.nearest(t, 5), t, layers)
        assert (image - truth(t))[:, 8:-8, 8:-2].abs().max() < 2 / 255


def test_layers_composite_back_to_front(device):
    still = track_of([torch.eye(3, dtype=torch.float64)] * 2, 'identity')

    def flat(v):
        return torch.full((3, *SIZE), v, device=device)

    layers = [Layer(0, flat(0.2), flat(0.0)), Layer(0, flat(0.3), flat(0.5)), Layer(0, flat(0.1), flat(0.4))]
    image, _ = render.composite(layers, [still], 0, 0.5)
    assert (image - (0.1 + 0.4 * (0.3 + 0.5 * 0.2))).abs().max() < 1e-6


def test_moved_transmission_stays_within_zero_and_one(device):
    still = track_of([g.translation(0, 0) for _ in range(2)])
    pan = track_of([g.translation(1.0 * n, 0) for n in range(2)])
    transmission = torch.ones(3, *SIZE, device=device)
    transmission[:, :, 40:60] = 0
    layers = [Layer(0, torch.ones(3, *SIZE, device=device), torch.zeros(3, *SIZE, device=device)),
              Layer(1, torch.zeros(3, *SIZE, device=device), transmission)]
    image, _ = render.composite(layers, [still, pan], 0, 0.5)
    assert image.min() >= 0 and image.max() <= 1
    assert (image[:, :, 40] - 0.5).abs().max() < 0.05


def test_transmission_filled_from_a_neighbour_stays_within_zero_and_one(device):
    still = track_of([torch.eye(3, dtype=torch.float64)] * 3, 'identity')
    front = track_of([g.translation(2.5 * n, 0) for n in range(3)])
    columns = torch.arange(SIZE[1], device=device)

    def layers(n):
        ink = (columns >= 2.5 * n - 2).float().expand(3, SIZE[0], -1)
        return [Layer(0, torch.ones(3, *SIZE, device=device), torch.zeros(3, *SIZE, device=device)),
                Layer(1, torch.zeros(3, *SIZE, device=device), ink)]

    for t in (1.2, 1.5, 1.8):
        image = render.at(torch.zeros(3, 3, *SIZE, device=device), [still, front], 1, t, layers)
        assert image.min() >= 0 and image.max() <= 1


def test_convert_gives_five_frames_per_two_and_repeats_without_motion(device):
    moving = track_of([g.translation(-3.0 * n, 0) for n in range(4)])
    frames = (shot(moving, device).clamp(0, 1) * 65535).round().to(torch.uint16)
    out = list(render.convert(frames, [moving]))
    assert len(out) == 10 and all(o.dtype == torch.uint16 for o in out)
    assert torch.equal(out[0], frames[0]) and torch.equal(out[5], frames[2])
    assert not torch.equal(out[1], frames[0])
    still = track_of([torch.eye(3, dtype=torch.float64)] * 4, 'identity')
    repeated = list(render.convert(frames, [still]))
    assert all(torch.equal(o, frames[render.nearest(t, 4)]) for o, t in zip(repeated, render.times(4), strict=True))


def test_without_layers_the_frame_follows_the_dominant_track(device):
    moving = track_of([g.translation(-3.0 * n, 0) for n in range(4)], support=0.3)
    still = track_of([torch.eye(3, dtype=torch.float64)] * 4, 'identity', support=0.7)
    frames = shot(moving, device)
    assert torch.equal(render.at(frames, [still, moving], 1, 1.4), frames[1])
    assert not torch.equal(render.at(frames, [still, moving._replace(support=0.8)], 1, 1.4), frames[1])


def centroid(image):
    row = image[0, SIZE[0] // 2]
    weight = (row - row.min()) ** 2
    return float((weight * torch.arange(SIZE[1], device=image.device)).sum() / weight.sum())


def test_a_stepped_track_renders_smoothly(device):
    track = track_of([g.translation(x, 0) for x in [0.0] * 3 + [12.0] * 3 + [24.0] * 3 + [36.0] * 3])
    xs = torch.arange(SIZE[1], dtype=torch.float64, device=device)

    def bar(m):
        u = xs - float(m[0, 2])
        return torch.exp(-((u - 30) / 3) ** 2).float().expand(3, SIZE[0], -1).clone()

    frames = torch.stack([bar(m) for m in track.matrices])
    smooth = [centroid(to_float(o)) for o in render.convert(frames, [track])]
    steps = [b - a for a, b in zip(smooth, smooth[1:])]
    assert all(s >= -1e-6 for s in steps) and max(steps) < 3
    assert smooth[-1] - smooth[0] > 30
    held = [centroid(frames[render.nearest(t, len(frames))]) for t in render.times(len(frames))]
    assert max(b - a for a, b in zip(held, held[1:])) > 11


FLOOR = {'still': 0, 'pan': 0.002, 'tilt': 0.002, 'follow': 0.0005, 'follow_world': 0.0005, 'multiplane': 0.0005,
         'stepped_zoom': 0.045, 'stepped_parallax': 0.07}


@pytest.mark.parametrize('scene', synth.SCENES)
def test_true_tracks_and_layers_render_the_synthetic_truth(scene, device):
    shot = synth.make(scene, (108, 192), 12, 0, device)
    rendered = evaluate.against_truth(shot, render.convert(shot.clean, shot.tracks, shot.layers))['total']
    held = (shot.clean[render.nearest(t, 12)] for t in render.times(12))
    control = evaluate.against_truth(shot, held)['total']
    assert rendered['over4'] <= FLOOR[scene] * rendered['pixels']
    if scene != 'still':
        assert rendered['over4'] < control['over4'] / 2 and rendered['psnr'] > control['psnr'] + 5


def test_a_redrawn_layer_takes_its_border_only_from_frames_of_its_drawing(device):
    back = track_of([g.translation(-5.0 * n, 0) for n in range(9)])
    front = track_of([g.translation(-15.0 * n, 0) for n in range(9)])

    def case(redrawn):
        def drawing(n, t):  # drawings A, B, A on threes, B 20 px to the side, over the top rows only
            u, v = coords(tracks.sample(front, t), device)
            cover = (v < 36).float().expand(3, -1, -1)
            return cover * pattern(u + 20.0 * (n // 3 % 2) * redrawn, v), 1 - cover

        scenery = lambda t: pattern(*reversed(coords(tracks.sample(back, t), device)))
        truth = lambda n, t: drawing(n, t)[0] + drawing(n, t)[1] * scenery(t)

        def layers(n, without=frozenset()):
            return [Layer(0, scenery(n), torch.zeros_like(scenery(n))), Layer(1, *drawing(n, n))]

        frames = torch.stack([truth(n, n) for n in range(9)])
        return frames, lambda t: render.at(frames, [back, front], render.nearest(t, 9), t, layers), truth

    for redrawn in (True, False):
        frames, at, truth = case(redrawn)
        for t in (1.4, 2.4, 5.4):
            n, width = render.nearest(t, 9), 6
            error = (at(t) - truth(n, t)).abs()
            assert error[:, 4:-4, 8:-width - 4].max() < 2e-3 and error[:, 40:-4, -width:].max() < 2e-3
            if redrawn and t == 5.4:  # no later frame shows drawing B there: it keeps what frame 5 has, the back moves
                assert torch.equal(at(t)[:, :32, -width:], frames[5][:, :32, -width:])
            else:  # from the nearest frame of the same drawing: frame n + 1, or at 2.4 frame 6, past drawing B
                assert error[:, 4:32, -width:].max() < 2e-3


def test_a_figure_redrawn_a_few_pixels_over_at_the_edge_is_another_picture_though_the_outer_columns_agree(device):
    """Frame 4 has the bar 5 px aside: frame 3's two outer columns agree with it, its columns 3 to 8 do not, so frame 4
    is another picture past that edge and frame 5, of frame 3's drawing, fills the band (a ring of 2 columns would take
    frame 4's bar ending into it)."""
    track = diagonal(9)

    def drawn(matrix, over):  # a bar of ink 9 px wide; odd frames have it redrawn 5 px over, at frame 3's right edge
        u, v = coords(matrix, device)
        alpha = (torch.sigmoid((u - 122.0 - over) / 0.7) * torch.sigmoid((131.0 + over - u) / 0.7)
                 * torch.sigmoid((v - 10.0) / 0.7) * torch.sigmoid((62.0 - v) / 0.7)).float()
        return alpha * INKS[0].to(device)[:, None, None] + (1 - alpha) * pattern(u, v)

    frames = torch.stack([drawn(m, 5.0 * (n % 2)) for n, m in enumerate(track.matrices)])
    right = bare(track, 3.4, device) & bare(track, 3.4, device, 5)
    right[:, :-4] = False
    out, old = render.single(frames, track, 3.4), before(frames, track, 3.4)
    fifth, _ = g.warp(frames[5], track.matrices[5] @ torch.linalg.inv(tracks.sample(track, 3.4)))
    assert right.sum() > 100
    assert (out - fifth)[:, right].abs().max() < 2e-3 and (old - fifth)[:, right].abs().max() > 0.3
