import torch

from cadence import render, seam, tracks
from cadence import geometry as g
from test_render import SIZE, pattern, picture, track_of


def aside(track, device, m, dx=0.0, dy=0.0, tone=0.0):
    """The shot of `track` with frame `m`'s picture put (dx, dy) px aside of where the track places it, its tone
    raised by `tone`."""
    return torch.stack([picture(k @ g.translation(-dx, -dy), device) + tone if i == m else picture(k, device)
                        for i, k in enumerate(track.matrices)])


def test_a_frame_that_continues_the_picture_reads_no_shift_and_one_put_aside_reads_its_shift(device):
    track = track_of([g.translation(-6.0 * n, -2.0 * n) for n in range(6)])
    for dx, dy, tone in ((0.0, 0.0, 0.0), (0.0, 0.0, 12 / 255), (0.0, 2.5, 0.0), (1.5, 0.0, 0.0), (0.0, 2.5, 12 / 255)):
        reader = seam.Seam(aside(track, device, 3, dx, dy, tone), track, lambda: 0.5)
        for side in range(4):
            starts, read, miss = reader.reading(2, 3, side)
            assert len(starts) == len(read) == len(miss)
            if dx == dy == 0:
                # frame 3 continues frame 2 (its tone aside): nothing to see, nothing read
                assert torch.isnan(read).all() and miss.max() < 0.5, (tone, side)
                continue
            # a shift along the seam, or across it, as long as the piece has gradient in that direction
            assert not torch.isnan(read).all() and miss.min() > 0.5
            assert (read[~torch.isnan(read)] - (dx ** 2 + dy ** 2) ** 0.5).abs().max() < 0.25, (dx, dy, tone, side)


def test_a_shift_whose_mismatch_is_within_the_noise_reads_nothing(device):
    track = track_of([g.translation(-6.0 * n, -2.0 * n) for n in range(6)])
    shifted = aside(track, device, 3, 1.5, 0.0)
    for contrast, seen in ((1.0, True), (0.02, False)):
        frames = 0.5 + contrast * (shifted - 0.5)
        starts, read, miss = seam.Seam(frames, track, lambda: 0.5).reading(2, 3, 2)
        # the faint picture still has gradient to measure by (it is trusted), but its seam is within the noise
        assert bool((miss > 0.5).all()) == seen and bool(torch.isnan(read).all()) != seen, contrast


def test_a_piece_without_gradient_reads_nothing_and_one_along_stripes_reads_only_across_them(device):
    track = track_of([g.translation(-6.0 * n, 0.0) for n in range(4)])
    flat = torch.full((4, 3, *SIZE), 0.4, device=device)
    starts, read, _ = seam.Seam(flat, track, lambda: 0.5).reading(1, 2, 1)
    assert torch.isnan(read).all()
    # columns of ink (they vary across the left and right seams) over a swell of 5 codes along them, under the trust
    # bound for a noise of 1.6 codes, with grain of 0.5; frame 2 sits 3 px lower: the seam's mismatch is over the noise,
    # but along the seam nothing is trusted to measure the shift, and across it the picture continues
    gen = torch.Generator(device=device).manual_seed(5)
    stripes = []
    for n, m in enumerate(track.matrices):
        u, v = g.grid(torch.linalg.inv(m @ g.translation(0.0, -3.0 * (n == 2))), SIZE, device)
        ink = 0.5 + 0.2 * torch.cos(2 * torch.pi * 0.06 * u) + 5 / 255 * torch.cos(2 * torch.pi * 0.03 * v)
        stripes.append(ink.float().expand(3, -1, -1) + torch.randn(3, *SIZE, generator=gen, device=device) * 0.5 / 255)
    starts, read, miss = seam.Seam(torch.stack(stripes), track, lambda: 1.6).reading(1, 2, 0)
    assert bool((miss > 1.6).all()) and not torch.isnan(read).any() and read.max() < 0.25


def test_a_piece_counts_only_where_the_fill_reaches_deep_px_into_it(device):
    size = (64, 256)
    track = track_of([g.translation(-6.0 * n, 0.0) for n in range(6)])
    frames = []
    for n, m in enumerate(track.matrices):
        u, v = g.grid(torch.linalg.inv(m), size, device)
        u2, v2 = g.grid(torch.linalg.inv(m @ g.translation(0.0, -2.0)), size, device)
        # frame 3 sits 2 px aside on its right half only
        frames.append(torch.where((u2 >= 128) & (n == 3), pattern(u2, v2), pattern(u, v)))
    reader = seam.Seam(torch.stack(frames), track, lambda: 0.5)
    back = torch.linalg.inv(tracks.sample(track, 2.4))
    take = torch.zeros(size, dtype=torch.bool, device=device)
    take[-1] = True
    take[-3:, :60] = True
    shallow, deep = reader.off((2, 2.4, back, [(3, 3, take)]), 1), reader.off((2, 2.4, back, [(3, 3, take)]), 3)
    starts, read, _ = reader.reading(2, 3, 3)
    assert starts == [0, 64, 128, 192] and torch.isnan(read[0]) and read[3] > 1.75
    assert shallow[0] > 1.75 and shallow[1] == 1 and shallow[4] >= 128
    # the one piece the fill reaches 3 px into continues the picture: nothing reads there
    assert deep is None


def test_only_pieces_the_fill_reaches_at_least_deep_px_into_count(device):
    track = track_of([g.translation(-6.0 * n, 0.0) for n in range(6)])
    frames = aside(track, device, 3, 0.0, 2.0)
    reader = seam.Seam(frames, track, lambda: 0.5)
    back = torch.linalg.inv(tracks.sample(track, 2.4))
    h, w = SIZE
    take = torch.zeros(SIZE, dtype=torch.bool, device=device)
    take[:, -1] = True
    assert reader.off((2, 2.4, back, [(3, 1, take)]), 2) is None
    one = reader.off((2, 2.4, back, [(3, 1, take)]), 1)
    assert one is not None and abs(one[0] - 2.0) < 0.25 and one[1:4] == (1, 3, 1)
    take[:8, -3:] = True
    read, depth, m, side, start = reader.off((2, 2.4, back, [(3, 1, take)]), 3)
    assert abs(read - 2.0) < 0.25 and (depth, m, side, start) == (3, 3, 1, 0)
    assert reader.off((2, 2.4, back, [(3, 1, take)]), 4) is None
    # each (n, m, side) is read once
    assert list(reader.readings) == [(2, 3, 1)]


def test_the_noise_is_asked_once_and_only_when_a_piece_is_read(device):
    track = track_of([g.translation(-6.0 * n, 0.0) for n in range(4)])
    asked = []
    reader = seam.Seam(torch.stack([picture(m, device) for m in track.matrices]), track,
                       lambda: asked.append(1) or 0.5)
    back = torch.linalg.inv(tracks.sample(track, 1.4))
    shallow = torch.zeros(SIZE, dtype=torch.bool, device=device)
    shallow[:, -1] = True
    assert reader.off((1, 1.4, back, [(2, 1, shallow)]), 3) is None and asked == []
    reader.reading(1, 2, 1)
    reader.reading(1, 2, 0)
    assert asked == [1] and render.nearest(1.4, 4) == 1


def test_a_piece_whose_mismatch_is_under_the_noise_reads_nothing_though_over_half_of_it(device, monkeypatch):
    """The term is the shot's noise itself (SEEN 1.0): a piece put 1 px aside whose mismatch at no shift lies between
    half the noise and the noise reads nothing, though its picture has the gradient to read it by."""
    track = track_of([g.translation(-6.0 * n, -2.0 * n) for n in range(6)])
    frames = aside(track, device, 3, 1.0, 0.0)
    _, _, miss = seam.Seam(frames, track, lambda: 1.0).reading(2, 3, 2)
    tau = float(miss.median()) / 0.75
    between = (miss > 0.5 * tau) & (miss <= tau)
    assert bool(between.any())
    _, read, _ = seam.Seam(frames, track, lambda: tau).reading(2, 3, 2)
    assert torch.isnan(read[between]).all()
    monkeypatch.setattr(seam, 'SEEN', 0.0)
    _, bare, _ = seam.Seam(frames, track, lambda: tau).reading(2, 3, 2)
    assert not torch.isnan(bare[between]).any()
