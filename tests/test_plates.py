import math

import pytest
import torch

from cadence import geometry as g
from cadence import plates
from cadence.model import Track

SIZE = (150, 200)
COUNT = 8
SPEED = (-9.3, 0.35)
PARKED = (80, 40, 160, 110)
MAGENTA = (1.0, 0.0, 1.0)


def texture(u, v):
    gen = torch.Generator().manual_seed(5)
    out = []
    for _ in range(3):
        value = torch.full_like(u, 0.5)
        for _ in range(8):
            f = 0.03 + 0.15 * float(torch.rand(1, generator=gen))
            a = 2 * math.pi * float(torch.rand(1, generator=gen))
            p = 2 * math.pi * float(torch.rand(1, generator=gen))
            value = value + 0.045 * torch.cos(2 * math.pi * f * (u * math.cos(a) + v * math.sin(a)) + p)
        out.append(value)
    return torch.stack(out).float()


def screen(device):
    h, w = SIZE
    y = torch.arange(h, device=device, dtype=torch.float64)[:, None].expand(h, w)
    x = torch.arange(w, device=device, dtype=torch.float64)[None].expand(h, w)
    return x, y


def track(device):
    matrices = torch.stack([g.translation(SPEED[0] * n, SPEED[1] * n, device) for n in range(COUNT)])
    return Track(matrices, 'translation', SIZE, 1.0)


def parked(device):
    x, y = screen(device)
    x0, y0, x1, y1 = PARKED
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)


def frame(device, n, cover=None):
    """The backdrop at frame `n`, painted magenta where `cover` (H, W) is set."""
    x, y = screen(device)
    image = texture(x - SPEED[0] * n, y - SPEED[1] * n)
    if cover is not None:
        image = torch.where(cover[None], torch.tensor(MAGENTA, device=device)[:, None, None], image)
    return image


def plate_coords(plate, device):
    h, w = plate.known.shape
    v = torch.arange(h, device=device, dtype=torch.float64)[:, None].expand(h, w) + plate.origin[1]
    u = torch.arange(w, device=device, dtype=torch.float64)[None].expand(h, w) + plate.origin[0]
    return u, v


def never_seen(u, v):
    """Track points the parked occluder hides in every frame (it is wider than the whole slide)."""
    x0, y0, x1, y1 = PARKED
    return (u > x0 - SPEED[0] * (COUNT - 1)) & (u < x1 - 1) & (v > y0) & (v < y1 - 1 - SPEED[1] * (COUNT - 1))


def shrink(mask, r):
    return ~grow(~mask, r)


def grow(mask, r):
    return torch.nn.functional.max_pool2d(mask[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0.5


def middle(plate, device, margin=14):
    """Plate points away from the strips that a frame shows only within a few pixels of its own edge."""
    u, v = plate_coords(plate, device)
    return (u >= margin) & (u <= u.max() - margin) & (v >= 4) & (v <= SIZE[0] - 5)


def build(device, mask):
    t = track(device)
    cover = parked(device)
    return plates.build(t, lambda n: (frame(device, n, cover), mask(cover))), t, cover


def test_extent_covers_every_frame(device):
    t = track(device)
    origin, (h, w) = plates.extent(t)
    corners = torch.tensor([[0, 0], [SIZE[1] - 1, SIZE[0] - 1]], dtype=torch.float64, device=device)
    for m in t.matrices:
        seen = g.apply(torch.linalg.inv(m), corners)
        assert float(seen[:, 0].min()) >= origin[0] and float(seen[:, 1].min()) >= origin[1]
        assert float(seen[:, 0].max()) <= origin[0] + w - 1 and float(seen[:, 1].max()) <= origin[1] + h - 1
    assert h > plates.ROWS


def test_plate_is_the_backdrop_where_seen_and_unknown_where_never_seen(device):
    plate, _, _ = build(device, lambda cover: ~grow(cover, 4))
    u, v = plate_coords(plate, device)
    assert not plate.known[shrink(never_seen(u, v), 2)].any()
    assert int(shrink(never_seen(u, v), 2).sum()) > 300
    sure = shrink(plate.known, 2) & middle(plate, device)
    assert int(sure.sum()) > 0.75 * sure.numel()
    assert float((plate.colour - texture(u, v))[:, sure].abs().max()) < 1 / 255


def test_never_seen_points_repeat_the_nearest_seen_pixel_and_no_occluder(device):
    plate, _, _ = build(device, lambda cover: ~grow(cover, 4))
    away = torch.tensor(MAGENTA, device=device)[:, None, None]
    assert float((plate.colour - away).abs().amax(0).min()) > 0.3
    u, v = plate_coords(plate, device)
    hidden = never_seen(u, v) & ~plate.known
    rim = plate.known & grow(~plate.known, 3) & grow(never_seen(u, v), 6) & middle(plate, device)
    assert int(rim.sum()) > 100
    assert float((plate.colour - texture(u, v))[:, rim].abs().max()) < 1 / 255
    seen = plate.known.nonzero().float()
    spots = hidden.nonzero()
    for i, j in spots[:: max(1, len(spots) // 40)].tolist():
        d = (seen - torch.tensor([i, j], device=device, dtype=torch.float32)).norm(dim=1)
        nearest = seen[d <= d.min() + 1e-4].long()
        colours = plate.colour[:, nearest[:, 0], nearest[:, 1]]
        assert float((colours - plate.colour[:, i, j, None]).abs().amax(0).min()) < 1e-6


def test_median_leaves_out_a_cel_that_covers_a_point_in_few_frames(device):
    t = track(device)
    x, y = screen(device)
    small = (x >= 90) & (x < 110) & (y >= 50) & (y < 100)
    plate = plates.build(t, lambda n: (frame(device, n, small), torch.ones_like(small)))
    u, v = plate_coords(plate, device)
    sure = shrink(plate.known, 2) & middle(plate, device)
    err = (plate.colour - texture(u, v)).abs().amax(0)[sure]
    assert float(err.max()) < 1.5 / 255


def test_view_shows_each_frame_where_the_plate_is_known(device):
    plate, t, cover = build(device, lambda cover: ~grow(cover, 4))
    x, _ = screen(device)
    for n in (2, 4):
        colour, known = plates.view(plate, t.matrices[n], SIZE)
        y = screen(device)[1]
        u, v = x - SPEED[0] * n, y - SPEED[1] * n
        sure = shrink(known, 4) & (u >= 14) & (u <= x.max() - SPEED[0] * (COUNT - 1) - 14) & (v >= 4) & (v <= SIZE[0] - 5)
        assert int(sure.sum()) > 0.5 * sure.numel()
        assert not known[shrink(cover, 2)].all()
        assert float((colour - frame(device, n))[:, sure].abs().max()) < 1 / 255


@pytest.mark.xfail(strict=True, reason='build reads frames with an 8 tap Lanczos but the mask nearest, so a masked '
                   'occluder bleeds into plate pixels up to 4 px from it, and the fill spreads that over every '
                   'never seen point')
def test_a_masked_occluder_does_not_bleed_into_the_plate(device):
    plate, _, _ = build(device, lambda cover: ~cover)
    u, v = plate_coords(plate, device)
    sure = plate.known & middle(plate, device)
    assert float((plate.colour - texture(u, v))[:, sure].abs().max()) < 2 / 255


@pytest.mark.xfail(strict=True, reason='build takes samples up to half a pixel past a frame\'s outer pixel centres '
                   'and within the Lanczos edge clamp, so the strips a frame shows at its own edge are off by 5 to 7 '
                   'codes (render.shows is the stricter mask)')
def test_plate_is_right_where_a_frame_shows_it_at_its_edge(device):
    plate, _, _ = build(device, lambda cover: ~grow(cover, 4))
    u, v = plate_coords(plate, device)
    edge = (u >= -SPEED[0] - 1) & (u <= -SPEED[0] + 2) & (v >= 4) & (v <= SIZE[0] - 5)
    assert int((plate.known & edge).sum()) > 300
    sure = plate.known & edge
    assert float((plate.colour - texture(u, v))[:, sure].abs().max()) < 1 / 255
