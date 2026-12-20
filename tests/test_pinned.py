import math
from dataclasses import replace

import pytest
import torch

from cadence import cli, evaluate, pinned, render
from cadence import geometry as g
from cadence.io import to_u16
from cadence.model import Track

SIZE = (128, 192)


def pan(speed, count, device, support=0.9, angle=0.0):
    dx, dy = speed * math.cos(angle), speed * math.sin(angle)
    return Track(torch.stack([g.translation(dx * n, dy * n) for n in range(count)]).to(device), 'translation', SIZE,
                 support)


def still(count, device, support=0.05):
    return Track(torch.eye(3, dtype=torch.float64, device=device).expand(count, 3, 3).clone(), 'identity', SIZE, support)


def clouds(track, device):
    """Soft clouds on the pan `track`: no step over NEAR anywhere, so nothing of them is sharp."""
    out = []
    for m in track.matrices:
        u, v = g.grid(torch.linalg.inv(m), SIZE, device)
        sky = 0.35 + 0.12 * torch.sin(2 * math.pi * u / 40) * torch.cos(2 * math.pi * v / 30)
        out.append(torch.stack([sky, sky + 0.05, sky + 0.15]).float())
    return torch.stack(out)


def letters(device, box=(48, 80, 40, 152), x0=0.0, y0=0.0):
    """A line of caption: thin white strokes in a dark rim inside `box` (rows, columns), moved by (x0, y0)."""
    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device, dtype=torch.float32),
                          torch.arange(SIZE[1], device=device, dtype=torch.float32), indexing='ij')
    x, y = (x - x0).round(), (y - y0).round()
    inside = (y >= box[0]) & (y < box[1]) & (x >= box[2]) & (x < box[3])
    stroke = inside & (((x % 9 < 2) & (y % 16 < 12)) | ((y % 16 == 0) & (x % 18 < 9)))
    rim = (torch.nn.functional.max_pool2d(stroke[None, None].float(), 3, 1, 1)[0, 0] > 0) & ~stroke
    return stroke, rim


def grained(clean, device, seed=6):
    gen = torch.Generator(device=device).manual_seed(seed)
    return to_u16(clean + torch.randn(clean.shape, generator=gen, device=device) / 255)


def caption(device, count=12, speed=4.0, gain=None, lead=None, shape=None):
    """A still caption over clouds panning left `speed` px a frame (or on the track `lead`), its strokes at `gain[n]` of
    white in frame n (1 by default), `shape(n)` its (stroke, rim) in frame n (`letters` by default): the tracks
    (still, pan) and the uint16 frames."""
    tracks = [still(count, device), pan(-speed, count, device) if lead is None else lead]
    back = clouds(tracks[1], device)
    gain = [1.0] * count if gain is None else gain
    shape = shape or (lambda n, fixed=letters(device): fixed)
    clean = []
    for n in range(count):
        stroke, rim = shape(n)
        clean.append(torch.where(stroke, back[n] + gain[n] * (0.95 - back[n]),
                                 torch.where(rim, back[n] + gain[n] * (0.08 - back[n]), back[n])))
    return tracks, grained(torch.stack(clean), device)


def moves(xs, device, ys=None):
    """A lead track through the screen offsets `xs` (and `ys`, 0 by default), px."""
    ys = [0.0] * len(xs) if ys is None else ys
    return Track(torch.stack([g.translation(x, y) for x, y in zip(xs, ys)]).to(device), 'translation', SIZE, 0.9)


def rimmed(stroke):
    return stroke, (torch.nn.functional.max_pool2d(stroke[None, None].float(), 3, 1, 1)[0, 0] > 0) & ~stroke


def along(device, count=12, speed=8.0, step=2, period=47, depth=0.3):
    """Lines across the whole frame on clouds that pan left `speed` px a frame, moving with them along their length
    (their paint `depth` lighter or darker every `period` px along), redrawn every `step` frames a pixel lower or back:
    a drawing whose lines run along the move (a robe's folds over a pan). A 7 x 7 window reads them in place, and the
    pan's step is told apart from staying only on the redraws."""
    tracks = [still(count, device), pan(-speed, count, device)]
    back = clouds(tracks[1], device)
    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device), torch.arange(SIZE[1], device=device), indexing='ij')
    frames = []
    for n, m in enumerate(tracks[1].matrices):
        v = y - (n // step) % 2
        stroke = (v % 20 < 2) & (v > 10) & (v < SIZE[0] - 10)
        rim = (torch.nn.functional.max_pool2d(stroke[None, None].float(), 3, 1, 1)[0, 0] > 0) & ~stroke
        u = (x - float(m[0, 2])).float()
        light = 0.95 - depth + depth * torch.sin(2 * math.pi * u / period)
        frames.append(torch.where(stroke, light, torch.where(rim, 0.08, back[n])))
    return tracks, grained(torch.stack(frames), device)


def follows(device, count=12, period=8, step=2):
    """A check of `period` px painted on a pan of `period` px a frame (it reads the same in place), moving with the
    pan and redrawn every `step` frames a pixel aside or back: a drawing that follows the camera, which a window holds
    in place on every pair and the pan's step tells apart from staying only on the redraws."""
    tracks = [still(count, device), pan(-float(period), count, device)]
    back = clouds(tracks[1], device)
    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device), torch.arange(SIZE[1], device=device), indexing='ij')
    frames = []
    for n, m in enumerate(tracks[1].matrices):
        u = x - int(m[0, 2]) - (n // step) % 2
        box = (y >= 32) & (y < 96) & (u >= 48) & (u < 144)
        check = ((u // (period // 2)) + (y // (period // 2))) % 2 == 0
        frames.append(torch.where(box, torch.where(check, 0.9, 0.1), back[n]).float().expand(3, *SIZE))
    return tracks, grained(torch.stack(frames), device)


def moved_rows(tracks, frames, ends=False, instants=None):
    """Every row of `made_up` with the reading, the shot moved as one image by its pan (at `instants`, `render.times`
    by default)."""
    count = len(frames)
    at = lambda t: render.at(frames, tracks[1:], render.nearest(t, count), t, ends=ends)
    return evaluate.made_up(frames, tracks, at, instants=instants, ends=ends, pins=pinned.Reader(frames, tracks[1], ends))


def episode_instants(count, start):
    """A shot's outputs as an episode gives them (`episode._instants`): every 0.4 of a frame from `start` whose nearest
    frame lies in the shot, so from -0.5 to N - 0.5."""
    return [round(start + 0.4 * k, 6) for k in range(round((count - 0.5 - start) / 0.4) + 1) if start + 0.4 * k < count - 0.5]


def off(t):
    """How far `t` is from its nearest source frame, in source frames."""
    return round(abs(t - round(t)), 6)


def test_a_still_caption_over_a_pan_is_counted_where_the_pan_carries_it_a_pixel_or_more(device):
    tracks, frames = caption(device)
    made = moved_rows(tracks, frames)
    rows = {round(r['t'], 4): r for r in made['frames']}
    inside = [t for t in rows if 0 < t < len(frames) - 1]
    assert inside and all(rows[t]['pinned blob'] > cli.STILL for t in inside if off(t) == 0.4)
    # 0.2 of a frame of a 4 px pan carries it 0.8 px: under the floor, read from half a pixel only
    assert all(rows[t]['pinned blob'] == 0 < rows[t]['pinned half blob'] for t in inside if off(t) == 0.2)
    assert all(rows[t]['pinned carry'] == pytest.approx(1.6, abs=0.01) for t in inside if off(t) == 0.4)
    # past the last frame the track goes on at its end speed up to N - 0.5 (`ends` False): 11.2 is frame 11 moved 0.8
    # px, 11.6 moved 2 px
    assert rows[11.6]['pinned blob'] > cli.STILL and rows[11.6]['pinned carry'] == pytest.approx(2.0, abs=0.01)
    assert rows[11.2]['pinned blob'] == 0 < rows[11.2]['pinned half blob']
    assert made['pinned blob'] == max(r['pinned blob'] for r in made['frames'])
    # the check of a held drawing cannot see it: under its 3 px floor
    assert made['carried blob'] == 0


def test_the_outputs_past_the_shots_ends_are_read_where_the_track_goes_on_and_carry_nothing_where_it_holds(device):
    """With `ends` False (DEFAULT) the track goes on past its end knots at its end speed to -0.5 and N - 0.5
    (`tracks.sample`): the one or two outputs before frame 0 and after frame N - 1 are those frames moved up to half a
    step, and carry the caption as the others do. With `ends` the track holds there: those outputs are their frame
    unmoved, carry nothing, and are not read."""
    tracks, frames = caption(device)
    count = len(frames)
    for start in (-0.4, -0.2):
        instants = episode_instants(count, start)
        past = [t for t in instants if not 0 <= t <= count - 1]
        assert len(past) == 2 and past[0] < 0 < count - 1 < past[1]
        rows = {round(r['t'], 4): r for r in moved_rows(tracks, frames, instants=instants)['frames']}
        for t in past:
            carry = 4 * min(abs(t - render.nearest(t, count)), 0.5)
            assert rows[t]['pinned carry'] == (pytest.approx(carry, abs=0.01) if carry >= pinned.FLOOR else 0.0), t
            assert (rows[t]['pinned blob'] > cli.STILL) == (carry >= pinned.FLOOR), t
        held = {round(r['t'], 4): r for r in moved_rows(tracks, frames, True, instants)['frames']}
        assert all(held[t]['pinned blob'] == held[t]['pinned half blob'] == 0 for t in past)
        reader = pinned.Reader(frames, tracks[1], True)
        for t in past:
            n = render.nearest(t, count)
            image = render.at(frames, tracks[1:], n, t, ends=True)
            assert torch.equal(image, render.at(frames, tracks[1:], n, float(n), ends=True))
            assert float(reader.read(image, n, t)[1].max()) < pinned.HALF


def test_lines_along_the_move_and_a_drawing_that_follows_the_camera_are_not_counted(device):
    """overlay2's two signs (19 Dec 2026): a displacement counts for the part across the local structure only, and a
    pixel is proven only where it contradicts the lead's visible step on EVERY pair of its run. Without both (overlay1's
    reading) the lines are counted; without the second the check is."""
    for tracks, frames in (along(device), follows(device)):
        made = moved_rows(tracks, frames)
        assert made['pinned blob'] == 0, max(r['pinned anywhere blob'] for r in made['frames'])


def test_a_caption_that_fades_in_is_counted(device):
    gain = [min(1.0, 0.25 + 0.075 * n) for n in range(12)]
    tracks, frames = caption(device, gain=gain)
    rows = {round(r['t'], 4): r for r in moved_rows(tracks, frames)['frames']}
    carrying = [t for t in rows if 0 < t < 11 and off(t) == 0.4]
    assert carrying and all(rows[t]['pinned blob'] > cli.STILL for t in carrying)
    assert all('carried 1.6 px with the picture' in cli._held(rows[t], replace(cli.DEFAULT, still='skip')) for t in carrying)


@pytest.mark.parametrize('t', [4.4, 5.6])
def test_a_subpixel_hold_restores_the_letters_without_stopping_the_pan(device, t):
    tracks, frames = caption(device, speed=1.6)
    reader = pinned.Reader(frames, tracks[1])
    n = render.nearest(t, len(frames))
    source = frames[n].float() / 65535
    image = render.at(frames, [tracks[1]], n, t)
    before = reader(image, n, t)
    assert before['pinned blob'] == 0 and before['pinned half blob'] > cli.STILL
    fixed, row = pinned.local_hold(reader, image, n, t, 3 / 255, cli.STILL)
    assert row['local before'] > cli.STILL and row['local remaining'] == 0
    assert reader(fixed, n, t)['pinned half blob'] == 0
    restored = (fixed != image).any(0)
    assert int(restored.sum()) == row['local pixels'] > 100
    assert torch.equal(fixed[:, restored], source[:, restored])
    assert torch.equal(fixed[:, :32], image[:, :32])
    assert not torch.equal(fixed[:, :32], source[:, :32])
    # Every neighbour just outside the repair is within the ordinary contrast limit of the unmoved drawing.
    border = torch.nn.functional.max_pool2d(restored[None, None].float(), 3, 1, 1)[0, 0].bool() & ~restored
    assert (fixed - source).abs()[:, border].max() <= evaluate.NEAR


def test_a_local_hold_does_not_split_a_stroke_or_take_a_disconnected_change(device):
    high = torch.zeros(SIZE, dtype=torch.bool, device=device)
    high[30:35, 30:35] = high[35:40, 35:40] = high[64:72, 64:72] = True
    seen = high.clone()
    seen[64:72, 64:72] = False
    safe = torch.ones_like(seen)
    safe[39, 39] = False
    assert not pinned._complete_regions(high, seen, safe).any()
    safe[39, 39] = True
    assert torch.equal(pinned._complete_regions(high, seen, safe), seen)


@pytest.mark.parametrize('speed', [1.9999, 2.0, 2.0001])
def test_subpixel_credits_survive_the_two_pixel_alignment_boundary(device, speed):
    tracks, frames = caption(device, count=13, speed=speed)
    reader = pinned.Reader(frames, tracks[1])
    image = render.at(frames, [tracks[1]], 6, 6.4)
    fixed, row = pinned.local_hold(reader, image, 6, 6.4, 3 / 255, cli.STILL)
    assert row and row['local before'] > cli.STILL
    assert row['local remaining'] == 0 and not torch.equal(fixed, image)
    tracks, frames = along(device, count=13, speed=speed)
    reader = pinned.Reader(frames, tracks[1])
    image = render.at(frames, [tracks[1]], 6, 6.4)
    fixed, row = pinned.local_hold(reader, image, 6, 6.4, 3 / 255, cli.STILL)
    assert fixed is image and not row


@pytest.mark.parametrize('direction', [-1, 1])
def test_an_unconfirmed_part_of_a_stroke_holds_the_output_and_a_stray_pixel_does_not(device, direction, monkeypatch):
    """A single pixel denied by the other bracketing frame prevents copying the connected stroke."""
    n, t = 5, 5 + direction * 0.2
    lead = pan(1.6, 12, device)
    frames = torch.zeros((12, 3, *SIZE), dtype=torch.uint16, device=device)
    frames[n + direction, :, 63:66, 83:86] = 65535
    reader = pinned.Reader(frames, lead)
    pins = torch.zeros(SIZE, dtype=torch.bool, device=device)
    pins[60:70, 80:90] = True
    monkeypatch.setattr(reader, 'pins', lambda _: pins)
    image = torch.zeros((3, *SIZE), device=device)
    image[:, 61, 81] = 1
    fixed, row = pinned.local_hold(reader, image, n, t, 3 / 255, cli.STILL)
    assert fixed is image and not row
    image[:, 61:66, 81:86] = 1
    fixed, row = pinned.local_hold(reader, image, n, t, 3 / 255, cli.STILL)
    assert torch.equal(fixed, image)
    assert row == {'local before': 25, 'local remaining': 25, 'local pixels': 0}
    assert cli._held(row, cli.Policy.of('keep', ['still=local'])).startswith('a stationary patch')


@pytest.mark.parametrize('t', [-0.4, 0, 4.4, 6, 11.2])
def test_local_repair_never_reaches_across_cuts_whole_instants_or_a_fast_move(device, t, monkeypatch):
    tracks, frames = caption(device, speed=4)
    reader = pinned.Reader(frames, tracks[1])
    n = render.nearest(t, len(frames))
    image = render.at(frames, [tracks[1]], n, t)
    monkeypatch.setattr(reader, 'read', lambda *args: pytest.fail('Unnecessary reading'))
    result, row = pinned.local_hold(reader, image, n, t, 3 / 255, cli.STILL)
    assert result is image and not row


def test_a_blurred_caption_and_a_hold_under_six_frames_are_not_counted(device):
    tracks, frames = caption(device)
    # defocused by a gaussian of 3 px: no step over NEAR is left
    k = torch.exp(-torch.arange(-9, 10, device=device, dtype=torch.float32) ** 2 / 18)
    k = (k / k.sum())[None, None]
    x = frames.float().reshape(-1, 1, *SIZE)
    x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (9, 9, 0, 0), mode='replicate'), k[..., None, :])
    x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (0, 0, 9, 9), mode='replicate'), k[..., None])
    soft = x.reshape(frames.shape).round().to(torch.uint16)
    assert moved_rows(tracks, soft)['pinned blob'] == 0
    # held 5 frames, then gone: no run of 6
    tracks, frames = caption(device)
    _, bare = caption(device, gain=[0.0] * 12)
    short = torch.where(torch.tensor([3 <= n < 8 for n in range(12)], device=device)[:, None, None, None], frames, bare)
    assert moved_rows(tracks, short)['pinned blob'] == 0


@pytest.mark.parametrize('box', [(0, 7, 40, 152), (121, 128, 40, 152), (16, 112, 0, 4), (16, 112, 188, 192)])
def test_a_caption_carried_in_any_of_the_four_edge_bands_is_left_to_the_edge_check(device, box):
    tracks, frames = caption(device, shape=lambda n: letters(device, box))
    reader = pinned.Reader(frames, tracks[1])
    assert reader.pins(5).any()
    assert moved_rows(tracks, frames)['pinned blob'] == 0


def test_a_still_line_at_the_edge_of_the_band_counts_only_the_visible_part_of_the_window(device):
    """The first window reaching row 8 has nine visible rows. A line on row 20 fills one of fifteen."""
    mask = torch.zeros(SIZE, dtype=torch.bool, device=device)
    mask[8] = True
    assert pinned._most(mask) == 25
    assert pinned._most(mask.roll(12, 0)) == 15


@pytest.mark.parametrize('size', [(17, 11), (67, 93), (128, 192)])
def test_regions_match_the_full_zero_padded_windows_at_every_pixel(device, size):
    """The region includes every square with at least 63 pins, even one clipped on two sides."""
    generator = torch.Generator(device=device).manual_seed(246)
    mask = torch.rand(size, device=device, generator=generator) < 0.016
    field = mask[None, None].float()
    hits = torch.nn.functional.avg_pool2d(field, 63, 1, 31) * (63 * 63) >= 63
    expected = torch.nn.functional.max_pool2d(hits.float(), 63, 1, 31)[0, 0].bool()
    assert torch.equal(pinned.region(mask), expected)


def test_region_needs_all_63_pins_and_stops_at_the_last_qualifying_square(device):
    line = torch.zeros((65, 127), dtype=torch.bool, device=device)
    line[0, :62] = True
    assert not pinned.region(line).any()
    line[0, 62] = True
    expected = torch.zeros_like(line)
    expected[:63, :63] = True
    for dims in ((), (0,), (1,), (0, 1)):
        assert torch.equal(pinned.region(line.flip(dims)), expected.flip(dims))


def test_a_speck_left_when_a_caption_disappears_counts_for_six_more_frames(device):
    """The dot is too small to mark a graphic by itself. The nearby caption last marked one on frame 7."""
    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device), torch.arange(SIZE[1], device=device), indexing='ij')
    dot = (y >= 60) & (y < 62) & (x >= 90) & (x < 92)
    text, _ = letters(device, box=(48, 80, 40, 72))
    tracks, frames = caption(device, count=18, shape=lambda n: rimmed(dot | text if n <= 7 else dot))
    made = moved_rows(tracks, frames, instants=[n + 0.4 for n in range(7, 15)])
    rows = {round(r['t'], 4): r for r in made['frames']}
    for n in range(8, 15):
        row = rows[n + 0.4]
        assert row['pinned anywhere blob'] > 0
        assert (row['pinned blob'] > 0) == (n <= 13)


def test_a_caption_of_strokes_across_a_slanted_pan_counts_the_carry_across_them_only(device):
    """The first sign (still1-review's case): horizontal strokes, a structure of one direction, on a pan of (-8, -2) px
    a frame. Every pair moves them 2 px across, so they are proven; at 0.2 of a frame the pan carries them 0.4 px
    across and 1.6 px along, which the window cannot show but at their ends. Counted in full (no visible part) the
    whole strokes are: 155 in a window (at the tip 36)."""
    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device), torch.arange(SIZE[1], device=device), indexing='ij')
    lines = rimmed((y >= 40) & (y < 88) & (x >= 30) & (x < 162) & (y % 8 < 2))
    count = 12
    tracks, frames = caption(device, count, lead=moves([-8.0 * n for n in range(count)], device, [-2.0 * n for n in range(count)]),
                             shape=lambda n: lines)
    rows = {round(r['t'], 4): r for r in moved_rows(tracks, frames)['frames']}
    assert max(r['pinned blob'] for t, r in rows.items() if 0 < t < count - 1 and off(t) == 0.2) < 64


def test_strokes_along_a_pair_of_the_pan_are_not_tested_on_it_but_on_the_pairs_that_move_them_across(device):
    """The first sign in the proof (the reading review's B3, its second case): horizontal strokes on a pan of 8 px a frame
    across, whose vertical part is 3 px on every other pair and 0 on the others. On a pair of (8, 0) the lead moves
    them along themselves, which the window cannot tell from staying: not tested there, they are proven on the pairs
    of (8, 3). Read in full, those pairs are tested and never told, and all but the strokes' ends are lost."""
    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device), torch.arange(SIZE[1], device=device), indexing='ij')
    lines = rimmed((y >= 40) & (y < 88) & (x >= 30) & (x < 162) & (y % 8 < 2))
    count = 12
    lead = moves([-8.0 * n for n in range(count)], device, [-3.0 * ((n + 1) // 2) for n in range(count)])
    tracks, frames = caption(device, count, lead=lead, shape=lambda n: lines)
    reader = pinned.Reader(frames, tracks[1])
    assert all(reader.pins(n).sum() > 0.5 * pinned.sharp(frames[n]).sum() for n in (3, 5, 7))


def test_a_caption_that_drifts_a_pixel_a_frame_is_still_to_the_reading_on_a_fast_pan(device):
    """The place test takes the best match within a pixel, frame to frame: a part that floats a pixel a frame or less
    stays in place for it, and on a fast pan (every pair 2 px or more) it is proven and counted at the lead's carry.
    On a pan under 2 px a frame it is read against frame n, from which it has drifted more than a pixel: lost."""
    tracks, frames = caption(device, shape=lambda n: letters(device, x0=float(n)))
    rows = {round(r['t'], 4): r for r in moved_rows(tracks, frames)['frames']}
    carrying = [t for t in rows if 0 < t < 11 and off(t) == 0.4]
    assert carrying and all(rows[t]['pinned blob'] > cli.STILL for t in carrying)
    tracks, frames = caption(device, speed=1.5, shape=lambda n: letters(device, x0=float(n)))
    rows = {round(r['t'], 4): r for r in moved_rows(tracks, frames)['frames']}
    assert all(r['pinned half blob'] == 0 for r in rows.values())


def test_a_pixel_told_apart_from_the_lead_on_one_pair_is_not_pinned_and_on_two_it_is(device):
    """DECISIVE: a caption over clouds that hold still and jump 6 px on the last pair: frame 9 is told apart from the
    lead on that pair alone (the pairs before it do not move it, nor does the step from 9 to them). Over two jumps,
    frame 8 is told apart on both."""
    count = 11
    one = caption(device, count, lead=moves([0.0] * (count - 1) + [-6.0], device))
    two = caption(device, count, lead=moves([0.0] * (count - 2) + [-6.0, -12.0], device))
    assert not pinned.Reader(one[1], one[0][1]).pins(count - 2).any()
    assert pinned.Reader(two[1], two[0][1]).pins(count - 3).sum() > pinned.BLOCK


def test_a_still_speck_outside_any_graphic_region_is_not_counted(device):
    """A still speck of a few dozen pixels over the pan is pinned and carried 1.6 px, and counted with no region
    (`pinned anywhere blob`); it fills no 63 px square with 63 pinned pixels, so it is no graphic and not counted."""
    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device), torch.arange(SIZE[1], device=device), indexing='ij')
    speck = rimmed((y >= 60) & (y < 62) & (x >= 90) & (x < 92))
    tracks, frames = caption(device, shape=lambda n: speck)
    assert 0 < int(pinned.Reader(frames, tracks[1]).pins(5).sum()) < pinned.BLOCK
    rows = {round(r['t'], 4): r for r in moved_rows(tracks, frames)['frames']}
    carrying = [t for t in rows if 0 < t < 11 and off(t) == 0.4]
    assert all(rows[t]['pinned anywhere blob'] > cli.STILL and rows[t]['pinned blob'] == 0 for t in carrying)


def test_on_a_pan_under_2_px_a_frame_the_caption_is_proven_against_frame_n(device):
    """A pan of 1.5 px a frame moves nothing 2 px on a pair: each pair is read from frame n over the step from n
    instead, which reaches 2 px from the second frame on. The caption is proven, and carried 0.6 px at 0.4 of a frame:
    under the floor, counted from half a pixel."""
    tracks, frames = caption(device, speed=1.5)
    rows = {round(r['t'], 4): r for r in moved_rows(tracks, frames)['frames']}
    carrying = [t for t in rows if 0 < t < 11 and off(t) == 0.4]
    assert all(rows[t]['pinned blob'] == 0 and rows[t]['pinned half blob'] > cli.STILL for t in carrying)


def test_a_shot_of_six_frames_is_read_and_one_of_five_is_not(device):
    """A run of LASTING (6) frames through n is needed: a shot of 6 frames has one, a shot of 5 none."""
    for count, read in ((6, True), (5, False)):
        tracks, frames = caption(device, count)
        rows = {round(r['t'], 4): r for r in moved_rows(tracks, frames)['frames']}
        carrying = [t for t in rows if 0 < t < count - 1 and off(t) == 0.4]
        assert carrying and all((rows[t]['pinned blob'] > cli.STILL) == read for t in carrying), count
