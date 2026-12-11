import math
from typing import NamedTuple

import pytest
import torch

from cadence import evaluate, layers, render, synth
from cadence import geometry as g
from cadence.io import to_float, to_u16
from cadence.model import Layer, Track

SIZE = (64, 96)
RECT = (slice(20, 44), slice(36, 60))


def pattern(u, v):
    gen = torch.Generator().manual_seed(3)
    freq = (torch.rand(3, 2, 2, generator=gen) - 0.5) * 0.12
    phase = torch.rand(3, 2, generator=gen) * 2 * math.pi
    return torch.stack([
        0.15 + sum(0.35 * torch.sigmoid(4 * torch.sin(2 * math.pi * (freq[c, k, 0] * u + freq[c, k, 1] * v) + phase[c, k]))
                   for k in range(2))
        for c in range(3)
    ]).float()


def pan(speed, count, support=1.0):
    return Track(torch.stack([g.translation(speed * n, 0) for n in range(count)]), 'translation', SIZE, support)


def still(count, support=0.0):
    return Track(torch.eye(3, dtype=torch.float64).expand(count, 3, 3).clone(), 'identity', SIZE, support)


def stepped(xs, support=1.0):
    return Track(torch.stack([g.translation(x, 0) for x in xs]), 'translation', SIZE, support)


def shot(track, device, grain=0.0):
    gen = torch.Generator(device=device).manual_seed(1)
    frames = []
    for m in track.matrices:
        frame = pattern(*g.grid(torch.linalg.inv(m), SIZE, device))
        frames.append(frame + grain * torch.randn(frame.shape, generator=gen, device=device))
    return torch.stack(frames)


class Layered(NamedTuple):
    frames: torch.Tensor
    tracks: list
    layers: object


def layered(count, device, redrawn=(), shrunk=()):
    """A held, textured drawing (green under 0.35) over a striped backdrop sliding left 5.3 px a frame (green under
    0.35 too, so mid grey is far from both), uint16 with 1 code of grain, and its exact layers. Frames in `redrawn`
    carry another drawing; layers of frames in `shrunk` have their front 2 px smaller (a crawl)."""
    tracks = [still(count, 0.2), pan(-5.3, count, 0.8)]
    back = shot(tracks[1], device)
    back[:, 1] *= 0.4
    for n, m in enumerate(tracks[1].matrices):
        back[n, ::2] += 0.25 * torch.sigmoid(6 * torch.sin(2 * math.pi * g.grid(torch.linalg.inv(m), SIZE, device)[0] / 13)) - 0.1
    x = torch.arange(SIZE[1], device=device, dtype=torch.float32)
    y = torch.arange(SIZE[0], device=device, dtype=torch.float32)[:, None]

    def drawing(n):
        phase = 1.7 if n in redrawn else 0.0
        art = torch.stack([0.85 + 0.1 * torch.sin(0.9 * x + phase) + 0 * y, 0.2 + 0.1 * torch.cos(0.7 * y + 0.5 * x + phase),
                           0.7 + 0.15 * torch.sin(0.5 * y + phase) + 0 * x])
        cover = torch.zeros(3, *SIZE, device=device)
        cover[:, RECT[0], RECT[1]] = 1
        return art * cover, 1 - cover

    clean = torch.stack([drawing(n)[0] + drawing(n)[1] * back[n] for n in range(count)])
    gen = torch.Generator(device=device).manual_seed(2)
    frames = to_u16(clean + torch.randn(clean.shape, generator=gen, device=device) / 255)

    def layers_of(n, without=frozenset()):
        colour, transmission = drawing(n)
        if n in shrunk:
            inner = torch.zeros(3, *SIZE, device=device)
            inner[:, RECT[0].start + 2:RECT[0].stop - 2, RECT[1].start + 2:RECT[1].stop - 2] = 1
            transmission = 1 - inner
            colour = clean[n] - transmission * back[n]
        return [Layer(1, back[n], torch.zeros_like(back[n])), Layer(0, colour, transmission)]

    return Layered(frames, tracks, layers_of)


def redrawn_aside(device, polluted, glide=0.0):
    """A coat with a light rim on its left edge, held over a backdrop sliding right 4.5 px a frame and redrawn 12 px to
    the right at frame 4, with layers whose front holds the coat and 3 px around it. `polluted`: frame 4's back layer
    holds, in the band the redraw uncovers, what frame 3 shows there: the old rim (ep-a518's plate). With `glide`, the
    coat is never redrawn and slides that many px a frame on a track of its own."""
    count, x = 8, torch.arange(SIZE[1], device=device).expand(*SIZE)
    tracks = [pan(glide, count, 0.2) if glide else still(count, 0.2), pan(4.5, count, 0.8)]
    back = 0.05 + 0.15 * shot(tracks[1], device)
    left = lambda n: 40 + glide * n if glide else 40 if n < 4 else 52
    coat = lambda n: torch.where(x < left(n) + 2, 0.75, 0.4).expand(3, *SIZE)
    clean = torch.stack([torch.where(x < left(n), back[n], coat(n)) for n in range(count)])
    frames = to_u16(clean)
    old = g.warp(clean[3], tracks[1].matrices[3] @ torch.linalg.inv(tracks[1].matrices[4]))[0]

    def layers_of(n, without=frozenset()):
        behind = torch.where((x >= 40) & (x < 56) & polluted & (n == 4), old, back[n])
        clear = (x < left(n) - 3).float().expand(3, *SIZE)
        return [Layer(1, behind, torch.zeros_like(behind)), Layer(0, to_float(frames[n]) - clear * behind, clear)]
    return Layered(frames, tracks, layers_of)


def canopy(device, held=(0, 0), cloth=(0.62, 0.70, 0.80), ink=True, specks=0.0):
    """A flat cloth in a dark outline on a flat night, all on one track tilting down 8 to 24 px a frame (ep-a38's
    wagon), uint16 with 1 code of grain, and its layers: the frame behind, on the tilt, and in front, on the identity,
    a piece of `held` rows by columns kept at its source place, its lowest row 5 px under the cloth's top outline: up
    to 4 rows are cloth, 12 x 40 is a band about the outline. `specks`: codes added to every eighth pixel of every
    eighth row of the screen, the same in every frame."""
    size, ys = (176, 128), [0.0, 8.0, 20.0, 36.0, 56.0, 80.0]
    tracks = [Track(torch.eye(3, dtype=torch.float64).expand(6, 3, 3).clone(), 'identity', size, 0.2),
              Track(torch.stack([g.translation(0, y) for y in ys]), 'translation', size, 0.8)]
    y, x = torch.meshgrid(torch.arange(size[0], device=device), torch.arange(size[1], device=device), indexing='ij')
    night, cloth = (torch.tensor(c, device=device)[:, None, None] for c in ((0.10, 0.12, 0.20), cloth))
    gen = torch.Generator(device=device).manual_seed(5)
    frames = []
    for top in ys:
        edge = 30 * (((x - 64) / 44) ** 2 + ((y - top - 48) / 30) ** 2).sqrt() - 30  # px out of the ellipse
        paint = night + (cloth - night) * (0.5 - edge).clamp(0, 1)
        if ink:
            paint = paint + (0.06 - paint) * (1.5 - edge.abs()).clamp(0, 1)
        frames.append(paint + torch.randn(paint.shape, generator=gen, device=device) / 255
                      + specks * ((y % 8 == 0) & (x % 8 == 0)) / 255)
    frames = to_u16(torch.stack(frames))

    def layers_of(n, without=frozenset()):
        left = 64 - held[1] // 2
        band = ((y >= ys[n] + 24 - held[0]) & (y < ys[n] + 24) & (x >= left) & (x < left + held[1])).expand(3, *size)
        frame = to_float(frames[n])
        return [Layer(1, frame, torch.zeros_like(frame)), Layer(0, torch.where(band, frame, 0.0), (~band).float())]
    return Layered(frames, tracks, layers_of)


def figure(device, count=9, aside=2, first=0):
    """A flat brown figure creased every 9 px, held over a flat night sliding left 10 px a frame and redrawn on threes
    `aside` px to the right and back (from frame `first` of that cycle on), and its exact layers."""
    tracks = [still(count, 0.2), pan(-10.0, count, 0.8)]
    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device), torch.arange(SIZE[1], device=device), indexing='ij')
    night, brown = (torch.tensor(c, device=device)[:, None, None] for c in ((0.10, 0.12, 0.20), (0.55, 0.40, 0.30)))
    gen = torch.Generator(device=device).manual_seed(7)
    covers, frames = [], []
    for n in range(count):
        left = 20 + aside * (((n + first) // 3) % 2)
        edge = torch.maximum(torch.maximum(left - x, x - left - 56), torch.maximum(10 - y, y - 54)).float()
        fold = ((x - left - 4) % 9 - 4.5).abs() - 3.5
        covers.append((0.5 - edge).clamp(0, 1).expand(3, *SIZE))
        paint = brown + (0.05 - brown) * torch.maximum((1.5 - edge.abs()).clamp(0, 1), (0.5 - fold).clamp(0, 1))
        frames.append(night + covers[n] * (paint - night) + torch.randn(3, *SIZE, generator=gen, device=device) / 255)
    frames = to_u16(torch.stack(frames))

    def layers_of(n, without=frozenset()):
        back = night.expand(3, *SIZE)
        return [Layer(1, back, torch.zeros_like(back)), Layer(0, covers[n] * to_float(frames[n]), 1 - covers[n])]
    return Layered(frames, tracks, layers_of)


def held_back(device, block=(slice(8, 40), slice(20, 60)), contrast=1.0, only=None, count=8, through=0.0, lift=0.0,
              aside=False):
    """A textured, striped backdrop sliding 1.5 px a frame (under REACH at an in-between output: the stuck and torn patches do not
    judge it), its contrast about mid grey scaled by `contrast`, uint16 with 1 code of grain, and layers that hold the
    `block` (rows, columns) of it on the identity in front, in every frame or in frame `only`: backdrop held with the
    drawings (Log Horizon 30865). With `through`, the block lets that share of the moving backdrop through; with `lift`,
    it is drawn that much lighter than its frame has it (a colour no frame holds, which the guard writes as the frame
    has it); with `aside`, a third track with less support than the backdrop slides the other way."""
    tracks = [still(count, 0.2), pan(-1.5, count, 0.8)] + [pan(2.0, count, 0.05)] * aside
    clean = shot(tracks[1], device)
    for n, m in enumerate(tracks[1].matrices):
        clean[n, 1] = 0.2 + 0.6 * torch.sigmoid(12 * torch.sin(2 * math.pi * g.grid(torch.linalg.inv(m), SIZE, device)[0] / 13))
    clean = 0.5 + contrast * (clean - 0.5)
    gen = torch.Generator(device=device).manual_seed(4)
    frames = to_u16(clean + torch.randn(clean.shape, generator=gen, device=device) / 255)

    def layers_of(n, without=frozenset()):
        frame = to_float(frames[n])
        grab = torch.zeros(SIZE, dtype=torch.bool, device=device)
        if only is None or n == only:
            grab[block] = True
        return [Layer(1, frame, torch.zeros_like(frame)),
                Layer(0, torch.where(grab, (1 - through) * frame + lift, 0.0), torch.where(grab, through, 1.0).expand(3, *SIZE))]
    return Layered(frames, tracks, layers_of)


def credits(device, count=8):
    """Thin white strokes in a dark rim held over soft clouds drifting left 3 px a frame, and layers whose front holds
    the strokes and 3 px of cloud around them."""
    tracks = [still(count, 0.2), pan(-3.0, count, 0.8)]
    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device), torch.arange(SIZE[1], device=device), indexing='ij')
    box = (y >= 16) & (y < 48) & (x >= 8) & (x < 88)
    stroke = box & (((x % 7 < 2) & (y % 12 < 9)) | ((y % 12 == 0) & (x % 14 < 7)))
    rim, held = layers.dilate(stroke, 1) & ~stroke, layers.dilate(stroke, 4)
    clouds = []
    for m in tracks[1].matrices:
        u, v = g.grid(torch.linalg.inv(m), SIZE, device)
        sky = 0.35 + 0.12 * torch.sin(2 * math.pi * u / 40) * torch.cos(2 * math.pi * v / 30)
        clouds.append(torch.stack([sky, sky + 0.05, sky + 0.15]).float())
    clean = torch.stack([torch.where(stroke, 0.95, torch.where(rim, 0.08, c)) for c in clouds])
    gen = torch.Generator(device=device).manual_seed(6)
    frames = to_u16(clean + torch.randn(clean.shape, generator=gen, device=device) / 255)

    def layers_of(n, without=frozenset()):
        frame = to_float(frames[n])
        clear = (~held).float().expand(3, *SIZE)
        return [Layer(1, frame, torch.zeros_like(frame)), Layer(0, torch.where(held, frame, 0.0), clear)]
    return Layered(frames, tracks, layers_of)


def held_shape(device, size=(96, 160), shape=(30, 40), speed=20.0, count=8, step=2, rides=False, right=None, shade=0.25):
    """A drawing of `shape` rows by columns (shaded yellow in a dark outline) held still on screen over the backdrop of
    `pattern` panning left `speed` px a frame, redrawn every `step` frames 1 px smaller on each side, uint16 with 1
    code of grain, and its exact layers. With `rides` it is painted on the backdrop and pans with it; `right` puts its
    right edge at that column instead of the frame's middle; `shade` is the depth of its shading, a quarter by default
    (up to 24 codes a pixel)."""
    h, w = size
    tracks = [Track(torch.eye(3, dtype=torch.float64).expand(count, 3, 3).clone(), 'identity', size, 0.004),
              Track(torch.stack([g.translation(-speed * n, 0) for n in range(count)]), 'translation', size, 0.9)]
    y, x = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                          torch.arange(w, device=device, dtype=torch.float32), indexing='ij')
    gen = torch.Generator(device=device).manual_seed(4)
    backs, covers, frames = [], [], []
    for n, m in enumerate(tracks[1].matrices):
        backs.append(pattern(*g.grid(torch.linalg.inv(m), size, device)))
        cx = w / 2 if right is None else right - shape[1] / 2
        cx, k = cx + speed * ((count - 1) / 2 - n) * rides, n // step
        edge = torch.maximum((x - cx).abs() - shape[1] / 2 + k, (y - h / 2).abs() - shape[0] / 2 + k)
        ink = torch.tensor((0.95, 0.9, 0.05), device=device)[:, None, None] * (1 - shade + shade * torch.sin(0.25 * (x - cx) + 0.3 * y))
        covers.append(edge < 0)
        frames.append(torch.where(covers[n], torch.where(edge < -1.5, ink, 0.02), backs[n])
                      + torch.randn(3, h, w, generator=gen, device=device) / 255)
    frames = to_u16(torch.stack(frames))

    def layers_of(n, without=frozenset()):
        clear = (~covers[n]).float().expand(3, h, w)
        return [Layer(1, backs[n], torch.zeros_like(backs[n])), Layer(0, (1 - clear) * to_float(frames[n]), clear)]
    return Layered(frames, tracks, layers_of)


def held_for(device, shown, size=(96, 160), shape=(30, 40), count=8):
    """`held_shape`, held all along, in the frames of `shown` only; the others show the panning backdrop alone."""
    case, bare = held_shape(device, size, shape, count=count, step=99), held_shape(device, size, (0, 0), count=count)
    keep = torch.tensor([n in shown for n in range(count)], device=device)[:, None, None, None]
    return case._replace(frames=torch.where(keep, case.frames, bare.frames))


def striped(device, count=6):
    """A block of upright stripes 10 px apart, 36 rows by 80 columns, sliding left 10 px a frame on a track of its own
    over the backdrop of `pattern` panning left 25 px a frame (the most supported track), uint16 with 1 code of grain,
    and its exact layers. The stripes repeat at their step: held still, they read the same."""
    size = (96, 160)
    tracks = [Track(torch.eye(3, dtype=torch.float64).expand(count, 3, 3).clone(), 'identity', size, 0.004),
              Track(torch.stack([g.translation(-25.0 * n, 0) for n in range(count)]), 'translation', size, 0.8),
              Track(torch.stack([g.translation(-10.0 * n, 0) for n in range(count)]), 'translation', size, 0.2)]
    gen = torch.Generator(device=device).manual_seed(8)
    backs, covers, colours = [], [], []
    for n in range(count):
        backs.append(pattern(*g.grid(torch.linalg.inv(tracks[1].matrices[n]), size, device)))
        u, v = g.grid(torch.linalg.inv(tracks[2].matrices[n]), size, device)
        covers.append(((u >= 70) & (u < 150) & (v >= 30) & (v < 66)).float().expand(3, *size))
        colours.append((0.2 + 0.6 * (torch.cos(2 * math.pi * u / 10) > 0)).float().expand(3, *size) * covers[n])
    clean = torch.stack([colours[n] + (1 - covers[n]) * backs[n] for n in range(count)])
    frames = to_u16(clean + torch.randn(clean.shape, generator=gen, device=device) / 255)

    def layers_of(n, without=frozenset()):
        return [Layer(1, backs[n], torch.zeros_like(backs[n])), Layer(2, colours[n], 1 - covers[n])]
    return Layered(frames, tracks, layers_of)


def torn_edge(device, step=99, count=5):
    """A drawing over the top of the frame, its lower edge at row 40, sliding down 40 px a frame on a track of its own
    over the backdrop of `pattern` sliding down 34 px a frame (the most supported track), redrawn every `step` frames
    (s1-day-pan: her figure redrawn on threes along a tilt), uint16 with 1 code of grain, and its exact layers. The
    identity track reads each frame where it stands."""
    size = (160, 160)
    tracks = [Track(torch.stack([g.translation(0, 34.0 * n) for n in range(count)]), 'translation', size, 0.6),
              Track(torch.stack([g.translation(0, 40.0 * n) for n in range(count)]), 'translation', size, 0.3),
              Track(torch.eye(3, dtype=torch.float64).expand(count, 3, 3).clone(), 'identity', size, 0.004)]
    gen = torch.Generator(device=device).manual_seed(9)
    backs, covers, colours = [], [], []
    for n in range(count):
        backs.append(pattern(*g.grid(torch.linalg.inv(tracks[0].matrices[n]), size, device)))
        u, v = g.grid(torch.linalg.inv(tracks[1].matrices[n]), size, device)
        covers.append((v < 40).float().expand(3, *size))
        colours.append(pattern(u + 53 * (n // step), 3 * v) * covers[n])
    clean = torch.stack([colours[n] + (1 - covers[n]) * backs[n] for n in range(count)])
    frames = to_u16(clean + torch.randn(clean.shape, generator=gen, device=device) / 255)

    def layers_of(n, without=frozenset()):
        return [Layer(0, backs[n], torch.zeros_like(backs[n])), Layer(1, colours[n], 1 - covers[n])]
    return Layered(frames, tracks, layers_of)


def one_image(case):
    count = len(case.frames)
    return lambda t: render.at(case.frames, case.tracks[1:], render.nearest(t, count), t)


def scored(case, **rest):
    return evaluate.made_up(case.frames, case.tracks, output(case), front=lambda m: case.layers(m)[-1], **rest)


def rim(case, t, image):
    """The pixels left of the coat over 40 codes off the output's own frame: its old rim."""
    return int(((image - to_float(case.frames[render.nearest(t, 8)])).abs().amax(0)[:, 38:52] > 40 / 255).sum())


def output(case):
    count = len(case.frames)
    return lambda t: render.at(case.frames, case.tracks, render.nearest(t, count), t, case.layers)


def moved(tracks):
    return lambda past, n, t: render.at(past, tracks, n, t)


def report(name, scores):
    c = scores['controls']
    print(f'{name}: made up {scores["made up"]:.4f}, moved {scores["moved"]:.4f}, classes {scores.get("classes")}, controls: whole t '
          f'{c["whole t"]:.4f}, repetition {c["repetition"]:.4f}, grey strip {c["grey strip"]}')


def test_error_counts_codes_and_respects_the_mask(device):
    truth = torch.zeros(3, 2, 3, device=device)
    predicted = truth.clone()
    for (i, j), codes in {(0, 1): 5, (0, 2): 13, (1, 0): 25, (1, 1): 3}.items():
        predicted[1, i, j] = codes / 255
    e = evaluate.error(predicted, truth)
    assert (e['over4'], e['over12'], e['over24'], e['pixels']) == (3, 2, 1, 6)
    assert abs(e['mean'] - 46 / 18) < 1e-4
    assert abs(e['psnr'] - 10 * math.log10(18 / ((25 + 169 + 625 + 9) / 255 ** 2))) < 1e-3
    mask = torch.tensor([[True, False, True], [False, True, True]], device=device)
    m = evaluate.error(predicted, truth, mask)
    assert (m['over4'], m['over12'], m['over24'], m['pixels']) == (1, 1, 0, 4)
    assert evaluate.error(truth, truth)['psnr'] == 100


def test_against_truth_names_the_worst_frame(device):
    class Shot(NamedTuple):
        truth: torch.Tensor

    truth = torch.rand(5, 3, 8, 8, device=device)
    outputs = truth.clone()
    outputs[1, :, :2] += 0.1
    outputs[3, :, :5] += 0.2
    score = evaluate.against_truth(Shot(truth), list(outputs))
    assert score['worst'][:2] == [3, 1] and score['total']['over12'] == 56
    assert [f['over4'] for f in score['frames']] == [0, 16, 0, 40, 0]
    longer = torch.cat([outputs, outputs[:2] + 1])
    assert evaluate.against_truth(Shot(truth), iter(longer)) == score
    with pytest.raises(ValueError):
        evaluate.against_truth(Shot(truth), list(outputs[:4]))


def test_noise_is_the_layers_threshold_of_the_dominant_track(device):
    tracks = [still(6), pan(-5.0, 6)]
    assert evaluate.noise(shot(tracks[1], device), tracks) == 3 / 255
    grained = shot(tracks[1], device, grain=1 / 255)
    # 3.6 times the 30th percentile of the largest of three half normal channel differences of spread sqrt(2) codes
    assert 4.3 < evaluate.noise(grained, tracks) * 255 < 5.7
    assert evaluate.noise(grained, tracks) == layers.noise(to_u16(grained), tracks[1])


def test_made_up_is_near_zero_for_exact_layers_and_its_controls_hold(device):
    case = layered(6, device)
    classes = evaluate.layer_classes(6, case.tracks, case.layers)
    seen = []
    inside = [t for t in render.times(6) if t <= 5]
    scores = evaluate.made_up(case.frames, case.tracks, lambda t: seen.append(t) or output(case)(t), classes, inside)
    report('exact layers', scores)
    assert seen == inside
    assert [r['t'] for r in scores['frames']] == [t for t in inside if t != math.floor(t)]
    assert scores['made up'] < 0.002 and scores['classes']['strip'] < 0.02
    # past the last frame the backdrop moves on and uncovers paint only frames long before show: the gate holds a
    # layered shot still there (cli._attempt)
    past = evaluate.made_up(case.frames, case.tracks, output(case), classes, [5.6])
    assert past['classes']['strip'] > 0.1
    assert scores['controls']['whole t'] == 0 and scores['controls']['repetition'] == 0
    assert scores['controls']['grey strip'] > 0.97
    assert sum(r['strip'][1] for r in scores['frames']) > 20 * len(scores['frames'])
    assert 0.3 < scores['moved'] < 0.9


def test_made_up_sees_a_cross_fade_and_a_back_layer_left_with_a_hole(device):
    case = layered(6, device)
    classes = evaluate.layer_classes(6, case.tracks, case.layers)

    def fade(t):
        n, f = math.floor(t), t - math.floor(t)
        return (1 - f) * evaluate._image(case.frames[n]) + f * evaluate._image(case.frames[min(n + 1, 5)])

    faded = evaluate.made_up(case.frames, case.tracks, fade, classes)
    report('cross fade', faded)
    # a fade between smooth paint passes for motion; the stripes' double edges do not
    assert faded['made up'] > 0.05 and faded['controls']['whole t'] == 0

    def holed(n):
        back, front = case.layers(n)
        return [back._replace(colour=back.colour * front.transmission), front]

    hole = evaluate.made_up(case.frames, case.tracks, output(case._replace(layers=holed)), classes)
    report('hole', hole)
    assert hole['classes']['strip'] > 0.9 and hole['classes']['front'] < 0.01


def test_made_up_of_a_moved_frame_is_zero_without_classes(device):
    tracks = [still(6), pan(-5.3, 6)]
    frames = to_u16(shot(tracks[1], device))
    hard = torch.stack([(g.grid(torch.linalg.inv(m), SIZE, device)[0] % 16 < 8).float().expand(3, -1, -1) * 0.6 + 0.2
                        for m in tracks[1].matrices])
    # the resampled steps ring past the range of the 3 x 3 they come from, and are still the source moved
    assert evaluate.made_up(hard, tracks, lambda t: render.single(hard, tracks[1], t))['made up'] == 0
    scores = evaluate.made_up(frames, tracks, lambda t: render.single(frames, tracks[1], t))
    report('moved', scores)
    assert scores['made up'] < 0.001 and 'classes' not in scores and scores['controls']['grey strip'] is None
    repeated = evaluate.made_up(frames, tracks, lambda t: frames[math.floor(t)])
    assert repeated['made up'] == 0 and repeated['moved'] == 0


def test_the_score_reads_the_frame_the_render_moved_and_scores_as_if_it_read_it_itself(device):
    """In moved mode the render hands the score its warp of the output's own frame (`warped`). Frames of noise, so
    only an output's own frame explains it: the scores are those of the score's own reading, to the bit."""
    tracks = [still(6), pan(-5.3, 6)]
    frames = to_u16(torch.rand(6, 3, *SIZE, device=device))
    at = lambda warped: lambda t: render.at(frames, tracks[1:], render.nearest(t, 6), t, warped=warped)
    warped = {}
    shared = evaluate.made_up(frames, tracks, at(warped), warped=warped)
    assert shared == evaluate.made_up(frames, tracks, at(None)) and shared['made up'] < 0.01 and warped


def test_a_warp_left_for_another_frame_instant_or_track_is_not_read(device):
    """The score takes a handed warp only for the frame, the instant and the track it was made for. Here three are left
    at every instant, each off by one of them, and each is the output itself, which would explain every pixel."""
    tracks = [still(6), pan(-5.3, 6)]
    frames = to_u16(torch.rand(6, 3, *SIZE, device=device))
    output, other, warped = torch.rand(3, *SIZE, device=device), object(), {}

    def at(t):
        n, track = render.nearest(t, 6), id(tracks[1])
        warped.clear()
        warped.update({(n + 3, t, track): output, (n, t + 1.0, track): output, (n, t, id(other)): output})
        return output
    scores = evaluate.made_up(frames, tracks, at, warped=warped)
    assert scores == evaluate.made_up(frames, tracks, lambda t: output) and scores['made up'] > 0.01


def test_a_plane_on_another_planes_track_is_dragged_and_made_up_cannot_see_it(device):
    made = synth.make('multiplane', (540, 960), 12, 0, device)
    back, middle, front, flakes = made.tracks

    def scores(tracks):
        at = lambda t: render.at(made.frames, tracks, render.nearest(t, len(made.frames)), t, made.layers)
        return evaluate.made_up(made.frames, made.tracks, at)
    right = scores(made.tracks)
    slow, fast = scores([middle, middle, front, flakes]), scores([back, front, front, flakes])
    report('true tracks', right), report('back plane on the middle track', slow), report('middle on the front', fast)
    assert right['judged'] > 100 and right['dragged'] < 0.03
    assert slow['dragged'] > 0.5 and fast['dragged'] > 0.08
    assert slow['made up'] < 0.01
    still_shot = evaluate.made_up(made.frames, made.tracks, lambda t: made.frames[render.nearest(t, len(made.frames))])
    assert still_shot['judged'] == 0 and still_shot['dragged'] == 0


def test_grain_on_flat_paint_is_not_judged_as_dragged(device):
    made = synth.make('pan', (540, 960), 16, 0, device)
    lead = max(made.tracks, key=render.moves)
    gen = torch.Generator().manual_seed(1)
    grain = (torch.randn(made.frames.shape, generator=gen) * 1.5 / 255).to(device)
    flat = made.frames.float() / 65535
    flat[:, :, :300] = 0.4
    frames = to_u16((flat + grain).clamp(0, 1))
    scores = evaluate.made_up(frames, made.tracks, lambda t: render.single(frames, lead, t))
    assert scores['judged'] > 50 and scores['dragged'] < 0.06
    monkey = pytest.MonkeyPatch()
    monkey.setattr(evaluate, 'TEXTURED', 0.0)
    try:
        assert evaluate.made_up(frames, made.tracks, lambda t: render.single(frames, lead, t))['dragged'] > 0.2
    finally:
        monkey.undo()


def test_one_small_ghost_in_one_output_shows_as_a_blob(device):
    tracks = [still(6), pan(-5.3, 6)]
    frames = to_u16(shot(tracks[1], device))

    def ghosted(t):
        image = render.single(frames, tracks[1], t).clone()
        if abs(t - 2.4) < 1e-9:
            image[:, 20:32, 40:52] = 0.0
        return image

    clean = evaluate.made_up(frames, tracks, lambda t: render.single(frames, tracks[1], t))
    written = {}
    scores = evaluate.made_up(frames, tracks, ghosted, out=written.__setitem__)
    assert clean['blob'] <= 15 and scores['blob'] > 100
    # the patch is written as the source has it, held in place while the paint moves: the held pixels count it
    assert clean['stuck blob'] <= 15 and scores['stuck blob'] > 100
    assert [r['blob'] > 100 for r in scores['frames']].count(True) == 1
    # what is written has no pixel that no source frame holds: the ghost keeps the source's own pixels, the rest
    # is the output as it was made
    assert list(written) == render.times(6)
    mended, made = written[2.4], ghosted(2.4)
    assert torch.equal(mended[:, 20:32, 40:52], to_float(frames[2])[:, 20:32, 40:52])
    changed = (mended != made).any(0)
    assert changed[20:32, 40:52].all() and changed.sum() < 144 + 30
    assert evaluate.made_up(frames, tracks, lambda t: written[t])['blob'] <= 15


def test_a_near_miss_where_the_picture_moved_is_not_written_as_its_frames_pixel(device):
    tracks = [still(6), pan(-5.3, 6)]
    x = torch.arange(SIZE[1], device=device, dtype=torch.float64)
    frames = to_u16(torch.stack([torch.where((x - m[0, 2] >= 40) & (x - m[0, 2] < 46), 0.2, 0.7).float().expand(3, *SIZE)
                                 for m in tracks[1].matrices]))  # a dark bar over flat paint, 5.3 px a frame
    made = render.single(frames, tracks[1], 2.4).clone()       # the bar at columns 28 to 33, frame 2's at 30 to 35
    made[:, 10:20, 35] += 20 / 255     # a faint halo on light paint where frame 2 has the bar: 14 codes off its ranges
    made[:, 40:50, 36] = 39 / 255      # 9 codes darker than the range of frame 2 unmoved, which holds the bar beside it
    made[:, 25:28, 35] = 1.0           # a speck 74 codes off every range
    made[:, 54:63, 26:38] = 196 / 255  # a patch over the bar, mostly 15 codes off a range, nothing held inside
    written = {}
    scores = evaluate.made_up(frames, tracks, lambda t: made if t == 2.4 else render.single(frames, tracks[1], t),
                              out=written.__setitem__)
    assert next(r for r in scores['frames'] if r['t'] == 2.4)['made up'] * 64 * 96 > 10 + 10 + 3 + 7 * 10
    src, mended = to_float(frames[2]), written[2.4]
    # the halo moves with the paint, brought to the reading it nearly matches: its frame's pixel there is the bar
    assert (mended - made).abs().amax(0)[10:20, 35].max() < 24 / 255
    assert (src - made).abs().amax(0)[10:20, 35].min() > 100 / 255
    # the light paint around the dark one fits its frame's pixel better than the range it nearly matches
    assert torch.equal(mended[:, 40:50, 36], src[:, 40:50, 36])
    # a speck far from every range, and a patch with no held pixel around, are written as the source has them
    assert torch.equal(mended[:, 25:28, 35], src[:, 25:28, 35])
    assert torch.equal(mended[:, 55:62, 27:37], src[:, 55:62, 27:37])


def test_a_near_miss_behind_a_held_layer_is_clamped_behind_it_and_the_layer_put_back(device):
    under = torch.full((3, 8, 8), 0.5, device=device)
    under[:, 4, 4] = 0.6                                       # 12.75 codes over the one reading's range
    full = lambda v: torch.full_like(under, v)
    image, bad = full(0.2) + full(0.5) * under, torch.zeros(8, 8, dtype=torch.bool, device=device)
    bad[4, 4] = True
    reading = (full(0.45), full(0.55), torch.ones_like(bad), 0, True)
    written = evaluate._guard(image, under, bad, torch.where(bad, 0.0, image), [reading], (full(0.2), full(0.5)))
    assert torch.allclose(written[:, 4, 4], torch.full((3,), 0.2 + 0.5 * 0.55, device=device))
    assert torch.equal(written[:, ~bad], image[:, ~bad])


def test_a_held_glow_over_moving_paint_is_judged_behind_it(device):
    count = 6
    tracks = [still(count), pan(-5.3, count)]
    paint = 0.6 * shot(tracks[1], device)
    h, w = paint.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    glow = 0.45 * torch.exp(-((x - 60.0) ** 2 + (y - 30.0) ** 2) / (2 * 5.0 ** 2)).expand(3, -1, -1)
    clear = torch.ones(3, h, w, device=device)
    frames = paint + glow
    assert float(frames.max()) < 1
    layer = lambda n: (glow, clear)

    def over(t, plane=paint):
        return render.single(plane, tracks[1], t) + glow

    seen = evaluate.made_up(frames, tracks, over)
    behind = evaluate.made_up(frames, tracks, over, still=layer)
    assert seen['blob'] > 50 and behind['blob'] <= 5 and behind['made up'] < 0.0005
    assert behind['controls']['whole t'] == 0 and behind['controls']['repetition'] == 0
    torn = paint.clone()
    torn[:, :, 22:38, 52:68] = torn[:, :, 22:38, 52:68].flip(-1).roll(5, -2)
    bare = evaluate.made_up(frames, tracks, lambda t: over(t, torn), still=layer)
    assert bare['blob'] > 200
    # where the held layer lets less than half through, the pixel is the layer's own and is not judged here
    dense = torch.where(glow > 0.2, 0.3, 1.0)
    under = lambda t, plane: render.single(plane, tracks[1], t) * dense + glow
    covered = evaluate.made_up(paint * dense + glow, tracks, lambda t: under(t, torn), still=lambda n: (glow, dense))
    assert 50 < covered['blob'] < bare['blob'] - 50 and covered['controls']['repetition'] == 0
    # beside what is covered only one of the two frames can be read, so a little more goes unexplained
    assert evaluate.made_up(paint * dense + glow, tracks, lambda t: under(t, paint), still=lambda n: (glow, dense))['blob'] < 50


def test_light_that_stays_over_paint_that_moves_is_not_paint_held_in_place(device):
    count = 6
    tracks = [still(count), pan(-5.3, count)]
    paint = 0.6 * shot(tracks[1], device)
    paint[:, :, 14:50, 20:80] = 0.3                     # flat paint that moves, under the light
    h, w = paint.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
    glow = 0.25 * torch.exp(-((x - 50.0) ** 2 + (y - 32.0) ** 2) / (2 * 4.0 ** 2)).expand(3, -1, -1)
    clear = torch.ones(3, h, w, device=device)
    frames = paint + glow
    image = render.single(paint, tracks[1], 2.4) + glow
    every = {1: torch.ones(h, w, dtype=torch.bool, device=device)}
    tau = 3 / 255
    assert int(evaluate.stuck(image, frames, tracks, 2, 2.4, tau, every).sum()) > 30
    assert int(evaluate.stuck(image, frames, tracks, 2, 2.4, tau, every, lambda n: (glow, clear)).sum()) == 0
    # a block of the moving paint held whole on that layer is still found
    block = (x >= 4) & (x < 16) & (y >= 4) & (y < 12)
    solid = (torch.where(block, paint[2], 0.0), torch.where(block, 0.0, clear))
    held = torch.where(block, paint[2], render.single(paint, tracks[1], 2.4))
    assert int(evaluate.stuck(held, paint, tracks, 2, 2.4, tau, every, lambda n: solid)[4:12, 4:16].sum()) > 40


def test_backdrop_held_with_a_drawing_is_stuck_and_made_up_cannot_see_it(device):
    case = layered(8, device)
    grabbed = torch.zeros(SIZE, dtype=torch.bool, device=device)
    grabbed[2:18, 4:24] = True

    def greedy(n, lit=0.0):
        back, front = case.layers(n)
        frame = to_float(case.frames[n]) + lit
        return [back, front._replace(colour=torch.where(grabbed, frame, front.colour),
                                     transmission=torch.where(grabbed, 0.0, front.transmission))]

    exact = evaluate.made_up(case.frames, case.tracks, output(case))
    held = evaluate.made_up(case.frames, case.tracks, output(case._replace(layers=greedy)))
    assert exact['stuck blob'] <= 10 and exact['stuck'] < 0.001
    assert held['stuck blob'] > 100 and held['blob'] <= exact['blob'] + 10
    # held 12 codes over its frame, the block is mostly made up: what the guard brings to a reading moves by under
    # NEAR and is still held as seen, so it counts as the pixels it writes from the frame do
    lit = evaluate.made_up(case.frames, case.tracks, output(case._replace(layers=lambda n: greedy(n, 12 / 255))))
    assert lit['blob'] > 100 and lit['stuck blob'] > 120
    repeated = evaluate.made_up(case.frames, case.tracks, lambda t: case.frames[render.nearest(t, 8)])
    assert repeated['stuck'] > 0.1


def test_the_score_makes_each_reading_once_and_scores_as_if_it_made_them_every_time(monkeypatch, device):
    case = layered(8, device)
    grabbed = torch.zeros(SIZE, dtype=torch.bool, device=device)
    grabbed[2:18, 4:24] = True

    def greedy(n):  # a stuck patch, so the held pixels count
        back, front = case.layers(n)
        held = lambda x, v: torch.where(grabbed, v, x)
        return [back, front._replace(colour=held(front.colour, to_float(case.frames[n])), transmission=held(front.transmission, 0.0))]

    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device), torch.arange(SIZE[1], device=device), indexing='ij')
    glow = 0.2 * torch.exp(-((x - 30.0) ** 2 + (y - 30.0) ** 2) / 50.0).expand(3, -1, -1)
    veil = torch.where((y < 10) & (x < 14), 0.3, 1 - glow)  # over part of the patch the held layer lets under half through
    outputs = {t: output(case._replace(layers=greedy))(t) for t in render.times(8)}
    readings, stuck, warp = evaluate._readings, evaluate.stuck, g.warp
    warps = []
    monkeypatch.setattr(g, 'warp', lambda *a, **k: warps.append(1) or warp(*a, **k))
    for still in (None, lambda n: (glow, veil)):
        runs = []
        for fresh in (False, True):
            if fresh:  # what the score made before it kept anything: every reading, every warp, at every instant
                monkeypatch.setattr(evaluate, '_readings', lambda *a: a[5].clear() or readings(*a))
                monkeypatch.setattr(evaluate, 'stuck', lambda *a, **k: stuck(*a[:8], **k))
            warps.clear()
            written = []
            made = evaluate.made_up(case.frames, case.tracks, outputs.get, None, None, lambda t, image: written.append(image), still)
            runs.append((made, written, len(warps)))
            monkeypatch.undo()
            monkeypatch.setattr(g, 'warp', lambda *a, **k: warps.append(1) or warp(*a, **k))
        (kept, written, few), (fresh, every, many) = runs
        assert kept == fresh and kept['stuck blob'] > 100 and all(torch.equal(a, b) for a, b in zip(written, every, strict=True))
        assert few < 0.7 * many


def test_the_score_keeps_the_readings_of_the_two_frames_around_an_instant_only(monkeypatch, device):
    case, seen, readings = layered(8, device), [], evaluate._readings

    def kept_after(f, tr, t, tau, still, kept, *rest):
        out = readings(f, tr, t, tau, still, kept, *rest)
        seen.append((set(evaluate._brackets(t, 8)), set(kept)))
        return out
    monkeypatch.setattr(evaluate, '_readings', kept_after)
    evaluate.made_up(case.frames, case.tracks, output(case))
    assert len(seen) == len(render.times(8)) and all(kept == around for around, kept in seen)


def test_another_frames_drawing_showing_through_is_a_ghost_and_is_not_written(device):
    case = layered(8, device, redrawn={3, 4})
    exact = output(case)
    patch = (slice(None), slice(24, 40), slice(40, 56))

    def doubled(t):
        image = exact(t).clone()
        other = [m for m in (math.floor(t), math.floor(t) + 1) if m != render.nearest(t, 8)][0]
        image[patch] = to_float(case.frames[min(other, 7)])[patch]
        return image

    written = {}
    clean = evaluate.made_up(case.frames, case.tracks, exact)
    seen = evaluate.made_up(case.frames, case.tracks, doubled, out=written.__setitem__)
    assert clean['ghost blob'] <= 5 and seen['ghost blob'] > 100 and seen['blob'] <= clean['blob'] + 5
    assert [round(r['t'], 1) for r in seen['frames'] if r['ghost blob'] > 100] == [2.4, 2.8, 4.4, 4.8]
    off = lambda image: float(((image[patch] - to_float(case.frames[2])[patch]).abs().amax(0) > 8 / 255).float().mean())
    # the redrawn drawing is the first one shifted, so the backdrop's motion explains part of it by chance: the
    # rest, most of the patch, is written as the output's own frame has it
    assert off(doubled(2.4)) > 0.95 and off(written[2.4]) < 0.5
    assert (written[1.6] - doubled(1.6)).abs().max() < 8 / 255
    # nudged off the other frame's range at every other pixel, the second drawing is held by no reading; what is
    # written of it is never brought to the other frame's range where it stands, so it holds no ghost
    nudge = torch.zeros(SIZE, device=device)
    nudge[patch[1:]] = (torch.arange(16, device=device)[:, None] + torch.arange(16, device=device)) % 2 * 12 / 255
    nudged = {}
    assert evaluate.made_up(case.frames, case.tracks, lambda t: doubled(t) + nudge, out=nudged.__setitem__)['blob'] > 50
    assert evaluate.made_up(case.frames, case.tracks, nudged.get)['ghost'] == 0


def test_made_up_scores_the_given_instants_and_reads_only_the_shot(device):
    tracks = [still(6), pan(-5.3, 6)]
    frames = to_u16(shot(tracks[1], device))
    seen = []
    instants = [-0.4, -0.2, 0.0, 0.4, 2.0, 5.4]
    last = evaluate.made_up(frames, tracks, lambda t: seen.append(t) or frames[-1 if t < 0 else render.nearest(t, 6)],
                            instants=instants)
    assert seen == instants and [r['t'] for r in last['frames']] == [-0.4, -0.2, 0.4, 5.4]
    # before the shot only its first frame counts: its last frame there is made up
    assert [r['made up'] > 0.3 for r in last['frames']] == [True, True, False, False]


def test_layer_classes_put_the_strip_where_the_backdrop_comes_out_from_the_front(device):
    case = layered(6, device)
    classes = evaluate.layer_classes(6, case.tracks, case.layers)
    names = {name: k for k, name in enumerate(evaluate.CLASSES)}
    for t, columns in ((1.4, [34, 35]), (1.6, [60, 61])):
        strip = (classes(t) == names['strip']).nonzero()
        assert sorted(set(strip[:, 1].tolist())) == columns and set(strip[:, 0].tolist()) == set(range(20, 44))
    labels = classes(2.0)
    assert not (labels == names['strip']).any()
    assert (labels[30, 45], labels[30, 10], labels[30, 34], labels[30, 38]) == (
        names['front'], names['back'], names['edge'], names['edge'])
    edge = (labels == names['edge']).nonzero()
    assert (edge[:, 1].min(), edge[:, 1].max(), edge[:, 0].min(), edge[:, 0].max()) == (33, 62, 17, 46)


def test_flips_are_zero_for_steady_layers_and_see_a_crawl(device):
    case = layered(6, device)
    steady = evaluate.flips(case.frames, case.tracks, case.layers)
    assert steady['flips'] == 0 and steady['control'] > 0.1
    assert 0.5 * 24 * 24 / (64 * 96) < steady['held'] < 1.1 * 24 * 24 / (64 * 96)
    crawl = evaluate.flips(case.frames, case.tracks, layered(6, device, shrunk={1, 3}).layers)
    assert crawl['flips'] > 0.1 and sorted(crawl['worst'][:4]) == [0, 1, 2, 3]

    def faint(n):
        back, front = case.layers(n)
        return [back, front._replace(transmission=front.transmission + 0.2 * (n == 4))]

    pairs = evaluate.flips(case.frames, case.tracks, faint)['pairs']
    assert [p['flips'] > 0.9 * p['held'] for p in pairs] == [False, False, False, True, True]
    assert sum(p['flips'] for p in pairs[:3]) == 0


def test_held_pairs_is_near_zero_for_a_moved_frame_and_bad_for_repetition(device):
    tracks = [still(6), pan(-5.3, 6)]
    frames = shot(tracks[1], device, grain=0.5 / 255)
    good = evaluate.held_pairs(frames, tracks, moved(tracks))
    held = evaluate.held_pairs(frames, tracks, lambda past, n, t: past[n])
    assert good['noise'] == 3 and good['judged'] > 0.9 and good['redraw']['pairs'] == []
    assert good['kind'].startswith('upper bound')
    total = good['held']['total']
    # frames up to n do not show the band entering at n + 1: it keeps frame n's own pixels, which match by chance
    assert total['over4'] < 0.006 * total['pixels']
    assert held['held']['total']['over4'] > 0.5 * held['held']['total']['pixels']
    assert held['held']['total']['psnr'] < total['psnr'] - 15


def test_held_pairs_reads_frame_n_at_m_n_times_m_next_inverse(device):
    h, w = SIZE
    zoom = Track(torch.stack([g.about(g.similarity(1.4 * 1.01 ** n, 0.2 + 0.01 * n, -12.0 * n, 0.5 * n), 0.3 * w, 0.4 * h)
                              for n in range(6)]), 'similarity', SIZE, 1.0)
    tracks = [still(6), zoom]
    frames = shot(zoom, device)
    good = evaluate.held_pairs(frames, tracks, moved(tracks))
    assert good['judged'] > 0.8
    assert good['held']['total']['over4'] < 0.005 * good['held']['total']['pixels']


def test_held_pairs_judges_only_what_the_source_shows_holding(device):
    tracks = [still(6), pan(-5.3, 6)]
    frames = shot(tracks[1], device)
    frames[:, :, 44:60, 4:24] = torch.tensor([0.9, 0.1, 0.3], device=device)[:, None, None]
    frames[3, :, 20:40, 30:50] += 0.3

    def corrupt(pair):
        def wrong(past, n, t):
            out = frames[n + 1].clone()
            if n == pair:
                out[:, 20:40, 30:50] = 0
                out[:, 44:60, 4:24] = 0
            return out
        return evaluate.held_pairs(frames, tracks, wrong)['held']['pairs']

    base = evaluate.held_pairs(frames, tracks, lambda past, n, t: frames[n + 1])['held']['pairs']
    assert all(p['over4'] == 0 for p in base)
    assert corrupt(1)[1]['over4'] == 400 + 320
    assert corrupt(2)[2]['over4'] == 320
    assert base[0]['judged'] - base[2]['judged'] > 0.8 * 400 / (64 * 96)


def test_held_pairs_report_redrawn_drawings_apart(device):
    case = layered(6, device, redrawn={3})
    scores = evaluate.held_pairs(case.frames, case.tracks, lambda past, n, t: render.at(past, case.tracks, n, t, case.layers))
    assert [p['pair'] for p in scores['held']['pairs']] == [0, 1, 4]
    assert [p['pair'] for p in scores['redraw']['pairs']] == [2, 3]
    assert min(p['held share'] for p in scores['held']['pairs']) > 0.7
    assert max(p['held share'] for p in scores['redraw']['pairs']) < 0.3
    lone = evaluate.held_pairs(case.frames, [case.tracks[0]._replace(support=0.004), case.tracks[1]],
                               lambda past, n, t: past[n])
    assert [p['pair'] for p in lone['held']['pairs']] == [0, 1, 2, 3, 4]


def test_causal_held_pairs_never_show_the_predicted_frame_and_sample_the_whole_shot(device):
    tracks = [still(20), pan(-3.0, 20)]
    frames = shot(tracks[1], device)
    seen = []

    def predict(past, n, t):
        seen.append((len(past), n, t))
        return render.at(past, tracks, n, t)

    scores = evaluate.held_pairs(frames, tracks, predict, causal=True, sample=evaluate.SAMPLE)
    assert scores['kind'] == 'causal' and all(size == n + 1 and t == n + 1 for size, n, t in seen)
    pairs = [p['pair'] for p in scores['held']['pairs']]
    assert len(pairs) == evaluate.SAMPLE and pairs[0] <= 2 and pairs[-1] >= 16
    assert scores['held']['total']['over4'] < 0.01 * scores['held']['total']['pixels']
    assert len(evaluate.held_pairs(frames, tracks, predict, causal=True)['held']['pairs']) == 19


def test_a_stepped_track_is_scored_knot_to_knot(device):
    track = stepped([0.0] * 3 + [9.0] * 3 + [18.0] * 3)
    tracks = [still(9), track]
    frames = shot(track, device)
    assert evaluate.steps(tracks) == [(1, 4, 4.0), (4, 7, 7.0)]
    good = evaluate.held_pairs(frames, tracks, moved(tracks))
    held = evaluate.held_pairs(frames, tracks, lambda past, n, t: past[n])
    assert good['moved'] == [] and [p['target'] for p in good['held']['pairs']] == [4, 7]
    assert good['held']['total']['over4'] < 0.005 * good['held']['total']['pixels'] and good['judged'] > 0.8
    assert held['held']['total']['over4'] > 0.5 * held['held']['total']['pixels']
    twos = [still(6), stepped([0.0, 0.0, 7.0, 7.0, 14.0, 14.0])]
    assert evaluate.steps(twos) == [(0, 2, 2.5), (2, 4, 4.5)]
    mixed = twos + [pan(-1.0, 6, support=0.1)]
    off = evaluate.held_pairs(shot(twos[1], device), mixed, moved(mixed))
    assert off['moved'] == [0, 2] and off['held']['pairs'] == off['redraw']['pairs'] == []


def test_identity_is_exact_for_layers_that_recompose_and_bad_for_layers_that_do_not(device):
    tracks = [pan(-4.0, 4), pan(2.5, 4)]
    back = shot(tracks[0], device)
    ink = torch.ones(4, 3, *SIZE, device=device)
    for n in range(4):
        ink[n, :, 20:40, 30 + 3 * n:50 + 3 * n] = 0.2
    frames = 0.1 * (1 - ink) + ink * back

    def layers_of(n):
        return [Layer(0, back[n], torch.zeros_like(back[n])), Layer(1, 0.1 * (1 - ink[n]), ink[n])]

    def at(layers_fn):
        return lambda t: render.at(frames, tracks, render.nearest(t, 4), t, layers_fn)

    good = evaluate.identity(frames, tracks, at(layers_of))
    assert good['total']['over4'] == 0 and good['total']['psnr'] > 60 and good['moved'] == []
    bad = evaluate.identity(frames, tracks, at(lambda n: layers_of(n)[:1]))
    assert bad['total']['over4'] == 4 * 400


def test_identity_lists_the_frames_a_stepped_track_moves(device):
    track = stepped([0.0] * 3 + [9.0] * 3 + [18.0] * 3)
    frames = shot(track, device)
    tracks = [still(9), track]
    score = evaluate.identity(frames, tracks, lambda t: render.at(frames, tracks, render.nearest(t, 9), t))
    assert score['moved'] == [0, 2, 3, 5, 6, 8] and score['total']['over4'] == 0
    assert [f['frame'] for f in score['frames']] == [1, 4, 7]


def test_dropped_frames_score_the_interpolation(device):
    frames = shot(pan(-5.3, 9), device)

    def estimate(f):
        stride = 2 if len(f) < len(frames) else 1
        return [still(len(f)), pan(-5.3 * stride, len(f))]

    def convert_at(f, tracks, t):
        return render.at(f, tracks, render.nearest(t, len(f)), t)

    good = evaluate.dropped(frames, estimate, convert_at)
    held = evaluate.dropped(frames, estimate, lambda f, tracks, t: f[math.floor(t)])
    assert [s['frame'] for s in good['frames']] == [1, 3, 5, 7] and good['judged'] > 0.9
    assert good['total']['over4'] < 0.001 * good['total']['pixels']
    assert held['total']['over4'] > 0.5 * held['total']['pixels']


def test_paint_two_moving_tracks_explain_is_not_held_but_paint_held_beside_one_track_is(device):
    count = 5
    slide = lambda dy, support: Track(torch.stack([g.translation(0, -dy * k) for k in range(count)]), 'translation',
                                      SIZE, support)
    back, front = slide(12.0, 0.4), slide(20.0, 0.5)
    y, x = torch.meshgrid(torch.arange(SIZE[0], device=device, dtype=torch.float32),
                          torch.arange(SIZE[1], device=device, dtype=torch.float32), indexing='ij')
    cream, ink = (torch.tensor(c, device=device)[:, None, None] for c in ([0.95, 0.88, 0.72], [0.15, 0.12, 0.1]))
    cover = (x >= 40).float().expand(3, -1, -1)

    def layers_of(k, without=frozenset()):
        u = (y + 20 * k) % 40  # flat cream between strokes 20 and 40 px apart: the backdrop's step lands on cream too
        stroke = torch.clamp(2.5 - u.minimum(40 - u), 0, 1) + torch.clamp(1.5 - (u - 24.5).abs(), 0, 1)
        paint = pattern(x, y + 12 * k)
        return [Layer(1, paint, torch.zeros_like(paint)), Layer(2, cover * (cream + (ink - cream) * stroke), 1 - cover)]

    frames = to_u16(torch.stack([layers_of(k)[1].colour + (1 - cover) * layers_of(k)[0].colour for k in range(count)]))
    block = (x >= 8) & (x < 24) & (y >= 20) & (y < 36)

    def scores(tracks, held):
        def at(t):
            n = render.nearest(t, count)
            image = render.at(frames, tracks, n, t, layers_of)
            return torch.where(block, to_float(frames[n]), image) if held else image
        return evaluate.made_up(frames, tracks, at, instants=[1.6, 2.4])

    tracks = [still(count, 0.1), back, front]
    glided, held = scores(tracks, False), scores(tracks, True)
    # the cream that one neighbour proves on the backdrop's track glides with its own: not torn either
    assert glided['stuck'] == 0 and glided['torn blob'] == 0
    assert held['stuck blob'] > 200 and held['torn blob'] > 150
    # two tracks that move alike both explain the backdrop: paint held there is wrong whichever it rides
    assert scores([still(count, 0.1), back, slide(12.6, 0.3)], True)['stuck blob'] > 200


def test_a_drawing_redrawn_aside_leaves_no_old_rim_where_the_backdrop_carries_it(device):
    for polluted in (False, True):
        case = redrawn_aside(device, polluted)
        written = {}
        evaluate.made_up(case.frames, case.tracks, output(case), evaluate.layer_classes(8, case.tracks, case.layers),
                         out=written.__setitem__, front=lambda m: case.layers(m)[-1])
        # the old rim flashes in the first output of the new drawing; frame 3 moved holds it only through its drawing:
        # it is a ghost and is written as the output's own frame has it
        assert (rim(case, 3.6, output(case)(3.6)) > 100) == polluted and all(rim(case, t, written[t]) == 0 for t in written)
        # what frames 3 and 5 show of the backdrop, in the strip and at the border, is theirs to explain
        assert polluted or all(torch.equal(written[t][..., :48], output(case)(t)[..., :48]) for t in written)
    # lit 20 codes over every range at every other pixel, the rim is held by no reading and never brought to it
    nudge = (torch.arange(SIZE[0], device=device)[:, None] + torch.arange(SIZE[1], device=device)) % 2 * 20 / 255
    nudged = {}
    evaluate.made_up(case.frames, case.tracks, lambda t: output(case)(t) + nudge, evaluate.layer_classes(8, case.tracks, case.layers),
                     out=nudged.__setitem__, front=lambda m: case.layers(m)[-1])
    assert all(rim(case, t, nudged[t]) == 0 for t in nudged)
    # a front sliding on a track of its own is read through by the backdrop's track only, where that track reads the
    # frame (1.8 px to the left: clear up to column 40, it is read up to column 42); on its own track it is the paint
    case = redrawn_aside(device, False, 2.0)
    readings = evaluate._readings(case.frames, case.tracks, 2.4, 3 / 255, front=lambda m: case.layers(m)[-1])
    coat = [r for r in readings if r[3] == 2]
    assert torch.equal(coat[0][5], coat[0][2]) and coat[1][5][:, :43].all() and not coat[1][5][:, 43:].any()


def test_a_pixel_the_guard_replaces_where_nothing_holds_is_written_moved(device):
    """At 2.4 a band about the coat's edge is magenta and the column beside it a light grey 30 codes over frame 2's rim
    there, which no reading holds: the guard replaces them. Sliding 9 px a frame on a track of its own over a backdrop
    at 4.5, nothing holds still (the identity, as on footage, carries nothing): frame 2's pixel in place is its old
    edge (ep-a457's dots), so they are written as frame 2 moved, but for the column at the edge's fraction (61.6), and
    nothing is held. Where no moving track reads inside frame 2 (column 0 at 2.4) the pixel keeps frame 2's. Held, the
    coat's band is written as frame 2 has it."""
    off = lambda a, b: int(((a - b).abs().amax(0) > 24 / 255).sum())
    for glide, edge in ((0.0, 40), (9.0, 61)):
        case, written = redrawn_aside(device, False, glide), {}
        case = case._replace(tracks=case.tracks + [still(8)] * bool(glide))
        exact, src, band = output(case), to_float(case.frames[2]), (slice(None), slice(8, 56), slice(edge - 2, edge + 3))
        rim, line = (slice(None), slice(8, 56), slice(58, 59)), src[:, 8:56, 58:59] + 30 / 255

        def made(t):
            image = exact(t).clone()
            if abs(t - 2.4) < 1e-9:
                image[band] = torch.tensor([1.0, 0.0, 1.0], device=device)[:, None, None]
                image[:, 8:56, :1] = image[band][..., :1]
                image[rim] = line if glide else image[rim]
            return image
        scores = evaluate.made_up(case.frames, case.tracks, made, out=written.__setitem__,
                                  front=lambda m: case.layers(m)[-1])
        mended, row = written[2.4], next(r for r in scores['frames'] if abs(r['t'] - 2.4) < 1e-9)
        assert torch.equal(mended[:, 8:56, 0], src[:, 8:56, 0])
        if glide:
            assert off(exact(2.4)[band], src[band]) > 150 and off(mended[band], exact(2.4)[band]) <= 48
            assert off(exact(2.4)[rim], src[rim]) == 48 and off(mended[rim], exact(2.4)[rim]) == 0
            assert row['stuck blob'] == row['torn blob'] == 0
        else:
            assert off(g.warp(src, g.translation(-1.8, 0))[0][band], src[band]) > 100  # the backdrop's reading
            assert torch.equal(mended[band], src[band])


@pytest.mark.xfail(strict=True, reason='a front that holds flat backdrop too is read as a drawing (ep-a70, output 20222)')
def test_backdrop_that_another_frames_front_holds_too_is_not_written_as_a_ghost(device):
    count, x = 8, torch.arange(SIZE[1], device=device).expand(*SIZE)
    tracks = [still(count, 0.2), pan(12.0, count, 0.8)]
    edge = lambda n: 12 + 12 * n  # a light post slides right 12 px a frame and reaches the held block at frame 4
    back = torch.stack([torch.where((x < edge(n)) & (x >= edge(n) - 30), 0.5, 0.1).expand(3, *SIZE) for n in range(count)])
    block = (x >= 60) & (x < 80)
    frames = to_u16(torch.where(block, 0.8, back))

    def layers_of(n, without=frozenset()):  # exact, but each front also holds the flat dark paint between post and block
        held = (block | ((x >= edge(n)) & (x < 60))).expand(3, *SIZE)
        return [Layer(1, back[n], torch.zeros_like(back[n])), Layer(0, torch.where(held, to_float(frames[n]), 0.0), (~held).float())]
    case, written = Layered(frames, tracks, layers_of), {}
    evaluate.made_up(frames, tracks, output(case), out=written.__setitem__, front=lambda m: layers_of(m)[-1])
    # at 3.6 the strip the post has not reached shows dark backdrop, which frame 3 holds under its front: no ghost
    assert all((written[t] - output(case)(t)).abs().max() < 24 / 255 for t in written)


def test_a_band_held_on_cloth_that_one_frame_proves_moving_is_a_tear(device):
    """ep-a38's wagon. Flat cloth inside a travelling outline, and the night outside it, are told by the one neighbour
    the outline crosses (toward the other both readings show the same flat paint), so the stuck patch cannot see a
    band of them held at its source place; with nothing near them proven to hold, one neighbour is proof enough. Held
    12 codes off its surround, a band is not a tear an eye sees."""
    inner = [t for t in render.times(6) if 0.5 < t < 4.5]  # both neighbours there, so one proof is not both
    held = scored(canopy(device, (12, 40)), instants=inner)
    assert held['torn blob'] > 100 > held['stuck blob']
    assert scored(canopy(device), instants=inner)['torn blob'] == 0
    night = (0.10 + 12 / 255, 0.12 + 12 / 255, 0.20 + 12 / 255)
    assert scored(canopy(device, (12, 40), night, False), instants=inner)['torn blob'] == 0
    # a shot's end frame has one neighbour, which tells: ep-a326, 328 and 343 are torn from their first output on
    assert scored(canopy(device, (12, 40)), instants=[0.4])['torn blob'] > 16
    # grain fixed to the screen, under twice the threshold, proves no hold (ep-a243 would read 47 for its 75)
    assert scored(canopy(device, (12, 40), specks=8), instants=inner)['torn blob'] > 100


@pytest.mark.xfail(strict=True, reason="a held drawing redrawn across a shot's first or last pair reads as torn: one "
                   'neighbour, whose backdrop step explains flat paint by chance (street-busy, output 1: 49)')
def test_a_held_drawing_redrawn_across_the_shots_first_pair_is_not_a_tear(device):
    assert scored(figure(device, 9, 7, 2), instants=[0.4])['torn blob'] <= 5


@pytest.mark.xfail(strict=True, reason='a moving track that carries a pixel under REACH px by the instant excuses it, '
                   'whatever rides that track: a tear beside one is not counted')
def test_a_tear_beside_a_track_that_hardly_moves_is_counted(device):
    case = canopy(device, (12, 40))
    drift = Track(torch.stack([g.translation(0.7 * n, 0) for n in range(6)]), 'translation', (176, 128), 0.01)
    assert scored(case._replace(tracks=case.tracks + [drift]), instants=[2.4, 3.4])['torn blob'] > 16


def test_a_tear_counts_where_two_outputs_within_a_second_show_it(monkeypatch, device):
    """A speck in one output is not seen (Youjo Senki 26210-26245: 131 in its first output alone, on a fading glow;
    26788-26859: 21 and 19, two seconds apart); a tear in two outputs within PERSIST frames is (the reference's shot
    532: 52 and 20, four frames apart, the text's halo in the eight outputs between; Yani Neko 20348-20425: 21 and 19,
    eight frames apart, a dotted fringe on an arm's shade edge). The gate reads `torn twice`."""
    case = canopy(device, (12, 40))
    bare = canopy(device)
    once = case._replace(layers=lambda n, without=frozenset(): (case if n == 2 else bare).layers(n))
    alone = scored(once, instants=[2.4])
    assert alone['torn blob'] > 50 and alone['torn twice'] == 0
    assert scored(once, instants=[2.4, 2.6])['torn twice'] == 0  # the next output shows none of it
    assert scored(once, instants=[1.6, 2.4])['torn twice'] > 50
    assert scored(case, instants=[1.4, 3.4])['torn twice'] > 50
    monkeypatch.setattr(evaluate, 'PERSIST', 1.5)
    assert scored(case, instants=[1.4, 3.4])['torn twice'] == 0


def test_a_second_is_twenty_four_frames(device):
    """The window of `torn twice` is one second of source: the shot's six frames again from frame 24 on, torn alike,
    count from outputs 24 frames apart and not from 24.4."""
    case = canopy(device, (12, 40))
    pick = [*range(6), *[5] * 18, *range(6)]
    frames = torch.stack([case.frames[k] for k in pick])
    again = Layered(frames, [t._replace(matrices=t.matrices[pick]) for t in case.tracks],
                    lambda n, without=frozenset(): case.layers(pick[n]))
    assert scored(again, instants=[2.4, 26.4])['torn twice'] > 50
    assert scored(again, instants=[2.4, 26.8])['torn twice'] == 0


def test_what_holds_with_a_held_drawing_is_not_a_tear(device):
    """Paint a neighbour proves moving beside a drawing proven to hold, or that a neighbour able to tell denies, is
    held with the drawing, not torn from what moves: a figure redrawn on threes, credit text held with a margin of
    soft cloud, a coat's edge across a redraw (ep-a518's plate or not)."""
    for case in (figure(device), credits(device), redrawn_aside(device, False), redrawn_aside(device, True)):
        scores = scored(case)
        assert scores['torn blob'] <= 5 and scores['stuck blob'] <= 5


def test_paint_within_six_pixels_of_a_proven_hold_is_not_alone(device):
    """One neighbour's proof counts only ALONE px clear of anything proven to hold: nearer, paint may be held with it (a
    drawing's soft edge, its layer's margin). The drawing of `layered` is rows 20 to 43, columns 36 to 59."""
    case = layered(8, device)
    lone = evaluate._follows(case.frames, case.tracks, 3, evaluate.noise(case.frames, case.tracks))[2][1]
    assert not lone[14:50, 30:66].any() and lone[13, 30:66].float().mean() > 0.8


def test_a_glide_is_judged_only_where_its_frame_shows_it(device):
    """A border strip that no frame of its drawing shows keeps its source pixels (`render.at`, s1-day-pan's figure at
    0.93 s): its frame moved there repeats its edge, which says nothing of what gliding would show."""
    tracks = [still(6), Track(torch.stack([g.translation(0, 20.0 * n) for n in range(6)]), 'translation', SIZE, 1.0)]
    frames = shot(tracks[1], device)
    every = {1: torch.ones(SIZE, dtype=torch.bool, device=device)}
    held = evaluate.stuck(frames[2], frames, tracks, 2, 2.4, 3 / 255, every, lone=True)
    assert not held[:8].any() and held[8:].float().mean() > 0.9  # 2.4 is 8 px down the tilt from frame 2
    assert not evaluate.stuck(frames[2], frames, tracks, 2, 2.05, 3 / 255, every, lone=True).any()  # 1 px: under REACH


def test_a_held_drawing_moved_with_the_picture_is_carried_and_no_other_score_sees_it(device):
    """Log Horizon 757: a rock held on screen while the camera follows it over ground panning up to 85 px a frame was
    moved as one image, carried up to 33 px and back at each source frame. Every pixel of such an output is its frame
    moved by the one track, so made up pixels, ghosts and the held scores read 0."""
    inner = [t for t in render.times(8) if t <= 7]
    case = held_shape(device)
    moved = evaluate.made_up(case.frames, case.tracks, one_image(case), instants=inner)
    assert all(r['carried blob'] > 150 for r in moved['frames'])
    assert moved['made up'] == moved['ghost blob'] == moved['stuck blob'] == moved['torn blob'] == 0
    for right in (output(case), lambda t: case.frames[render.nearest(t, 8)]):  # held on its layer, or not moved at all
        assert evaluate.made_up(case.frames, case.tracks, right, instants=inner)['carried blob'] <= 1
    # painted on the backdrop and redrawn on threes, it rides the pan: nothing holds
    rides = held_shape(device, (96, 240), rides=True, step=3)
    assert evaluate.made_up(rides.frames, rides.tracks, one_image(rides), instants=inner)['carried blob'] == 0


def test_a_shot_of_one_pair_is_judged_by_its_one_neighbour(device):
    """In a shot of two frames each frame has one neighbour, whose word stands: the held drawing is carried, the one
    that rides the pan is not."""
    inner = [t for t in render.times(2) if 0 < t < 1]
    for rides, carried in ((False, True), (True, False)):
        case = held_shape(device, (96, 240), count=2, step=99, rides=rides)
        moved = evaluate.made_up(case.frames, case.tracks, one_image(case), instants=inner)
        assert len(moved['frames']) == len(inner) > 0 and (moved['carried blob'] > 150) == carried
        assert moved['carried blob'] > 150 or moved['carried blob'] == 0


def test_a_carry_lasts_only_over_two_pairs_of_frames(device):
    """One pair of frames cannot tell a held drawing from one redrawn where it stood (Log Horizon 12204, the shot's
    first frame: a banner redrawn every frame stands 1.4 px from its next drawing on a pan of 5.7 px). Shown in frames
    3 and 4 alone the drawing is carried in their outputs and nowhere else: its patch is over the bound, its lasting
    patch is not; shown in frames 3 to 5 it holds over two pairs, and outputs of frames 3 and 5 both carry it."""
    inner = [t for t in render.times(8) if t <= 7]
    for shown, lasts in (((3, 4), False), ((3, 4, 5), True)):
        case = held_for(device, shown)
        moved = evaluate.made_up(case.frames, case.tracks, one_image(case), instants=inner)
        assert moved['carried blob'] > 150
        assert moved['carried lasting'] > 150 if lasts else moved['carried lasting'] <= 16
        assert [r['carried lasting'] for r in moved['frames']][-1] == moved['carried lasting']


def test_a_drawing_is_not_carried_past_the_shots_ends(device):
    """Moved as one image, an output half a frame before the shot's first frame or after its last shows that frame
    moved on at the track's last speed, with that frame on both sides of the instant. Yani Neko 6898-6906, a tilt of
    67 px a frame: its carried patch read over the bound there only, 76 and 68 on flat paint. It is read at the
    instants between two frames of the shot that show the same frame."""
    case = held_shape(device)
    outside = evaluate.made_up(case.frames, case.tracks, one_image(case), instants=[-0.4, 7.4])
    assert len(outside['frames']) == 2 and outside['carried blob'] == outside['carried lasting'] == 0
    inside = evaluate.made_up(case.frames, case.tracks, one_image(case), instants=[0.4, 6.6])
    assert len(inside['frames']) == 2 and inside['carried lasting'] > 150


def test_a_drawing_is_carried_only_by_three_pixels_or_more(device):
    """0.4 of a frame from its source frame, a pan under 7.5 px a frame carries nothing CARRY px: never judged (Log
    Horizon 8810-9133: a defocused fin's rim carried 2.2 px, which nobody sees; the drawings seen carried went 5 to 33
    px). What it carries is counted where it changes the picture by over NEAR."""
    inner = [t for t in render.times(8) if t <= 7]
    for speed, carried in ((7.4, False), (7.6, True)):
        case = held_shape(device, speed=speed)
        assert (evaluate.made_up(case.frames, case.tracks, one_image(case), instants=inner)['carried blob'] > 50) == carried
    # carried 3 px, soft shading changes by under NEAR (9 codes): its outline counts, its inside does not (126 if it did)
    soft = held_shape(device, speed=7.6, shade=0.05)
    assert 0 < evaluate.made_up(soft.frames, soft.tracks, one_image(soft), instants=inner)['carried blob'] <= 60


def test_what_the_other_neighbour_shows_on_the_track_is_not_held(device):
    """Stripes that repeat at the pan's step read the same held or moved, so a frame beside a pair whose track is 4 px
    off is proven held by that pair alone; its other neighbour shows it where the track puts it, so it moves. On the
    frame's own border band the other neighbour reads nothing and that pair's word stands."""
    case = held_shape(device, shape=(0, 0))
    x = torch.arange(160, device=device)
    frames = to_u16(torch.stack([(0.3 + 0.4 * (torch.cos(2 * math.pi * (x + 20 * n) / 10) > 0)).float().expand(3, 96, 160)
                                 for n in range(8)]))
    off = case.tracks[1].matrices.clone()
    off[3] = off[3] @ g.translation(4.0, 0)
    track = case.tracks[1]._replace(matrices=off)
    tau = evaluate.noise(frames, case.tracks)
    assert layers.evidence(frames, track, 2, tau).front[:, 20:140].float().mean() > 0.5
    assert not evaluate._holds(frames, track, 2, tau)[:, :140].any()
    # on the backdrop of `pattern` such a pair proves next to nothing
    off_case = case._replace(tracks=[case.tracks[0], track])
    assert evaluate.made_up(case.frames, off_case.tracks, one_image(off_case))['carried blob'] < 16


def test_a_drawing_is_carried_only_where_its_frame_shows_what_the_output_shows(device):
    """Rows and columns the track brings in come from another frame (`render.at`): what holds there is not judged
    (Log Horizon 793, Re:Zero 32: the border fill under a head at the frame's top). 3.4 is 8 px along the pan from
    frame 3, so frame 3 shows columns up to 151."""
    case = held_shape(device, right=160)
    tau = evaluate.noise(case.frames, case.tracks)
    held = evaluate.carried(one_image(case)(3.4), case.frames, case.tracks[1], 3, 3.4, tau)
    assert not held[:, 152:].any() and held[40:56, 125:152].float().mean() > 0.5


def test_paint_another_track_carries_is_not_held(device):
    """s1-day-pan read 132 carried on her soft trees and clouds, which ride a second track: against her own track
    alone a pixel there was proven to hold whenever it read the same held still. Stripes that slide on their own
    track, by their own period a frame, read so everywhere; they are neither held nor the lead's, and moved rightly
    by their layer they are not carried."""
    case = striped(device)
    tau = evaluate.noise(case.frames, case.tracks)
    block = (slice(34, 62), slice(54, 116))
    assert evaluate._holds(case.frames, case.tracks[1], 2, tau)[block].float().mean() > 0.5
    assert not evaluate._holds(case.frames, case.tracks[1], 2, tau, (case.tracks[2],)).any()
    inner = [t for t in render.times(6) if t <= 5]
    assert scored(case, instants=inner)['carried lasting'] <= 16


@pytest.mark.xfail(strict=True, reason='the lasting patch compares the sizes of two frames\' patches, not their places: '
                                       'at one place, Youjo Senki 177\'s plane, drifting on screen, reads 39 for 53')
def test_two_drawings_carried_at_two_places_are_not_one_lasting_drawing(device):
    """A drawing held in frames 2 and 3 at the left and another in frames 4 and 5 at the right are each held over one
    pair of frames only, so neither lasts; outputs of frames 2 and 4, two apart, both carry one."""
    inner = [t for t in render.times(8) if t <= 7]
    left = held_shape(device, (96, 240), right=70, step=99)
    right = held_shape(device, (96, 240), right=200, step=99)
    bare = held_shape(device, (96, 240), (0, 0))
    pick = torch.tensor([0, 0, 1, 1, 2, 2, 0, 0], device=device)[:, None, None, None]
    frames = torch.where(pick == 1, left.frames, torch.where(pick == 2, right.frames, bare.frames))
    case = left._replace(frames=frames)
    moved = evaluate.made_up(case.frames, case.tracks, one_image(case), instants=inner)
    assert moved['carried blob'] > 150 and moved['carried lasting'] <= 16


def test_a_drawing_torn_at_the_frames_edge_is_seen_beside_its_redraws(device):
    """s1-day-pan, beside each redraw: the rows her track brings in at the frame's edge show in no frame of her
    drawing, so the render keeps her own pixels there unmoved (`render.at`), and a band 12 to 37 rows tall holds while
    the rows under it move: her hair, eye and collar cut across the frame. No neighbour of that drawing shows those
    rows, so the torn patch reads nothing. A drawing redrawn on twos is torn so beside its redraws; held, it is not."""
    inner = [t for t in render.times(5) if t <= 4]
    for step, torn in ((99, False), (2, True)):
        made = scored(torn_edge(device, step), instants=inner)
        rows = [r['border blob'] for r in made['frames']]
        assert (made['border blob'] > 60) == torn and made['torn blob'] <= 16 and made['carried lasting'] <= 16
        if torn:  # after frames 1 and 3, the top rows; before frame 4, the last of its drawing, the bottom ones
            assert [t for t, r in zip([t for t in inner if t != int(t)], rows) if r > 60] == [1.2, 3.2, 3.6]


def test_backdrop_held_with_the_drawings_where_its_own_frame_moves_it_is_counted(device):
    """Log Horizon 30865: camouflaged creatures that ride the backdrop's zoom were held whole with the drawings, which
    no patch reads (not the damage the looks saw there: its refocused forest, whose pixels no neighbour proves moving,
    is hardly marked). A block of a backdrop that its own frame's evidence moves, held in front, counts in two outputs
    in a row; one output alone does not; nor does a held drawing, backdrop too faint to change over NEAR by the move,
    or a made up block the guard writes as its frame has it."""
    grabbed = scored(held_back(device))
    assert grabbed['held back twice'] > 0.02 and grabbed['stuck blob'] == grabbed['torn twice'] == 0
    once = scored(held_back(device, only=0))
    assert once['held back'] > 0.02 and once['held back twice'] == 0
    assert scored(held_back(device, contrast=0.15))['held back twice'] == 0
    assert scored(layered(8, device))['held back twice'] == 0
    bare = held_back(device, block=(slice(0, 0), slice(0, 0)))

    def grey(n, without=frozenset()):
        back, front = bare.layers(n)
        return [back._replace(colour=back.colour.index_put((torch.arange(3, device=device)[:, None, None],
                                                            torch.arange(8, 40, device=device)[:, None],
                                                            torch.arange(20, 60, device=device)), torch.tensor(0.5, device=device))),
                front]
    guarded = scored(bare._replace(layers=grey))
    assert guarded['blob'] > 100 and guarded['held back twice'] == 0
    # what is shown is judged: a block letting the moving backdrop through is not held, one the guard writes as its
    # frame has it is; and the backdrop is the best supported moving track, not a lesser one
    assert scored(held_back(device, through=0.4))['held back twice'] == 0
    assert scored(held_back(device, lift=0.3))['held back twice'] > 0.02
    assert scored(held_back(device, aside=True))['held back twice'] > 0.02


def test_a_held_output_is_written_as_its_source_frame_and_left_out_of_every_score(device):
    track = pan(-6.0, 9)
    frames, tracks = shot(track, device), [still(9), track]

    def torn(t):
        image = render.single(frames, track, t).clone()
        if render.nearest(t, 9) == 4:
            image[:, 20:40, 30:50] = 1.0
        return image
    times = render.times(9)
    hold = lambda t: render.nearest(t, 9) == 4 and t != math.floor(t)
    for held_on in (False, True):
        written = []
        scores = evaluate.made_up(frames, tracks, torn, out=lambda t, image: written.append((t, image)),
                                  hold=(lambda t, row: "held" if hold(t) else None) if held_on else None)
        assert [t for t, _ in written] == times
        if not held_on:
            assert scores['blob'] > 100 and scores['held'] == []
            continue
        assert scores['held'] == [t for t in times if hold(t)] and len(scores['held']) == 2
        assert scores['blob'] == 0 and not {r['t'] for r in scores['frames']} & set(scores['held'])
        for t, image in written:
            assert torch.equal(image, frames[4]) if hold(t) else not (image[:, 20:40, 30:50] == 1.0).all()
        # the outputs shown converted still move: a held one does not dilute `moved`
        plain = evaluate.made_up(frames, tracks, lambda t: render.single(frames, track, t))
        kept = [r['moved'] for r in plain['frames'] if not hold(r['t'])]
        assert abs(scores['moved'] - sum(kept) / len(kept)) < 1e-9


RUNNING = ('torn twice', 'carried lasting', 'held back twice')


def test_the_gate_reads_each_row_before_its_output_is_written_and_a_held_one_is_its_source_frame(device):
    """The gate (`hold(t, row)`) gets the output's row before anything is written: an output it holds is written as its
    source frame to the bit and its row is set aside, with why; every output shown is written and scored as without a
    gate, to the bit."""
    case = held_for(device, (3, 4, 5), (240, 540), (16, 17), 9)
    at = lambda t: render.at(case.frames, case.tracks[1:], render.nearest(t, 9), t)
    plain, seen = [], []
    free = evaluate.made_up(case.frames, case.tracks, at, out=lambda t, image: plain.append((t, image)))
    gate = lambda t, row: seen.append((t, row)) or ('carried' if row is not None and row['carried blob'] > 50 else None)
    written = []
    scores = evaluate.made_up(case.frames, case.tracks, at, out=lambda t, image: written.append((t, image)), hold=gate)
    over = [r['t'] for r in free['frames'] if r['carried blob'] > 50]
    assert over and scores['held'] == over and scores['held why'] == ['carried'] * len(over)
    assert [t for t, _ in seen] == [t for t, _ in written] == render.times(9)
    assert [r['t'] for r in scores['held rows']] == over and all(r['why'] == 'carried' for r in scores['held rows'])
    for (t, image), (u, before) in zip(written, plain, strict=True):
        assert t == u and torch.equal(image, to_float(case.frames[render.nearest(t, 9)]) if t in over else before)
    shown = {r['t']: r for r in free['frames']}
    assert [r['t'] for r in scores['frames']] == [t for t in shown if t not in over]
    for row in scores['frames']:
        assert {k: v for k, v in row.items() if k not in RUNNING} == {k: v for k, v in shown[row['t']].items()
                                                                     if k not in RUNNING}
    assert scores['carried blob'] <= 50 < free['carried blob'] and scores['carried lasting'] <= 50


def test_the_running_values_after_a_held_output_read_only_the_outputs_shown(device):
    """A drawing held in frames 3 to 5 is carried in the outputs of three source frames: without a gate frame 5's
    outputs reach the drawing of frame 3 two frames apart (`carried lasting`); with frame 3's outputs held they do not."""
    case = held_for(device, (3, 4, 5), (240, 540), (16, 17), 9)
    at = lambda t: render.at(case.frames, case.tracks[1:], render.nearest(t, 9), t)
    free = evaluate.made_up(case.frames, case.tracks, at)
    three = lambda t, row: 'frame 3' if render.nearest(t, 9) == 3 and t != math.floor(t) else None
    gated = evaluate.made_up(case.frames, case.tracks, at, hold=three)
    late = [r for r in free['frames'] if render.nearest(r['t'], 9) == 5]
    assert late and max(r['carried lasting'] for r in late) > 50 and free['carried lasting'] > 50
    rows = {r['t']: r for r in gated['frames']}
    assert all(rows[r['t']]['carried lasting'] <= 16 for r in late) and gated['carried lasting'] <= 16
    assert [r['t'] for r in gated['held rows']] == [t for t in render.times(9) if three(t, None)]


def glide_back(device, wrong=5, count=12):
    """A pan of 540 x 960 whose outputs of frame `wrong` are that frame moved three times too far: the glide inside it
    is taken back at the next frame."""
    made = synth.make('pan', (540, 960), count, 0, device)

    def at(t):
        n = render.nearest(t, count)
        return render.at(made.frames, made.tracks, n, n + 3 * (t - n) if n == wrong else t)
    return made, at


def test_a_change_taken_back_holds_the_outputs_of_its_two_frames_and_every_change_is_read(device):
    made, at = glide_back(device)
    count, written, asked = len(made.frames), [], []
    free = evaluate.made_up(made.frames, made.tracks, at)
    taken = lambda bad, judged: asked.append((bad, judged)) or ('taken back' if judged >= 10 and bad > 0.1 * judged else None)
    scores = evaluate.made_up(made.frames, made.tracks, at, out=lambda t, image: written.append((t, image)),
                              hold=lambda t, row: None, taken_back=taken)
    # a hold hides no change: every change is read on the outputs as moved, as without a gate
    assert (scores['dragged'], scores['judged']) == (free['dragged'], free['judged']) and free['dragged'] > 0.1
    assert [c[1:] for c in scores['changes']] == [[j, b] for b, j in asked if j]
    flagged = {m for m, judged, bad in scores['changes'] if judged >= 10 and bad > 0.1 * judged}
    assert 5 in flagged and not flagged & {0, 1, 2, 8, 9, 10}
    between = lambda t: t != math.floor(t)
    want = [t for t in render.times(count) if between(t) and {render.nearest(t, count) - 1, render.nearest(t, count)} & flagged]
    assert scores['held'] == want and set(scores['held why']) == {'taken back'}
    assert [t for t, _ in written] == render.times(count)
    for t, image in written:
        if t in want:
            assert torch.equal(image, to_float(made.frames[render.nearest(t, count)]))
    assert not {r['t'] for r in scores['frames']} & set(want)


def test_outputs_held_after_the_fact_for_a_change_leave_the_running_values(device):
    """The change from frame 3 to 4 taken back holds frame 3's outputs once frame 4's first is read, after their
    drawing was counted: frame 5's outputs no longer reach frame 3's drawing two frames apart (`carried lasting`)."""
    case = held_for(device, (3, 4, 5), (240, 540), (16, 17), 9)
    at = lambda t: render.at(case.frames, case.tracks[1:], render.nearest(t, 9), t)
    seen = []
    gated = evaluate.made_up(case.frames, case.tracks, at, hold=lambda t, row: seen.append(t),
                             taken_back=lambda bad, judged: 'taken' if render.nearest(seen[-1], 9) == 3 else None)
    between = lambda t, n: render.nearest(t, 9) == n and t != math.floor(t)
    assert gated['held'] == [t for t in render.times(9) if between(t, 3) or between(t, 4)]
    late = [r for r in gated['frames'] if render.nearest(r['t'], 9) == 5]
    assert late and max(r['carried blob'] for r in late) > 50
    assert all(r['carried lasting'] <= 16 for r in late) and gated['carried lasting'] <= 16


def test_a_change_is_not_judged_on_an_output_before_the_first_knot(device):
    """Wistoria 33963: with the track held at its end knots the output before the first frame is that frame unmoved,
    and the glide that follows it reads as taken back (85 of 94): the first change is not judged on such a triple."""
    case = held_shape(device, (540, 960), (0, 0), speed=30.0, count=8)
    frames, track = case.frames, case.tracks[1]
    at = lambda t: render.at(frames, [track], render.nearest(t, 8), t, ends=True)
    instants = [k * 0.4 - 0.2 for k in range(20)]
    first = [at(t) for t in instants[:3]]
    assert render.nearest(instants[2], 8) == 1 and torch.equal(first[0], to_float(frames[0]))
    bad, judged = evaluate.dragged(*first, evaluate.noise(frames, case.tracks))
    assert judged and bad > 0.1 * judged
    scores = evaluate.made_up(frames, case.tracks, at, instants=instants, hold=lambda t, row: None, ends=True)
    assert scores['changes'] and 0 not in [m for m, _, _ in scores['changes']] and scores['dragged'] < 0.1
    # without the hold at the end knots the first output moves on and the first change is judged as before
    moving = evaluate.made_up(frames, case.tracks, lambda t: render.at(frames, [track], render.nearest(t, 8), t),
                              instants=instants, hold=lambda t, row: None)
    assert 0 in [m for m, _, _ in moving['changes']]


def test_every_output_held_is_its_source_frame_in_a_run_and_at_the_last(device):
    """Two held outputs in a row are both held, and so is the shot's last output (the write delay ends with it)."""
    made = synth.make('pan', (96, 160), 6, 0, device)
    at = lambda t: render.at(made.frames, made.tracks, render.nearest(t, 6), t)
    written = []
    scores = evaluate.made_up(made.frames, made.tracks, at, out=lambda t, image: written.append((t, image)),
                              hold=lambda t, row: 'held' if row is not None and t > 3 else None)
    times = render.times(6)
    want = [t for t in times if t > 3 and t != math.floor(t)]
    assert scores['held'] == want and times[-1] in want and len(want) >= 4
    assert [t for t, _ in written] == times
    for t, image in written:
        if t in want:
            assert torch.equal(image, to_float(made.frames[render.nearest(t, 6)]))
