import hashlib
import itertools
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import Future
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cadence import cli, episode, evaluate, io, pinned, render, synth
from cadence import geometry as g
from cadence import layers as layers_
from cadence import tracks as tracks_
from cadence.model import Track
from test_cli import recorder
from test_evaluate import layered, pan, still
from test_tracks_estimate import texture

SIZE = (270, 480)
FPS = Fraction(24000, 1001)
START = 0.5
LEAD = 12
JOINS = (30, 44, 61)
FLASH = (18, 19, 20)
WHITE = 60
FADE = 6
FAST = 40


def shots(device):
    """Four shots joined by hard cuts: a pan with a flash through white, a held frame, a fast pan ending on a white
    frame (the cut after it is only seen across that frame), and a pan that fades to black."""
    a = synth.make('pan', SIZE, JOINS[0], 0, device).frames.float() / 65535
    for n, mix in zip(FLASH, (0.6, 1.0, 0.6)):
        a[n] = a[n] * (1 - mix) + mix
    b = (synth.make('pan', SIZE, 1, 1, device).frames.float() / 65535).expand(JOINS[1] - JOINS[0], -1, -1, -1)
    wide = synth.make('tilt', (SIZE[0], SIZE[1] + FAST * 16), 1, 2, device).frames[0].float() / 65535
    c = torch.stack([wide[:, :, FAST * k:FAST * k + SIZE[1]] for k in range(WHITE - JOINS[1])] + [torch.ones_like(a[0])])
    d = synth.make('follow_world', SIZE, 81 - JOINS[2], 3, device).frames.float() / 65535
    d[-FADE:] *= torch.linspace(1, 0, FADE + 1, device=device)[1:, None, None, None]
    return torch.cat([a, b, c, d])


def write_video(frames, path, fps=FPS):
    h, w = frames.shape[-2:]
    chapters = path.with_suffix('.txt')
    chapters.write_text(';FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=2000\ntitle=one\n')
    video = subprocess.Popen(
        ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', f'{w}x{h}', '-r', str(fps),
         '-i', '-', '-f', 'lavfi', '-i', 'aevalsrc=sin(2*PI*(100*t+500*t*t)):s=48000:d=6', '-i', str(chapters),
         '-map', '0:v', '-map', '1:a', '-map_chapters', '2',
         '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p10le', '-c:v', 'libx265', '-preset', 'ultrafast',
         '-x265-params', 'log-level=error:keyint=24', '-colorspace', 'bt709', '-color_primaries', 'bt709',
         '-color_trc', 'bt709', '-c:a', 'libopus', str(path)], stdin=subprocess.PIPE)
    video.stdin.write(io.to_u16(frames).permute(0, 2, 3, 1).contiguous().cpu().numpy().astype('<u2').tobytes())
    video.stdin.close()
    assert video.wait() == 0
    return path


def sound(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:a:0', '-ac', '1', '-ar', '48000', '-f',
                          'f32le', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def ahead(path, video, at):
    """Milliseconds by which the sound of `path` runs ahead of the sound of `video` from `at` seconds (a chirp, so
    the correlation has one peak)."""
    out, whole = sound(path)[:96000], sound(video)
    start, slack = round(at * 48000), 4800
    c = np.correlate(whole[start - slack:start + slack + len(out)], out, 'valid')
    return (int(np.argmax(c)) - slack) / 48


def ffprobe(path, stream, entries):
    out = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', stream, '-show_entries',
                          f'stream={entries}', '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)['streams'][0]


@pytest.fixture(scope='module')
def video(tmp_path_factory, device):
    return write_video(shots(device), tmp_path_factory.mktemp('video') / 'clip.mkv')


@pytest.fixture(scope='module')
def source(video):
    return episode.probe(video, START, 10.0)


@pytest.fixture(scope='module')
def decoded(source, device):
    return torch.stack(list(episode.decode(source, device)))


def scan(frames):
    found = episode.Scan([], [], [], [], {})
    for _ in episode.cuts(frames, found):
        pass
    return found


@pytest.fixture(scope='module')
def scanned(source, device):
    return scan(episode.decode(source, device))


@pytest.fixture(scope='module')
def done(video, tmp_path_factory):
    seen = []
    candidates = tracks_.candidates
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(io, 'ROOT', tmp_path_factory.mktemp('root'))
        patch.setattr(tracks_, 'candidates', lambda frames: seen.append(len(frames)) or candidates(frames))
        summary, folder = episode.convert(video, START, 10.0, side=True)
    return summary, folder, seen


def test_decode_starts_at_the_first_frame_after_start(video, source, decoded, device):
    whole = list(episode.decode(episode.probe(video, 0.0, 10.0), device))
    assert torch.equal(torch.stack(list(episode.decode(source, None))).to(device), decoded)
    assert source.first == LEAD == math.ceil(START * FPS) and len(whole) == 81
    assert len(decoded) == 81 - LEAD
    assert all(torch.equal(decoded[n], whole[LEAD + n]) for n in range(len(decoded)))
    for first in (30, 44):
        part = list(episode.decode(source._replace(first=first, count=6), device))
        assert len(part) == 6 and all(torch.equal(f, whole[first + j]) for j, f in enumerate(part))


def test_a_file_whose_clock_starts_late_is_read_from_its_own_start(video, source, decoded, device, tmp_path):
    late = tmp_path / 'late.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-map', '0', '-c', 'copy', '-output_ts_offset', '1',
                    str(late)], check=True)
    shifted = episode.probe(late, START, 10.0)
    assert shifted[1:3] == source[1:3]
    assert all(torch.equal(a, b) for a, b in zip(episode.decode(shifted, device), decoded, strict=True))
    picture = tmp_path / 'picture.mp4'
    io.encode(decoded[:24], picture)
    episode._mux([picture], shifted._replace(count=24), tmp_path / 'both.mp4')
    assert abs(ahead(tmp_path / 'both.mp4', video, LEAD / FPS)) < 1


PATCH, INNER = 16, slice(4, 12)
TAGS = ['-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']
PRIMARIES = [tuple(v * c for c in rgb) for v in (1.0, 0.75, 0.5)
             for rgb in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0))]
MIXES = [(0.8, 0.1, 0.1), (0.1, 0.7, 0.2), (0.1, 0.2, 0.9), (0.9, 0.8, 0.1), (0.2, 0.6, 0.7), (0.25, 0.5, 0.75),
         (0.9, 0.5, 0.3), (0.3, 0.2, 0.1), (0.05, 0.05, 0.1), (0.95, 0.9, 0.85), (0.6, 0.3, 0.8), (0.4, 0.8, 0.6),
         (0.7, 0.7, 0.2), (0.15, 0.35, 0.25), (0.5, 0.1, 0.4), (0.85, 0.65, 0.55), (0.02, 0.4, 0.98), (0.98, 0.02, 0.4)]


def planes_video(path, planes, size, bits):
    """Two equal frames of 4:2:0 Y'CbCr planes (Y, Cb, Cr flattened, in codes of `bits`), limited range BT.709,
    stored losslessly (x264 at 8 bits, x265 at 10). The input is tagged as the file is, so ffmpeg converts nothing."""
    fmt = 'yuv420p10le' if bits == 10 else 'yuv420p'
    codec = ['libx265', '-x265-params', 'lossless=1:log-level=error'] if bits == 10 else ['libx264', '-qp', '0']
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', fmt, '-s', f'{size[1]}x{size[0]}',
                    '-r', '24000/1001', *TAGS, '-i', '-', '-c:v', *codec, str(path)],
                   input=planes.astype('<u2' if bits == 10 else np.uint8).tobytes() * 2, check=True)
    return episode.probe(path, 0.0, 1.0)


@pytest.fixture(scope='module')
def patches(tmp_path_factory):
    """256 flat patches of 16 x 16 (Y', Cb, Cr): every grey from 16 to 235, then primaries and mixed colours; with
    the 8 bit and the 10 bit video of them."""
    def code(r, g, b):
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return round(16 + 219 * y), round(128 + 224 * (b - y) / 1.8556), round(128 + 224 * (r - y) / 1.5748)
    values = np.array([(y, 128, 128) for y in range(16, 236)] + [code(*c) for c in PRIMARIES + MIXES])
    grid = values.reshape(16, 16, 3)
    planes = np.concatenate([grid[..., 0].repeat(PATCH, 0).repeat(PATCH, 1).ravel()] +
                            [grid[..., k].repeat(PATCH // 2, 0).repeat(PATCH // 2, 1).ravel() for k in (1, 2)])
    folder = tmp_path_factory.mktemp('patches')
    return values, {bits: planes_video(folder / f'{bits}.mkv', planes * (1 << bits - 8), (256, 256), bits)
                    for bits in (8, 10)}


def middles(frame):
    """Per patch, its middle 8 x 8 pixels (256, C, 64), where chroma interpolation reads that patch's own samples."""
    c = frame.shape[0]
    return frame.double().view(c, 16, -1, 16, frame.shape[-1] // 16)[:, :, INNER, :, INNER].permute(1, 3, 0, 2, 4).reshape(256, c, -1)


def test_an_8_bit_source_decodes_as_exactly_as_a_10_bit_one(patches):
    values, sources = patches
    y, pb, pr = (values[:, 0] - 16) / 219, (values[:, 1] - 128) / 224, (values[:, 2] - 128) / 224
    r, b = y + 1.5748 * pr, y + 1.8556 * pb
    exact = torch.from_numpy(np.stack([r, (y - 0.2126 * r - 0.0722 * b) / 0.7152, b], -1) * 65280).clamp(0, 65535)
    frames = {bits: next(episode.decode(source, 'cpu')) for bits, source in sources.items()}
    for bits, frame in frames.items():
        seen = middles(frame)
        assert (seen - exact[..., None]).abs().max() < 0.02 * 256, bits
        assert set(seen[235 - 16].flatten().tolist()) == {io.WHITE} and set(seen[0].flatten().tolist()) == {0}, bits
    assert (middles(frames[8]) - middles(frames[10])).abs().max() < 0.02 * 256


@pytest.mark.parametrize('bits', [8, 10])
def test_the_colour_filter_keeps_horizontal_patch_edges_on_their_own_chroma(patches, bits):
    _, sources = patches
    frame = next(episode.decode(sources[bits], 'cpu')).reshape(3, 256, 16, PATCH)
    assert torch.equal(frame, frame[..., PATCH // 2:PATCH // 2 + 1].expand_as(frame))


def test_the_writer_gives_a_source_frame_its_own_planes_back(patches):
    values, sources = patches
    out = io.yuv420(next(episode.decode(sources[8], 'cpu'))).long()
    y, chroma = middles(out[:256 * 256].view(1, 256, 256)), out[256 * 256:].view(2, 128, 128)
    assert all(set(y[k].flatten().tolist()) == {16 + k} for k in range(220))
    cbcr = chroma.view(2, 16, 8, 16, 8)[:, :, 2:6, :, 2:6].permute(1, 3, 0, 2, 4).reshape(256, 2, -1)
    assert (cbcr[220:] - torch.from_numpy(values[220:, 1:])[..., None]).abs().max() <= 1


def test_an_8_bit_card_read_downloads_nv12_and_matches_software_even_after_a_seek(tmp_path, monkeypatch, capfd):
    path = tmp_path / 'eight.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=320x192:r=24000/1001',
                    '-frames:v', '32', '-c:v', 'libx264', '-g', '18', '-crf', '12', '-pix_fmt', 'yuv420p',
                    *TAGS, str(path)], check=True)
    source = episode.probe(path, 0.2, 0.75)
    popen, filters = subprocess.Popen, []

    def start(args, **kwargs):
        if '-hwaccel' in args:
            filters.append(args[args.index('-vf') + 1])
        return popen(args, **kwargs)

    monkeypatch.setattr(episode.subprocess, 'Popen', start)
    capfd.readouterr()
    available = torch.cuda.is_available()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    card = torch.stack(list(episode.decode(source)))
    assert filters == ['hwdownload,format=nv12,' + episode.COLOUR]
    errors = capfd.readouterr().err
    assert not available or 'software' not in errors
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    filters.clear()
    software = torch.stack(list(episode.decode(source)))
    assert not filters and not capfd.readouterr().err
    assert source.first == 5 and len(card) == source.count == 18
    assert torch.equal(card, software)


def test_a_10_bit_source_decodes_to_the_bits_it_did_before_8_bit_sources_were_made_exact(tmp_path, monkeypatch, capfd):
    i, j = np.mgrid[:192, :256]
    ci, cj = np.mgrid[:96, :128]
    planes = np.concatenate([(64 + (i * 37 + j * 11) % 877).ravel(), (64 + (ci * 13 + cj * 29) % 897).ravel(),
                             (64 + (ci * 31 + cj * 7) % 897).ravel()])
    source = planes_video(tmp_path / 'ten.mkv', planes, (192, 256), 10)
    capfd.readouterr()
    card = hashlib.sha256(torch.stack(list(episode.decode(source, 'cpu'))).numpy().tobytes()).hexdigest()
    assert 'software' not in capfd.readouterr().err
    monkeypatch.setattr(episode, 'CARD', [])
    software = hashlib.sha256(torch.stack(list(episode.decode(source, 'cpu'))).numpy().tobytes()).hexdigest()
    assert not capfd.readouterr().err
    assert card == software == 'bfc601259644b80955ed9805081054809523d21c615111f8ad43cc61a490865e'

def test_the_sheet_of_shots_shows_a_sources_white_as_white(tmp_path):
    frame = torch.zeros(3, 54, 96, dtype=torch.uint16)
    frame[:, :, :48] = io.WHITE
    episode._sheet([frame], [''], tmp_path / 'shots.jpg')
    sheet = cv2.imread(str(tmp_path / 'shots.jpg'))
    assert (sheet[24:112, 8:104] == 255).all() and (sheet[24:112, 136:232] == 0).all()


def test_the_cuts_are_found_and_nothing_else(scanned):
    assert len(scanned.pairs) + 1 == 81 - LEAD
    assert scanned.cuts == [0] + [j - LEAD for j in JOINS]
    bridged = scanned.pairs[JOINS[2] - LEAD - 1]
    assert bridged.back == 2 and bridged.cut
    for n in FLASH:
        assert not scanned.pairs[n - LEAD - 1].cut and not scanned.pairs[n - LEAD].cut


def cells(seed, width, height=SIZE[0], lo=0.25, span=0.5):
    """Cells of 4 px in random greys from `lo` to `lo + span`, `height` rows (the frame's) and `width` columns."""
    t = torch.rand(-(-height // 4), -(-width // 4), generator=torch.Generator().manual_seed(seed)) * span + lo
    return t.repeat_interleave(4, 0).repeat_interleave(4, 1)[:height, :width]


def laid(*parts, ground=0.5):
    """A frame of the scan's small size in one grey, with `parts` (first column, cells) laid on it."""
    image = torch.full(SIZE, float(ground))
    for x, part in parts:
        image[:, x:x + part.shape[1]] = part
    return io.to_u16(image.expand(3, -1, -1))


def spark():
    """White, with a square of cells 64 px wide: too little texture to judge by."""
    frame = laid(ground=1)
    frame[:, 100:164, 360:424] = io.to_u16(cells(4, 64)[:64])
    return frame


left, right, band = lambda: laid((0, cells(1, 144))), lambda: laid((336, cells(2, 144))), lambda x: (x, cells(3, 64))
signed = lambda x, seed: laid((0, cells(5, 48)), (x, cells(seed, 192)))
entering = lambda: [laid(band(256 - 64 * k)) for k in range(3)] + [laid(band(64), (192, cells(8, 288)))] * 3
CASES = {
    'two rich shots with their textures apart (left 30%, right 30%)': (lambda: [left()] * 6 + [right()] * 6, [0, 6]),
    'the same behind two black frames': (lambda: [left()] * 4 + [laid(ground=0)] * 2 + [right()] * 4, [0, 6]),
    'a flash to white with a spark on it, and back': (lambda: [left()] * 4 + [spark()] * 2 + [left()] * 4, [0]),
    'a sparse band panning 256 px a frame at 1080 lines': (lambda: [laid(band(64 * k)) for k in range(6)], [0]),
    'the band panning, then a figure entering the flat rest': (entering, [0]),
    'the same backwards: the figure gone and the band panning on': (lambda: entering()[::-1], [0]),
    'a figure entering a flat frame beside a small one': (
        lambda: [laid((0, cells(1, 64)))] * 4 + [laid((0, cells(1, 64)), (160, cells(9, 320)))] * 4, [0]),
    'a dissolve between the two shots': (lambda: [left()] * 3 + [io.to_u16(io.to_float(left()) * (1 - k / 7) + io.to_float(
        right()) * k / 7) for k in range(1, 7)] + [right()] * 3, [0]),
    'a figure redrawn far away beside a sign that holds': (lambda: [signed(64, 6)] * 3 + [signed(272, 7)] * 3, [0]),
    'the figure redrawn beside the sign behind two black frames': (
        lambda: [signed(64, 6)] * 3 + [laid(ground=0)] * 2 + [signed(272, 7)] * 3, [0]),
    'the price: a drawing redrawn far away on flat paint is a cut at every redraw': (
        lambda: [laid((x, cells(10 + k, 64))) for k, x in enumerate((0, 200, 400, 100))], [0, 1, 2, 3]),
}


def recut(path):
    """The cuts that follow from a `scan.npz` alone, with numpy."""
    with np.load(path) as z:
        p = dict(zip(z['columns'], z['pairs'].T))
        alone = np.minimum(p['alone first'], p['alone second'])
        cut = np.where(np.isnan(alone), (p['tells'] >= z['TELLS']) & (p['unexplained'] >= z['CUT']), alone >= z['CUT'])
        goes = (p['x'] >= z['GOES']) & (p['before'] >= z['BEFORE']) & (p['layout'] >= z['LAID'])
        rolled = (p['lost'] >= z['CUT']) & (p['calm'] >= z['CALM']) & (p['kept'] < z['STAYS']) & np.isnan(p['x'])
    return [0, *(np.flatnonzero((cut & ~goes) | rolled) + 1)]


def kept(found, count):
    """The frames whose lumas the scan keeps: round every cut the detector called, mended or not, the two frames before
    and the two from it, and the frame it was judged against with the three before that; and the frame its scene was
    judged against, where the overlay rule read the scene's layout."""
    return sorted({k for n, p in enumerate(found.pairs, 1) if p.cut or p.x is not None
                   for k in (*range(n - p.back - 3, n - p.back + 1), n - 2, n - 1, n, n + 1,
                             *([n - p.since] if p.kept is not None else [])) if 0 <= k < count})


@pytest.mark.parametrize('case', CASES)
def test_two_rich_frames_that_cannot_tell_are_a_cut_when_neither_finds_its_own_texture_in_the_other(case, device, tmp_path):
    """A block tells only where both frames are textured, so two rich pictures whose textures lie apart cannot tell:
    each is then judged on its own textured blocks, next to the other or across frames too flat to tell. A frame that
    finds itself in the other (a pan, something entering), one too flat to be rich and a pair that can tell, next to
    the other or across flat frames, are no cut. The scan keeps the lumas of the two frames before and after each cut
    and of the frame it was judged against, and its record alone gives the cuts again."""
    builds, want = CASES[case]
    frames = [frame.to(device) for frame in builds()]
    found = scan(frames)
    assert found.cuts == want and all(min(found.pairs[n - 1].alone) >= episode.CUT for n in want[1:])
    episode._record(found, tmp_path / 'scan.npz')
    assert recut(tmp_path / 'scan.npz') == want
    assert sorted(found.around) == kept(found, len(frames)) and all(
        torch.equal(found.around[k], episode._luma(episode._small(frames[k])).half().cpu()) for k in found.around)


def test_a_frame_judged_alone_is_sought_where_the_other_frame_shows_it(device):
    """A band panning 256 px a frame shares no textured block with itself a frame on; each frame's own blocks are found
    in the other moved by the pan, so under a fifth are unexplained on either side (the other frame's blocks at this
    one's places are flat: 0.69 or more unexplained, which the bound on a cut alone lets pass)."""
    pairs = scan([laid(band(64 * k)).to(device) for k in range(3)]).pairs
    assert all(p.tells < episode.TELLS and max(p.alone) < 0.2 for p in pairs)


def test_a_pairs_lead_motion_is_its_highest_peak_with_the_share_of_the_telling_blocks_it_explains(device):
    """Cells over the frame, then its left two thirds moved 16 px to the right and the rest held: the lead is that move
    (8 px at half the scan's size). The leftmost of it is too faint to tell, so the lead explains half the blocks that
    can tell (0.8 if the faint ones counted), the identity the held third. With no peak in reach (a figure redrawn
    far away beside a sign that holds) there is no lead and nothing led, though the identity explains the sign."""
    whole = cells(11, SIZE[1] + 16)
    whole[:, :112] = 0.5 + (whole[:, :112] - 0.5) / 100
    pair = scan([laid((0, whole[:, 16:])).to(device), laid((0, whole[:, :320]), (320, whole[:, 336:])).to(device)]).pairs[0]
    assert pair.lead == (0, 8) and 0.45 < pair.led < 0.62 and pair.unexplained < 0.08 and pair.alone is None
    apart = scan([signed(64, 6).to(device), signed(272, 7).to(device)]).pairs[0]
    assert apart.lead is None and apart.led == 0 and apart.tells >= episode.TELLS and apart.unexplained < 0.2


def noisy(frame, seed):
    """`frame` with -1, 0 or +1 code of 8 bits added to each value."""
    codes = torch.randint(-1, 2, frame.shape, generator=torch.Generator().manual_seed(seed))
    return (frame.int() + 257 * codes.to(frame.device)).clamp(0, 65535).to(torch.uint16)


def strips(shifts, seed=1):
    """Cells over the frame, and the frame again cut in columns at the `shifts`' first columns, each piece moved by its
    shift (rows, columns, in the scan's pixels)."""
    whole = cells(seed, SIZE[1] + 64, SIZE[0] + 64)
    at = lambda dy, dx, x0, x1: whole[32 - dy:32 - dy + SIZE[0], 32 - dx + x0:32 - dx + x1]
    ends = [x for _, _, x in shifts[1:]] + [SIZE[1]]
    return [io.to_u16(f.expand(3, -1, -1)) for f in (at(0, 0, 0, SIZE[1]), torch.cat(
        [at(dy, dx, x, end) for (dy, dx, x), end in zip(shifts, ends)], 1))]


def test_a_flat_topped_peak_is_offered_whole_so_a_code_of_noise_does_not_move_what_it_explains(device):
    """The left half of the frame moves (6, 10) px, the middle (10, 8) and the right (12, 6): the correlation's peaks at
    (3, 5) and (5, 4) of the luma are 2 apart and of one height, so a code of noise picks the higher, and its 3 x 3
    round explains its strips alone (0.525 or 0.556 unexplained). The whole top is offered: the same share under
    every noise, and a small one."""
    pair = strips([(6, 10, 0), (10, 8, 229), (12, 6, 320)])
    ys = [[episode._luma(episode._small(noisy(f.to(device), 2 * seed + k))) for k, f in enumerate(pair)] for seed in range(8)]
    judged = [episode._judge(*y)[0] for y in ys]
    assert {p.lead for p in judged} == {(3, 5), (5, 4)}
    peaks, offered = episode._offer(*ys[0])
    assert len(offered) > 9 * len(peaks) + 1 and offered[:9] == episode._round(peaks[0])
    assert max(p.unexplained for p in judged) - min(p.unexplained for p in judged) < 0.005
    assert max(p.unexplained for p in judged) < 0.15


def test_the_shifts_offered_for_a_sharp_peak_are_its_round_as_before(device):
    """A pan of (8, 12) px over the whole frame, and the lead pair's two thirds moved beside a third held: each peak's
    top is the peak alone, so what is offered is the rounds of the peaks and the identity, as before tops were."""
    whole = cells(11, SIZE[1] + 16)
    for pair in (strips([(8, 12, 0)]), [laid((0, whole[:, 16:])), laid((0, whole[:, :320]), (320, whole[:, 336:]))]):
        ya, yb = (episode._luma(episode._small(f.to(device))) for f in pair)
        peaks, offered = episode._offer(ya, yb)
        assert episode._peaks(ya, yb)[1] == peaks
        assert offered == list(dict.fromkeys([s for p in peaks for s in episode._round(p)] + [(0, 0)]))


def test_a_true_cut_stays_a_cut_with_the_tops_offered(device):
    """Two unrelated pictures of cells, and the same with the second's cells grown to 8 px: the tops of their noise
    peaks explain next to nothing."""
    for second in (cells(2, SIZE[1]), cells(2, SIZE[1] // 2, SIZE[0] // 2).repeat_interleave(2, 0).repeat_interleave(2, 1)):
        ya, yb = (episode._luma(episode._small(io.to_u16(f.expand(3, -1, -1)).to(device))) for f in (cells(1, SIZE[1]), second))
        pair = episode._judge(ya, yb)[0]
        assert pair.cut and pair.unexplained > 0.95, pair


def view(big, scale=1.0, dx=0.0):
    """The middle of `big` at the scan's small size, enlarged `scale` times about its centre and moved `dx` px."""
    (h, w), (sh, sw) = big.shape, SIZE
    rows, cols = torch.meshgrid(torch.arange(sh) - (sh - 1) / 2, torch.arange(sw) - (sw - 1) / 2, indexing='ij')
    grid = torch.stack([(cols / scale + dx) / ((w - 1) / 2), rows / scale / ((h - 1) / 2)], -1)[None]
    return F.grid_sample(big[None, None], grid, align_corners=True)[0, 0]


def over(image, *parts):
    """`image` with `parts` (rows, columns, cells) laid on it."""
    image = image.clone()
    for rows, cols, part in parts:
        image[rows, cols] = part
    return image


def lines(seed, shift):
    """Lines 2 px thick about every 8 px, drifting `shift` px down: a texture that matches itself along its lines."""
    rows = torch.arange(-20, SIZE[0] + 20, 8) + torch.randint(0, 4, (39,), generator=torch.Generator().manual_seed(seed))
    image = torch.full(SIZE, 0.2)
    for r in (rows + shift).tolist():
        if 0 <= r < SIZE[0] - 1:
            image[r:r + 2] = 0.8
    return image


def stars(seed, dx):
    """400 stars of 2 px on the night, moved `dx` px to the right."""
    g, image = torch.Generator().manual_seed(seed), torch.full(SIZE, 0.1)
    ys, xs = torch.randint(2, SIZE[0] - 2, (400,), generator=g), torch.randint(2, SIZE[1] - 2, (400,), generator=g)
    for a, b in itertools.product((0, 1), (0, 1)):
        image[ys + a, xs + b] = 0.9
    return torch.roll(image, dx, 1)


def credits(frames, width=144, speed=2):
    """White lines of text with a dark edge rolled up `speed` px a frame (8 at 1080 lines) over the middle `width`
    columns of `frames`."""
    alpha, paint, r = np.zeros((4800, 4 * width), np.uint8), np.zeros((4800, 4 * width), np.uint8), np.random.default_rng(7)
    for y in range(60, 4780, 140):
        line = ' '.join(r.choice(['DIRECTOR', 'Studio', 'Hikari', 'Tanaka', 'Sound', 'Music', 'Art', 'Editing'], 2))
        for image, thick in ((alpha, 14), (paint, 4)):
            cv2.putText(image, line, (8, y), cv2.FONT_HERSHEY_DUPLEX, 2.4, 255, thick, cv2.LINE_AA)
    alpha, paint = (torch.from_numpy(cv2.resize(v, (width, 1200), interpolation=cv2.INTER_AREA) / 255).float()
                    for v in (alpha, paint))
    left, out = (SIZE[1] - width) // 2, []
    for k, frame in enumerate(frames):
        a, p, frame = alpha[600 + speed * k:][:SIZE[0]], paint[600 + speed * k:][:SIZE[0]], frame.clone()
        frame[..., left:left + width] = frame[..., left:left + width] * (1 - a) + (0.08 + 0.87 * p) * a
        out.append(frame)
    return out


big = lambda: cells(1, 1440, 810)
alike = lambda: [cells(1, 672)[:, 4 * k:4 * k + 480] for k in range(6)] + [cells(2, 672)[:, 4 * k:4 * k + 480] for k in range(6, 12)]
green = lambda seed, flip: torch.stack([torch.full(SIZE, 0.4), torch.cat([cells(seed, 240, lo=0.15, span=0.1), cells(
    seed + 1, 240, lo=0.65, span=0.1)][::1 - 2 * flip], 1), torch.full(SIZE, 0.4)])
MOTION = {
    'a painting pushed in 5% a frame: one shot, its first pair too (the flat top of the push offered whole)': (
        lambda: [view(big(), 1.05 ** k) for k in range(12)], [0], [4, 6]),
    'the painting pushed in 7% a frame': (lambda: [view(big(), 1.07 ** k) for k in range(12)], [0, 1], list(range(2, 12))),
    'the painting pulled back 7% a frame': (lambda: [view(big(), 1.6 / 1.07 ** k) for k in range(12)], [0, 1], [2, *range(5, 12)]),
    'the push-in through four black frames: judged across them, then asked of black pairs before': (
        lambda: [view(big(), 1.07 ** k) for k in range(6)] + [torch.zeros(SIZE)] * 4 + [view(big(), 1.07 ** k) for k in range(6, 10)],
        [0, 1, 11], [2, 3, 4, 5, 10, 12, 13]),
    'the push-in under cells over its middle half redrawn on twos: where the one motion is the push': (
        lambda: [over(view(big(), 1.05 ** k), (slice(None), slice(120, 360), cells(500 + k // 2, 240))) for k in range(12)],
        [0, 2, 6], [4, 8, 10]),
    'a pan of 8 px a frame under cells over its left 70% redrawn on twos': (
        lambda: [over(view(big(), 1, 8 * k), (slice(None), slice(0, 336), cells(300 + k // 2, 336))) for k in range(12)], [0], [2, 6]),
    'a push-in on threes under a small figure redrawn on ones: asked of the pairs before the hold': (
        lambda: [over(view(big(), 1.05 ** (k // 3)), (slice(100, 164), slice(200, 264), cells(400 + k, 64)[:64]))
                 for k in range(14)], [0], [6, 9, 12]),
    'two paintings panning alike, a band of a tenth panning on across the cut': (
        lambda: [over(f, (slice(None), slice(200, 248), cells(3, 672)[:, 4 * k + 200:4 * k + 248])) for k, f in enumerate(alike())],
        [0, 6], []),
    'two paintings panning alike under a title held over a quarter': (
        lambda: [over(f, (slice(None), slice(180, 300), cells(9, 120))) for f in alike()], [0, 6], []),
    'a cut-in to the same painting enlarged 1.19 times': (lambda: [view(big(), 1, 4 * k) for k in range(6)] + [view(big(), 1.19, 20)] * 6,
                                                          [0, 6], []),
    'two backgrounds of lines drifting alike under a band panning on': (
        lambda: [over(lines(5 + k // 6, 2 * k), (slice(None), slice(200, 248), cells(3, 672)[:, 4 * k + 100:4 * k + 148]))
                 for k in range(12)], [0, 6], []),
    'two star fields, the first panning': (lambda: [stars(7 + k // 6, 6 * k) for k in range(12)], [0, 6], []),
    'credits rolled over a cut between two paintings of another layout in green': (
        lambda: credits([green(20, False)] * 6 + [green(30, True)] * 6), [0, 6], []),
    'two shots panning alike, their textures apart, a narrow band panning on across the cut: judged alone, not asked': (
        lambda: [over(torch.full(SIZE, 0.5), (slice(None), slice(336 * (k >= 6), 336 * (k >= 6) + 144),
                                              cells(1 + (k >= 6), 672)[:, 4 * k:4 * k + 144]),
                      (slice(None), slice(192, 224), cells(3, 672)[:, 4 * k + 192:4 * k + 224])) for k in range(12)],
        [0, 6], []),
}


@pytest.mark.parametrize('case', MOTION)
def test_a_cut_is_no_cut_where_the_cameras_motion_goes_on_across_it(case, device, tmp_path):
    """A push-in, a pull-back, a pan under a redrawn figure: the detector cuts them, and the one motion that explains
    a part of the pair moved the picture before it too, the nearest pair with enough moving blocks within three, across
    black frames too. Two shots that move alike under a narrow band that moves on, a held title, a cut-in, lines that
    match themselves along their length, a chance motion that moved nothing before, and text that rolls over a cut
    whose picture changes its layout in one channel stay cuts. So does a cut judged alone: its few blocks that can
    tell are all its moving blocks, a band that pans on says nothing of the rest. The record alone gives the cuts
    again, and keeps the lumas the rule read."""
    builds, want, mended = MOTION[case]
    frames = [io.to_u16(f.expand(3, -1, -1)).to(device) for f in builds()]
    found = scan(frames)
    assert found.cuts == want and [n for n, p in enumerate(found.pairs, 1) if p.x is not None and not p.cut] == mended
    episode._record(found, tmp_path / 'scan.npz')
    assert recut(tmp_path / 'scan.npz') == want and sorted(found.around) == kept(found, len(frames))


def test_the_one_motion_is_chosen_over_the_moving_blocks_whose_texture_is_two_dimensional(device):
    """Streaks matched across themselves match under any shift along them, so counted with the rest they choose their
    slide over the painting pushed in beside them; the one motion is the push-in, which moved the pair before, not
    the slide, which did not."""
    painting = big()

    def luma(k, shift):
        return episode._luma(episode._small(io.to_u16(over(lines(5, shift), (slice(None), slice(0, 200), view(
            painting, 1.05 ** k)[:, :200])).expand(3, -1, -1)).to(device)))

    y0, y1, y2 = luma(0, 0), luma(1, 0), luma(2, 6)
    x, motion = episode._motion(y1, y2)
    assert x >= episode.GOES and motion == (0.05, 0, 0) and episode._share(y0, y1, motion) >= episode.BEFORE
    assert episode._share(y0, y1, (0.0, 3, 0)) < episode.BEFORE


montage = lambda seed, lo, rows=slice(None), dx=0: over(torch.full(SIZE, 0.06), (rows, slice(300, 480), cells(
    seed, 200, lo=lo, span=0.3)[:, dx:dx + 180][rows]))
backdrop = lambda k: view(big(), 1, 2 * k)
figure = lambda image, seed, lo=0.55, rows=slice(30, 260), cols=slice(120, 330): over(image, (rows, cols, cells(
    seed, cols.stop - cols.start, rows.stop - rows.start, lo=lo, span=0.15)))


def snow(image, k):
    """500 flakes of 3 px falling 3 px a frame over `image`."""
    g, image = torch.Generator().manual_seed(5), image.clone()
    ys, xs = torch.randint(0, SIZE[0], (500,), generator=g), torch.randint(0, SIZE[1] - 3, (500,), generator=g)
    for a, b in itertools.product(range(3), range(3)):
        image[(ys + 3 * k + a) % SIZE[0], xs + b] = 0.95
    return image


ROLLS = {
    'credits rolled 8 px a frame over a montage that cuts at 20': (
        lambda: credits([montage(21, 0.15)] * 20 + [montage(22, 0.55)] * 8, 200, 2), [0, 20]),
    'credits rolled 16 px a frame over the same': (
        lambda: credits([montage(21, 0.15)] * 20 + [montage(22, 0.55)] * 8, 200, 4), [0, 20]),
    'the montage black 14 frames, then a picture elsewhere: judged alone against the one before the black': (
        lambda: credits([montage(21, 0.15, slice(0, 130))] * 20 + [montage(0, 0.06, slice(0, 0))] * 14
                        + [montage(22, 0.55, slice(140, 270))] * 6, 200, 2), [0, 34]),
    'a montage panned 4 px a frame under the roll, then held: the pan forgotten, a cut at 44': (
        lambda: credits([over(torch.full(SIZE, 0.06), (slice(None), slice(300, 480), cells(21, 300, lo=0.15, span=0.3)[
            :, 4 * min(k, 23):4 * min(k, 23) + 180])) for k in range(44)] + [montage(22, 0.55)] * 8, 200, 2), [0, 44]),
    'credits rolled over one picture': (lambda: credits([montage(21, 0.15)] * 30, 200, 2), [0]),
    'credits rolled over a picture whose light halves in one frame': (
        lambda: credits([montage(22, 0.55)] * 20 + [montage(22, 0.55) * 0.5] * 8, 200, 2), [0]),
    'credits rolled over a slow pan': (lambda: credits([montage(21, 0.15, dx=k // 2) for k in range(30)], 200, 2), [0]),
    'a backdrop gliding under a figure redrawn on twos, darker and lighter': (
        lambda: [figure(backdrop(k), 40 + k // 2, 0.2 + 0.4 * (k // 2 % 2)) for k in range(30)], [0]),
    'the same on threes': (lambda: [figure(backdrop(k), 40 + k // 3, 0.2 + 0.4 * (k // 3 % 2)) for k in range(30)], [0]),
    'a backdrop gliding under a figure held 20 frames, then redrawn in its colours': (
        lambda: [figure(backdrop(k), 60 + k // 20) for k in range(30)], [0]),
    'a figure walking across a still picture, redrawn on twos': (
        lambda: [figure(view(big(), 1.3), 80 + k // 2, rows=slice(100, 230), cols=slice(20 + 6 * k, 120 + 6 * k))
                 for k in range(30)], [0]),
    'snow falling over a still picture': (lambda: [snow(view(big(), 1.3), k) for k in range(30)], [0]),
}


@pytest.mark.parametrize('case', ROLLS)
def test_a_picture_that_changes_under_a_steady_overlay_is_a_cut_and_a_drawing_redrawn_under_one_is_not(case, device, tmp_path):
    """Credits rolled over a montage explain their blocks by their motion, so a montage that cuts under them is no cut
    to the detector; judged on the blocks the steady overlay leaves (the scene), it is, at 8 and 16 px a frame, and
    a picture after black frames is judged against the one before them. The same roll over one picture, a pan or a
    picture whose light halves (its colours go, its blocks are explained), a backdrop gliding under a figure redrawn (the scene never held: on twos, on threes) or redrawn after a long hold in
    its colours (the scene's layout stays), a figure walking or snow falling over a still picture, are no cut. The
    record alone gives the cuts again, and keeps the lumas the rule read."""
    builds, want = ROLLS[case]
    frames = [io.to_u16(f.expand(3, -1, -1)).to(device) for f in builds()]
    found = scan(frames)
    assert found.cuts == want and all(found.pairs[n - 1].kept is not None and not found.pairs[n - 1].x
                                      for n in want[1:])
    episode._record(found, tmp_path / 'scan.npz')
    assert recut(tmp_path / 'scan.npz') == want and sorted(found.around) == kept(found, len(frames))


def test_a_cut_the_detector_calls_under_a_steady_overlay_stays_one_before_the_scene_held(device):
    """Credits rolled in a narrow column over a picture that cuts at 20 and again 3 frames later: the detector calls
    both on the whole frame, and the second, before the scene held, is still a cut."""
    pictures = [cells(seed, SIZE[1], lo=lo, span=0.3) for seed, lo in ((21, 0.15), (22, 0.55), (23, 0.35))]
    frames = [io.to_u16(f.expand(3, -1, -1)).to(device) for f in credits(
        [pictures[0]] * 20 + [pictures[1]] * 3 + [pictures[2]] * 5, 64, 2)]
    found = scan(frames)
    assert found.cuts == [0, 20, 23] and found.pairs[22].cover is not None and found.pairs[22].calm < episode.CALM


def test_a_pair_the_camera_rule_mended_is_no_cut_under_a_steady_overlay(device):
    """The scene's picture changes after it held, but the camera rule found the motion going on across the pair and
    mended it (Megami 03, 29167: a sheet of paper pulled down while a sticker over it goes): no cut. Not mended, the
    same pair is one."""
    smalls = [episode._small(io.to_u16(montage(seed, lo).expand(3, -1, -1)).to(device)) for seed, lo in ((21, 0.15), (22, 0.55))]
    ys = [episode._luma(s) for s in smalls]
    scene = torch.zeros(ys[0].shape[0] // episode.BLOCK, ys[0].shape[1] // episode.BLOCK, dtype=torch.bool, device=device)
    scene[:, 19:] = True
    stage, step = (0, ys[0], smalls[0], episode._textured(ys[0])), episode._judge(ys[0], ys[1])[1]
    judged = [episode._peeled(episode.Pair(0.5, 0.9, False, x=x), 1, scene, stage, ys[1], smalls[1], step, episode.CALM)
              for x in (0.3, None)]
    assert [p.cut for p in judged] == [False, True] and all(p.kept < episode.STAYS <= episode.CUT <= p.lost for p in judged)


def test_a_steady_overlay_is_the_blocks_its_shift_moved_twice_grown_by_a_block():
    """The overlay is the shift that moved blocks in `STEADY` of the pairs, within a pixel; its blocks, those it moved
    twice, grown by one: the text's rim that its shift explains would explain the scene's change too."""
    moved, once = torch.zeros(16, 30, dtype=torch.bool), torch.zeros(16, 30, dtype=torch.bool)
    moved[4:10, 10:16], once[4:10, 20] = True, True
    trail = [((-2, 0), moved | once)] + [((-1 - k % 2, 0), moved) for k in range(5)] + [((0, 5), once)] * 4
    grown = torch.zeros_like(moved)
    grown[3:11, 9:17] = True
    assert torch.equal(episode._overlay(trail), grown) and episode._overlay(trail[1:]) is None
    assert episode._overlay([((-2, 0), torch.ones_like(moved))] * 6) is None


def test_the_run_records_what_the_scan_saw_and_its_cuts_follow_from_the_record_alone(done, scanned, decoded):
    """`scan.npz` holds every pair's numbers, each frame's richness and the lumas the scan kept; the cuts are found
    again from it with numpy alone."""
    summary, folder, _ = done
    assert recut(folder / 'scan.npz') == scanned.cuts == [0, *(c['frame'] for c in summary['cuts'])]
    with np.load(folder / 'scan.npz') as z:
        record = dict(z)
    nan, num = (math.nan,) * 3, lambda v: math.nan if v is None else v
    rows = [(q.tells, q.unexplained, q.back, *(q.alone or nan[:2]), *(q.lead or nan[:2]), q.led, num(q.x),
             *(q.motion or nan), num(q.before), num(q.at), num(q.layout), *map(num, (q.cover, q.since, q.lost, q.calm, q.kept)))
            for q in scanned.pairs]
    assert np.array_equal(record['pairs'], rows, equal_nan=True)
    assert np.array_equal(record['rich'], [float(episode._textured(episode._luma(episode._small(f))).float().mean())
                                           for f in decoded])
    assert list(record['frames']) == sorted(scanned.around) and np.array_equal(
        record['lumas'], torch.stack([scanned.around[k] for k in sorted(scanned.around)]).numpy())


def test_the_video_has_every_output_frame_its_rate_and_the_sound(done, video):
    summary, folder, _ = done
    count = 81 - LEAD
    name = folder / f'clip-0000-59.94.mp4'
    picture = ffprobe(name, 'v', 'nb_read_frames,r_frame_rate,width')
    assert int(picture['nb_read_frames']) == len(render.times(count, FPS, io.FPS_OUT)) == math.ceil(count * 2.5)
    assert Fraction(picture['r_frame_rate']) == io.FPS_OUT and picture['width'] == SIZE[1]
    length = float(ffprobe(name, 'a', 'duration')['duration'])
    assert abs(length - count / FPS) < 0.03 and abs(ahead(name, video, LEAD / FPS)) < 1
    streams = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type', '-of', 'csv=p=0',
                              str(name)], capture_output=True, text=True, check=True).stdout.split()
    assert streams == ['video', 'audio']
    side = ffprobe(folder / 'clip-0000-59.94-side-by-side.mp4', 'v', 'nb_read_frames,width')
    assert int(side['nb_read_frames']) == math.ceil(count * 2.5) and side['width'] == 2 * SIZE[1] + 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(folder / 'clip-0000-59.94-side-by-side.mp4'), '-frames:v',
                          '1', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True, check=True).stdout
    first = np.frombuffer(raw, np.uint8).reshape(SIZE[0], -1).astype(float)
    for half, text in ((first[:, :SIZE[1]], 'plain repetition'), (first[:, SIZE[1] + 2:], summary['shots'][0]['mode'])):
        mark = cli.caption(f'shot 0 | {text} | 59.94 fps', SIZE).numpy()
        assert half[mark == 2].mean() > 200 and half[mark == 1].mean() < 60
    assert [c['frame'] for c in summary['cuts']] == [j - LEAD for j in JOINS]
    assert (folder / 'shots.jpg').exists() and len(summary['shots']) == 4


def test_a_still_shot_costs_no_track_estimate(done):
    summary, _, seen = done
    held = summary['shots'][1]
    assert held['mode'] == 'repeat' and 'nothing moves' in held['why'][0]
    assert JOINS[1] - JOINS[0] not in seen and len(seen) == 3


def test_a_track_in_brief_says_how_far_the_screens_centre_moves_in_its_space(device):
    """The centre (100, 50) of a 101 x 201 screen: 5 px at frame 1, held at frame 2, at (100, 50) / 0.9 under the
    perspective of frame 3."""
    eye = torch.eye(3, dtype=torch.float64)
    tilt = eye.clone()
    tilt[2, 0] = 0.001
    brief = episode._brief(Track(torch.stack([eye, g.translation(-3, -4), g.translation(-3, -4), tilt]).to(device),
                                 'homography', (101, 201), 0.25))
    far = math.hypot(100 / 0.9 - 103, 50 / 0.9 - 54)
    assert brief == {'model': 'homography', 'support': 0.25, 'holds': 3, 'px per frame': round((5 + far) / 3, 2),
                     'largest step': round(far, 2)}


@pytest.fixture(scope='module')
def three(tmp_path_factory, device):
    """The synthetic pan, a held picture with a 52 px window onto paint that pans 5 px a frame over frames 9 to 21 (a
    track of 0.28%, all its candidates allow, their strongest 0.80%: twice a seed, half the gate; windows of 48 to 58 px
    give such a track too, where one panning all through did at 46 px only) and a held frame, cut hard."""
    (h, w), rows, cols = SIZE, slice(SIZE[0] // 3, SIZE[0] // 3 + 52), slice(SIZE[1] // 2, SIZE[1] // 2 + 52)
    back, window = texture(h, w + 158, device, 3), texture(h, w, device, 4).expand(30, -1, -1, -1).clone()
    for n in range(30):
        at = torch.linalg.inv(g.translation(-5.0 * min(max(n - 9, 0), 12), 0))
        window[n, :, rows, cols] = g.warp(back, at, SIZE)[0][:, rows, cols]
    pan = synth.make('pan', SIZE, 24, 0, device).frames.float() / 65535
    held = (synth.make('pan', SIZE, 1, 1, device).frames.float() / 65535).expand(8, -1, -1, -1)
    return episode.probe(write_video(torch.cat([pan, window, held]), tmp_path_factory.mktemp('three') / 'three.mkv'), 0, 10)


@pytest.fixture
def written(monkeypatch, device):
    """What the episode hands its writers, per video name, as 16 bit frames, with no encoder run: a video opened again
    is written again, as a file would be."""
    out = {}
    monkeypatch.setattr(io, 'yuv420', lambda frame: frame)
    monkeypatch.setattr(io, 'encode', lambda frames, path, *args, **kw: out.update({path.name: [f.to(device) for f in frames]}))
    return out


def label(shot, mode, device):
    return cli.caption(f'shot {shot} | {mode} | 59.94 fps', SIZE).to(device)


def halves(side):
    return side[..., :SIZE[1]], side[..., SIZE[1] + cli.DIVIDER:]


def spy(frames, instants, sink, clock):
    with sink('spy') as feed:
        for t in instants:
            feed(t, io.to_float(frames[render.nearest(t, len(frames))]) * 0.5)
    return {'mode': 'spy', 'why': ['spy']}


def test_every_instant_is_written_once_by_the_shot_of_its_nearest_frame_a_repeat_converted_once(
        source, scanned, decoded, device, written, monkeypatch, tmp_path):
    made = []
    monkeypatch.setattr(io, 'yuv420', lambda frame: made.append(1) or frame)
    monkeypatch.setattr(episode, 'convert_shot', spy)
    reports = list(episode.shots(source, tmp_path, io.FPS_OUT, device, side=True))
    count = len(decoded)
    spans = list(zip(scanned.cuts, [*scanned.cuts[1:], count]))
    assert [r['frames'] for r in reports] == [[a, b - 1] for a, b in spans] and reports[0]['mode'] == 'spy'
    out = [(s, image) for s in range(len(spans)) for image in written[f'{s:03d}.mp4']]
    side = [side for s in range(len(spans)) for side in written[f'{s:03d}-side.mp4']]
    times = render.times(count, FPS, io.FPS_OUT)
    assert len(out) == len(side) == len(times)
    runs = sum(1 + sum(not torch.equal(a, b) for a, b in zip(v, v[1:])) for v in written.values())
    assert len(made) == runs < 1.5 * len(times)
    for (s, image), both, t in zip(out, side, times):
        n = render.nearest(t, count)
        assert s == max(k for k, c in enumerate(scanned.cuts) if c <= n)
        assert torch.equal(image, io.to_u16(io.to_float(decoded[n]) * 0.5))
        left, right = halves(both)
        assert torch.equal(left, io.to_u16(cli.burn(io.to_float(decoded[math.floor(t)]), label(s, 'plain repetition', device))))
        assert torch.equal(right, io.to_u16(cli.burn(io.to_float(image), label(s, 'spy', device))))


def test_a_shot_that_raises_inside_the_converter_comes_out_as_repetition(source, scanned, decoded, device, written,
                                                                          monkeypatch, tmp_path):
    monkeypatch.setattr(tracks_, 'candidates', lambda frames: 1 / 0)
    reports = list(episode.shots(source, tmp_path, io.FPS_OUT, device))
    count = len(decoded)
    out = [image for s in range(4) for image in written[f'{s:03d}.mp4']]
    times = render.times(count, FPS, io.FPS_OUT)
    assert len(out) == len(times) and all(torch.equal(f, decoded[render.nearest(t, count)]) for f, t in zip(out, times))
    whys = [r['why'][0] for r in reports]
    assert [r['mode'] for r in reports] == ['repeat'] * 4
    assert sum('ZeroDivisionError' in why for why in whys) == 3 and 'nothing moves' in whys[1]
    assert not any('made up' in r for r in reports)


def test_a_still_shot_is_passed_through_bit_for_bit(source, scanned, decoded, device, written, monkeypatch, tmp_path):
    monkeypatch.setattr(tracks_, 'candidates', lambda frames: pytest.fail('a still shot reached the track estimator'))
    a, b = scanned.cuts[1], scanned.cuts[2]
    reports = list(episode.shots(source._replace(first=source.first + a, count=b - a), tmp_path, io.FPS_OUT, device))
    out, times = written['000.mp4'], render.times(b - a, FPS, io.FPS_OUT)
    assert len(out) == math.ceil((b - a) * 2.5) == len(times)
    assert all(torch.equal(image, decoded[a + render.nearest(t, b - a)]) for t, image in zip(times, out))
    assert reports[0]['mode'] == 'repeat' and reports[0]['seconds']['total'] < 5


def test_a_shot_too_short_for_a_track_is_repeated_untested_and_one_frame_more_is_tested(source, decoded, device, written,
                                                                                         monkeypatch, tmp_path):
    """A range cut to the last `tracks.CHAIN` frames of the fast pan (the white one with them) and 4 of the next shot:
    the first is repeated with no still test and no candidates, the second gets both."""
    seen = {'still': [], 'candidates': []}
    for name, module in (('still', episode), ('candidates', tracks_)):
        monkeypatch.setattr(module, name, lambda f, real=getattr(module, name), name=name: seen[name].append(len(f)) or real(f))
    a, short = JOINS[2] - LEAD - tracks_.CHAIN, tracks_.CHAIN
    reports = list(episode.shots(source._replace(first=source.first + a, count=short + 4), tmp_path, io.FPS_OUT, device))
    assert [r['frames'] for r in reports] == [[0, short - 1], [short, short + 3]] and seen == {'still': [4], 'candidates': [4]}
    assert reports[0]['mode'] == 'repeat' and 'candidates allow' not in reports[0] and 'candidates allow' in reports[1]
    assert reports[0]['why'] == [f'{short} frames: no track is followed over fewer than {short + 1}']
    times = [t for t in render.times(short + 4, FPS, io.FPS_OUT) if render.nearest(t, short + 4) < short]
    assert all(torch.equal(image, decoded[a + render.nearest(t, short)]) for t, image in zip(times, written['000.mp4'], strict=True))


def test_a_shot_whose_candidates_allow_no_track_the_gates_share_is_repeated_unlinked_and_shows_the_same(
        three, device, written, monkeypatch, tmp_path):
    """The stop on, and off (what the candidates allow taken as infinite): the same modes and every frame the same; on,
    the window's shot is not linked and says what its candidates allow, and the other records are as they were."""
    estimate, runs = tracks_.estimate, []
    for reach in (tracks_.reach, lambda first: math.inf):
        linked = []
        monkeypatch.setattr(tracks_, 'reach', reach)
        monkeypatch.setattr(tracks_, 'estimate', lambda f, first: linked.append(len(f)) or estimate(f, first))
        written.clear()
        runs.append((list(episode.shots(three, tmp_path, io.FPS_OUT, device)), dict(written), linked))
    (on, shown, linked), (off, before, every) = runs
    assert [r['mode'] for r in on] == [r['mode'] for r in off] == ['moved', 'repeat', 'repeat']
    assert sorted(shown) == sorted(before) and all(torch.equal(a, b) for name in before
                                                   for a, b in zip(shown[name], before[name], strict=True))
    assert linked == [24] and every == [24, 30] and 'tracks' not in on[1] and on[1]['candidates allow'] < 0.005
    assert on[1]['why'][0].startswith('no moving track can carry 0.5% of the frame (its candidates allow 0.')
    assert off[1]['why'][0].startswith('no moving track carries 0.5% of the frame (at most 0.')
    kept = lambda r: {k: v for k, v in r.items() if k not in ('seconds', 'gpu GiB', 'candidates allow')}
    assert kept(on[0]) == kept(off[0]) and kept(on[2]) == kept(off[2])


@pytest.fixture(scope='module')
def pal(tmp_path_factory, device):
    """A 25 fps clip, the synthetic pan cut to a held frame, its frames as decoded, and the pan's true tracks with
    the identity: `estimate` for the pan, the identity alone for anything else."""
    moving = synth.make('pan', SIZE, 24, 0, device)
    held = synth.make('pan', SIZE, 1, 1, device).frames.expand(8, -1, -1, -1)
    path = write_video(torch.cat([moving.frames, held]).float() / 65535, tmp_path_factory.mktemp('pal') / 'pal.mkv', 25)
    source = episode.probe(path, 0, 10)
    eye = lambda n: Track(torch.eye(3, dtype=torch.float64, device=device).repeat(n, 1, 1), 'identity', SIZE, 0.0)
    truth = [eye(24), *[t._replace(matrices=t.matrices.to(device)) for t in moving.tracks]]
    return source, torch.stack(list(episode.decode(source, device))), lambda f, first=None: truth if len(f) == 24 else [eye(len(f))]


def test_a_25_fps_source_is_scored_at_its_own_instants_and_every_output_drawn_once(pal, device, written, monkeypatch,
                                                                                   tmp_path):
    source, frames, estimate = pal
    found = scan(episode.decode(source, device))
    assert source.fps == 25 and found.cuts == [0, 24] and len(found.pairs) + 1 == len(frames) == 32
    monkeypatch.setattr(tracks_, 'estimate', estimate)
    scored, drawn = [], []
    made_up, at = evaluate.made_up, render.at

    def scoring(f, tr, draw, classes, instants, out, **more):
        scored.append((list(instants), []))
        return made_up(f, tr, lambda t: scored[-1][1].append(draw(t)) or scored[-1][1][-1], classes, instants, out)

    monkeypatch.setattr(evaluate, 'made_up', scoring)
    monkeypatch.setattr(render, 'at', lambda *args: drawn.append(args[3]) or at(*args))
    reports = list(episode.shots(source, tmp_path, io.FPS_OUT, device))
    times = render.times(32, 25, io.FPS_OUT)
    own = [t for t in times if render.nearest(t, 32) < 24]
    assert own != [t for t in render.times(32) if render.nearest(t, 32) < 24]
    assert reports[0]['mode'] == 'moved' and [instants for instants, _ in scored] == [own] and drawn == own
    assert len(written['000.mp4']) == len(own) and len(written['001.mp4']) == len(times) - len(own)
    # what is written is what was scored, but for the odd pixel no source frame holds (the last guard mends those)
    assert all(int((image != io.to_u16(s)).any(0).sum()) <= 2 for image, s in zip(written['000.mp4'], scored[0][1], strict=True))


def test_a_render_that_fails_repeats_the_whole_shot_and_says_so(pal, device, written, monkeypatch, tmp_path):
    source, frames, estimate = pal
    monkeypatch.setattr(tracks_, 'estimate', estimate)
    at, drawn = render.at, []

    def failing(*args):
        drawn.append(args[3])
        if len(drawn) == 10:
            raise RuntimeError('late')
        return at(*args)

    monkeypatch.setattr(render, 'at', failing)
    reports = list(episode.shots(source, tmp_path, io.FPS_OUT, device, side=True))
    assert reports[0]['mode'] == 'repeat' and reports[0]['why'] == ['error, repeated: RuntimeError: late']
    own = [t for t in render.times(32, 25, io.FPS_OUT) if render.nearest(t, 32) < 24]
    assert len(drawn) == 10 and len(written['000.mp4']) == len(written['000-side.mp4']) == len(own)
    for t, image, both in zip(own, written['000.mp4'], written['000-side.mp4']):
        assert torch.equal(image, frames[render.nearest(t, 32)])
        assert torch.equal(halves(both)[1], io.to_u16(cli.burn(io.to_float(image), label(0, 'repeat', device))))


def test_a_shot_is_linked_only_where_its_candidates_allow_the_gates_share(pal, device, written, monkeypatch, tmp_path):
    """No moving track carries more than its candidates allow (`tracks.reach`) and the gate repeats a shot whose tracks
    all carry under `evaluate.IDENTITY`: allowed just under it, the shot is repeated unlinked and says so; at it, linked.
    What they allow is said to five decimals: at four, 0.4956% reads as the gate's own 0.5%."""
    source, frames, estimate = pal
    linked = []
    monkeypatch.setattr(tracks_, 'estimate', lambda f, first: linked.append(len(f)) or estimate(f))
    for allow, said, mode in ((evaluate.IDENTITY, 0.005, 'moved'), (0.004956, 0.00496, 'repeat'),
                              (math.nextafter(evaluate.IDENTITY, 0), 0.005, 'repeat')):
        monkeypatch.setattr(tracks_, 'reach', lambda first: allow)
        written.clear()
        report = list(episode.shots(source, tmp_path, io.FPS_OUT, device))[0]
        assert report['mode'] == mode and report['candidates allow'] == said and linked == [24]
    assert report['why'] == ['no moving track can carry 0.5% of the frame (its candidates allow 0.50% at most)']
    own = [t for t in render.times(32, 25, io.FPS_OUT) if render.nearest(t, 32) < 24]
    assert 'tracks' not in report and 'holds still' not in report
    assert all(torch.equal(image, frames[render.nearest(t, 32)]) for t, image in zip(own, written['000.mp4'], strict=True))


@pytest.mark.parametrize('shot, after', [(0, 0), (1, 5), (0, None)])
def test_a_card_encoder_that_fails_costs_time_not_the_shot(pal, device, monkeypatch, tmp_path, shot, after):
    """Refused at the start, stopped mid shot, or failing once every frame is in: the error reaches the thread that
    feeds the writer while it feeds it (but in the held shot, one frame handed once with its count at the shot's end),
    the shot is written again by the software encoder with the same frames (the frame before it on the left of its side
    by side), the next shot asks the card again, and no thread is left behind."""
    source, frames, estimate = pal
    monkeypatch.setattr(tracks_, 'estimate', estimate)
    got, asked, raised, failing, stopped = {}, {}, [], False, threading.Event()

    def encode(images, path, fps, fast=False, size=None):
        asked.setdefault(path.name, []).append(fast)
        got[path.name] = []
        once = failing and fast and path.name == f'{shot:03d}.mp4' and asked[path.name] == [True, True]
        for n, image in enumerate(images):
            if once and n == after:
                stopped.set()
                raise io.EncoderError('the card is full')
            got[path.name].append(image)
        if once and after is None:
            raise io.EncoderError('the card is full')

    def slow(frame):
        if failing and after is not None:
            stopped.wait(0.05)
        return frame

    def watched(*args):
        try:
            return convert(*args)
        except io.EncoderError as error:
            raised.append(str(error))
            raise

    convert = episode.convert_shot
    monkeypatch.setattr(io, 'encode', encode)
    monkeypatch.setattr(io, 'yuv420', slow)
    monkeypatch.setattr(episode, 'convert_shot', watched)
    clean = list(episode.shots(source, tmp_path, io.FPS_OUT, device, side=True))
    want, threads = dict(got), threading.active_count()
    failing = True
    reports = list(episode.shots(source, tmp_path, io.FPS_OUT, device, side=True))
    redone = {f'{shot:03d}.mp4', f'{shot:03d}-side.mp4'}
    assert asked == {name: [True, True] + [False] * (name in redone) for name in want}
    assert raised == ['the card is full'] * (after is not None and shot == 0) and reports[0]['mode'] == 'moved'
    assert [r['why'] for r in reports] == [r['why'] + ['written by the software encoder: the card is full'] * (r['shot'] == shot)
                                           for r in clean]
    assert sorted(got) == sorted(want) and all(torch.equal(a, b) for name in want for a, b in zip(got[name], want[name], strict=True))
    assert threading.active_count() == threads


def test_a_writer_retry_from_saved_bytes_is_reported_on_its_own_shot_without_reconversion(pal, device, monkeypatch, tmp_path):
    source, _, estimate = pal
    monkeypatch.setattr(tracks_, 'estimate', estimate)
    calls = []
    note = 'wrote 000-side.mp4 in software after a hardware encoder stall'

    def encode(images, path, fps, fast=False, size=None):
        calls.append((path.name, fast))
        assert sum(1 for _ in images) > 0
        return note if path.name == '000-side.mp4' else None

    monkeypatch.setattr(io, 'encode', encode)
    reports = list(episode.shots(source, tmp_path, io.FPS_OUT, device, side=True))
    assert reports[0]['mode'] == 'moved'
    assert reports[0]['why'][-1] == note
    assert all(note not in r['why'] for r in reports[1:])
    assert sorted(calls) == sorted((f'{r["shot"]:03d}{suffix}.mp4', True) for r in reports for suffix in ('', '-side'))


def test_a_refused_card_encoder_leaves_nothing_of_the_attempt_on_the_card(pal, device, monkeypatch, tmp_path):
    if device != 'cuda':
        pytest.skip('the card is what is measured')
    source, frames, estimate = pal
    encode = io.encode

    def refused(images, path, fps, lossless=False, fast=False, size=None):
        if not fast:
            return encode(images, path, fps, lossless, fast, size)
        next(iter(images))
        raise io.EncoderError('the card is full')

    def heavy(frames, instants, sink, clock):
        torch.cuda.synchronize()
        at.append(torch.cuda.memory_allocated())
        big = torch.ones(2 ** 27, device=device)
        with sink('heavy') as feed:
            for t in instants:
                feed(t, io.to_float(frames[render.nearest(t, len(frames))]) + big[0] * 0)
        return {'mode': 'heavy', 'why': ['heavy']}

    at = []
    monkeypatch.setattr(io, 'encode', refused)
    monkeypatch.setattr(episode, 'convert_shot', heavy)
    report = next(episode.shots(source, tmp_path, io.FPS_OUT, device))
    assert report['why'] == ['heavy', 'written by the software encoder: the card is full']
    assert len(at) == 3 and max(at[1:]) - at[0] < 2 ** 26


def test_a_full_card_is_waited_for_before_a_shot_is_given_up(pal, device, written, monkeypatch, tmp_path):
    source, frames, estimate = pal
    tries, waits = [], []

    def full(f, first):
        tries.append(1)
        if len(tries) < 3:
            raise torch.OutOfMemoryError('the card is full')
        return estimate(f)

    monkeypatch.setattr(tracks_, 'estimate', full)
    monkeypatch.setattr(episode.time, 'sleep', waits.append)
    report = next(episode.shots(source, tmp_path, io.FPS_OUT, device))
    assert report['mode'] == 'moved' and len(tries) == 3 and waits == [episode.WAIT] * 2
    tries.clear(), waits.clear()
    monkeypatch.setattr(tracks_, 'estimate', lambda f, first: tries.append(1) or (_ for _ in ()).throw(torch.OutOfMemoryError('still full')))
    report = next(episode.shots(source, tmp_path, io.FPS_OUT, device))
    assert report['mode'] == 'repeat' and len(tries) == episode.TRIES and 'OutOfMemoryError' in report['why'][0]
    assert len(written['000.mp4']) == len([t for t in render.times(32, 25, io.FPS_OUT) if render.nearest(t, 32) < 24])


def test_a_full_card_is_asked_again_a_bounded_number_of_times(monkeypatch):
    waits, calls = [], []
    monkeypatch.setattr(episode, 'time', SimpleNamespace(time=time.time, sleep=waits.append))

    def full(times):
        calls.append(1)
        if len(calls) <= times:
            raise torch.OutOfMemoryError('the card is full')
        return 'done'

    assert episode._patient('while tested', full, episode.TRIES - 1) == 'done' and waits == [episode.WAIT] * (episode.TRIES - 1)
    calls.clear()
    with pytest.raises(RuntimeError, match=f'the card stayed full while tested .{episode.TRIES} tries'):
        episode._patient('while tested', full, episode.TRIES)
    assert len(calls) == episode.TRIES


def test_a_full_card_while_a_shot_is_decoded_or_collected_is_waited_for(source, scanned, decoded, device, written,
                                                                         monkeypatch, tmp_path):
    waits = []
    monkeypatch.setattr(episode, 'time', SimpleNamespace(time=time.time, sleep=waits.append))
    monkeypatch.setattr(episode, 'convert_shot', spy)
    for name in ('_judged', '_stack'):
        def full(*args, real=getattr(episode, name), calls=[]):
            calls.append(1)
            if len(calls) in (3, 4):
                raise torch.OutOfMemoryError('the card is full')
            return real(*args)
        monkeypatch.setattr(episode, name, full)
    found = episode.Scan([], [], [], [], {})
    reports = list(episode.shots(source, tmp_path, io.FPS_OUT, device, found=found))
    assert waits == [episode.WAIT] * 4 and found.cuts == scanned.cuts and len(reports) == len(scanned.cuts)
    out, times = [image for s in range(len(reports)) for image in written[f'{s:03d}.mp4']], render.times(len(decoded), FPS, io.FPS_OUT)
    assert len(out) == len(times) and all(torch.equal(image, io.to_u16(io.to_float(decoded[render.nearest(t, len(decoded))]) * 0.5))
                                          for image, t in zip(out, times))


def test_a_shot_is_on_the_card_once_while_it_is_moved_there(device):
    if device != 'cuda':
        pytest.skip('the card is what is measured')
    held = [torch.randint(0, 65536, (270, 480, 3), dtype=torch.int32).to(torch.uint16).permute(2, 0, 1) for _ in range(24)]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    stack = episode._stack(held, device)
    assert torch.equal(stack.cpu(), torch.stack(held))
    assert torch.cuda.max_memory_allocated() - before < stack.nbytes + 2 * held[0].nbytes


def test_a_decoded_frame_gives_its_memory_back_when_it_is_freed(device, tmp_path):
    """24 frames of 1080 lines from the decoder's thread, all but the last two freed: the process gives back what they
    held. malloc, once a larger block was freed, serves such a frame from a heap it keeps while a later frame lives."""
    large = torch.rand(1, 3, 1080, 1920, device=device).expand(24, -1, -1, -1)
    source = episode.probe(write_video(large, tmp_path / 'large.mkv'), 0, 10)

    def resident():
        if sys.platform == 'darwin':
            return int(subprocess.check_output(['ps', '-o', 'rss=', '-p', str(os.getpid())])) * 1024
        return int(re.search(r'VmRSS:\s+(\d+)', Path('/proc/self/status').read_text())[1]) * 1024

    torch.empty(2 ** 24, dtype=torch.uint8)
    frames = list(episode.ahead(episode.decode(source, None), 4))
    held = resident()
    del frames[:-2]
    assert len(frames) == 2 and held - resident() > 20 * frames[0].nbytes


def test_the_decoder_thread_hands_on_every_frame_in_order_within_its_bound():
    made, ended = [], []

    def items(n, fail=False):
        try:
            for k in range(n):
                made.append(k)
                yield k
            if fail:
                raise RuntimeError('the decoder died')
        finally:
            ended.append(n)

    for slow in (0.0, 0.002):
        made.clear()
        taken = []
        for k in episode.ahead(items(300), 8):
            assert len(made) - len(taken) <= 8 + 2
            taken.append(k)
            time.sleep(slow)
        assert taken == list(range(300))
    taken, threads = [], threading.active_count()
    with pytest.raises(RuntimeError, match='the decoder died'):
        for k in episode.ahead(items(20, True), 4):
            taken.append(k)
    assert taken == list(range(20))
    early = episode.ahead(items(10 ** 6), 4)
    next(early)
    early.close()
    assert ended[-1] == 10 ** 6 and threading.active_count() == threads


def test_the_writer_keeps_order_writes_a_frame_as_often_as_counted_and_holds_at_most_its_bound(monkeypatch, tmp_path):
    got, go, handed, q, writing = [], threading.Semaphore(0), [], queue.Queue(4), Future()

    def encode(frames, path, fps, fast=False, size=None):
        for frame in frames:
            go.acquire(timeout=10)
            got.append(int(frame))

    monkeypatch.setattr(io, 'encode', encode)
    writer = threading.Thread(target=lambda: writing.set_result(episode._write(q, io.FPS_OUT)), daemon=True)
    writer.start()
    episode._hand(q, writing, (tmp_path / 'a.mp4', True, (2, 2), Future()))
    feeder = threading.Thread(target=lambda: [episode._hand(q, writing, (torch.tensor(k), 1 + k % 3)) or handed.append(k)
                                              for k in range(20)], daemon=True)
    feeder.start()
    time.sleep(0.5)
    held = len(handed), q.full()
    for _ in range(40):
        go.release()
    feeder.join(10)
    episode._hand(q, writing, None)
    episode._hand(q, writing, None)
    writer.join(10)
    assert held == (1 + 4, True) and got == [k for k in range(20) for _ in range(1 + k % 3)] and not writer.is_alive()


def test_the_shots_after_one_whose_video_is_not_written_go_on_up_to_a_bound(source, device, monkeypatch, tmp_path):
    """The first shot's encoder held: the next `PENDING` shots are converted meanwhile, the one after only once that
    video is written, and the shots come out in order."""
    go, held, converted = threading.Event(), threading.Event(), []

    def encode(frames, path, *args, **kw):
        for _ in frames:
            pass
        if path.name == '000.mp4':
            go.wait(30)

    def counted(*args):
        converted.append(go.is_set())
        if len(converted) == 3:
            held.set()
        return spy(*args)

    monkeypatch.setattr(episode, 'PENDING', 2)
    monkeypatch.setattr(io, 'encode', encode)
    monkeypatch.setattr(io, 'yuv420', lambda frame: frame)
    monkeypatch.setattr(episode, 'convert_shot', counted)
    reports = []
    thread = threading.Thread(target=lambda: reports.extend(episode.shots(source, tmp_path, io.FPS_OUT, device)), daemon=True)
    thread.start()
    assert held.wait(30)
    time.sleep(1)
    go.set()
    thread.join(30)
    assert converted == [False] * 3 + [True] and [r['shot'] for r in reports] == [0, 1, 2, 3]


@pytest.mark.parametrize('side', [False, True])
def test_a_writer_thread_that_dies_mid_shot_ends_the_run_with_its_error(pal, device, monkeypatch, tmp_path, side):
    """The main video's writer dies on its second frame; the side video's writer lives, and is ended with the run."""
    source, frames, estimate = pal
    errors = []

    class Died(BaseException):
        pass

    def encode(images, path, *args, **kw):
        for n, _ in enumerate(images):
            if n and 'side' not in path.name:
                raise Died('the writer died')

    def run():
        try:
            list(episode.shots(source, tmp_path, io.FPS_OUT, device, side=side))
        except Died as error:
            errors.append(str(error))

    monkeypatch.setattr(tracks_, 'estimate', estimate)
    monkeypatch.setattr(episode, 'BEHIND', 2)
    monkeypatch.setattr(io, 'encode', encode)
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(60)
    assert not thread.is_alive() and errors == ['the writer died']


def test_an_attempt_thrown_away_leaves_nothing_in_the_file(pal, device, monkeypatch, tmp_path):
    source, frames, _ = pal

    def thrown(stack, instants, sink, clock):
        with sink('thrown') as feed:
            for t in instants * 2:
                feed(t, torch.ones(3, *SIZE, device=device))
        cli.repeat(stack, instants, sink, clock)
        return {'mode': 'repeat', 'why': ['thrown']}

    monkeypatch.setattr(episode, 'convert_shot', thrown)
    list(episode.shots(source, tmp_path, io.FPS_OUT, device))
    own = [t for t in render.times(32, 25, io.FPS_OUT) if render.nearest(t, 32) < 24]
    assert int(ffprobe(tmp_path / '000.mp4', 'v', 'nb_read_frames')['nb_read_frames']) == len(own)
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(tmp_path / '000.mp4'), '-f', 'rawvideo', '-pix_fmt', 'gray', '-'],
                         capture_output=True, check=True).stdout
    assert abs(np.frombuffer(raw, np.uint8).mean() - float(io.to_float(frames[:24]).mean()) * 255) < 30


def small(monkeypatch, shot, piece, margin):
    """The bounds of a long shot made small, so a clip of a few dozen frames goes in pieces."""
    for name, value in (('SHOT', shot), ('PIECE', piece), ('MARGIN', margin)):
        monkeypatch.setattr(episode, name, value, raising=False)


def pieced(frames, instants, sink, clock, **more):
    """`spy` for a shot in pieces: what each piece is given, its outputs half its nearest frames."""
    pieced.calls.append((len(frames), list(instants)))
    with sink('spy') as feed:
        for t in instants:
            feed(t, io.to_float(frames[render.nearest(t, len(frames))]) * 0.5)
    return {'mode': 'spy', 'why': ['spy']}


@pytest.mark.parametrize('bounds', [(360, 120, 24), (20, 8, 3), (10, 4, 2), (6, 4, 1)])
def test_the_pieces_of_a_long_shot_partition_it_none_over_its_bound_with_its_margins_and_none_past_the_cut(
        monkeypatch, bounds):
    """Cores of PIECE frames from the shot's first, the cut ending the last (MARGIN to PIECE + MARGIN - 1 frames), each
    piece read MARGIN frames past its core (none before the shot, none past the cut); and a core closes once its
    piece's last frame is in: the pieces of a shot cut later begin with those of one cut sooner."""
    shot, piece, margin = bounds
    small(monkeypatch, *bounds)
    for count in range(shot + 1, shot + 4 * piece + 3):
        parts = episode.cores(count)
        assert [p.core[0] for p in parts] == [i * piece for i in range(len(parts))] and parts[-1].core[1] == count - 1
        assert all(p.core[1] + 1 == q.core[0] for p, q in zip(parts, parts[1:]))
        assert all(p.last - p.first + 1 <= piece + 2 * margin for p in parts)
        assert all(p.first == max(0, p.core[0] - margin) and p.last == p.core[1] + margin for p in parts[:-1])
        last = parts[-1]
        assert margin <= last.core[1] - last.core[0] + 1 < piece + margin and last.last == count - 1
        assert last.first == max(0, last.core[0] - margin)
        assert all(episode.cores(more)[:len(parts) - 1] == parts[:-1] for more in range(count, count + 2 * piece))


@pytest.mark.parametrize('count', [361, 503, 504, 1000])
def test_each_piece_is_given_every_output_and_frame_a_check_of_its_cores_outputs_reaches(count):
    """review G1, at the bounds as they are: for every output of a core, its piece is given every output of the shot
    up to `evaluate.PERSIST` frames before it (`torn twice`) and every frame of the shot within `render.FAR` (the edge
    fill) and `pinned.SPAN` (the still check) of it. A MARGIN one frame short loses, at a core's first output, those
    of the frame PERSIST before the core."""
    step, reach = FPS / io.FPS_OUT, max(render.FAR, pinned.SPAN)
    assert episode.MARGIN == evaluate.PERSIST >= reach
    every = range(math.ceil((count - Fraction(1, 2)) / step))
    for p in episode.cores(count):
        assert p.first == max(0, p.core[0] - evaluate.PERSIST)
        assert p.last == min(count - 1, p.core[1] + evaluate.PERSIST)
        given = set(episode._span(step, p.first, p.last, False))
        for k in episode._span(step, p.core[0], p.core[1], False):
            t = k * step
            assert {j for j in every if 0 <= t - j * step <= evaluate.PERSIST} <= given, (p, float(t))
            assert p.first <= max(0, math.ceil(t - reach)) and min(count - 1, math.floor(t + reach)) <= p.last


def test_a_shot_of_shot_frames_is_converted_whole_as_before_and_one_frame_more_goes_in_pieces(pal, device, written,
                                                                                              monkeypatch, tmp_path):
    """The pan of 24 frames with SHOT at 24: one call of the converter with every frame and every output of the shot,
    written as that call writes it; with SHOT at 23 the same frames go in the pieces of `cores`, each given the outputs
    whose nearest frame lies in it."""
    source, frames, estimate = pal
    monkeypatch.setattr(tracks_, 'estimate', estimate)
    calls, convert = [], episode.convert_shot
    monkeypatch.setattr(episode, 'convert_shot', lambda f, *a, **kw: calls.append(len(f)) or convert(f, *a, **kw))
    small(monkeypatch, 24, 8, 3)
    whole = list(episode.shots(source, tmp_path, io.FPS_OUT, device))
    own = [t for t in render.times(32, 25, io.FPS_OUT) if render.nearest(t, 32) < 24]
    sink, attempts = recorder()
    alone = convert(frames[:24].clone(), own, sink, {})
    assert calls == [24, 8] and whole[0]['mode'] == alone['mode'] == 'moved' and 'pieces' not in whole[0]
    assert {k: v for k, v in whole[0].items() if k not in ('shot', 'frames', 'seconds', 'gpu GiB')} == alone
    assert all(torch.equal(image, io.to_u16(made)) for image, (_, made) in zip(written['000.mp4'], attempts[-1][1], strict=True))
    calls.clear()
    written.clear()
    small(monkeypatch, 23, 8, 3)
    pieces = list(episode.shots(source, tmp_path, io.FPS_OUT, device))
    assert calls == [p.last - p.first + 1 for p in episode.cores(24)] + [8]
    assert pieces[0]['mode'] == 'repeat' and pieces[0]['why'] == ['24 frames, over 23: in 3 pieces, none moved']
    assert sorted(written) == ['000-j00.mp4', '000-j01.mp4', '000-p00.mp4', '000-p01.mp4', '000-p02.mp4', '001.mp4']
    assert [p['frames'] for p in pieces[0]['pieces']] == [[p.first, p.last] for p in episode.cores(24)]


def test_a_long_shots_outputs_are_the_pass_throughs_instants_each_from_the_piece_whose_core_holds_its_nearest_frame(
        source, scanned, decoded, device, written, monkeypatch, tmp_path):
    """The four shots, the second of SHOT frames or fewer and the others over (review G4: a short shot after a long
    one): in the order the run joins its videos, every output instant of the range once, none lost, each written by
    the shot of its nearest frame and, in a long shot, by the piece whose core holds it (half that frame), its side by
    side the plain frame beside it; each piece, and the short shot whole, was given every output whose nearest frame
    lies in it, a piece's margins' unwritten."""
    small(monkeypatch, 15, 4, 2)
    pieced.calls = []
    monkeypatch.setattr(episode, 'convert_shot', pieced)
    reports = list(episode.shots(source, tmp_path, io.FPS_OUT, device, side=True))
    count = len(decoded)
    spans = list(zip(scanned.cuts, [*scanned.cuts[1:], count]))
    long = [b - a > 15 for a, b in spans]
    assert [r['frames'] for r in reports] == [[a, b - 1] for a, b in spans] and long == [True, False, True, True]
    times, k, given = render.times(count, FPS, io.FPS_OUT), 0, []
    for r, (a, b), over in zip(reports, spans, long):
        if not over:
            assert r['mode'] == 'spy' and 'pieces' not in r
            given.append((b - a, [t - a for t in times if a <= render.nearest(t, count) < b]))
            continue
        assert r['mode'] == 'pieces' and r['why'][0] == f'{b - a} frames, over 15: in {len(r["pieces"])} pieces, {len(r["pieces"])} moved'
        for p, part in zip(r['pieces'], episode.cores(b - a), strict=True):
            assert p['frames'] == [a + part.first, a + part.last] and p['core'] == [a + part.core[0], a + part.core[1]]
            near = [t for t in times if a + part.first <= render.nearest(t, count) <= a + part.last]
            given.append((part.last - part.first + 1, [t - a - part.first for t in near]))
    assert pieced.calls == given
    out = [(name, image) for r in reports for name in episode.videos(r) for image in written[f'{name}.mp4']]
    side = [image for r in reports for name in episode.videos(r) for image in written[f'{name}-side.mp4']]
    assert len(out) == len(side) == len(times)
    for (name, image), both, t in zip(out, side, times):
        n = render.nearest(t, count)
        s = max(k for k, c in enumerate(scanned.cuts) if c <= n)
        a = scanned.cuts[s]
        beside = []
        if long[s]:
            parts = episode.cores(spans[s][1] - a)
            part = next(i for i, p in enumerate(parts) if p.core[0] <= n - a <= p.core[1])
            beside = [i for i, p in enumerate(parts[1:]) if p.core[0] - 1 <= n - a <= p.core[0]]
            assert name == (f'{s:03d}-j{beside[0]:02d}' if beside else f'{s:03d}-p{part:02d}')
        else:
            assert name == f'{s:03d}'
        assert torch.equal(image, io.to_u16(io.to_float(decoded[n]) * 0.5))
        left, right = halves(both)
        assert torch.equal(left, io.to_u16(cli.burn(io.to_float(decoded[math.floor(t)]), label(s, 'plain repetition', device))))
        assert torch.equal(right, io.to_u16(cli.burn(io.to_float(image), label(s, 'spy then spy' if beside else 'spy', device))))


def test_a_refused_piece_writes_its_cores_source_frames_to_the_bit(pal, device, written, monkeypatch, tmp_path):
    """The pan of 24 frames in three pieces, the first given the pan's true tracks and the others the identity alone:
    the first moves, the others write every output of their cores as its nearest frame, to the bit."""
    source, frames, estimate = pal
    truth, given = estimate(frames[:24]), []

    def first(f, candidates=None):
        given.append(len(f))
        eye = Track(torch.eye(3, dtype=torch.float64, device=device).repeat(len(f), 1, 1), 'identity', SIZE, 0.0)
        return [t._replace(matrices=t.matrices[:len(f)]) for t in truth] if len(given) == 1 else [eye]

    monkeypatch.setattr(tracks_, 'estimate', first)
    small(monkeypatch, 20, 10, 3)
    report = list(episode.shots(source, tmp_path, io.FPS_OUT, device))[0]
    assert [p['mode'] for p in report['pieces']] == ['moved', 'repeat', 'repeat'] and report['mode'] == 'pieces'
    assert report['why'][0] == '24 frames, over 20: in 3 pieces, 1 moved'
    times = render.times(32, 25, io.FPS_OUT)
    out = [image for name in episode.videos(report) for image in written[f'{name}.mp4']]
    assert report['joints'][0]['modes'] == ['moved', 'repeat'] and not report['joints'][0]['held']
    for i, p in enumerate(episode.cores(24)):
        own = [(t, image) for t, image in zip(times, out) if p.core[0] <= render.nearest(t, 32) <= p.core[1]]
        same = [torch.equal(image, frames[render.nearest(t, 32)]) for t, image in own]
        assert all(same) if i else not all(same)


@pytest.fixture(scope='module')
def rows(tmp_path_factory, device):
    """100 frames of paint that changes down the frame only, tilting 3 px a frame: a move across it shows nothing, so
    tracks that disagree across the frame both draw it right."""
    world = texture(SIZE[0] + 600, 1, device, 3).expand(-1, -1, SIZE[1])
    frames = torch.stack([world[:, 3 * n:3 * n + SIZE[0]] for n in range(100)])
    path = write_video(frames, tmp_path_factory.mktemp('rows') / 'rows.mkv')
    return episode.probe(path, 0, 10), torch.stack(list(episode.decode(episode.probe(path, 0, 10), device)))


def across(device, speeds):
    """`tracks.estimate` for the pieces of `rows`, in turn: the tilt, moving across the frame at each of `speeds`."""
    given = iter(speeds)

    def estimate(f, candidates=None):
        dx = next(given)
        return [Track(torch.stack([g.translation(-dx * n, -3.0 * n) for n in range(len(f))]).to(device), 'translation',
                      SIZE, 0.9)]
    return estimate


def test_two_pieces_whose_leads_place_the_hand_over_2_px_apart_hold_its_outputs_and_0_5_px_apart_none(
        rows, device, written, monkeypatch, tmp_path):
    """Three pieces of the tilt (cores 0-39, 40-79, 80-99), told it moves across the frame at 0, 5 and 6.25 px a
    frame: the first two place the outputs around frame 40 up to 2 px apart (0.4 of a frame at 5 px), so every one of
    them between source frames, the first piece's last two with them, is written as its nearest frame; the last two,
    0.5 px apart at frame 80, write theirs as made. The record says both."""
    source, frames = rows
    small(monkeypatch, 60, 40, 8)
    monkeypatch.setattr(tracks_, 'estimate', across(device, (0.0, 5.0, 6.25)))
    report, = episode.shots(source, tmp_path, io.FPS_OUT, device)
    assert [p['mode'] for p in report['pieces']] == ['moved'] * 3 and [j['frame'] for j in report['joints']] == [40, 80]
    first, second = report['joints']
    assert first['steps apart'] == 5.0 and first['hand-over apart'] == 2.0 and first['held'] == [38.8, 39.2, 39.6, 40.4]
    assert second['steps apart'] == 1.25 and second['hand-over apart'] == 0.5 and second['held'] == []
    times = render.times(100, FPS, io.FPS_OUT)
    out = dict(zip(times, (image for name in episode.videos(report) for image in written[f'{name}.mp4']), strict=True))
    for t in [t for t in times if 38.5 <= t < 40.5] + [t for t in times if 78.5 <= t < 80.5]:
        source_frame = torch.equal(out[t], frames[render.nearest(t, 100)])
        assert source_frame == (t in first['held'] or t == math.floor(t)), t


@pytest.mark.parametrize('corner', range(4))
def test_a_joint_checks_each_corner_even_when_the_other_three_agree(corner, device):
    """Only one corner moves in track coordinates. At 0.4 of the step its displacement alone exceeds a pixel."""
    corners = g.corners(SIZE, 'cpu').numpy()
    shifted = corners.copy()
    shifted[corner, 0] += 4
    m = torch.eye(3, dtype=torch.float64, device=device).repeat(2, 1, 1)
    fixed = Track(m, 'identity', SIZE, 0.1)
    other = m.clone()
    other[1] = torch.from_numpy(tracks_._from_corners(shifted, corners))
    moving = Track(other, 'homography', SIZE, 0.9)
    assert episode._apart(fixed, 0, moving, 0, 0.4, False) == pytest.approx(1.6)


def stretched(device, stretches):
    """`tracks.estimate` for the pieces of `rows`, in turn: the tilt, the picture also stretched across by each of
    `stretches` a frame from its left edge (paint that changes down the frame only shows neither)."""
    given = iter(stretches)

    def estimate(f, candidates=None):
        s = next(given)
        m = torch.stack([g.translation(0.0, -3.0 * n) for n in range(len(f))])
        m[:, 0, 0] = s ** torch.arange(len(f), dtype=torch.float64)
        return [Track(m.to(device), 'translation' if s == 1 else 'homography', SIZE, 0.9)]
    return estimate


def test_two_pieces_whose_leads_meet_at_some_corners_and_part_over_1_px_at_another_hold_the_hand_over(
        rows, device, written, monkeypatch, tmp_path):
    """review G2: the tilt in three pieces, the later two told the picture also stretches across 1% a frame from its
    left edge: at frame 40 the two leads place the hand-over's outputs together at the left corners and 0.95 to 1.91 px
    apart at the right ones (0.2 and 0.4 of a frame at 1% of 479 px), so every one of them between source frames is
    written as its nearest frame; at frame 80 both stretch alike and none is."""
    source, frames = rows
    small(monkeypatch, 60, 40, 8)
    monkeypatch.setattr(tracks_, 'estimate', stretched(device, (1.0, 1.01, 1.01)))
    report, = episode.shots(source, tmp_path, io.FPS_OUT, device)
    assert [p['mode'] for p in report['pieces']] == ['moved'] * 3 and [j['frame'] for j in report['joints']] == [40, 80]
    first, second = report['joints']
    assert 1.5 < first['hand-over apart'] < 2.5 and first['held'] == [38.8, 39.2, 39.6, 40.4]
    assert second['hand-over apart'] < 0.1 and second['held'] == []
    times = render.times(100, FPS, io.FPS_OUT)
    out = dict(zip(times, (image for name in episode.videos(report) for image in written[f'{name}.mp4']), strict=True))
    for t in [t for t in times if 38.5 <= t < 40.5] + [t for t in times if 78.5 <= t < 80.5]:
        source_frame = torch.equal(out[t], frames[render.nearest(t, 100)])
        assert source_frame == (t in first['held'] or t == math.floor(t)), t


@pytest.fixture(scope='module')
def long_pan(tmp_path_factory, device):
    """The synthetic pan over 500 frames."""
    frames = synth.make('pan', SIZE, 500, 0, device).frames.float() / 65535
    return episode.probe(write_video(frames, tmp_path_factory.mktemp('long') / 'long.mkv'), 0, 30)


def test_a_pan_of_500_frames_in_pieces_shows_around_its_joint_what_one_shot_of_it_shows_within_a_few_codes(
        long_pan, device, written, monkeypatch, tmp_path):
    """In four pieces (cores 0-119, 120-239, 240-359 and 360-499, the last read from frame 336), each tracked on its own
    frames, and as one shot of 500 frames: all move; at each joint the two leads place the hand-over's outputs within a
    tenth of a pixel of each other, so it holds nothing, and around it (frames c - 3 to c + 2) the outputs differ from
    the one shot's over 4 codes on at most 0.1% of the picture (measured 20 Dec 2026: 0.0005 to 0.036 px apart at the
    hand-overs; over 4 codes on at most 0.024% of the picture, the worst pixel 28 codes, where far from any joint, inside
    the cores, one pixel differs by up to 41 codes and frame 72's output by over 4 codes on 0.16%: two fits of the same
    frames, the joint adds nothing)."""
    report, = episode.shots(long_pan, tmp_path, io.FPS_OUT, device)
    pieces = dict(written)
    written.clear()
    monkeypatch.setattr(episode, 'SHOT', 1000)
    whole, = episode.shots(long_pan, tmp_path, io.FPS_OUT, device)
    times = render.times(500, FPS, io.FPS_OUT)
    out = [image for name in episode.videos(report) for image in pieces[f'{name}.mp4']]
    assert [p['mode'] for p in report['pieces']] == ['moved'] * 4 and whole['mode'] == 'moved'
    assert [j['frame'] for j in report['joints']] == [120, 240, 360] and len(out) == len(written['000.mp4']) == len(times)
    for hand in report['joints']:
        c = hand['frame']
        near = [k for k, t in enumerate(times) if c - 3 <= render.nearest(t, 500) <= c + 2]
        codes = [(out[k].float() - written['000.mp4'][k].float()).abs().amax(0) / 257 for k in near]
        assert hand['steps apart'] < cli.OFF and hand['hand-over apart'] < 0.1 and hand['held'] == []
        assert all(float((x > 4).float().mean()) <= 0.001 for x in codes) and max(float(x.max()) for x in codes) > 0


def test_the_record_of_a_shot_in_pieces_has_each_piece_and_each_joint_and_its_video_every_output(
        rows, device, monkeypatch, tmp_path):
    """The tilt in three pieces through the episode's command, each piece holding the output 4.4 frames after its
    first (its own check, stubbed): shots.json keeps per piece its frames, core, mode, why, tracks, what holds still,
    the held outputs in the shot's frames with their reasons (the later two pieces' in their margins, not written), its
    seconds and the card's peak, and per joint its frame, modes, the gaps and what it held; the joined video has every
    output of the range, the held ones their source frames."""
    source, frames = rows
    small(monkeypatch, 60, 40, 8)
    monkeypatch.setattr(io, 'ROOT', tmp_path)
    monkeypatch.setattr(tracks_, 'estimate', across(device, (0.0, 5.0, 6.25)))
    monkeypatch.setattr(cli, '_held', lambda row, policy=None: 'stubbed' if abs(row['t'] - 4.4) < 1e-6 else None)
    summary, folder = episode.convert(source.path, 0, 10.0)
    shot, = json.loads((folder / 'shots.json').read_text())['shots']
    assert summary['modes'] == {'pieces': 1} and summary['errors'] == []
    assert sorted(shot) == ['frames', 'gpu GiB', 'joints', 'mode', 'pieces', 'seconds', 'shot', 'source frames', 'start',
                            'why']
    assert [p['held'] for p in shot['pieces']] == [[4.4], [36.4], [76.4]]
    for p in shot['pieces']:
        assert {'frames', 'core', 'mode', 'why', 'tracks', 'candidates allow', 'holds still', 'made up', 'moved', 'held',
                'held why', 'fell back', 'seconds', 'gpu GiB'} <= set(p) and p['held why'] == ['stubbed']
        assert p['seconds']['total'] > 0 and p['fell back'] is False
        assert p['gpu GiB'] > 0 if device == 'cuda' else p['gpu GiB'] == 0
    assert [sorted(j) for j in shot['joints']] == [['frame', 'hand-over apart', 'held', 'modes', 'steps apart']] * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(folder / 'rows-0000-59.94.mp4'), '-f', 'rawvideo', '-pix_fmt',
                          'yuv420p', '-'], capture_output=True, check=True).stdout
    out = np.frombuffer(raw, np.uint8).reshape(-1, SIZE[0] * SIZE[1] * 3 // 2)[:, :SIZE[0] * SIZE[1]].reshape(-1, *SIZE)
    out = out.astype(float)
    times = render.times(100, FPS, io.FPS_OUT)
    assert len(out) == len(times) == summary['outputs']
    plain = lambda n: io.yuv420(frames[n])[:SIZE[0] * SIZE[1]].view(SIZE).float().cpu().numpy()
    shown = {t: abs(out[k] - plain(render.nearest(t, 100))).mean() for k, t in enumerate(times)}
    assert max(shown[t] for t in (4.4, 38.8, 39.2, 39.6, 40.4)) < 1 < min(shown[t] for t in (18.8, 36.4, 76.4, 79.6))


def test_every_piece_of_a_long_shot_is_converted_under_the_runs_policy(rows, device, written, monkeypatch, tmp_path):
    """review G3: the tilt in three pieces, each holding one output of its core, 12.4 frames after its first (its own
    check, stubbed): under DEFAULT every piece moves holding it; with the fallback at any output held (`held_share` 0)
    every piece falls back to the original and the shot is 'repeat'."""
    source, frames = rows
    small(monkeypatch, 60, 40, 8)
    monkeypatch.setattr(cli, '_held', lambda row, policy=None: 'stubbed' if abs(row['t'] - 12.4) < 1e-6 else None)
    runs = []
    for policy in (None, replace(cli.DEFAULT, held_share=0.0)):
        monkeypatch.setattr(tracks_, 'estimate', across(device, (0.0, 0.0, 0.0)))
        runs += episode.shots(source, tmp_path, io.FPS_OUT, device, policy=policy)
    loose, strict = runs
    assert [p['held'] for p in loose['pieces']] == [p['held'] for p in strict['pieces']] == [[12.4], [44.4], [84.4]]
    assert loose['mode'] == 'pieces' and [(p['mode'], p['fell back']) for p in loose['pieces']] == [('moved', False)] * 3
    assert strict['mode'] == 'repeat' and [(p['mode'], p['fell back']) for p in strict['pieces']] == [('repeat', True)] * 3
    assert all(p['why'][-1].startswith('moved ruled out: ') for p in strict['pieces'])


def test_a_piece_whose_move_is_ruled_out_after_it_wrote_it_writes_its_joints_outputs_as_its_source_frames(
        rows, device, written, monkeypatch, tmp_path):
    """review G5 (the ending of Yani Neko 01 at frame 33668): the tilt in three pieces, the second holding every output
    but those it keeps for its two joints (of frames 40 and 79), so it falls back once its moved attempt has kept them:
    every output of its core, those its joints write too, is its source frame to the bit; the pieces around it write
    theirs moved."""
    source, frames = rows
    small(monkeypatch, 60, 40, 8)
    tilt, piece = across(device, (0.0, 0.0, 0.0)), []
    monkeypatch.setattr(tracks_, 'estimate', lambda f, candidates=None: piece.append(len(f)) or tilt(f, candidates))
    kept = lambda t: render.nearest(32 + t, 100) in (40, 79)
    monkeypatch.setattr(cli, '_held', lambda row, policy=None: 'stubbed' if len(piece) == 2 and not kept(row['t']) else None)
    report, = episode.shots(source, tmp_path, io.FPS_OUT, device)
    assert [(p['mode'], p['fell back']) for p in report['pieces']] == [('moved', False), ('repeat', True), ('moved', False)]
    assert [j['modes'] for j in report['joints']] == [['moved', 'repeat'], ['repeat', 'moved']]
    times = render.times(100, FPS, io.FPS_OUT)
    out = dict(zip(times, (image for name in episode.videos(report) for image in written[f'{name}.mp4']), strict=True))
    for t, image in out.items():
        n = render.nearest(t, 100)
        assert torch.equal(image, frames[n]) == (40 <= n <= 79 or t == math.floor(t)), t


@pytest.mark.parametrize('bounds', [(6, 4, 1), (4, 6, 2)])
def test_the_host_holds_no_more_of_a_long_shot_than_its_pieces_still_to_come_read(pal, device, written, monkeypatch,
                                                                                  tmp_path, bounds):
    """Every decoded frame counted while it lives, the range decoded as it is asked for (no thread ahead): through the
    24 frames of the pan in pieces, never more than SHOT + 1 frames (SHOT and the one that shows the shot is longer)
    nor a piece's PIECE + 2 MARGIN (review G8: the frames no piece reads went only after the next was pulled, one
    more for an instant)."""
    source, frames, estimate = pal
    shot, piece, margin = bounds
    monkeypatch.setattr(tracks_, 'estimate', estimate)
    monkeypatch.setattr(episode, 'ahead', lambda items, depth: (item for item in items))
    small(monkeypatch, *bounds)
    alive, most, decode = [0], [0], episode.decode

    def counted(*args):
        for frame in decode(*args):
            alive[0] += 1
            most[0] = max(most[0], alive[0])
            weakref.finalize(frame, lambda: alive.__setitem__(0, alive[0] - 1))
            yield frame

    monkeypatch.setattr(episode, 'decode', counted)
    reports = list(episode.shots(source, tmp_path, io.FPS_OUT, device))
    assert reports[0]['why'][0] == f'24 frames, over {shot}: in {len(episode.cores(24))} pieces, none moved'
    assert most[0] <= max(shot + 1, piece + 2 * margin), most[0]


def test_the_side_by_side_video_is_an_option_that_changes_nothing_else(source, device, written, monkeypatch, tmp_path):
    monkeypatch.setattr(episode, 'convert_shot', spy)
    list(episode.shots(source, tmp_path, io.FPS_OUT, device, side=True))
    both = dict(written)
    written.clear()
    list(episode.shots(source, tmp_path, io.FPS_OUT, device))
    assert sorted(written) == [f'{s:03d}.mp4' for s in range(4)] and len(both) == 8
    assert all(torch.equal(a, b) for name in written for a, b in zip(written[name], both[name], strict=True))


def test_an_episode_has_no_side_by_side_video_unless_asked(video, monkeypatch, tmp_path):
    monkeypatch.setattr(io, 'ROOT', tmp_path)
    monkeypatch.setattr(episode, 'convert_shot', spy)
    opened, encode = [], io.encode
    monkeypatch.setattr(io, 'encode', lambda frames, path, *args, **kw: opened.append(path.name) or encode(frames, path, *args, **kw))
    summary, folder = episode.convert(video, START, 10.0)
    assert opened == [f'{s:03d}.mp4' for s in range(4)]
    assert sorted(p.name for p in folder.iterdir()) == ['clip-0000-59.94.mp4', 'run.json', 'scan.npz', 'shots.jpg', 'shots.json']
    assert json.loads((folder / 'run.json').read_text())['settings']['side by side'] is False


def test_the_episode_command_converts_every_shot_under_its_policy_and_the_run_keeps_it(video, written, monkeypatch,
                                                                                         tmp_path, capsys):
    """review-land: a policy that is not DEFAULT reaches the shots and the record. Under DEFAULT the fast pan (shot 2)
    converts holding 4 outputs, two of them past its end frames; with the edge from 1 px, the track held at its end
    knots and the fallback at any output held, it holds the 2 inside them and plays as the original."""
    monkeypatch.setattr(io, 'ROOT', tmp_path)
    monkeypatch.setattr(episode, '_mux', lambda videos, source, out: videos[0].parent.mkdir(exist_ok=True))
    episode.main([str(video), '--start', str(START), '--duration', '10', '--edge-depth', '1', '--end-hold', 'on',
                  '--held-share', '0'])
    folder = Path(capsys.readouterr().out.splitlines()[-1])
    policy = replace(cli.DEFAULT, edge_deep=1, ends=True, held_share=0.0)
    assert json.loads((folder / 'run.json').read_text())['settings']['policy'] == cli.written(policy)
    shot = json.loads((folder / 'shots.json').read_text())['shots'][2]
    last = shot['frames'][1] - shot['frames'][0]
    assert shot['mode'] == 'repeat' and shot['fell back'] is True
    assert shot['why'][-1].startswith('moved ruled out: ') and 'between source frames held, over 0%' in shot['why'][-1]
    assert shot['held'] and all(0 < t < last for t in shot['held']) and len(shot['held why']) == len(shot['held'])


def test_a_refused_card_decoder_is_replaced_by_software_with_the_same_frames(source, decoded, device, monkeypatch, capfd):
    capfd.readouterr()
    assert torch.equal(torch.stack(list(episode.decode(source, device))), decoded)
    assert 'software' not in capfd.readouterr().err
    available = torch.cuda.is_available()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    card, real = episode.CARD, subprocess.Popen
    monkeypatch.setattr(episode, 'CARD', ['-hwaccel', 'cuda', '-hwaccel_device', '99', *card[2:]])
    assert torch.equal(torch.stack(list(episode.decode(source, device))), decoded)
    assert f'before frame {source.first},' in capfd.readouterr().err
    monkeypatch.setattr(episode, 'CARD', card)
    size = 5 * decoded[0].numel() * 2

    def interrupted(command, **kwargs):
        if '-hwaccel' not in command:
            return real(command, **kwargs)
        if not available:
            # Supply the same five real pictures on a machine where the card cannot produce the prefix.
            command = command[:command.index('-hwaccel')] + command[command.index('-ss'):]
            command[command.index('-vf') + 1] = episode.COLOUR
        return real(['sh', '-c', f'"$@" | head -c {size}; exit 1', 'sh', *command], **kwargs)

    monkeypatch.setattr(episode.subprocess, 'Popen', interrupted)
    assert torch.equal(torch.stack(list(episode.decode(source, device))), decoded)
    assert f'before frame {source.first + 5},' in capfd.readouterr().err


def fake_decoder(monkeypatch, card, software):
    popen, calls = subprocess.Popen, []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)

    def start(args, **kwargs):
        on_card = '-hwaccel' in args
        data, status = card if on_card else software
        calls.append((on_card, args[args.index('-ss') + 1], args[args.index('-frames:v') + 1]))
        program = f'import sys; sys.stdout.buffer.write({data!r}); sys.exit({status})'
        return popen([sys.executable, '-c', program], **kwargs)

    monkeypatch.setattr(episode.subprocess, 'Popen', start)
    return episode.Source(Path('short.mkv'), 10, 4, Fraction(25), (2, 2), 0), calls


@pytest.mark.parametrize('extra, status', [(b'', 1), (b'x', 0), (b'xx', 1)])
def test_a_failed_or_partial_software_decode_does_not_pass_as_the_end_of_the_file(monkeypatch, extra, status):
    one, two = bytes([1]) * 24, bytes([2]) * 24
    source, calls = fake_decoder(monkeypatch, (one, 1), (two + extra, status))
    frames = episode.ahead(episode.decode(source, None), 2)
    assert [next(frames).numpy().tobytes() for _ in range(2)] == [one, two]
    with pytest.raises(RuntimeError, match='software.*frame 12'):
        next(frames)
    assert calls == [(True, '0.380000', '4'), (False, '0.420000', '3')]


def test_a_partial_frame_from_the_card_is_read_again_and_a_clean_early_end_is_allowed(monkeypatch):
    one, two = bytes([1]) * 24, bytes([2]) * 24
    source, calls = fake_decoder(monkeypatch, (one + b'x', 0), (two, 0))
    assert [f.numpy().tobytes() for f in episode.decode(source, None)] == [one, two]
    assert calls == [(True, '0.380000', '4'), (False, '0.420000', '3')]


def test_a_machine_without_cuda_decodes_in_software_once_without_an_error(monkeypatch, capfd):
    picture = bytes([3]) * 24
    source, calls = fake_decoder(monkeypatch, (b'', 1), (picture, 0))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    assert [f.numpy().tobytes() for f in episode.decode(source, None)] == [picture]
    assert calls == [(False, '0.380000', '4')]
    assert not capfd.readouterr().err


def test_frames_made_small_on_the_card_give_the_cuts_of_ffmpegs_small_frames(device, tmp_path):
    """One decode: full size frames made `SMALL` as the scan reads them, against ffmpeg's area scaler (the second
    decode they replace), over a hard cut, a flash through white and a dissolve."""
    big = (4 * SIZE[0], 4 * SIZE[1])
    a, b, c = (synth.make(scene, big, 20, seed, device).frames.float() / 65535
               for scene, seed in (('pan', 0), ('tilt', 1), ('follow_world', 2)))
    for n, mix in zip((8, 9, 10), (0.6, 1.0, 0.6)):
        a[n] = a[n] * (1 - mix) + mix
    mix = torch.linspace(0, 1, 10, device=device)[1:-1, None, None, None]
    path = write_video(torch.cat([a, b[:12], b[12:] * (1 - mix) + c[:8] * mix, c[8:]]), tmp_path / 'big.mkv')
    source = episode.probe(path, 0, 10)
    h, w = episode.SMALL
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-vf', f'{episode.COLOUR},scale={w}:{h}:flags=area',
                          '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-'], capture_output=True, check=True).stdout
    theirs = torch.from_numpy(np.frombuffer(raw, '<u2').reshape(-1, h, w, 3).transpose(0, 3, 1, 2).copy()).to(device)
    ours = torch.stack([episode._small(f) for f in episode.decode(source, device)])
    found, before = scan(episode.decode(source, device)), scan(theirs)
    assert ours.shape == theirs.shape == (52, 3, h, w) and float((ours.float() - theirs.float()).abs().mean()) < 257
    assert found.cuts == before.cuts == [0, 20] and len(found.pairs) == len(before.pairs) == 51
    assert all(abs(p.unexplained - q.unexplained) < 0.01 and abs(p.tells - q.tells) < 0.01
               for p, q in zip(found.pairs, before.pairs))


def test_a_shot_lost_to_an_error_is_said_at_the_end_of_the_run(monkeypatch, capsys, tmp_path):
    shots = [{'shot': 0, 'why': ['no moving track was found']}, {'shot': 1, 'why': ['error, repeated: OutOfMemoryError: full']},
             {'shot': 2, 'why': ['12.00% of the frame holds still over one moving track', 'layers ruled out: a patch']}]
    assert episode.failed(shots) == [1]
    pieces = {'shot': 3, 'why': ['900 frames, over 360: in 4 pieces, 1 moved'], 'pieces': [shots[0], shots[1]]}
    assert episode.failed(shots + [pieces]) == [1, 3]
    summary = {'modes': {'repeat': 3}, 'seconds': {}, 'errors': episode.failed(shots)}
    monkeypatch.setattr(episode, 'convert', lambda *a: (summary, tmp_path))
    episode.main(['video.mkv'])
    assert 'REPEATED AFTER AN ERROR' in capsys.readouterr().err and '[1]' in str(summary['errors'])
    monkeypatch.setattr(episode, 'convert', lambda *a: (summary | {'errors': []}, tmp_path))
    episode.main(['video.mkv'])
    assert capsys.readouterr().err == ''


FONT = bytes(range(256)) * 9
EVENTS = ((0.1, 0.4, 'gone'), (0.3, 1.2, 'across the start'), (1.0, 2.0, r'{\b1\c&H0000FF&}a styled sign'),
          (3.2, 3.6, 'across the end'), (3.6, 4.0, 'after the end'))
SHOWN = [r'Dialogue: 0,0:00:00.00,0:00:00.70,Default,,0,0,0,,across the start',
         r'Dialogue: 0,0:00:00.50,0:00:01.50,Default,,0,0,0,,{\b1\c&H0000FF&}a styled sign',
         r'Dialogue: 0,0:00:02.70,0:00:03.10,Default,,0,0,0,,across the end']
STYLE = 'Style: Default,Test Sans,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1'


@pytest.fixture(scope='module')
def rich(video):
    """The clip with a second sound track in a codec an mp4 does not take (WavPack), two ASS tracks with a styled
    line (one forced, one with no mark), a font attachment, two chapters and a title; and the same file with its clock
    1 s late, chapters with it."""
    d = video.parent
    (d / 'events.ass').write_text(
        f'[Script Info]\nScriptType: v4.00+\nPlayResX: 480\nPlayResY: 270\n\n[V4+ Styles]\nFormat: Name, Fontname, '
        'Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, '
        'ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n'
        f'{STYLE}\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n'
        + ''.join(f'Dialogue: 0,0:00:{a:05.2f},0:00:{b:05.2f},Default,,0,0,0,,{text}\n' for a, b, text in EVENTS))
    (d / 'Test.ttf').write_bytes(FONT)
    for name, late in (('rich', 0), ('late', 1000)):
        (d / f'{name}.txt').write_text(';FFMETADATA1\ntitle=a clip\n' + ''.join(
            f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={a + late}\nEND={b + late}\ntitle={t}\n' for t, a, b in (('one', 0, 1000), ('two', 1000, 6000))))
    marks = ['-disposition:s:0', 'forced', '-disposition:s:1', '0']
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(video), '-f', 'lavfi', '-i', 'sine=f=440:r=44100:d=4', '-i',
                    str(d / 'events.ass'), '-i', str(d / 'rich.txt'), '-map', '0:v', '-map', '0:a', '-map', '1:a', '-map', '2:s',
                    '-map', '2:s', '-map_metadata', '3', '-map_chapters', '3', '-c', 'copy', '-c:a:1', 'wavpack',
                    '-metadata:s:a:0', 'language=jpn', '-metadata:s:a:1', 'language=eng', '-metadata:s:a:1', 'title=commentary',
                    '-metadata:s:s:0', 'language=eng', '-metadata:s:s:0', 'title=Signs', '-metadata:s:s:1', 'language=enm',
                    '-metadata:s:s:1', 'title=Full', '-disposition:a:0', 'default', '-disposition:a:1', '0', '-attach',
                    str(d / 'Test.ttf'), '-metadata:s:t', 'mimetype=font/ttf', *marks, str(d / 'rich.mkv')], check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(d / 'rich.mkv'), '-i', str(d / 'late.txt'), '-map', '0',
                    '-map_metadata', '1', '-map_chapters', '1', '-c', 'copy', '-output_ts_offset', '1', *marks,
                    str(d / 'late.mkv')], check=True)
    return d / 'rich.mkv', d / 'late.mkv'


def packets(path, stream):
    """(time in seconds, hash) of every packet of `stream`, in the file's order, as a stream copy reads them."""
    out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-map', f'0:{stream}', '-c', 'copy', '-f', 'framemd5',
                          '-'], capture_output=True, text=True, check=True).stdout.splitlines()
    base = Fraction(next(line for line in out if line.startswith('#tb')).split(':')[1].strip())
    return [(float(int(f[2]) * base), f[5].strip()) for f in (line.split(',') for line in out if not line.startswith('#'))]


def held(path):
    """What a file holds: per stream its type, codec, language, title and marks; its attachments' names and bytes'
    hashes; its chapters and title; per subtitle track its styles and events; per stream its packets."""
    info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_chapters', '-show_format',
                                      '-show_data_hash', 'SHA256', '-of', 'json', str(path)],
                                     capture_output=True, text=True, check=True).stdout)
    tag = lambda s, k: s.get('tags', {}).get(k)
    kinds = [s['codec_type'] for s in info['streams']]
    text = lambda k: subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-map', f'0:s:{k}', '-c:s', 'ass', '-f', 'ass',
                                     '-'], capture_output=True, text=True, check=True).stdout.splitlines()
    return {
        'streams': [(s['codec_type'], s.get('codec_name'), tag(s, 'language'), tag(s, 'title'), s['disposition']['default'],
                     s['disposition']['forced']) for s in info['streams'] if s['codec_type'] != 'attachment'],
        'attachments': [(tag(s, 'filename'), tag(s, 'mimetype'), s['extradata_hash']) for s in info['streams']
                        if s['codec_type'] == 'attachment'],
        'chapters': [(c['tags']['title'], float(c['start_time']), float(c['end_time'])) for c in info['chapters']],
        'title': info['format'].get('tags', {}).get('title'),
        'events': [[line for line in text(k) if line.startswith(('Style:', 'Dialogue:'))] for k in range(kinds.count('subtitle'))],
        'packets': {f'{kind}:{k}': packets(path, f'{kind[0]}:{k}') for kind in ('video', 'audio', 'subtitle')
                    for k in range(kinds.count(kind))},
    }


@pytest.fixture(scope='module')
def completed(rich, tmp_path_factory):
    """One run with the complete file on the rich clip, the converter replaced by `spy`: the summary, the folder, the
    parts its mp4 was joined from (copied as `_mux` got them) and the mp4's hash when the complete file was begun."""
    parts, begun = tmp_path_factory.mktemp('parts'), []
    mux, write = episode._mux, episode.write_complete

    def kept(videos, source, out):
        for video in videos:
            shutil.copy(video, parts)
        return mux(videos, source, out)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(io, 'ROOT', tmp_path_factory.mktemp('root'))
        patch.setattr(episode, 'convert_shot', spy)
        patch.setattr(episode, '_mux', kept)
        patch.setattr(episode, 'write_complete', lambda video, *a: begun.append(hashlib.sha256(video.read_bytes()).digest()) or write(video, *a))
        summary, folder = episode.convert(rich[0], START, 10.0, complete=True)
    return summary, folder, parts, begun


def test_the_complete_file_holds_the_mp4s_picture_and_the_sources_sound_subtitles_fonts_and_chapters(completed, rich, tmp_path):
    summary, folder, parts, begun = completed
    mp4, mkv = folder / 'rich-0000-59.94.mp4', folder / 'rich-0000-59.94.mkv'
    assert sorted(p.name for p in folder.iterdir()) == [mkv.name, mp4.name, 'run.json', 'scan.npz', 'shots.jpg', 'shots.json']
    start, length = float(LEAD / FPS), float(summary['frames'] / FPS)
    got = held(mkv)
    assert got['streams'] == [('video', 'h264', None, None, 1, 0), ('audio', 'opus', 'jpn', None, 1, 0),
                              ('audio', 'wavpack', 'eng', 'commentary', 0, 0), ('subtitle', 'ass', 'eng', 'Signs', 0, 1),
                              ('subtitle', 'ass', 'enm', 'Full', 0, 0)]
    assert got['attachments'] == [('Test.ttf', 'font/ttf', f'SHA256:{hashlib.sha256(FONT).hexdigest()}')]
    assert got['title'] == 'a clip' and [c[0] for c in got['chapters']] == ['one', 'two']
    assert np.allclose([c[1:] for c in got['chapters']], [(0, 1 - start), (1 - start, length)], atol=1e-3)
    assert got['events'] == [[STYLE, *SHOWN]] * 2
    picture, theirs = got['packets']['video:0'], packets(mp4, 'v:0')
    assert [h for _, h in picture] == [h for _, h in theirs] and min(picture)[0] == 0
    assert np.allclose([t for t, _ in picture], [t for t, _ in theirs], atol=5e-4 + 1e-6)
    for k in range(2):
        sound, source = got['packets'][f'audio:{k}'], [(t - start, h) for t, h in packets(rich[0], f'a:{k}') if start <= t < start + length]
        assert [h for _, h in sound] == [h for _, h in source] and 0 <= sound[0][0] < 0.025
        assert np.allclose([t for t, _ in sound], [t for t, _ in source], atol=1e-3)
    assert begun == [hashlib.sha256(mp4.read_bytes()).digest()]
    copies = [Path(shutil.copy(p, tmp_path)) for p in sorted(parts.iterdir())]
    episode._mux(copies, episode.probe(rich[0], START, 10.0)._replace(count=summary['frames']), tmp_path / 'again.mp4')
    assert (tmp_path / 'again.mp4').read_bytes() == mp4.read_bytes()
    assert json.loads((folder / 'shots.json').read_text())['seconds']['complete'] == summary['seconds']['complete'] < 30


def test_a_source_whose_clock_starts_late_gives_the_same_complete_file(completed, rich, tmp_path):
    summary, folder, _, _ = completed
    late = episode.probe(rich[1], START, 10.0)._replace(count=summary['frames'])
    episode.write_complete(folder / 'rich-0000-59.94.mp4', late, tmp_path / 'late.mkv')
    assert held(tmp_path / 'late.mkv') == held(folder / 'rich-0000-59.94.mkv')


@pytest.mark.parametrize('kind', ['bare', 'text', 'odd'])
def test_a_source_with_less_or_other_forms_is_completed_right_or_not_at_all(completed, rich, tmp_path, kind):
    """No subtitle, chapter or attachment and no sound track marked default, from the file's start (the sound's first
    packet, before 0, is kept); an mp4 with its subtitles as mov_text (Matroska takes none: they become ASS; its sound
    is read from a key frame before the start); a mov whose sound Matroska does not take (refused in one line, nothing
    left behind)."""
    _, folder, _, _ = completed
    made = {'bare': ['-map', '0:a', '-map_chapters', '-1', '-c', 'copy', '-disposition:a:0', '0'],
            'text': ['-map', '0:a:0', '-map', '0:s:0', '-c', 'copy', '-c:a', 'aac', '-c:s', 'mov_text'],
            'odd': ['-map', '0:a:0', '-map', '0:s:0', '-c', 'copy', '-c:a', 'adpcm_ima_qt', '-c:s', 'mov_text']}[kind]
    path = tmp_path / {'bare': 'bare.mkv', 'text': 'text.mp4', 'odd': 'odd.mov'}[kind]
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(rich[0]), '-map', '0:v', *made, str(path)], check=True)
    source, out = episode.probe(path, 0 if kind == 'bare' else START, 10.0), tmp_path / 'made' / 'clip.mkv'
    source = source._replace(count=81 - source.first)
    out.parent.mkdir()
    if kind == 'odd':
        with pytest.raises(RuntimeError, match='.') as error:
            episode.write_complete(folder / 'rich-0000-59.94.mp4', source, out)
        assert '\n' not in str(error.value) and list(out.parent.iterdir()) == []
        return
    episode.write_complete(folder / 'rich-0000-59.94.mp4', source, out)
    got, start, length = held(out), episode._time(source, source.first), float(source.count / FPS)
    for k in range(2 if kind == 'bare' else 1):
        copied = [(t - start, h) for t, h in packets(path, f'a:{k}') if (start <= t or not start) and t < start + length]
        assert [h for _, h in got['packets'][f'audio:{k}']] == [h for _, h in copied]
        assert np.allclose([t for t, _ in got['packets'][f'audio:{k}']], [t for t, _ in copied], atol=1e-3)
    assert min(got['packets']['video:0'])[0] == 0
    if kind == 'bare':
        assert got['packets']['audio:0'][0][0] < 0
        assert got['streams'] == [('video', 'h264', None, None, 1, 0), ('audio', 'opus', 'jpn', None, 0, 0),
                                  ('audio', 'wavpack', 'eng', 'commentary', 0, 0)]
        assert got['chapters'] == got['attachments'] == got['events'] == []
    else:
        assert [s[:3] for s in got['streams']] == [('video', 'h264', None), ('audio', 'aac', 'jpn'), ('subtitle', 'ass', 'eng')]
        assert [line.split(',', 3)[1:3] + [re.sub(r'{[^}]*}', '', line.split(',,')[-1])] for line in got['events'][0][1:]] == [
            ['0:00:00.00', '0:00:00.50', 'across the start'], ['0:00:00.50', '0:00:01.50', 'a styled sign'],
            ['0:00:02.70', '0:00:03.10', 'across the end']]


def test_the_complete_file_is_an_option_that_changes_nothing_else(video, written, monkeypatch, tmp_path, capsys):
    """With it and without: the same frames handed to the writers and the same join; with it, the complete file is
    begun once the mp4 and shots.json are on disk, and one that fails says so in one line and ends nothing."""
    monkeypatch.setattr(io, 'ROOT', tmp_path)
    monkeypatch.setattr(episode, 'convert_shot', spy)
    joined, begun, runs = [], [], []

    def mux(videos, source, out):
        videos[0].parent.mkdir(exist_ok=True)
        out.write_bytes(b'the mp4')
        joined.append(([v.name for v in videos], source, out.name))

    def refused(video, source, out):
        begun.append((video.read_bytes(), json.loads((video.parent / 'shots.json').read_text())['frames'], source, out.name))
        raise RuntimeError('a codec Matroska does not take')

    monkeypatch.setattr(episode, '_mux', mux)
    monkeypatch.setattr(episode, 'write_complete', refused)
    for complete in (False, True):
        written.clear()
        summary, folder = episode.convert(video, START, 10.0, complete=complete)
        runs.append((dict(written), summary, json.loads((folder / 'run.json').read_text())['settings'],
                     json.loads((folder / 'shots.json').read_text()), len(begun)))
    (frames, off, before, _, none), (also, on, after, saved, once) = runs
    assert sorted(frames) == sorted(also) == [f'{s:03d}.mp4' for s in range(4)]
    assert all(torch.equal(a, b) for name in frames for a, b in zip(frames[name], also[name], strict=True))
    assert joined[0] == joined[1] and (none, once) == (0, 1)
    assert begun[0][:2] == (b'the mp4', off['frames']) and begun[0][2:] == (joined[1][1], 'clip-0000-59.94.mkv')
    kept = lambda s: {k: v for k, v in s.items() if k not in ('seconds', 'shots')} | {
        'shots': [{k: v for k, v in shot.items() if k not in ('seconds', 'gpu GiB')} for shot in s['shots']]}
    assert kept(on) == kept(off) and set(on['seconds']) - set(off['seconds']) == {'complete'} == set(saved['seconds']) - set(off['seconds'])
    assert {**before, 'complete': True} == after and before['complete'] is False
    assert capsys.readouterr().err.splitlines() == ['the complete file was not written: a codec Matroska does not take']


def test_the_complete_file_of_a_run_already_made_needs_no_conversion(completed, monkeypatch, tmp_path, capsys):
    _, folder, _, _ = completed
    listing = sorted(p.name for p in folder.iterdir())
    monkeypatch.setattr(io, 'ROOT', tmp_path)
    monkeypatch.setattr(episode, 'convert', lambda *a: pytest.fail('converted again'))
    episode.main([str(folder)])
    said = capsys.readouterr().out.splitlines()
    made = Path(said[-1])
    assert made.parent == tmp_path / 'out' and sorted(p.name for p in made.iterdir()) == ['rich-0000-59.94.mkv', 'run.json']
    assert json.loads((made / 'run.json').read_text())['settings']['from'] == str(folder) and json.loads(said[-2])['complete'] < 30
    assert held(made / 'rich-0000-59.94.mkv') == held(folder / 'rich-0000-59.94.mkv')
    assert sorted(p.name for p in folder.iterdir()) == listing


def test_the_complete_file_keeps_each_line_beside_its_picture_so_a_player_that_seeks_shows_it(tmp_path):
    """A source with a font and subtitle lines 25 s apart: left to its own interleaving, ffmpeg wrote such a line up to
    48 s before the picture of its time (the attachment among the tracks is what makes it), and a player that seeks
    between them does not show it."""
    events, font = tmp_path / 'sparse.ass', tmp_path / 'Test.ttf'
    events.write_text('[Script Info]\nScriptType: v4.00+\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, '
                      'MarginV, Effect, Text\n' + ''.join(f'Dialogue: 0,0:00:{a:02d}.00,0:00:{a + 2:02d}.00,Default,,0,0,0,,line\n'
                                                         for a in (5, 30, 55)))
    font.write_bytes(FONT)
    source, picture, out = tmp_path / 'sparse.mkv', tmp_path / 'sparse.mp4', tmp_path / 'complete.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=s=64x64:r=24000/1001:d=60', '-f', 'lavfi', '-i',
                    'sine=d=60', '-i', str(events), '-map', '0', '-map', '1', '-map', '2', '-c:v', 'libx264', '-preset', 'ultrafast',
                    '-threads', '2', '-c:a', 'libopus', '-c:s', 'copy', '-attach', str(font), '-metadata:s:t', 'mimetype=font/ttf',
                    str(source)], check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=s=64x64:r=60000/1001:d=59', '-c:v', 'libx264',
                    '-threads', '2', '-movflags', '+faststart', str(picture)], check=True)
    episode.write_complete(picture, episode.probe(source, 0, 60.0), out)
    rows = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'packet=pos,pts_time', '-of', 'csv=p=0', str(out)],
                          capture_output=True, text=True, check=True).stdout.split()
    times = [t for _, t in sorted((int(p), float(t)) for t, p in (row.strip(',').split(',')[:2] for row in rows))]
    assert len(times) > 4000 and max(w - t for w, t in zip(itertools.accumulate(times, max), times)) < 0.5


def test_the_complete_file_bears_its_name_only_once_it_is_whole(completed, rich, monkeypatch, tmp_path):
    """A run stopped while ffmpeg writes must leave no file that looks like a complete one."""
    _, folder, _, _ = completed
    out, run, early = tmp_path / 'clip.mkv', subprocess.run, []
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: [run(*a, **kw), early.append(out.exists())][0])
    episode.write_complete(folder / 'rich-0000-59.94.mp4', episode.probe(rich[0], START, 10.0)._replace(count=81 - LEAD), out)
    assert early and not any(early) and out.exists()


def test_the_complete_file_is_written_as_it_is_read_never_held_in_memory(monkeypatch, tmp_path):
    """A source with a font and 128 MiB of sound. A font mapped from the sound's own input never gets a packet, so ffmpeg
    reads that whole input before any picture: written in strict order of time (which keeps the lines by their
    pictures) the sound was held in memory, and so was all that follows a subtitle track's last line: 1.8 GiB on an
    episode with one line. The peak is the kernel's, of ffmpeg alone (a child of this process inherits its size)."""
    font, source, picture, out = (tmp_path / name for name in ('Test.ttf', 'fat.mkv', 'fat.mp4', 'complete.mkv'))
    font.write_bytes(FONT)
    made = ['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i']
    subprocess.run([*made, 'testsrc2=s=64x64:r=24000/1001:d=22', '-f', 'lavfi', '-i', 'anullsrc=r=192000:cl=7.1:d=22', '-c:v',
                    'libx264', '-preset', 'ultrafast', '-threads', '2', '-c:a', 'pcm_s32le', '-attach', str(font),
                    '-metadata:s:t', 'mimetype=font/ttf', str(source)], check=True)
    subprocess.run([*made, 'testsrc2=s=64x64:r=60000/1001:d=22', '-c:v', 'libx264', '-preset', 'ultrafast', '-threads', '2',
                    str(picture)], check=True)
    weighed = ('import resource, subprocess, sys\ncode = subprocess.run(sys.argv[2:]).returncode\n'
               'open(sys.argv[1], "w").write(str(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))\nsys.exit(code)')
    run = subprocess.run
    monkeypatch.setattr(subprocess, 'run', lambda command, **kw: run(
        [sys.executable, '-c', weighed, str(tmp_path / 'peak'), *command] if command[0] == 'ffmpeg' else command, **kw))
    episode.write_complete(picture, episode.probe(source, 0, 22.0), out)
    peak = int((tmp_path / 'peak').read_text()) * (1 if sys.platform == 'darwin' else 1024)
    assert peak < 2 ** 27 < source.stat().st_size < out.stat().st_size


def test_the_command_asks_for_the_complete_file_only_with_its_option(monkeypatch, tmp_path):
    asked = []
    policies = []
    monkeypatch.setattr(episode, 'convert', lambda *a, policy=None: asked.append(a[-1]) or policies.append(policy) or (
        {'modes': {}, 'seconds': {}, 'errors': []}, tmp_path))
    episode.main(['video.mkv'])
    episode.main(['video.mkv', '--complete'])
    assert asked == [False, True] and policies == [None, None]
    episode.main(['video.mkv', '--today', '--fault', 'blob=skip'])
    assert policies[-1] == replace(cli.TODAY, blob='skip')
