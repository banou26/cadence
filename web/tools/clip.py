"""Video for the browser tests, made with ffmpeg and ffprobe only (plain python3, no numpy, no card).

  clip.py episode <video> <out> --name <name> --frames <n>   the first n packets of the video stream, as an Annex B
                                                              elementary stream <name>.es and its index <name>.json
  clip.py refs <video> <out> --name <name> --at 0,180,...     the reference's frames n, decoded in software as
                                                              episode.decode does: <name>-<n>.rgb48 (rgb48le) and
                                                              <name>-<n>.yuv (yuv420p10le), with <name>-refs.json
  clip.py synth <out>                                         two 48 frame clips of ramps and gamut patches (nobody's
                                                              content), HEVC Main 10 and H.264 High, each with its .es,
                                                              its .json and its refs at frames 0, 1, 24 and 47
  clip.py thumbs <video> <out> --name <name> --frames <n>     the ground truth of which picture a frame is: every frame
                                                              decoded in software as episode.decode does, its Y plane at
                                                              every 4th row and column from (2, 2) (480 x 270 codes,
                                                              uint16 little endian, in presentation order), <name>.thumbs
                                                              and <name>-thumbs.json

The index lists every access unit in decode order: its offset and size in the .es, whether it is a key frame, and n,
the frame it shows (its presentation time in source frames), which the page uses as the chunk's timestamp.
"""
import json
import subprocess
import sys
from array import array
from fractions import Fraction
from pathlib import Path

COLOUR = 'scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd:in_chroma_loc=center'
W, H = 1920, 1080


def probe(args: list[str]) -> list[dict]:
    out = subprocess.run(['ffprobe', '-v', 'error', *args, '-of', 'json'], capture_output=True, text=True, check=True)
    return json.loads(out.stdout).get('packets', [])


def stream(video: str) -> dict:
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=codec_name,profile,level,pix_fmt,color_range,color_space,chroma_location,r_frame_rate,width,height',
                          '-of', 'json', video], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)['streams'][0]


def episode(video: str, out: Path, name: str, frames: int) -> dict:
    info = stream(video)
    codec = info['codec_name']
    es = out / f'{name}.es'
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-i', video, '-map', '0:v:0', '-frames:v', str(frames),
                    '-c:v', 'copy', '-bsf:v', f'{codec}_mp4toannexb', '-f', codec, str(es)], check=True)
    rate = Fraction(info['r_frame_rate'])
    timed = probe(['-select_streams', 'v:0', '-show_entries', 'packet=pts_time,flags', '-read_intervals', f'%+#{frames}', video])
    placed = probe(['-f', codec, '-show_entries', 'packet=pos,size', str(es)])
    if len(timed) != frames or len(placed) != frames:
        raise SystemExit(f'{len(timed)} timed packets and {len(placed)} in the stream, {frames} asked')
    units = [{'offset': int(p['pos']), 'size': int(p['size']), 'key': 'K' in t['flags'],
              'n': round(Fraction(t['pts_time']) * rate)} for t, p in zip(timed, placed)]
    index = {'codec': codec, 'stream': info, 'bytes': es.stat().st_size, 'units': units}
    (out / f'{name}.json').write_text(json.dumps(index))
    return index


def refs(video: str, out: Path, name: str, at: list[int], rate: Fraction = Fraction(24000, 1001)) -> None:
    common = ['-map', '0:v:0', '-frames:v', '1', '-fps_mode', 'passthrough', '-enc_time_base', 'demux']
    for n in at:
        t = max(float(Fraction(n) / rate - Fraction(1, 2) / rate), 0.0)
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-threads', '2', '-ss', f'{t:.6f}', '-i', video,
                        *common, '-vf', COLOUR, '-f', 'rawvideo', '-pix_fmt', 'rgb48le', str(out / f'{name}-{n}.rgb48'),
                        *common, '-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', str(out / f'{name}-{n}.yuv')], check=True)
    (out / f'{name}-refs.json').write_text(json.dumps({'video': Path(video).name, 'at': at, 'width': W, 'height': H,
                                                       'rgb': 'rgb48le', 'yuv': 'yuv420p10le', 'filter': COLOUR}))


# BT.709 limited range codes at 10 bits of eight colours at the gamut's edge, and two outside it
PATCHES = [(940, 512, 512), (64, 512, 512), (250, 409, 960), (691, 167, 105), (127, 960, 471), (877, 64, 553),
           (314, 855, 919), (754, 615, 64), (940, 960, 960), (64, 64, 64)]


def synth_frame(k: int) -> bytes:
    y, u, v = array('H'), array('H'), array('H')
    ramp = array('H', (min(64 + x * 877 // W, 940) for x in range(W)))
    for _ in range(360):
        y.extend(ramp)
    y.extend(array('H', [502]) * (W * 360))
    for row in range(720, H):
        line = array('H', (PATCHES[min(x * len(PATCHES) // W, len(PATCHES) - 1)][0] for x in range(W)))
        if 1040 <= row < 1072:
            for x in range(16 * k, 16 * k + 32):
                line[x] = 940
        y.extend(line)
    cw, ch = W // 2, H // 2
    cramp = array('H', (64 + x * 897 // cw for x in range(cw)))
    flat = array('H', [512]) * cw
    for row in range(ch):
        if row < 180:
            u.extend(flat), v.extend(flat)
        elif row < 270:
            u.extend(cramp), v.extend(flat)
        elif row < 360:
            u.extend(flat), v.extend(cramp)
        else:
            u.extend(array('H', (PATCHES[min(2 * x * len(PATCHES) // W, len(PATCHES) - 1)][1] for x in range(cw))))
            v.extend(array('H', (PATCHES[min(2 * x * len(PATCHES) // W, len(PATCHES) - 1)][2] for x in range(cw))))
    return y.tobytes() + u.tobytes() + v.tobytes()


def synth(out: Path) -> None:
    raw = out / 'synth.yuv'
    with raw.open('wb') as f:
        for k in range(48):
            f.write(synth_frame(k))
    tags = ['-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']
    source = ['-f', 'rawvideo', '-pix_fmt', 'yuv420p10le', '-s', f'{W}x{H}', '-r', '24000/1001', '-i', str(raw)]
    clips = {
        'synth-hevc10': ['-c:v', 'libx265', '-preset', 'medium', '-x265-params', 'qp=4:keyint=24:log-level=error',
                         '-pix_fmt', 'yuv420p10le', '-profile:v', 'main10'],
        'synth-h264': ['-c:v', 'libx264', '-preset', 'medium', '-qp', '4', '-g', '24', '-pix_fmt', 'yuv420p',
                       '-profile:v', 'high'],
    }
    for name, codec in clips.items():
        mkv = out / f'{name}.mkv'
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', *source, *codec, *tags, str(mkv)], check=True)
        episode(str(mkv), out, name, 48)
        refs(str(mkv), out, name, [0, 1, 24, 47])
    raw.unlink()


STEP, AT = 4, 2


def thumbs(video: str, out: Path, name: str, frames: int) -> dict:
    """Frame k of the file is the k-th picture in presentation order, which is source frame k when the index's n run
    0 .. frames - 1 (checked by the page against the index)."""
    info = stream(video)
    bits = 10 if '10' in info['pix_fmt'] else 8
    fmt, size = ('gray10le', 2) if bits == 10 else ('gray', 1)
    ffmpeg = subprocess.Popen(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '4', '-i', video, '-map', '0:v:0',
                               '-frames:v', str(frames), '-fps_mode', 'passthrough', '-enc_time_base', 'demux',
                               '-vf', 'extractplanes=y', '-f', 'rawvideo', '-pix_fmt', fmt, '-'], stdout=subprocess.PIPE)
    count = 0
    with (out / f'{name}.thumbs').open('wb') as f:
        while True:
            raw = ffmpeg.stdout.read(W * H * size)
            if len(raw) < W * H * size:
                break
            plane = memoryview(raw).cast('H') if size == 2 else memoryview(raw)
            thumb = array('H')
            for row in range(AT, H, STEP):
                thumb.extend(plane[row * W + AT:(row + 1) * W:STEP])
            f.write(thumb.tobytes())
            count += 1
    if ffmpeg.wait() != 0 or count != frames:
        raise SystemExit(f'thumbs: {count} frames of {frames}, ffmpeg {ffmpeg.returncode}')
    meta = {'video': Path(video).name, 'frames': count, 'bits': bits, 'step': STEP, 'at': AT,
            'width': len(range(AT, W, STEP)), 'height': len(range(AT, H, STEP)), 'type': 'uint16le'}
    (out / f'{name}-thumbs.json').write_text(json.dumps(meta))
    return meta


def main() -> None:
    mode, rest = sys.argv[1], sys.argv[2:]

    def option(key: str) -> str:
        return rest[rest.index(key) + 1]

    if mode == 'episode':
        out = Path(rest[1])
        out.mkdir(parents=True, exist_ok=True)
        index = episode(rest[0], out, option('--name'), int(option('--frames')))
        print(len(index['units']), 'units,', index['bytes'], 'bytes,', sum(u['key'] for u in index['units']), 'key')
    elif mode == 'refs':
        out = Path(rest[1])
        out.mkdir(parents=True, exist_ok=True)
        refs(rest[0], out, option('--name'), [int(x) for x in option('--at').split(',')])
    elif mode == 'thumbs':
        out = Path(rest[1])
        out.mkdir(parents=True, exist_ok=True)
        print(thumbs(rest[0], out, option('--name'), int(option('--frames'))))
    elif mode == 'synth':
        out = Path(rest[0])
        out.mkdir(parents=True, exist_ok=True)
        synth(out)
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
