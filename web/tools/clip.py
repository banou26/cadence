"""Video for the browser tests, made with ffmpeg and ffprobe only (plain python3, no numpy, no card).

  clip.py episode <video> <out> --name <name> --frames <n>   the first n packets of the video stream, as an Annex B
                                                              elementary stream <name>.es and its index <name>.json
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
    elif mode == 'thumbs':
        out = Path(rest[1])
        out.mkdir(parents=True, exist_ok=True)
        print(thumbs(rest[0], out, option('--name'), int(option('--frames'))))
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
