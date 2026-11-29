#!/usr/bin/env python3
"""The golden sound of an episode (sound1): what ffmpeg demuxes and decodes of its default audio track, for the tab's
own demux and decode to be held to. Writes into <out>/sound/:

  <name>-packets.bin   every packet's payload of the track, in order, as ffmpeg's Matroska demuxer gives it
  <name>.json          the track (codec, rate, channels, the codec private bytes), each packet's size and time (ms),
                       and each decoded frame's sample count (the first's after the codec's delay is dropped)
  <name>.f32           the whole track decoded from its start, interleaved float32 little endian: Opus by libopus (the
                       decoder Chrome uses), the rest by ffmpeg's own decoders, in float

usage: tools/sound.py <video> <out> <name>     (run under the memory cap; it never writes beside the video)
"""

import json
import subprocess
import sys
from pathlib import Path


def run(args: list[str]) -> bytes:
    return subprocess.run(args, check=True, capture_output=True).stdout


def main(video: str, out: str, name: str) -> None:
    folder = Path(out) / 'sound'
    folder.mkdir(parents=True, exist_ok=True)
    stream = json.loads(run(['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_streams', '-show_data', '-of', 'json', video]))['streams'][0]
    extra = run(['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'stream=extradata', '-show_data', '-of', 'default=nw=1', video]).decode()
    packets = json.loads(run(['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'packet=pts,size', '-of', 'json', video]))['packets']
    codec = stream['codec_name']
    decoder = ['-request_sample_fmt', 'flt', '-c:a', 'libopus'] if codec == 'opus' else []
    frames = json.loads(run(['ffprobe', '-v', 'error', *decoder, '-select_streams', 'a:0', '-show_entries', 'frame=nb_samples', '-of', 'json', video]))['frames']
    with open(folder / f'{name}-packets.bin', 'wb') as f:
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', video, '-map', '0:a:0', '-c', 'copy', '-f', 'data', '-'], check=True, stdout=f)
    with open(folder / f'{name}.f32', 'wb') as f:
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', *decoder, '-i', video, '-map', '0:a:0', '-c:a', 'pcm_f32le', '-f', 'f32le', '-'], check=True, stdout=f)
    total = sum(int(x['nb_samples']) for x in frames)
    size = (folder / f'{name}.f32').stat().st_size
    channels = int(stream['channels'])
    if size != total * channels * 4:
        raise SystemExit(f'{name}: the decode holds {size} bytes, the frames count {total} samples of {channels} channels')
    meta = {
        'video': Path(video).name, 'codec': codec, 'profile': stream.get('profile'), 'rate': int(stream['sample_rate']), 'channels': channels,
        'extradata': extra.strip(), 'decoder': 'libopus' if codec == 'opus' else codec,
        'sizes': [int(x['size']) for x in packets], 'pts': [int(x['pts']) for x in packets], 'frames': [int(x['nb_samples']) for x in frames],
        'samples': total,
    }
    (folder / f'{name}.json').write_text(json.dumps(meta))
    print(f'{name}: {codec} {meta["rate"]} Hz {channels} ch, {len(packets)} packets, {len(frames)} frames, {total} samples')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
