# Optional video decoder

The host can supply a WebAssembly decoder to read the original colour planes of
8-bit H.264 and 8-bit or 10-bit HEVC. It has no file reader or audio path.
For H.264 through 2,073,600 pixels Cadence tries WebCodecs first. Larger
pictures can slow audio playback when the browser decodes both streams,
so Cadence prefers the separate decoder there when available.

The host must be able to play the original video. The decoder accepts limited-range
4:2:0 SDR video at the track's resolution, including BT.601 and BT.709. The worker
passes the visible dimensions before decoding. A mismatch or a change in dimensions
ends the run. A decoded picture must fit in 128 MiB. The WebAssembly memory limit is
1 GiB per decoder, including reference pictures. The module grows memory on demand.

When upgrading the worker, rebuild and replace the decoder as well. An older binary
without the `dimensions` export can only decode 1920 by 1080 for Cadence.

## Build

Install the [WASI SDK](https://github.com/WebAssembly/wasi-sdk/releases/tag/wasi-sdk-27) and set
`WASI_SDK_PATH` to the extracted SDK directory. From `web/` run

```sh
mkdir -p ../out/decoder
bash decoder/build.sh ../out/decoder/cadence-video.wasm
CADENCE_DECODER="$PWD/../out/decoder/cadence-video.wasm" npm test -- tests/stream/decoder.test.ts --no-file-parallelism
```

The script builds the H.264 and HEVC decoders from [FFmpeg 7.1.3](https://ffmpeg.org/releases/ffmpeg-7.1.3.tar.xz).
It verifies the source archive's SHA-256. Set `FFMPEG_TAR` to use a local copy of that same archive.
The test uses native `ffmpeg` with libx264 and libx265 to make synthetic videos with B frames, then compares their decoded
planes byte for byte across reads, seeks and reuse.

Host the result on your own origin and pass its URL as `decoderUrl` to `attachCadence`.
Without this URL, H.264 requires verified WebCodecs reads and HEVC stays original.
The default npm pack contains no FFmpeg binary.

The FFmpeg build reports LGPL 2.1 or later. The source archive includes its license and upstream notices.
The build uses the unmodified archive with the flags in [build.sh](./build.sh) and the adapter in [packets.c](./packets.c).
