# Optional video decoder

For 8 bit H.264, Cadence first requests I420 video through WebCodecs. Some browsers give the worker an RGB
picture even for software H.264. The host can supply a WebAssembly decoder to get the original planes from
the same packets. The decoder also handles 8 and 10 bit HEVC. It has no file reader or audio path.

The host must be able to play the original video. The decoder accepts 1920 by 1080, 4:2:0 SDR video. It uses
limited range BT.709 when the colour information is absent, as the reference does for these HD sources.
Explicitly incompatible colour metadata leaves the picture with the original player.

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

Host the result on your own origin and pass its URL as `decoderUrl` to `attachCadence`. The library loads it
for HEVC or when the browser cannot supply the required H.264 planes. Omit it to keep the original video in
those cases. The default npm pack contains no FFmpeg binary.

The FFmpeg build reports LGPL 2.1 or later. The source archive includes its license and upstream notices.
The build uses the unmodified archive with the flags in [build.sh](./build.sh) and the adapter in [packets.c](./packets.c).
