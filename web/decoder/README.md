# Optional AVC decoder

Cadence first requests I420 video through WebCodecs. Some browsers give the worker an RGB picture even for
software H.264. The host can supply a WebAssembly decoder to get the original planes from the same video packets.
It handles 8 bit AVC in limited range BT.709 at 1920 by 1080. It has no file reader or audio path.

## Build

Install the [WASI SDK](https://github.com/WebAssembly/wasi-sdk/releases/tag/wasi-sdk-27) and set
`WASI_SDK_PATH` to the extracted SDK directory. From `web/` run

```sh
mkdir -p ../out/decoder
bash decoder/build.sh ../out/decoder/cadence-avc.wasm
CADENCE_AVC="$PWD/../out/decoder/cadence-avc.wasm" npm test -- tests/stream/avc.test.ts --no-file-parallelism
```

The script builds the H.264 decoder from [FFmpeg 7.1.3](https://ffmpeg.org/releases/ffmpeg-7.1.3.tar.xz).
It verifies the source archive's SHA-256. Set `FFMPEG_TAR` to use a local copy of that same archive.
The test uses native `ffmpeg` with libx264 to make a synthetic video with B frames, then compares its decoded
planes byte for byte across reads, seeks and reuse.

Host the result on your own origin and pass its URL as `decoderUrl` to `attachCadence`. The library loads it
only when the browser cannot supply the required planes. Omit it to leave playback with the original video
on such browsers. The default npm pack contains no FFmpeg binary.

The FFmpeg build reports LGPL 2.1 or later. The source archive includes its license and upstream notices.
The build uses the unmodified archive with the flags in [build.sh](./build.sh) and the adapter in [avc.c](./avc.c).
