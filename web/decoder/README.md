# Optional video decoder

The host can supply a WebAssembly decoder to read the original colour planes of
8-bit H.264 and 8-bit or 10-bit HEVC. It has no file reader or audio path.
For H.264 through 2,073,600 pixels Cadence tries WebCodecs first. Larger
pictures can slow audio playback when the browser decodes both streams,
so Cadence prefers the separate decoder there when available.

The host must be able to play the original video. The decoder accepts limited-range
4:2:0 SDR video at the track's resolution, including BT.601 and BT.709. The worker
passes the visible dimensions before decoding. A mismatch or a change in dimensions
ends the run. A decoded picture must fit in 128 MiB.

The module grows its memory on demand, to at most 1 GiB per decoder. A film in 10-bit HEVC
takes 56 to 71 MiB at 1920 by 1080 and 215 MiB at 3840 by 2160. At 8K most of the limit is
used: when a stream keeps six pictures, the most that HEVC allows there, 10 bits take up to
950 MiB at 7680 by 4320 and 1,012 MiB at 8192 by 4352. A stream that needs more than the
limit ends the run.

When upgrading the worker, rebuild and replace the decoder as well.
The worker passes the first requested presentation index to `receive`.
The decoder can consume earlier HEVC pictures with missing references
without copying them. A requested picture flagged as damaged stops
conversion before Cadence reads its pixels. Older binaries ignore that
index and use their own error handling. Binaries without the `dimensions`
export can only decode 1920 by 1080 for Cadence.

A worker can pass 1 as a second argument to `receive` if the module exports
`plane`. For a requested picture with tight rows and gaps between planes,
`picture()` then returns zero and `plane(0)`, `plane(1)` and `plane(2)` give
the three starts. Copy only visible samples into the transfer buffer.
The views last until the next receive or reset. Without the second argument
or with padded rows, `picture()` still supplies one packed buffer.

After a packet or picture fails, discard the instance. A reset alone
can retain partial H.264 coefficients. The worker discards a failed
instance automatically and creates another on the next read.

## Build

Install the [WASI SDK](https://github.com/WebAssembly/wasi-sdk/releases/tag/wasi-sdk-27) and set
`WASI_SDK_PATH` to the extracted SDK directory. From `web/` run

```sh
mkdir -p ../out/decoder
bash decoder/build.sh ../out/decoder/cadence-video.wasm ../out/decoder/kernels.wasm
CADENCE_DECODER="$PWD/../out/decoder/cadence-video.wasm" CADENCE_KERNELS="$PWD/../out/decoder/kernels.wasm" \
  npm test -- tests/stream/decoder.test.ts tests/stream/kernels.test.ts --no-file-parallelism
```

The script builds the H.264 and HEVC decoders from [FFmpeg 9.1](https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz).
It verifies the source archive's SHA-256. Set `FFMPEG_TAR` to use a local copy of that same archive.
The first test uses native `ffmpeg` with libx264 and libx265 to make synthetic videos with B frames, then compares their decoded
planes byte for byte across reads, seeks and reuse. The second one compares each vector function and the reader of coefficients
with FFmpeg's C functions. It also compares complete H.264 filter rows, including the saved
borders and slice state after consecutive skips. Only the optional test module
uses [kernels.c](../tests/stream/kernels.c) and [avc-rows.c](../tests/stream/avc-rows.c).

Native `ffmpeg` before 9.1 is itself wrong for streams with coding tree blocks of 16 by 16 and sample offsets: some chroma
samples are off by 1 or 2. The test makes no such stream. Compare one with 9.1 or later only.

Host the result on your own origin and pass its URL as `decoderUrl` to `attachCadence`.
Without this URL, H.264 requires verified WebCodecs reads and HEVC stays original.
The default npm pack contains no FFmpeg binary.

## Sources

| File | Contents |
| --- | --- |
| [rows.h](./rows.h) | Copy the part of a row inside the source picture for H.264 and HEVC border extension. |
| [rows.awk](./rows.awk) | Insert the row copy into both versions of FFmpeg's edge emulator. |
| [packets.c](./packets.c) | What a worker calls: packets in, planes out. |
| [avc.c](./avc.c) | 8-bit H.264 SIMD prediction, weighting and deblocking of inter and intra luma and chroma edges. |
| [whole.h](./whole.h) | Whole-sample motion prediction across all three planes of an 8-bit 4:2:0 H.264 macroblock. |
| [macroblock.awk](./macroblock.awk) | Add that prediction to the 16 by 16 case in FFmpeg's H.264 motion template. |
| [avc-edges.h](./avc-edges.h) | Check whether an unsplit H.264 prediction has any edge to filter. |
| [edges.awk](./edges.awk) | Add the check after FFmpeg saves the border for the next row. |
| [avc-bin.c](./avc-bin.c) | H.264 arithmetic decoding with WebAssembly bit counts. |
| [hevc.c](./hevc.c) | Vector code for HEVC with 8 and 10 bits: motion compensation with the unweighted filters for default weights and zero offset, inverse transforms, deblocking of luma, sample offsets. |
| [residual.c](./residual.c) | The reading of HEVC coefficients. |
| [boundaries.c](./boundaries.c) | HEVC deblocking strengths for intra blocks and unsplit inter predictions. |
| [paired.h](./paired.h) | Fill HEVC prediction grids, copy or average whole predictions and average eligible pairs per plane. |
| [predict.awk](./predict.awk) | Insert the prediction and grid writes in a temporary copy of FFmpeg's HEVC decoder. |

The build marks each modified FFmpeg file with the change and its date.
Ship the matching headers and awk scripts with the build instructions.
The downloaded FFmpeg source archive stays unmodified. `avc.c` includes the H.264 initializers under local names
and replaces selected entries in their tables. `avc-bin.c` includes FFmpeg's H.264 CABAC
decoder with a replacement for its inline context operation. `hevc.c` defines the function with which
FFmpeg fills in its table for this processor. `residual.c` includes FFmpeg's own
`hevc/cabac.c` with one function under another name. Likewise `boundaries.c` includes
`hevc/filter.c`, retaining the original boundary function for split inter predictions,
slice and tile boundaries, and other layouts. The linker takes these definitions
before looking in the archive.

In the temporary build directory, save the original `hevc/hevcdec.c`
with an extra `.in` suffix and use awk to generate the file compiled
under its original name. This keeps FFmpeg's per-file flags and object
order. Fill the motion field before either reference wait, including
for a missing reference. Require one motion loop and six row fills
for the intra mode, skip, depth and quantizer grids.
After both reference waits, try all three planes together
on 32 by 32 and 64 by 64 squares. Otherwise leave edge extension
to FFmpeg. Each plane can still use both reference blocks before
the first prediction is written to scratch. Require exactly one
include and one site each for the square, luma pair and chroma pair.
The original motion compensation remains the fallback.

Use the same build procedure for `h264_mc_template.c`. Require
one include site and one prediction site. Only the simple eight-bit
4:2:0 instance takes the shortcut. Both axes of every motion must
land on whole chroma samples and each reference must contain the
entire block. Keep FFmpeg's path for split blocks, explicit weights,
field prediction and edge extension.

In `h264_slice.c` preserve the border copy and skip the filter only
when both edge strengths are zero and the next inter block will
refill the same caches. Keep the original calculation at the end of
each row or slice, for field pictures and for split neighbours.

In `videodsp_template.c` replace exactly three row copies. The
same template handles one-byte and two-byte samples. Keep the
clipping, row strides and repetition of border pixels in FFmpeg.

The FFmpeg build reports LGPL 2.1 or later, and so do `avc.c`, `avc-bin.c`, `hevc.c`, `residual.c`, `boundaries.c`, `paired.h`, `predict.awk`, `whole.h`, `macroblock.awk`, `avc-edges.h`, `edges.awk`, `rows.h` and `rows.awk`.
The source archive includes its license and upstream notices.
