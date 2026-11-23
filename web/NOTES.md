# What was measured (2026-11-24)

Machine: Chrome 156.0.8078.47 (the owner's wrapper, `VaapiOnNvidiaGPUs`) in a nested headless weston. Default adapter:
nvidia, blackwell, 0x2b85, RTX 5090, driver 615.78.08, Vulkan. Low-power adapter: amd, rdna-2, 0x13c0, RADV Mesa 26.2.5.
Both real, both with `timestamp-query` and `shader-f16`. The raw answers are in `out/agents/scout1/results/` (not in git).

## The source's frames in this Chrome (the probe, `harness/probe.ts`, `npm run measure -- probe`)

Source: the reference episode, HEVC Main 10, level 4.0, 4:2:0 10 bit, limited range, BT.709, chroma sited left; its first
4316 packets as an Annex B stream with no `description` (`tools/clip.py`). Controls: two synthetic 48 frame clips (ramps,
gamut patches), HEVC Main 10 and H.264 High.

- **WebCodecs takes HEVC in hardware only.** `isConfigSupported` for `hev1.2.4.L120.B0`, `hvc1.2.4.L120.B0` and
  `hev1.1.6.L120.B0`: no-preference true, prefer-hardware true, prefer-software false (`OperationError: Unsupported
  configuration`). `avc1.640028`: true, true, true.
- **Hardware HEVC Main 10 frames have `format: null`.** 1920 x 1080, `colorSpace` bt709 / bt709 / bt709, limited. 240 of
  240 frames out, timestamps exact and in presentation order; the first frame comes out after 18 chunks are in.
  Hardware H.264 frames are now `NV12` (September: `BGRX`); software H.264 frames `I420`, coded 1920 x 1090.
- **No way in keeps the 10 bits or the right matrix for HEVC Main 10.** `importExternalTexture`,
  `copyExternalImageToTexture` into `rgba8unorm`, `rgba16float` or `rgba32float`, and `copyTo({ format: 'RGBA' })` all give
  256 levels of the 877 a 10 bit ramp holds, converted with BT.601 (synthetic clip: mean error 1.06 codes against a BT.601
  prediction, 5.12 against BT.709). `copyTo` of the planes refuses: `NotSupportedError ... when format is null`.
  The hardware H.264 path is BT.601 too (0.23 against 4.60); the software path is BT.709 (1.22 against 5.31).
- **Against the reference's luma** (`tracks._levels` of `episode.decode`'s frames), 25 episode frames (every 180th and
  frame 1500), unclipped pixels:

  | luma made from | mean, codes | over 0.291 | over 0.5 | over 1.164 | largest |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | the delivered RGB, BT.709 weights | 0.307 | 41.7% | 17.5% | 1.70% | 12.45 |
  | the delivered RGB, BT.601's luma row (gives Y back at 8 bits) | 0.228 | 33.9% | 7.1% | 0.024% | 11.7 |
  | the 10 bit Y plane, 65280 / 65535 of (Y - 64) / 876 (verifier, luma_y.txt) | | 0% | 0% | 0% | 0.24 |

- **Cost a frame** (frame in hand to texture ready, `onSubmittedWorkDone`; the 5090 busy with other jobs, so upper bounds):
  `copyExternalImageToTexture` `rgba16float` 4.3 ms best, 7.4 median; `rgba8unorm` 5.4; `rgba32float` 5.3;
  `importExternalTexture` plus a pass 7.5; `copyTo` RGBA 6.4.
- **On the AMD adapter an NVIDIA-decoded frame cannot be imported**: `importExternalTexture` and
  `copyExternalImageToTexture` lose the device (`vkAllocateMemory failed`, -1000072003). Only `copyTo` through the host works
  there (9.5 ms a frame).
- **Decode rate** (4316 frames, each closed at once, best of 3 after a warm-up; busy card): 948 frames a second alone; 1047
  beside a WebGPU canvas presenting (the nested compositor runs `requestAnimationFrame` at 48 to 55 Hz, not 60); with a
  compute pass of 2 ms awaited after each frame 179 on the 5090 and 348 with the pass on the AMD part; with 20 ms, 50 and
  47; canvas and 20 ms, 44. Main thread only; the worker arm was not built.
- H.264 control: the hardware `NV12` frame's `copyTo` Y differs from ffmpeg's Y on 53% of pixels by up to 22 codes; the
  software `I420` Y equals ffmpeg's exactly.

**Decision (spec 2.3).** No way Chrome offers for this HEVC Main 10 source is eligible: none keeps 10 bits, the matrix is
BT.601, and the reference's first stage was never run on the luma it gives (P6 is owed on an emulation of it; the
verifier's 8 bit lattice, 75 shots, flipped no verdict, but this luma is not a lattice: its tail reaches 11.7 codes). So
the scout runs on the Y plane the dev server decodes with ffmpeg (`GET /y/<first>/<count>`), standing for a correct
decoder. The cheapest exit to judge next: `copyExternalImageToTexture` into `rgba16float` and BT.601's luma row.

## The seed-free scout (`src/scout`, `src/wgsl`)

What it decides before any seed: `one frame`, `short` (3 frames or fewer), `passed` (over 360), `still` (spec 3.2: the
still test on luma), `bound` (every threshold pick has m4 at most 5184 of 518,400 points, so tau is 8/3 codes and the
shot does not step; the bound B of the verifier's proof over the linked pairs is under 0.0052), else `goes on`. Two
read-backs a shot. On the integrated GPU every submit holds at most 4 dispatches and is awaited.

- **Equal to the bit** on the reference's own luma, on both GPUs, on golden shots 19, 191, 339, 47 and 63: the still
  test's eight percentiles, threshold and every pair's count; the picks, m4 and freedom; the bound's counts and mean; the
  identity's residual map (518,400 floats). The map pins the bilinear read's fused accumulation: written as plain
  multiply-adds it differs on the AMD part at 17,866 to 45,824 points; the NVIDIA driver fuses it anyway.
- Not built: seeds (transforms, peaks, scale search), refinement, readings of other candidates, cover, supports,
  `_noise` on a shot that is not free, `half` (only the seeds read it).
