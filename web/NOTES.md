# What was measured (2026-11-24)

Machine: Chrome 156.0.8078.47 (the owner's wrapper, `VaapiOnNvidiaGPUs`) in a nested headless weston. Default adapter:
nvidia, blackwell, 0x2b85, RTX 5090, driver 615.78.08, Vulkan. Low-power adapter: amd, rdna-2, 0x13c0, RADV Mesa 26.2.5.
Both real, both with `timestamp-query` and `shader-f16`. The raw answers are in `out/agents/scout1/results/` (not in git).
Read with `--enable-webgpu-developer-features`. Since the second pass the rig runs Chrome as a viewer's, without it
(`CADENCE_DEVELOPER=1` adds it): adapter.info then holds vendor and architecture only (nvidia, blackwell; amd, rdna-2),
no type, device, description or driver; both adapters keep `timestamp-query`.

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

**Decision (spec 2.3), P6 measured in the second pass (below).** No way Chrome offers for this HEVC Main 10 source is
eligible: none keeps 10 bits, the matrix is BT.601, the three ways into WebGPU leak the card's memory in this Chrome, and
on the luma the one way that holds gives, the reference's first stage lets 2 of the 62 stopped shots sampled go on
(condition (a)), though it stops none of the 59 it attempts (condition (b)). So the scout still runs on the Y plane the
dev server decodes with ffmpeg (`GET /y/<first>/<count>`), standing for a correct decoder.

## P6: the reference's first decisions on the luma the tab really gets (`harness/luma.ts`, `npm run measure -- luma`)

Second pass, 2026-11-24 08:42 to 09:25, the 5090 carrying other jobs. **The ways into WebGPU leak.** In this Chrome
`copyExternalImageToTexture` into `rgba16float` (three runs) and `importExternalTexture` (one run) of the hardware HEVC
frames keep about 10 MB of the card and 4 file descriptors a frame in the GPU process: 7.6 to 27.4 GB and 92 to 8,583
descriptors in 26 s, then `CreateSharedImage: could not create backing` and the device is lost, after about 2,000 frames,
each frame closed at once (`rgba32float` was not tried). `VideoFrame.copyTo` as RGBA, then `writeTexture` into
`rgba8unorm`, holds: 34,092 frames, the GPU process at 319 descriptors at most. It gives the 8 bit BT.601 values the GPU
ways give (every summary equal to `rgba8unorm`'s, `rgba32float`'s and `importExternalTexture`'s on the probe's 25 of 25
frames); `rgba16float` rounds them once more to half precision, under 0.06 codes a channel by its spacing (an estimate,
not measured here). So the measurement took that way: every frame
of the episode decoded in one pass by WebCodecs, BT.601's luma row times 65280 / 65535 on the card, rounded to half
precision on the host (ties to even), the frames of 165 shots written out (10,899 frames, 43 GB, deleted after), the
seed-free scout on every shot (686 s in all). The page posts gigabytes, so it is driven over plain CDP (`tools/cdp.ts`):
under playwright the browser queued every posted frame for its request tracking (4 GB in 40 s).

**On the reference's side**, from a snapshot (d153090, whose `src/` equals the golden cases' 6f511c3) through `./run`:
the reference's own luma is `tracks._levels` of `episode.decode`'s frames; either luma is fed as frames of one channel
whose luma is themselves (`tracks._luma` replaced by `frames.float()`, so `_levels` gives the same half precision bits
and their 2 x 2 mean); then the luma still test (spec 3.2), `tracks.candidates` and `tracks.reach`. On its own luma the
reach equals `shots.json`'s on 153 of 153 tracked shots, to 5 decimals.

The set: the 59 shots the reference attempts, the two nearest the stop on each side, the 25 stopped shots of largest
reach, and stopped, still, none and under shots of every kind (163 of two frames or more, 10,897 frames).

| on the tab's luma | shots | |
| --- | ---: | --- |
| attempted, wrongly stopped | 0 of 59 | least reach 0.0086 (shot 535; 0.0090 on the reference's luma) |
| stopped, wrongly going on | 2 of 62 | 166 (0.00487 to 0.00515) and 483 (0.00458 to 0.00574), both among the 11 of largest reach |
| still, wrongly going on | 0 of 23 | every still test the same; its threshold moves on 15 of 163 shots, -0.22 to +0.45 codes |
| linked then repeated, now stopped | 1 of 32 | 529, under (0.00606 to 0.00453): the frames written are the same |

- The luma against the reference's, over the 10,897 frames: 0.362 codes at the mean, 24.2% of pixels over 0.5, 0.50% over
  1.164, 0.0013% over 2, the largest 8.9 (the probe's 0.228 and 0.024% were on 25 frames and unclipped pixels only).
- tau moves -0.83 to +0.54 codes (ratio 0.93 to 1.19); `stepped` and the stride never. The reach of an attempted shot moves
  by a ratio of 0.91 to 1.06, of the rest 0.34 to 1.25. The 25 stopped shots of largest reach (0.00396 and over) were all
  measured; under them a flip needs a ratio over 1.27, more than any measured: an estimate of 2 such shots in the episode.
- The candidates, on the 91 shots that go on (3,307 pairs): 269 pairs hold another count of candidates, 297 other
  models. The strongest moving candidate (what the reach counts) keeps its model on 2,440 of 2,456 pairs and is the
  reference's strongest within 1 px at the frame's corners on 2,318 (94%); on 76 pairs no candidate of the reference lies
  within 1 px of it. A moving candidate of the tab that has a partner within 1 px lies 0.063 px from it at the median,
  0.40 px at the 90th percentile and 0.83 px at the 99th; 588 of 6,989 have none.
- **The seed-free scout on this luma**: every verdict of the 548 equal to the served Y plane's (0 attempted stopped, 111 of
  the 336 stopped before linking ended, 83 linked shots short); numbers differ on 371 shots. On the 49 shots free on
  both, B rises by 0 to 52% (never falls); shot 526 (refused) turns free (its largest m4 5,205 to 5,100) and goes on with B
  0.235; the bound ends the same three shots (B 0.0023 to 0.0033). 4.8 s of scout for 32,846 frames.
- The way in cost 17.1 ms a frame here (`copyTo`, `writeTexture`, the luma pass, and the measurement's own read-back
  and rounding on the host; busy card: an upper bound). On the AMD part only `copyTo` imports an NVIDIA-decoded frame
  at all (the probe).

## The seed-free scout (`src/scout`, `src/wgsl`)

What it decides before any seed: `one frame`, `short` (3 frames or fewer), `passed` (over 360), `still` (spec 3.2: the
still test on luma), `bound` (every threshold pick has m4 at most 5184 of 518,400 points, so tau is 8/3 codes and the
shot does not step; the bound B of the verifier's proof over the linked pairs is under 0.0048, `host.STOP`), else `goes on`. Two
read-backs a shot. Submits are cut by what they measure (`src/pace.ts`, below).

- **Equal to the bit** on the reference's own luma, on both GPUs, on 12 golden shots (0, 6, 9, 19, 41, 44, 47, 63, 113,
  191, 334, 339: stopped, still, short, refused and converted, 2 to 231 frames): the still
  test's eight percentiles, threshold and every pair's count; the picks, m4 and freedom; the bound's counts and mean; the
  identity's residual map (518,400 floats). The map pins the bilinear read's fused accumulation: written as plain
  multiply-adds it differs on the AMD part at 17,866 to 45,824 points; the NVIDIA driver fuses it anyway.
- **Over the episode** (548 shots, NVIDIA, luma from the served Y plane; `tools/golden.py table` for the reference's side,
  `tests/golden/verdicts.json`): no shot the reference attempts is stopped; of the 336 it stops before linking, 111 are
  stopped here (37 one frame, 55 short, 16 still, 3 bound: 1,583 frames) and 225 go on to the seeds (24,148 frames); 83
  shots it links and then repeats are short. Every verdict equals the same stage's on the reference's own luma. The luma
  still test stops all 23 still shots of 2 frames or more and 10 shots the reference stops by its candidates.
- Not built: seeds (transforms, peaks, scale search), refinement, readings of other candidates, cover, supports,
  `_noise` on a shot that is not free, `half` (only the seeds read it).

## Timings of the seed-free scout (`npm run measure -- timing <label> 120`, 2026-11-24 06:55 to 07:14)

Per shot: a warm-up and three runs, best wall (both read-backs included; upload not), and the GPU clock of the passes
from timestamp queries. The 5090 was never free of other jobs for long: shots 113 and 47 got a round with no other
compute process before and after it; the other seven are upper bounds taken beside speedI's and layers11's jobs.

| ms a source frame | 5090 wall | 5090 GPU | AMD wall | AMD GPU | reference on the 5090, busy: `episode.still` / `candidates` and `reach` / the same seed-free stage in torch |
| --- | ---: | ---: | ---: | ---: | --- |
| 47, bound, 48 frames | 0.083 (quiet) | 0.049 | 8.2 | 6.0 | 0.48 / 11.56 / 5.54 |
| 63, still, 48 | 0.119 | 0.082 | 8.0 | 6.2 | 1.65 / 12.00 / 4.68 |
| 113, goes on, 140 | 0.071 (quiet) | 0.044 | 6.8 | 5.8 | 1.14 / 16.10 / 1.34 |
| 0, goes on, 231 | 0.092 | 0.057 | 6.5 | 6.7 | 0.22 / 14.21 / 1.14 |
| 9, goes on, 180 | 0.074 | 0.048 | 5.1 | 4.6 | 0.29 / 6.03 / 1.76 |
| 44, 334, 41, 6 (go on) | 0.078 to 0.385 | 0.051 to 0.055 | 5.5 to 8.1 | 4.8 to 6.3 | 0.18 to 0.55 / 6.42 to 23.91 / 1.08 to 3.20 |

- Two read-backs a shot. The still test's count on every consecutive pair is 60 to 90% of the GPU time on both GPUs.
- On the AMD part (developer flag on, so `type` read 'integrated GPU') every submit held at most 4 dispatches; the
  longest took 34 ms; no amdgpu message in the kernel log.
- The bound on a shot that is not free is timed at the reference's tau (the work phase 2 does once the seeds give tau).
- Over the episode on the 5090 (busy): 7.3 s of scout for 32,846 frames, 0.223 ms a frame.
- The reference's numbers carry 3 other jobs on the card before and after every shot: upper bounds.

## Submits cut by what they measure (`src/pace.ts`, second pass, 2026-11-24 08:00 to 08:30)

The first pass cut its submits only when `adapter.info.type` said 'integrated GPU', a field Chrome gives only with the
developer flag: in a viewer's Chrome a whole phase went out as one submit (the check: 0.95 s for shot 0 on the AMD part,
where the rule is about 100 ms and a 4 s submit reset the ring). Now nothing reads adapter.info. A kind of pass (still
percentiles, picks, still counts, bound) not measured yet goes out one pass a submit, awaited; every submit, awaited or
not, is timed from its submit (or the end of the one before) to `onSubmittedWorkDone`, wait included; the next submit
holds as many passes as fit 25 ms at the measured cost. A submit at least as large as the one a cost came from replaces
it, a smaller one only lowers it (its wait weighs more on each pass), and a time read behind other submits only raises it.
`tests/pace.test.ts` drives it on simulated devices; returning the whole group, one pass, or always the latest time
turns it red.

Measured in the rig without the developer flag (`type` absent; `results/` in `out/agents/scout2a/`):

- **AMD part**: the longest submit over the 12 golden shots 34.0 ms; over 9 shots, 3 runs, 3 rounds, 25.6 to 42.9 ms
  (the target and one wait). Walls 4.8 to 7.4 ms a source frame (first pass 4.5 to 8.2). The same scout with every group
  in one submit: 191 ms on shot 63, and the GPU test goes red (only that shot was run so: shot 0 would take over a
  second). No amdgpu message in the kernel log.
- **5090**: after the first shot every group goes out whole and unawaited, 6 submits a shot (4 groups, 2 read-backs), as
  before; the first shot of a fresh device waits 7 times while it measures. Under other jobs a time read behind them can
  raise a cost: 7 of 414 runs then split one group once. Against the first pass's code (d153090), alternated seven times
  in fresh rigs, the card carrying 1 to 5 other jobs at every sample (upper bounds), ms a source frame, best and median
  over 44 arms: shot 0 0.061 / 0.082 before, 0.062 / 0.085 now; shot 6 0.065 / 0.101, 0.064 / 0.094; shot 113 0.066 /
  0.096, 0.067 / 0.096. Over all nine timed shots, three alternations: the medians' geometric mean 0.97 of before.

## The bound's margin, on the side that repeats less (second pass)

The first pass ended a free shot when B was under 0.0052, but B is an upper bound of what the reference's candidates allow:
between the reach and B the reference may still attempt the shot, and stopping a shot the reference attempts is the one
error a scout may not make. By the code, on the same luma B is never under the reach: every linked pair's count is at
least each candidate's decisive support, at the same tau (8/3 codes, which `_noise` gives when no pick can move) and the
same stride, and the mean is over the same pairs. So on the reference's luma B under 0.005 itself ends only shots the
reference stops; the margin is for the luma the tab reads, which moves B (by 1.3e-4 at most, 0.34% of it, on the served Y
plane over the 49 shots free on both). `STOP` is therefore `IDENTITY - 0.0002` = 0.0048; `tests/host.test.ts` fails with
the old 0.0052 and with 0.005 itself.

The table again over all 548 shots (served Y, 5090, 2026-11-24 08:32 to 08:40): every verdict and every number (still
counts, m4, B) equal to the first pass's; no shot the reference attempts is stopped; the bound still ends 47, 62 and 478
(B 0.0019 to 0.0028). The change costs no shot: no free shot has B in 0.0045 to 0.0055 (the nearest over 0.0028 is
0.0062). 6.2 s of scout for 32,846 frames on a busy card; 12 submits awaited over the episode, the longest 36 ms.
