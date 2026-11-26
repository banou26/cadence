# What was measured (2026-11-24 to 27)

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
frames); `rgba16float` holds the same values cut down to half precision, not rounded (the check below: 0.124 codes a
channel at most). So the measurement took that way: every frame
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

### The check of P6 (2026-11-24 10:16 to 10:42, `out/agents/check-scout2a/`)

By `copyExternalImageToTexture` into `rgba16float` itself, the way the probe found cheapest, and by `copyTo` again: twenty
shots (ten attempted; 1,024 frames, each way decoded apart from the key frame before the shot, under 280 frames of the
first way a browser so that its leak stays small), then by `copyTo` the ten stopped shots nearest the stop that P6 had
not measured (1,273 frames). Every timestamp came in order (50 decodes, 3,321 frames); 60 frames were held against the
reference's luma of the frame before, the frame itself and the frame after (own difference 0.84 codes at most, every
neighbour farther), and ten first frames after a cut were looked at.

- **The two ways.** A texel of `rgba16float` is the 8 bit value `copyTo` gives, cut down to half precision: on 9 frames
  48% of the channels sit one step under the nearest half, 0.124 codes at most. The two lumas differ on 25 to 60% of a
  shot's pixels by one half precision step at most (0.1245 codes). On `copyTo`'s luma the scout gave every number of
  P6's whole-episode run again on 29 of 30 shots (the thirtieth held a wrong frame, below).
- **The reference's first stage on the `rgba16float` luma** (fed as P6 fed it; fed its own luma so, `tracks.candidates`
  gives its own candidates to the bit on 30 of 30 shots, and `episode.still` on the luma as three equal channels answers
  as the luma form does): 0 of 10 attempted shots stopped (least reach 0.00859, shot 535); 166 and 483 go on, as in P6
  (0.00513 and 0.0058); 529 is stopped; the still test the same on all; tau moves -2.20 to +0.22 codes (shot 19, not in
  P6: 8.37 to 6.18, and `stepped` turns true there, the stride 1 either way); the strongest candidate is the
  reference's within 1 px on 338 of 355 pairs (95%). Every decision equals `copyTo`'s. The ten stopped shots nearest the
  stop all stay stopped (reach times 0.96 to 1.15): 2 of 72 stopped shots measured go on.
- **The linking, on the ten attempted shots** (`tracks.estimate` fed the same way; fed the reference's own luma so, its
  steps move by 0.001 px at most): all 12 moving tracks are found again, with the same model and the same held pairs;
  steps within 0.17 px and the drift over a shot within 0.69 px on 11 of them, 2.0 and 2.6 px on one (shot 533). The
  gate and the pictures shown are not measured.
- **The leak, again.** `copyExternalImageToTexture`: 4.0 file descriptors and about 12 MB of the card a frame in the GPU
  process (276 frames: 1,420 descriptors, 4.2 GB); `copyTo` alone over 1,273 frames: 315 descriptors, flat.
- **Wrong frames (new).** A hardware frame is not always the picture its timestamp names. Read by both ways one after
  the other, 3 of 1,024 frames came out as another picture by one way and right by the other
  (`copyExternalImageToTexture` twice, `copyTo` once). Read by one way after a seek (decoded from the key frame before,
  the frames up to the shot closed unread), the first frame `copyTo` gave was an earlier picture on 1 of 30 shots (shot
  334: a step of 115 px in its track). The last frame decoded before a `flush` came out as garbage by both ways on 4 of
  20 shots whose feed ended on a frame of theirs. One wrong frame took tau from 2.7 to 20 codes and a reach from 0.060 to 0.0064 (shot
  526). P6's own run, the episode decoded in order by one way, held none (largest difference 8.9 codes).

## The seed-free scout (`src/scout`, `src/wgsl`)

What it decides before any seed: `one frame`, `short` (3 frames or fewer), `passed` (over 360), `still` (spec 3.2: the
still test on luma), `bound` (every threshold pick has m4 at most 5080 of 518,400 points, `host.SURE`: 1% less a margin,
so the shot is free in the reference too, tau is 8/3 codes and the shot does not step; the bound B of the verifier's
proof over the linked pairs is under 0.0048, `host.STOP`), else `goes on`. Two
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
- Not built then: the seeds and the reach; built since (seeds1), at the end of this file.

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

**The check (2026-11-24 10:16 to 10:50).** Every submit timed by the harness itself, without the developer flag. On the
AMD part the longest submit over the ten scouted golden shots was 35.6 ms and over the episode's two longest shots (342
and 333 frames, served Y) 29.4 ms, at 4.4 to 7.6 ms a frame; beside a second device on the same adapter (passes of 17 ms
back to back) 43 ms, every `still counts` pass alone, 24 ms a frame. No amdgpu line in the kernel log.

- **A defect, repaired.** The first submit of `picks` and of `bound` always goes out behind the last, unawaited submit
  of the group before it, and its time can read as nothing: 0 ms on 6 of 11 fresh scouts for `picks` (a pass costs
  1.2 ms), after which the pace sent every pass left in one submit (23 passes, 28 ms). On a busy page (the main thread
  taken 30 ms of every 40) `bound` read 0 ms as well: all 459 passes of golden shot 0 were asked for in one submit on 3
  of 3 fresh scouts (a cap in the check's harness held them to 120: 80 to 130 ms), and 93 passes of free shot 47 were
  sent (80 ms). Now a time read behind other submits founds no cost: no group is asked for whole, the longest submit is
  37.5 ms (40 ms on the busy page, its own 30 ms inside), and a fresh device waits about 4 times more on its first shot
  (5090: 11 waits for 7; none after it, as before).
- **What the pace still cannot do.** It reads a submit's time on the page's clock, so a page that is late makes every
  pass look slow: on the busy page beside the second device every pass goes out alone, 126 ms a frame on the AMD part
  (46 before the repair, by trusting the 0 ms readings). Timestamp queries would tell a pass's own time (both adapters
  have them without the flag): not built.
- **The GPU test read the engine's clock only.** With that clock made to read nothing the test stayed green while shot
  63 went out in one submit of 192 ms. The harness now times every submit itself when a test asks (`longestStamped`).
- **5090**, the first pass's code against the second's (before the repair), alternated three times in the same four
  minutes beside one or two other jobs (upper bounds), 36 runs a shot: the second pass 0 to 12% slower by the best run
  (the shots of 48 frames most), 5% at the geometric mean, about 0.3 ms a shot; 4% by the median (0.88 to 1.21 by shot).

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

**The check.** The table once more by the checker's own run (10:28 to 10:35, 5090): every number equal. Two gaps,
repaired. The test let a margin of half pass (`STOP` at 0.0049): it now holds `STOP` to a count (2,488 points end a
shot, 2,489 do not). And the bound rests on the shot being free in the reference, yet freedom was read on the tab's luma
with no margin: m4 moves with the luma (0.1% of it at most on the served Y plane, 12% on the 8 bit luma of P6, where
refused shot 526 turned free: 5,205 points to 5,100), and a shot free only in the tab has another tau in the reference,
where B bounds nothing. The bound now ends a shot only when every pick is under 1% less the same 0.0002 (`host.SURE`: 5,080
points). It costs no shot: the three it ends have 62, 176 and 353 points at most, and no free shot of the episode has over
5,041. The still test's path has no proof at all, only its measured gap (the largest pair of an attempted shot has 13,853
pixels outside or more, for a bound of 2,073).

## The pace by the GPU's own clock (seeds1, 2026-11-26)

`src/pace.ts` now tells the pace a submit's own time on the GPU, from timestamp queries around its one compute pass
(both adapters have them without the developer flag), where the device has them; the page's clock stays where it has
not. Chrome cuts each stamp down to 0.065536 ms, so a reading of k steps is told as k + 1 (`STEP`), never 0. A kind's
jobs cost alike per unit (`src/submit.ts`, weights where they do not): on the GPU's clock a group of one cheap job
founds a cost a group of costly ones then overruns (the scout's bound, a reading and a count as jobs of one kind: 88
passes in one submit of 85 ms on the AMD part; repaired, one job a linked pair).

- AMD part, no developer flag, golden shots 0 and 113 from a pace that has measured nothing, the page's main thread taken
  30 ms of every 40 beside a second device running 17 ms passes back to back: 10.4 to 12.9 ms a source frame and the
  quiet run's count of submits (65 to 72 against 64 to 68), where the page's clock gave 127 ms a frame and 732 submits
  (the GPU test's mutation). Longest submit on the GPU's clock 29 to 33 ms; by the harness's stamps on the page 79 to
  81 ms (its own 30 ms block and the other device's 17 ms inside).
- 5090, the nine timed shots, three alternations against the code before (busy card, an episode run beside: upper
  bounds): the median of the per-shot median ratios 1.09, their geometric mean 1.18 (334: 1.94, 41: 1.42), over the
  1.10 the specification set: each submit resolves and maps 16 bytes. Mapping every 8th submit of a measured kind is not
  built.

## The seeds and the reach in the tab (seeds1, 2026-11-26 and 27)

What `tracks.candidates` computes as far as `tracks.reach` needs it, on the card (`src/seeds`, `src/wgsl/maps.wgsl`,
`fft.wgsl`, `peaks.wgsl`, `align.wgsl`, `pairs.wgsl`; the specification is `out/agents/seeds1/spec.md`): `_noise` on a
shot that is not free, the seeds of `_seeds` (24 windows' transforms, the peaks, the scale search of 41 maps, the zoom
refined at quarter then half resolution, `_dedupe` on the host), the three passes of `_pairs` (readings, energies, the
cover on the host from each pair's table of patterns, decisive, the pruning on the host, the refinements of every chunk
of 8 with the chosen points shared over the call), and the reach. The scout then stops a shot whose candidates allow
under `STOP_SEEDED` (0.0045; the bound's `STOP` is the same) and sends the rest on. The host decides where the
reference's does, for every pair of a shot at once (form A of the specification): 10 to 23 read-backs a shot. Exact by
proof and skipped: a pick with m4 under MOVES, a free shot's `_noise`, a linked pair whose B is under LEAST.

**Equal to the bit, both GPUs** (`tests/seeds.gpu.test.ts`, the reference's dumps of `tools/golden.py seeds` and
`smoke`, a snapshot of 8d18b5d): `half`, the quarter luma, both high passes (the 9 x 9 sum in raster order), the 3 x 3
mean, the 41 zoomed maps: 0 differing points of 9.6 M a smoke pair, 7 pairs. Mutations red: a separable 9 x 9 sum,
plain multiply-adds in the bilinear read; green (equivalent here: the four values' sum is exact): half and quarter
summed in pairs.

**Within bounds:**

- The transform (mixed radix 2, 3, 5, one line a workgroup of 64, float32, every product rounded alone): forward error
  1.1e-7 to 1.5e-7 of the largest bin on the six lengths, round trip 1.7e-7 to 2.4e-7, the same bits on both GPUs. The
  24 surfaces and the 41 of the scale search of the 7 smoke pairs lie within 3e-8 to 1.2e-7 of the reference's made in
  doubles: 0.03 to 0.12 of the bound max(1e-6, 8 d). Mutations red: a twiddle index off, no 1 / (h w), a Hann window of
  n + 8.
- The peaks of every pair of 11 golden shots (387 pairs): heights within 2.4e-7, shifts within 1.2e-4 px, the slots that
  pass their least and the best scale the reference's on all. Mutations red: the vertex's sign, far at a half, no wrap.
- The zoom refined from the reference's start: within 2e-4 px after the quarter stage on every pair; at the end median
  1.3e-4 px, 99th percentile 0.041; 3 of 387 over 0.05 px, all where the half stage moves the zoom 1 px or more (32
  pairs do) or the seeds drop the zoom: a long path carries the float32 places' rounding (an iterative refinement of the
  float32 solve changed nothing). Mutations red: the cubic's A at -0.5, the rotation's sign.
- The host's numbers (`tests/seeds/host.test.ts` against `tests/golden/constants.json`): the 41 scales, the windows, the
  Hann windows (within two units of the cosine on 17 to 103 entries a length), the quantile's rank in 32 bit integers for
  every count to 518,400, torch.quantile on 38 lists, the seeds of 100 pairs, the cover on tables against the cover point
  by point.

**The whole scout with its seeds on golden shots** (the reference's luma uploaded; 19, 343, 41, 303, 1, 42, 463, 231, 535,
233, 529, both GPUs): every verdict the one the reference's reach gives at 0.0045, no attempted shot stopped; tau equal
to the bit on 10 of 11 (463: 1.0014), `stepped` and the stride equal on all; the reach 0.995 to 1.001 of the
reference's; the strongest moving candidate of a pair the reference's within 0.25 px on 248 (5090) and 247 (AMD) of
249 pairs, within 0.05 px on 238 and 237, its support within max(40 points, 1%) on 243 and 244. A chunk whose union's
stride k is 2 chooses the other half of its points when one point more lies in the union (the unions agree with the
reference's to 0.01%, the strides on every call): a tenth of a pixel on most pairs of shot 231. Tau is equal to the bit
on 5 of the 11 shots. Mutations of the chain, 5090: red, the cell rule of `_decisive` dropped (reach 7 to 35% off), the
refinements at a loss scale of tau instead of tau / 2 (86% of strongest candidates within 0.25 px), the bound skipping
pairs under 1% instead of LEAST; green, so not seen at this level: 13 points of a cell in place of 12, the cover's least
energy without the identity's, the quantile's low rank one higher (each moves tau or supports less than the chain's own
class 2 differences; the specification meant them for checks fed the reference's candidates, which were not built).

**The verdict table over the episode's 548 shots, both lumas** (`npm run measure -- table` with `CADENCE_SEEDS=1` on the
Y plane the dev server serves; `npm run measure -- luma` with `CADENCE_SEEDS=1 CADENCE_WAY=host` on the luma the tab
really gets, the whole episode decoded in order by WebCodecs, 34,092 frames, none out of order, 1,714 s on the 5090; both
on the 5090 beside an episode run and other jobs; reference: `tests/golden/verdicts.json`):

| | served Y plane | the tab's luma |
| --- | ---: | ---: |
| attempted shots (59) stopped | 0 | 0 |
| the least an attempted shot allows | | 0.0086 (535) |
| of the 225 the reference stops by its candidates, stopped at 0.0045 | 210 | 215 |
| the same at 0.005 | 224 | 223 |
| `none` and `under` (68) | all go on | all go on |

- On the tab's luma against the reference's own first stage on that very luma (P6's 128 shots that reach the seeds): what
  the candidates allow 0.992 to 1.014 times the reference's, tau within 1% and `stepped` equal on all, no verdict
  different at 0.0045. On 12 stored shots of it (`golden.py seeds --luma`, the GPU test): every verdict, tau within 0.5%,
  the reach 0.997 to 1.014 of the reference's, both GPUs.
- Going on at 0.0045 on the served plane: the 14 the specification named (0, 1, 82, 123, 132, 166, 215, 237, 378, 395,
  463, 474, 483, 527; the reference's own 0.00453 to 0.00495) and 538, which allows 0.00648 there. The reference itself
  fed the served plane (`golden.py seedtable --served`) gives 538 the same: no pick moves, tau 8/3 codes, 0.00648 (on its
  own luma tau 6.2 and 0.00384); and 544 0.00411 (the tab 0.00407), 19 0.00264, 64 0.00056 (equal): what departs from
  `verdicts.json` there is the plane, not the port. The reference on the served plane for the rest of the table was cut
  short (decoding 180 shots again was too slow for the stage).
- Read-backs: 4 to 35 a shot that reaches the seeds, 19.7 at the mean (served table).

**Time** (`npm run measure -- seeds`: the golden shots on the reference's luma, uploaded; the 5090 a warm-up and three
runs, the best; the AMD part a warm-up and one run; the wall from the first command to the last read-back; the GPU clock
of every pass from its timestamps; the 5090 carried an episode run and other jobs at every sample, so every 5090 number
is an upper bound, and its passes' GPU times hold other contexts' work too).

Ms a source frame (the scout with its seeds; the seed-free part included):

| shot | frames | 5090 wall | 5090 GPU | AMD wall | AMD GPU | read-backs | AMD longest submit (GPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 (free, converted) | 48 | 11.9 | 9.4 | 321 | 294 | 12 | 32.6 |
| 41 (converted) | 48 | 13.3 | 8.8 | 440 | 388 | 17 | 29.6 |
| 334 (converted) | 42 | 16.6 | 9.6 | 726 | 604 | 19 | 37.9 |
| 474 (free, stride 4) | 102 | 12.5 | 4.6 | 227 | 151 | 17 | 34.2 |
| 9 (stride 4) | 180 | 4.9 | 2.6 | 128 | 106 | 22 | 31.3 |
| 113 | 140 | 5.3 | 2.8 | 182 | 128 | 20 | 32.1 |
| 44 (stride 4) | 119 | 5.1 | 2.3 | 247 | 196 | 19 | 58.2 |
| 6 (steps) | 124 | 14.3 | 9.6 | 479 | 377 | 34 | 38.6 |
| 0 (steps, 230 pairs) | 231 | 11.7 | 8.3 | 369 | 297 | 31 | 32.0 |
| 99 (stride 8) | 342 | 1.5 | 1.2 | 46 | 40 | 14 | 30.3 |
| 5 (stride 8) | 333 | 3.1 | 1.5 | 63 | 49 | 21 | 28.7 |
| frame-weighted | 1,709 | 6.7 | 4.0 | 204 | 163 | | |

By stage, GPU, ms a source frame, frame-weighted, the 5090 and the AMD part: levels and maps 0.05 and 2.1, forward
transforms 0.70 and 12.1, inverses and peaks 0.53 and 14.3, the scale search 0.74 and 37.3, the zoom's refinement 0.82
and 31.3, readings, energies, cover, decisive 0.44 and 24.3, the refinements of _pairs 0.59 and 35.5, _noise 0.06 and
0.9, the bound at tau 0.01 and 0.7, the seed-free part 0.07 and 4.7.

**The record the scout leaves** (`Scouted` in `src/scout/index.ts`): the verdict (`stopped` or `goes on` past the
seed-free ones), `noise` (tau, `stepped`, which picks move, the gains, tau after each round), `stride`, `pairs` (a linked
pair's frames, whether the bound skipped it, its B, its candidates with their full resolution matrices in doubles and
their supports as counts), `allows` (the reach) and, when asked (`keep`), the decisive count of each cell and candidate
on the card. What the slices that follow need and it does not hold: the readings' value channel (`shown[..., 2]`) and the
3 x 3 range themselves, which the linking reads (the reading passes compute them but keep only r, the mean and inside);
passes that read any list of matrices, not only a pair's candidates; the identity's support over the linked pairs (a
skipped pair has none); anything of `_chains` on.

**Not built:** form B of the specification (the cover, the pruning, the best scale and the dedupe on the card); the
reference on the served plane for the whole table (four shots: above); the specification's per-stage feeding of the
reference's own seeds, points and candidates (steps 5 to 8: the chain was held to the reference's decision level and the
seeds, peaks and zooms piece by piece instead); the middle card and the laptop.

- Against the first slice's model of a stopped shot with its seeds (an estimate, never measured): 2.1 ms a source frame
  on the 5090, measured 6.7 by the wall and 4.0 on the GPU's clock (upper bounds, a busy card); 100 on the AMD part,
  measured 204 and 163. Of the 41.7 ms a source frame plays, the 5090 takes 16% by the wall (a busy card); the AMD part
  4.9 times all of it.
- The longest submit on the AMD part, no developer flag: 58.2 ms of GPU time (a group of the scale search's maps on shot
  44), the longest job the pace cannot cut 38.6 ms (the 41 zoomed maps and their means of one pair); no amdgpu line in
  the kernel log. Before the pace's cost was made to rise only on the GPU's clock, groups of small refinement pieces ran
  to 181.5 ms there (shot 44; the kernel log stayed clean).
- The whole episode's scout (an estimate from these shots, frame-weighted, not run end to end with this code): the
  31,429 frames that reach the seeds at 6.7 ms is 3.5 minutes on the 5090; at 204 ms, 1.8 hours on the AMD part. The
  served table of the first build of the chain (pieces of one block on the 5090: 13 of its 18.9 ms a frame in the
  refinements) took 745 s for the 32,846 frames.
