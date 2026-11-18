# Cadence design

24000/1001 fps anime to 60000/1001 fps. The camera and every other compositing motion are resampled
continuously; drawings stay on the animator's timing; no output pixel blends two drawings.

This file is the contract between the modules. Change it in the same commit as the code it describes.

## 1. Principles

1. **Stay on the source frame.** Output frame `k` shows time `t = 0.4 k` (in source frames) and is built from
   source frame `n = floor(t)` only, moved. At integer `t` the output equals the source frame.
2. **Only relative motion needs a decomposition.** Content that shares a transform track is never separated:
   it moves as one image. A layer is split from what lies behind it only where the two move differently, which
   is exactly where the frames carry the evidence to split them.
3. **An ambiguity the frames cannot resolve is one the render cannot show.** Labels and transmissions are chosen
   to predict the neighbouring source frames. Where two hypotheses predict them equally (flat paint), either
   renders the same, so no prior is needed there, only a stable choice.
4. **Do no harm.** Where no confident model exists the content keeps its source timing (identity track).
5. **Measured, never eyeballed.** Every stage is scored on synthetic shots with exact ground truth and on real
   shots by predicting source frames the stage did not read.

## 2. Conventions

- Time `t` is in source frames. Source frame `n` is shown on `[n, n + 1)`.
- Pixel `(row i, column j)` has its centre at `x = j`, `y = i`.
- Images are `torch.float32` tensors `(C, H, W)` or `(N, C, H, W)` in `[0, 1]`, gamma encoded RGB as stored
  (compositing is modelled in the stored values). A whole shot stays on the GPU as `uint16`.
- A transform is a `3 x 3` matrix in homogeneous pixel coordinates. A track matrix `M(n)` maps track
  coordinates `u` (the layer's own still space) to screen coordinates at frame `n`: `x ~ M(n) u`.
- To render at time `t` from frame `n`, an output pixel `x_t` reads frame `n` at `x_n = M(n) M(t)^-1 x_t`.
- "Codes" are 8 bit units (1 code = 1/255), used for thresholds and reports.

## 3. Shot model

A shot is `N` frames `I_n`, a set of **tracks** and, per frame, one **layer** per track.

**Track** `g`: a matrix `M_g(n)` per source frame and a continuous `M_g(t)`. A track is a compositing motion:
the camera, a multiplane painting, a sliding cel, or the identity (content that holds still on screen).
Motion models, simplest that fits: translation, similarity, homography.

**Stepped tracks.** Some shots move the camera on twos or threes (the matrices repeat for 2 or 3 frames, then
jump). The continuous track passes through each run of equal matrices at the run's centre time. A run longer
than 4 frames is a rest: the track stays on it from its first to its last frame.

**Layer** of track `g` at frame `n`: premultiplied colour `P_g^n` and transmission `T_g^n` (per channel, 1 where
the layer lets everything behind it through), both on frame `n`'s pixel grid. Tracks have one depth order per
shot, index 0 at the back. The frame is the over composite

```
I_n = P_top + T_top * (P_next + T_next * (... P_0))
```

and the decomposition is exact: recomposing frame `n` returns `I_n` to float rounding.

**Render** at `t`, `n = floor(t)`: warp each layer's `P` and `T` by `M_g(t) M_g(n)^-1` and composite in the
same order. The back layer is **completed** first: where a front layer covers it at `n`, it takes the track's
plate (below), matched to frame `n`'s lighting.

**Per channel transmission** covers three cases with one formula: an opaque cel (`T = 0`, `P = I`), an
antialiased or defocused edge (`0 < T < 1`), and a glow or screen blend (`P = I - T * B`, with `T` different per
channel).

## 4. Stages

```
frames -> tracks -> plates -> layers -> render -> encode
                                   \-> evaluate
```

### 4.1 Tracks (`cadence.tracks`)

1. Per consecutive pair, candidate motions: the peaks of the phase correlation of high passed luma, the
   identity, and for non translational motion a robust coarse to fine direct alignment started from a peak.
2. Per candidate, the pixels it explains **decisively**: the pair matches under this motion (interval test,
   below) and under no other candidate. Flat paint is explained by everything and is decisive for nothing.
3. Motions are linked into tracks over time by where their decisive pixels sit in the track's own coordinates.
   A track needs coherent support over at least 3 pairs. The identity track always exists.
4. Each track's matrices are refined against its own plate, so they do not drift.
5. Cadence: runs of equal matrices mark a stepped track. `sample(track, t)` gives `M(t)`: a C1 shape
   preserving cubic through the knots (no overshoot at a rest), frozen after the last frame.

**Interval test.** Frame `a` at `x` matches frame `b` under a warp when `a(x)` lies within the min and max of
`b` over the 3 x 3 around the warped position, widened by the noise threshold. It ignores the resampling
difference between two frames and so is far quieter on held pairs than a plain difference.

**Noise threshold.** Measured per shot from pairs the dominant track explains (a robust spread of their
difference), never a constant.

A shot whose only track is the identity is passed through. A shot with one moving track needs no plate and no
layers: every output frame is the source frame moved, and pixels entering at the border come from the nearest
source frame that shows them.

### 4.2 Plates (`cadence.plates`)

A plate is what a track shows when nothing covers it: per track coordinate, the robust centre over time of the
frames resampled into track coordinates, with a count and a spread. Samples are weighted by how far the layers
in front let the track through, so plates and layers are estimated in turns (two or three rounds). A plate
matched to one frame's lighting uses a smooth per channel gain and offset fitted on pixels the track shows
cleanly in that frame. A plate value that was never seen is filled once, in plate coordinates, so a fill never
changes from frame to frame.

### 4.3 Layers (`cadence.layers`)

Tracks are handled front to back against the composite `B` of everything behind (plates first, then the
layers already solved). For a front track `f` at frame `n`:

1. **Labels by prediction.** Over the neighbours `m` of `n`, a pixel is *behind* when it follows a back track
   decisively, *front* when it follows `f` decisively, *undecided* when it follows both, and *unexplained* when
   it follows neither (a redraw at that pixel, or animation on ones). Unexplained pixels are *behind* when they
   match `B`, else *front*.
2. **Transmission by regression.** Where the content of `f` holds (a cel's hold, or the whole shot for a
   painting), a point of `f` seen over changing `B` satisfies `I_m - I_n = T * (B_m - B_n)` in `f`'s
   coordinates. `T` is the robust least squares slope over the frames that fit (the others are a redraw),
   pooled over a small window, with a ridge prior at the most transparent value the pixel allows
   (`T <= I / B` where it darkens, `T <= (1 - I) / (1 - B)` where it brightens). Where `B` does not vary the
   slope is unknown and unneeded.
3. **Edges.** In the band around the front region, `T` comes from the projection of `I - B` on `F - B`, with
   `F` the nearest decisively front colour, when that is better conditioned than the regression.
4. `P = I - T * B`. Where `T` is 1 and `P` is within the noise, the pixel is pure behind: `P = 0` and the back
   layer takes the source pixel itself, so its grain and lighting move with it.

Labels and transmissions are regularised to be steady: constant over a hold in `f`'s coordinates, and small
holes and specks closed. Depth order comes from which of two overlapping tracks keeps showing its content
where they overlap.

### 4.4 Render (`cadence.render`)

Per output frame: `n = floor(t)`, layers of frame `n`, one warp per layer, composite, clamp. Warps use a
windowed sinc (Lanczos, 4 lobes) so a moved frame stays as sharp as a still one. Pure translation is two
separable passes. Nothing is cached across source frames except plates.

### 4.5 Evaluate (`cadence.evaluate`)

- **Synthetic shots (`cadence.synth`)** are composited by the same model from procedural art: paintings, cels
  with ink outlines and soft edges, glows, particles, grain, a camera path, twos and threes timing, stepped
  cameras. They give the 24 fps input, the exact 60 fps frames, the tracks and the layers. Every stage is
  tested against the truth of the stages before it, and the whole pipeline against the 60 fps frames.
- **Held pair prediction** on real shots: render frame `n` at `t = n + 1` and compare with frame `n + 1` where
  the source proves the content held (frame `n + 1` matches frame `n` under some track). A full step is 2.5
  times the largest step the converter takes.
- **Dropped frame holdout**: convert the even frames only and compare with the odd frames at their instants,
  under the same jurisdiction rule. It scores the track interpolation.
- **Identity**: the output at integer `t` equals the source frame.
- Scores are counts of pixels over 4, 12 and 24 codes, whole frame and in the band around layer edges, per frame
  so the worst frame shows.

## 5. Layout

```
src/cadence/     io, geometry, tracks, plates, layers, render, synth, evaluate, cli
tests/           one test file per module, synthetic only, GPU when present
out/             numbered run folders (ignored)
work/            footage and old results (ignored, never deleted)
```

`./run` runs the project's Python with the GPU libraries on NixOS: `./run -m pytest`, `./run -m cadence ...`.

Results go to `out/<NNN>-<date>-<time>-<shot>-<what>/` with a `run.json` (commit, dirty files, command,
settings), so the highest number is the newest.

## 6. Known limits

- A background with true perspective change (a 3D camera) is outside the planar motion models; such a shot is
  passed through.
- A region that never moved against its surroundings is not separated, by design.
- A sliver hidden by a drawing at every source instant has no source pixel; it takes the plate's filled value.
