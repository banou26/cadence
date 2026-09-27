// Background a figure frames, decided by the drawing's structure: an anime cel is fills bounded by ink, so an animated
// mask splits into regions the ink and the fills' colour steps bound, and each region is decided whole from evidence
// that reads no reference: what its world points show on the frames where the mask leaves them and the object priors
// agree they show the plate (`worldPlate`), whether it runs on into the scenery outside the mask, whether it shows the
// scenery's colour, and the segmenter's vote over it. A region judged background leaves the mask, apart from the
// anti-aliased rim it shares with the drawing. The market-pan driver is tests/reference/lineart-framed.ts.
import { erode, outsideRings } from './pixel-ensemble.ts'

/**
 * The ink map's knobs: a pixel is ink when the luma closing over a `(2 * radius + 1)` square lies over `threshold` codes
 * above it (a black-hat), so only dark strokes narrower than the square count, never a dark fill.
 */
export type InkOptions = { radius: number; threshold: number }

/** The ink map's defaults: market-pan's lines are 2 to 3 px and blurred, so a 5 px square holds them. */
export const inkDefaults: InkOptions = { radius: 2, threshold: 12 }

/** Luma (BT.601) of an RGBA frame. */
export const luma = (rgba: Uint8Array): Float32Array => {
  const out = new Float32Array(rgba.length / 4)
  for (let p = 0; p < out.length; p++) out[p] = 0.299 * rgba[p * 4] + 0.587 * rgba[p * 4 + 1] + 0.114 * rgba[p * 4 + 2]
  return out
}

/** Greatest (`max`) or least value over a `(2 * radius + 1)` square, separable; the image border clamps the window. */
const squareExtreme = (values: Float32Array, width: number, height: number, radius: number, max: boolean): Float32Array => {
  const rows = new Float32Array(values.length), out = new Float32Array(values.length), pick = max ? Math.max : Math.min
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let v = values[y * width + x]
    for (let i = Math.max(0, x - radius); i <= Math.min(width - 1, x + radius); i++) v = pick(v, values[y * width + i])
    rows[y * width + x] = v
  }
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let v = rows[y * width + x]
    for (let j = Math.max(0, y - radius); j <= Math.min(height - 1, y + radius); j++) v = pick(v, rows[j * width + x])
    out[y * width + x] = v
  }
  return out
}

/** The drawing's ink: pixels darker than their luma closing by over `options.threshold` codes (see `InkOptions`). */
export const inkMap = (rgba: Uint8Array, width: number, height: number, options: InkOptions = inkDefaults): Uint8Array => {
  const l = luma(rgba), closed = squareExtreme(squareExtreme(l, width, height, options.radius, true), width, height, options.radius, false)
  return Uint8Array.from(l, (v, p) => Number(closed[p] - v > options.threshold))
}

/** Greatest channel difference of two RGBA pixels. */
const step = (rgba: Uint8Array, p: number, q: number) =>
  Math.max(Math.abs(rgba[p * 4] - rgba[q * 4]), Math.abs(rgba[p * 4 + 1] - rgba[q * 4 + 1]), Math.abs(rgba[p * 4 + 2] - rgba[q * 4 + 2]))

/**
 * The region split's knobs: two 4-neighbours join one region when neither is ink, their colours differ by at most
 * `step` codes (greatest channel) and the joining pixel lies within `spread` codes of the region's mean so far, so a
 * fill's grain joins, the ramp of a blurred line (20 to 60 codes a pixel) does not, and a slow gradient cannot chain a
 * fill into the scenery. `ball` (px) is the trapped ball: regions first form from pixels over `ball` px (Chebyshev)
 * from ink, then grow into the pixels nearer the ink, so a break in a line narrower than `2 * ball + 1` px does not
 * merge the fills on its two sides; what the growth does not reach forms regions of its own.
 */
export type RegionOptions = { step: number; spread: number; ball: number }

/** The region split's defaults. */
export const regionDefaults: RegionOptions = { step: 8, spread: 12, ball: 1 }

/**
 * Regions bounded by ink and colour steps (see `RegionOptions`), over the pixels `active` marks (all when left out):
 * labels 1..count, 0 on ink and inactive pixels.
 */
export const lineRegions = (rgba: Uint8Array, ink: Uint8Array, width: number, height: number, options: RegionOptions = regionDefaults, active?: Uint8Array): { labels: Int32Array; count: number } => {
  const n = width * height, labels = new Int32Array(n), open = Uint8Array.from(ink, (v, p) => Number(!v && (!active || active[p] !== 0)))
  const seeds = options.ball > 0 ? erode(open, width, height, options.ball) : open
  const sums: number[] = [0, 0, 0, 0]
  let count = 0
  const add = (l: number, q: number) => { labels[q] = l; for (let c = 0; c < 3; c++) sums[l * 4 + c] += rgba[q * 4 + c]; sums[l * 4 + 3]++ }
  const joins = (l: number, p: number, q: number) => {
    if (step(rgba, p, q) > options.step) return false
    const k = sums[l * 4 + 3]
    for (let c = 0; c < 3; c++) if (Math.abs(rgba[q * 4 + c] - sums[l * 4 + c] / k) > options.spread) return false
    return true
  }
  const flood = (start: number, allowed: (q: number) => boolean) => {
    const stack = [start], l = ++count
    sums.push(0, 0, 0, 0); add(l, start)
    while (stack.length) {
      const p = stack.pop()!, x = p % width
      for (const q of [x > 0 ? p - 1 : -1, x < width - 1 ? p + 1 : -1, p - width, p + width]) {
        if (q < 0 || q >= n || labels[q] || !allowed(q) || !joins(l, p, q)) continue
        add(l, q); stack.push(q)
      }
    }
  }
  for (let p = 0; p < n; p++) if (seeds[p] && !labels[p]) flood(p, q => seeds[q] === 1)
  // Growth into the pixels near the ink, breadth first from every seeded region at once.
  let front: number[] = []
  for (let p = 0; p < n; p++) if (labels[p]) front.push(p)
  while (front.length) {
    const next: number[] = []
    for (const p of front) {
      const x = p % width
      for (const q of [x > 0 ? p - 1 : -1, x < width - 1 ? p + 1 : -1, p - width, p + width]) {
        if (q < 0 || q >= n || labels[q] || !open[q] || !joins(labels[p], p, q)) continue
        add(labels[p], q); next.push(q)
      }
    }
    front = next
  }
  for (let p = 0; p < n; p++) if (open[p] && !labels[p]) flood(p, q => open[q] === 1)
  return { labels, count }
}

/**
 * What one region shows, counted over its pixels. `inside` and `outside`: its pixels in and out of the mask; `open`: its
 * outside pixels over the evidence's `clear` px from the mask, out in the open scenery rather than in a crack. Over the
 * inside pixels: `known` have a plate colour from the world (`worldPlate`), `match` of those show it (within the match
 * tolerance), `mismatch` show another colour (over the mismatch tolerance: something is drawn over the plate here);
 * `scenic` show a colour the scenery shows nearby; `voteSum` / `voted` is the segmenter's mean vote over the pixels it
 * saw.
 */
export type RegionEvidence = { inside: number; outside: number; open: number; known: number; match: number; mismatch: number; scenic: number; voteSum: number; voted: number }

/**
 * The tolerances of the world test (codes, greatest channel): a pixel matches its plate within `match`, differs over
 * `mismatch`. `clear` (px, Chebyshev) is how far from the mask an outside pixel must lie to count as open scenery.
 */
export type EvidenceOptions = { match: number; mismatch: number; clear: number }

/** The world test's defaults: resampling and grain keep a pixel of the plate within 10 codes of it. */
export const evidenceDefaults: EvidenceOptions = { match: 10, mismatch: 20, clear: 6 }

/**
 * Each region's evidence (index 0 unused). `plate` holds three floats a pixel, NaN where the world gives none; `vote`
 * one float 0..1 a pixel, NaN where the segmenter did not see it; `scenic` marks the pixels of the scenery's colour.
 */
export const regionEvidence = (labels: Int32Array, count: number, mask: Uint8Array, rgba: Uint8Array, width: number, height: number, plate: Float32Array, vote: Float32Array, scenic: Uint8Array, options: EvidenceOptions = evidenceDefaults): RegionEvidence[] => {
  const out = Array.from({ length: count + 1 }, () => ({ inside: 0, outside: 0, open: 0, known: 0, match: 0, mismatch: 0, scenic: 0, voteSum: 0, voted: 0 }))
  const rings = outsideRings(mask, width, height, options.clear)
  for (let p = 0; p < labels.length; p++) {
    const l = labels[p]
    if (!l) continue
    const e = out[l]
    if (!mask[p]) { e.outside++; if (rings[p] > options.clear) e.open++; continue }
    e.inside++
    if (scenic[p]) e.scenic++
    if (!Number.isNaN(vote[p])) { e.voteSum += vote[p]; e.voted++ }
    if (Number.isNaN(plate[p * 3])) continue
    e.known++
    const d = Math.max(Math.abs(rgba[p * 4] - plate[p * 3]), Math.abs(rgba[p * 4 + 1] - plate[p * 3 + 1]), Math.abs(rgba[p * 4 + 2] - plate[p * 3 + 2]))
    if (d <= options.match) e.match++
    else if (d > options.mismatch) e.mismatch++
  }
  return out
}

/**
 * The world plate's knobs. One frame's sample of a world point enters the point's plate only where evidence that
 * cannot hold a drawing says the frame shows the plate there: the mask grown by `clear` px leaves the pixel, and the
 * pixel lies within `agree` codes (greatest channel) of the colour both object priors agree is the point's plate (a
 * colour class of the point's timeline that the anime segmenter and the SAM tracker both call plate; ensemble-layer.ts
 * PLATE_DUMP). A point with no agreed colour gets no plate. A point needs `frames` samples. `agree` Infinity drops the
 * priors' check, which is the earlier rule: there a drawing the mask missed on `frames` or more frames entered the
 * median, and the world cue then freed that drawing on the frames the mask held it (market-pan, 2026-09-27).
 */
export type PlateOptions = { clear: number; frames: number; agree: number }

/** The world plate's defaults: `agree` 12 is the reach of one colour class in the ensemble, not a tuned value. */
export const plateDefaults: PlateOptions = { clear: 2, frames: 3, agree: 12 }

/**
 * Whether pixel `p` of an RGBA frame may enter its world point's plate (see `PlateOptions`). `ring` is
 * `outsideRings(mask, width, height, options.clear)`; `agreed` holds three floats at `at`, NaN where the priors agree
 * on no plate colour.
 */
export const plateSample = (ring: Uint8Array, rgba: Uint8Array, p: number, agreed: Float32Array, at: number, options: PlateOptions = plateDefaults): boolean => {
  if (ring[p] <= options.clear) return false
  if (options.agree === Infinity) return true
  if (Number.isNaN(agreed[at])) return false
  const d = Math.max(Math.abs(rgba[p * 4] - agreed[at]), Math.abs(rgba[p * 4 + 1] - agreed[at + 1]), Math.abs(rgba[p * 4 + 2] - agreed[at + 2]))
  return d <= options.agree
}

/**
 * Each world point's plate colour: the per channel median of its admitted samples (`samples` three bytes and
 * `admitted` one flag per point and frame, point major), or NaN where it has under `minFrames` of them. Three floats a
 * point.
 */
export const worldPlate = (samples: Uint8Array, admitted: Uint8Array, points: number, frames: number, minFrames: number): Float32Array => {
  const plate = new Float32Array(points * 3).fill(Number.NaN), scratch = new Uint8Array(frames)
  for (let r = 0; r < points; r++) {
    let n = 0
    for (let t = 0; t < frames; t++) if (admitted[r * frames + t]) n++
    if (n < minFrames || n === 0) continue
    for (let c = 0; c < 3; c++) {
      let k = 0
      for (let t = 0; t < frames; t++) if (admitted[r * frames + t]) scratch[k++] = samples[(r * frames + t) * 3 + c]
      const sorted = scratch.subarray(0, k).sort()
      plate[r * 3 + c] = k % 2 ? sorted[(k - 1) / 2] : (sorted[k / 2 - 1] + sorted[k / 2]) / 2
    }
  }
  return plate
}

/** Which cue freed a region, or 'keep'. */
export type Decision = 'keep' | 'world' | 'continuity' | 'palette'

/**
 * The decision's knobs. A region needs `minInside` pixels in the mask to be decided at all. It is kept whenever its
 * world says drawing: at least `protectKnown` known pixels, over `drawnShare` of them mismatching. Else it is freed,
 * first rule that holds:
 * - 'world': at least `minKnown` known pixels, at least `worldShare` of them matching, mean vote under `worldVote`;
 * - 'continuity': the region runs on outside the mask, at least `continuityShare` times its inside pixels (and
 *   `minOutside` pixels), with no ink or colour step between, and reaches the open scenery (an `open` pixel), mean vote
 *   under `continuityVote`: a crack in the mask inside a figure is no evidence of scenery;
 * - 'palette': at least `paletteMin` inside pixels, at least `paletteShare` of them of the scenery's colour, mean vote
 *   under `paletteVote` (a strip of a few pixels of a light colour is a drawing's highlight as often as a gap).
 * `cues` lists the rules in use (the others never free), for ablations. A region the segmenter saw under `minInside`
 * pixels of has no vote and is kept.
 */
export type DecideOptions = {
  minInside: number; protectKnown: number; minKnown: number; drawnShare: number; worldShare: number; worldVote: number
  continuityShare: number; minOutside: number; continuityVote: number; paletteMin: number; paletteShare: number; paletteVote: number
  cues: Decision[]
}

/** The decision's defaults (market-pan's tuning frames 24, 48, 72 and 96). */
export const decideDefaults: DecideOptions = {
  minInside: 4, protectKnown: 3, minKnown: 8, drawnShare: 0.5, worldShare: 0.6, worldVote: 0.5,
  continuityShare: 1, minOutside: 20, continuityVote: 0.35, paletteMin: 12, paletteShare: 0.5, paletteVote: 0.2,
  cues: ['world', 'continuity', 'palette'],
}

/** One region's decision from its evidence (see `DecideOptions`). */
export const decideRegion = (e: RegionEvidence, options: DecideOptions = decideDefaults): Decision => {
  if (e.inside < options.minInside || e.voted < options.minInside) return 'keep'
  if (e.known >= options.protectKnown && e.mismatch > options.drawnShare * e.known) return 'keep'
  const vote = e.voteSum / e.voted, uses = (cue: Decision) => options.cues.includes(cue)
  if (uses('world') && e.known >= options.minKnown && e.match >= options.worldShare * e.known && vote < options.worldVote) return 'world'
  if (uses('continuity') && e.open > 0 && e.outside >= options.minOutside && e.outside >= options.continuityShare * e.inside && vote < options.continuityVote) return 'continuity'
  if (uses('palette') && e.inside >= options.paletteMin && e.scenic >= options.paletteShare * e.inside && vote < options.paletteVote) return 'palette'
  return 'keep'
}

/**
 * The rim test's knobs: a pixel of a freed region leaves the mask when its colour lies within `tolerance` codes
 * (greatest channel) of the mean of its region's pixels within `window` px (a square), so the pixels that blend the
 * region's colour with the ink round it stay with the drawing.
 */
export type RimOptions = { window: number; tolerance: number }

/** The rim test's defaults. */
export const rimDefaults: RimOptions = { window: 3, tolerance: 8 }

/**
 * `mask` without the regions `decisions` frees, keeping each one's anti-aliased rim (see `RimOptions`), and how many
 * pixels each cue freed.
 */
export const freeRegions = (mask: Uint8Array, labels: Int32Array, decisions: Decision[], rgba: Uint8Array, width: number, height: number, options: RimOptions = rimDefaults): { mask: Uint8Array; freed: Record<Decision, number> } => {
  const out = mask.slice(), freed: Record<Decision, number> = { keep: 0, world: 0, continuity: 0, palette: 0 }, w = options.window
  for (let p = 0; p < mask.length; p++) {
    const l = labels[p]
    if (!mask[p] || !l || decisions[l] === 'keep') continue
    const x = p % width, y = (p - x) / width, sum = [0, 0, 0]
    let n = 0
    for (let j = Math.max(0, y - w); j <= Math.min(height - 1, y + w); j++) for (let i = Math.max(0, x - w); i <= Math.min(width - 1, x + w); i++) {
      const q = j * width + i
      if (labels[q] !== l) continue
      n++
      for (let c = 0; c < 3; c++) sum[c] += rgba[q * 4 + c]
    }
    let d = 0
    for (let c = 0; c < 3; c++) d = Math.max(d, Math.abs(rgba[p * 4 + c] - sum[c] / n))
    if (d > options.tolerance) continue
    out[p] = 0; freed[decisions[l]]++
  }
  return { mask: out, freed }
}
