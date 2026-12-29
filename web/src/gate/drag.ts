/** `dragged` on the card (slice 6, step 7; tabgate1 design 2.2 (11)): what evaluate.dragged (ev:290-313) and the lines of
 * made_up that call it (ev:561-563) decide, as the host needs it to lay out the card's work (src/wgsl/drag.wgsl). Pure.
 *
 * A call takes three outputs as render.at made them (before the guard, ev:559-563): two of one source frame and the next
 * output, of another. made_up keeps the last three outputs of EVERY instant, whole ones too (ev:561 runs before ev:577
 * skips a whole instant's row), and calls at output k when nearest(k - 2) == nearest(k - 1) != nearest(k). Of each output
 * the detail: the channel mean less its 9 x 9 mean (the window cut at the frame's edge, ev:273-274), as half overlapping
 * tiles of TILE px (ev:275: 7 rows by 14 columns at 1,920 x 1,080). Per tile the phase correlations before -> here
 * (`within`) and here -> after (`across`) under a Hann window of TILE points, not periodic (ev:278-283); the PEAKS highest
 * points of `within` that no point of its circular 5 x 5 exceeds; per such peak `there`, the most of `across` in the
 * circular 3 x 3 at the same place. A peak is JUDGED when the tile is textured (at least TEXTURED of its `here` pixels
 * over 2 tau), it lies a pixel or more from the origin and it is PEAK high or more; it is DRAGGED when judged and
 * there / max(across) < 0.5 tops / tops[0] (the next frame does not continue the motion). For enlarged input,
 * a strong continuation in the source band can clear a reversal of a single peak. A call gives (dragged, judged), the sums
 * over its tiles' peaks; the scores sum the calls in order (ev:563, 618). The live player weighs each frequency by its
 * strength over the noise (`noiseOf`), and counts a peak once for each TEXTURED_PIXELS of its tile that tell the motion:
 * whose detail differs by over half of it from the detail 8 px back along the way. So a few specks of dust do not weigh as
 * much as a figure that fills the tile, and posts weigh nothing in a tilt (card.ts `byStrength`). */

import type { Size } from '../source/size.ts'

import { f32, H, W } from '../host.ts'
import { linePairs, spectrumBytes } from '../seeds/transform.ts'

/** evaluate.TILE, PEAKS, PEAK, TEXTURED */
export const TILE = 256
export const PEAKS = 3
export const PEAK = 0.08
export const TEXTURED = 0.01
/** The tiles' step: half a tile (unfold's step, ev:275). */
export const STRIDE = TILE / 2
/** The 9 x 9 mean's half side (avg_pool2d(y, 9, 1, 4), ev:274). */
export const MEAN_HALF = 4

/** Last Fourier bin supported by the decoded samples on each axis. Random phases
 * add in power, so the minimum peak scales with the square root of the number
 * of retained bins. The second inverse is unscaled. Count DC and Nyquist once. */
export const sourceBand = (size?: Size) => {
  if (!size) return
  const half = TILE / 2
  const x = Math.min(half, Math.floor(half * size.width / W))
  const y = Math.min(half, Math.floor(half * size.height / H))
  if (!x || !y || (x === half && y === half)) return
  const bins = Math.min(TILE, 2 * x + 1) * Math.min(TILE, 2 * y + 1)
  return { x, y, minimum: f32(f32(PEAK) * f32(Math.sqrt(bins)) * TILE) }
}

/** The strength that noise of half of tau has at each frequency of two windowed tiles multiplied: its variance times the
 * window's energy (3/8 of TILE - 1 on each axis). */
export const noiseOf = (tau: number) => { const side = (tau / 2) * 0.375 * (TILE - 1); return side * side }

/** The tiles of a w x h map as unfold lays them out: rows of tiles, columns, and tile t's first column and row (row
 * major: t = row * cols + column). Frames smaller than a tile have none (the reference returns (0, 0), ev:303). */
export const gridOf = (w: number, h: number) => {
  const rows = h < TILE || w < TILE ? 0 : Math.floor((h - TILE) / STRIDE) + 1
  const cols = h < TILE || w < TILE ? 0 : Math.floor((w - TILE) / STRIDE) + 1
  return { rows, cols, tiles: rows * cols, origin: (t: number) => [(t % cols) * STRIDE, Math.floor(t / cols) * STRIDE] as const }
}
const GRID = gridOf(W, H)
/** 7 x 14 = 98 at 1,920 x 1,080 */
export const TILE_ROWS = GRID.rows
export const TILE_COLS = GRID.cols
export const TILES = GRID.tiles
/** The rows of detail the tiles read: the last tile row ends there (1,024 of 1,080; the 9 x 9 mean of row 1,023 still
 * reads the rows below it). */
export const DETAIL_ROWS = (TILE_ROWS - 1) * STRIDE + TILE

/** The tiles whose spectra the card holds at once (one row of tiles): the chain of a tile runs whole inside a piece,
 * and pieces reuse these slots in order. Two spectra per tile suffice because each inverse column replaces its input. */
export const GROUP = TILE_COLS
/** A tile's spectrum (rfft2: TILE rows of TILE / 2 + 1 complex bins, float32, two neighbouring bins side by side) and its
 * surface. */
export const PAIRS = linePairs(TILE / 2 + 1)
export const SPECTRUM_BYTES = spectrumBytes(TILE, TILE)
export const SURFACE_BYTES = TILE * TILE * 4

/** One tile's record on the card (drag.wgsl), 32-bit words: the golden's 20 floats in their order (gate-constants.json
 * `tile`: tops x 3, there x 3, x x 3, y x 3, judged x 3, dragged x 3, textured, the most of across), then the card's
 * own: [20] the textured pixels' count (float), [21, 24) each top's flat index (u32). */
export const RECORD = 24
export const R = { tops: 0, there: 3, x: 6, y: 9, judged: 12, dragged: 15, textured: 18, across: 19, count: 20, index: 21 } as const

/** The words of one call in the gate's results (drag.wgsl): each pass's workgroups counted where the pass begins a
 * line or a tile (CALL_PASSES, in order), then the call's dragged and judged peaks and the live texture check. A pass that did not run whole leaves
 * its word short and the call is refused (never read as (0, 0)). */
export const CALL_PASSES = ['rowsAB', 'cols', 'within', 'inverse', 'tops', 'merge', 'rowsC', 'across', 'decide', 'span'] as const
export const CALL_WORDS = 13
export const DRAGGED_AT = 10
export const JUDGED_AT = 11
export const TEXTURE_AT = 12
/** Each tile counts three forward column transforms and two inverse row passes.
 * Every other pass counts it once. The forward rows of A and B share one transform. */
export const CALL_RAN: Record<typeof CALL_PASSES[number], number> = {
  rowsAB: TILES, cols: 3 * TILES, within: TILES, inverse: 2 * TILES, tops: TILES, merge: TILES, rowsC: TILES, across: TILES, decide: TILES, span: TILES,
}
/** At most 32 calls per 64 outputs. At 120 the two grids together need
 * at most two calls per change of drawing, five outputs apart. */
export const MOST_CALLS = 32

/** The textured share's bound in a tile's pixels: count / TILE^2 (exact in float32) >= float32(TEXTURED), as torch
 * compares a float32 mean with a Python float (656 at 256 px). */
export const TEXTURED_PIXELS = (() => {
  let c = 0
  while (f32(c / (TILE * TILE)) < f32(TEXTURED)) c++
  return c
})()

/** How many places apart the three outputs of a call stand. A motion within a pixel of the origin is not judged, so they are
 * about two fifths of a source frame apart at every rate: every second one at 120 pictures a second, else next to each other.
 * That is a half in the checks of 48 and a third in those of 36. */
export const spreadOf = (instants: readonly number[]) =>
  instants.length > 1 ? Math.max(1, Math.round(0.4 / (instants[1]! - instants[0]!))) : 1

/** made_up's rule (ev:561-562): a call closes at output k when outputs k - 2 and k - 1 (`spread` places apart) are of one
 * source frame and output k is the first of another; `n(k)` is output k's nearest source frame (render.nearest, the shot's
 * own frame index). */
export const closes = (n: (k: number) => number, k: number, spread = 1) =>
  k >= 2 * spread && n(k - 2 * spread) === n(k - spread) && n(k - 1) !== n(k)

/** The outputs at which a call closes, of a whole attempt's nearest frames in order. */
export const callsOf = (ns: readonly number[], spread = 1) => {
  const calls: number[] = []
  const at = (j: number) => ns[j]!
  for (let k = 0; k < ns.length; k++) if (closes(at, k, spread)) calls.push(k)
  return calls
}

/** Indices on a 120 grid where the 60 grid has a reversal check. The movie's
 * even outputs can start at the second local index after a cut or a seek. */
export const standardCalls = (ns: readonly number[], first: number) => {
  const phase = first % 2
  const calls = new Set<number>()
  for (let k = phase + 4; k < ns.length; k += 2) {
    if (ns[k - 4] === ns[k - 2] && ns[k - 2] !== ns[k]) calls.add(k)
  }
  return calls
}

/** The detail ring's slot of output k: a call at k reads k - 2, k - 1 and k (`spread` places apart), which lie in three
 * different slots. */
export const slotOf = (k: number, spread = 1) => k % (2 * spread + 1)
