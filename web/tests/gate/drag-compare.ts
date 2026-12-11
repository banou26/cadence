import { PEAK, PEAKS, R, RECORD, TEXTURED_PIXELS } from '../../src/gate/drag.ts'
import { f32 } from '../../src/host.ts'

// (slice 6, step 7) A `dragged` call's tiles on the card against the reference's (drag.f32, 20 floats a tile in the order
// of gate-constants.json `tile`; the card's records are drag.ts RECORD words a tile, the same 20 first). The reference's
// FFT is torch's on CUDA and the card's its own in float32, so a peak's height differs in its last digits: what is held is
// each peak's decisions (judged, dragged), and where they differ, how close the reference's tile sat to the bound that
// turned: the peak's height against PEAK, the ratio there / most(across) against 0.5 tops / tops[0], the textured count
// against TEXTURED_PIXELS (the card's count: the reference keeps only its bool), and the peak's place. Pure: the harness
// runs it in the page beside the card, the Mac's tests on made-up tiles.
// (The review of step 7, 1) A turned peak is a fault unless float32 alone explains it (`near`): the card's value and the
// reference's on both sides of the bound and within NEAR of each other, or a textured count within NEAR_PIXELS of its
// bound, or two places of one height within NEAR. A bound of 2 a call let a periodic Hann (two turned peaks that cancel,
// ratio margins of 2e-4 to 1.3e-2) and tiles 127 px apart (output 8 at 20 against 21 dragged) pass.

/** The most a surface value (a top's height, `there`, the most of across) of the card may differ from the reference's
 * where a peak is placed alike: the largest measured over the 16 subset cases on both adapters is 5.84e-5 (a similarity
 * lead, whose images differ in their last digits before any transform; 1e-7 to 4e-6 on translation leads). A periodic
 * Hann moved them by 2.5e-4 to 2.5e-3, tiles a pixel off by 2e-3 to 4e-2. */
export const NEAR = 1e-4
/** The most pixels the reference's textured count may lie from the card's for a tile's `textured` to turn by float32
 * alone: a pixel's detail within float32's last digits of 2 tau is rare, and of the 87 tiles of the subset's calls 0 to 2
 * pixels from the bound on the 5090 (out/agents/review7/card/base.log) none turned. */
export const NEAR_PIXELS = 2

export const GOLDEN_TILE = 20

export type Peak = { tops: number, there: number, x: number, y: number, judged: boolean, dragged: boolean }
export type TileView = { peaks: Peak[], textured: boolean, across: number, count?: number }

/** Tile t of a table of `stride` floats a tile (RECORD for the card's, GOLDEN_TILE for the reference's). */
export const tileOf = (f: Float32Array, t: number, stride: number): TileView => {
  const at = t * stride
  return {
    peaks: Array.from({ length: PEAKS }, (_, q) => ({
      tops: f[at + R.tops + q]!, there: f[at + R.there + q]!, x: f[at + R.x + q]!, y: f[at + R.y + q]!,
      judged: f[at + R.judged + q] === 1, dragged: f[at + R.dragged + q] === 1,
    })),
    textured: f[at + R.textured] === 1, across: f[at + R.across]!,
    ...(stride >= RECORD && { count: f[at + R.count] }),
  }
}

/** How far a tile's peak q sits from each bound (the reference's values; a negative peak margin is under PEAK, a
 * negative ratio margin is dragged): the height less float32(PEAK); there / most(across) less 0.5 tops / tops[0] in
 * doubles of the float32 values; the shift's larger side (judged from 1); and the card's textured count less
 * TEXTURED_PIXELS (judged from 0). */
export const marginsOf = (tile: TileView, q: number, count?: number) => {
  const p = tile.peaks[q]!
  return {
    peak: p.tops - f32(PEAK),
    ratio: p.there / tile.across - 0.5 * p.tops / tile.peaks[0]!.tops,
    shift: Math.max(Math.abs(p.x), Math.abs(p.y)),
    textured: count === undefined ? undefined : count - TEXTURED_PIXELS,
  }
}

/** A peak whose decisions differ: the card's and the reference's, the reference's margins, and what differs: `textured`
 * (the tile's), `place` (x or y), `peak` (the height on the other side of PEAK), `ratio` (the ratio on the other side). */
export type Flip = {
  tile: number, peak: number, card: Peak, golden: Peak, why: string[],
  margins: ReturnType<typeof marginsOf>, cardMargins: ReturnType<typeof marginsOf>, near: boolean,
}

/** Whether float32 alone explains a turned peak q of tile c (the card's) against g (the reference's), `why` it turned
 * (compareCall): every bound crossed was crossed by values within NEAR (the ratio's own NEAR: each of its four values
 * moved by NEAR), a textured count within NEAR_PIXELS, a place by a tie of heights. A turn no bound explains never is. */
export const nearOf = (c: TileView, g: TileView, q: number, why: string[], count?: number) => {
  const a = c.peaks[q]!, b = g.peaks[q]!
  if (why.includes('place')) return Math.abs(a.tops - b.tops) <= NEAR
  const ratio = () => {
    const most = g.across, first = g.peaks[0]!.tops
    const room = NEAR * (1 / most + b.there / (most * most) + 0.5 / first + 0.5 * b.tops / (first * first))
    return Math.abs(marginsOf(c, q).ratio - marginsOf(g, q).ratio) <= room
  }
  // the reference's count lies at least this far from the card's: on the other side of the bound
  const textured = () => count !== undefined && (c.textured ? count - TEXTURED_PIXELS + 1 : TEXTURED_PIXELS - count) <= NEAR_PIXELS
  return why.length > 0 && why.every((w) => (w === 'peak' ? Math.abs(a.tops - b.tops) <= NEAR : w === 'ratio' ? ratio() : w === 'textured' && textured()))
}

/** One call: the card's tiles (`card`, RECORD a tile) against the reference's (`golden`, GOLDEN_TILE a tile), `tiles` of
 * them. Every peak whose judged or dragged differs, with its margins; the peaks found at another place (decisions the
 * same or not); the largest differences of the heights, `there` and the most of `across` where the place is the same;
 * the call's (dragged, judged) of each side summed from the tiles. */
export const compareCall = (card: Float32Array, golden: Float32Array, tiles: number) => {
  const flips: Flip[] = []
  let places = 0, tops = 0, there = 0, across = 0
  const sums: { card: [number, number], golden: [number, number] } = { card: [0, 0], golden: [0, 0] }
  for (let t = 0; t < tiles; t++) {
    const c = tileOf(card, t, RECORD), g = tileOf(golden, t, GOLDEN_TILE)
    across = Math.max(across, Math.abs(c.across - g.across))
    for (let q = 0; q < PEAKS; q++) {
      const a = c.peaks[q]!, b = g.peaks[q]!
      for (const [s, p] of [[sums.card, a], [sums.golden, b]] as const) {
        s[0] += p.dragged ? 1 : 0
        s[1] += p.judged ? 1 : 0
      }
      const placed = a.x === b.x && a.y === b.y
      if (!placed) places++
      else {
        tops = Math.max(tops, Math.abs(a.tops - b.tops))
        there = Math.max(there, Math.abs(a.there - b.there))
      }
      if (a.judged === b.judged && a.dragged === b.dragged) continue
      const m = marginsOf(g, q, c.count), mc = marginsOf(c, q, c.count)
      const why = [
        ...(c.textured !== g.textured ? ['textured'] : []),
        ...(!placed ? ['place'] : []),
        ...((m.peak >= 0) !== (mc.peak >= 0) ? ['peak'] : []),
        ...((m.ratio < 0) !== (mc.ratio < 0) ? ['ratio'] : []),
      ]
      flips.push({ tile: t, peak: q, card: a, golden: b, why, margins: m, cardMargins: mc, near: nearOf(c, g, q, why, c.count) })
    }
  }
  return { flips, places, most: { tops, there, across }, card: sums.card, golden: sums.golden }
}
export type CallCompared = ReturnType<typeof compareCall>

/** A flip in one line: where, what differs, and the reference's margins beside the card's. */
export const flipLine = (f: Flip) => {
  const side = (p: Peak) => `${p.judged ? 'judged' : 'not judged'}${p.dragged ? ' dragged' : ''} at (${p.x}, ${p.y}) height ${p.tops.toPrecision(6)} there ${p.there.toPrecision(6)}`
  const m = (x: ReturnType<typeof marginsOf>) => `peak ${x.peak.toExponential(2)} ratio ${x.ratio.toExponential(2)} shift ${x.shift}${x.textured === undefined ? '' : ` textured ${x.textured}`}`
  return `tile ${f.tile} peak ${f.peak} (${f.why.join(', ') || 'no bound crossed by the values read'}; ${f.near ? 'float32 explains it' : 'NOT EXPLAINED BY FLOAT32'}): card ${side(f.card)}; reference ${side(f.golden)}; margins, the reference's ${m(f.margins)}, the card's ${m(f.cardMargins)}`
}
