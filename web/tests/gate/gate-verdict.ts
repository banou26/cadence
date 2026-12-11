import type { Read } from '../../src/gate/card.ts'
import type { GateCase } from './gate-golden.ts'

import { ownOf } from '../../src/gate/card.ts'
import { meanOf } from '../../src/gate/order.ts'
import { exactRow, fromHex, fullRows } from './gate-golden.ts'

// (slice 6, step 4) What tests/gate/gate.gpu.test.ts asks of the card's rows of one golden case, kept here so that the
// Mac's unit tests hold the rule itself. On every lead bad, ghost, `made up`, `ghost`, `blob` and `ghost blob` are the
// reference's to the bit: in a moved output they come from borderA's flags, which follow the reference on a similarity
// as on a translation, and they are the artifact rows, so a bound there would let a refused shot through. Only apart
// (the row `moved`) may differ, and only on a lead that is not a translation (its moved picture float32 where the
// reference's positions are doubles, class 2): by at most BOUND pixels a mask and a count.

/** On a lead that is not a translation: at most this many pixels of the apart mask may differ, and its count by as much. */
export const BOUND = 16
const PIXELS = 1920 * 1080

/** One output's read as the harness gives it. */
export type CardRead = Read & { k: number, t: number }
/** One stored output's masks against the reference's (pixels that differ), and its window maxima: [the host's windowMost
 * of the card's own masks, the card's]. */
export type CardStored = {
  k: number, differ: { bad: number, ghost: number, apart: number },
  windows: { bad: [number, number], ghost: [number, number] },
}

/** The card's rows of case `c` judged: `exact` the differences no lead allows, `loose` the apart differences a lead
 * that is not a translation allows within BOUND (each with its size in pixels), `over` those past the bound. */
export const verdictOf = (c: GateCase, reads: CardRead[], compared: CardStored[]) => {
  const translation = c.tracks[c.lead!]!.model === 'translation'
  const exact: string[] = [], loose: { line: string, pixels: number }[] = []
  const at = (k: number) => `output ${k} (t ${c.outputs[k]!.t})`
  // a difference of apart, in pixels: exact on a translation, within BOUND else
  const apart = (line: string, pixels: number) => {
    if (!pixels) return
    if (translation) exact.push(line)
    else loose.push({ line, pixels })
  }
  const same = (what: string, k: number, ours: number, theirs: number) => {
    if (ours !== theirs) exact.push(`${what} of ${at(k)}: ${ours} against ${theirs}`)
  }
  if (reads.length !== c.outputs.length) exact.push(`${reads.length} outputs read of ${c.outputs.length}`)
  for (const read of reads) {
    const o = c.outputs[read.k]!
    if (read.t !== o.t) exact.push(`output ${read.k} read at t ${read.t}, the reference's at ${o.t}`)
    same('bad count', read.k, read.bad, o.masks.bad![0])
    same('made up share', read.k, meanOf(read.bad, PIXELS), fromHex(o.shares[0]!))
    if (o.t === Math.floor(o.t)) continue
    same('ghost count', read.k, read.ghost, o.masks.ghost![0])
    same('ghost share', read.k, meanOf(read.ghost, PIXELS), fromHex(o.shares[3]!))
    same('blob', read.k, read.badMost, o.patches[2]!)
    same('ghost blob', read.k, read.ghostMost, o.patches[3]!)
    apart(`apart count of ${at(read.k)}: ${read.apart} against ${o.masks.apart![0]}`, Math.abs(read.apart - o.masks.apart![0]))
    const moved = fromHex(o.shares[1]!)
    apart(`moved share of ${at(read.k)}: ${meanOf(read.apart, PIXELS)} against ${moved}`, Math.round(Math.abs(meanOf(read.apart, PIXELS) - moved) * PIXELS))
  }
  // the rows themselves: the case's rows with no stop, one an output between frames, in order
  const rows = fullRows(c).map(exactRow)
  const between = reads.filter((x) => x.t !== Math.floor(x.t))
  if (between.length !== rows.length || between.some((x, i) => x.t !== rows[i]!.t)) exact.push(`the rows' instants differ: ${between.length} against ${rows.length}`)
  else {
    between.forEach((x, i) => {
      const own = ownOf(x), row = rows[i]!
      for (const k of ['made up', 'blob', 'ghost', 'ghost blob'] as const) if (own[k] !== row[k]) exact.push(`${k} of row ${i}: ${own[k]} against ${row[k]}`)
      apart(`moved of row ${i}: ${own.moved} against ${row.moved}`, Math.round(Math.abs(own.moved - row.moved) * PIXELS))
    })
  }
  // the stored masks: bad and ghost to the bit on every lead, apart within the bound; the card's window maxima those of
  // its own masks
  const stored = c.masks?.outputs ?? []
  if (compared.length !== stored.length || compared.some((s, i) => s.k !== stored[i])) exact.push(`stored outputs compared ${compared.map((s) => s.k).join(' ')} against ${stored.join(' ')}`)
  for (const s of compared) {
    if (s.differ.bad) exact.push(`bad mask of ${at(s.k)}: ${s.differ.bad} pixels differ`)
    if (s.differ.ghost) exact.push(`ghost mask of ${at(s.k)}: ${s.differ.ghost} pixels differ`)
    apart(`apart mask of ${at(s.k)}: ${s.differ.apart} pixels differ`, s.differ.apart)
    for (const m of ['bad', 'ghost'] as const) {
      if (s.windows[m][0] !== s.windows[m][1]) exact.push(`${m} window most of ${at(s.k)}: the card's ${s.windows[m][1]}, its masks' ${s.windows[m][0]}`)
    }
  }
  return { translation, exact, loose, over: loose.filter((x) => x.pixels > BOUND).map((x) => x.line) }
}
