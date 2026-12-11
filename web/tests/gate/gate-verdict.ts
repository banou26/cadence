import type { Read } from '../../src/gate/card.ts'
import type { GateCase, Mask } from './gate-golden.ts'

import { ownOf } from '../../src/gate/card.ts'
import { meanOf } from '../../src/gate/order.ts'
import { exactRow, fromHex, fullRows } from './gate-golden.ts'

// (slice 6, steps 4 and 5) What tests/gate/gate.gpu.test.ts asks of the card's rows of one golden case, kept here so that
// the Mac's unit tests hold the rule itself. On every lead bad, ghost, `made up`, `ghost`, `blob` and `ghost blob` are
// the reference's to the bit: in a moved output they come from borderA's flags, which follow the reference on a
// similarity as on a translation, and they are the artifact rows, so a bound there would let a refused shot through.
// apart (the row `moved`) may differ only on a lead that is not a translation (its moved picture float32 where the
// reference's positions are doubles, class 2): by at most BOUND pixels a mask and a count.
// Step 5: a moving track's follows (strict, may, lone: count and SHA-256 of each source frame's mask) are the
// reference's to the bit where the track is a translation; stuck and torn (counts, masks, `stuck`, `stuck blob`, `torn
// blob`) where every moving track is: then every position and every warp they read is the reference's. Where a track is
// not, its steps and readings are read per pixel in float32 (class 2), and a pixel whose test lies at its bound flips:
// strict and may within FOLLOWS pixels, lone within LONE (a flipped held pixel takes ALONE's 13 x 13 square of lone
// pixels with it), and stuck and torn within BOUND (pixels of a mask or a count, and of a blob).

/** On a lead that is not a translation: at most this many pixels of the apart mask may differ, and its count by as much;
 * and where a moving track is not a translation, the stuck and torn masks, counts and blobs. */
export const BOUND = 16
/** Where a moving track is not a translation: at most this many pixels between the counts of a strict or may mask, and
 * LONE of a lone mask. */
export const FOLLOWS = 16
export const LONE = 13 * 13 * FOLLOWS
const PIXELS = 1920 * 1080

/** One output's read as the harness gives it. */
export type CardRead = Read & { k: number, t: number }
/** One stored output's masks against the reference's (pixels that differ), and its window maxima: [the host's windowMost
 * of the card's own masks, the card's]. */
export type CardStored = {
  k: number, differ: { bad: number, ghost: number, apart: number, stuck: number, torn: number },
  windows: { bad: [number, number], ghost: [number, number], stuck: [number, number], torn: [number, number] },
}
/** One source frame's follows on the card, by the reference's track index: each mask's count and SHA-256 (the bool
 * H x W bytes, row major, as the case keeps them). */
export type CardFollows = { n: number, tracks: Record<string, { strict: Mask, may: Mask, lone: Mask }> }

/** The card's rows of case `c` judged: `exact` the differences no case allows, `loose` those a track that is not a
 * translation allows within a bound (each with its size in pixels and its bound), `over` those past their bound.
 * `compared`: the stored outputs' masks, every one the case stores (undefined: none read, as in an attempt's batches);
 * `follows`: every source frame's, held against the case's. */
export const verdictOf = (c: GateCase, reads: CardRead[], compared?: CardStored[], follows?: CardFollows[]) => {
  const translation = c.tracks[c.lead!]!.model === 'translation'
  const moving = c.tracks.flatMap((t, i) => (t.moves ? [i] : []))
  const plain = moving.every((i) => c.tracks[i]!.model === 'translation')
  const exact: string[] = [], loose: { line: string, pixels: number, bound: number }[] = []
  const at = (k: number) => `output ${k} (t ${c.outputs[k]!.t})`
  // a difference in pixels: exact where `strict`, within `bound` else
  const off = (strict: boolean, bound: number) => (line: string, pixels: number) => {
    if (!pixels) return
    if (strict) exact.push(line)
    else loose.push({ line, pixels, bound })
  }
  const apart = off(translation, BOUND), stuck = off(plain, BOUND)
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
    stuck(`stuck count of ${at(read.k)}: ${read.stuck} against ${o.masks.stuck![0]}`, Math.abs(read.stuck - o.masks.stuck![0]))
    stuck(`torn count of ${at(read.k)}: ${read.torn} against ${o.masks.torn![0]}`, Math.abs(read.torn - o.masks.torn![0]))
    const share = fromHex(o.shares[4]!)
    stuck(`stuck share of ${at(read.k)}: ${meanOf(read.stuck, PIXELS)} against ${share}`, Math.round(Math.abs(meanOf(read.stuck, PIXELS) - share) * PIXELS))
    stuck(`stuck blob of ${at(read.k)}: ${read.stuckMost} against ${o.patches[4]}`, Math.abs(read.stuckMost - o.patches[4]!))
    stuck(`torn blob of ${at(read.k)}: ${read.tornMost} against ${o.patches[1]}`, Math.abs(read.tornMost - o.patches[1]!))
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
      stuck(`stuck of row ${i}: ${own.stuck} against ${row.stuck}`, Math.round(Math.abs(own.stuck - row.stuck) * PIXELS))
      for (const k of ['stuck blob', 'torn blob'] as const) stuck(`${k} of row ${i}: ${own[k]} against ${row[k]}`, Math.abs(own[k] - row[k]))
    })
  }
  // the stored masks: bad and ghost to the bit on every lead, apart, stuck and torn as above; the card's window maxima
  // those of its own masks
  const stored = c.masks?.outputs ?? []
  if (compared && (compared.length !== stored.length || compared.some((s, i) => s.k !== stored[i]))) exact.push(`stored outputs compared ${compared.map((s) => s.k).join(' ')} against ${stored.join(' ')}`)
  for (const s of compared ?? []) {
    if (s.differ.bad) exact.push(`bad mask of ${at(s.k)}: ${s.differ.bad} pixels differ`)
    if (s.differ.ghost) exact.push(`ghost mask of ${at(s.k)}: ${s.differ.ghost} pixels differ`)
    apart(`apart mask of ${at(s.k)}: ${s.differ.apart} pixels differ`, s.differ.apart)
    stuck(`stuck mask of ${at(s.k)}: ${s.differ.stuck} pixels differ`, s.differ.stuck)
    stuck(`torn mask of ${at(s.k)}: ${s.differ.torn} pixels differ`, s.differ.torn)
    for (const m of ['bad', 'ghost', 'stuck', 'torn'] as const) {
      if (s.windows[m][0] !== s.windows[m][1]) exact.push(`${m} window most of ${at(s.k)}: the card's ${s.windows[m][1]}, its masks' ${s.windows[m][0]}`)
    }
  }
  // each source frame's follows of each moving track: a translation's to the bit, another's count within FOLLOWS (its
  // hash cannot say by how much it differs)
  if (follows) {
    const mine = new Map(follows.map((f) => [f.n, f]))
    for (const f of c.follows) {
      const card = mine.get(f.n)
      if (!card) {
        exact.push(`frame ${f.n}: no follows read`)
        continue
      }
      for (const [i, theirs] of Object.entries(f.tracks)) {
        const ours = card.tracks[i]
        if (!ours) {
          exact.push(`frame ${f.n} track ${i}: no follows read`)
          continue
        }
        const plainTrack = c.tracks[Number(i)]!.model === 'translation'
        for (const m of ['strict', 'may', 'lone'] as const) {
          // at the shot's ends the reference has no strict nor may mask (ev:347): the card's are empty there
          const want: Mask = theirs[m] ?? [0, ours[m][0] === 0 ? ours[m][1] : '']
          const line = `${m} of frame ${f.n} track ${i}: ${ours[m][0]} pixels against ${want[0]}`
          const bound = m === 'lone' ? LONE : FOLLOWS
          if (ours[m][0] !== want[0]) off(plainTrack, bound)(line, Math.abs(ours[m][0] - want[0]))
          else if (ours[m][1] !== want[1]) {
            if (plainTrack) exact.push(`${line}, another mask`)
            else loose.push({ line: `${line}, another mask`, pixels: 0, bound })
          }
        }
      }
    }
  }
  return { translation, plain, exact, loose, over: loose.filter((x) => x.pixels > x.bound).map((x) => x.line) }
}
