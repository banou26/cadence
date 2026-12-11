import type { Read } from '../../src/gate/card.ts'
import type { Decision, Output, Row, Rules, Scores } from '../../src/gate/moved.ts'
import type { GateCase, Mask } from './gate-golden.ts'

import { countsOf, ownOf } from '../../src/gate/card.ts'
import { gateOf, REFERENCE } from '../../src/gate/moved.ts'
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
// Step 6: each frame's holds proof (count and SHA-256) and carried (counts, masks, `carried blob`) are the reference's to
// the bit where every moving track is a translation (the lighting's grids are then the reference's cells exactly, every
// position the host's doubles); else the proof's count within HOLDS (the order's bound on the same front's counts) and
// carried within BOUND. The card makes a proof for every frame the reference made one for, and on such a shot no other
// (its CARRY test is exact for a separable lead). `decisionOf`: the card's own rows of a whole case, with the
// reference's `dragged` pairs, through the host's rules (moved.ts `gateOf`), to the reference's stop, running values,
// scores, verdict and words.
// Step 7: the card's own `dragged` pairs (`dragsOf`): a call at every output where the reference makes one and nowhere
// else; each call's (dragged, judged) beside the reference's, those that differ listed (`off`): the reference's FFT is
// torch's on CUDA, the card's its own in float32, so a peak at a bound may turn, and a pair may differ only by peaks that
// float32 explains (tests/gate/drag-compare.ts `nearOf`, held by the GPU test where the tiles are read; the review of
// step 7, 1: a bound of 2 a call let real faults pass). `decisionOf(c, reads, true)`: the verdict from the card alone,
// its rows and its pairs: the stop, the verdict and the words exact, the scores `dragged` and `judged` where the pairs
// differ listed (`loose`), every other score as before.

/** On a lead that is not a translation: at most this many pixels of the apart mask may differ, and its count by as much;
 * and where a moving track is not a translation, the stuck and torn masks, counts and blobs. */
export const BOUND = 16
/** Where a moving track is not a translation: at most this many pixels between the counts of a strict or may mask, and
 * LONE of a lone mask. */
export const FOLLOWS = 16
export const LONE = 13 * 13 * FOLLOWS
/** Where a moving track is not a translation: at most this many pixels between the counts of a frame's holds proof (the
 * order's bound on the front counts of the same evidence, tests/gate/order.gpu.test.ts). */
export const HOLDS = 200
const PIXELS = 1920 * 1080

/** One output's read as the harness gives it. */
export type CardRead = Read & { k: number, t: number }
/** One stored output's masks against the reference's (pixels that differ), and its window maxima: [the host's windowMost
 * of the card's own masks, the card's]. */
export type CardStored = {
  k: number, differ: { bad: number, ghost: number, apart: number, stuck: number, torn: number, carried: number },
  windows: { bad: [number, number], ghost: [number, number], stuck: [number, number], torn: [number, number], carried: [number, number] },
}
/** One source frame's holds proof on the card: count and SHA-256 of the bool H x W bytes. */
export type CardHolds = { n: number, mask: Mask }
/** One source frame's follows on the card, by the reference's track index: each mask's count and SHA-256 (the bool
 * H x W bytes, row major, as the case keeps them). */
export type CardFollows = { n: number, tracks: Record<string, { strict: Mask, may: Mask, lone: Mask }> }

/** The card's rows of case `c` judged: `exact` the differences no case allows, `loose` those a track that is not a
 * translation allows within a bound (each with its size in pixels and its bound), `over` those past their bound.
 * `compared`: the stored outputs' masks, every one the case stores (undefined: none read, as in an attempt's batches);
 * `follows`: every source frame's, held against the case's; `holds`: every proof the card made. */
export const verdictOf = (c: GateCase, reads: CardRead[], compared?: CardStored[], follows?: CardFollows[], holds?: CardHolds[]) => {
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
    stuck(`carried count of ${at(read.k)}: ${read.carried} against ${o.masks.carried![0]}`, Math.abs(read.carried - o.masks.carried![0]))
    stuck(`carried blob of ${at(read.k)}: ${read.carriedMost} against ${o.patches[0]}`, Math.abs(read.carriedMost - o.patches[0]!))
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
      for (const k of ['stuck blob', 'torn blob', 'carried blob'] as const) stuck(`${k} of row ${i}: ${own[k]} against ${row[k]}`, Math.abs(own[k] - row[k]))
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
    stuck(`carried mask of ${at(s.k)}: ${s.differ.carried} pixels differ`, s.differ.carried)
    for (const m of ['bad', 'ghost', 'stuck', 'torn', 'carried'] as const) {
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
  // each proof the reference made: the card's by count and hash where every moving track is a translation, by count
  // within HOLDS else; a proof the reference did not make only where its CARRY test is not exact
  if (holds) {
    const mine = new Map(holds.map((h) => [h.n, h.mask]))
    for (const h of c.holds) {
      const ours = mine.get(h.n)
      if (!ours) exact.push(`frame ${h.n}: no holds proof made`)
      else if (ours[0] !== h.mask[0]) off(plain, HOLDS)(`holds of frame ${h.n}: ${ours[0]} pixels against ${h.mask[0]}`, Math.abs(ours[0] - h.mask[0]))
      else if (ours[1] !== h.mask[1]) {
        if (plain) exact.push(`holds of frame ${h.n}: ${ours[0]} pixels, another mask`)
        else loose.push({ line: `holds of frame ${h.n}: ${ours[0]} pixels, another mask`, pixels: 0, bound: HOLDS })
      }
    }
    const theirs = new Set(c.holds.map((h) => h.n))
    for (const h of holds) {
      if (theirs.has(h.n)) continue
      if (translation) exact.push(`frame ${h.n}: a holds proof the reference did not make`)
      else loose.push({ line: `frame ${h.n}: a holds proof the reference did not make (${h.mask[0]} pixels)`, pixels: 0, bound: HOLDS })
    }
  }
  return { translation, plain, exact, loose, over: loose.filter((x) => x.pixels > x.bound).map((x) => x.line) }
}

/** (step 7) The card's `dragged` calls of a whole case (`drag` on the output each closes on) against the case's: a call
 * the reference does not make, or one it makes that the card does not, no case allows (`exact`); every call's pair beside
 * the reference's (`calls`), and those whose pair differs (`off`: each needs its turned peaks explained by float32). */
export const dragsOf = (c: GateCase, reads: CardRead[]) => {
  const exact: string[] = []
  const calls: { k: number, card: readonly [number, number], golden: readonly [number, number] }[] = []
  const theirs = new Map(c.drags.map((d) => [d.output, [d.dragged, d.judged] as const]))
  const read = new Set(reads.map((r) => r.k))
  for (const r of reads) {
    const g = theirs.get(r.k)
    if (!r.drag && !g) continue
    if (!r.drag || !g) exact.push(`output ${r.k}: ${r.drag ? `a call the reference does not make (${r.drag.join(', ')})` : `no call where the reference makes one (${g!.join(', ')})`}`)
    else calls.push({ k: r.k, card: r.drag, golden: g })
  }
  for (const d of c.drags) if (!read.has(d.output)) exact.push(`output ${d.output}: not read, the reference makes a call there`)
  const off = calls.filter((x) => x.card[0] !== x.golden[0] || x.card[1] !== x.golden[1])
  return { exact, calls, off }
}

// The awaited submits an output past which an attempt stops (a round trip costs 3.7 to 5.9 ms in play), and (step 6) a
// proof past which it stops: an attempt's batches may take SUBMITS an output and PROOF a proof more (the review of step
// 6, 2): a shot with a proof every source frame (2.5 outputs a frame) is allowed 0.1 an output more by the proofs.
// (Step 8a: moved here from tests/gate/gate.gpu.test.ts. Since 2a3a4ea tests/gate/attempt.gpu.test.ts prints them
// beside each attempt and holds none: gate.gpu.test.ts holds them on default, every output, on its timed attempts.)
export const SUBMITS = 0.1
export const PROOF = 0.25
/** (step 7, the lead, 2026-12-11) and a dragged call: its 98 tiles take 1.4 to 1.6 ms of the 5090 inside the 30 ms aim at
 * every change of source frame, so a batch holds fewer outputs; 1902-162 stood at 0.133 against 0.128 with no allowance. */
export const CALL = 0.05
export const allowed = (outputs: number, proofs: number, calls = 0) => SUBMITS + PROOF * proofs / outputs + CALL * calls / outputs
/** (the review of step 5, 2) The cases tests/gate/gate.gpu.test.ts judges again in an attempt's batches: they cross
 * source frames, so a frame's passes run on a later output of a batch, read its own records there (frameAt of k > 0),
 * and borrow `sums` between the windows of the output before and the dilation (the comparing runs cut a batch at each
 * source frame and never run that path). The two-track case with stuck pixels, and the two whose stuck rows the
 * reviewer's stale-frame mutant moved (1902-162 by 130 differences, 1901-616 by 65). With 1901-288 (held to the flat
 * SUBMITS) they are the attempts whose awaited submits an output gate.gpu.test.ts holds, on default, every output. */
export const ATTEMPTS = ['1901-319', '1902-162', '1901-616', '1903-812', '1899-672']

const NEVER: Rules = { stop: () => undefined, end: REFERENCE.end }
const SCORED = ['made up', 'moved', 'dragged', 'judged', 'blob', 'stuck blob', 'torn blob', 'torn twice', 'carried blob', 'carried lasting', 'border blob'] as const satisfies readonly (keyof Scores)[]
const runningOf = (rows: readonly Pick<Row, 't' | 'torn twice' | 'carried lasting'>[]) => rows.map((r) => `${r.t} ${r['torn twice']} ${r['carried lasting']}`)

/** The words a case's decision has: stopped, choose's lines and `why`; unstopped, the problem of every row. */
export const wordsOfCase = (c: GateCase) => ({
  stopped: { lines: c.why.slice(1), why: c.reason === null ? 'moved' : `refused: ${c.reason.replace(/^moved ruled out: /, '')}` },
  unstopped: c.unstopped ? { why: `refused: ${c.unstopped.problem}` } : undefined,
})

/** (step 8a) A decision of the host's rules (moved.ts `gateOf`'s `end`) against the case's: the stop row, `torn twice`
 * and `carried lasting` of every row, every score, choose's lines and the words. Where every moving track is a
 * translation (`plain`) all of it is the reference's; else what moved (a score or a row's running value) goes to `loose`
 * and the stop, the lines and the words stay exact. With `own` (the card's own dragged pairs) the scores `dragged` and
 * `judged` go to `loose` where they differ (their calls are held by `dragsOf`). What `decisionOf` asks of the rows it
 * feeds, and what tests/gate/attempt.gpu.test.ts asks of an attempt's own decision. */
export const decisionAgainst = (c: GateCase, what: string, d: Pick<Decision, 'stop' | 'rows' | 'scores' | 'lines' | 'why'>, rows: GateCase['rows'], scores: GateCase['scores'], stop: number | null, words: { lines?: string[], why: string }, own = false) => {
  const plain = c.tracks.every((t) => !t.moves || t.model === 'translation')
  const exact: string[] = [], loose: string[] = []
  const dragScore = (k: string) => own && (k === 'dragged' || k === 'judged')
  if ((d.stop ?? null) !== stop) exact.push(`${what}: stop row ${d.stop ?? null} against ${stop}`)
  const mine = runningOf(d.rows), theirs = runningOf(rows)
  const first = mine.findIndex((x, i) => x !== theirs[i])
  if (mine.length !== theirs.length || first >= 0) (plain ? exact : loose).push(`${what}: rows (t, torn twice, carried lasting) ${mine.length} against ${theirs.length}, first unlike: ${mine[first] ?? '-'} against ${theirs[first] ?? '-'}`)
  for (const k of SCORED) if (d.scores[k] !== scores[k]) (plain && !dragScore(k) ? exact : loose).push(`${what}: ${k} ${d.scores[k]} against ${String(scores[k])}`)
  if (words.lines && JSON.stringify(d.lines) !== JSON.stringify(words.lines)) exact.push(`${what}: lines ${JSON.stringify(d.lines)} against ${JSON.stringify(words.lines)}`)
  if (d.why !== words.why) exact.push(`${what}: ${d.why} against ${words.why}`)
  return { exact, loose }
}

/** The card's own rows of a whole case (every output read, as the card gave them), each `dragged` call's pair at the
 * output it closes on (the reference's, or with `own` the card's: step 7), through moved.ts `gateOf` in batches of 7,
 * stopped and with no stop: the stop row, `torn twice` and `carried lasting` of every row, every score, the verdict,
 * choose's lines and the words, against the case (`decisionAgainst`). Where every moving track is a translation all of
 * it is the reference's; else `loose` lists what moved (a score or a row's running value) and the stop, the verdict and
 * the words stay exact. With `own`, the scores `dragged` and `judged` go to `loose` where they differ (their calls are
 * held by `dragsOf`); the verdict, the stop and the words stay exact. */
export const decisionOf = (c: GateCase, reads: CardRead[], own = false) => {
  const plain = c.tracks.every((t) => !t.moves || t.model === 'translation')
  const exact: string[] = [], loose: string[] = []
  const drag = new Map(c.drags.map((d) => [d.output, [d.dragged, d.judged] as const]))
  const byK = new Map(reads.map((r) => [r.k, r]))
  const outputs: Output[] = c.outputs.map((o, k) => {
    const r = byK.get(k)
    if (!r) throw new Error(`output ${k} not read`)
    return { t: o.t, drag: own ? r.drag : drag.get(k), ...(o.t !== Math.floor(o.t) && { counts: countsOf(ownOf(r)) }) }
  })
  const judge = (what: string, rules: Rules, rows: GateCase['rows'], scores: GateCase['scores'], stop: number | null, words: { lines?: string[], why: string }) => {
    const g = gateOf(c.count, rules)
    for (let i = 0; i < outputs.length && !g.feed(outputs.slice(i, i + 7)); i += 7);
    const d = g.end()
    const x = decisionAgainst(c, what, d, rows, scores, stop, words, own)
    exact.push(...x.exact)
    loose.push(...x.loose)
    return d
  }
  const w = wordsOfCase(c)
  const d = judge('stopped', REFERENCE, c.rows, c.scores, c.stop, w.stopped)
  if (d.verdict !== c.mode) exact.push(`verdict ${d.verdict} against ${c.mode}`)
  const u = c.unstopped && judge('unstopped', NEVER, c.unstopped.rows, c.unstopped.scores, null, w.unstopped!)
  return { plain, exact, loose, verdict: d.verdict, why: d.why, stop: d.stop, unstopped: u?.why, dragged: d.scores.dragged, judged: d.scores.judged }
}

/** (the review of step 6, 3) Whether the card's carried alone refuses a case the reference refused by carried: its rows
 * with no `dragged` pair (none of the 16 subset cases is refused by carried alone: the two that carried refuses are over
 * the dragged bound too, so an empty proof would leave them refused by dragged), through the host's rules; and the same
 * rows with carried emptied, what an empty proof would give. undefined: the reference did not refuse it by carried. */
export const carriedAlone = (c: GateCase, reads: CardRead[]) => {
  if (!c.reason?.includes('holding still')) return undefined
  const byK = new Map(reads.map((r) => [r.k, r]))
  const decide = (empty: boolean) => {
    const g = gateOf(c.count, REFERENCE)
    const outputs: Output[] = c.outputs.map((o, k) => {
      const r = byK.get(k)
      if (!r) throw new Error(`output ${k} not read`)
      return { t: o.t, ...(o.t !== Math.floor(o.t) && { counts: countsOf(ownOf(empty ? { ...r, carried: 0, carriedMost: 0 } : r)) }) }
    })
    for (let i = 0; i < outputs.length && !g.feed(outputs.slice(i, i + 7)); i += 7);
    const d = g.end()
    return { verdict: d.verdict, stop: d.stop, why: d.why }
  }
  return { carried: decide(false), empty: decide(true) }
}
