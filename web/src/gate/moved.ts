/** The host's rules of a moved attempt (slice 6, step 2; tabgate1 design 2.2 (13), (14)): the rows of the outputs, in
 * order, judged as cli.py and evaluate.py judge them at af9a153: `evaluate.made_up`'s running values across rows
 * (ev:598-600 `torn twice`, ev:469-472 and 596-597 `carried lasting`, ev:561-563 the dragged motions), the stop of a
 * moved attempt (cli:406, `_patch(row, False)`, cli:299-318), then `problem` (cli:346-351) and nothing to gain
 * (cli:414-417) on the scores (ev:615-631), with the reference's words. Pure: no card, no DOM. The card's counts become
 * a row's shares elsewhere (`meanOf`, order.ts). */

import { IDENTITY, power } from '../host.ts'
import { nearest } from '../record/timeline.ts'

/** cli.WHOLE, DRAGGED, JUDGED, BLOB, TORN, TORN_ONCE, CARRIED, BORDER; evaluate.WINDOW, PERSIST */
export const WHOLE = 0.01
export const DRAGGED = 0.1
export const JUDGED = 50
export const BLOB = 100
export const TORN = 16
export const TORN_ONCE = 64
export const CARRIED = 50
export const BORDER = 16
export const WINDOW = 15
export const PERSIST = 24

/** One row of `made_up` (ev:601-605), with the reference's own keys: shares are float32 means made doubles, blobs are
 * integer window maxima. A moved attempt has no `classes`, so no class keys. `repetition` (ev:602) is computed by the
 * reference and bounded nowhere (cli.py only prints its mean, cli:480): the tab does not make it, and a row carries the reference's
 * value only where the rows are the reference's own (the golden replay). */
export type Row = {
  't': number, 'made up': number, 'moved': number, 'repetition'?: number, 'blob': number, 'ghost': number,
  'ghost blob': number, 'stuck': number, 'stuck blob': number, 'torn blob': number, 'torn twice': number,
  'carried blob': number, 'carried lasting': number, 'border blob': number, 'held back': number,
  'held back twice': number,
}
/** What one output gives of its own; `torn twice` and `carried lasting` run across rows and are the host's. */
export type Counts = Omit<Row, 't' | 'torn twice' | 'carried lasting'>
/** One output in order: its time, the (dragged, judged) of the three outputs ending at it when a change of source
 * frame closes there (ev:562, whole instants too), and its counts (none at a whole instant: it makes no row). */
export type Output = { t: number, drag?: readonly [number, number], counts?: Counts }

/** The scores a decision reads (ev:616-631), of the rows up to the stop. */
export type Scores = {
  'made up': number, 'moved': number, 'dragged': number, 'judged': number, 'blob': number, 'stuck blob': number,
  'torn blob': number, 'torn twice': number, 'carried blob': number, 'carried lasting': number, 'border blob': number,
}

/** Python's '.nf' of a float: the double's exact value correctly rounded, as `toFixed` does, but an exact half goes
 * to the even digit where `toFixed` takes the larger. A double lies exactly halfway at n digits only when x 2^(n + 1)
 * is an odd integer (then x 10^n = j 5^n / 2 with j odd), so that is the one case mended; x 10^n is then exact.
 * Shares and percents only: x >= 0, x 10^n under 2^53. */
export const pyFixed = (x: number, digits: number) => {
  // (pin1) the powers by products: 2^(n + 1) is exact, and so is 10^n for n <= 22
  const half = x * power(2, digits + 1)
  if (!Number.isInteger(half) || half % 2 === 0) return x.toFixed(digits)
  const low = Math.floor(x * power(10, digits))
  return ((low % 2 === 0 ? low : low + 1) / power(10, digits)).toFixed(digits)
}
/** Python's '.n%': the double times 100 (one rounding, as CPython's formatter does), then '.nf'. */
export const pyPercent = (x: number, digits: number) => `${pyFixed(x * 100, digits)}%`

/** User percentages can include decimals even where the reference limit is an integer. */
export const limitText = (share: number) => `${Number((share * 100).toPrecision(12))}%`

/** Python's sum() of floats from 3.12 on (builtin_sum: 0 + the first, then Neumaier's compensated sum, the
 * compensation added once at the end): the means of `made_up` are this over the row count, not a plain running sum. */
export const pySum = (xs: readonly number[]) => {
  if (!xs.length) return 0
  let s = xs[0]!, c = 0
  for (let i = 1; i < xs.length; i++) {
    const x = xs[i]!, t = s + x
    c += Math.abs(s) >= Math.abs(x) ? (s - t) + x : (x - t) + s
    s = t
  }
  return c !== 0 && Number.isFinite(c) ? s + c : s
}

type PatchKey = 'blob' | 'stuck blob' | 'torn twice' | 'torn blob' | 'carried lasting' | 'border blob'
/** The patch bounds of `_patch(row, False)` in its order (cli:299-318; `held back twice` needs layers, cli:314), each
 * with its bound and its words of a value. */
export const PATCHES: readonly { key: PatchKey, bound: number, says: (v: number) => string }[] = [
  { key: 'blob', bound: BLOB, says: (v) => `a patch of ${v} made up pixels in a ${WINDOW} px window, over ${BLOB}` },
  { key: 'stuck blob', bound: BLOB, says: (v) => `a patch of ${v} pixels held in place though the frames show them moving, in a ${WINDOW} px window, over ${BLOB}` },
  { key: 'torn twice', bound: TORN, says: (v) => `a tear of ${v} pixels held in place though a frame shows them moving and nothing near them holds, in a ${WINDOW} px window of two outputs within ${PERSIST} frames, over ${TORN}` },
  { key: 'torn blob', bound: TORN_ONCE, says: (v) => `a tear of ${v} pixels held in place though a frame shows them moving and nothing near them holds, in a ${WINDOW} px window of one output, over ${TORN_ONCE}` },
  { key: 'carried lasting', bound: CARRIED, says: (v) => `a drawing of ${v} pixels moved though the frames show it holding still, in a ${WINDOW} px window, over ${CARRIED} in two frame pairs or more` },
  { key: 'border blob', bound: BORDER, says: (v) => `a moving picture torn at its edge: ${v} pixels that no other frame shows, in a ${WINDOW} px window, over ${BORDER}` },
]
/** cli.problem's words after the patches, and `_attempt`'s nothing to gain (cli:350-351, 416-417). */
export const draggedSays = (dragged: number, limit = DRAGGED) => `${pyPercent(dragged, 1)} of the motions are taken back by the next frame, over ${limitText(limit)}`
export const wholeSays = (madeUp: number) => `made up ${pyPercent(madeUp, 2)} of the frame, over ${pyPercent(WHOLE, 1)}`
export const gainSays = (changes: number) => `it changes ${pyPercent(changes, 2)} of the picture, under ${pyPercent(IDENTITY, 1)}: nothing to gain`

/** cli._patch(row, False): the first patch bound crossed (all strict: `>`), in words, or undefined. The stop test of
 * a moved attempt; on the scores it is the first part of `problem`. */
export const patchOf = (made: Row | Scores) => {
  for (const p of PATCHES) if (made[p.key] > p.bound) return p.says(made[p.key])
  return undefined
}
/** cli.problem without classes: the patches, then `judged >= JUDGED and dragged > DRAGGED`, then `made up > WHOLE`. */
const problemOf = (s: Scores) => patchOf(s)
  ?? (s.judged >= JUDGED && s.dragged > DRAGGED ? draggedSays(s.dragged) : undefined)
  ?? (s['made up'] > WHOLE ? wholeSays(s['made up']) : undefined)
/** `_attempt`'s share of the picture changed, one piece: (0.0 + moved n) / n, as cli:414-415 takes it (no case
 * found where it is not the mean to the bit, but it is the reference's form). */
const changesOf = (s: Scores, rows: number) => (0 + s.moved * rows) / rows
/** `_attempt`'s nothing to gain (cli:415-417, only after `problem` gave nothing): changes < IDENTITY; no rows, no
 * test (`moved[1] and ...`). */
const gainOf = (s: Scores, rows: number) => {
  if (!rows) return undefined
  const changes = changesOf(s, rows)
  return changes < IDENTITY ? gainSays(changes) : undefined
}

/** What decides: the stop test of a row and the words of the end, or undefined. */
export type Rules = { stop: (row: Row) => string | undefined, end: (s: Scores, rows: number) => string | undefined }
export const REFERENCE: Rules = { stop: patchOf, end: (s, rows) => problemOf(s) ?? gainOf(s, rows) }

export type Decision = {
  verdict: 'moved' | 'repeat'
  /** 'moved', or `refused: <words>` */
  why: string
  /** What choose adds to the order's reason (cli:413, 457-464): `moved ruled out: <words>`, then, when the held
   * drawing ruled it out and layers are off (cli.AUTO_LAYERS), the line that says layers are not tried. */
  lines: string[]
  /** The index of the row the stop fired on (undefined when none did) */
  stop: number | undefined
  rows: Row[]
  scores: Scores
}

/** The words choose adds after a carried refusal with layers off (cli:460-464): made['carried lasting'] > CARRIED. */
export const DOOR = 'layers are switched off: the held drawing is not tried under layers'

/** Each pair contributes its smaller patch. Keep only unpaired peaks above the running maximum.
 * These snapshots can be restored when an earlier output is held. */
export type Running = {
  readonly tears: readonly (readonly [number, number])[], readonly twice: number
  readonly peak: ReadonlyMap<number, number>, readonly lasting: number
}
export const START: Running = { tears: [], twice: 0, peak: new Map(), lasting: 0 }
/** The running values once the output at `t` of source frame `n` with these counts is shown (evaluate's `running`,
 * ev:588-593): `from` is left as it is, so a caller can read a row as if shown and then not show it. */
export const shownOf = (from: Running, t: number, n: number, c: Pick<Counts, 'torn blob' | 'carried blob'>): Running => {
  // Two higher peaks at least two frames apart would already have raised lasting.
  let { peak, lasting, tears, twice } = from
  const carried = c['carried blob']
  if (carried > (peak.get(n) ?? lasting)) {
    const next = new Map(peak)
    next.set(n, carried)
    for (const [m, v] of peak) if (Math.abs(m - n) >= 2) lasting = Math.max(lasting, Math.min(carried, v))
    for (const [m, v] of next) if (v <= lasting) next.delete(m)
    peak = next
  }
  // At most one tear still in reach can exceed twice, even when both came from the same drawing.
  const torn = c['torn blob']
  const prior = tears[0]
  if (prior && t - prior[0] > PERSIST) tears = []
  if (torn > twice) {
    if (tears.length) twice = Math.min(torn, tears[0]![1])
    if (torn > twice) tears = [[t, torn]]
    else if (tears[0]![1] === twice) tears = []
  }
  return { tears, twice, peak, lasting }
}
/** The row of the output at `t`: its counts and the running values `s` it is read with. */
export const rowOf = (t: number, c: Counts, s: Running): Row => ({
  't': t, 'made up': c['made up'], 'moved': c.moved, 'repetition': c.repetition, 'blob': c.blob, 'ghost': c.ghost,
  'ghost blob': c['ghost blob'], 'stuck': c.stuck, 'stuck blob': c['stuck blob'], 'torn blob': c['torn blob'],
  'torn twice': s.twice, 'carried blob': c['carried blob'], 'carried lasting': s.lasting, 'border blob': c['border blob'],
  'held back': c['held back'], 'held back twice': c['held back twice'],
})
type Scored = Exclude<keyof Row, 'repetition'>
/** made_up's scores (ev:711-720) of the rows shown, the running values as they end and the dragged motions summed. */
export const scoresOf = (rows: readonly Row[], s: Running, dragged: number, judged: number): Scores => {
  let blob = 0, stuck = 0, torn = 0, carried = 0, border = 0
  for (const r of rows) {
    blob = Math.max(blob, r.blob)
    stuck = Math.max(stuck, r['stuck blob'])
    torn = Math.max(torn, r['torn blob'])
    carried = Math.max(carried, r['carried blob'])
    border = Math.max(border, r['border blob'])
  }
  const mean = (key: Scored) => pySum(rows.map((r) => r[key])) / Math.max(rows.length, 1)
  return {
    'made up': mean('made up'), 'moved': mean('moved'), 'dragged': dragged / Math.max(judged, 1), 'judged': judged,
    blob, 'stuck blob': stuck, 'torn blob': torn, 'torn twice': s.twice,
    'carried blob': carried, 'carried lasting': s.lasting, 'border blob': border,
  }
}

/** One moved attempt's rows, taken in order as the card returns them, in batches. `feed` gives true once the stop
 * fired: the rest of that batch and every later batch is dropped (the reference breaks there, ev:613-614, so neither
 * its counts nor its dragged motions count). `end` decides on the rows kept. `count` is the shot's frames. */
export const gateOf = (count: number, rules: Rules = REFERENCE) => {
  const rows: Row[] = []
  let state = START, dragged = 0, judged = 0, stop: number | undefined

  const take = (o: Output) => {
    if (o.drag) { dragged += o.drag[0]; judged += o.drag[1] }
    if (o.t === Math.floor(o.t)) return false
    const c = o.counts
    if (!c) throw new Error(`no counts for the output at ${o.t}`)
    state = shownOf(state, o.t, nearest(o.t, count), c)
    rows.push(rowOf(o.t, c, state))
    if (rules.stop(rows.at(-1)!) === undefined) return false
    stop = rows.length - 1
    return true
  }

  return {
    rows,
    get stopped() { return stop !== undefined },
    feed: (batch: Iterable<Output>) => {
      if (stop !== undefined) return true
      for (const o of batch) if (take(o)) return true
      return false
    },
    end: (): Decision => {
      const scores = scoresOf(rows, state, dragged, judged)
      const wrong = rules.end(scores, rows.length)
      // the scores up to a stop row cross what that row crossed (every bound is a maximum or a running value)
      if (stop !== undefined && wrong === undefined) throw new Error('the stop fired and the scores pass')
      if (wrong === undefined) return { verdict: 'moved', why: 'moved', lines: [], stop, rows, scores }
      const lines = [`moved ruled out: ${wrong}`, ...(scores['carried lasting'] > CARRIED ? [DOOR] : [])]
      return { verdict: 'repeat', why: `refused: ${wrong}`, lines, stop, rows, scores }
    },
  }
}
