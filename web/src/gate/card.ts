/** The gate's rows on the card (slice 6, steps 4 to 7; tabgate1 design 2.2 (8) to (10), (12), 2.3): for each source frame
 * of a moved attempt the follows word (src/wgsl/gate.wgsl: each moving track's strict, may and lone pixels) and, where an
 * output reads it, the holds proof (src/wgsl/holds.wgsl, the evidence's entries on frames in the store, the
 * lighting's grids finished on the card, the plane of one bit a pixel); for each output, beside the engine's output of
 * it, the mask word (bad, ghost, apart, stuck, torn, carried, bare), the masks' counts, each maximum in a 15 x 15
 * window except apart, and the bare block's depth (cli._bare). The outputs go in batches, each read back by
 * one mapped read of the counts and optional reach in its last submit. The edge bands of the sides that the motion says
 * will be filled ride along, once per frame, and those of any other side that was filled follow. Every row an output has
 * on the card is `Own`; `countsOf` makes moved.ts `Counts` of it. (Step 7) Each output's detail map into a ring of
 * three, and at each change of source frame the `dragged` call of the last three outputs (src/wgsl/drag.wgsl,
 * src/gate/drag.ts): its (dragged, judged) comes back with the output it closes on. */

import type { Gpu, Pace } from '../device.ts'
import type { Engine } from '../render/index.ts'
import type { Plan } from '../render/host.ts'
import type { Weighted } from '../submit.ts'
import type { Counts } from './moved.ts'
import type { MotionChecks, Shot } from './follows.ts'

import type { Repair } from '../source/host.ts'
import type { Size } from '../source/size.ts'
import type { Hold } from './holds.ts'
import type { Piece as EdgePiece } from './policy.ts'
import type { Fill, Pair, Reading } from './seam.ts'

import { mapForRead } from '../completion.ts'
import { allOf, bind, compute, eachOf, moduleOf, oncePerDevice, pipeline, uniform } from '../device.ts'
import { f32, H, MOST_MOVING, W } from '../host.ts'
import { PACK_UNIT, SERIES, SERIES_MS } from '../link/measure.ts'
import { STEP } from '../pace.ts'
import { FAR } from '../render/host.ts'
import gateWgsl from '../wgsl/gate.wgsl?raw'
import shift from '../wgsl/shift.wgsl?raw'
import { renderShader } from '../render/shaders.ts'
import dragWgsl from '../wgsl/drag.wgsl?raw'
import { hann } from '../seeds/host.ts'
import { fftCode, twiddles } from '../seeds/transform.ts'
import { CALL_PASSES, CALL_RAN, CALL_WORDS, closes, DETAIL_ROWS, DRAGGED_AT, GROUP, JUDGED_AT, MOST_CALLS, noiseOf, PAIRS, PEAK, RECORD, slotOf, sourceBand, SPECTRUM_BYTES, SURFACE_BYTES, TEXTURED, TEXTURED_PIXELS, TEXTURE_AT, TILE, TILES } from './drag.ts'
import { holdsShader, tabTable } from './evidence.ts'
import { ALL_RANKS, ALL_RECORD, carryAt, FRAME_RECORD, frameAt, frameWords, HOLDS, identityWords, IDENT, motionChecks, movingOf, onlyLead, outputAt, outputWords, REACH, TAG, translationMinimum, wordsOf } from './follows.ts'
import { carriedAt, CARRY, carryWords, CELLS, holdsBefore, IDENTITY_AT, identityRecord, jobAt, jobRecords, jobWords, leadReading, othersOf, planWords, proofSides, recordAt, weightAt } from './holds.ts'
import { CH, CW, GRID, meanOf, OFF } from './order.ts'
import { bandsOf, BAND_WORDS, filledPieces, foreseen, matchOf, readBands, REACH_WORDS } from './seam.ts'
import { seamOn, seamPipes } from './seam-card.ts'
import { AIM, FIRST } from './submits.ts'

/** The mask word's bits (gate.wgsl); bit 7 is a block centre, 8 to 31 are free. */
export const MASK = { bad: 0, ghost: 1, apart: 2, stuck: 3, torn: 4, carried: 5, bare: 6 } as const
/** The bits whose window maxima are made: bad, ghost, stuck, torn, carried and bare. */
export const BOXED = (1 << MASK.bad) | (1 << MASK.ghost) | (1 << MASK.stuck) | (1 << MASK.torn) | (1 << MASK.carried) | (1 << MASK.bare)
/** evaluate.WINDOW */
export const WINDOW = 15
/** The words of one output's results (gate.wgsl): [0, 8) the count of each mask bit, [8, 16) each bit's most in a window,
 * then the rows each pass covered (`PASSES` in order from DONE: each must be H, a frame's passes only on the first
 * output of its source frame in the batch, 0 on the others), then at TAGGED the mask bands whose holds plane was another
 * making's than the output read (must be 0), and (step 7) at DETAIL the rows of its detail map made (DETAIL_ROWS where
 * the card makes `dragged`, else 0). Then the block depth and the rows its dispatch covered. */
export const RESULT_WORDS = 32
export const COUNT = 0, MOST = 8, DONE = 16, TAGGED = 23, DETAIL = 24, BLOCK_DEPTH = 25, BLOCK_DONE = 26, SEAM_REACH = 27
export const PASSES = ['masks', 'rows', 'windows', 'stuck', 'follows', 'heldRows', 'heldColumns'] as const
/** The outputs one batch holds at most (its results). */
export const MOST_OUTPUTS = 64
/** The proofs one batch holds at most, and each one's words after the outputs' results (holds.wgsl): [2 s] the
 * lighting's rows of side s, [2 s + 1] its pixels, [4 + s] the told test's rows, [6] the plane's rows, [7] faults,
 * [8 + 4 s + c] the pixels side s's cells count in channel c, [8 + 4 s + 3] the grid's workgroups run on side s. */
export const MOST_HOLDS = 16
export const HOLD_WORDS = 16
export const holdWordsAt = (job: number) => MOST_OUTPUTS * RESULT_WORDS + job * HOLD_WORDS
/** (step 7) Each `dragged` call's words after the proofs' (src/gate/drag.ts CALL_WORDS), and the words of the whole
 * results. */
export const callWordsAt = (call: number) => holdWordsAt(MOST_HOLDS) + call * CALL_WORDS
export const RESULTS = callWordsAt(MOST_CALLS)
/** The bytes of the outputs' counts and reach, and of the edge bands: up to four sides of every neighbouring frame. */
export const resultsSize = (seam = false) => 4 * (RESULTS + (seam ? MOST_OUTPUTS * REACH_WORDS : 0))
export const bandsSize = 4 * MOST_OUTPUTS * 2 * FAR * 4 * BAND_WORDS
const BANDS_PER_PIECE = 8
/** The pieces one submit holds at most (the query set's 2 x PIECES stamps), and the uniform's entries (a piece may take
 * two for the phases of a drag check; an edge band takes two). */
export const PIECES = 512
const ENTRIES_MOST = 2 * PIECES
// Share one mapping on a slow card without combining the submissions.
// Four groups can keep the full queue of sixteen single passes in flight.
const STAMP_GROUP = 4
const STAMP_SLOTS = Math.ceil(SERIES / STAMP_GROUP)
const STAMP_BYTES = STAMP_GROUP * 16
// One final mapping per live card. Four outputs with edge tables fit
// alongside ordinary timings and bands. Larger batches use a one-off read.
const finalBytes = (timestamps: boolean, seam?: boolean) => seam ? 65536 : resultsSize() + (timestamps ? 16 * PIECES : 0)
/** One band's entry of the gate's uniform, at a dynamic offset (WebGPU's default alignment). */
const ENTRY = 256

/** The rows the card gives of an output between source frames, as the reference rows them (ev:601-604): shares by
 * `meanOf`, blobs the window maxima. */
export const OWN = ['made up', 'moved', 'blob', 'ghost', 'ghost blob', 'stuck', 'stuck blob', 'torn blob', 'carried blob', 'border blob'] as const
export type Own = Pick<Counts, typeof OWN[number]>
/** The rows a moved attempt has as zeros by construction: `held back` and `held back twice` need a front layer (`front`),
 * and a moved attempt has none (cli:407 passes front=None, then ev:587-590 make them 0). So has `border blob`, the pixels
 * of a moving layer that no other frame shows, unless a graphic is kept in place: then it is `doubtMost`.
 * `repetition` (ev:602) the reference computes and never bounds (design 1.2): the tab does not make it. */
export const UNLAYERED = { 'held back': 0, 'held back twice': 0 } as const
/** One output's counts as the card gave them; `drag` (step 7) the (dragged, judged) of the `dragged` call that closes
 * at this output, where one does (moved.ts `Output.drag`), from a call every pass of which ran whole. */
export type Read = {
  bad: number, ghost: number, apart: number, stuck: number, torn: number, carried: number,
  badMost: number, ghostMost: number, stuckMost: number, tornMost: number, carriedMost: number,
  /** cli._bare in reference order, most in one window, total count and block depth. */
  bare: readonly [number, number, number],
  /** With a graphic to keep in place: most of the ghosts in one window, those that render.wgsl's `keep` doubts and those of
   * the filled border. */
  doubtMost?: number,
  pieces?: (Fill & EdgePiece)[],
  drag?: readonly [number, number],
}

export const ownOf = (r: Read, pixels = W * H): Own => ({
  'made up': meanOf(r.bad, pixels), 'moved': meanOf(r.apart, pixels), 'blob': r.badMost, 'ghost': meanOf(r.ghost, pixels),
  'ghost blob': r.ghostMost, 'stuck': meanOf(r.stuck, pixels), 'stuck blob': r.stuckMost, 'torn blob': r.tornMost,
  'carried blob': r.carriedMost, 'border blob': r.doubtMost ?? 0,
})

/** A whole row's counts: the card's and the zeros of UNLAYERED, every value the card must make a number given by it: the
 * host never judges an unmeasured row as a zero. */
export const countsOf = (own: Own): Counts => {
  const c: Counts = { ...UNLAYERED, ...own }
  for (const k of OWN) {
    if (typeof c[k] !== 'number' || Number.isNaN(c[k])) throw new Error(`gate: the row has no ${k}`)
  }
  return c
}

// ---- the batch planner (pure)

/** An output's kind of engine job: its cost differs (a zoom reads 64 texels a pixel; a still lead moves nothing). */
export type OutputKind = 'pan' | 'zoom' | 'still'
/** A proof's kinds (holds.wgsl, and the evidence's entries it runs unchanged). */
export type HoldKind = 'warpRows' | 'holdsLight' | 'holdsShift' | 'cellMedians' | 'holdsGrid' | 'pairBits' | 'holdsBits'
export type Kind = 'prepare' | OutputKind | 'follows' | 'heldRows' | 'heldColumns' | 'masks' | 'stuck' | 'rows' | 'windows' | 'patches' | HoldKind | 'detail' | 'drag' | 'seam'
/** A source frame's passes (on the first output made from it): its follows, then ALONE's dilation in two halves. */
const FRAME_PASSES: Kind[] = ['follows', 'heldRows', 'heldColumns']
const FOLLOW_ONLY: Kind[] = ['follows']
const SELECTIVE_PASSES: Kind[] = ['masks', 'follows', 'stuck']
/** Only diagnostic reads need to materialize the mask of qualifying window centres. */
const PATCHES: Kind[] = ['patches']
const WINDOWS: Kind[] = ['rows', 'windows']
const BANDED: Record<'all' | 'edge' | 'mask' | 'empty', Kind[]> = {
  all: ['masks', 'stuck'], edge: ['masks'], mask: ['masks'], empty: [],
}
const windowsOf = (passes: keyof typeof BANDED = 'all') => passes === 'all' || passes === 'edge'
/** The passes whose work grows with each moving track: they read every track's records, and a track that is not a
 * translation per pixel (on the integrated GPU follows took 156 ms a frame with one translation, 188 with a
 * similarity, 267 with two translations). */
const BY_TRACKS: Kind[] = ['follows', 'stuck', 'warpRows', 'holdsLight', 'holdsShift', 'cellMedians', 'pairBits', 'holdsBits']
/** A shot's moving tracks as the costs tell them apart: [translations, others]. */
export type Moving = readonly [number, number]
/** A unit of one output's work in order: an engine job (one plan slot, never cut) or a gate pass of H rows; `moving`
 * the shot's moving tracks for a pass of BY_TRACKS. A proof's unit (before the output it serves): `hold` its index in
 * the batch's proofs, `side` its neighbour (0 n - 1, 1 n + 1), `first` its band while unmeasured (the cells: 4 cell rows
 * of 40). (Step 7) The detail of an output: DETAIL_ROWS rows; a `dragged` call: its TILES tiles as rows, `most` of them a
 * piece (the tiles whose spectra the card holds at once). Edge bands: `pairs`, one a row. */
export type Unit = {
  kind: Kind, output: number, rows: number, job: boolean, copied?: boolean, moving?: Moving, selective?: boolean, strictOnly?: boolean
  hold?: number, side?: number, first?: number, most?: number, pairs?: Pair[]
}
/** A proof as the planner lays it out: its index in the batch, its present sides (sidesOf), whether the lead's step to
 * each is a translation. Live checks can then filter the neighbour in the lighting pass. */
export type HoldUnits = Hold & { hold: number, sides: number[], plain: boolean[] }
/** Rows [y0, y0 + rows) of unit `unit`, estimated at `est` ms at its kind's slowest (Infinity: no reading yet). */
export type Piece = { unit: number, y0: number, rows: number, est: number }
export type At = { unit: number, y0: number }
/** What the card measured of each cost (`keyOf`), ms on the card's clock, kept by the caller across attempts as the
 * order keeps `perRow` (`learn` makes it):
 * - `told`: the last RECENT readings as the card read them, [rows, ms] (a cost made by hand has none: its `seen` at its
 *   `rows` stands for them);
 * - `rows`: the largest piece among them;
 * - `seen`: the readings of the pieces of `rows` and of those of about half its rows of work or more (CLOSE), in order,
 *   each priced at `rows` (`pricedAt`);
 * - `ms`: the slowest of `seen`;
 * - `floor`: f9e6436's cost, which a card that does not pack is planned by too (`perRow`): the largest piece ever read
 *   and the last RECENT readings of that size;
 * - `packs` (masks only): whether the card packs, kept while the readings cannot tell and no larger piece is read
 *   (`packsOf`). */
export type Costs = Partial<Record<string, {
  rows: number, ms: number, seen?: number[], told?: (readonly [number, number])[], floor?: { rows: number, seen: number[] }, packs?: boolean
}>>
/** The cost a unit is measured and planned by: its kind, and for a pass of BY_TRACKS the shot's moving tracks too, so
 * that a shot of more tracks, or of tracks that are not translations, is never planned by a simpler shot's readings
 * (it starts unmeasured: FIRST rows a track). */
export const keyOf = (u: Pick<Unit, 'kind' | 'moving' | 'selective' | 'strictOnly' | 'copied'>) =>
  u.moving ? `${u.kind} ${u.moving[0]}+${u.moving[1]}${u.selective ? ' selected' : u.strictOnly ? ' strict' : ''}` : u.copied ? 'prepare copied' : u.kind
/** The readings a kind's cost is the slowest of: the device's first output (its pipelines cold) read 36 to 49 ms on
 * the 5090 where the next read under 1, and as the slowest ever it held every later batch to one output. */
export const RECENT = 16
/** The submit's bounds: `aim` ms, `slots` engine jobs (the engine's plan slots: every job written before its submit
 * needs its own), `cap` pieces (the query set's stamps, and the uniform's entries: each edge band counts as one), and
 * `band` the most rows of a pass's piece (H in play, where the aim alone cuts a pass; a test cuts every pass at band
 * edges with fewer, since a measured pass runs whole on both adapters and only the first output's first bands would ever
 * cross one). `lone`: the outputs of a batch at most where every piece goes alone: one without the card's clock, which
 * sends nothing while a piece is on its way. */
export type Room = { aim: number, slots: number, cap: number, band?: number, lone?: number }

/** A proof's units for one output in order. In live mode a translation
 * shares its row sums inside lighting. Every side still supplies its own
 * cells, grid, and pixel evidence before the plane is written. */
export const holdUnitsOf = (h: HoldUnits, output: number, moving: Moving, live = false): Unit[] => {
  const unit = (kind: HoldKind, side: number | undefined, rows: number): Unit => ({
    kind, output, rows, job: false, hold: h.hold, ...(BY_TRACKS.includes(kind) && { moving }), ...(side !== undefined && { side }), ...(kind === 'cellMedians' && { first: 4 }),
  })
  const units: Unit[] = []
  for (const s of h.sides) {
    if (live && h.plain[s]) units.push(unit('holdsShift', s, H))
    else units.push(unit('warpRows', s, H), unit('holdsLight', s, H))
    units.push(unit('cellMedians', s, CH), unit('holdsGrid', s, 1), unit('pairBits', s, H))
  }
  units.push(unit('holdsBits', undefined, H))
  return units
}

/** An output's units: the proofs to run before it (`holds`); when the output before it was of another source frame, its
 * frame prepared; its engine job; then, for such an output, its frame's passes (they bind the output's plan, so they
 * follow its job); the output's passes; (step 7) its detail map (`detail`: it reads the engine's moved picture and
 * border, which the next job writes over) and the `dragged` call that closes at it (`drag`), which reads the details of
 * this output and the two before. `moving`: the shot's moving tracks (`Moving`; none: one translation).
 * With a budget, keep only the first batch and stop at the first output it cannot take. */
export const unitsOf = (outputs: {
  kind: OutputKind, prepare: boolean, clearOnly?: boolean, copySide?: number, follows?: boolean, passes?: keyof typeof BANDED, joined?: boolean, selective?: boolean, strictOnly?: boolean, isolate?: boolean,
  holds?: HoldUnits[], detail?: boolean, drag?: boolean,
}[], moving: Moving = [1, 0], readingsOnly = false, budget?: { costs: Costs, room: Room }): Unit[] => {
  const units: Unit[] = []
  const batch = budget && budgetOf(budget.costs, budget.room)
  // Widen only when each pass goes alone. Keep the cost of a packed batch unchanged.
  const most = readingsOnly && budget && !batch?.grouped && measuredRow(budget.costs) ? LIVE_GROUP : GROUP
  const limit = Math.min(outputs.length, batch?.limit ?? Infinity)
  for (let output = 0; output < limit; output++) {
    const o = outputs[output]!, start = units.length
    if (o.holds) for (const h of o.holds) units.push(...holdUnitsOf(h, output, moving, readingsOnly))
    if (o.prepare && !o.clearOnly) units.push({ kind: 'prepare', output, rows: 1, job: true, ...(o.copySide !== undefined && { copied: true }) })
    units.push({ kind: o.kind, output, rows: 1, job: true })
    const add = (kind: Kind) => units.push({
      kind, output, rows: H, job: false, ...(BY_TRACKS.includes(kind) && { moving }),
      ...(o.selective && { selective: true }), ...(o.strictOnly && kind === 'follows' && { strictOnly: true }),
    })
    if (o.selective) SELECTIVE_PASSES.forEach(add)
    else {
      if (o.follows ?? o.prepare) (o.isolate || o.strictOnly ? FOLLOW_ONLY : FRAME_PASSES).forEach(add)
      BANDED[o.joined ? 'edge' : o.passes ?? 'all'].forEach(add)
    }
    if (windowsOf(o.passes)) for (const kind of readingsOnly ? PATCHES : WINDOWS) units.push({ kind, output, rows: H, job: false })
    if (o.detail) units.push({ kind: 'detail', output, rows: DETAIL_ROWS, job: false })
    if (o.drag) units.push({ kind: 'drag', output, rows: TILES, job: false, most, first: DRAG_FIRST })
    if (batch && !batch.take(units, start, output)) {
      if (output) units.length = start
      break
    }
  }
  return units
}
/** The tiles of a `dragged` call's first piece while its cost is unmeasured (a tile's chain is about 20 dispatches). */
export const DRAG_FIRST = 2
// Three rows twice leave one full row of measured work for the peak choice.
const LIVE_GROUP = 3 * GROUP
const measuredRow = ({ drag }: Costs) => drag?.told?.length === RECENT && drag.rows >= GROUP

/** The median of readings (the upper one of an even count). */
const typicalOf = (ms: number[]) => {
  if (ms.length < 2) return ms[0]!
  const sorted = ms.slice()
  if (ms.length > RECENT || ms.includes(Number.NaN)) sorted.sort((a, b) => a - b)
  else for (let i = 1; i < sorted.length; i++) {
    const v = sorted[i]!
    let j = i
    while (j && sorted[j - 1]! > v) { sorted[j] = sorted[j - 1]!; j-- }
    sorted[j] = v
  }
  return sorted[sorted.length >> 1]!
}
/** ms a row of a unit's cost at its slowest recent reading and at its typical one: a reading of k steps of Chrome's clock
 * is a time under k + 1 (src/pace.ts). On a card that does not pack (the integrated GPU, where a submit over about
 * 100 ms freezes the desktop) the slowest is f9e6436's too where that is slower (`floor`): while the masks word is no,
 * no piece is ever longer than f9e6436's learn made it from the same readings, and a stall that cut a pass stands for
 * good, as it did. Where both words are yes (a first 64-row masks piece, then a 0 ms one of the 1,016 rows left, until
 * the next whole pass) the floor is off while f9e6436 still plans by its own costs. */
const perRow = (costs: Costs, u: Unit, grouped?: boolean) => {
  // A full copy can price the first shorter job, never the reverse.
  const c = costs[keyOf(u)] ?? (u.copied ? costs.prepare : undefined)
  if (!c) return undefined
  const packed = grouped ?? packs(costs)
  const f = packed ? undefined : c.floor
  const cost = { most: Math.max((c.ms + STEP) / c.rows, f ? (Math.max(...f.seen) + STEP) / f.rows : 0), typical: (typicalOf(c.seen ?? [c.ms]) + STEP) / c.rows }
  if (packed && u.kind === 'drag' && c.rows >= GROUP && c.told) {
    // Wider pieces can exclude single rows. Fast partial rows can also outvote them.
    // Packing runs one row at a time, so keep its own fixed costs in the estimate.
    const row: number[] = []
    for (const [tiles, ms] of c.told) if (tiles === GROUP) row.push(ms)
    if (row.length) {
      cost.most = Math.max(cost.most, (Math.max(...row) + STEP) / GROUP)
      cost.typical = Math.max(cost.typical, (typicalOf(row) + STEP) / GROUP)
    }
  }
  return cost
}
/** A piece's rows from y0: a job whole; a pass's band of the rows its slowest reading fits in the aim, unmeasured FIRST
 * rows (a track's: of a pass of BY_TRACKS, FIRST over the moving tracks; the unit's own `first` where it has one),
 * `band` rows at most. By rows, not rows of work (`pricedAt`): where the idle rows of a workgroup cost as much as the
 * others, a band may take up to 15 rows more than its estimate counts, 8% of a band of 200 rows. */
export const spanOf = (u: Unit, y0: number, costs: Costs, aim: number, band = H) =>
  spanAt(u, y0, u.rows === 1 ? undefined : perRow(costs, u)?.most, aim, band, !packs(costs) && measuredRow(costs))
const spanAt = (u: Unit, y0: number, per: number | undefined, aim: number, band = H, widen = false) => {
  if (u.rows === 1) return 1
  const tracks = u.moving ? Math.max(1, u.moving[0] + u.moving[1]) : 1
  const rows = Math.min(u.rows - y0, band, u.most ?? Infinity, per ? Math.max(1, Math.floor(aim / per)) : Math.max(1, Math.floor((u.first ?? FIRST) / tracks)))
  // Recheck the current measurements and reserve a row even if the price changes partway through a call.
  if (rows > GROUP && u.kind === 'drag' && per) {
    if (!widen) return GROUP
    return GROUP * Math.max(1, Math.floor(Math.min(rows, u.rows - y0 - GROUP, SERIES_MS / per) / GROUP))
  }
  return rows
}
/** A unit's `rows` at their typical reading, and at most: a unit cut in pieces by what the card holds (`most`, a call's
 * tiles) stalls in one piece, as `packOf` prices a submit's pieces (the review of step 7, 2: every piece of a call priced
 * at the slowest, 98 / 14 x 4.8 ms over the aim of 30, ended a batch before every call). */
export const estOf = (u: Unit, rows: number, costs: Costs) => estimate(u, rows, perRow(costs, u))
const estimate = (u: Unit, rows: number, per: Est | undefined): Est => {
  if (!per) return { most: Infinity, typical: Infinity }
  const typical = per.typical * rows
  return { most: u.most ? typical + (per.most - per.typical) * Math.min(rows, u.most) : per.most * rows, typical }
}
/** Pieces packed in one submit, estimated together: each at its typical reading, and one of them (the one that would
 * add the most) at its slowest. A reading far over its kind's usual is a stall of the card in one piece (the 5090's
 * follows read 10.9 and 16.5 ms where they read 1 to 3): every kind's slowest summed, as if each piece of a submit
 * stalled, held the 5090's batches to 9.9 outputs and its awaited submits to 0.101 an output, over the 0.1 line. */
type Est = { most: number, typical: number }
export const packOf = () => {
  let typical = 0, stall = 0
  // (unmeasured, Infinity - Infinity would be NaN)
  const over = (e: Est) => (e.most === Infinity ? Infinity : e.most - e.typical)
  return {
    with: (e: Est) => typical + e.typical + Math.max(stall, over(e)),
    add: (e: Est) => {
      typical += e.typical
      stall = Math.max(stall, over(e))
    },
  }
}

/** Whether the card packs pieces into one submit (the masks cost's `packs`; from its readings for a cost made by hand).
 * The integrated GPU's packed submits ran 10 to 100 times over their estimates (src/link/measure.ts), and its masks pass
 * reads 4 to 5 ms: there every piece goes alone. */
export const packs = (costs: Costs) => {
  const c = costs.masks
  return c !== undefined && (c.packs ?? packsOf(c))
}
/** The masks cost's word on packing: yes once its typical piece (the median of `seen`, as `estOf` takes it), priced at
 * H rows, reads under PACK_UNIT; no once two pieces or more of `seen` read over PACK_UNIT as read, and every one of them
 * (a piece takes no longer than its pass); else as `before`: no at first and after a piece larger than the cost's (as
 * f9e6436 started its cost again; kept, a 0 ms 1,016-row piece's yes held 15 whole passes of 4.4 ms longer than
 * f9e6436's, with the floor off: the verification of costs2's repair, 1). By the median: one 0 ms reading (two equal
 * stamps) of a piece of half the pass or more, or of the whole pass, priced under PACK_UNIT and turned the integrated
 * GPU's packing on (the verification of costs1's repair, 2); the price is one more fast piece on the 5090 after a
 * stall. By two: a stall left alone in `seen` by the tails after it stopped the 5090's packing, and with it the ageing
 * of the stall (`perRow`). A tail of a few rows is not in `seen`, and pieces too small to tell keep the word: a 13-row
 * piece reads 0 or one STEP on both cards, 5.5 ms priced whole, and the passes in bands of 13 went every piece alone,
 * 597 awaited submits an output (the card run gate3 of costs1). */
export const packsOf = (c: NonNullable<Costs[string]>, before = false) => {
  const seen = c.seen ?? [c.ms]
  if (pricedAt('masks', c.rows, typicalOf(seen), H) + STEP <= PACK_UNIT) return true
  if (!before) return false
  if (!c.told) return !(seen.length > 1 && Math.min(...seen) > PACK_UNIT)
  const work = workOf('masks', c.rows)
  let read = 0
  for (const [rows, ms] of c.told) {
    if (rows !== c.rows && !(work <= CLOSE * rows)) continue
    if (!(ms > PACK_UNIT)) return true
    read++
  }
  return read < 2
}

// Only full rows of tiles may establish that the dense pass takes at
// most two clock steps. An upper median needs a strict majority.
const cheapReversal = (c: Costs[string]) => {
  if (!c) return false
  if (!c.told) return c.rows === GROUP && typicalOf(c.seen ?? [c.ms]) <= 2 * STEP
  let balance = 0
  for (const [rows, ms] of c.told) if (rows === GROUP) balance += ms <= 2 * STEP ? 1 : -1
  return balance > 0
}

/** The next submit from `at`: its pieces in order while they fit the aim together (`packOf`), its engine jobs within
 * the slots and its pieces within the cap (so a piece unmeasured or over the aim goes alone); on a card that does not
 * pack, one. */
export const nextSubmit = (units: Unit[], at: At, costs: Costs, room: Room) => {
  const together = packs(costs)
  const widen = !together && measuredRow(costs)
  const pieces: Piece[] = []
  const pack = packOf()
  let { unit, y0 } = at, jobs = 0, held = 0
  // Only this synchronous plan can reuse a price. A readback can teach the next call a different one.
  let priced = -1, per: Est | undefined
  while (unit < units.length) {
    const u = units[unit]!
    if (priced !== unit) {
      per = perRow(costs, u, together)
      priced = unit
    }
    const rows = spanAt(u, y0, per?.most, room.aim, room.band, widen), est = estimate(u, rows, per)
    held += u.kind === 'seam' ? rows : 1
    if (pieces.length && (pack.with(est) > room.aim || jobs + (u.job ? 1 : 0) > room.slots || held > room.cap)) break
    pieces.push({ unit, y0, rows, est: est.most })
    pack.add(est)
    jobs += u.job ? 1 : 0
    y0 += rows
    if (y0 >= u.rows) {
      unit++
      y0 = 0
    }
    if (!together) break
  }
  return { pieces, next: { unit, y0 } }
}

const priceOutput = (units: Unit[], costs: Costs, grouped: boolean, start = 0) => {
  let typical = 0, stall = 0, peak = -Infinity, jobs = 0
  let proofs: Set<number> | undefined
  for (let i = start; i < units.length; i++) {
    const u = units[i]!
    const e = estimate(u, u.rows, perRow(costs, u, grouped))
    typical += e.typical
    stall = Math.max(stall, e.most - e.typical)
    peak = Math.max(peak, e.most)
    if (u.job) jobs++
    if (grouped && u.hold !== undefined) (proofs ??= new Set()).add(u.hold)
  }
  return { est: { typical, most: typical + stall }, peak, jobs, proofs }
}

/** The estimate of units together (as `packOf` takes them): the sum of their typical readings and the stall of one. */
export const togetherOf = (units: Unit[], costs: Costs): Est => priceOutput(units, costs, packs(costs)).est

/** The outputs one batch takes at most on a card that takes every piece alone, and the ms of work they may hold. The card
 * stands idle at a batch's end until the browser reports. A stopped attempt has made at most this much for nothing. */
export const LONE_OUTPUTS = 4
export const LONE_MS = 48

const budgetOf = (costs: Costs, room: Room) => {
  const grouped = packs(costs)
  const pack = packOf(), holds = new Set<number>()
  let jobs = 0, pieces = 0, ms = 0
  const take = (units: Unit[], start: number, output: number) => {
    const { est, peak, jobs: added, proofs } = priceOutput(units, costs, grouped, start)
    jobs += added
    if (!grouped) {
      ms += est.typical
      return !output || (ms <= LONE_MS && jobs <= room.slots)
    }
    pieces += units.length - start
    if (!(peak <= room.aim) || pack.with(est) > room.aim || jobs > room.slots || pieces > room.cap ||
      holds.size + (proofs?.size ?? 0) > MOST_HOLDS) return false
    pack.add(est)
    if (proofs) for (const h of proofs) holds.add(h)
    return true
  }
  return { take, grouped, limit: grouped ? MOST_OUTPUTS : room.lone ?? LONE_OUTPUTS }
}

/** How many of the outputs (their units in order) one batch takes: as many whole outputs as one submit holds by the
 * estimates (`packOf`), at least one (cut over several submits when it does not fit one), at most MOST_OUTPUTS, and
 * their proofs at most MOST_HOLDS. On a card that takes every piece alone, a few of measured kinds. */
export const batchOf = (units: Unit[], costs: Costs, room: Room) => {
  const outputs = units.length ? units.at(-1)!.output + 1 : 0
  if (!outputs) return 0
  const batch = budgetOf(costs, room)
  const limit = Math.min(outputs, batch.limit)
  const byOutput: Unit[][] = []
  for (const u of units) {
    const k = u.output
    if (k >= 0 && k < limit) (byOutput[k] ??= []).push(u)
  }
  let taken = 0
  for (; taken < limit; taken++) {
    if (!batch.take(byOutput[taken] ?? [], 0, taken)) return Math.max(1, taken)
  }
  return taken
}

/** The rows one workgroup of a kind's dispatch covers: the gate's passes, the detail map and the proof's passes over rows
 * run 16 x 16 workgroups, ceil(rows / 16) of them in y, the invocations past the piece's rows idle (gate.wgsl,
 * holds.wgsl, evidence.wgsl; gateDetail still loads its whole tile). The proof's cells (CW workgroups a cell row) and a
 * dragged call's tiles grow one by one; an engine job and a grid are one piece of one row. */
const BY_16: Kind[] = ['follows', 'heldRows', 'heldColumns', 'masks', 'stuck', 'rows', 'windows', 'patches', 'detail', 'warpRows', 'holdsLight', 'holdsShift', 'pairBits', 'holdsBits']
const workOf = (key: string, rows: number) => (BY_16.includes(key.split(' ')[0] as Kind) ? 16 * Math.ceil(rows / 16) : rows)
/** A reading of `rows` rows priced at `to` rows or more: (ms + STEP) x to's rows of work / rows - STEP. An upper bound
 * of what `to` rows take when a piece's time is a fixed part and a part that grows with its rows of work, whether the
 * idle rows of a workgroup cost as much as the others or nothing (the second review of step 8a, 2: by rows alone 176
 * rows priced at 193 came 7.7% under, the 193 doing 208 rows of work); its fixed part counted to/rows times. */
export const pricedAt = (key: string, rows: number, ms: number, to: number) => rows === to ? ms : price(rows, ms, workOf(key, to))
const price = (rows: number, ms: number, work: number) => (ms + STEP) * work / rows - STEP
/** How many times at most pricing a reading at the largest piece's rows multiplies it, for the reading to count: its
 * rows about half the largest's rows of work or more (539 of a pass of 1,080 rows, 1,088 of work: 2.02 times), never a
 * tail of a few rows (1 row in bands of 13 would be 16 times, a stall of the cost's own making). */
export const CLOSE = 2.25

/** A reading told to the costs (under `keyOf` its unit; `Costs`): it joins the last RECENT whatever its size, and the
 * cost is the slowest of those of the largest piece among them and of those that pricing at it multiplies CLOSE times
 * at most, so priced: a band joins whichever way it reads, and a tail of a few rows neither raises nor lowers it. On a
 * card that packs a stall ages out after RECENT readings of any size; on one that does not, `floor` keeps it as
 * f9e6436 did (`perRow`). (The review of step 8a, 2: one stalled whole reading, the pass then cut in bands never kept,
 * stood for good. Its repair 5d56d17 kept a smaller piece only when faster, and on a pass cut in bands the cost slid to
 * the fastest: the second review, 1. Without the largest piece's own readings, a window of pieces under 8 rows of a
 * 16-row kind had none: the cost -Infinity, bands of 1 row for good: the verification of its repair, 1.) */
export const learn = (costs: Costs, key: string, rows: number, ms: number) => {
  const c = costs[key]
  const before = c ? (c.told ?? (c.seen ?? [c.ms]).map((m) => [c.rows, m] as const)) : []
  const told = before.slice(1 - RECENT)
  told.push([rows, ms])
  let most = rows
  for (const [r] of told) most = Math.max(most, r)
  const seen: number[] = []
  let work: number | undefined
  for (const [r, m] of told) {
    if (r === most) seen.push(m)
    else if ((work ??= workOf(key, most)) <= CLOSE * r) seen.push(price(r, m, work))
  }
  const f = c && (c.floor ?? { rows: c.rows, seen: c.seen ?? [c.ms] })
  const floor = !f || rows > f.rows ? { rows, seen: [ms] } : rows === f.rows ? { rows, seen: [...f.seen, ms].slice(-RECENT) } : f
  const now = { rows: most, ms: Math.max(...seen), seen, told, floor }
  costs[key] = key === 'masks' ? { ...now, packs: packsOf(now, c && most <= c.rows ? c.packs : undefined) } : now
}

// ---- the card

const run = (job: Weighted, pass: GPUComputePassEncoder) => (typeof job === 'function' ? job : job[0])(pass)

const ENTRIES = ['gateMasks', 'gateFollows', 'gateFollowsShift', 'gateFollowsSelected', 'gateHeldRows', 'gateHeldColumns', 'gateStuck', 'gateRows', 'gateWindows', 'gateBlockDepth', 'gatePatches'] as const

const passPipes = oncePerDevice(async (device, reference: boolean) => {
  const s = (binding: number, type: GPUBufferBindingType) => ({ binding, visibility: 4, buffer: { type } })
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, texture: { sampleType: 'uint', viewDimension: '2d-array' } },
      s(1, 'read-only-storage'), s(2, 'uniform'), s(3, 'read-only-storage'), s(7, 'storage'), s(8, 'storage'),
      s(11, 'storage'), s(12, 'storage'), s(13, 'storage'),
      { binding: 14, visibility: 4, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: GATE_BYTES } },
      s(15, 'storage'),
    ],
  })
  const module = await moduleOf(device, 'gate.wgsl', [renderShader, shift, gateWgsl].join('\n'))
  const make = (entryPoint: string, on?: GPUBindGroupLayout) => compute(device, {
    label: entryPoint, layout: on ? device.createPipelineLayout({ bindGroupLayouts: [on] }) : 'auto',
    compute: { module, entryPoint, constants: { REFERENCE: reference ? 1 : 0, BOXED, HOLDS, TAG, IDENT } },
  })
  const made = await allOf({
    pipes: eachOf(ENTRIES, (e) => make(e, layout)), detailPipe: make('gateDetail', layout), diagonal: make('gateDiagonal'),
  })
  return { layout, ...made }
})

/** (step 7) `dragged`'s pipelines: drag.wgsl after arithmetic.wgsl and fft.wgsl (the seeds' transform, unchanged) at N =
 * TILE, each entry on its own layout ('auto'), through device.ts's cache. */
const DRAG_ENTRIES = ['dragTexture', 'dragRowsAB', 'dragRowsC', 'dragWithin', 'dragAcross', 'dragInverse', 'dragInverseDense', 'dragTops', 'dragMerge', 'dragSpan', 'dragDecide'] as const
type DragEntry = typeof DRAG_ENTRIES[number]
const dragPipes = (device: GPUDevice) => {
  const code = fftCode + '\n' + dragWgsl
  return eachOf(DRAG_ENTRIES, (e) => e === 'dragInverseDense'
    ? pipeline(device, 'drag dragInverseDense', code, { N: TILE, GROUP, BOUNDED: 0 }, 'dragInverse')
    : pipeline(device, `drag ${e}`, code, { N: TILE, GROUP }, e))
}
/** drag.wgsl's Drag, one piece's entry with the source frequencies on the second pass. */
const DRAG_BYTES = 64

/** The proof's pipelines: the evidence's entries and holds.wgsl's, from one module, each on its own layout ('auto': each
 * entry binds what it reads, at most 7 storage buffers), through device.ts's cache. */
const HOLD_ENTRIES: HoldKind[] = ['warpRows', 'holdsLight', 'holdsShift', 'cellMedians', 'holdsGrid', 'pairBits', 'holdsBits']
const holdPipes = (device: GPUDevice, tab: boolean, unit16: number) => {
  return eachOf(HOLD_ENTRIES, (e) => pipeline(device, `holds ${e}`, holdsShader, { TAB: tab ? 1 : 0, HOLDS, TAG, UNIT16: unit16 }, e === 'pairBits' ? 'holdsPair' : e))
}

type Seam = 'full' | 'unsearched'
/** What `gateOn` runs on an engine of `source` whose codes have the scale `unit16`. A caller can ask for it ahead of the
 * first attempt. */
export const gatePipes = (device: GPUDevice, source: Engine['source'], unit16: number, seam?: Seam, drags = true) => allOf({
  passes: passPipes(device, source === 'reference'),
  holds: holdPipes(device, source === 'tab', unit16),
  drags: drags ? dragPipes(device) : Promise.resolve(undefined),
  seam: seam ? seamPipes(device, source === 'reference', seam === 'full') : Promise.resolve(undefined),
})

/** gate.wgsl's Gate, one band's entry: 16 words. */
const GATE_BYTES = 64
/** evidence.wgsl's U, one band's entry of a proof's pass: 16 words. */
const U_BYTES = 64
/** gate.wgsl NONE: a neighbour past the shot's ends, an output that reads no proof, a lead decided per pixel */
const NONE = 0xffffffff

/** One output for the gate: the engine's plan of it, tau, `base` as the engine takes it, and its shot (every track's
 * matrices and the shot's length: the follows and stuck passes read each moving track, not the lead alone); `k` (step 7)
 * its place among the attempt's outputs, from 0 (whole instants and those past the shot's ends too): which outputs a
 * `dragged` call takes and where it closes follow from it. Plans and shots stay immutable across batches. */
export type Job = { plan: Plan, tau: number, base?: number, shot: Shot, k?: number }

const dragSizes = (spread = 1, live = false) => ({
  ring: (2 * spread + 1) * W * DETAIL_ROWS * 4, blocks: (live ? LIVE_GROUP : GROUP) * 256 * 3 * 8,
  spectra: live ? 0 : 2 * GROUP * SPECTRUM_BYTES, surfaces: live ? 0 : GROUP * SURFACE_BYTES,
  records: MOST_CALLS * TILES * RECORD * 4,
  tables: twiddles(TILE).byteLength + hann(TILE).byteLength, uniforms: 32,
})
const proofSizes = (tab: boolean, others: number) => {
  return {
    cells: MOST_HOLDS * 2 * CELLS * 4, grid: MOST_HOLDS * 2 * GRID * 4,
    plan: planWords(MOST_HOLDS, others) * 4, table: tab ? tabTable({ row: [0, 0, 0], offsets: [0, 0, 0] }).byteLength : 0,
  }
}
/** The bytes a gate card holds at its most (its `bytes` once every batch of a shot ran), from the sizes alone: on a
 * device with timestamps or not, for a shot of `moving` moving tracks, with the proof's buffers when some output reads
 * a proof (`proof`: a 'tab' engine's or the reference's, `others` the moving tracks besides the lead); `drags` and `spread` as
 * `gateOn`'s (an attempt's card always makes them). */
export const cardBytes = (o: { timestamps: boolean, moving: number, readingsOnly?: boolean, proof?: { tab: boolean, others: number }, drags?: boolean, spread?: number, seam?: boolean }) => {
  const sum = (x: Record<string, number>) => Object.values(x).reduce((s, v) => s + v, 0)
  const timestamps = o.timestamps ? 16 * PIECES + (o.readingsOnly ? STAMP_BYTES * STAMP_SLOTS : 0) : 0
  return 2 * W * H * 4 + resultsSize(o.seam) + (o.seam ? bandsSize : 0) + ENTRIES_MOST * ENTRY + timestamps
    + (o.readingsOnly ? finalBytes(o.timestamps, o.seam) : 0)
    + wordsOf(Math.max(1, o.moving)) * 4 + (o.proof ? sum(proofSizes(o.proof.tab, o.proof.others)) : 0) + (o.drags === false ? 0 : sum(dragSizes(o.spread, o.readingsOnly)))
}

/** The gate's passes on one engine (its device, its store and source). `costs` the caller keeps across attempts;
 * `pace` is asked before every submit (the player's word); `band` (tests) the most rows of a pass's piece (Room);
 * `repair` (a 'tab' engine) the repair its frames are read through, which the proof's passes need. `proofs` false
 * (measurement only: what the proofs cost) makes none and reads carried as nothing, which the reference does not.
 * `batch(outputs, uploading)` shares an outstanding history upload with only its first readback.
 * It takes as many of the outputs as one batch holds (one shot's: their frames, and their source frames'
 * neighbours, in the engine's store), runs them with every submit awaited, and gives each its counts; a pass that did
 * not cover every row, a proof that did not run whole, more than MOST_MOVING moving tracks, or any card error
 * the caller's scopes catch, fails the attempt: nothing is read as a zero. The card assumes it alone uses the engine's
 * P between batches (`forget` after any other use), and between its outputs borrows the engine's moved picture and its
 * border's `n` as the proof's scratch (nothing reads them outside an output's own job and passes). A batch of another
 * Shot than the last makes its first frame's follows again, even of the same frame, and its proofs afresh: a Shot is
 * never changed once given (tracks estimated again are a new Shot).
 * (Step 7) Every output's detail map and every `dragged` call: each Job must carry its place `k`, a batch's outputs in a
 * row and each attempt's outputs given from 0 in order. A call at k reads the details of k - 2 and k - 1 (`spread` places
 * apart: drag.ts `spreadOf`), made in this batch or kept from the last batch of the same Shot that came back; when they are not on the card, or any pass of the
 * call did not run whole, the batch fails: a pair is never read as (0, 0). `drags` false (the tests of steps 4 to 6
 * only, which give no `k`): no detail and no call, and no Read carries `drag`; an attempt never sets it. */
export const gateOn = async (g: Gpu, e: Engine, opt: {
  /** Throw if the shot expired while its programs were compiling. */
  beforeAllocate?: () => void
  costs?: Costs, pace?: Pace, submitMs?: number, band?: number, repair?: Repair, proofs?: boolean, drags?: boolean, spread?: number, standardCalls?: ReadonlySet<number>, seam?: Seam,
  /** All primary reversal endpoints in this attempt. Together with standardCalls these determine exactly which details are read. */
  primaryCalls?: ReadonlySet<number>
  /** Decoded samples before resizing. Pixel aspect changes presentation only. */
  sourceSize?: Size,
  /** Only the output readings are needed. Omit provably empty checks and unused diagnostic follow words and tile records. */
  readingsOnly?: boolean
  /** Optional diagnostic copies of the last proof's two lighting fields, before the next neighbour reuses them. */
  lighting?: GPUBuffer
  /** Weigh each frequency of `dragged` by its strength over the noise, and each motion by the detail in its tile that tells it.
   * The reference weighs all alike: a codec's faint blocks, which stick to the screen in flat areas, then count for more than
   * a thin line, and a tile with a few specks of dust or with lines along the way for as much as one full of detail. */
  byStrength?: boolean
} = {}) => {
  const { device } = g
  const drags = opt.drags !== false, spread = opt.spread ?? 1
  const planned = opt.readingsOnly && opt.primaryCalls ? new Set([...opt.primaryCalls, ...opt.standardCalls ?? []]) : undefined
  const needsDetail = (k: number) => drags && (!planned || planned.has(k) || planned.has(k + spread) || planned.has(k + 2 * spread))
  if (drags && opt.readingsOnly && (e.sides.tmp === e.sides.v || e.sides.tmp.size < 2 * LIVE_GROUP * SPECTRUM_BYTES ||
    e.sides.n.size < LIVE_GROUP * SURFACE_BYTES)) throw new Error('gate: insufficient reversal scratch')
  // The seams find theirs made.
  const { passes: { layout, pipes, detailPipe, diagonal }, holds: hp, drags: dp } = await gatePipes(device, e.source, e.sides.unit16, opt.seam, drags)
  opt.beforeAllocate?.()
  const shifts = new Map<GPUBuffer, GPUBindGroup>()
  const shiftBoth = (pass: GPUComputePassEncoder, plan: GPUBuffer) => {
    let group = shifts.get(plan)
    if (!group) {
      group = bind(device, diagonal, [undefined, undefined, undefined, plan, undefined, e.sides.P, e.sides.moved])
      shifts.set(plan, group)
    }
    pass.setPipeline(diagonal)
    pass.setBindGroup(0, group)
    pass.dispatchWorkgroups(W / 16, Math.ceil(H / 16))
  }
  const tab = e.source === 'tab'
  const frequencies = sourceBand(opt.sourceSize)
  const costs = opt.costs ?? {}
  if (opt.band !== undefined && !(Number.isInteger(opt.band) && opt.band >= 1)) throw new Error(`gate: a band of ${opt.band} rows`)
  const aim = Math.min(AIM, opt.submitMs ?? AIM)
  if (!(aim > 0)) throw new Error('Invalid GPU submission target.')
  const lone = g.timestamps ? LONE_OUTPUTS : 1
  const room: Room = { aim, slots: e.slots, cap: PIECES, band: opt.band ?? H, lone }

  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  const mask = device.createBuffer({ size: W * H * 4, usage })
  // The gate already binds eight storage buffers. Place the detail ring
  // after the dilation and row sums so a mask pass can write both.
  const sizes = drags ? dragSizes(spread, opt.readingsOnly) : undefined
  const sums = device.createBuffer({ size: W * H * 4 + (sizes?.ring ?? 0), usage })
  const results = device.createBuffer({ size: resultsSize(opt.seam !== undefined), usage })
  const bands = opt.seam && device.createBuffer({ size: bandsSize, usage })
  const params = device.createBuffer({ size: ENTRIES_MOST * ENTRY, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const query = g.timestamps ? device.createQuerySet({ type: 'timestamp', count: 2 * PIECES }) : undefined
  const resolved = query && device.createBuffer({ size: 16 * PIECES, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stage = (size: number) => device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const spare = query && opt.readingsOnly ? Array.from({ length: STAMP_SLOTS }, () => stage(STAMP_BYTES)) : []
  const finals = opt.readingsOnly ? [stage(finalBytes(g.timestamps, !!bands))] : []
  const owned = [mask, sums, results, params, ...spare, ...finals, ...(bands ? [bands] : []), ...(resolved ? [resolved] : [])]
  const search = opt.seam === 'full'
  const seam = bands ? await seamOn(device, e, params, bands, ENTRY, search, opt.readingsOnly).catch((err) => {
    owned.forEach((b) => b.destroy())
    query?.destroy()
    throw err
  }) : undefined
  // A live reversal follows the whole output and all its lighting and detail passes.
  // Each piece finishes both inverses before the next piece, output or seam can reuse tmp and n.
  // Only diagnostic calls own their spectra and surfaces.
  const dragBuffers = sizes
    ? (() => {
        const size = sizes
        const table = (data: Float32Array) => {
          const b = device.createBuffer({ size: data.byteLength, usage })
          device.queue.writeBuffer(b, 0, data)
          return b
        }
        const batch = new DataView(new ArrayBuffer(size.uniforms))
        ;[TILE, TILE, TILE / 2 + 1, W].forEach((v, i) => batch.setUint32(4 * i, v, true))
        // the zero fft.wgsl's pinned cmul takes: the bits of +0, written (tests/pinned-zero.test.ts)
        batch.setFloat32(20, 0, true)
        batch.setFloat32(24, 1 / (TILE * TILE), true)
        return {
          ...(size.spectra && {
            spectra: device.createBuffer({ size: size.spectra, usage }),
            surfaces: device.createBuffer({ size: size.surfaces, usage }),
          }),
          blocks: device.createBuffer({ size: size.blocks, usage }),
          records: device.createBuffer({ size: size.records, usage }),
          tw: table(twiddles(TILE)), hann: table(hann(TILE)),
          batch: uniform(device, batch),
        }
      })()
    : undefined
  // Remember every drawing number for detecting changes, even when no call reads the output's detail.
  // A slot becomes known only after its batch completes, as for `prepared`.
  let ring: ({ shot: Shot, k: number, n: number, slot: number, empty: boolean } | undefined)[] = []
  // the calls of the last batch that came back: the output each closes on (in the batch) and its records' index
  let lastCalls: { output: number, call: number }[] = []
  // bind groups of the drag passes, by shader and piece entry (the buffers never change)
  const dragBinds: Partial<Record<DragEntry, GPUBindGroup>>[] = []
  const holdBinds = new Map<string, GPUBindGroup>()
  const stillBinds = new Map<GPUBuffer, GPUBindGroup>()
  const movedBinds = new Map<GPUBuffer, GPUBindGroup>()
  const bindingsFor = (plan: GPUBuffer, moved: GPUBuffer, buffer: GPUBuffer) => {
    const groups = moved === e.sides.P ? stillBinds : movedBinds
    const cached = groups.get(plan)
    if (cached) return cached
    const bindings = device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: e.sides.store },
        ...([[1, e.sides.table], [2, e.sides.colour], [3, plan], [7, moved], [8, e.sides.v], [11, mask], [12, results], [13, sums], [15, buffer]] as const)
          .map(([binding, buffer]) => ({ binding, resource: { buffer } })),
        { binding: 14, resource: { buffer: params, size: GATE_BYTES } },
      ],
    })
    groups.set(plan, bindings)
    return bindings
  }
  // the follows word, the holds plane and the host's records (src/gate/follows.ts), sized by the moving tracks: made
  // again larger when a shot has more than it holds
  let follow: { buffer: GPUBuffer, holds: number, recordScratch: Uint32Array } | undefined
  const room4 = (moving: number) => {
    if (follow && moving <= follow.holds) return follow
    const old = follow
    follow = undefined
    prepared = undefined
    plane = undefined
    stillBinds.clear()
    movedBinds.clear()
    holdBinds.clear()
    old?.buffer.destroy()
    const holds = Math.max(1, moving)
    // A frame has two neighbours. Its record space also fits any one output or carry table.
    const recordScratch = new Uint32Array(2 * holds * FRAME_RECORD)
    const buffer = device.createBuffer({ size: wordsOf(holds) * 4, usage })
    try {
      device.queue.writeBuffer(buffer, IDENT * 4, identityWords())
    } catch (error) {
      buffer.destroy()
      throw error
    }
    follow = { buffer, holds, recordScratch }
    return follow
  }
  const movingOfShot = new WeakMap<Shot, number[]>()
  const movingIn = (shot: Shot) => {
    if (!movingOfShot.has(shot)) movingOfShot.set(shot, movingOf(shot.tracks))
    return movingOfShot.get(shot)!
  }
  // When only a prefix fits, the next batch offers the same plans again. Their
  // drawing, bracket and geometry stay fixed, but the proof texture and pass history can change.
  type Geometry = {
    shot: Shot, n: number, carried: boolean, checks?: MotionChecks, onlyLead?: boolean
    proof?: ReturnType<typeof proofSides>, picture?: { kind: OutputKind, a: number, b: number }
  }
  const geometry = new WeakMap<Plan, Geometry>()
  const geometryOf = ({ plan, shot }: Job): Geometry => {
    const saved = geometry.get(plan)
    if (saved?.shot === shot) return saved
    const info = { shot, n: plan.n, carried: opt.proofs !== false && carriedAt(shot, plan) }
    geometry.set(plan, info)
    return info
  }
  // the source frame whose working values P holds, and the shot whose follows of it the follows word holds (the word
  // is of the shot's tracks, not of the frame alone): set only once a batch that made them has come back from the card
  // (a batch that throws, even while it is encoded, leaves them unknown)
  type FrameRecord = { n: number, at: number, shared: boolean }
  let prepared: { n: number, shot: Shot, lead: number, base: number, tau: number, bands: Reading[], followed: MotionChecks, frame?: FrameRecord } | undefined
  let plane: { n: number, shot: Shot, lead: number, base: number, tau: number, tag: number } | undefined
  let tags = 0
  // An interrupted proof can leave completion flags in the output mask.
  let dirty = true
  // Unlike the mask, these buffers belong only to the proof. Its plan grows with the number of other tracks.
  let proof: { cells: GPUBuffer, grid: GPUBuffer, plan: GPUBuffer, table?: GPUBuffer, others: number, scratch: Float32Array } | undefined
  const proofRoom = (others: number) => {
    if (proof && others <= proof.others) return proof
    if (tab && !opt.repair) throw new Error('gate: a tab engine\'s proof needs the repair of its frames')
    const size = proofSizes(tab, others)
    const scratch = new Float32Array(jobWords(others))
    const keep = proof
    const fresh: GPUBuffer[] = []
    const allocate = (size: number) => {
      const buffer = device.createBuffer({ size, usage })
      fresh.push(buffer)
      return buffer
    }
    try {
      const plan = allocate(size.plan)
      device.queue.writeBuffer(plan, IDENTITY_AT * 4, identityRecord())
      if (keep) proof = { ...keep, plan, others, scratch }
      else {
        const cells = allocate(size.cells), grid = allocate(size.grid)
        const table = tab ? allocate(size.table) : undefined
        if (table) device.queue.writeBuffer(table, 0, tabTable(opt.repair!))
        proof = { cells, grid, plan, table, others, scratch }
      }
    } catch (error) {
      for (const buffer of fresh) buffer.destroy()
      throw error
    }
    keep?.plan.destroy()
    holdBinds.clear()
    return proof
  }
  let destroyed = false
  const stats = {
    batches: 0, outputs: 0, submits: 0, waitMs: 0, longestGpu: 0, longestWall: 0,
    /** the card's ms of each kind summed, and its pieces measured */
    ms: {} as Partial<Record<Kind, number>>, pieces: {} as Partial<Record<Kind, number>>,
    /** every piece of each kind encoded, measured or not; the longest piece of each kind measured */
    encoded: {} as Partial<Record<Kind, number>>, longestOf: {} as Partial<Record<Kind, number>>,
    /** the proofs made; (step 7) the `dragged` calls made */
    proofs: 0, calls: 0, seams: 0,
  }

  const pictureOf = (plan: Plan) => {
    const kind: OutputKind = !plan.lead.translation ? 'zoom' : e.movedOf(plan) === e.sides.P ? 'still' : 'pan'
    const frames = plan.readings.map((r) => r.frame)
    return { kind, a: Math.min(...frames), b: Math.max(...frames) }
  }

  // Each submit writes every field it reads. writeBuffer snapshots that prefix
  // before the next piece or batch can reuse it.
  const words = new Uint32Array(ENTRIES_MOST * ENTRY / 4)
  const floats = new Float32Array(words.buffer)
  const batch = async (outputs: Job[], uploading = false) => {
    if (destroyed) throw new Error('gate: the card was destroyed')
    const shot = outputs[0]?.shot
    if (!shot || outputs.some((o) => o.shot !== shot)) throw new Error('gate: a batch is of one shot')
    const floor = shot.carry ?? CARRY
    const moving = movingIn(shot)
    if (moving.length > MOST_MOVING) throw new Error(`gate: ${moving.length} moving tracks, over ${MOST_MOVING}`)
    const T = moving.length
    const { buffer, recordScratch } = room4(T)
    const was = prepared
    prepared = undefined
    let last = was?.shot === shot ? was.n : undefined
    const plain = moving.filter((k) => shot.tracks[k]!.model === 'translation').length
    const lead = outputs[0]!.plan.leadTrack
    const others = othersOf(lead, moving)
    const base = outputs[0]!.base ?? 0
    const candidates = outputs.slice(0, MOST_OUTPUTS)
    const tau = candidates[0]!.tau
    const wasPlane = plane?.shot === shot && plane.lead === lead && plane.base === base && plane.tau === tau ? plane : undefined
    plane = undefined
    if (candidates.some((o) => o.tau !== tau || o.plan.leadTrack !== lead || (o.base ?? 0) !== base)) {
      throw new Error('gate: a batch needs one lead, base and noise level')
    }
    const reads = candidates.map(geometryOf)
    // (step 7) the outputs' places, and where a `dragged` call closes: at k when k - 2 and k - 1 are of one source frame
    // and k of another (ev:561-562), the frames of outputs before the batch read from the ring (unknown: the batch fails)
    const wasRing = ring
    ring = []
    const k0 = candidates[0]!.k
    if (drags) {
      if (!candidates.every((o, i) => Number.isInteger(o.k) && o.k! >= 0 && o.k === k0! + i)) throw new Error(`gate: a batch's outputs must carry their places in a row (k ${candidates.map((o) => o.k).join(' ')})`)
    }
    const nOf = (k: number) => {
      if (k >= k0!) return candidates[k - k0!]!.plan.n
      const r = wasRing[slotOf(k, spread)]
      if (r?.shot !== shot || r.k !== k) throw new Error(`gate: output ${k0}'s dragged motions need output ${k}'s detail, which is not on the card`)
      return r.n
    }
    const callAt = candidates.map((_, i) => {
      const k = k0! + i
      if (!drags) return false
      const primary = closes(nOf, k, spread)
      if (planned && planned.has(k) !== (primary || !!opt.standardCalls?.has(k))) throw new Error('gate: inconsistent reversal plan')
      if (primary) return true
      if (!opt.standardCalls?.has(k)) return false
      if (spread !== 2 || k < 4 || nOf(k - 4) !== nOf(k - 2) || nOf(k - 2) === nOf(k)) throw new Error('gate: invalid 60 fps reversal history')
      return true
    })
    // Validate the full offer first, including the history needed by the next output.
    // Without packing only a few outputs can run, so leave the rest for the next batch.
    if (candidates.length > lone && !packs(costs)) {
      candidates.length = lone
      reads.length = lone
    }
    // each frame's proof, before the first output that reads it
    const list: HoldUnits[] = []
    const before = holdsBefore(reads, wasPlane?.n).map((hs, k) => hs.map((h) => {
      const info = reads[k]!
      const proof = info.proof ??= proofSides(shot, lead, h.n)
      const u = { ...h, hold: list.length, ...proof }
      list.push(u)
      return u
    }))
    // All adjustments of one drawing can share a full set of follow words.
    // A selection depends on the adjusted picture, so it lasts just one output.
    const leadIndex = moving.indexOf(lead)
    const selectPixels = opt.readingsOnly && T === 1 && leadIndex === 0
    // Lighting diagnostics also inspect the full per-track follow words.
    const isolate = opt.readingsOnly && !opt.lighting
    let followed: MotionChecks = was?.shot === shot && was.base === base && was.tau === tau ? was.followed : 'none'
    // Repeated unchanged drawings share one detail map. Advance its physical
    // slot only on a write, so the following two outputs cannot overwrite it.
    const share = drags && opt.readingsOnly && spread === 1 && !planned
    const prior = share && k0 ? wasRing[slotOf(k0 - 1)] : undefined
    const contiguous = prior?.shot === shot && prior.k === k0! - 1
    let previousSlot = contiguous ? prior.slot : -1
    let empty = contiguous && prior.empty && was?.base === base && !wasRing.some(r => r && r.k >= k0!)
    const work = candidates.map((o, k) => {
      const n = (o.base ?? 0) + o.plan.n
      const prepare = n !== last
      if (prepare) followed = 'none'
      const info = reads[k]!
      const proof = before[k]![0]
      const copySide = prepare && opt.readingsOnly && e.source === 'reference'
        ? proof?.sides.find((side) => proof.plain[side]) : undefined
      const checks = info.checks ??= opt.readingsOnly ? motionChecks(shot, moving, o.plan) : 'all'
      const stuck = checks !== 'none', strictOnly = checks === 'strict'
      const { kind, a, b } = info.picture ??= pictureOf(o.plan)
      // Both sides of a single translation already compare this drawing
      // under both motions in lighting. Keep their combined flags until
      // the drawing changes. The mask still tests each output separately.
      const single = stuck && selectPixels && isolate && e.source === 'reference' && tau >= 0 &&
        (o.plan.n === a || o.plan.n === b)
      const save = single && before[k]!.length > 0 && info.proof!.paired
      if (save) followed = 'all'
      const joined = single && followed === 'all'
      // Strict implies may. When no other track reaches two pixels,
      // a stuck pixel must pass the lead change test. Keep prior full words.
      const selective = stuck && !joined && (selectPixels || (strictOnly && !opt.lighting && followed === 'none' &&
        (info.onlyLead ??= onlyLead(shot, moving, o.plan))))
      const follows = stuck && (selective || followed === 'none' || (!strictOnly && followed === 'strict'))
      if (follows) followed = selective ? 'none' : checks
      // Without stuck, torn, carried, a border or a kept graphic (which can leave doubt) the only possible flag is
      // apart. It has a count in masks, but is excluded from all window maxima.
      const r = o.plan.rect
      const full = r && r[0] === 0 && r[1] === W && r[2] === 0 && r[3] === H
      let passes: keyof typeof BANDED = stuck ? 'all' : full && !o.plan.kept && !info.carried ? 'mask' : 'edge'
      // Native channels are in [0, 1]. A prepared drawing shown as it
      // stands equals one bracketing frame even after the output clamp.
      if (passes === 'mask' && kind === 'still' && e.source === 'reference' && e.sides.unit16 > 0
          && o.tau >= 0 && (o.plan.n === a || o.plan.n === b)) passes = 'empty'
      last = n
      const repeated = !!share && empty && !prepare && passes === 'empty'
      const slot = share && previousSlot >= 0 ? (repeated ? previousSlot : slotOf(previousSlot + 1)) : slotOf(o.k ?? 0, spread)
      previousSlot = slot
      empty = passes === 'empty'
      const needed = !repeated && needsDetail(o.k!)
      const detail = needed && (!opt.readingsOnly || passes === 'empty')
      // The two lighting passes may borrow the follow words only when this
      // output is about to replace them for the same drawing.
      const reuse = opt.readingsOnly && follows && !selective && leadIndex >= 0 && before[k]!.length > 0
      const clearOnly = copySide !== undefined && !o.plan.kept
      return { kind, a, b, prepare, clearOnly, copySide, save, joined, follows, followed, selective, strictOnly, isolate, reuse, passes, holds: before[k], slot, repeated, needed, detail, drag: callAt[k] }
    })
    const units = unitsOf(work, [plain, T - plain], opt.readingsOnly, { costs, room })
    const count = units.at(-1)!.output + 1
    // each call's index among the batch's: its records and its words in the results
    const calls = callAt.slice(0, count).flatMap((c, i) => (c ? [i] : []))
    const callOf = new Map(calls.map((i, c) => [i, c]))
    if (calls.length > MOST_CALLS) throw new Error(`gate: ${calls.length} dragged calls in a batch, over ${MOST_CALLS}`)
    // the batch's proofs in order (holdsBefore lists them so): each one's place in the cells, grids, records and results
    const jobs = [...new Set(units.flatMap((u) => (u.hold !== undefined ? [u.hold] : [])))]
    const jobOf = new Map(jobs.map((h, j) => [h, j]))
    if (jobs.length > MOST_HOLDS) throw new Error(`gate: ${jobs.length} proofs in a batch, over ${MOST_HOLDS}`)
    const pr = jobs.length ? proofRoom(others.length) : undefined
    const O = others.length
    // each proof's tag, and the tag each output reads (the plane of its frame, made before it here or kept)
    const tagOf = new Map<number, number>()
    const reading: number[] = []
    {
      let cur = wasPlane ? { n: wasPlane.n, tag: wasPlane.tag } : undefined
      for (let k = 0; k < count; k++) {
        for (const h of before[k]!) {
          const tag = ++tags
          tagOf.set(h.hold, tag)
          cur = { n: h.n, tag }
        }
        if (!reads[k]!.carried) reading.push(NONE)
        else if (cur?.n === reads[k]!.n) reading.push(cur.tag)
        else throw new Error(`gate: output ${k} reads frame ${reads[k]!.n}'s proof, which none made`)
      }
    }
    // The previous output has finished with mask before a proof starts. Each
    // output writes fresh low-byte flags before another proof can use it.
    const clearMasks = dirty
    if (jobs.length) dirty = true
    type Made = { bind: GPUBindGroup, current: () => void, a: number, b: number, before: number, after: number, interior: boolean, tiled?: GPUBindGroup, carry: number, records: number }
    const madeOf: Made[] = []
    const written = new Set<number>()
    let at: At = { unit: 0, y0: 0 }
    let data: ArrayBuffer | undefined
    const previous = was?.shot === shot && was.n === base + outputs[0]!.plan.n
      && was.lead === lead && was.base === base && was.tau === tau ? was.bands : []
    let fills: Fill[][] = [], readings = previous
    const plans = candidates.slice(0, count).map((o) => o.plan)
    // The renderer stores each reach address in groups of four words.
    // Without a candidate no other drawing can supply a border pixel.
    const compact = opt.readingsOnly && seam
    const proofAt = compact ? count * RESULT_WORDS : holdWordsAt(0)
    const dragAt = compact ? proofAt + jobs.length * HOLD_WORDS : callWordsAt(0)
    const counters = compact ? (dragAt + calls.length * CALL_WORDS + 3) & ~3 : RESULTS
    let bytes = 4 * counters
    const reach = seam ? plans.map((plan) => {
      if (compact && !plan.candidates.length) return
      const address = bytes / 4
      bytes += 4 * REACH_WORDS
      return address
    }) : []
    const measure = (pairs: Pair[]) => { if (pairs.length) units.push({ kind: 'seam', output: 0, job: false, rows: pairs.length, first: 1, most: BANDS_PER_PIECE, pairs }) }
    // Most bands are known before the outputs' reach is.
    if (seam) measure(bandsOf(plans, plans.map(foreseen), previous))
    // When the first drawing can keep its neighbour records, slot zero
    // is free. Give it to the output that would overwrite those records.
    const kept = isolate && was?.shot === shot && was.base === base && was.lead === lead && was.tau === tau &&
      was.frame?.n === plans[0]!.n ? was.frame : undefined
    let frame = kept
    const frames: FrameRecord[] = []
    const writeFrame = (output: number) => {
      if (frames[output]) return frames[output].shared
      const n = plans[output]!.n
      if (!isolate || frame?.n !== n) {
        const own = frameAt(output, T)
        const at = own === kept?.at ? frameAt(0, T) : own
        const steps = frameWords(shot, moving, n, at, recordScratch)
        device.queue.writeBuffer(buffer, at * 4, steps.words)
        frame = { n, at, shared: steps.shareColumns && (T === 1 || !!opt.readingsOnly) }
      }
      frames[output] = frame
      return frame.shared
    }
    const holdTable = () => pr!.table ?? e.sides.table
    // a proof's pass: its uniform (evidence.wgsl U) at `entries`, its bind group, its dispatch
    const holdPass = (pass: GPUComputePassEncoder, u: Unit, p: Piece, entry: () => number) => {
      const h = list[u.hold!]!, j = jobOf.get(u.hold!)!, s = u.side ?? 0
      const thr = outputs[0]!.tau
      const k = entry()
      const uniform = (v: Partial<Record<'y0' | 'rows' | 'slot' | 'back' | 'front' | 'side' | 'at' | 'mv' | 'grid' | 'p0' | 'p1', number>>) => {
        const w = k * ENTRY / 4
        floats.set([f32(thr), f32(2 * thr), f32(4 * thr), f32(OFF), 0], w)
        words.set([v.y0 ?? 0, v.rows ?? H, v.slot ?? 0, v.back ?? 0, v.front ?? 0, v.side ?? 0, v.at ?? 0, v.mv ?? 0, v.grid ?? 0, v.p0 ?? 0, v.p1 ?? 0], w + 5)
        return { buffer: params, offset: k * ENTRY, size: U_BYTES }
      }
      if (!written.has(u.hold!)) {
        written.add(u.hold!)
        // writeBuffer copies the host words before the next proof reuses them.
        device.queue.writeBuffer(pr!.plan, jobAt(j, O) * 4, jobRecords(shot, lead, others, h.n, j, pr!.scratch))
      }
      const lead0 = recordAt(j, O, s, 0)
      const res = proofAt + j * HOLD_WORDS
      // Keep the two residual values of each side exact in a float32, including
      // for a card reused across many shots. Zero belongs to an unwritten slot.
      const stamp = 4 * (1 + (tagOf.get(u.hold!)! - 1) % 0x3fffff) + 2 * s
      const go = (kind: HoldKind, res2: (GPUBuffer | GPUBindingResource | undefined)[], x: number, y: number) => {
        // Warp rows exchanges the two scratch buffers for a translation.
        const key = `${kind} ${k} ${kind === 'warpRows' && h.plain[s]}`
        let group = holdBinds.get(key)
        if (!group) {
          group = bind(device, hp[kind], res2)
          holdBinds.set(key, group)
        }
        pass.setPipeline(hp[kind])
        pass.setBindGroup(0, group)
        pass.dispatchWorkgroups(x, y)
      }
      const rows16 = Math.ceil(p.rows / 16)
      const m = h.n + (s === 0 ? -1 : 1)
      const layers = () => e.layerOf(base + h.n) | (e.layerOf(base + m) << 8)
      switch (u.kind) {
        case 'warpRows': {
          // Lighting reads moved in both cases. A translation leaves its vertical sums there.
          const { moved, n } = e.sides
          const r: (GPUBuffer | GPUBindingResource | undefined)[] = [uniform({ y0: p.y0, rows: p.rows, mv: lead0, at: layers() }), holdTable(), undefined, undefined, pr!.plan, h.plain[s] ? moved : n, h.plain[s] ? n : moved]
          r[16] = e.sides.store
          go('warpRows', r, W / 16, rows16)
          return
        }
        case 'holdsShift':
        case 'holdsLight': {
          const checks = work[u.output]!
          const save = checks.save ? 2 : checks.reuse && writeFrame(u.output) ? 1 : 0
          const scratch = u.kind === 'holdsShift' ? e.sides.P : e.sides.moved
          const r: (GPUBuffer | GPUBindingResource | undefined)[] = [uniform({ y0: p.y0, rows: p.rows, at: layers(), back: lead0, front: IDENTITY_AT, side: s, slot: stamp, grid: Number(checks.copySide === s), p0: save, p1: res }), holdTable(), undefined, undefined, pr!.plan, scratch, undefined, e.sides.n]
          r[16] = e.sides.store
          r[14] = buffer
          r[17] = results
          go(u.kind, r, W / 16, rows16)
          return
        }
        case 'cellMedians': {
          const r: (GPUBuffer | GPUBindingResource | undefined)[] = [uniform({ y0: p.y0, at: (j * 2 + s) * CELLS })]
          r[7] = e.sides.n
          r[8] = pr!.cells
          go('cellMedians', r, CW * p.rows, 3)
          return
        }
        case 'holdsGrid': {
          const r: (GPUBuffer | GPUBindingResource | undefined)[] = [uniform({ side: s, at: (j * 2 + s) * CELLS, grid: (j * 2 + s) * GRID, p1: res })]
          r[8] = pr!.cells
          r[17] = results
          r[18] = pr!.grid
          go('holdsGrid', r, 3, 1)
          return
        }
        case 'pairBits': {
          const r: (GPUBuffer | GPUBindingResource | undefined)[] = [uniform({ y0: p.y0, rows: p.rows, at: layers(), back: lead0, front: IDENTITY_AT, side: s, slot: stamp, mv: lead0 + 32, p0: O, p1: res, grid: (j * 2 + s) * GRID }), holdTable(), undefined, undefined, pr!.plan]
          r[16] = e.sides.store
          r[7] = e.sides.n
          r[9] = pr!.grid
          r[10] = mask
          r[17] = results
          go('pairBits', r, W / 16, rows16)
          return
        }
        case 'holdsBits': {
          const r: (GPUBuffer | GPUBindingResource | undefined)[] = [uniform({ y0: p.y0, rows: p.rows, side: h.sides.reduce((x, s2) => x | (1 << s2), 0), at: tagOf.get(u.hold!)!, p1: res })]
          r[10] = mask
          r[14] = buffer
          r[17] = results
          go('holdsBits', r, W / 32, rows16)
          return
        }
        default:
          throw new Error(`gate: ${u.kind} is not a proof's pass`)
      }
    }
    // (step 7) a piece of a `dragged` call: the chain of its tiles (drag.wgsl), every dispatch on its own bind group
    const dense = query && cheapReversal(costs.drag)
    const dragPass = (pass: GPUComputePassEncoder, u: Unit, p: Piece, entry: () => number) => {
      const b = dragBuffers!, pipes2 = dp!
      const k = candidates[u.output]!.k!
      const c = callOf.get(u.output)!
      let d = entry()
      const w = d * ENTRY / 4
      const mapOf = (m: number) => (m < k0! ? wasRing[slotOf(m, spread)]!.slot : work[m - k0!]!.slot) * W * DETAIL_ROWS
      words.set([p.y0, p.rows, mapOf(k - 2 * spread), mapOf(k - spread), mapOf(k), c * TILES * RECORD, dragAt + c * CALL_WORDS], w)
      const { tau } = candidates[u.output]!
      // Weighed by strength, the frequencies that a small video lacks count for nothing, and a perfect match peaks lower.
      floats.set([f32(2 * tau), opt.byStrength && frequencies ? frequencies.minimum / (TILE * TILE) : f32(PEAK), f32(TEXTURED)], w + 7)
      words.fill(0, w + 10, w + DRAG_BYTES / 4)
      floats[w + 14] = opt.byStrength ? noiseOf(tau) : 1e-9
      words[w + 15] = opt.byStrength ? TEXTURED_PIXELS : 0
      const go = (name: DragEntry, x: number, y: number, z = 1) => {
        const slot = dragBinds[d] ??= {}
        const shader = name === 'dragInverse' && dense && opt.readingsOnly ? 'dragInverseDense' : name
        let group = slot[shader]
        if (!group) {
          const r: (GPUBuffer | GPUBindingResource | undefined)[] = []
          const fft = ['dragRowsAB', 'dragRowsC', 'dragWithin', 'dragAcross', 'dragInverse'].includes(name)
          if (fft) {
            r[0] = b.batch
            r[3] = b.tw
            r[14] = b.spectra ?? e.sides.tmp
          }
          if (name === 'dragRowsAB' || name === 'dragRowsC') {
            r[6] = b.hann
            r[7] = b.hann
          }
          r[12] = { buffer: params, offset: d * ENTRY, size: DRAG_BYTES }
          if (name === 'dragTexture' || name === 'dragRowsAB' || name === 'dragRowsC' || name === 'dragSpan') r[13] = { buffer: sums, offset: W * H * 4 }
          if (name === 'dragInverse' || name === 'dragTops' || name === 'dragSpan' || name === 'dragDecide') r[15] = b.surfaces ?? e.sides.n
          if (name === 'dragInverse' || name === 'dragTops' || name === 'dragMerge' || name === 'dragSpan' || name === 'dragDecide') r[16] = b.blocks
          r[17] = b.records
          r[18] = results
          group = slot[shader] = bind(device, pipes2[shader], r)
        }
        pass.setPipeline(pipes2[shader])
        pass.setBindGroup(0, group)
        pass.dispatchWorkgroups(x, y, z)
      }
      const n = p.rows
      if (opt.readingsOnly) {
        words[w + 10] = dense ? 2 : 1
        go('dragTexture', n, 1)
      }
      // the rows' transforms two real rows each (A's with B's, C's two halves, the inverses' two halves), two a workgroup
      go('dragRowsAB', TILE / 2, n)
      go('dragWithin', PAIRS, n)
      go('dragInverse', TILE / 4, n)
      go('dragTops', 8, opt.readingsOnly && !dense ? 1 : 8, n)
      go('dragMerge', n, 1)
      // Only the cross-drawing correlation needs a source-band check.
      if (frequencies) {
        d = entry()
        const second = d * ENTRY / 4
        words.copyWithin(second, w, w + DRAG_BYTES / 4)
        words[second + 11] = frequencies.x
        words[second + 12] = frequencies.y
        floats[second + 13] = frequencies.minimum
      }
      go('dragRowsC', TILE / 4, n)
      go('dragAcross', PAIRS, n)
      go('dragInverse', TILE / 4, n)
      go('dragSpan', 16, n)
      go('dragDecide', n, 1)
    }
    // A packed submit gets one read. In live mode, consecutive single passes
    // can share one. The limit on queued work still counts each submission.
    type Sent = {
      pieces: Piece[], submits: number, staging: GPUBuffer, pool?: GPUBuffer[], left: number,
      stampBytes: number, end: boolean, est: number, back: ReturnType<typeof mapForRead>,
    }
    const sent: Sent[] = []
    let came = 0
    // The film's word against the attempt, or a failed read, can come with a later answer while the oldest still waits.
    const failed = Promise.withResolvers<never>()
    failed.promise.catch(() => {})
    const offered = (pending = 0, ms = 0) => {
      if (at.unit >= units.length) return
      if (!sent.length && !pending) return nextSubmit(units, at, costs, room)
      // A timed upload leaves up to eight submissions ahead of the checks.
      // Only the first group of at most four can join them.
      if (!query || packs(costs) || (uploading && sent.length)) return
      for (const group of sent) {
        pending += group.submits
        ms += group.est
      }
      if (pending >= SERIES) return
      const first = nextSubmit(units, at, costs, room)
      if (ms + first.pieces[0]!.est <= SERIES_MS) return first
    }
    const encode = (s: ReturnType<typeof nextSubmit>, offset: number) => {
      const enc = device.createCommandEncoder()
      // the results, and the cells (a cell pass that did not run reads 0 there: cellsCheck)
      if (at.unit === 0 && at.y0 === 0) enc.clearBuffer(results, 0, bytes)
      if (pr && at.unit === 0 && at.y0 === 0) {
        enc.clearBuffer(pr.cells)
        if (clearMasks) enc.clearBuffer(mask)
      }
      let entries = 0
      const entry = () => {
        if (entries >= ENTRIES_MOST) throw new Error('gate: the uniform\'s entries ran out')
        return entries++
      }
      s.pieces.forEach((p, i) => {
        const u = units[p.unit]!
        const o = outputs[u.output]!
        const n = o.plan.n
        stats.encoded[u.kind] = (stats.encoded[u.kind] ?? 0) + 1
        // The proof already wrote P. Without a graphic the entire prepare
        // job would clear the tally, whose initial words are all zero.
        if (u.job && work[u.output]!.clearOnly) enc.clearBuffer(e.sides.tally)
        if (u.kind === 'still' && work[u.output]!.passes === 'empty' && !work[u.output]!.repeated) enc.clearBuffer(mask)
        if (u.pairs && !p.y0) enc.clearBuffer(bands!, 0, 4 * u.rows * BAND_WORDS)
        const pass = enc.beginComputePass(query ? { timestampWrites: { querySet: query, beginningOfPassWriteIndex: offset + 2 * i, endOfPassWriteIndex: offset + 2 * i + 1 } } : undefined)
        if (u.pairs) {
          for (let j = p.y0; j < p.y0 + p.rows; j++) seam!(pass, u.pairs[j]!, j, shot.tracks[lead]!, o.tau, base, words, entry)
        } else if (u.hold !== undefined) {
          holdPass(pass, u, p, entry)
        } else if (u.kind === 'drag') {
          dragPass(pass, u, p, entry)
        } else if (u.kind === 'detail') {
          const m = madeOf[u.output]!
          m.current()
          const k = entry()
          words.set([p.y0, p.rows, u.output * RESULT_WORDS, 0, 0, 0, 0, 0, 0, 0, 0, 0, work[u.output]!.slot * W * DETAIL_ROWS, 0, 0, 0], k * ENTRY / 4)
          pass.setPipeline(detailPipe)
          pass.setBindGroup(0, m.bind, [k * ENTRY])
          pass.dispatchWorkgroups(Math.ceil(W / 16), Math.ceil(p.rows / 16))
        } else if (u.kind === 'prepare') {
          run(e.prepare(n, o.base, o.plan.kept, u.copied), pass)
        } else if (u.job) {
          // Keep the same binding with no candidates. The last table is
          // then unused, outside every active table, and never read back.
          const out = e.outputOn(o.plan, o.tau, 'gate', o.base, seam ? {
            buffer: results, at: reach[u.output] ?? results.size / 4 - REACH_WORDS, counter: u.output * RESULT_WORDS + SEAM_REACH,
          } : undefined, shiftBoth)
          run(out.job, pass)
          // this output's records, and its source frame's on the first output made from it (written before the submit
          // that reads them: writeBuffer lands first)
          const checks = work[u.output]!
          const readsPlane = reading[u.output] !== NONE
          const leadMove = readsPlane || checks.joined ? leadReading(shot, o.plan) : undefined
          const least = opt.readingsOnly && leadMove ? translationMinimum(leadMove) : -1
          // Only the joined mask reads the two ranks without reading the rest of the move.
          const records = checks.joined && least >= REACH * REACH ? ALL_RECORD : outputAt(u.output, T)
          if (checks.passes === 'all' && records !== ALL_RECORD) {
            device.queue.writeBuffer(buffer, records * 4, outputWords(shot, moving, o.plan, records, recordScratch))
          }
          const shareColumns = checks.follows && writeFrame(u.output)
          let carry = NONE
          if (readsPlane && least >= floor * floor) carry = ALL_RANKS
          else if (readsPlane) {
            const c = carryWords(leadMove!, shot.carry, recordScratch)
            if (c) {
              carry = carryAt(u.output, T)
              device.queue.writeBuffer(buffer, carry * 4, c)
            }
          }
          const near = (m: number) => (m >= 0 && m < shot.count ? e.layerOf(base + m) : NONE)
          madeOf[u.output] = {
            bind: bindingsFor(out.plan, out.moved, buffer),
            current: out.current,
            a: e.layerOf(base + checks.a),
            b: e.layerOf(base + checks.b),
            before: checks.prepare || checks.follows ? near(n - 1) : NONE,
            after: checks.prepare || checks.follows ? near(n + 1) : NONE,
            interior: n > 0 && n < shot.count - 1,
            // The tiled comparison reads the original working colour,
            // with the prepared drawing in place of the moved output.
            tiled: shareColumns && !checks.selective ? bindingsFor(out.plan, e.sides.P, buffer) : undefined,
            carry, records,
          }
        } else {
          const m = madeOf[u.output]!
          m.current()
          const records = FRAME_PASSES.includes(u.kind) ? frames[u.output]!.at : m.records
          const k = entry()
          const detail = opt.readingsOnly && u.kind === 'masks' && work[u.output]!.needed ? work[u.output]!.slot * W * DETAIL_ROWS : NONE
          // In live checks, only a possible tear needs the held neighbourhood.
          const joined = u.kind === 'masks' && work[u.output]!.joined
          const selective = u.selective || (isolate && u.kind === 'stuck')
          const carry = u.kind === 'follows' ? (m.tiled && work[u.output]!.reuse ? leadIndex : NONE) : m.carry
          words.set([p.y0, p.rows, u.output * RESULT_WORDS, m.a, m.b, T, records, m.before, m.after, m.interior ? 1 : 0, reading[u.output]!, carry, detail, joined ? 2 : selective ? 1 : 0], k * ENTRY / 4)
          floats[k * ENTRY / 4 + 14] = floor * floor
          words[k * ENTRY / 4 + 15] = u.strictOnly ? 1 : 0
          const name = 'gate' + u.kind[0]!.toUpperCase() + u.kind.slice(1) as keyof typeof pipes
          const followPipe = u.selective ? pipes.gateFollowsSelected : m.tiled ? pipes.gateFollowsShift : pipes.gateFollows
          pass.setPipeline(u.kind === 'follows' ? followPipe : pipes[name])
          pass.setBindGroup(0, u.kind === 'follows' && m.tiled ? m.tiled : m.bind, [k * ENTRY])
          pass.dispatchWorkgroups(Math.ceil(W / 16), Math.ceil(p.rows / 16))
          if (u.kind === 'windows' && p.y0 + p.rows === H) {
            pass.setPipeline(pipes.gateBlockDepth)
            pass.dispatchWorkgroups(Math.ceil(W / 16), Math.ceil(H / 16))
          }
        }
        pass.end()
        if (opt.lighting && (u.kind === 'holdsLight' || u.kind === 'holdsShift') && p.y0 + p.rows === H) {
          const field = e.sides.n
          enc.copyBufferToBuffer(field, 0, opt.lighting, u.side! * field.size, field.size)
        }
      })
      if (entries) device.queue.writeBuffer(params, 0, words, 0, entries * ENTRY / 4)
      return enc
    }
    const submit = (enc: GPUCommandEncoder) => {
      device.queue.submit([enc.finish()])
      stats.submits++
    }
    // Every pass writes its own query pair. Only the last command resolves
    // them, before later work on this same queue can reuse the query set.
    const send = async (first: ReturnType<typeof nextSubmit>) => {
      let s = first
      const pieces: Piece[] = []
      let left = 0, submits = 0, est = 0
      let enc: GPUCommandEncoder
      for (;;) {
        await opt.pace?.()
        enc = encode(s, 2 * pieces.length)
        pieces.push(...s.pieces)
        at = s.next
        est += s.pieces.reduce((sum, p) => sum + p.est, 0)
        submits++
        const next = opt.readingsOnly && submits < STAMP_GROUP && offered(submits, est)
        if (!next) break
        if (submits === 1) left = performance.now()
        submit(enc)
        s = next
      }
      const end = at.unit >= units.length
      const stampBytes = query ? 16 * pieces.length : 0
      const pairs = end && units.at(-1)!.pairs || []
      const readBytes = end ? bytes + 4 * pairs.length * BAND_WORDS : 0
      const size = Math.max(16, stampBytes + readBytes)
      // A packed submit waits alone. Its timestamps can borrow the final slot.
      const pool = end || size > STAMP_BYTES ? finals : spare
      const slot = size <= (pool.at(-1)?.size ?? 0) ? pool.pop() : undefined
      const staging = slot ?? stage(size)
      try {
        if (query) {
          enc.resolveQuerySet(query, 0, 2 * pieces.length, resolved!, 0)
          enc.copyBufferToBuffer(resolved!, 0, staging, 0, stampBytes)
        }
        if (end && bytes) enc.copyBufferToBuffer(results, 0, staging, stampBytes, bytes)
        if (pairs.length) enc.copyBufferToBuffer(bands!, 0, staging, stampBytes + bytes, readBytes - bytes)
        if (submits === 1) left = performance.now()
        submit(enc)
      } catch (error) {
        if (slot) pool.push(slot)
        else staging.destroy()
        throw error
      }
      const back = mapForRead(device, staging, opt.pace, size)
      back.catch(failed.reject)
      sent.push({ pieces, submits, staging, pool: slot ? pool : undefined, left, stampBytes, end, est, back })
    }
    const take = async ({ pieces, submits, staging, pool, left, stampBytes, end, back }: Sent) => {
      const { data: got, ready } = await Promise.race([back, failed.promise]), n = pieces.length
      // Mappings can finish out of order. Count only the wait beyond earlier submissions.
      const wall = Math.max(0, ready - Math.max(left, came))
      came = Math.max(came, ready)
      stats.waitMs += wall
      stats.longestWall = Math.max(stats.longestWall, wall)
      const t = query ? new BigUint64Array(got, 0, 2 * n) : undefined
      const between = (i: number, j: number) => (t && t[j]! >= t[i]! ? Number(t[j]! - t[i]!) / 1e6 : undefined)
      if (submits === 1) stats.longestGpu = Math.max(stats.longestGpu, between(0, 2 * n - 1) ?? wall)
      pieces.forEach((p, i) => {
        const u = units[p.unit]!, kind = u.kind
        // without stamps only a lone piece is measured, by its submit's wall
        const ms = t ? between(2 * i, 2 * i + 1) : n === 1 ? wall : undefined
        if (ms === undefined) return
        if (submits > 1) stats.longestGpu = Math.max(stats.longestGpu, ms)
        learn(costs, keyOf(u), p.rows, ms)
        stats.ms[kind] = (stats.ms[kind] ?? 0) + ms
        stats.pieces[kind] = (stats.pieces[kind] ?? 0) + 1
        stats.longestOf[kind] = Math.max(stats.longestOf[kind] ?? 0, ms)
      })
      if (end) {
        if (bytes) {
          data = got.slice(stampBytes, stampBytes + 4 * counters)
          if (seam) {
            const r = new Uint32Array(got, stampBytes, bytes / 4)
            fills = plans.map((plan, k) => {
              const offset = reach[k], expected = r[k * RESULT_WORDS + SEAM_REACH]!
              if (offset !== undefined) return filledPieces(plan, r.subarray(offset, offset + REACH_WORDS), expected)
              if (expected) throw new Error(`gate: the reach of frame ${plan.n} gave 0 pieces of ${expected}`)
              return []
            })
          }
        }
        if (seam) {
          const pairs = units.at(-1)!.pairs ?? []
          const bands = new Float32Array(got, stampBytes + bytes, pairs.length * BAND_WORDS)
          readings = [...readings, ...readBands(pairs, bands, search, opt.readingsOnly ? tau * 255 : 0, bandsOf(plans, fills))]
          measure(bandsOf(plans, fills, readings))
          // Additional passes write only the missing bands.
          if (opt.readingsOnly) bytes = 0
        }
      }
      if (pool) {
        staging.unmap()
        pool.push(staging)
      } else staging.destroy()
    }
    try {
      while (at.unit < units.length || sent.length) {
        // Use the accepted plan only until a read can change the prices.
        for (let next = offered(); next; next = offered()) await send(next)
        const oldest = sent[0]!
        await take(oldest)
        uploading = false
        sent.shift()
      }
    } finally {
      // A late callback can still own its mapping after an earlier failure.
      // Cancel it and leave that slot out of circulation until card destruction.
      for (const { staging, pool } of sent) {
        if (pool) staging.unmap()
        else staging.destroy()
      }
    }
    const r = new Uint32Array(data!)
    const read: Read[] = []
    for (let k = 0; k < count; k++) {
      const o = r.subarray(k * RESULT_WORDS, (k + 1) * RESULT_WORDS)
      const { follows, passes, selective, strictOnly } = work[k]!
      PASSES.forEach((pass, d) => {
        const needed = pass === 'masks' ? passes !== 'empty' : pass === 'rows' || pass === 'windows' ? windowsOf(passes)
          : pass === 'stuck' ? passes === 'all' : pass === 'follows' ? follows : follows && !isolate && !selective && !strictOnly
        const want = needed ? H : 0
        if (o[DONE + d] !== want) throw new Error(`gate: the ${pass === 'rows' ? 'row sums' : pass} of output ${k} of the batch covered ${o[DONE + d]} rows of ${want}`)
      })
      if (o[TAGGED] !== 0) throw new Error(`gate: output ${k} of the batch read a holds plane of another making in ${o[TAGGED]} bands`)
      const detailRows = work[k]!.needed ? DETAIL_ROWS : 0
      if (o[DETAIL] !== detailRows) throw new Error(`gate: the detail of output ${k} of the batch covered ${o[DETAIL]} rows of ${detailRows}`)
      const blockRows = windowsOf(passes) ? H : 0
      if (o[BLOCK_DONE] !== blockRows) throw new Error(`gate: the block depth of output ${k} of the batch covered ${o[BLOCK_DONE]} rows of ${blockRows}`)
      // (step 7) the call that closes here: every pass of it ran whole, else no pair
      let drag: readonly [number, number] | undefined
      const c = callOf.get(k)
      if (c !== undefined) {
        const start = dragAt + c * CALL_WORDS
        const w = r.subarray(start, start + CALL_WORDS)
        CALL_PASSES.forEach((pass, i) => {
          if (w[i] !== CALL_RAN[pass]) throw new Error(`gate: the dragged call of output ${k} of the batch: its ${pass} ran ${w[i]} of ${CALL_RAN[pass]}`)
        })
        if (opt.readingsOnly && w[TEXTURE_AT] !== TILES) throw new Error(`gate: the dragged call of output ${k} of the batch: its texture ran ${w[TEXTURE_AT]} of ${TILES}`)
        drag = [w[DRAGGED_AT]!, w[JUDGED_AT]!]
      }
      const carried = o[MOST + MASK.carried]!
      read.push({
        bad: o[COUNT + MASK.bad]!, ghost: o[COUNT + MASK.ghost]!, apart: o[COUNT + MASK.apart]!, stuck: o[COUNT + MASK.stuck]!, torn: o[COUNT + MASK.torn]!, carried: o[COUNT + MASK.carried]!,
        badMost: o[MOST + MASK.bad]!, ghostMost: o[MOST + MASK.ghost]!, stuckMost: o[MOST + MASK.stuck]!, tornMost: o[MOST + MASK.torn]!,
        carriedMost: carried && reads[k]!.carried ? carried * weightAt(shot, outputs[k]!.plan) : carried,
        bare: [o[MOST + MASK.bare]!, o[COUNT + MASK.bare]!, o[BLOCK_DEPTH]!],
        ...(outputs[k]!.plan.kept && { doubtMost: o[MOST + MASK.ghost]! }),
        ...(seam && { pieces: fills[k]!.map((p) => matchOf(readings, outputs[k]!.plan.n, p)) }),
        ...(drag && { drag }),
      })
    }
    // every proof ran whole: the lighting, its cells and grid, the told test, the plane, no word read unwritten
    for (const h of jobs) {
      const x = list[h]!, start = proofAt + jobOf.get(h)! * HOLD_WORDS
      const w = r.subarray(start, start + HOLD_WORDS)
      const fail = (what: string) => { throw new Error(`gate: frame ${x.n}'s proof: ${what}`) }
      for (const s of x.sides) {
        if (w[2 * s] !== H) fail(`the lighting of side ${s} covered ${w[2 * s]} rows of ${H}`)
        for (let c = 0; c < 3; c++) if (w[8 + 4 * s + c] !== w[2 * s + 1]) fail(`side ${s}: the cells count ${w[8 + 4 * s + c]} pixels of the lighting's ${w[2 * s + 1]} in channel ${c}`)
        if (w[8 + 4 * s + 3] !== 3) fail(`the grid of side ${s} made ${w[8 + 4 * s + 3]} channels of 3`)
        if (w[4 + s] !== H) fail(`the told test of side ${s} covered ${w[4 + s]} rows of ${H}`)
      }
      if (w[6] !== H) fail(`the plane covered ${w[6]} rows of ${H}`)
      if (w[7] !== 0) fail(`${w[7]} words read before their pass wrote them`)
    }
    const final = outputs[count - 1]!.plan.n
    prepared = { n: base + final, shot, lead, base, tau, frame, followed: work[count - 1]!.followed, bands: readings.filter((b) => b.n === final) }
    const madeLast = jobs.at(-1)
    plane = madeLast !== undefined ? { n: list[madeLast]!.n, shot, lead, base, tau, tag: tagOf.get(madeLast)! } : wasPlane
    if (jobs.length) dirty = false
    // the ring as the batch left it: its outputs' details over the slots they took
    if (drags) {
      ring = wasRing.map(r => r?.shot === shot && r.k < k0! ? r : undefined)
      for (let i = 0; i < count; i++) {
        const k = k0! + i
        ring[slotOf(k, spread)] = { shot, k, n: candidates[i]!.plan.n, slot: work[i]!.slot, empty: work[i]!.passes === 'empty' }
      }
    }
    lastCalls = calls.map((i, c) => ({ output: i, call: c }))
    stats.calls += calls.length
    stats.seams += units.reduce((sum, u) => sum + (u.pairs?.length ?? 0), 0)
    stats.proofs += jobs.length
    stats.batches++
    stats.outputs += count
    return read
  }

  const destroy = () => {
    if (destroyed) return
    destroyed = true
    for (const b of owned) b.destroy()
    follow?.buffer.destroy()
    if (proof) for (const b of [proof.cells, proof.grid, proof.plan, proof.table]) b?.destroy()
    if (dragBuffers) for (const b of Object.values(dragBuffers)) b.destroy()
    query?.destroy()
  }

  return {
    batch, destroy, stats, costs,
    /** The bytes of the card's buffers: the follows' grows with the moving tracks of the shots it has seen, the proof's
     * are made at its first proof (and its records grow with the other moving tracks). */
    get bytes() {
      return owned.reduce((s, b) => s + b.size, 0) + (follow?.buffer.size ?? 0)
        + (proof ? [proof.cells, proof.grid, proof.plan, proof.table].reduce((s, b) => s + (b?.size ?? 0), 0) : 0)
        + (dragBuffers ? Object.values(dragBuffers).reduce((s, b) => s + b.size, 0) : 0)
    },
    /** Storage for reversals, including the region reserved at the end of the row sums. */
    get dragBytes(): Record<string, number> {
      return dragBuffers ? {
        ring: sums.size - W * H * 4,
        ...Object.fromEntries(Object.entries(dragBuffers).map(([k, b]) => [k, b.size])),
      } : {}
    },
    /** (step 7, for the tests) the calls of the last batch (the output each closes on, in the batch, and its index) and
     * the buffer of their tile records (RECORD words a tile, TILES tiles a call).
     * Only diagnostic mode fills every field of each record. */
    get calls() { return lastCalls },
    get records() { return dragBuffers?.records },
    /** The proof's buffers by name, for the account of what the card holds. */
    get proofBytes() {
      return proof ? Object.fromEntries((['cells', 'grid', 'plan', 'table'] as const).flatMap((k) => (proof![k] ? [[k, proof![k]!.size]] : []))) : {}
    },
    /** P no longer holds the frame the card prepared last (the engine was used otherwise). */
    forget: () => { prepared = undefined },
    /** For the tests: the last output mask, row sums with optional detail ring, follows of its source frame, and the
     * buffer whose holds plane (at HOLDS) holds the proof of `plane`'s frame. */
    mask, sums,
    get follow() { return follow?.buffer },
    get plane() { return plane && { n: plane.n, tag: plane.tag } },
  }
}
export type GateCard = Awaited<ReturnType<typeof gateOn>>
