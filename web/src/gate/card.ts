/** The gate's rows on the card (slice 6, steps 4 and 5; tabgate1 design 2.2 (9), (10), (12), 2.3): for each source frame
 * of a moved attempt the follows word (src/wgsl/gate.wgsl: each moving track's strict, may and lone pixels), and for
 * each output, beside the engine's output of it, the mask word (bad, ghost, apart, stuck, torn; the bit of carried kept
 * for step 6), the masks' counts and, for bad, ghost, stuck and torn, the most of any 15 x 15 window (evaluate._patch,
 * zero padding). The outputs go in batches, each read back by one mapped read riding in its last submit; only the counts
 * come back. The rows they give are `Own`; `carried blob` is step 6's (`Later`), and `countsOf` refuses a row without
 * it. */

import type { Gpu, Pace } from '../device.ts'
import type { Engine } from '../render/index.ts'
import type { Plan } from '../render/host.ts'
import type { Weighted } from '../submit.ts'
import type { Counts } from './moved.ts'
import type { Shot } from './follows.ts'

import { H, W } from '../host.ts'
import { PACK_UNIT } from '../link/measure.ts'
import { STEP } from '../pace.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import gateWgsl from '../wgsl/gate.wgsl?raw'
import renderWgsl from '../wgsl/render.wgsl?raw'
import { frameAt, frameWords, identityWords, IDENT, MOST_MOVING, movingOf, outputAt, outputWords, wordsOf } from './follows.ts'
import { meanOf } from './order.ts'
import { AIM, CAP, FIRST } from './submits.ts'

/** The mask word's bits (gate.wgsl); 6 to 31 are free. */
export const MASK = { bad: 0, ghost: 1, apart: 2, stuck: 3, torn: 4, carried: 5 } as const
/** The bits whose window maxima are made: bad, ghost, stuck and torn. */
export const BOXED = (1 << MASK.bad) | (1 << MASK.ghost) | (1 << MASK.stuck) | (1 << MASK.torn)
/** evaluate.WINDOW */
export const WINDOW = 15
/** The words of one output's results (gate.wgsl): [0, 8) the count of each mask bit, [8, 16) each bit's most in a window,
 * then the rows each pass covered (`PASSES` in order from DONE: each must be H, a frame's passes only on the first
 * output of its source frame in the batch, 0 on the others), the rest free. */
export const RESULT_WORDS = 24
export const COUNT = 0, MOST = 8, DONE = 16
export const PASSES = ['masks', 'rows', 'windows', 'stuck', 'follows', 'heldRows', 'heldColumns'] as const
/** The outputs one batch holds at most (its results). */
export const MOST_OUTPUTS = 64
/** One band's entry of the gate's uniform, at a dynamic offset (WebGPU's default alignment). */
const ENTRY = 256

/** The rows the card gives of an output between source frames, as the reference rows them (ev:601-604): shares by
 * `meanOf`, blobs the window maxima. */
export const OWN = ['made up', 'moved', 'blob', 'ghost', 'ghost blob', 'stuck', 'stuck blob', 'torn blob'] as const
export type Own = Pick<Counts, typeof OWN[number]>
/** The row of a later step (6), never stood in for here. */
export type Later = Pick<Counts, 'carried blob'>
/** The rows a moved attempt has as zeros by construction: `border blob`, `held back` and `held back twice` need a front
 * layer (`front`), and a moved attempt has none (cli:407 passes front=None, then ev:587-590 make them 0). `repetition`
 * (ev:602) the reference computes and never bounds (design 1.2): the tab does not make it. */
export const UNLAYERED = { 'border blob': 0, 'held back': 0, 'held back twice': 0 } as const
/** One output's counts as the card gave them. */
export type Read = {
  bad: number, ghost: number, apart: number, stuck: number, torn: number,
  badMost: number, ghostMost: number, stuckMost: number, tornMost: number,
}

export const ownOf = (r: Read, pixels = W * H): Own => ({
  'made up': meanOf(r.bad, pixels), 'moved': meanOf(r.apart, pixels), 'blob': r.badMost, 'ghost': meanOf(r.ghost, pixels),
  'ghost blob': r.ghostMost, 'stuck': meanOf(r.stuck, pixels), 'stuck blob': r.stuckMost, 'torn blob': r.tornMost,
})

/** A whole row's counts: the card's, a later step's and the zeros of UNLAYERED, every value the card or that step must
 * make a number given by it. A row without step 6's `carried blob` cannot become `Counts`: the host never judges an
 * unmeasured row as a zero. */
export const countsOf = (own: Own, later: Later): Counts => {
  const c: Counts = { ...UNLAYERED, ...later, ...own }
  for (const k of [...OWN, 'carried blob'] as const) {
    if (typeof c[k] !== 'number' || Number.isNaN(c[k])) throw new Error(`gate: the row has no ${k}`)
  }
  return c
}

/** evaluate._patch of a mask (one byte a pixel, row major, w x h): the most pixels in any WINDOW x WINDOW window centred
 * on a pixel of the frame, the window's part past the frame counted as 0 (avg_pool2d's zero padding). */
export const windowMost = (mask: Uint8Array, w: number, h: number) => {
  const half = WINDOW >> 1
  const rows = new Uint16Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0
      for (let dx = -half; dx <= half; dx++) if (x + dx >= 0 && x + dx < w) s += mask[y * w + x + dx]! ? 1 : 0
      rows[y * w + x] = s
    }
  }
  let most = 0
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0
      for (let dy = -half; dy <= half; dy++) if (y + dy >= 0 && y + dy < h) s += rows[(y + dy) * w + x]!
      most = Math.max(most, s)
    }
  }
  return most
}

// ---- the batch planner (pure)

/** An output's kind of engine job: its cost differs (a zoom reads 64 texels a pixel; a still lead moves nothing). */
export type OutputKind = 'pan' | 'zoom' | 'still'
export type Kind = 'prepare' | OutputKind | 'follows' | 'heldRows' | 'heldColumns' | 'masks' | 'stuck' | 'rows' | 'windows'
/** A source frame's passes (on the first output made from it): its follows, then ALONE's dilation in two halves. */
const FRAME_PASSES: Kind[] = ['follows', 'heldRows', 'heldColumns']
/** An output's passes: the mask word's border and whole-frame bits, stuck and torn (which read bad and ghost), then the
 * window maxima. */
const BANDED: Kind[] = ['masks', 'stuck', 'rows', 'windows']
/** The passes whose work grows with each moving track: they read every track's records, and a track that is not a
 * translation per pixel (on the integrated GPU follows took 156 ms a frame with one translation, 188 with a
 * similarity, 267 with two translations). */
const BY_TRACKS: Kind[] = ['follows', 'stuck']
/** A shot's moving tracks as the costs tell them apart: [translations, others]. */
export type Moving = readonly [number, number]
/** A unit of one output's work in order: an engine job (one plan slot, never cut) or a gate pass of H rows; `moving`
 * the shot's moving tracks for a pass of BY_TRACKS. */
export type Unit = { kind: Kind, output: number, rows: number, job: boolean, moving?: Moving }
/** Rows [y0, y0 + rows) of unit `unit`, estimated at `est` ms at its kind's slowest (Infinity: no reading yet). */
export type Piece = { unit: number, y0: number, rows: number, est: number }
export type At = { unit: number, y0: number }
/** What the card measured of each cost (`keyOf`): its largest piece's rows and the slowest of the last RECENT readings
 * of that size (`seen`), ms on the card's clock. Kept by the caller across attempts, as the order keeps `perRow`. */
export type Costs = Partial<Record<string, { rows: number, ms: number, seen?: number[] }>>
/** The cost a unit is measured and planned by: its kind, and for a pass of BY_TRACKS the shot's moving tracks too, so
 * that a shot of more tracks, or of tracks that are not translations, is never planned by a simpler shot's readings
 * (it starts unmeasured: FIRST rows a track). */
export const keyOf = (u: Pick<Unit, 'kind' | 'moving'>) => (u.moving ? `${u.kind} ${u.moving[0]}+${u.moving[1]}` : u.kind)
/** The readings a kind's cost is the slowest of: the device's first output (its pipelines cold) read 36 to 49 ms on
 * the 5090 where the next read under 1, and as the slowest ever it held every later batch to one output. */
export const RECENT = 16
/** The submit's bounds: `aim` ms, `slots` engine jobs (the engine's plan slots: every job written before its submit
 * needs its own), `cap` pieces (the query set's stamps), and `band` the most rows of a pass's piece (H in play, where
 * the aim alone cuts a pass; a test cuts every pass at band edges with fewer, since a measured pass runs whole on both
 * adapters and only the first output's first bands would ever cross one). */
export type Room = { aim: number, slots: number, cap: number, band?: number }

/** An output's units: when the output before it was of another source frame, its frame prepared; its engine job; then,
 * for such an output, its frame's passes (they bind the output's plan, so they follow its job); the output's passes.
 * `moving`: the shot's moving tracks (`Moving`; none: one translation). */
export const unitsOf = (outputs: { kind: OutputKind, prepare: boolean }[], moving: Moving = [1, 0]): Unit[] => outputs.flatMap((o, k) => [
  ...(o.prepare ? [{ kind: 'prepare' as const, output: k, rows: 1, job: true }] : []),
  { kind: o.kind, output: k, rows: 1, job: true },
  ...[...(o.prepare ? FRAME_PASSES : []), ...BANDED].map((kind) => ({ kind, output: k, rows: H, job: false, ...(BY_TRACKS.includes(kind) && { moving }) })),
])

/** ms a row of a unit's cost at its slowest recent reading and at its typical one (their median): a reading of k steps
 * of Chrome's clock is a time under k + 1 (src/pace.ts). */
const perRow = (costs: Costs, u: Unit) => {
  const c = costs[keyOf(u)]
  if (!c) return undefined
  const seen = [...(c.seen ?? [c.ms])].sort((a, b) => a - b)
  return { most: (c.ms + STEP) / c.rows, typical: (seen[seen.length >> 1]! + STEP) / c.rows }
}
/** A piece's rows from y0: a job whole; a pass's band of the rows its slowest reading fits in the aim, unmeasured FIRST
 * rows (a track's: of a pass of BY_TRACKS, FIRST over the moving tracks), `band` rows at most. */
export const spanOf = (u: Unit, y0: number, costs: Costs, aim: number, band = H) => {
  if (u.rows === 1) return 1
  const per = perRow(costs, u)?.most
  const tracks = u.moving ? Math.max(1, u.moving[0] + u.moving[1]) : 1
  return Math.min(u.rows - y0, band, per ? Math.max(1, Math.floor(aim / per)) : Math.max(1, Math.floor(FIRST / tracks)))
}
const estOf = (u: Unit, rows: number, costs: Costs) => {
  const per = perRow(costs, u)
  return per ? { most: per.most * rows, typical: per.typical * rows } : { most: Infinity, typical: Infinity }
}
/** Pieces packed in one submit, estimated together: each at its typical reading, and one of them (the one that would
 * add the most) at its slowest. A reading far over its kind's usual is a stall of the card in one piece (the 5090's
 * follows read 10.9 and 16.5 ms where they read 1 to 3): every kind's slowest summed, as if each piece of a submit
 * stalled, held the 5090's batches to 9.9 outputs and its awaited submits to 0.101 an output, over the 0.1 line. */
type Est = { most: number, typical: number }
const packOf = () => {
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

/** Whether the card packs pieces into one submit: once a whole masks pass reads under PACK_UNIT ms, by the fastest of its
 * recent readings (one reading stalled behind other work would otherwise stop the 5090's packing for RECENT more). The
 * integrated GPU's packed submits ran 10 to 100 times over their estimates (src/link/measure.ts), and its masks pass
 * reads 4 to 5 ms: there every piece goes alone. */
export const packs = (costs: Costs) => {
  const c = costs.masks
  return c !== undefined && (Math.min(...(c.seen ?? [c.ms])) + STEP) / c.rows * H <= PACK_UNIT
}

/** The next submit from `at`: its pieces in order while they fit the aim together (`packOf`), its engine jobs within
 * the slots and its pieces within the cap (so a piece unmeasured or over the aim goes alone); on a card that does not
 * pack, one. */
export const nextSubmit = (units: Unit[], at: At, costs: Costs, room: Room) => {
  const together = packs(costs)
  const pieces: Piece[] = []
  const pack = packOf()
  let { unit, y0 } = at, jobs = 0
  while (unit < units.length) {
    const u = units[unit]!
    const rows = spanOf(u, y0, costs, room.aim, room.band), est = estOf(u, rows, costs)
    if (pieces.length && (!together || pack.with(est) > room.aim || jobs + (u.job ? 1 : 0) > room.slots || pieces.length >= room.cap)) break
    pieces.push({ unit, y0, rows, est: est.most })
    pack.add(est)
    jobs += u.job ? 1 : 0
    y0 += rows
    if (y0 >= u.rows) { unit++; y0 = 0 }
  }
  return { pieces, next: { unit, y0 } }
}

/** How many of the outputs (their units in order) one batch takes: as many whole outputs as one submit holds by the
 * estimates (`packOf`), at least one (cut over several submits when it does not fit one), at most MOST_OUTPUTS. */
export const batchOf = (units: Unit[], costs: Costs, room: Room) => {
  const outputs = units.length ? units.at(-1)!.output + 1 : 0
  if (!outputs || !packs(costs)) return Math.min(outputs, 1)
  const pack = packOf()
  let jobs = 0, pieces = 0, taken = 0
  for (let k = 0; k < Math.min(outputs, MOST_OUTPUTS); k++) {
    const own = units.filter((u) => u.output === k).map((u) => estOf(u, u.rows, costs))
    if (own.some((e) => !(e.most <= room.aim))) break
    const j = units.filter((u) => u.output === k && u.job).length
    const typical = own.reduce((s, e) => s + e.typical, 0)
    const est = { typical, most: typical + Math.max(...own.map((e) => e.most - e.typical)) }
    if (pack.with(est) > room.aim || jobs + j > room.slots || pieces + own.length > room.cap) break
    pack.add(est)
    jobs += j
    pieces += own.length
    taken++
  }
  return Math.max(1, taken)
}

/** A reading told to the costs (under `keyOf` its unit): a larger piece than any before starts the cost afresh; one of
 * that size joins the last RECENT; a smaller one is not kept. */
export const learn = (costs: Costs, key: string, rows: number, ms: number) => {
  const c = costs[key]
  if (!c || rows > c.rows) costs[key] = { rows, ms, seen: [ms] }
  else if (rows === c.rows) {
    c.seen = [...(c.seen ?? [c.ms]), ms].slice(-RECENT)
    c.ms = Math.max(...c.seen)
  }
}

// ---- the card

const run = (job: Weighted, pass: GPUComputePassEncoder) => (typeof job === 'function' ? job : job[0])(pass)

const ENTRIES = ['gateMasks', 'gateFollows', 'gateHeldRows', 'gateHeldColumns', 'gateStuck', 'gateRows', 'gateWindows'] as const
type Pipes = { layout: GPUBindGroupLayout, pipes: Record<typeof ENTRIES[number], GPUComputePipeline> }
const made = new WeakMap<GPUDevice, Map<string, Promise<Pipes>>>()

const makePipes = async (device: GPUDevice, reference: boolean): Promise<Pipes> => {
  const code = arithmetic + '\n' + renderWgsl + '\n' + gateWgsl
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
  const module = device.createShaderModule({ label: 'gate', code })
  const messages = (await module.getCompilationInfo()).messages.filter((m) => m.type !== 'info')
  if (messages.length) throw new Error(`gate.wgsl: ${messages.map((m) => `${m.type} ${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`)
  const one = (entry: string) => device.createComputePipelineAsync({
    label: entry, layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module, entryPoint: entry, constants: { REFERENCE: reference ? 1 : 0, BOXED } },
  })
  const made = await Promise.all(ENTRIES.map(one))
  return { layout, pipes: Object.fromEntries(ENTRIES.map((x, i) => [x, made[i]!])) as Pipes['pipes'] }
}

/** gate.wgsl's Gate, one band's entry: 12 words. */
const GATE_BYTES = 48
/** gate.wgsl NONE: a neighbour past the shot's ends */
const NONE = 0xffffffff

/** One output for the gate: the engine's plan of it, tau, `base` as the engine takes it, and its shot (every track's
 * matrices and the shot's length: the follows and stuck passes read each moving track, not the lead alone). */
export type Job = { plan: Plan, tau: number, base?: number, shot: Shot }

/** The gate's passes on one engine (its device, its store and source). `costs` the caller keeps across attempts;
 * `pace` is asked before every submit (the player's word); `band` (tests) the most rows of a pass's piece (Room).
 * `batch(outputs)` takes as many of the outputs as one batch holds (one shot's: their frames, and their source frames'
 * neighbours, in the engine's store), runs them with every submit awaited, and gives each its counts; a pass that did
 * not cover every row, more than MOST_MOVING moving tracks, or any card error the caller's scopes catch, fails the
 * attempt: nothing is read as a zero. The card assumes it alone uses the engine's P between batches (`forget` after
 * any other use). A batch of another Shot than the last makes its first frame's follows again, even of the same frame:
 * a Shot is never changed once given (tracks estimated again are a new Shot). */
export const gateOn = async (g: Gpu, e: Engine, opt: { costs?: Costs, pace?: Pace, band?: number } = {}) => {
  const { device } = g
  if (!made.has(device)) made.set(device, new Map())
  const kept = made.get(device)!
  if (!kept.has(e.source)) {
    const p = makePipes(device, e.source === 'reference')
    p.catch(() => kept.delete(e.source))
    kept.set(e.source, p)
  }
  const { layout, pipes } = await kept.get(e.source)!
  const costs = opt.costs ?? {}
  if (opt.band !== undefined && !(Number.isInteger(opt.band) && opt.band >= 1)) throw new Error(`gate: a band of ${opt.band} rows`)
  const room: Room = { aim: AIM, slots: e.slots, cap: CAP, band: opt.band ?? H }

  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
  // the mask word is also the engine's target for the output's codes, which the masks pass then writes over
  const mask = device.createBuffer({ size: W * H * 4, usage })
  // also the dilation's rows between a frame's follows and its outputs
  const sums = device.createBuffer({ size: W * H * 4, usage })
  const results = device.createBuffer({ size: MOST_OUTPUTS * RESULT_WORDS * 4, usage })
  const params = device.createBuffer({ size: CAP * ENTRY, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const query = g.timestamps ? device.createQuerySet({ type: 'timestamp', count: 2 * CAP }) : undefined
  const resolved = query && device.createBuffer({ size: 16 * CAP, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const owned = [mask, sums, results, params, ...(resolved ? [resolved] : [])]
  // the follows word and the host's records (src/gate/follows.ts), sized by the moving tracks: made again larger when a
  // shot has more than it holds
  let follow: GPUBuffer | undefined, holds = 0
  const room4 = (moving: number) => {
    if (follow && moving <= holds) return follow
    follow?.destroy()
    holds = Math.max(1, moving)
    follow = device.createBuffer({ size: wordsOf(holds) * 4, usage })
    device.queue.writeBuffer(follow, IDENT * 4, identityWords())
    // the follows word is gone with the old buffer
    prepared = undefined
    return follow
  }
  const movingOfShot = new WeakMap<Shot, number[]>()
  const movingIn = (shot: Shot) => {
    if (!movingOfShot.has(shot)) movingOfShot.set(shot, movingOf(shot.tracks))
    return movingOfShot.get(shot)!
  }
  // the source frame whose working values P holds, and the shot whose follows of it the follows word holds (the word
  // is of the shot's tracks, not of the frame alone): set only once a batch that made them has come back from the card
  // (a batch that throws, even while it is encoded, leaves them unknown)
  let prepared: { n: number, shot: Shot } | undefined
  let destroyed = false
  const stats = {
    batches: 0, outputs: 0, submits: 0, waitMs: 0, longestGpu: 0, longestWall: 0,
    /** the card's ms of each kind summed, and its pieces measured */
    ms: {} as Partial<Record<Kind, number>>, pieces: {} as Partial<Record<Kind, number>>,
    /** every piece of each kind encoded, measured or not; the longest piece of each kind measured */
    encoded: {} as Partial<Record<Kind, number>>, longestOf: {} as Partial<Record<Kind, number>>,
  }

  const kindOf = (plan: Plan): OutputKind => (!plan.lead.translation ? 'zoom' : e.movedOf(plan) === e.sides.P ? 'still' : 'pan')

  const batch = async (outputs: Job[]) => {
    if (destroyed) throw new Error('gate: the card was destroyed')
    const shot = outputs[0]?.shot
    if (!shot || outputs.some((o) => o.shot !== shot)) throw new Error('gate: a batch is of one shot')
    const moving = movingIn(shot)
    if (moving.length > MOST_MOVING) throw new Error(`gate: ${moving.length} moving tracks, over ${MOST_MOVING}`)
    const T = moving.length
    const buffer = room4(T)
    const was = prepared
    prepared = undefined
    let last = was?.shot === shot ? was.n : undefined
    const plain = moving.filter((k) => shot.tracks[k]!.model === 'translation').length
    const all = unitsOf(outputs.slice(0, MOST_OUTPUTS).map((o) => {
      const n = (o.base ?? 0) + o.plan.n
      const prepare = n !== last
      last = n
      return { kind: kindOf(o.plan), prepare }
    }), [plain, T - plain])
    const count = batchOf(all, costs, room)
    const units = all.filter((u) => u.output < count)
    const fresh = new Set(units.filter((u) => u.kind === 'prepare').map((u) => u.output))
    type Made = { bind: GPUBindGroup, current: () => void, a: number, b: number, before: number, after: number, interior: boolean }
    const made: Made[] = []
    let at: At = { unit: 0, y0: 0 }
    let data: ArrayBuffer | undefined
    const words = new Uint32Array(CAP * ENTRY / 4)
    while (at.unit < units.length) {
      const s = nextSubmit(units, at, costs, room)
      const end = s.next.unit >= units.length
      await opt.pace?.()
      const enc = device.createCommandEncoder()
      if (at.unit === 0 && at.y0 === 0) enc.clearBuffer(results, 0, count * RESULT_WORDS * 4)
      let entries = 0
      s.pieces.forEach((p, i) => {
        const u = units[p.unit]!
        const o = outputs[u.output]!
        const base = o.base ?? 0, n = o.plan.n
        stats.encoded[u.kind] = (stats.encoded[u.kind] ?? 0) + 1
        const pass = enc.beginComputePass(query ? { timestampWrites: { querySet: query, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } } : undefined)
        if (u.kind === 'prepare') {
          run(e.prepare(n, o.base), pass)
        } else if (u.job) {
          const out = e.outputOn(o.plan, o.tau, mask, o.base)
          run(out.job, pass)
          const frames = o.plan.readings.map((r) => r.frame)
          // this output's records, and its source frame's on the first output made from it (written before the submit
          // that reads them: writeBuffer lands first)
          const oa = outputAt(u.output, T)
          device.queue.writeBuffer(buffer, oa * 4, outputWords(shot, moving, o.plan, oa))
          if (fresh.has(u.output)) {
            const fa = frameAt(u.output, T)
            device.queue.writeBuffer(buffer, fa * 4, frameWords(shot, moving, n, fa))
          }
          const near = (m: number) => (m >= 0 && m < shot.count ? e.layerOf(base + m) : NONE)
          made[u.output] = {
            bind: device.createBindGroup({
              layout,
              entries: [
                { binding: 0, resource: e.sides.store },
                ...([[1, e.sides.table], [2, e.sides.colour], [3, out.plan], [7, e.movedOf(o.plan)], [8, e.sides.v], [11, mask], [12, results], [13, sums], [15, buffer]] as const)
                  .map(([binding, buffer]) => ({ binding, resource: { buffer } })),
                { binding: 14, resource: { buffer: params, size: GATE_BYTES } },
              ],
            }),
            current: out.current,
            a: e.layerOf(base + Math.min(...frames)),
            b: e.layerOf(base + Math.max(...frames)),
            before: fresh.has(u.output) ? near(n - 1) : NONE,
            after: fresh.has(u.output) ? near(n + 1) : NONE,
            interior: n > 0 && n < shot.count - 1,
          }
        } else {
          const m = made[u.output]!
          m.current()
          const records = FRAME_PASSES.includes(u.kind) ? frameAt(u.output, T) : outputAt(u.output, T)
          words.set([p.y0, p.rows, u.output * RESULT_WORDS, m.a, m.b, T, records, m.before, m.after, m.interior ? 1 : 0], entries * ENTRY / 4)
          const entry = 'gate' + u.kind[0]!.toUpperCase() + u.kind.slice(1) as keyof Pipes['pipes']
          pass.setPipeline(pipes[entry])
          pass.setBindGroup(0, m.bind, [entries * ENTRY])
          pass.dispatchWorkgroups(Math.ceil(W / 16), Math.ceil(p.rows / 16))
          entries++
        }
        pass.end()
      })
      if (entries) device.queue.writeBuffer(params, 0, words, 0, entries * ENTRY / 4)
      const n = s.pieces.length
      const stampBytes = query ? 16 * n : 0
      const readBytes = end ? count * RESULT_WORDS * 4 : 0
      const staging = device.createBuffer({ size: Math.max(16, stampBytes + readBytes), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      if (query) {
        enc.resolveQuerySet(query, 0, 2 * n, resolved!, 0)
        enc.copyBufferToBuffer(resolved!, 0, staging, 0, stampBytes)
      }
      if (end) enc.copyBufferToBuffer(results, 0, staging, stampBytes, readBytes)
      const w0 = performance.now()
      device.queue.submit([enc.finish()])
      stats.submits++
      await staging.mapAsync(GPUMapMode.READ)
      const wall = performance.now() - w0
      const got = staging.getMappedRange().slice(0)
      staging.unmap()
      staging.destroy()
      stats.waitMs += wall
      stats.longestWall = Math.max(stats.longestWall, wall)
      const t = query ? new BigUint64Array(got, 0, 2 * n) : undefined
      const between = (i: number, j: number) => (t && t[j]! >= t[i]! ? Number(t[j]! - t[i]!) / 1e6 : undefined)
      stats.longestGpu = Math.max(stats.longestGpu, between(0, 2 * n - 1) ?? wall)
      s.pieces.forEach((p, i) => {
        const u = units[p.unit]!, kind = u.kind
        // without stamps only a lone piece is measured, by its submit's wall
        const ms = t ? between(2 * i, 2 * i + 1) : n === 1 ? wall : undefined
        if (ms === undefined) return
        learn(costs, keyOf(u), p.rows, ms)
        stats.ms[kind] = (stats.ms[kind] ?? 0) + ms
        stats.pieces[kind] = (stats.pieces[kind] ?? 0) + 1
        stats.longestOf[kind] = Math.max(stats.longestOf[kind] ?? 0, ms)
      })
      if (end) data = got.slice(stampBytes)
      at = s.next
    }
    const r = new Uint32Array(data!)
    const read: Read[] = []
    for (let k = 0; k < count; k++) {
      const o = r.subarray(k * RESULT_WORDS, (k + 1) * RESULT_WORDS)
      PASSES.forEach((pass, d) => {
        const want = d < 4 || fresh.has(k) ? H : 0
        if (o[DONE + d] !== want) throw new Error(`gate: the ${pass === 'rows' ? 'row sums' : pass} of output ${k} of the batch covered ${o[DONE + d]} rows of ${want}`)
      })
      read.push({
        bad: o[COUNT + MASK.bad]!, ghost: o[COUNT + MASK.ghost]!, apart: o[COUNT + MASK.apart]!, stuck: o[COUNT + MASK.stuck]!, torn: o[COUNT + MASK.torn]!,
        badMost: o[MOST + MASK.bad]!, ghostMost: o[MOST + MASK.ghost]!, stuckMost: o[MOST + MASK.stuck]!, tornMost: o[MOST + MASK.torn]!,
      })
    }
    prepared = { n: (outputs[count - 1]!.base ?? 0) + outputs[count - 1]!.plan.n, shot }
    stats.batches++
    stats.outputs += count
    return read
  }

  const destroy = () => {
    if (destroyed) return
    destroyed = true
    for (const b of owned) b.destroy()
    follow?.destroy()
    query?.destroy()
  }

  return {
    batch, destroy, stats, costs,
    /** The bytes of the card's buffers: the follows' grows with the moving tracks of the shots it has seen. */
    get bytes() { return owned.reduce((s, b) => s + b.size, 0) + (follow?.size ?? 0) },
    /** P no longer holds the frame the card prepared last (the engine was used otherwise). */
    forget: () => { prepared = undefined },
    /** For the tests: the mask word of the last output of the last batch, and the follows word of its source frame. */
    mask,
    get follow() { return follow },
  }
}
export type GateCard = Awaited<ReturnType<typeof gateOn>>
