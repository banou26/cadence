/** The gate's border and whole-frame rows on the card (slice 6, step 4; tabgate1 design 2.2 (10), (12), 2.3): for each
 * output of a moved attempt, beside the engine's output of it, the mask word (src/wgsl/gate.wgsl: bad, ghost, apart; the
 * bits of stuck, torn and carried kept for steps 5 and 6), the masks' counts and, for bad and ghost, the most of any
 * 15 x 15 window (evaluate._patch, zero padding). The outputs go in batches, each read back by one mapped read riding in
 * its last submit; only the counts come back. The rows they give are `made up`, `blob`, `ghost`, `ghost blob` and
 * `moved` (`Own`); the other rows of a moved.ts `Counts` are later steps' (`Later`), and `countsOf` refuses a row
 * without them. */

import type { Gpu, Pace } from '../device.ts'
import type { Engine } from '../render/index.ts'
import type { Plan } from '../render/host.ts'
import type { Weighted } from '../submit.ts'
import type { Counts } from './moved.ts'

import { H, W } from '../host.ts'
import { PACK_UNIT } from '../link/measure.ts'
import { STEP } from '../pace.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import gateWgsl from '../wgsl/gate.wgsl?raw'
import renderWgsl from '../wgsl/render.wgsl?raw'
import { meanOf } from './order.ts'
import { AIM, CAP, FIRST } from './submits.ts'

/** The mask word's bits (gate.wgsl); 6 to 31 are free. */
export const MASK = { bad: 0, ghost: 1, apart: 2, stuck: 3, torn: 4, carried: 5 } as const
/** The bits whose window maxima this step makes: bad and ghost. */
export const BOXED = (1 << MASK.bad) | (1 << MASK.ghost)
/** evaluate.WINDOW */
export const WINDOW = 15
/** The words of one output's results (gate.wgsl): [0, 8) the count of each mask bit, [8, 16) each bit's most in a window,
 * then the rows the masks, the row sums and the windows covered (each must be H), the rest free. */
export const RESULT_WORDS = 24
export const COUNT = 0, MOST = 8, DONE = 16
/** The outputs one batch holds at most (its results). */
export const MOST_OUTPUTS = 64
/** One band's entry of the gate's uniform, at a dynamic offset (WebGPU's default alignment). */
const ENTRY = 256

/** The rows this step gives of an output between source frames, as the reference rows them (ev:601-603): shares by
 * `meanOf`, blobs the window maxima. */
export const OWN = ['made up', 'moved', 'blob', 'ghost', 'ghost blob'] as const
export type Own = Pick<Counts, typeof OWN[number]>
/** The rows of later steps (5 to 7, and the edge rule's), never stood in for here. */
export type Later = Omit<Counts, typeof OWN[number]>
/** One output's counts as the card gave them. */
export type Read = { bad: number, ghost: number, apart: number, badMost: number, ghostMost: number }

export const ownOf = (r: Read, pixels = W * H): Own => ({
  'made up': meanOf(r.bad, pixels), 'moved': meanOf(r.apart, pixels), 'blob': r.badMost, 'ghost': meanOf(r.ghost, pixels),
  'ghost blob': r.ghostMost,
})

/** A whole row's counts: this step's and a later step's, every value a number given by one of them. A row this step
 * alone measured has no `Later`, so it cannot become `Counts`: the host never judges an unmeasured row as a zero. */
export const countsOf = (own: Own, later: Later): Counts => {
  const c = { ...later, ...own } as Counts
  for (const k of [...OWN, 'repetition', 'stuck', 'stuck blob', 'torn blob', 'carried blob', 'border blob', 'held back', 'held back twice'] as const) {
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
export type Kind = 'prepare' | OutputKind | 'masks' | 'rows' | 'windows'
const BANDED: Kind[] = ['masks', 'rows', 'windows']
/** A unit of one output's work in order: an engine job (one plan slot, never cut) or a gate pass of H rows. */
export type Unit = { kind: Kind, output: number, rows: number, job: boolean }
/** Rows [y0, y0 + rows) of unit `unit`, estimated at `est` ms (Infinity: its kind has no reading yet). */
export type Piece = { unit: number, y0: number, rows: number, est: number }
export type At = { unit: number, y0: number }
/** What the card measured of each kind: its largest piece's rows and the slowest of the last RECENT readings of that
 * size (`seen`), ms on the card's clock. Kept by the caller across attempts, as the order keeps `perRow`. */
export type Costs = Partial<Record<Kind, { rows: number, ms: number, seen?: number[] }>>
/** The readings a kind's cost is the slowest of: the device's first output (its pipelines cold) read 36 to 49 ms on
 * the 5090 where the next read under 1, and as the slowest ever it held every later batch to one output. */
export const RECENT = 16
/** The submit's bounds: `aim` ms, `slots` engine jobs (the engine's plan slots: every job written before its submit
 * needs its own), `cap` pieces (the query set's stamps), and `band` the most rows of a pass's piece (H in play, where
 * the aim alone cuts a pass; a test cuts every pass at band edges with fewer, since a measured pass runs whole on both
 * adapters and only the first output's first bands would ever cross one). */
export type Room = { aim: number, slots: number, cap: number, band?: number }

/** An output's units: its frame prepared when the one before it was another frame, its engine job, the gate's passes. */
export const unitsOf = (outputs: { kind: OutputKind, prepare: boolean }[]): Unit[] => outputs.flatMap((o, k) => [
  ...(o.prepare ? [{ kind: 'prepare' as const, output: k, rows: 1, job: true }] : []),
  { kind: o.kind, output: k, rows: 1, job: true },
  ...BANDED.map((kind) => ({ kind, output: k, rows: H, job: false })),
])

/** ms a row of a kind, at most: a reading of k steps of Chrome's clock is a time under k + 1 (src/pace.ts). */
const perRow = (costs: Costs, kind: Kind) => {
  const c = costs[kind]
  return c ? (c.ms + STEP) / c.rows : undefined
}
/** A piece's rows from y0: a job whole; a pass's band of the rows its measure fits in the aim, FIRST rows unmeasured,
 * `band` rows at most. */
export const spanOf = (u: Unit, y0: number, costs: Costs, aim: number, band = H) => {
  if (u.rows === 1) return 1
  const per = perRow(costs, u.kind)
  return Math.min(u.rows - y0, band, per ? Math.max(1, Math.floor(aim / per)) : FIRST)
}
const estOf = (u: Unit, rows: number, costs: Costs) => {
  const per = perRow(costs, u.kind)
  return per === undefined ? Infinity : per * rows
}

/** Whether the card packs pieces into one submit: once a whole masks pass reads under PACK_UNIT ms, by the fastest of its
 * recent readings (one reading stalled behind other work would otherwise stop the 5090's packing for RECENT more). The
 * integrated GPU's packed submits ran 10 to 100 times over their estimates (src/link/measure.ts), and its masks pass
 * reads 4 to 5 ms: there every piece goes alone. */
export const packs = (costs: Costs) => {
  const c = costs.masks
  return c !== undefined && (Math.min(...(c.seen ?? [c.ms])) + STEP) / c.rows * H <= PACK_UNIT
}

/** The next submit from `at`: its pieces in order while their estimates sum within the aim, its engine jobs within the
 * slots and its pieces within the cap (so a piece unmeasured or over the aim goes alone); on a card that does not pack,
 * one. */
export const nextSubmit = (units: Unit[], at: At, costs: Costs, room: Room) => {
  const together = packs(costs)
  const pieces: Piece[] = []
  let { unit, y0 } = at, sum = 0, jobs = 0
  while (unit < units.length) {
    const u = units[unit]!
    const rows = spanOf(u, y0, costs, room.aim, room.band), est = estOf(u, rows, costs)
    if (pieces.length && (!together || sum + est > room.aim || jobs + (u.job ? 1 : 0) > room.slots || pieces.length >= room.cap)) break
    pieces.push({ unit, y0, rows, est })
    sum += est
    jobs += u.job ? 1 : 0
    y0 += rows
    if (y0 >= u.rows) { unit++; y0 = 0 }
  }
  return { pieces, next: { unit, y0 }, sum }
}

/** How many of the outputs (their units in order) one batch takes: as many whole outputs as one submit holds by the
 * estimates, at least one (cut over several submits when it does not fit one), at most MOST_OUTPUTS. */
export const batchOf = (units: Unit[], costs: Costs, room: Room) => {
  const outputs = units.length ? units.at(-1)!.output + 1 : 0
  if (!outputs || !packs(costs)) return Math.min(outputs, 1)
  let sum = 0, jobs = 0, pieces = 0, taken = 0
  for (let k = 0; k < Math.min(outputs, MOST_OUTPUTS); k++) {
    const own = units.filter((u) => u.output === k)
    const est = own.reduce((s, u) => s + estOf(u, u.rows, costs), 0)
    if (own.some((u) => !(estOf(u, u.rows, costs) <= room.aim))) break
    const j = own.filter((u) => u.job).length
    if (sum + est > room.aim || jobs + j > room.slots || pieces + own.length > room.cap) break
    sum += est
    jobs += j
    pieces += own.length
    taken++
  }
  return Math.max(1, taken)
}

/** A reading told to the costs: a larger piece than any before starts the kind afresh; one of that size joins the last
 * RECENT; a smaller one is not kept. */
export const learn = (costs: Costs, kind: Kind, rows: number, ms: number) => {
  const c = costs[kind]
  if (!c || rows > c.rows) costs[kind] = { rows, ms, seen: [ms] }
  else if (rows === c.rows) {
    c.seen = [...(c.seen ?? [c.ms]), ms].slice(-RECENT)
    c.ms = Math.max(...c.seen)
  }
}

// ---- the card

const run = (job: Weighted, pass: GPUComputePassEncoder) => (typeof job === 'function' ? job : job[0])(pass)

type Pipes = { layout: GPUBindGroupLayout, pipes: Record<'gateMasks' | 'gateRows' | 'gateWindows', GPUComputePipeline> }
const made = new WeakMap<GPUDevice, Map<string, Promise<Pipes>>>()

const makePipes = async (device: GPUDevice, reference: boolean): Promise<Pipes> => {
  const code = arithmetic + '\n' + renderWgsl + '\n' + gateWgsl
  const s = (binding: number, type: GPUBufferBindingType) => ({ binding, visibility: 4, buffer: { type } })
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: 4, texture: { sampleType: 'uint', viewDimension: '2d-array' } },
      s(1, 'read-only-storage'), s(2, 'uniform'), s(3, 'read-only-storage'), s(7, 'storage'), s(8, 'storage'),
      s(11, 'storage'), s(12, 'storage'), s(13, 'storage'),
      { binding: 14, visibility: 4, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } },
    ],
  })
  const module = device.createShaderModule({ label: 'gate', code })
  const messages = (await module.getCompilationInfo()).messages.filter((m) => m.type !== 'info')
  if (messages.length) throw new Error(`gate.wgsl: ${messages.map((m) => `${m.type} ${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`)
  const one = (entry: string) => device.createComputePipelineAsync({
    label: entry, layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module, entryPoint: entry, constants: { REFERENCE: reference ? 1 : 0, BOXED } },
  })
  const [gateMasks, gateRows, gateWindows] = await Promise.all([one('gateMasks'), one('gateRows'), one('gateWindows')])
  return { layout, pipes: { gateMasks: gateMasks!, gateRows: gateRows!, gateWindows: gateWindows! } }
}

/** One output for the gate: the engine's plan of it, tau, and `base` as the engine takes it. */
export type Job = { plan: Plan, tau: number, base?: number }

/** The gate's passes on one engine (its device, its store and source). `costs` the caller keeps across attempts;
 * `pace` is asked before every submit (the player's word); `band` (tests) the most rows of a pass's piece (Room). `batch(outputs)` takes as many of the outputs as one batch
 * holds (their frames must be in the engine's store), runs them with every submit awaited, and gives each its counts;
 * a pass that did not cover every row, or any card error the caller's scopes catch, fails the attempt: nothing is
 * read as a zero. The card assumes it alone uses the engine's P between batches (`forget` after any other use). */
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
  const sums = device.createBuffer({ size: W * H * 4, usage })
  const results = device.createBuffer({ size: MOST_OUTPUTS * RESULT_WORDS * 4, usage })
  const params = device.createBuffer({ size: CAP * ENTRY, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const query = g.timestamps ? device.createQuerySet({ type: 'timestamp', count: 2 * CAP }) : undefined
  const resolved = query && device.createBuffer({ size: 16 * CAP, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const owned = [mask, sums, results, params, ...(resolved ? [resolved] : [])]
  const bytes = owned.reduce((s, b) => s + b.size, 0)
  let prepared: number | undefined
  let destroyed = false
  const stats = {
    batches: 0, outputs: 0, submits: 0, waitMs: 0, longestGpu: 0, longestWall: 0,
    /** the card's ms of each kind summed, and its pieces measured */
    ms: {} as Partial<Record<Kind, number>>, pieces: {} as Partial<Record<Kind, number>>,
    /** every piece of each kind encoded, measured or not */
    encoded: {} as Partial<Record<Kind, number>>,
  }

  const kindOf = (plan: Plan): OutputKind => (!plan.lead.translation ? 'zoom' : e.movedOf(plan) === e.sides.P ? 'still' : 'pan')

  const batch = async (outputs: Job[]) => {
    if (destroyed) throw new Error('gate: the card was destroyed')
    let last = prepared
    const all = unitsOf(outputs.slice(0, MOST_OUTPUTS).map((o) => {
      const n = (o.base ?? 0) + o.plan.n
      const prepare = n !== last
      last = n
      return { kind: kindOf(o.plan), prepare }
    }))
    const count = batchOf(all, costs, room)
    const units = all.filter((u) => u.output < count)
    const made: { bind: GPUBindGroup, current: () => void, a: number, b: number }[] = []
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
        stats.encoded[u.kind] = (stats.encoded[u.kind] ?? 0) + 1
        const pass = enc.beginComputePass(query ? { timestampWrites: { querySet: query, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } } : undefined)
        if (u.kind === 'prepare') {
          run(e.prepare(o.plan.n, o.base), pass)
          prepared = (o.base ?? 0) + o.plan.n
        } else if (u.job) {
          const out = e.outputOn(o.plan, o.tau, mask, o.base)
          run(out.job, pass)
          const frames = o.plan.readings.map((r) => r.frame)
          made[u.output] = {
            bind: device.createBindGroup({
              layout,
              entries: [
                { binding: 0, resource: e.sides.store },
                ...([[1, e.sides.table], [2, e.sides.colour], [3, out.plan], [7, e.movedOf(o.plan)], [8, e.sides.v], [11, mask], [12, results], [13, sums]] as const)
                  .map(([binding, buffer]) => ({ binding, resource: { buffer } })),
                { binding: 14, resource: { buffer: params, size: 32 } },
              ],
            }),
            current: out.current,
            a: e.layerOf((o.base ?? 0) + Math.min(...frames)),
            b: e.layerOf((o.base ?? 0) + Math.max(...frames)),
          }
        } else {
          const m = made[u.output]!
          m.current()
          words.set([p.y0, p.rows, u.output * RESULT_WORDS, m.a, m.b], entries * ENTRY / 4)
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
        const kind = units[p.unit]!.kind
        // without stamps only a lone piece is measured, by its submit's wall
        const ms = t ? between(2 * i, 2 * i + 1) : n === 1 ? wall : undefined
        if (ms === undefined) return
        learn(costs, kind, p.rows, ms)
        stats.ms[kind] = (stats.ms[kind] ?? 0) + ms
        stats.pieces[kind] = (stats.pieces[kind] ?? 0) + 1
      })
      if (end) data = got.slice(stampBytes)
      at = s.next
    }
    const r = new Uint32Array(data!)
    const read: Read[] = []
    for (let k = 0; k < count; k++) {
      const o = r.subarray(k * RESULT_WORDS, (k + 1) * RESULT_WORDS)
      for (const [pass, d] of [['masks', 0], ['row sums', 1], ['windows', 2]] as const) {
        if (o[DONE + d] !== H) throw new Error(`gate: the ${pass} of output ${k} of the batch covered ${o[DONE + d]} rows of ${H}`)
      }
      read.push({ bad: o[COUNT + MASK.bad]!, ghost: o[COUNT + MASK.ghost]!, apart: o[COUNT + MASK.apart]!, badMost: o[MOST + MASK.bad]!, ghostMost: o[MOST + MASK.ghost]! })
    }
    stats.batches++
    stats.outputs += count
    return read
  }

  const destroy = () => {
    if (destroyed) return
    destroyed = true
    for (const b of owned) b.destroy()
    query?.destroy()
  }

  return {
    batch, destroy, stats, costs, bytes,
    /** P no longer holds the frame the card prepared last (the engine was used otherwise). */
    forget: () => { prepared = undefined },
    /** For the tests: the mask word of the last output of the last batch. */
    mask,
  }
}
export type GateCard = Awaited<ReturnType<typeof gateOn>>
