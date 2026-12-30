/** The tracks' alignments on the card (src/wgsl/measure.wgsl; link2, slice 4): tracks._align as _measure (full size, 6
 * steps, the float32 luma), _refined (half size, 10 steps, tau / 2) and _search's refinements run it. The card sums
 * the normal matrix a workgroup in float32; (link3) the card's step pass adds them, solves (the damping 1e-6 of the
 * diagonal's mean plus 1e-12, Gaussian elimination with partial pivoting) and updates the matrix in double-float (link2
 * did this on the host in doubles, one read-back a step) and the float32 offset as the reference does: one read-back a
 * submit of chunks, the chunks of a submit by its measured time. The contract: out/agents/link2/browser.md. */

import type { Gpu, Pace } from '../device.ts'
import type { FasterOf } from '../pace.ts'
import type { Matrix } from '../seeds/host.ts'

import { onSubmittedWorkDone } from '@banou/ponyfill/webgpu'
import { mapForRead } from '../completion.ts'
import { allOf, bind, pipeline, storage, uniform } from '../device.ts'
import { f32 } from '../host.ts'
import { lossInvs } from '../loss.ts'
import { fasterOf, STEP } from '../pace.ts'
import normal from '../wgsl/normal.wgsl?raw'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import measureWgsl from '../wgsl/measure.wgsl?raw'
import { inverse, mul } from './chains.ts'

type Pictures = {
  a?: GPUBuffer | GPUBufferBinding, b?: GPUBuffer | GPUBufferBinding
  /** Build the pair in the same timed preparation pass as its point list. */
  prepare?: (pass: GPUComputePassEncoder) => void
}
/** A level of the alignment: its size and its two maps (float32, w x h) on the card. */
export type Level = Pictures & {
  w: number, h: number,
  /** Independent fits may share fixed first pictures and weight maps within this call. */
  shareSamples?: boolean,
}
/** A job: its start (double), its weight map on the card (`map` floats from `at`, `width` wide, a value covering
 * `factor` x `factor` points of the level). Up to four jobs may bind their own picture pairs within one chunk. */
export type AlignJob = Pictures & { m: Matrix, map: GPUBuffer, at?: number, width: number, factor: number, cells: number }

// Keep each original group of up to four jobs intact. A change in any
// one of its grids can change the sampling stride for all four pictures.
const gatherOrder = (chunks: AlignJob[][], scratch: GPUBuffer) => {
  const sets = new Map<GPUBuffer, number[]>()
  for (const [i, jobs] of chunks.entries()) {
    if (!jobs.length || jobs.some((job) => !job.a || !job.b || job.prepare || job.map === scratch)) return
    const key = jobs[0]!.map
    const indices = sets.get(key)
    if (indices) indices.push(i)
    else sets.set(key, [i])
  }
  if (sets.size < chunks.length) return [...sets.values()].flat()
}

const sameSamples = (a: AlignJob[], b: AlignJob[]) => a.length === b.length && a.every((job, i) => {
  const other = b[i]!
  return job.a === other.a && job.map === other.map && job.at === other.at && job.cells === other.cells &&
    job.width === other.width && job.factor === other.factor
})

const MOST = 8
const PAIRS = 4

/** (wire3) Work another queue has finished and not submitted (src/link/card.ts `take`), carried by an alignment's first
 * submit; `done` lets its buffers go once that submit has run. */
export type Carried = { buffers: GPUCommandBuffer[], done: () => void }

/** tracks._update: the step (2 or 4 numbers, in units of s = max(h, w) / 2) as a matrix about the map's centre. */
export const updateOf = (q: number[], model: string, w: number, h: number): Matrix => {
  const s = Math.max(h, w) / 2
  const v = q.map((x) => x / s)
  const d: Matrix = [1, 0, v[0]!, 0, 1, v[1]!, 0, 0, 1]
  if (model === 'similarity') {
    d[0] = 1 + v[2]!
    d[4] = 1 + v[2]!
    d[1] = -v[3]!
    d[3] = v[3]!
  }
  const c: Matrix = [s, 0, (w - 1) / 2, 0, s, (h - 1) / 2, 0, 0, 1]
  return mul(mul(c, d), inverse(c))
}

// (pin1-1) the loss scale's inverses, shared with the seeds' zoom (src/seeds/align.ts)
export { lossInvs }

/** The double-float words of a double: its f32 and the f32 of what is left. */
export const dfWords = (x: number): [number, number] => {
  const hi = f32(x)
  return [hi, f32(x - hi)]
}

/** ms a submit of alignments aims at (the AMD part's 100 ms rule, with room): the steps of a submit follow the
 * measured time of the ones before, as _owned's states do (src/link/card.ts). */
const ALIGN_AIM = 40
/** (wire2) A card packs units only once a quarter of a job's sums, timed alone, takes under PACK_UNIT ms. Measured on
 * the integrated GPU (quarters of 5 to 9 ms): its packed submits ran 10 to 100 times over their estimates (150 to 251 ms
 * against 2 to 40 estimated, 1881-3745, 1877-29984, 1877-27404) while each unit alone stays under 17 ms: there units go
 * one a submit, each timed. The 5090's quarters take 0.05 to 0.3 ms, and with no packing 1881-3745's tracks took 185 s
 * there for 7. */
export const PACK_UNIT = 1

/** (wire3, the review of 5c6c457, 4) How much a submit of alignments packs, by what the submits measured. A card packs
 * once three lone quarters of a job's sums are timed, and stops for the shot once two of them, and a quarter of them,
 * read over PACK_UNIT ms: one slow reading (a frame the player drew meanwhile) does not unpack the rest of the shot (53
 * submits became 4,104), and the integrated GPU, whose quarters read 5 to 9 ms but under 1 ms on a small chunk, does not
 * go on packing. A pack runs over the sum of its units' lone readings (each pass of a pack pays what a lone reading
 * leaves out: 7 to 27 times on the integrated GPU, 18.8 ms estimated and 130 run; up to 3 times and 5 ms on the 5090),
 * so a pack grows only from packs that kept to their estimates (an overrun raises the estimates it used). Allow
 * a first pair at the current quarter's price even when the median is lower. Each next pack gets
 * at most twice the estimate of one that ran within 1.5 times it and 1 ms, to
 * the aim (packs to about 165 ms passed the old rule of four times the estimate and 5 ms); a submit over twice the aim
 * ends packing for the shot. */
export const packerOf = (aim = ALIGN_AIM, unit = PACK_UNIT) => {
  const lone: number[] = []
  let middle: number | undefined
  let samples = 0, slow = 0, grown = 0, off = false
  const alone = () => samples >= 3 && slow >= 2 && 4 * slow >= samples
  const packs = () => !off && samples >= 3 && !alone()
  return {
    packs,
    /** Whether the lone readings have shown that this card takes its work one unit a submit. A stall says nothing about that. */
    alone,
    // A slow device still submits each quarter and solve separately. Once
    // their prices are known, a series of them can share a wait.
    canShareWait: (ms: number) => !off && ms <= 3 && (ms > unit || alone()),
    /** A stall ends packing for its shot. Start growth again on the next one, keeping the card's lone readings. */
    nextShot: () => { if (off) grown = 0; off = false },
    /** the most estimated ms the next submit may pack (0: one unit) */
    room: (quarter = 0) => {
      if (!packs()) return 0
      if (grown === aim) return aim
      middle ??= [...lone].sort((x, y) => x - y)[Math.floor(lone.length / 2)]!
      const first = Math.max(STEP, middle, quarter <= unit ? quarter : 0)
      return Math.min(aim, Math.max(grown, 2 * first))
    },
    /** a submit of `n` units estimated at `sum` ms took `ms` (`loneSums`: one quarter of a job's sums, alone) */
    seen: (n: number, ms: number, loneSums: boolean, sum = ms) => {
      // Keep the latest 64 for the median and count every reading for the slow card rule.
      if (n === 1 && loneSums) {
        lone[samples++ % 64] = ms
        middle = undefined
        if (ms > unit) slow++
      }
      if (n > 1 && ms <= 1.5 * sum + 1) grown = Math.min(aim, Math.max(grown, 2 * sum))
      if (ms > 2 * aim) off = true
    },
  }
}
/** The units of the next submit from unit `u0` of `count`, by their estimated ms (`cost`) and the packer's room: at
 * least one; the ms they are estimated at. */
export const packOf = (cost: (u: number) => number, u0: number, count: number, room: number, unit = PACK_UNIT) => {
  let n = 1, sum = cost(u0)
  // (wire3, the review of 7af19b1, B6) a unit estimated over PACK_UNIT ms goes alone: one lone quarter of 7 ms on the
  // integrated GPU (a chunk measured afresh in each call) let about five of them be packed to 40 ms estimated, which
  // that card runs many times over (150 to 251 ms measured); the 5090's units are well under 1 ms
  if (sum > unit) return { n, sum }
  while (u0 + n < count && Number.isFinite(sum)) {
    const next = cost(u0 + n)
    if (!(next <= unit && sum + next <= room)) break
    sum += next
    n++
  }
  return { n, sum }
}

/** Width in quarters and height in jobs for the next sums dispatch. Stop at the earlier
 * of the solve or the submit boundary. A partial job always occupies a single row. */
export const sumGrid = (jobs: number, first: number, remaining: number) => {
  const n = Math.min(4 * jobs - first, remaining)
  const column = first % 4
  return column === 0 && n >= 4 ? [4, Math.floor(n / 4)] as const : [Math.min(n, 4 - column), 1] as const
}

/** The workgroups of a job's 128 sent at once where a card is faster in pieces: together with both pictures under them
 * 1 to 2 MB. The Radeon 890M started all 128 at once, which swept pictures far larger than its cache, and took up to
 * 1.8 times as long as in pieces one after another. Apple's GPU is slower in pieces (web/NOTES.md, 22 Dec 2026).
 * The smaller levels fit whole. */
const pieceOf = (width: number) => width > 960 ? 16 : width > 480 ? 32 : 128

/** Chunks of jobs one read-back ends at most (their job words and states side by side, 1024 bytes each). */
const CHUNKS = 64

/** The submits that can share a wait and the ms of work they may queue together: single units on a card that takes each
 * of them alone, else packs. A picture drawn meanwhile waits behind them. */
export const SERIES = 16
export const SERIES_MS = 12

/** A submit of `n` units estimated at `sum`, in ms or in any other measure of their work. */
type Sent = { n: number, sum: number }
/** The submits that may leave before one wait. A single unit is estimated at the most it took, so it counts in full. The
 * estimate of a pack counts a step of the clock for each unit, up to 20 times what the pack takes on a fast card, and on
 * a slow one it can take far more: it has a price, what the last ones took of their estimates. Both prices are the worst
 * of the last ones, or half of the price before where that is more. The first pack goes alone, and so does a submit
 * without an estimate. A price learnt on packs over few points is too low for the next ones, which can hold a hundred
 * times as many: whatever the prices, the estimates themselves stay within `most` together. */
export const flightOf = (most = 4 * SERIES_MS) => {
  let unitPrice = 1, packPrice = Infinity
  const msOf = (x: Sent) => (x.n > 1 ? packPrice : unitPrice) * x.sum
  return {
    /** Whether `next` may follow the ones of `sent` without a wait. */
    fits: (sent: Sent[], next: Sent) => {
      if (sent.length >= SERIES) return false
      // Add next first in both totals. Rounding at a limit can change the wait.
      let ms = msOf(next), sum = next.sum
      for (const x of sent) {
        ms += msOf(x)
        sum += x.sum
      }
      return ms <= SERIES_MS && sum <= most
    },
    landed: (sent: Sent[], ms: number[]) => {
      let unit: number | undefined, pack: number | undefined
      for (let i = 0; i < sent.length; i++) {
        const { n, sum } = sent[i]!
        if (!(sum < Infinity)) continue
        const price = (ms[i]! + STEP) / sum
        if (n > 1) pack = Math.max(pack ?? 0, price)
        else unit = Math.max(unit ?? 1, price)
      }
      if (unit !== undefined) unitPrice = Math.max(unit, unitPrice < Infinity ? unitPrice / 2 : 0)
      if (pack !== undefined) packPrice = Math.max(pack, packPrice < Infinity ? packPrice / 2 : 0)
    },
  }
}

// Six bits apiece for the chunk, iteration + 1 and part + 2. Preparation
// has iteration -1. Parts are the solve (-2) or quarters 0 to 31.
type Unit = number
const chunkAt = (u: Unit) => u >>> 12
const iterationAt = (u: Unit) => ((u >>> 6) & 63) - 1
const partAt = (u: Unit) => (u & 63) - 2
type Kind = 'prep' | 'step' | 'sums'
const kind = (u: Unit): Kind => iterationAt(u) < 0 ? 'prep' : partAt(u) < 0 ? 'step' : 'sums'
/** What one submit takes: `n` units estimated at `sum` ms, and any empty quarters behind the last of them. */
type Part = { units: Unit[], n: number, sum: number }

const GROUP_POINTS = 1024
const QUARTER_POINTS = 32 * GROUP_POINTS

/** Only a full first quarter can price another chunk's sums. */
export const fullQuarter = (previous: number | undefined, points: number, ms: number) =>
  points < QUARTER_POINTS ? previous : Math.max(previous ?? 0, ms + STEP)

/** Share one device's timing estimates across shots. A live player can lower
 * the limit on combined work while retaining the same stall detection. */
export const alignmentTimes = (limit = ALIGN_AIM) => ({
  limit, levels: new Map<number, { prep: number, step: number, quarter?: number }>(), packer: packerOf(), flight: flightOf(),
  /** whether a level's sums finish sooner whole or in pieces */
  ways: new Map<number, FasterOf>(),
})

/** What `alignOn` runs, asked for at once. A caller can wait for them with its own. */
export const alignPipes = (device: GPUDevice) => {
  const code = [arithmetic, normal, measureWgsl].join('\n')
  const make = (e: string) => pipeline(device, `measure ${e}`, code, {}, e)
  return allOf({ sums: make('sums'), unite: make('unite'), rowCounts: make('rowCounts'), scan: make('scan'), listRows: make('listRows'), step: make('step') })
}

/** Align jobs on this shot's maps, sharing the device's timings when its own clock is available.
 * A caller can supply weights in job order directly in `weights` for one chunk. Use its exact offsets.
 * The next alignment can overwrite the buffer. */
export const alignOn = async (g: Gpu, pace?: Pace, times?: ReturnType<typeof alignmentTimes>) => {
  const { device } = g
  const pipes = await alignPipes(device)
  const chosen = storage(device, 131072 * 4)
  const samples = storage(device, MOST * 131072 * 4)
  const partial = storage(device, MOST * 128 * 20 * 4)
  const head = storage(device, 16)
  const marks = storage(device, 1920 * 1080 * 4)
  const rows = storage(device, (1080 * (16 + 2) + 1) * 4)
  const jobsBuf = storage(device, CHUNKS * 1024)
  const stateBuf = storage(device, CHUNKS * 1024)
  const wmaps = storage(device, MOST * 540 * 960 * 4)
  const stats = { calls: 0, steps: 0, reads: 0, submits: 0, wall: 0, longestSubmit: 0, longestGpu: 0, longestFirst: 0, longestEstimate: 0, timed: 0, corrected: 0, paced: 0, gpuMs: 0, waitMs: 0, readBytes: 0, packs: true, longestOf: { prep: 0, sums: 0, step: 0 } }
  // a submit of one step on a slow card timed on the GPU's clock (where the adapter has timestamps)
  const query = g.timestamps ? device.createQuerySet({ type: 'timestamp', count: 2 }) : undefined
  const resolved = query && device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const staging = device.createBuffer({ size: CHUNKS * 1024 + 16 * SERIES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  // Every submission gets its own timing pair. A series runs in the queue's order
  // and waits on its last copy, without changing any command buffer.
  const timedSubmit = async (commands: GPUCommandEncoder[], stateBytes: number, series: Part[], before: GPUCommandBuffer[] = []) => {
    const first = series[0]!.units[0]!
    const probe = query && series.length === 1 && series[0]!.units.length === 1 && iterationAt(first) === 0 && partAt(first) === 0
    let s0 = 0
    for (const [index, e] of commands.entries()) {
      if (stateBytes && index === commands.length - 1) e.copyBufferToBuffer(stateBuf, 0, staging, 0, stateBytes)
      if (query) {
        e.resolveQuerySet(query, 0, 2, resolved!, 0)
        e.copyBufferToBuffer(resolved!, 0, staging, stateBytes + index * 16, 16)
      }
      // Only the first quarter of the first job returns the point count.
      if (probe) e.copyBufferToBuffer(head, 8, staging, 16, 4)
      if (pace) {
        stats.paced++
        for (let wait = pace(); wait; wait = pace()) await wait
      }
      if (!index) s0 = performance.now()
      device.queue.submit(index ? [e.finish()] : [...before, e.finish()])
      stats.submits++
    }
    const bytes = stateBytes + (query ? 16 * commands.length : 0) + (probe ? 4 : 0)
    const reading = bytes ? await mapForRead(device, staging, pace, bytes) : undefined
    if (!reading) await onSubmittedWorkDone(device.queue)
    const wall = (reading?.ready ?? performance.now()) - s0
    stats.longestSubmit = Math.max(stats.longestSubmit, wall)
    stats.waitMs += wall
    const mapped = reading?.data
    const states = stateBytes ? new Float32Array(mapped!.slice(0, stateBytes)) : undefined
    const points = probe ? new Uint32Array(mapped!, 16, 1)[0] : undefined
    let ms = wall, each = [wall]
    if (query) {
      const ticks = new BigUint64Array(mapped!, stateBytes, 2 * commands.length)
      each = series.map(({ units, n }, i) => {
        const a = ticks[2 * i]!, b = ticks[2 * i + 1]!
        const elapsed = b >= a ? Number(b - a) / 1e6 : wall
        stats.gpuMs += elapsed
        if (n === 1) stats.longestOf[kind(units[0]!)] = Math.max(stats.longestOf[kind(units[0]!)], elapsed)
        return elapsed
      })
      ms = Math.max(...each)
      stats.timed += commands.length
      stats.longestGpu = Math.max(stats.longestGpu, ms)
      if (iterationAt(first) === -1) stats.longestFirst = Math.max(stats.longestFirst, ms)
    } else stats.gpuMs += wall
    if (bytes) staging.unmap()
    stats.readBytes += bytes
    if (states) stats.reads++
    return { ms, each, states, points }
  }
  // ms of the card's time a chunk's chosen points (prep) and a step take, as last measured on the GPU's clock (else
  // the wall), a level's own. Pricing a whole frame by a small chunk once gave an 851 ms submit on the integrated
  // GPU. Until the card measures a full quarter at this level, each chunk's first quarter still goes alone.
  const { levels: ests, packer, ways, flight } = g.timestamps && times ? times : alignmentTimes()
  packer.nextShot()
  // where a sums dispatch begins: a job and one of its 128 workgroups
  const starts = new Map<number, GPUBuffer>()
  const startAt = (job: number, group: number) => {
    const at = 128 * job + group
    if (!starts.has(at)) starts.set(at, uniform(device, new Uint32Array([job, group, 0, 0])))
    return starts.get(at)!
  }

  const callUniform = (l: Level, model: string, jobs: number, cell: number) => {
    const s = Math.max(l.w, l.h) / 2
    const d = new DataView(new ArrayBuffer(64))
    ;[l.w, l.h, model === 'similarity' ? 1 : 0, jobs].forEach((v, i) => d.setUint32(4 * i, v, true))
    ;[(l.w - 1) / 2, (l.h - 1) / 2, f32(1 / s), 0, f32(1 / (l.w - 1)), f32(1 / (l.h - 1)), l.w - 1, l.h - 1].forEach((v, i) => d.setFloat32(16 + 4 * i, v, true))
    d.setUint32(48, cell, true)
    d.setUint32(52, l.w / cell, true)
    return uniform(device, new Uint8Array(d.buffer))
  }
  /** c and c^-1 of the level (tracks._update's _scale), 1e-6 and 1e-12, s: what the step pass reads in double-float */
  const constsOf = (l: Level) => {
    const s = Math.max(l.w, l.h) / 2
    const c: Matrix = [s, 0, (l.w - 1) / 2, 0, s, (l.h - 1) / 2, 0, 0, 1]
    const out = new Float32Array(44)
    ;[c, inverse(c)].forEach((m, k) => m.forEach((v, i) => { const [hi, lo] = dfWords(v); out[18 * k + i] = hi; out[18 * k + 9 + i] = lo }))
    out.set([...dfWords(1e-6), ...dfWords(1e-12), s], 36)
    return out
  }
  // writeBuffer snapshots each active prefix before the next chunk reuses it.
  const words = new Uint8Array(80 * MOST)
  const params = new DataView(words.buffer)
  const st = new Float32Array(20 * MOST)
  const run = (pass: GPUComputePassEncoder, p: GPUComputePipeline, res: (GPUBuffer | GPUBindingResource | undefined)[],
    x: number, y = 1, groups?: GPUBindGroup[], key = 0) => {
    pass.setPipeline(p)
    pass.setBindGroup(0, groups ? groups[key] ??= bind(device, p, res) : bind(device, p, res))
    pass.dispatchWorkgroups(x, y)
  }

  // The loss schedule, sampling grids and solver slots are fixed for this
  // shot. Only a chunk may keep a binding to its pictures and region.
  type Layout = { u: GPUBuffer, prep: GPUBindGroup[], steps: GPUBindGroup[][] }
  type Schedule = { inv: number, consts: GPUBuffer, nexts: GPUBuffer[], layouts: Map<string, Layout> }
  const schedules = new Map<string, Schedule>()
  const callOf = (level: Level, model: string, scale: number, iters: number) => {
    const key = [level.w, level.h, scale, iters].join()
    let schedule = schedules.get(key)
    if (!schedule) {
      const invs = lossInvs(scale, iters), consts = storage(device, constsOf(level))
      const nexts = invs.map((_, it) => uniform(device, new Float32Array([invs[it + 1] ?? 0, 0, 0, 0])))
      schedules.set(key, schedule = { inv: invs[0]!, consts, nexts, layouts: new Map() })
    }
    return { level, model, iters, ...schedule }
  }
  type Call = ReturnType<typeof callOf>
  /** A chunk's job words and states, written to its own 1024 bytes, and what its passes bind. */
  const chunkOf = ({ level, model, inv, layouts }: Call, jobs: AlignJob[], ci: number, maps: Pictures) => {
    const factor = jobs[0]?.factor ?? 1
    const cell = [2, 4, 8].includes(factor) && level.h % factor === 0 &&
      jobs.every((j) => j.factor === factor && j.width * factor === level.w) ? factor : 1
    const key = [model, jobs.length, cell].join()
    let layout = layouts.get(key)
    if (!layout) layouts.set(key, layout = { u: callUniform(level, model, jobs.length, cell), prep: [], steps: [] })
    const { u, prep } = layout
    const steps = layout.steps[ci] ??= []
    const offs: number[] = []
    const bytes = 80 * jobs.length
    words.fill(0, 0, bytes)
    st.fill(0, 0, bytes / 4)
    let at = 0
    jobs.forEach((j, i) => {
      offs.push(at)
      const start = 80 * i
      j.m.forEach((v, k) => {
        const [hi, lo] = dfWords(v)
        params.setFloat32(start + 4 * k, hi, true)
        st[20 * i + k] = hi
        st[20 * i + 9 + k] = lo
      })
      params.setFloat32(start + 40, inv, true)
      params.setUint32(start + 48, at, true)
      params.setUint32(start + 52, j.width, true)
      params.setUint32(start + 56, j.factor, true)
      at += j.cells
    })
    device.queue.writeBuffer(jobsBuf, 1024 * ci, words.subarray(0, bytes))
    device.queue.writeBuffer(stateBuf, 1024 * ci, st.subarray(0, bytes / 4))
    const slot = { buffer: jobsBuf, offset: 1024 * ci, size: 80 * jobs.length }
    const stateSlot = { buffer: stateBuf, offset: 1024 * ci, size: 80 * jobs.length }
    // a single map is read where it lies
    const weights = jobs.length === 1 && !jobs[0]!.at ? jobs[0]!.map : wmaps
    return { jobs, u, cell, offs, slot, stateSlot, maps, weights, prep, steps, sums: [] as GPUBindGroup[] }
  }
  type Chunk = ReturnType<typeof chunkOf>
  // A sums dispatch can span consecutive jobs only while they read the same second picture.
  const gridOf = ({ jobs }: Chunk, first: number, remaining: number) => {
    const grid = sumGrid(jobs.length, first, remaining)
    const job = first >> 2
    for (let i = 1; i < grid[1]; i++) if (jobs[job + i]!.b !== jobs[job]!.b) return [grid[0], i] as const
    return grid
  }
  const append = (out: Unit[], ci: number, jobs: number, iters: number, reuse = false) => {
    const chunk = ci << 12
    if (!reuse) out.push(chunk + 2)
    for (let it = 0; it < iters; it++) {
      const step = chunk + ((it + 1) << 6)
      for (let b = 0; b < 4 * jobs; b++) out.push(step + 2 + b)
      out.push(step)
    }
    return out.length
  }
  /** Encode units of one chunk that follow each other. `filled` of a job's 128 workgroups hold points. */
  const write = (pass: GPUComputePassEncoder, { level, consts, nexts }: Call, c: Chunk, these: Unit[], pieces: boolean, filled = 128) => {
    const piece = pieceOf(level.w)
    for (let i = 0; i < these.length; i++) {
      const it = iterationAt(these[i]!), j = partAt(these[i]!)
      if (it === -1) {
        c.maps.prepare?.(pass)
        run(pass, pipes.unite, [c.u, undefined, undefined, undefined, c.slot, c.weights, undefined, undefined, marks], Math.ceil(level.w / (16 * c.cell)), Math.ceil(level.h / (16 * c.cell)))
        run(pass, pipes.rowCounts, [c.u, undefined, undefined, undefined, undefined, undefined, undefined, undefined, marks, rows], Math.ceil(level.h / (4 * c.cell)), 1, c.prep, 0)
        run(pass, pipes.scan, [c.u, undefined, undefined, undefined, undefined, undefined, undefined, head, undefined, rows], 1, 1, c.prep, 1)
        const a = c.maps.a
        run(pass, pipes.listRows, [c.u, a, undefined, chosen, undefined, undefined, undefined, undefined, marks, rows,
          undefined, undefined, undefined, undefined, undefined, samples, c.jobs[1]?.a ?? a, c.jobs[2]?.a ?? a, c.jobs[3]?.a ?? a],
        Math.ceil(level.h * 16 / 64))
      } else if (j >= 0) {
        // in pieces: the quarters of this job that follow each other, the last piece with points and the empty rest at once
        const [width, height] = pieces ? [Math.min(4 - j % 4, these.length - i), 1] as const : gridOf(c, j, these.length - i)
        const from = 32 * (j % 4), to = from + 32 * width
        for (let at = from; at < to;) {
          const n = pieces && at + piece < filled ? Math.min(piece, to - at) : to - at
          run(pass, pipes.sums, [c.u, samples, c.jobs[j >> 2]!.b ?? c.maps.b, chosen, c.slot, c.weights, partial, head, undefined, undefined, undefined, undefined, undefined, undefined, startAt(j >> 2, at)], n, height, c.sums, (j >> 2) * 128 + at)
          at += n
        }
        i += width * height - 1
      } else {
        run(pass, pipes.step, [c.u, undefined, undefined, undefined, undefined, undefined, partial, head, undefined, undefined, c.slot, c.stateSlot, consts, nexts[it]], c.jobs.length, 1, c.steps, it)
        stats.steps++
      }
    }
  }

  /** tracks._align of every job of every chunk on `level` from its start, `iters` steps, loss scale `scale`; a chunk's
   * chosen points the union of its jobs' weights (the reference's chunk of _measure). The steps run on the card, in
   * order, a chunk's steps after its chosen points; the steps a submit follow the measured time of a step (the first
   * submit one step, timed alone; the AMD part takes about 50 ms a step of four jobs at full size), and one read-back
   * ends each group of CHUNKS chunks. At most MOST jobs a chunk. */
  const runChunks = async (level: Level, chunks: AlignJob[][], model: string, scale: number, iters: number, carried: { before?: Carried }): Promise<Matrix[][]> => {
    const call = callOf(level, model, scale, iters)
    const out: Matrix[][] = []
    const order = level.shareSamples && chunks.length > 1 ? gatherOrder(chunks, wmaps) : undefined
    for (let g0 = 0; g0 < chunks.length; g0 += CHUNKS) {
      const group = order ? order.slice(g0, g0 + CHUNKS).map((i) => chunks[i]!) : chunks.slice(g0, g0 + CHUNKS)
      // each chunk's words are written before the group's first submit
      const prepared = group.map((jobs, ci) => {
        if (jobs.length > MOST) throw new Error(`${jobs.length} jobs of one alignment: over ${MOST}`)
        const own = jobs.some((j) => j.a || j.b)
        if (own && jobs.length > PAIRS) throw new Error('over 4 jobs with maps of their own')
        if (own && !jobs.every((j) => j.a && j.b)) throw new Error('Incomplete alignment pictures.')
        return chunkOf(call, jobs, ci, own ? jobs[0]! : level)
      })
      const units: Unit[] = []
      if (!ests.has(level.w)) ests.set(level.w, { prep: Infinity, step: Infinity })
      const est = ests.get(level.w)!
      const piece = pieceOf(level.w)
      if (!ways.has(level.w)) ways.set(level.w, fasterOf(!!query && piece < 128))
      const wayOf = ways.get(level.w)!
      const ends = prepared.map((c, ci) => {
        const reuse = !!order && ci > 0 && sameSamples(group[ci - 1]!, c.jobs)
        return append(units, ci, c.jobs.length, iters, reuse)
      })
      const encode = (e: GPUCommandEncoder, these: Unit[], pieces: boolean) => {
        const ci = chunkAt(these[0]!), first = iterationAt(these[0]!)
        const c = prepared[ci]!
        if (first === -1) {
          if (c.weights === wmaps) c.jobs.forEach((j, i) => {
            const at = j.at ?? 0
            if (j.map !== wmaps) e.copyBufferToBuffer(j.map, 4 * at, wmaps, 4 * c.offs[i]!, 4 * j.cells)
            else if (at !== c.offs[i]) throw new Error('Misplaced alignment weights.')
          })
        }
        const pass = e.beginComputePass(query ? { timestampWrites: { querySet: query, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined)
        write(pass, call, c, these, pieces, filledOf(ci))
        pass.end()
      }
      // What was read of the chunk whose point list is on the card. Its last quarter can be empty even when its first two
      // take 4 ms each: keep the slowest reading. `occupied` and `filled` are the quarters and the workgroups of each
      // job's 128 that hold points, once the chunk's first quarter has read their number.
      let here: { chunk: number, quarter?: number, occupied?: number, filled?: number } = { chunk: -1 }
      const filledOf = (chunk: number) => (chunk === here.chunk ? here.filled : undefined) ?? 128
      /** The workgroups with points in these units, and in the largest dispatch if they go whole. */
      const loadOf = (part: Unit[]) => {
        let all = 0, largest = 0
        for (let i = 0; i < part.length; i++) {
          const ci = chunkAt(part[i]!), it = iterationAt(part[i]!), j = partAt(part[i]!)
          if (it < 0 || j < 0) continue
          const [width, height] = gridOf(prepared[ci]!, j, part.length - i)
          const groups = height * Math.max(0, Math.min(32 * width, filledOf(ci) - 32 * (j % 4)))
          all += groups
          largest = Math.max(largest, groups)
          i += width * height - 1
        }
        return { all, largest }
      }
      const cost = (k: Kind, chunk: number) => k === 'sums' ? (chunk === here.chunk ? here.quarter : undefined) ?? est.quarter ?? Infinity : est[k]
      const costAt = (u: number) => cost(kind(units[u]!), chunkAt(units[u]!))
      const learn = (k: Kind, chunk: number, ms: number) => {
        if (k !== 'sums') est[k] = ms
        else if (chunk === here.chunk) here.quarter = Math.max(here.quarter ?? 0, ms)
      }
      let u0 = 0
      // (wire3, cut 1) the group's first submit carries what the caller queued before it, its last
      // the copy of the group's states for the read-back: two awaited submits fewer a group, the same work in order
      while (u0 < units.length) {
        // Metal rejected a submit spanning the reload of the shared maps even at 64 passes. End at the chunk.
        const ci = chunkAt(units[u0]!), it = iterationAt(units[u0]!), part = partAt(units[u0]!)
        if (ci !== here.chunk) here = { chunk: ci }
        // Time the rest of a split first job before extrapolating to later jobs, even without timestamps.
        const probing = it === 0 && part > 0 && part < 4
        const stop = probing ? u0 + 4 - part : ends[ci]!
        const room = Math.min(times?.limit ?? ALIGN_AIM, packer.room(cost('sums', ci)))
        const { n, sum } = packOf(costAt, u0, stop, room)
        // Empty quarters still write zero sums. Finish them in the same dispatch as the last active one.
        const upTo = (end: number) => {
          const last = units[end - 1]!, col = partAt(last) % 4
          return end + (kind(last) === 'sums' && here.occupied !== undefined && col + 1 >= here.occupied ? 3 - col : 0)
        }
        // A series of single units starts after the first job's probe, takes units whose
        // prices are known and ends with the chunk at the latest.
        const series: Part[] = []
        const probe = it === 0 && part >= 0 && part < 4
        if (query && n === 1 && it >= 0 && !probe && here.quarter !== undefined && packer.canShareWait(here.quarter)) {
          let queued = 0
          for (let at = u0; at < ends[ci]! && series.length < SERIES;) {
            // The jobs of a chunk can cost very differently. Measure each one before a series crosses them.
            const step = iterationAt(units[at]!), piece = partAt(units[at]!)
            if (series.length && step === 0 && (piece < 0 || piece % 4 === 0)) break
            const price = at === u0 ? sum : costAt(at)
            queued += price
            if (queued > SERIES_MS) break
            const end = upTo(at + 1)
            series.push({ units: units.slice(at, end), n: 1, sum: price })
            at = end
          }
        }
        if (series.length < 2) series.splice(0, 1, { units: units.slice(u0, upTo(u0 + n)), n, sum })
        // Packs follow each other, across the chunks too, once the rest of a split first job is timed.
        if (query && n > 1 && !probing) for (let at = u0 + series[0]!.units.length; at < units.length;) {
          const next = packOf(costAt, at, ends[chunkAt(units[at]!)]!, room)
          if (!flight.fits(series, next)) break
          series.push({ units: units.slice(at, at += next.n), ...next })
        }
        u0 += series.reduce((k, part) => k + part.units.length, 0)
        const tried = series.map(() => wayOf())
        const commands = series.map(({ units }, i) => {
          const e = device.createCommandEncoder()
          encode(e, units, tried[i]!.pieces)
          return e
        })
        for (const { n, sum } of series) if (n > 1) stats.longestEstimate = Math.max(stats.longestEstimate, sum)
        const stateBytes = u0 === units.length ? 1024 * group.length : 0
        const { ms, each, states, points } = await timedSubmit(commands, stateBytes, series, carried.before?.buffers)
        if (points !== undefined) {
          here.filled = Math.ceil(points / GROUP_POINTS)
          here.occupied = Math.ceil(points / QUARTER_POINTS)
          est.quarter = fullQuarter(est.quarter, points, ms)
        } else if (probing && here.occupied !== undefined && part < here.occupied) {
          // A full first quarter may contain mostly zero weights. Its busier neighbours
          // can raise that initial estimate before the next chunk borrows it.
          const active = Math.min(n, here.occupied - part)
          est.quarter = Math.max(est.quarter ?? 0, ms / active + STEP)
        }
        carried.before?.done()
        carried.before = undefined
        if (n > 1) flight.landed(series, each)
        // Timing a series does not prove what a single quarter costs from idle.
        else packer.seen(1, ms, series.length === 1 && kind(series[0]!.units[0]!) === 'sums')
        series.forEach(({ units, n, sum }, i) => {
          const way = tried[i]!
          if (!way.settled) {
            const { all, largest } = loadOf(units)
            // A half-resolution quarter uses 32 workgroups in both layouts.
            if (largest > piece && way.took(each[i]! / all) && piece < 32) est.quarter = undefined
          }
          const chunk = chunkAt(units[0]!)
          if (n === 1) return learn(kind(units[0]!), chunk, Math.max(STEP, each[i]!))
          packer.seen(n, each[i]!, false, sum)
          if (each[i]! <= sum) return
          for (const k of new Set(units.map(kind))) learn(k, chunk, cost(k, chunk) * each[i]! / sum)
          stats.corrected++
        })
        stats.packs = packer.packs()
        if (states) prepared.forEach((c, ci) => {
          out[order?.[g0 + ci] ?? g0 + ci] = c.jobs.map((_, i) =>
            Array.from({ length: 9 }, (_, k) => states[256 * ci + 20 * i + k]! + states[256 * ci + 20 * i + 9 + k]!))
        })
      }
    }
    return out
  }
  const alignMany = async (level: Level, chunks: AlignJob[][], model: string, scale: number, iters: number, before?: Carried) => {
    const t0 = performance.now()
    stats.calls++
    const carried = { before }
    try {
      return await runChunks(level, chunks, model, scale, iters, carried)
    } finally {
      carried.before?.done()
      stats.wall += performance.now() - t0
    }
  }
  /** One chunk's alignment (tracks._align of `jobs` together). */
  const align = async (level: Level, jobs: AlignJob[], model: string, scale: number, iters: number, before?: Carried) => (await alignMany(level, [jobs], model, scale, iters, before))[0]!
  /** One job's alignment queued whole in a pass of the caller's, its words and its state in place `ci` (1024 bytes each).
   * Nothing else may be aligned until that pass has run. */
  const queue = (pass: GPUComputePassEncoder, ci: number, level: Level, job: AlignJob, model: string, scale: number, iters: number) => {
    const call = callOf(level, model, scale, iters)
    const units: Unit[] = []
    append(units, ci, 1, iters)
    write(pass, call, chunkOf(call, [job], ci, job.a ? job : level), units, ways.get(level.w)?.().pieces ?? false)
  }
  /** Whole alignments of one job queued together: whether the card is known to take them within SERIES_MS, and what they took. */
  const whole = (levels: [w: number, iters: number][]) => {
    const sum = levels.reduce((ms, [w, iters]) => {
      const { prep, step, quarter } = ests.get(w) ?? {}
      return ms + (prep! + iters * (step! + 4 * quarter!) || Infinity)
    }, 0)
    return { fits: () => packer.packs() && flight.fits([], { n: 2, sum }), took: (ms: number) => flight.landed([{ n: 2, sum }], [ms]) }
  }
  const destroy = () => {
    for (const b of [chosen, samples, partial, head, marks, rows, jobsBuf, stateBuf, wmaps, resolved, staging]) b?.destroy()
    for (const u of starts.values()) u.destroy()
    for (const { consts, nexts, layouts } of schedules.values()) {
      consts.destroy()
      for (const u of nexts) u.destroy()
      for (const layout of layouts.values()) layout.u.destroy()
    }
    schedules.clear()
    query?.destroy()
  }
  /** `sums`: the last step's workgroup sums of the last call (what the stage tap reads back). */
  return { align, alignMany, queue, whole, jobs: jobsBuf, states: stateBuf, stats, destroy, weights: wmaps, sums: partial }
}
