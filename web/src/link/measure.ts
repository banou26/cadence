/** The tracks' alignments on the card (src/wgsl/measure.wgsl; link2, slice 4): tracks._align as _measure (full size, 6
 * steps, the float32 luma), _refined (half size, 10 steps, tau / 2) and _search's refinements run it. The card sums
 * the normal matrix a workgroup in float32; (link3) the card's step pass adds them, solves (the damping 1e-6 of the
 * diagonal's mean plus 1e-12, Gaussian elimination with partial pivoting) and updates the matrix in double-float (link2
 * did this on the host in doubles, one read-back a step) and the float32 offset as the reference does: one read-back a
 * submit of chunks, the chunks of a submit by its measured time. The contract: out/agents/link2/browser.md. */

import type { Gpu } from '../device.ts'
import type { Matrix } from '../seeds/host.ts'

import { bind, pipeline, storage, uniform } from '../device.ts'
import { f32 } from '../host.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import measureWgsl from '../wgsl/measure.wgsl?raw'
import { inverse, mul } from './chains.ts'

/** A level of the alignment: its size and its two maps (float32, w x h) on the card. */
export type Level = { w: number, h: number, a?: GPUBuffer, b?: GPUBuffer }
/** A job: its start (double), its weight map on the card (`map` floats from `at`, `width` wide, a value covering
 * `factor` x `factor` points of the level). */
export type AlignJob = { m: Matrix, map: GPUBuffer, at?: number, width: number, factor: number, cells: number, a?: GPUBuffer, b?: GPUBuffer }

const MOST = 8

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

/** The double-float words of a double: its f32 and the f32 of what is left. */
export const dfWords = (x: number): [number, number] => {
  const hi = f32(x)
  return [hi, f32(x - hi)]
}

/** ms a submit of alignments aims at (the AMD part's 100 ms rule, with room): the steps of a submit follow the
 * measured time of the ones before, as _owned's states do (src/link/card.ts). */
const ALIGN_AIM = 40
/** Chunks of jobs one read-back ends at most (their job words and states side by side, 1024 bytes each). */
const CHUNKS = 64

export const alignOn = async (g: Gpu) => {
  const { device } = g
  const code = arithmetic + '\n' + measureWgsl
  const make = (e: string) => pipeline(device, `measure ${e}`, code, {}, e)
  const pipes = { sums: await make('sums'), unite: await make('unite'), rowCounts: await make('rowCounts'), scan: await make('scan'), rowScan: await make('rowScan'), listRows: await make('listRows'), step: await make('step') }
  const chosen = storage(device, 131072 * 4)
  const partial = storage(device, MOST * 128 * 20 * 4)
  const head = storage(device, 16)
  const marks = storage(device, 1920 * 1080 * 4)
  const rows = storage(device, (2 * 1080 * 16 + 2 * 1080) * 4)
  const jobsBuf = storage(device, CHUNKS * 1024)
  const stateBuf = storage(device, CHUNKS * 1024)
  // _measure's jobs read frames of their own: their maps side by side (4 at most a chunk)
  const arena = { a: storage(device, 4 * 1920 * 1080 * 4), b: storage(device, 4 * 1920 * 1080 * 4) }
  const wmaps = storage(device, MOST * 540 * 960 * 4)
  const stats = { calls: 0, steps: 0, reads: 0, submits: 0, wall: 0, longestSubmit: 0, longestGpu: 0, longestFirst: 0, longestEstimate: 0, timed: 0, longestOf: { prep: 0, sums: 0, step: 0 } }
  // a submit of one step on a slow card timed on the GPU's clock (where the adapter has timestamps)
  const query = g.timestamps ? device.createQuerySet({ type: 'timestamp', count: 2 }) : undefined
  const resolved = query && device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const stampRead = query && device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const timedSubmit = async (e: GPUCommandEncoder, first = false, what?: 'prep' | 'sums' | 'step') => {
    if (query) { e.resolveQuerySet(query, 0, 2, resolved!, 0); e.copyBufferToBuffer(resolved!, 0, stampRead!, 0, 16) }
    const s0 = performance.now()
    device.queue.submit([e.finish()])
    stats.submits++
    await device.queue.onSubmittedWorkDone()
    const wall = performance.now() - s0
    stats.longestSubmit = Math.max(stats.longestSubmit, wall)
    if (!query) return wall
    await stampRead!.mapAsync(GPUMapMode.READ)
    const [a, b] = new BigUint64Array(stampRead!.getMappedRange())
    stampRead!.unmap()
    stats.timed++
    const ms = b! >= a! ? Number(b! - a!) / 1e6 : wall
    stats.longestGpu = Math.max(stats.longestGpu, ms)
    if (first) stats.longestFirst = Math.max(stats.longestFirst, ms)
    if (what) stats.longestOf[what] = Math.max(stats.longestOf[what], ms)
    return ms
  }
  // ms of the card's time a chunk's chosen points (prep) and a step take, as last measured on the GPU's clock (else
  // the wall)
  // (a level's own: the half size's steps cost a quarter of the full size's; and a job's maps differ in their points)
  const ests = new Map<number, { prep: number, sums: number, step: number }>()
  // the first job and block of a sums dispatch: job j, its quarter b (32 of its 128 workgroups) at parts[4 j + b]
  const parts = Array.from({ length: 4 * MOST }, (_, i) => uniform(device, new Uint32Array([i >> 2, 32 * (i & 3), 0, 0])))

  const callUniform = (l: Level, model: string, jobs: number) => {
    const s = Math.max(l.w, l.h) / 2
    const d = new DataView(new ArrayBuffer(48))
    ;[l.w, l.h, model === 'similarity' ? 1 : 0, jobs].forEach((v, i) => d.setUint32(4 * i, v, true))
    ;[(l.w - 1) / 2, (l.h - 1) / 2, f32(1 / s), 0, f32(1 / (l.w - 1)), f32(1 / (l.h - 1)), l.w - 1, l.h - 1].forEach((v, i) => d.setFloat32(16 + 4 * i, v, true))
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
  const jobWords = (m: Matrix, offset: number, inv: number, wOff: number, wW: number, wF: number, aOff: number, bOff: number) => {
    const d = new DataView(new ArrayBuffer(80))
    m.forEach((v, i) => d.setFloat32(4 * i, f32(v), true))
    d.setFloat32(36, offset, true)
    d.setFloat32(40, inv, true)
    ;[wOff, wW, wF, aOff, bOff, 0, 0, 0].forEach((v, i) => d.setUint32(48 + 4 * i, v, true))
    return new Uint8Array(d.buffer)
  }
  const run = (pass: GPUComputePassEncoder, p: GPUComputePipeline, res: (GPUBuffer | GPUBindingResource | undefined)[], x: number, y = 1) => {
    pass.setPipeline(p)
    pass.setBindGroup(0, bind(device, p, res))
    pass.dispatchWorkgroups(x, y)
  }

  /** tracks._align of every job of every chunk on `level` from its start, `iters` steps, loss scale `scale` (falling
   * from 8 times); a chunk's chosen points the union of its jobs' weights (the reference's chunk of _measure). The
   * steps run on the card, in order, a chunk's steps after its chosen points; the steps a submit follow the measured
   * time of a step (the first submit one step, timed alone; the AMD part takes about 50 ms a step of four jobs at full
   * size), and one read-back ends each group of CHUNKS chunks. At most MOST jobs a chunk. */
  const alignMany = async (level: Level, chunks: AlignJob[][], model: string, scale: number, iters: number): Promise<Matrix[][]> => {
    const t0 = performance.now()
    stats.calls++
    const made: GPUBuffer[] = []
    const consts = storage(device, constsOf(level))
    made.push(consts)
    const invs = Array.from({ length: iters }, (_, it) => f32(1 / (scale * 8 ** (1 - it / Math.max(iters - 1, 1)))))
    const nexts = invs.map((_, it) => { const u = uniform(device, new Float32Array([invs[it + 1] ?? 0, 0, 0, 0])); made.push(u); return u })
    const size = level.w * level.h
    const out: Matrix[][] = []
    for (let g0 = 0; g0 < chunks.length; g0 += CHUNKS) {
      const group = chunks.slice(g0, g0 + CHUNKS)
      // each chunk's call, job words and state in its own 1024 bytes, written before the group's first submit
      const prepared = group.map((jobs, ci) => {
        if (jobs.length > MOST) throw new Error(`${jobs.length} jobs of one alignment: over ${MOST}`)
        const own = jobs.some((j) => j.a)
        if (own && jobs.length > 4) throw new Error('over 4 jobs with maps of their own')
        const u = callUniform(level, model, jobs.length)
        made.push(u)
        const words = new Uint8Array(80 * jobs.length), st = new Float32Array(20 * jobs.length), offs: number[] = []
        let at = 0
        jobs.forEach((j, i) => {
          offs.push(at)
          words.set(jobWords(j.m, 0, invs[0]!, at, j.width, j.factor, own ? size * i : 0, own ? size * i : 0), 80 * i)
          j.m.forEach((v, k) => { const [hi, lo] = dfWords(v); st[20 * i + k] = hi; st[20 * i + 9 + k] = lo })
          at += j.cells
        })
        device.queue.writeBuffer(jobsBuf, 1024 * ci, words)
        device.queue.writeBuffer(stateBuf, 1024 * ci, st)
        const slot = { buffer: jobsBuf, offset: 1024 * ci, size: 80 * jobs.length }
        const stateSlot = { buffer: stateBuf, offset: 1024 * ci, size: 80 * jobs.length }
        return { jobs, own, u, offs, slot, stateSlot, maps: own ? arena : level }
      })
      // a unit: chunk ci's maps copied and chosen points made (it -1), or its step it
      // (and a step's sums of a quarter of job j's workgroups, 4 j + b, or of every job at once, -1; then its solve, -2):
      // every job's sums at once where a job's sums take under a tenth of ALIGN_AIM, else a quarter of a job a unit
      type Unit = readonly [number, number, number]
      const units: Unit[] = []
      if (!ests.has(level.w)) ests.set(level.w, { prep: Infinity, sums: Infinity, step: Infinity })
      const est = ests.get(level.w)!
      const apart = g.power === 'low-power' || est.sums > ALIGN_AIM / 10
      prepared.forEach((c, ci) => {
        units.push([ci, -1, 0])
        for (let it = 0; it < iters; it++) {
          if (apart) c.jobs.forEach((_, j) => { for (let b = 0; b < 4; b++) units.push([ci, it, 4 * j + b]) })
          else units.push([ci, it, -1])
          units.push([ci, it, -2])
        }
      })
      const encode = (e: GPUCommandEncoder, [ci, it, j]: Unit, begin = false, end = false) => {
        const c = prepared[ci]!
        if (it === -1) {
          c.jobs.forEach((j, i) => e.copyBufferToBuffer(j.map, 4 * (j.at ?? 0), wmaps, 4 * c.offs[i]!, 4 * j.cells))
          if (c.own) c.jobs.forEach((j, i) => { e.copyBufferToBuffer(j.a!, 0, arena.a, 4 * size * i, 4 * size); e.copyBufferToBuffer(j.b!, 0, arena.b, 4 * size * i, 4 * size) })
        }
        const pass = e.beginComputePass((begin || end) && query ? { timestampWrites: { querySet: query, ...(begin && { beginningOfPassWriteIndex: 0 }), ...(end && { endOfPassWriteIndex: 1 }) } } : undefined)
        if (it === -1) {
          run(pass, pipes.unite, [c.u, undefined, undefined, undefined, c.slot, wmaps, undefined, undefined, marks], Math.ceil(level.w / 16), Math.ceil(level.h / 16))
          run(pass, pipes.rowCounts, [c.u, undefined, undefined, undefined, undefined, undefined, undefined, undefined, marks, rows], Math.ceil(level.h * 16 / 64))
          run(pass, pipes.rowScan, [c.u, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, rows], Math.ceil(level.h / 64))
          run(pass, pipes.scan, [c.u, undefined, undefined, undefined, undefined, undefined, undefined, head, undefined, rows], 1)
          run(pass, pipes.listRows, [c.u, undefined, undefined, chosen, undefined, undefined, undefined, head, marks, rows], Math.ceil(level.h * 16 / 64))
          pass.end()
          return
        }
        if (j >= 0) run(pass, pipes.sums, [c.u, c.maps.a, c.maps.b, chosen, c.slot, wmaps, partial, head, undefined, undefined, undefined, undefined, undefined, undefined, parts[j]], 32, 1)
        else if (j === -1) run(pass, pipes.sums, [c.u, c.maps.a, c.maps.b, chosen, c.slot, wmaps, partial, head, undefined, undefined, undefined, undefined, undefined, undefined, parts[0]], 128, c.jobs.length)
        else {
          run(pass, pipes.step, [c.u, undefined, undefined, undefined, undefined, undefined, partial, undefined, undefined, undefined, c.slot, c.stateSlot, consts, nexts[it]], c.jobs.length)
          stats.steps++
        }
        pass.end()
      }
      // the units a submit: while their estimated time (each kind's last measured one) stays under ALIGN_AIM, at least
      // one; a submit of one unit, or of a unit not yet measured, waits and is timed on the GPU's clock (a slow card's
      // every submit is so measured); the others go one after the other with no wait
      const staging = device.createBuffer({ size: 1024 * group.length, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      const kind = (x: Unit) => (x[1] === -1 ? 'prep' : x[2] === -2 ? 'step' : 'sums')
      // a unit's estimate (`sums`: a job's): every job's sums at once the jobs' count times one job's, a quarter a quarter
      const share = (x: Unit) => (x[2] === -1 ? prepared[x[0]]!.jobs.length : x[2] >= 0 ? 0.25 : 1)
      const cost = (x: Unit) => est[kind(x)] * share(x)
      let u0 = 0
      while (u0 < units.length) {
        let n = 1, sum = cost(units[u0]!)
        // (the integrated GPU: a unit a submit)
        while (g.power !== 'low-power' && u0 + n < units.length && Number.isFinite(sum) && sum + cost(units[u0 + n]!) <= ALIGN_AIM) sum += cost(units[u0 + n++]!)
        const these = units.slice(u0, u0 + n)
        u0 += n
        const last = u0 >= units.length
        let e = device.createCommandEncoder()
        // (on the integrated GPU every submit is awaited and timed)
        const timed = n === 1 || g.power === 'low-power'
        these.forEach((x, i) => encode(e, x, timed && i === 0, timed && i === n - 1))
        if (timed) {
          const ms = await timedSubmit(e, these[0]![1] === -1, n === 1 ? kind(these[0]!) : undefined)
          if (n === 1) est[kind(these[0]!)] = Math.max(1e-3, ms / share(these[0]!))
          // a submit that took longer than its units' estimates: every estimate of the level raised by as much
          else if (ms > sum) for (const k of ['prep', 'sums', 'step'] as const) est[k] *= ms / sum
          if (!last) continue
          e = device.createCommandEncoder()
        } else stats.longestEstimate = Math.max(stats.longestEstimate, sum)
        if (last) e.copyBufferToBuffer(stateBuf, 0, staging, 0, 1024 * group.length)
        device.queue.submit([e.finish()])
        stats.submits++
      }
      await staging.mapAsync(GPUMapMode.READ)
      const st = new Float32Array(staging.getMappedRange().slice(0))
      staging.destroy()
      stats.reads++
      prepared.forEach((c, ci) => out.push(c.jobs.map((_, i) => Array.from({ length: 9 }, (_, k) => st[256 * ci + 20 * i + k]! + st[256 * ci + 20 * i + 9 + k]!))))
    }
    for (const b of made) b.destroy()
    stats.wall += performance.now() - t0
    return out
  }
  /** One chunk's alignment (tracks._align of `jobs` together). */
  const align = async (level: Level, jobs: AlignJob[], model: string, scale: number, iters: number) => (await alignMany(level, [jobs], model, scale, iters))[0]!
  const destroy = () => { for (const b of [chosen, partial, head, marks, rows, jobsBuf, stateBuf, wmaps, arena.a, arena.b, resolved, stampRead]) b?.destroy(); for (const u of parts) u.destroy(); query?.destroy() }
  return { align, alignMany, stats, destroy }
}
