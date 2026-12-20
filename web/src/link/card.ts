/** The chains' measurements on the card (src/wgsl/vote.wgsl): the `Ops` of src/link/chains.ts over a shot's linked
 * luma frames. Carries and keeps are queued and go with the next read-back; `ask` is one submit and one read-back: the
 * region's sum and every vote asked. Contract: out/agents/link1/browser.md. */

import type { Gpu, Pace } from '../device.ts'
import type { Matrix } from '../seeds/host.ts'
import type { Answer, Ops, Question } from './chains.ts'
import type { Dispatched } from '../stages.ts'

import { gpuWait, mapForRead } from '../completion.ts'
import { bind, pipeline, storage, uniform } from '../device.ts'
import { f32, H, positions, W } from '../host.ts'
import { STEP } from '../pace.ts'
import { IDENTITY_MATRIX } from '../seeds/host.ts'
import { tapDispatch, tapOn, tapSubmit, tapTakenDispatches } from '../stages.ts'
import { arithmetic } from '../wgsl/arithmetic.ts'
import double from '../wgsl/double.wgsl?raw'
import voteWgsl from '../wgsl/vote.wgsl?raw'
import { finer, inverse, INVALID_MATRIX } from './chains.ts'

const CELLS = 32400
const REGION_BYTES = CELLS * 4
const GROUPS = 8100
const SLOTS = 32
const COLUMNS = 960
const MATS = 1024
// Keep at most 12 KiB of reusable 64-byte parameter blocks for a shot.
const UNIFORMS = 192
/** ms of the card's time a submit of _owned aims at (link2: the AMD part's 100 ms rule, with room) */
const OWNED_AIM = 40
// One state can dismiss its competing motions early. On a slow card that first reading let 32 states
// through in one pass (105 ms). Limit both the number of states and the total projections in a group.
const OWNED_STATES = 8
const OWNED_PROJECTIONS = 24

/** Allow a group after three consecutive device readings under 1 ms. A slow group or a missing clock
 * returns the next call to single readings. Keep independent histories for votes and strict sums. */
export const quickReadings = () => {
  let quick = 0
  return {
    ready: () => quick >= 3,
    seen: (count: number, ms: number) => {
      if (ms < 0 || ms + STEP >= count) quick = 0
      else if (count === 1) quick++
    },
  }
}

/** Write nine high parts then nine rounded remainders. Reject values outside finite float32. */
export const matrixWords = (m: Matrix, out = new Float32Array(18), offset = 0) => {
  if (m.length !== 9) throw new Error('Expected a 3 by 3 matrix.')
  for (let i = 0; i < 9; i++) {
    const v = m[i]!
    const hi = f32(v)
    if (!Number.isFinite(v) || !Number.isFinite(hi)) throw INVALID_MATRIX
    out[offset + i] = hi
    out[offset + 9 + i] = f32(v - hi)
  }
  return out
}

/** What the card counted and summed for one ask's motion: _vote's seven sums and their counts of points. */
export type Parts = { sums: number[], counts: number[] }

type Sampling = { slot?: number, hold?: number, keep?: number, p2?: number, p3?: number }
type Params = Sampling & { count?: number, mats?: number, axes?: number }

/** The shader body used by the vote, track and startup pipelines after the session's arithmetic. */
export const voteBody = double + '\n' + voteWgsl

/** Projection of a stationary pixel through the normalized float32 grid, columns then rows. */
export const identityGrid = new Float32Array([...positions(W), ...positions(H)])

/** The complete vote uniform, including +0 at byte 28 and one float32 reciprocal per grid axis. */
export const voteBytes = (tau: number, { count = 0, slot = 0, hold = 0, mats = 0, axes = 0, keep = 0.9, p2 = 0, p3 = 0 }: Params) => {
  const d = new DataView(new ArrayBuffer(64))
  ;[count, slot, hold, mats].forEach((v, i) => d.setUint32(4 * i, v, true))
  ;[tau, 2 * tau, (4 + 2 * 16 / 9) * (tau * tau), 0, keep, 0, p2, p3,
    1 / (W - 1), 1 / (H - 1), 1 / (W / 8 - 1), 1 / (H / 8 - 1)].forEach((v, i) => d.setFloat32(16 + 4 * i, v, true))
  d.setUint32(36, axes, true)
  return new Uint8Array(d.buffer)
}

export type Card = Ops<number> & {
  /** The luma buffers hold one float32 per pixel. The card rounds to half when reading them. */
  fullLuma: boolean
  /** the region's cells read back */
  region: (r: number) => Promise<Float32Array>
  /** Upload a host region or take ownership of one region buffer on this device. */
  put: (cells: Float32Array | GPUBuffer) => number
  /** Move one settled region to another card on the same device. Each source ID can move only once. */
  transferTo: (r: number, card: Card) => number
  /** (link2) a region's buffer, and a new region whose buffer the caller fills (both kept until the next settle) */
  bufferOf: (r: number) => GPUBuffer
  fresh: () => number
  /** (link2) what is queued, submitted (the caller's own passes go after it) */
  flushQueued: () => Promise<void>
  /** (wire3, cut 1) what is queued, finished for another submit to carry (src/link/measure.ts `Carried`): one awaited
   * submit where flushQueued and the next would be two */
  take: () => { buffers: GPUCommandBuffer[], done: () => void }
  /** (link2) the card's matrices of one submit and its passes, for the tracks' entries over vote.wgsl */
  matrix: (m: Matrix) => number
  matsBuffer: GPUBuffer
  params: (p: Params) => GPUBuffer
  /** Prepare coordinates for the next sampling dispatch. A null base uses the vote's identity shortcut. */
  project: (ms: (Matrix | null)[], p: Sampling, a?: GPUBuffer, b?: GPUBuffer) => (GPUBuffer | undefined)[]
  passOf: () => GPUComputePassEncoder
  flush: (asked: [GPUBuffer, number, number][]) => Promise<ArrayBuffer>
  /** Independent pairs in one read, in order. Each pair has its own total and each motion its own reductions. */
  askMany: (questions: Question<number>[]) => Promise<Answer[]>
  /** How many independent one-motion questions fit the next submit, one until the device has been timed. */
  votesPerSubmit: () => number
  /** The seven sums and counts by pair, and those of the last pair (what the tests compare). */
  last: { parts: Parts[][], groups: Parts[][][] }
  /** (tests) the places of every point under m: ix, iy, inside; `cells` on the 135 x 240 grid of cells */
  places: (m: Matrix, cells: boolean) => Promise<Float32Array>
  /** (tests) two-sum, product and quotient of pairs (a, b) in double-float: (hi, lo) of each */
  arith: (pairs: Float32Array) => Promise<Float32Array>
  /** (wire2) every submit awaited: `lastGpu` its GPU time where the adapter has timestamps (else -1), `lastWall` its wall
   * time from its submit to its work done */
  stats: { asks: number, reads: number, submits: number, gpuMs: number, longestGpu: number, lastGpu: number, ownedLongest: number, lastWall: number, longestWall: number, timed: number, awaited: number, paced: number, waitMs: number, readBytes: number }
  /** (the stage tap) the dispatches queued for the next submit, by entry point; filled only with the tap on */
  dispatched: Dispatched
  destroy: () => void
}

/** Measurements over packed half or full float luma. Each decisive input is either one candidate's weights
 * or the pair's borrowed u32 grids and that candidate's point count. Keep borrowed grids alive through the
 * final settle. Keep at most `retainBytes` of settled regions on the device and read back any overflow. */
export const cardOn = async (
  g: Gpu, lum: GPUBuffer[], tau: number, decisive: (q: number, k: number) => Float32Array | { buffer: GPUBuffer, support: number },
  batch = SLOTS, pace?: Pace, fullLuma = false, retainBytes = 0,
) => {
  if (batch < 1 || batch > SLOTS) throw new Error(`_owned's batch ${batch}: 1 to ${SLOTS}`)
  if (!Number.isFinite(retainBytes) || retainBytes < 0) throw new RangeError('Invalid region budget.')
  const capacity = Math.floor(retainBytes / REGION_BYTES)
  const { device } = g
  const code = arithmetic() + '\n' + voteBody
  const constants: Record<string, number> = fullLuma ? { FULL_LUMA: 1 } : {}
  const pipes = Object.fromEntries(await Promise.all(['prepareAxes', 'vote', 'reduce', 'total', 'owned', 'carry', 'keep', 'fromCounts', 'keepCounts', 'places', 'zero', 'arith'].map(async (e) => [e, await pipeline(device, e, code, constants, e)] as const))) as Record<string, GPUComputePipeline>
  const mats = storage(device, MATS * 72)
  const axes = storage(device, SLOTS * COLUMNS * 16)
  const identity = uniform(device, identityGrid)
  const parts = storage(device, SLOTS * GROUPS * 7 * 4)
  const counts = storage(device, SLOTS * 8 * 4)
  const sums = storage(device, SLOTS * 8 * 4)
  const regions = new Map<number, GPUBuffer>()
  let next = 0
  const pool: GPUBuffer[] = []
  const fresh = (buffer?: GPUBuffer) => {
    const id = next++
    regions.set(id, buffer ?? pool.pop() ?? storage(device, REGION_BYTES))
    return id
  }
  const bufOf = (r: number) => regions.get(r)!
  // the work queued for the next submit, and what it holds alive until then
  let encoder = device.createCommandEncoder()
  let pass: GPUComputePassEncoder | undefined
  let cursor = 0
  let made: GPUBuffer[] = []
  // the GPU's clock over each submit's one pass, where the adapter has timestamps (read with the submit's read-back)
  const query = g.timestamps ? device.createQuerySet({ type: 'timestamp', count: 2 }) : undefined
  const stamps = query ? device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : undefined
  const passOf = () => (pass ??= encoder.beginComputePass(query ? { timestampWrites: { querySet: query, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined))
  const upload = new Float32Array(MATS * 18)
  const uniforms = new Map<string, GPUBuffer>()
  // writeBuffer snapshots the used prefix before either submit path can reuse it.
  const writeMatrices = () => {
    if (cursor) device.queue.writeBuffer(mats, 0, upload.buffer, 0, cursor * 72)
    cursor = 0
  }
  const matrix = (m: Matrix) => {
    if (cursor >= MATS) throw new Error('the chains asked more matrices of one submit than the card holds')
    matrixWords(m, upload, cursor * 18)
    return cursor++
  }
  const params = ({ count = 0, slot = 0, hold = 0, mats = 0, axes = 0, keep = 0.9, p2 = 0, p3 = 0 }: Params) => {
    const key = [count, slot, hold, mats, axes, keep, p2, p3].join('/')
    const saved = uniforms.get(key)
    if (saved) return saved
    const u = uniform(device, voteBytes(tau, { count, slot, hold, mats, axes, keep, p2, p3 }))
    if (uniforms.size < UNIFORMS) uniforms.set(key, u)
    else made.push(u)
    return u
  }
  const dispatched: Dispatched = new Map()
  const run = (entry: string, resources: (GPUBuffer | undefined)[], x: number, y = 1, z = 1) => {
    if (tapOn()) tapDispatch(dispatched, entry, x * y * z)
    const p = passOf()
    p.setPipeline(pipes[entry]!)
    p.setBindGroup(0, bind(device, pipes[entry]!, resources))
    p.dispatchWorkgroups(x, y, z)
  }
  const stats = { asks: 0, reads: 0, submits: 0, gpuMs: 0, longestGpu: 0, lastGpu: 0, ownedLongest: 0, lastWall: 0, longestWall: 0, timed: 0, awaited: 0, paced: 0, waitMs: 0, readBytes: 0 }
  /** submit what is queued with copies of `reads` and wait for them (wire2: a submit with nothing to read too: its work
   * done, on the GPU's clock where the adapter has timestamps, else by the wall) */
  const flush = async (asked: [GPUBuffer, number, number][]) => {
    if (pace) {
      stats.paced++
      const w = pace()
      if (w) await w
    }
    const timed = pass !== undefined && query !== undefined
    pass?.end()
    pass = undefined
    if (timed) encoder.resolveQuerySet(query!, 0, 2, stamps!, 0)
    const reads: [GPUBuffer, number, number][] = timed ? [...asked, [stamps!, 0, 16]] : asked
    const total = reads.reduce((s, [, , n]) => s + n, 0)
    const staging = total ? device.createBuffer({ size: total, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : undefined
    let at = 0
    for (const [b, offset, n] of reads) {
      encoder.copyBufferToBuffer(b, offset, staging!, at, n)
      at += n
    }
    const w0 = performance.now()
    writeMatrices()
    device.queue.submit([encoder.finish()])
    stats.submits++
    encoder = device.createCommandEncoder()
    const held = made
    made = []
    let data = new ArrayBuffer(0)
    let duration = -1
    let ready: number | undefined
    try {
      if (staging) {
        const mapped = await mapForRead(device, staging, pace)
        ready = mapped.ready
        const read = mapped.data
        if (timed) {
          // A caller can request an odd number of four-byte words before the timestamps.
          const time = new DataView(read, total - 16)
          const start = time.getBigUint64(0, true), end = time.getBigUint64(8, true)
          if (end >= start) duration = Number(end - start) / 1e6
        }
        data = read.slice(0, timed ? total - 16 : total)
        staging.unmap()
        if (asked.length) stats.reads++
      } else await gpuWait(device, device.queue.onSubmittedWorkDone())
    } finally {
      staging?.destroy()
      for (const b of held) b.destroy()
    }
    stats.awaited++
    stats.lastWall = (ready ?? performance.now()) - w0
    stats.longestWall = Math.max(stats.longestWall, stats.lastWall)
    stats.waitMs += stats.lastWall
    stats.readBytes += total
    stats.lastGpu = duration
    if (duration >= 0) {
      stats.timed++
      stats.gpuMs += duration
      stats.longestGpu = Math.max(stats.longestGpu, duration)
    }
    if (tapOn()) {
      const { kind, size } = tapTakenDispatches(dispatched)
      tapSubmit({ where: 'card', kind, size: { ...size, readBytes: total }, ms: duration >= 0 ? duration : stats.lastWall, clock: duration >= 0 ? 'gpu' : 'wall' })
    }
    return data
  }
  const expanded = new Map<string, number>()
  const pinned = new Set<number>()
  const host = new Map<number, Float32Array>()
  const decisiveSums = new Map<string, number>()
  const last: Card['last'] = { parts: [], groups: [] }

  const put = (cells: Float32Array | GPUBuffer) => {
    if (cells instanceof GPUBuffer) {
      if (cells.size !== REGION_BYTES) throw new RangeError('Expected one region buffer.')
      return fresh(cells)
    }
    const id = fresh()
    device.queue.writeBuffer(bufOf(id), 0, cells.buffer, cells.byteOffset, cells.byteLength)
    return id
  }

  let temporary = false
  const candidate = (q: number, k: number) => {
    const key = `${q} ${k}`
    const cached = expanded.get(key)
    if (cached !== undefined) return cached
    const source = decisive(q, k)
    if ('support' in source) return source
    const id = put(source)
    if (!temporary) expanded.set(key, id)
    return id
  }
  const votes = quickReadings()
  const discard = () => {
    cursor = 0
    expanded.clear()
    ops.take().done()
  }
  const ops: Card = {
    fullLuma,
    decisive: (q, k) => {
      const source = candidate(q, k)
      if (typeof source === 'number') return source
      const id = fresh()
      run('fromCounts', [params({ slot: k }), source.buffer, undefined, undefined, undefined, undefined, undefined, undefined, bufOf(id)], Math.ceil(CELLS / 256))
      if (!temporary) expanded.set(`${q} ${k}`, id)
      return id
    },
    decisiveSum: (q, k) => {
      const key = `${q} ${k}`
      if (!decisiveSums.has(key)) {
        const source = decisive(q, k)
        // Both counts come from the same one-hot bits. Every multiple of 1/16 through 32400 is exact.
        if ('support' in source) return source.support / 16
        let s = 0
        for (const v of source) s += v
        decisiveSums.set(key, s)
      }
      return decisiveSums.get(key)!
    },
    carry: (region, m, enter = 0) => {
      const out = fresh()
      const at = matrix(finer(inverse(m), 0.5 / 4))
      run('carry', [params({ mats: at, p2: enter }), undefined, undefined, mats, bufOf(region), undefined, undefined, undefined, bufOf(out)], 15, 9)
      return out
    },
    keep: (region, q, k) => {
      const out = fresh()
      const source = candidate(q, k)
      if (typeof source === 'number') run('keep', [params({}), undefined, undefined, undefined, bufOf(region), undefined, undefined, undefined, bufOf(out), bufOf(source)], Math.ceil(CELLS / 256))
      else run('keepCounts', [params({ slot: k }), source.buffer, undefined, undefined, bufOf(region), undefined, undefined, undefined, bufOf(out)], Math.ceil(CELLS / 256))
      return out
    },
    ask: async (q, region, asks) => (await ops.askMany([{ q, region, asks }]))[0]!,
    votesPerSubmit: () => votes.ready() ? Math.max(1, Math.floor(Math.min(SLOTS, MATS - cursor) / 2)) : 1,
    ahead: {
      // A motion needs at most two matrices with its base, and each of three predictions up to two carries.
      room: () => votes.ready() ? Math.max(0, Math.min(SLOTS, Math.floor((MATS - cursor - 6) / 2))) : 0,
      ask: async (now, predict) => {
        const mark = next
        try {
          temporary = true
          const extra = predict()
          temporary = false
          return await ops.askMany([now, ...extra])
        } finally {
          temporary = false
          if (pass) discard()
          // No predicted buffer escapes. The follow repeats only the chosen transition on its live region.
          for (let id = mark; id < next; id++) {
            pool.push(bufOf(id))
            regions.delete(id)
          }
        }
      },
    },
    askMany: async (questions) => {
      const totals = questions.length
      if (!totals) return []
      let motions = 0, matrices = cursor
      for (const { asks } of questions) for (const a of asks) {
        motions += a.ms.length
        matrices += 1 + a.ms.length
      }
      if (totals + motions > SLOTS) throw new Error(`the chains asked for ${totals + motions} slots: over ${SLOTS}`)
      if (matrices > MATS) throw new Error(`the chains asked for ${matrices} matrices: over ${MATS}`)
      stats.asks += totals
      run('zero', [params({ slot: 0, count: SLOTS }), undefined, undefined, undefined, undefined, undefined, counts], 1)
      let slot = totals
      const slots = questions.map(({ q, region, asks }, i) => {
        run('total', [params({ slot: i }), undefined, undefined, undefined, bufOf(region), undefined, undefined, sums], 1)
        return asks.map((a) => {
          const first = slot
          if (a.ms.length) {
            const inputs = ops.project([a.base, ...a.ms], { slot, hold: Number(a.base === null) }, lum[q], lum[q + 1])
            inputs[4] = bufOf(a.seen)
            inputs[5] = parts
            inputs[6] = counts
            inputs[19] = identity
            run('vote', inputs, 60, 135, a.ms.length)
          } else matrix(a.base ?? IDENTITY_MATRIX)
          slot += a.ms.length
          return first
        })
      })
      if (motions) run('reduce', [params({ slot: totals }), undefined, undefined, undefined, undefined, parts, undefined, sums], motions, 7)
      const data = await flush([[sums, 0, slot * 32], [counts, 0, slot * 32]])
      votes.seen(totals, motions ? stats.lastGpu : -1)
      const s = new Float32Array(data, 0, slot * 8), c = new Uint32Array(data, slot * 32, slot * 8)
      last.groups = questions.map(({ asks }, k) => asks.map((a, i) => a.ms.map((_, j) => {
        const o = (slots[k]![i]! + j) * 8
        return { sums: Array.from(s.subarray(o, o + 7)), counts: Array.from(c.subarray(o, o + 7)) }
      })))
      last.parts = last.groups.at(-1)!
      return last.groups.map((group, i) => ({
        sum: s[8 * i + 7]!,
        answers: group.map((list) => list.map(({ sums: [told, base, own, near, either, shows, area] }) =>
          [base! / Math.max(told!, 1e-9), own! / Math.max(told!, 1e-9), either ? near! / either : 1.0, shows! / Math.max(area!, 1e-9)])),
      }))
    },
    owned: async (asks) => {
      // link2: the states of a submit follow the card: the first submit one state, then as many as its measured time a
      // reading (the GPU's clock where the adapter has one, else the wall) lets under AIM ms, at most `batch` (on the AMD
      // part a batch of 32 states took 439 ms of its clock on shot 1877-22872, 16 took 226: over the 100 ms rule)
      const out: [number, number][] = []
      const readings = (a: { others: Matrix[] }) => 2 + a.others.length
      let perReading = Infinity, slow = false
      for (let first = 0; first < asks.length;) {
        let n = 1, sum = readings(asks[first]!)
        while (first + n < asks.length && n < batch) {
          const more = sum + readings(asks[first + n]!)
          if (slow && (n >= OWNED_STATES || more > OWNED_PROJECTIONS)) break
          if (cursor + more > MATS || more * perReading > OWNED_AIM) break
          sum = more
          n++
        }
        const these = asks.slice(first, first + n)
        run('zero', [params({ slot: 0, count: SLOTS }), undefined, undefined, undefined, undefined, undefined, counts], 1)
        these.forEach((a, i) => {
          const inputs = ops.project([a.own, IDENTITY_MATRIX, ...a.others], { slot: i, hold: Number(a.hold) }, lum[a.q], lum[a.q + 1])
          inputs[6] = counts
          run('owned', inputs, 60, 135)
        })
        const t0 = performance.now()
        stats.lastGpu = -1
        const c = new Uint32Array(await flush([[counts, 0, these.length * 32]]))
        const ms = stats.lastGpu >= 0 ? stats.lastGpu : performance.now() - t0
        slow ||= stats.lastGpu < 0 || ms + STEP >= n
        perReading = Math.max(first ? perReading : 0, (ms + STEP) / sum)
        stats.ownedLongest = Math.max(stats.ownedLongest, ms)
        these.forEach((_, i) => out.push([c[8 * i]!, c[8 * i + 1]!]))
        first += n
      }
      return out
    },
    settle: async (kept) => {
      const ids = [...new Set(kept)].filter((id) => regions.has(id) && !host.has(id) && !pinned.has(id))
      const room = capacity - pinned.size
      const overflow = ids.slice(room)
      if (overflow.length) {
        const data = await flush(overflow.map((id): [GPUBuffer, number, number] => [bufOf(id), 0, REGION_BYTES]))
        overflow.forEach((id, i) => host.set(id, new Float32Array(data, i * REGION_BYTES, CELLS)))
      } else if (pass && ids.length) await flush([])
      else if (pass) discard()
      for (const id of ids.slice(0, room)) pinned.add(id)
      expanded.clear()
      for (const [id, b] of regions) {
        if (!pinned.has(id)) {
          pool.push(b)
          regions.delete(id)
        }
      }
    },
    region: async (r) => host.get(r) ?? new Float32Array(await flush([[bufOf(r), 0, REGION_BYTES]])),
    transferTo: (r, card) => {
      const source = pinned.has(r) ? bufOf(r) : host.get(r)
      if (!source) throw new Error('Expected a settled region.')
      const id = card.put(source)
      if (pinned.delete(r)) regions.delete(r)
      else host.delete(r)
      return id
    },
    put,
    bufferOf: bufOf,
    fresh,
    flushQueued: async () => { await flush([]) },
    take: () => {
      // (the stage tap) what is queued rides in another queue's submit, which the tap does not log
      if (tapOn()) dispatched.clear()
      const had = pass !== undefined
      pass?.end()
      pass = undefined
      const buffer = encoder.finish()
      encoder = device.createCommandEncoder()
      writeMatrices()
      const held = made
      made = []
      return { buffers: had ? [buffer] : [], done: () => { for (const b of held) b.destroy() } }
    },
    matrix,
    matsBuffer: mats,
    params,
    project: (ms, p, a, b) => {
      const at = cursor
      let mask = 0
      ms.forEach((m, i) => {
        ops.matrix(m ?? IDENTITY_MATRIX)
        if (m && i < SLOTS && m[1] === 0 && m[3] === 0 && m[6] === 0 && m[7] === 0 && m[8] === 1) mask |= 1 << i
      })
      const u = params({ ...p, mats: at, count: ms.length, axes: mask })
      const inputs: (GPUBuffer | undefined)[] = [u, undefined, undefined, mats]
      inputs[18] = axes
      if (mask) run('prepareAxes', inputs, COLUMNS / 64, 32 - Math.clz32(mask))
      inputs[1] = a
      inputs[2] = b
      return inputs
    },
    passOf,
    flush,
    last,
    places: async (m, cells) => {
      const n = cells ? CELLS : 518400
      const out = storage(device, n * 12)
      made.push(out)
      const at = matrix(m)
      run('places', [params({ mats: at, hold: cells ? 1 : 0 }), undefined, undefined, mats, undefined, undefined, undefined, undefined, out], Math.ceil(n / 256))
      return new Float32Array(await flush([[out, 0, n * 12]]))
    },
    arith: async (pairs: Float32Array) => {
      const n = pairs.length / 3
      const input = storage(device, pairs), out = storage(device, n * 32)
      made.push(input, out)
      run('arith', [params({ count: n }), undefined, undefined, undefined, input, undefined, undefined, undefined, out], Math.ceil(n / 64))
      return new Float32Array(await flush([[out, 0, n * 32]]))
    },
    stats,
    dispatched,
    destroy: () => {
      for (const b of [mats, axes, identity, parts, counts, sums, ...regions.values(), ...pool, ...uniforms.values(), ...made, ...(stamps ? [stamps] : [])]) b.destroy()
      pinned.clear()
      host.clear()
      query?.destroy()
    },
  }
  return ops
}
