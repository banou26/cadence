/** The chains' measurements on the card (src/wgsl/vote.wgsl): the `Ops` of src/link/chains.ts over a shot's linked
 * luma frames. Carries and keeps are queued and go with the next read-back; `ask` is one submit and one read-back: the
 * region's sum and every vote asked. Contract: out/agents/link1/browser.md. */

import type { Gpu, Pace } from '../device.ts'
import type { Matrix } from '../seeds/host.ts'
import type { Answer, Ops, Question } from './chains.ts'
import type { Dispatched } from '../stages.ts'

import { onSubmittedWorkDone } from '@banou/ponyfill/webgpu'
import { mapForRead, nextTask } from '../completion.ts'
import { bind, eachOf, pipeline, storage, uniform } from '../device.ts'
import { f32 } from '../host.ts'
import { STEP } from '../pace.ts'
import { IDENTITY_MATRIX } from '../seeds/host.ts'
import { tapDispatch, tapOn, tapSubmit, tapTakenDispatches } from '../stages.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import voteWgsl from '../wgsl/vote.wgsl?raw'
import { finer, inverse, INVALID_MATRIX } from './chains.ts'
import { flightOf } from './measure.ts'

const CELLS = 32400
const REGION_BYTES = CELLS * 4
const GROUPS = 8100
const SLOTS = 32
/** Follows that run at once on a card that groups questions (src/link/chains.ts `chains`). */
const FOLLOWS = 4
const COLUMNS = 960
const MATS = 1024
// Keep at most 9 KiB of reusable 48-byte parameter blocks for a shot.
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

// The eighth word of each slot belongs to the total, outside the seven partials.
const seven = (v: Float32Array | Uint32Array, i: number) =>
  [v[i]!, v[i + 1]!, v[i + 2]!, v[i + 3]!, v[i + 4]!, v[i + 5]!, v[i + 6]!]

type Sampling = { slot?: number, hold?: number, keep?: number, p2?: number, p3?: number }
type Params = Sampling & { count?: number, mats?: number, axes?: number }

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
  /** Start a timed final pass. Flush it with flush or flushQueued. lastGpu covers both passes and
   * their gap. lastTail is the final pass only, or -1 without valid separate timestamps. */
  timeTail: () => void
  /** Submit and read the requested ranges. An optional staging buffer belongs to the caller until the read completes. */
  flush: (asked: [GPUBuffer, number, number][], spare?: GPUBuffer) => Promise<ArrayBuffer>
  /** Independent pairs in one read, in order. Each pair has its own total and each motion its own reductions. */
  askMany: (questions: Question<number>[]) => Promise<Answer[]>
  /** Queue such questions for a `flush` of the caller's: what to read of them there, and what that says from byte `at` on.
   * Their matrices take the next places, each ask's base (the identity for none) and then its motions.
   * A vote without a region total returns zero for its unused sum. */
  queue: (questions: Question<number>[], totals?: boolean) => { reads: [GPUBuffer, number, number][], answers: (read: ArrayBuffer, at?: number) => Answer[] }
  /** How many independent one-motion questions fit the next submit, one until the device has been timed. */
  votesPerSubmit: () => number
  /** The seven sums and counts by pair for diagnostics. Empty when keepParts is false. */
  last: { parts: Parts[][], groups: Parts[][][] }
  /** (wire2) every submit awaited: `lastGpu` its GPU time where the adapter has timestamps (else -1), `lastWall` its wall
   * time from its submit to its work done */
  stats: { asks: number, reads: number, submits: number, gpuMs: number, longestGpu: number, lastGpu: number, lastTail: number, ownedLongest: number, lastWall: number, longestWall: number, timed: number, awaited: number, paced: number, waitMs: number, readBytes: number }
  /** (the stage tap) the dispatches queued for the next submit, by entry point; filled only with the tap on */
  dispatched: Dispatched
  destroy: () => void
}

const ENTRIES = ['prepareAxes', 'vote', 'votePair', 'reduce', 'total', 'owned', 'carry', 'keep', 'fromCounts', 'keepCounts', 'zero'] as const

/** What `cardOn` runs. A caller can ask for it ahead of the first shot that needs it. */
export const cardPipes = (device: GPUDevice, fullLuma: boolean, countPoints = true) => {
  const code = arithmetic + '\n' + voteWgsl
  const format: Record<string, number> = fullLuma ? { FULL_LUMA: 1 } : {}
  const vote = countPoints ? format : { ...format, COUNT_POINTS: 0 }
  return eachOf(ENTRIES, (e) => pipeline(device, e, code, e === 'vote' || e === 'votePair' ? vote : format, e))
}

/** Measurements over packed half or full float luma. Each decisive input is either one candidate's weights
 * or the pair's borrowed u32 grids and that candidate's point count. Keep borrowed grids alive until the
 * work that reads them has left: a settle does not wait for it. Keep at most `retainBytes` of settled regions
 * on the device and read back any overflow. With keepParts disabled, last stays empty. */
export const cardOn = async (
  g: Gpu, lum: GPUBuffer[], tau: number, decisive: (q: number, k: number) => Float32Array | { buffer: GPUBuffer, support: number },
  batch = SLOTS, pace?: Pace, fullLuma = false, retainBytes = 0, keepParts = true,
) => {
  if (batch < 1 || batch > SLOTS) throw new Error(`_owned's batch ${batch}: 1 to ${SLOTS}`)
  if (!Number.isFinite(retainBytes) || retainBytes < 0) throw new RangeError('Invalid region budget.')
  const capacity = Math.floor(retainBytes / REGION_BYTES)
  const { device } = g
  const countPoints = keepParts || tapOn()
  const pipes = await cardPipes(device, fullLuma, countPoints)
  // Carries grow downwards so the first vote keeps its slot across
  // different prediction paths. Only the contiguous used range is sent.
  const pivot = countPoints ? 0 : FOLLOWS * SLOTS
  const mats = storage(device, (MATS + pivot) * 72)
  const axes = storage(device, SLOTS * COLUMNS * 16)
  const parts = storage(device, SLOTS * GROUPS * 7 * 4)
  const counts = storage(device, SLOTS * 8 * 4)
  const sums = storage(device, SLOTS * 8 * 4)
  const regions = new Map<number, GPUBuffer>()
  let next = 0
  /** The buffers of regions that are over. Work not submitted yet may still read those of `used`: more work may write
   * them behind it, but a write from the host would overtake it. */
  const pool: GPUBuffer[] = [], used: GPUBuffer[] = []
  const bufOf = (r: number) => regions.get(r)!
  const release = (r: number) => {
    (pass ? used : pool).push(bufOf(r))
    regions.delete(r)
  }
  // the work queued for the next submit, and what it holds alive until then
  let encoder = device.createCommandEncoder()
  let pass: GPUComputePassEncoder | undefined
  let origin = pivot, cursor = 0
  let made: GPUBuffer[] = []
  // One timed pass normally. A search can time its fixed preparation and first band separately.
  let split = false
  const query = g.timestamps ? device.createQuerySet({ type: 'timestamp', count: 4 }) : undefined
  const stamps = query ? device.createBuffer({ size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) : undefined
  const passOf = () => (pass ??= encoder.beginComputePass(query ? { timestampWrites: { querySet: query, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : undefined))
  const upload = new Float32Array((MATS + pivot) * 18)
  const uniforms = new Map<string | number, GPUBuffer>()
  // writeBuffer snapshots the range before either submission path can reuse it.
  const writeMatrices = () => {
    if (cursor) device.queue.writeBuffer(mats, origin * 72, upload.buffer, origin * 72, cursor * 72)
    origin = pivot
    cursor = 0
  }
  const matrix = (m: Matrix, carry = false) => {
    if (cursor >= MATS) throw new Error('the chains asked more matrices of one submit than the card holds')
    const at = carry && origin > 0 ? origin - 1 : origin + cursor
    matrixWords(m, upload, at * 18)
    if (at < origin) origin = at
    cursor++
    return at
  }
  const block = new Uint8Array(48)
  const data = new DataView(block.buffer)
  data.setFloat32(16, tau, true)
  data.setFloat32(20, 2 * tau, true)
  data.setFloat32(24, (4 + 2 * 16 / 9) * (tau * tau), true)
  data.setFloat32(28, 0, true)
  const params = ({ count = 0, slot = 0, hold = 0, mats = 0, axes = 0, keep = 0.9, p2 = 0, p3 = 0 }: Params) => {
    // Common votes fit in 39 bits. Other parameter sets keep the full tuple.
    const key = keep === 0.9 && p2 === 0 && p3 === 0 && (hold & 1) === hold &&
      (count & 63) === count && (slot & 63) === slot && (mats & 1023) === mats && (axes & 65535) === axes
      ? (((mats * 64 + slot) * 64 + count) * 2 + hold) * 65536 + axes
      : [count, slot, hold, mats, axes, keep, p2, p3].join('/')
    const saved = uniforms.get(key)
    if (saved) return saved
    data.setUint32(0, count, true)
    data.setUint32(4, slot, true)
    data.setUint32(8, hold, true)
    data.setUint32(12, mats, true)
    data.setFloat32(32, keep, true)
    data.setUint32(36, axes, true)
    data.setFloat32(40, p2, true)
    data.setFloat32(44, p3, true)
    const u = uniform(device, block)
    if (uniforms.size < UNIFORMS) uniforms.set(key, u)
    else made.push(u)
    return u
  }
  // These three passes have no picture or region input. Their only changing binding
  // is the immutable settings buffer. An overflow buffer leaves with its submission.
  const fixed = {
    zero: new WeakMap<GPUBuffer, GPUBindGroup>(),
    reduce: new WeakMap<GPUBuffer, GPUBindGroup>(),
    prepareAxes: new WeakMap<GPUBuffer, GPUBindGroup>(),
  }
  const dispatched: Dispatched = new Map()
  const run = (entry: typeof ENTRIES[number], resources: (GPUBuffer | undefined)[], x: number, y = 1, z = 1) => {
    if (tapOn()) tapDispatch(dispatched, entry, x * y * z)
    const p = passOf()
    p.setPipeline(pipes[entry])
    const cache = entry === 'zero' || entry === 'reduce' || entry === 'prepareAxes' ? fixed[entry] : undefined
    const settings = resources[0]!
    let group = cache?.get(settings)
    if (!group) {
      group = bind(device, pipes[entry], resources)
      cache?.set(settings, group)
    }
    p.setBindGroup(0, group)
    p.dispatchWorkgroups(x, y, z)
  }
  const stats = { asks: 0, reads: 0, submits: 0, gpuMs: 0, longestGpu: 0, lastGpu: 0, lastTail: -1, ownedLongest: 0, lastWall: 0, longestWall: 0, timed: 0, awaited: 0, paced: 0, waitMs: 0, readBytes: 0 }
  const paced = async () => {
    if (!pace) return
    stats.paced++
    // The shot can be given up while a submit waits for a drawing: ask again after it.
    for (let w = pace(); w; w = pace()) await w
  }
  /** Submit what is queued, with copies of `reads` to `staging` from `at` and the times of its pass behind them. Gives back
   * the uniforms to destroy once the work is done, and what the stage tap says of it. */
  const send = (reads: [GPUBuffer, number, number][] = [], staging?: GPUBuffer, at = 0) => {
    if (pass && query && staging) {
      pass.end()
      encoder.resolveQuerySet(query, 0, split ? 4 : 2, stamps!, 0)
      reads = [...reads, [stamps!, 0, split ? 32 : 16]]
    } else pass?.end()
    split = false
    pass = undefined
    for (const [b, offset, n] of reads) {
      encoder.copyBufferToBuffer(b, offset, staging!, at, n)
      at += n
    }
    writeMatrices()
    device.queue.submit([encoder.finish()])
    stats.submits++
    pool.push(...used.splice(0))
    encoder = device.createCommandEncoder()
    return { held: made.splice(0), tapped: tapOn() ? tapTakenDispatches(dispatched) : undefined }
  }
  /** Milliseconds between two timestamps, or -1 for a reversed pair. Read even at a four-byte offset. */
  const timeAt = (data: ArrayBuffer, at: number, endAt = 8) => {
    const time = new DataView(data, at)
    const start = time.getBigUint64(0, true), end = time.getBigUint64(endAt, true)
    return end >= start ? Number(end - start) / 1e6 : -1
  }
  /** One wait, from the first of its submits on, and what each of them took of the card (-1: not known). */
  const waited = (from: number, to: number, submits: { ms: number, readBytes: number, tapped: ReturnType<typeof send>['tapped'] }[]) => {
    stats.awaited++
    stats.lastTail = -1
    stats.lastWall = to - from
    stats.longestWall = Math.max(stats.longestWall, stats.lastWall)
    stats.waitMs += stats.lastWall
    for (const { ms, readBytes, tapped } of submits) {
      stats.readBytes += readBytes
      stats.lastGpu = ms
      if (ms >= 0) {
        stats.timed++
        stats.gpuMs += ms
        stats.longestGpu = Math.max(stats.longestGpu, ms)
      }
      if (tapOn()) {
        if (tapped) tapSubmit({ where: 'card', kind: tapped.kind, size: { ...tapped.size, readBytes }, ms: ms >= 0 ? ms : stats.lastWall, clock: ms >= 0 ? 'gpu' : 'wall' })
      }
    }
  }
  /** submit what is queued with copies of `reads` and wait for them (wire2: a submit with nothing to read too: its work
   * done, on the GPU's clock where the adapter has timestamps, else by the wall) */
  const flush = async (reads: [GPUBuffer, number, number][], spare?: GPUBuffer) => {
    await paced()
    const stampsSize = pass && query ? (split ? 32 : 16) : 0
    const bytes = reads.reduce((s, [, , n]) => s + n, 0), total = bytes + stampsSize
    if (spare && spare.size < total) throw new RangeError('Read buffer too small.')
    const staging = total ? spare ?? device.createBuffer({ size: total, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) : undefined
    const w0 = performance.now()
    const { held, tapped } = send(reads, staging)
    try {
      if (!staging) {
        await onSubmittedWorkDone(device.queue)
        waited(w0, performance.now(), [{ ms: -1, readBytes: 0, tapped }])
        return new ArrayBuffer(0)
      }
      const { data, ready } = await mapForRead(device, staging, pace, total)
      const ms = stampsSize ? timeAt(data, bytes, stampsSize - 8) : -1, read = data.slice(0, bytes)
      const tail = stampsSize === 32 && timeAt(data, bytes) >= 0 && timeAt(data, bytes + 8) >= 0 ? timeAt(data, bytes + 16) : -1
      staging.unmap()
      if (reads.length) stats.reads++
      waited(w0, ready, [{ ms, readBytes: total, tapped }])
      stats.lastTail = tail
      return read
    } finally {
      if (!spare) staging?.destroy()
      for (const b of held) b.destroy()
    }
  }
  const pinned = new Set<number>()
  const host = new Map<number, Float32Array>()
  const decisiveSums = new Map<string, number>()
  const last: Card['last'] = { parts: [], groups: [] }

  const votes = quickReadings(), flight = flightOf(Infinity)
  const slotsOf = (questions: Question<number>[]) => questions.reduce((n, { asks }) => asks.reduce((m, a) => m + a.ms.length, n + 1), 0)
  // The same step can be judged against both identity and prediction.
  // Only share an actual matrix object, including a placeholder the GPU will fill.
  const predictionOf = (questions: Question<number>[]) => {
    const [a, b] = questions
    if (questions.length !== 2 || !a || !b || a.q !== b.q || a.asks.length !== 1 || b.asks.length !== 1) return
    const first = a.asks[0]!, second = b.asks[0]!
    if (first.seen === second.seen && first.base === null && first.ms.length === 1 &&
      second.ms.length === 1 && first.ms[0] === second.ms[0]) return second.base
  }
  const project = (ms: (Matrix | null)[], p: Sampling, a?: GPUBuffer, b?: GPUBuffer, omit = false) => {
    // A live vote with the implicit identity never reads matrix zero.
    // Keep its logical offset so the moving matrices still start at one.
    const at = origin + cursor - Number(omit)
    let mask = 0
    ms.forEach((m, i) => {
      if (!omit || i) ops.matrix(m ?? IDENTITY_MATRIX)
      if (m && i < SLOTS && m[1] === 0 && m[3] === 0 && m[6] === 0 && m[7] === 0 && m[8] === 1) mask |= 1 << i
    })
    const u = params({ ...p, mats: at, count: ms.length, axes: mask })
    const inputs: (GPUBuffer | undefined)[] = [u, undefined, undefined, mats]
    inputs[18] = axes
    if (mask) run('prepareAxes', inputs, COLUMNS / 64, 32 - Math.clz32(mask))
    inputs[1] = a
    inputs[2] = b
    return inputs
  }
  // The total writes word seven. The seven vote sums occupy words zero
  // through six. Keep the original slot budget when scheduling work.
  const liveSlots = (questions: number, size: number) => Math.max(questions, size - questions)
  const queue = (questions: Question<number>[], totals = true, share = false) => {
    const start = totals && !share ? questions.length : 0
    const size = slotsOf(questions)
    const slots = share ? liveSlots(questions.length, size) : size - questions.length + start
    const paired = !totals && predictionOf(questions)
    stats.asks += questions.length
    if (countPoints) run('zero', [params({ slot: 0, count: SLOTS }), undefined, undefined, undefined, undefined, undefined, counts], 1)
    let slot = start
    questions.forEach(({ q, region, asks }, i) => {
      if (totals) run('total', [params({ slot: i }), undefined, undefined, undefined, bufOf(region), undefined, undefined, sums], 1)
      asks.forEach((a) => {
        if (a.ms.length) {
          // Keep both matrix pairs in order for the earlier pass that fills them.
          if (paired && i === 1) { slot++; return }
          const ms = paired ? [null, a.ms[0]!, paired, a.ms[0]!] : [a.base, ...a.ms]
          const inputs = project(ms, { slot, hold: Number(a.base === null) }, lum[q], lum[q + 1], share && a.base === null)
          inputs[4] = bufOf(a.seen)
          inputs[5] = parts
          inputs[6] = counts
          run(paired ? 'votePair' : 'vote', inputs, 60, 135, a.ms.length)
        } else matrix(a.base ?? IDENTITY_MATRIX)
        slot += a.ms.length
      })
    })
    if (slot > start) run('reduce', [params({ slot: start }), undefined, undefined, undefined, undefined, parts, undefined, sums], slot - start, 7)
    const reads: [GPUBuffer, number, number][] = [[sums, 0, slots * 32]]
    if (keepParts) reads.push([counts, 0, slots * 32])
    return {
      reads,
      answers: (read: ArrayBuffer, at = 0): Answer[] => {
        const s = new Float32Array(read, at, slots * 8)
        let p = start * 8
        if (keepParts) {
          const c = new Uint32Array(read, at + slots * 32, slots * 8)
          last.groups = questions.map(({ asks }) => asks.map(({ ms }) => {
            const first = p
            p += ms.length * 8
            return ms.map((_, j) => {
              const o = first + j * 8
              return { sums: seven(s, o), counts: seven(c, o) }
            })
          }))
          last.parts = last.groups.at(-1)!
          p = start * 8
        }
        return questions.map(({ asks }, i) => ({
          sum: totals ? s[8 * i + 7]! : 0,
          answers: asks.map(({ ms }) => {
            const first = p
            p += ms.length * 8
            return ms.map((_, j) => {
              const o = first + j * 8
              const told = Math.max(s[o]!, 1e-9), either = s[o + 4]!
              return [s[o + 1]! / told, s[o + 2]! / told, either ? s[o + 3]! / either : 1.0, s[o + 5]! / Math.max(s[o + 6]!, 1e-9)]
            })
          }),
        }))
      },
    }
  }
  // One idle read buffer per live card. An overlapping call borrows
  // a different buffer until both mappings have been released.
  const voteBytes = FOLLOWS * (SLOTS * 32 + (query ? 16 : 0))
  let spareVote: GPUBuffer | undefined, closed = false
  const ended = new Error('This follow is over.')
  /** The answers to each group of questions. A group is one submit, and one wait serves them all. `sent` runs once they have
   * left. Nothing leaves once they are not `wanted` any more: the shot may be over then, and its buffers gone. */
  const askGroups = async (groups: Question<number>[][], wanted = () => true, sent?: () => void): Promise<Answer[][]> => {
    let matrices = cursor
    const sizes = groups.map((questions) => { const n = slotsOf(questions); return { n, sum: n } })
    let total = 0
    const starts: number[] = []
    const bytes = groups.map((questions, i) => {
      const slots = sizes[i]!.sum
      matrices += questions.reduce((n, { asks }) => asks.reduce((m, a) => m + 1 + a.ms.length, n), 0)
      if (slots > SLOTS) throw new Error(`the chains asked for ${slots} slots: over ${SLOTS}`)
      if (matrices > MATS) throw new Error(`the chains asked for ${matrices} matrices: over ${MATS}`)
      starts.push(total)
      const records = countPoints ? slots : liveSlots(questions.length, slots)
      const n = records * (keepParts ? 64 : 32) + (query ? 16 : 0)
      total += n
      return n
    })
    const reuse = !keepParts && total <= voteBytes
    const staging = (reuse ? spareVote : undefined) ?? device.createBuffer({ size: reuse ? voteBytes : total, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    if (reuse) spareVote = undefined
    const work: ReturnType<typeof send>[] = [], asked: ReturnType<typeof queue>[] = []
    try {
      let w0 = 0
      for (const [i, questions] of groups.entries()) {
        await paced()
        if (!wanted()) throw ended
        asked.push(queue(questions, true, !countPoints))
        if (!i) w0 = performance.now()
        work.push(send(asked[i]!.reads, staging, starts[i]))
      }
      sent?.()
      const { data: read, ready } = await mapForRead(device, staging, pace, total)
      stats.reads++
      const ms = groups.map((_, i) => query ? timeAt(read, starts[i]! + bytes[i]! - 16) : -1)
      waited(w0, ready, groups.map((_, i) => ({ ms: ms[i]!, readBytes: bytes[i]!, tapped: work[i]!.tapped })))
      flight.landed(sizes, ms.map((x) => x >= 0 ? x : stats.lastWall))
      const answers = groups.map((questions, g) => {
        votes.seen(questions.length, sizes[g]!.sum > questions.length ? ms[g]! : -1)
        return asked[g]!.answers(read, starts[g])
      })
      staging.unmap()
      if (reuse && !closed && !spareVote) spareVote = staging
      return answers
    } finally {
      if (staging !== spareVote) staging.destroy()
      for (const { held } of work) for (const b of held) b.destroy()
    }
  }

  /** `make` queues the predictions. After submission `free` can return their regions or reserve them for this follow. */
  type Asked = { own: { over: boolean }, make: () => Question<number>[], free: () => void, answer: PromiseWithResolvers<Answer[]>, questions?: Question<number>[] }
  let waiting: Asked[] = [], reading = false
  /** The regions of follows that ended while a read was leaving, whose passes may still need them. */
  let leaving: number[] | undefined
  // Follows that run at once share their reads. One leaves when the page has nothing else to do: each of them has asked then.
  const readShared = async () => {
    reading = true
    for (await nextTask(); waiting.length; await nextTask()) {
      const now: { x: Asked, questions: Question<number>[], n: number, sum: number }[] = []
      for (let x = waiting[0]; x; x = waiting[0]) {
        try {
          x.questions ??= x.make()
          const n = slotsOf(x.questions), next = { x, questions: x.questions, n, sum: n }
          if (now.length && !flight.fits(now, next)) break
          now.push(next)
        } catch (error) {
          x.answer.reject(error)
          x.free()
        }
        waiting.shift()
      }
      if (!now.length) continue
      leaving = []
      const left = () => {
        for (const { x } of now) x.free()
        for (const id of leaving ?? []) release(id)
        leaving = undefined
      }
      try {
        const answers = await askGroups(now.map((a) => a.questions), () => now.some(({ x }) => !x.own.over), left)
        now.forEach(({ x }, i) => x.answer.resolve(answers[i]!))
      } catch (error) {
        if (leaving) left()
        for (const { x } of now) x.answer.reject(error)
      }
    }
    reading = false
  }

  /** What the chains ask of the card for one follow. A `shared` one waits for its reads with others, and its settle ends it. */
  const opsFor = (shared: boolean) => {
    const own = { over: false }, mine = new Set<number>(), expanded = new Map<string, number>()
    // what a prediction makes, while it is made
    let temporary: number[] | undefined
    const fresh = (buffer?: GPUBuffer, from = used.length ? used : pool) => {
      if (own.over) throw ended
      const id = next++
      regions.set(id, buffer ?? from.pop() ?? storage(device, REGION_BYTES))
      if (temporary) temporary.push(id)
      else mine.add(id)
      return id
    }
    const put = (cells: Float32Array | GPUBuffer) => {
      if (cells instanceof GPUBuffer) {
        if (cells.size !== REGION_BYTES) throw new RangeError('Expected one region buffer.')
        return fresh(cells)
      }
      const id = fresh(undefined, pool)
      device.queue.writeBuffer(bufOf(id), 0, cells.buffer, cells.byteOffset, cells.byteLength)
      return id
    }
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
    let reserved: number[] | undefined
    const discard = () => {
      if (!reserved) return
      for (const id of reserved) if (!mine.has(id)) release(id)
      reserved = undefined
    }
    const ask = async (now: Question<number>, predict?: () => Question<number>[], retain = false) => {
      discard()
      let extra: number[] | undefined
      const make = () => {
        if (!predict) return [now]
        extra = []
        temporary = extra
        try {
          return [now, ...predict()]
        } finally {
          temporary = undefined
        }
      }
      const free = () => {
        if (!extra) return
        if (retain && !own.over) reserved = reserved ? reserved.concat(extra) : extra
        else for (const id of extra) release(id)
      }
      if (!shared) {
        try {
          return (await askGroups([make()]))[0]!
        } catch (error) {
          retain = false
          throw error
        } finally {
          free()
        }
      }
      const answer = Promise.withResolvers<Answer[]>()
      waiting.push({ own, make, free, answer })
      if (!reading) void readShared()
      if (!retain) return answer.promise
      try {
        return await answer.promise
      } catch (error) {
        discard()
        throw error
      }
    }
    const chainOps = {
      skipRejected: !keepParts && !tapOn(),
      decisive: (q: number, k: number) => {
        const source = candidate(q, k)
        if (typeof source === 'number') return source
        const id = fresh()
        run('fromCounts', [params({ slot: k }), source.buffer, undefined, undefined, undefined, undefined, undefined, undefined, bufOf(id)], Math.ceil(CELLS / 256))
        if (!temporary) expanded.set(`${q} ${k}`, id)
        return id
      },
      decisiveSum: (q: number, k: number) => {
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
      carry: (region: number, m: Matrix, enter = 0) => {
        const out = fresh()
        const at = matrix(finer(inverse(m), 0.5 / 4), true)
        run('carry', [params({ mats: at, p2: enter }), undefined, undefined, mats, bufOf(region), undefined, undefined, undefined, bufOf(out)], 15, 9)
        return out
      },
      keep: (region: number, q: number, k: number) => {
        const out = fresh()
        const source = candidate(q, k)
        if (typeof source === 'number') run('keep', [params({}), undefined, undefined, undefined, bufOf(region), undefined, undefined, undefined, bufOf(out), bufOf(source)], Math.ceil(CELLS / 256))
        else run('keepCounts', [params({ slot: k }), source.buffer, undefined, undefined, bufOf(region), undefined, undefined, undefined, bufOf(out)], Math.ceil(CELLS / 256))
        return out
      },
      ask: async (q: number, region: number, asks: Question<number>['asks']) => (await ask({ q, region, asks }))[0]!,
      ahead: {
        // A motion needs at most two matrices with its base, and each of the predictions up to two carries.
        room: () => votes.ready() ? Math.max(0, Math.min(SLOTS, Math.floor((MATS - cursor - 6) / 2))) : 0,
        ask,
        discard,
        adopt: keepParts || tapOn() ? undefined : (id: number) => {
          if (own.over || (!mine.has(id) && !reserved?.includes(id))) throw ended
          mine.add(id)
        },
      },
      settle: async (kept: number[]) => {
        if (shared) {
          own.over = true
          for (const x of waiting) if (x.own === own) {
            x.answer.reject(ended)
            x.free()
          }
          waiting = waiting.filter((x) => x.own !== own)
        }
        discard()
        const ids = [...new Set(kept)].filter((id) => regions.has(id) && !host.has(id) && !pinned.has(id))
        const room = capacity - pinned.size
        const overflow = ids.slice(room)
        if (overflow.length) {
          const data = await flush(overflow.map((id): [GPUBuffer, number, number] => [bufOf(id), 0, REGION_BYTES]))
          overflow.forEach((id, i) => host.set(id, new Float32Array(data, i * REGION_BYTES, CELLS)))
        }
        for (const id of ids.slice(0, room)) pinned.add(id)
        expanded.clear()
        for (const id of mine) if (!pinned.has(id)) {
          if (leaving) leaving.push(id)
          else release(id)
        }
        mine.clear()
        // Follows that end without a read leave their carries queued. Let those go before they fill the card's matrices.
        if (cursor >= MATS / 8) await flush([])
      },
    }
    return { ...chainOps, put, fresh }
  }
  const base = opsFor(false)
  const ops: Card = {
    ...base,
    fullLuma,
    beside: { most: () => votes.ready() ? FOLLOWS : 1, open: () => ({ ...opsFor(true), owned: ops.owned }) },
    votesPerSubmit: () => votes.ready() ? Math.max(1, Math.floor(Math.min(SLOTS, MATS - cursor) / 2)) : 1,
    askMany: async (questions) => questions.length ? (await askGroups([questions]))[0]! : [],
    queue,
    owned: async (asks, skip) => {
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
        if (skip && first < asks.length) {
          const count = skip(first, out)
          if (!Number.isInteger(count) || count < 0 || first + count > asks.length) throw new RangeError('Invalid ownership skip.')
          first += count
        }
      }
      return out
    },
    region: async (r) => host.get(r) ?? new Float32Array(await flush([[bufOf(r), 0, REGION_BYTES]])),
    transferTo: (r, card) => {
      const source = pinned.has(r) ? bufOf(r) : host.get(r)
      if (!source) throw new Error('Expected a settled region.')
      // The other card's work reads the region: what makes it has to leave first.
      if (pass) made.push(...send().held)
      const id = card.put(source)
      if (pinned.delete(r)) regions.delete(r)
      else host.delete(r)
      return id
    },
    bufferOf: bufOf,
    flushQueued: async () => { await flush([]) },
    take: () => {
      // (the stage tap) what is queued rides in another queue's submit, which the tap does not log
      if (tapOn()) dispatched.clear()
      const had = pass !== undefined
      split = false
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
    project,
    passOf,
    timeTail: () => {
      if (!query || !pass || split) return
      pass.end()
      pass = encoder.beginComputePass({ timestampWrites: { querySet: query, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 } })
      split = true
    },
    flush,
    last,
    stats,
    dispatched,
    destroy: () => {
      closed = true
      spareVote?.destroy()
      for (const b of [mats, axes, parts, counts, sums, ...regions.values(), ...pool, ...used, ...uniforms.values(), ...made, ...(stamps ? [stamps] : [])]) b.destroy()
      pinned.clear()
      host.clear()
      query?.destroy()
    },
  }
  return ops
}
