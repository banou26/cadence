/** The tracks' measurements on the card (src/wgsl/tracks.wgsl over link1's vote.wgsl, src/wgsl/measure.wgsl): the
 * `TrackOps` of src/link/solve.ts over a shot's every frame. Regions are link1's card's (src/link/card.ts). The
 * contract: out/agents/link2/browser.md. */

import type { Gpu, Pace } from '../device.ts'
import type { Matrix } from '../seeds/host.ts'
import type { StrictJob, TrackOps } from './solve.ts'

import { bind, pipeline, storage, uniform } from '../device.ts'
import { f32 } from '../host.ts'
import { STEP } from '../pace.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import tracksWgsl from '../wgsl/tracks.wgsl?raw'
import voteWgsl from '../wgsl/vote.wgsl?raw'
import { type Card, quickReadings } from './card.ts'
import { finer, inverse, mul } from './chains.ts'
import { type alignmentTimes, alignOn } from './measure.ts'

const CELLS = 32400
/** ms a band of _search's cost table aims at (as _owned's and the alignments' submits) */
const SEARCH_AIM = 40
const PW = 960, PH = 540
const WORDS_PER_ROW = PW / 32, MASK_WORDS = PH * WORDS_PER_ROW
const translation = (dx: number, dy: number): Matrix => [1, 0, dx, 0, 1, dy, 0, 0, 1]

/** torch.round: half to even. */
export const roundEven = (x: number) => {
  const r = Math.round(x)
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r
}

/** The ops over `frames` (the buffers used by `card`, read at half precision), their f32 luma (`_measure`'s, one buffer
 * a frame, 1920 x 1080), on `card` (link1's, made over the same frames); (wire3) the alignments' submits wait on `pace`
 * (the card's on its own). */
export const tracksOn = async (g: Gpu, card: Card, frames: GPUBuffer[], luma32: (q: number) => GPUBuffer, tau: number, pace?: Pace, times?: ReturnType<typeof alignmentTimes>) => {
  const { device } = g
  const code = arithmetic + '\n' + voteWgsl + '\n' + tracksWgsl
  const make = (e: string) => pipeline(device, `tracks ${e}`, code, card.fullLuma ? { FULL_LUMA: 1 } : {}, e)
  const pipes = {
    strict: await make('strict'), free: await make('free'), packFree: await make('packFree'), splitFree: await make('splitFree'),
    quarter: await make('quarter'), level: await make('level'), cost: await make('cost'), held: await make('held'), times: await make('times'),
  }
  const al = await alignOn(g, pace, times)
  const parts: GPUBuffer[] = []
  const strictPace = quickReadings()
  const mask = storage(device, PW * PH * 4)
  let packed: GPUBuffer | undefined
  const maps = { a: storage(device, 1920 * 1080 * 4), b: storage(device, 1920 * 1080 * 4) }
  const q4 = { a: storage(device, 480 * 270 * 4), b: storage(device, 480 * 270 * 4) }
  const stats = { holds: 0, strict: 0, refined: 0, measures: 0, searches: 0, held: 0, reads: 0, least: 0, free: [] as number[], costLongest: 0, opsMs: {} as Record<string, number> }
  // the slowest ms one shift's cost took a point, of the bands measured (_search's table: wire2)
  let costRow = Infinity
  const made: GPUBuffer[] = []
  const params = (over: { mats?: number, count?: number, hold?: number, keep?: number, p2?: number, p3?: number }) => {
    const d = new DataView(new ArrayBuffer(48))
    ;[over.count ?? 0, 0, over.hold ?? 0, over.mats ?? 0].forEach((v, i) => d.setUint32(4 * i, v, true))
    ;[f32(tau), f32(2 * tau), f32((4 + 2 * 16 / 9) * tau ** 2), 0, over.keep ?? 0, 1, over.p2 ?? 0, over.p3 ?? 0].forEach((v, i) => d.setFloat32(16 + 4 * i, v, true))
    const u = uniform(device, new Uint8Array(d.buffer))
    made.push(u)
    return u
  }
  const run = (entry: keyof typeof pipes, res: (GPUBuffer | undefined)[], x: number, y = 1) => {
    const p = card.passOf()
    p.setPipeline(pipes[entry])
    p.setBindGroup(0, bind(device, pipes[entry], res))
    p.dispatchWorkgroups(x, y)
  }
  const settle = () => { for (const b of made.splice(0)) b.destroy() }

  /** Three diagonal offsets supply the nine positions about m. Add the workgroup sums in raster order. */
  const strict = async (jobs: StrictJob<number>[], required: number, kind: 'held' | 'share') => {
    if (required > jobs.length) throw new RangeError('more strict readings required than supplied')
    const out: number[] = []
    while (out.length < required) {
      const group = jobs.slice(out.length, out.length + (strictPace.ready() ? 16 : 1))
      stats.strict += group.length
      if (kind === 'held') stats.holds += group.length
      const reads = group.map(({ q, region, m }, i): [GPUBuffer, number, number] => {
        const at = card.matrix(mul(translation(-0.25, -0.25), m))
        card.matrix(m)
        card.matrix(mul(translation(0.25, 0.25), m))
        const buffer = parts[i] ??= storage(device, 8100 * 3 * 4)
        run('strict', [params({ mats: at, keep: f32(0.1) }), frames[q], frames[q + 1], card.matsBuffer, card.bufferOf(region), buffer], 60, 135)
        return [buffer, 0, 8100 * 3 * 4]
      })
      const data = await card.flush(reads)
      strictPace.seen(group.length, card.stats.lastGpu)
      stats.reads++
      settle()
      for (let i = 0; i < group.length; i++) {
        const sums = new Float32Array(data, i * 8100 * 3 * 4, 8100 * 3)
        let held = 0, off = 0, w = 0
        for (let k = 0; k < 8100; k++) { held += sums[3 * k]!; off += sums[3 * k + 1]!; w += sums[3 * k + 2]! }
        out.push(kind === 'held' ? f32(held) / 16 : f32(off) / Math.max(f32(w), 1e-9))
      }
    }
    return out
  }

  const levelOf = (frame: GPUBuffer, out: GPUBuffer, full: boolean) => {
    run('level', [params({ hold: full ? 1 : 0 }), frame, undefined, undefined, undefined, undefined, undefined, undefined, out], full ? 120 : 60, full ? 68 : 34)
  }

  const ops: TrackOps<number> = {
    vote: async (q, region, m, base) => (await card.ask(q, region, [{ seen: region, base, ms: [m] }])).answers[0]![0]!,
    votes: async (jobs, required) => {
      if (required > jobs.length) throw new RangeError('more votes required than supplied')
      const votes: number[][] = []
      while (votes.length < required) {
        const group = jobs.slice(votes.length, votes.length + card.votesPerSubmit())
        const answers = await card.askMany(group.map(({ q, region, m, base }) => ({ q, region, asks: [{ seen: region, base, ms: [m] }] })))
        for (const a of answers) votes.push(a.answers[0]![0]!)
      }
      return votes
    },
    strict,
    holds: async (q, region, m) => (await strict([{ q, m, region }], 1, 'held'))[0]!,
    redrawnShare: async (q, m, region) => (await strict([{ q, m, region }], 1, 'share'))[0]!,
    refined: async (q, region, m, model) => {
      stats.refined++
      levelOf(frames[q]!, maps.a, false)
      levelOf(frames[q + 1]!, maps.b, false)
      // (wire3, cut 1) the levels carried by the alignment's first submit
      const [r] = await al.align({ w: PW, h: PH, a: maps.a, b: maps.b }, [{ m: finer(m, 0.5), map: card.bufferOf(region), width: 240, factor: 4, cells: CELLS }], model, tau / 2, 10, card.take())
      return finer(r!, 2.0)
    },
    measure: async (jobs, model) => {
      // the reference's chunks of 4 (each chunk's chosen points its jobs' union), every chunk in as few submits as the
      // card's measured time allows (link3; link2 read back each step of each chunk)
      const chunks = []
      for (let i = 0; i < jobs.length; i += 4) chunks.push(jobs.slice(i, i + 4).map((j) => ({ a: luma32(j.q), b: luma32(j.q + j.span), m: j.init, map: card.bufferOf(j.region), width: 240, factor: 8, cells: CELLS })))
      stats.measures += chunks.length
      return (await al.alignMany({ w: 1920, h: 1080 }, chunks, model, tau, 6, card.take())).flat()
    },
    search: async (q, start, region, others, model) => {
      stats.searches++
      // _free: textured and not explained by the identity to q + 1, nor by another track to a neighbour
      run('free', [params({ mats: card.matrix([1, 0, 0, 0, 1, 0, 0, 0, 1]) }), frames[q], frames[q + 1], card.matsBuffer, undefined, undefined, undefined, undefined, undefined, undefined, mask], 60, 34)
      for (const e of [q - 1, q + 1]) {
        if (!others.length || e < 0 || e >= frames.length) continue
        const at = card.matrix(mul(others[0]![e]!, inverse(others[0]![q]!)))
        for (const o of others.slice(1)) card.matrix(mul(o[e]!, inverse(o[q]!)))
        run('free', [params({ mats: at, hold: 1, count: others.length }), frames[q], frames[e], card.matsBuffer, undefined, undefined, undefined, undefined, undefined, undefined, mask], 60, 34)
      }
      packed ??= storage(device, MASK_WORDS * 4)
      const inputs: (GPUBuffer | undefined)[] = []
      inputs[4] = card.bufferOf(region)
      inputs[10] = mask
      inputs[16] = packed
      run('packFree', inputs, Math.ceil(MASK_WORDS / 128))
      // The quarter frames depend only on the two source frames. Make them while finding the free points.
      run('quarter', [undefined, frames[q], undefined, undefined, undefined, undefined, undefined, undefined, q4.a], 30, 17)
      run('quarter', [undefined, frames[q + 1], undefined, undefined, undefined, undefined, undefined, undefined, q4.b], 30, 17)
      const data = await card.flush([[packed, 0, MASK_WORDS * 4]])
      stats.reads++
      settle()
      const { ys, xs } = freePoints(new Uint32Array(data))
      // (order1) every search's free points, and the ones under `least` counted: what the reference's locals record
      stats.free.push(ys.length)
      if (tooFew(ys.length)) { stats.least++; return null }
      const s = start
      const reach = reachOf(s)
      const pts = pointsOf(ys, xs, s)
      const n = pts.length / 4
      const side = 2 * reach + 1
      // (wire2) the window's rows in bands, each band its own submit, awaited and timed: its height by the slowest ms a
      // shift row seen so far (the first band about 4,096 shifts); a window wider than a dispatch can hold is refused
      if (side > 65535) throw new Error(`_search's window of ${side} shifts a row: over the card's 65,535 workgroups`)
      const ptsBuf = storage(device, new Int32Array(pts)), costs = storage(device, side * side * 8)
      made.push(ptsBuf, costs)
      const p2 = f32(1 / (2 * tau))
      let table: ArrayBuffer | undefined
      for (let j0 = 0; j0 < side;) {
        const rows = bandRows(costRow, side - j0, side, n)
        const win = uniform(device, new Int32Array([reach, n, j0, 0]))
        made.push(win)
        run('cost', [params({ p2 }), undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, q4.a, q4.b, ptsBuf, costs, win], side, rows)
        if (j0 + rows === side) table = await card.flush([[costs, 0, side * side * 8]])
        else await card.flushQueued()
        const ms = card.stats.lastGpu >= 0 ? card.stats.lastGpu : card.stats.lastWall
        costRow = costAfter(costRow, ms, rows, side, n)
        stats.costLongest = Math.max(stats.costLongest, ms)
        j0 += rows
      }
      const c = new Float32Array(table!)
      stats.reads++
      settle()
      const best = bestOf(c, n)
      const grid: [number, number] = [best % side - reach, Math.floor(best / side) - reach]
      const cells = card.fresh()
      const cuts = uniform(device, searchCuts(ys, xs))
      made.push(cuts)
      const split: (GPUBuffer | undefined)[] = []
      split[8] = card.bufferOf(cells)
      split[15] = cuts
      split[16] = packed
      split[17] = al.weights
      run('splitFree', split, Math.ceil(CELLS / 128))
      let ms: Matrix[] = Array.from({ length: 4 }, () => mul(translation(4 * grid[0], 4 * grid[1]), s))
      for (const f of [2, 1]) {
        if (f === 2) { levelOf(frames[q]!, maps.a, false); levelOf(frames[q + 1]!, maps.b, false) } else { levelOf(frames[q]!, maps.a, true); levelOf(frames[q + 1]!, maps.b, true) }
        const lv = f === 2 ? { w: PW, h: PH } : { w: 1920, h: 1080 }
        const got = await al.align({ ...lv, a: maps.a, b: maps.b }, ms.map((m, i) => ({ m: finer(m, 1 / f), map: al.weights, at: i * PW * PH, width: PW, factor: f === 2 ? 1 : 2, cells: PW * PH })), model, tau / f, 10, card.take())
        ms = got.map((m) => finer(m, f))
      }
      settle()
      return { reach, best: grid, found: ms, cells }
    },
    carry: (region, m, enter) => card.carry(region, m, enter),
    heldOf: async (q, trend) => {
      stats.held++
      const out = card.fresh()
      const at = card.matrix([1, 0, 0, 0, 1, 0, 0, 0, 1])
      card.matrix(trend)
      run('held', [params({ mats: at, p2: f32(1 / tau), p3: f32(tau ** 2) }), frames[q], frames[q + 1], card.matsBuffer, undefined, undefined, undefined, undefined, card.bufferOf(out)], Math.ceil(CELLS / 64))
      return out
    },
    times: (a, b) => {
      const out = card.fresh()
      run('times', [params({}), undefined, undefined, undefined, card.bufferOf(a), undefined, undefined, undefined, card.bufferOf(out), card.bufferOf(b)], Math.ceil(CELLS / 256))
      return out
    },
  }
  // (wire3) the wall of each op by its kind (the profile: what is left of the tracks' wall is the host's solve)
  const timedOps = Object.fromEntries(Object.entries(ops).map(([k, f]) => [k, (...a: unknown[]) => {
    const t0 = performance.now()
    const r = (f as (...x: unknown[]) => unknown)(...a)
    const add = () => { stats.opsMs[k] = (stats.opsMs[k] ?? 0) + performance.now() - t0 }
    if (r instanceof Promise) return r.finally(add)
    add()
    return r
  }])) as unknown as TrackOps<number>
  const destroy = () => {
    settle()
    packed?.destroy()
    for (const b of [...parts, mask, maps.a, maps.b, q4.a, q4.b]) b.destroy()
    al.destroy()
  }
  return { ops: timedOps, stats, align: al, destroy }
}

/** (wire2) The rows of _search's next band of its cost table, `left` rows of `side` shifts to go over `n` points: by
 * the slowest ms a shift and a point measured in the shot (`costRow`), SEARCH_AIM ms a band; before any band is
 * measured, about 4,096 shifts. */
export const bandRows = (costRow: number, left: number, side: number, n: number) =>
  Math.min(left, Math.max(1, Number.isFinite(costRow) ? Math.floor(SEARCH_AIM / (costRow * side * n)) : Math.floor(4096 / side)))
/** (wire3, the review of 5c6c457, 3) The slowest ms a shift and a point after a band of `rows` rows took `ms`: a
 * reading under the clock's step (0 on a small band) counts as one step, so it never makes the next band of the shot
 * the whole window, unmeasured (a band read as 0 did: 90 ms in one submit, 1,805 after a first search of side 3). */
export const costAfter = (costRow: number, ms: number, rows: number, side: number, n: number) => {
  const per = Math.max(ms, STEP) / (rows * side * n)
  return Number.isFinite(costRow) ? Math.max(costRow, per) : per
}

/** Expand a complete search mask in raster order. Point thinning and ties in the three parts depend on this order. */
export const freePoints = (words: Uint32Array) => {
  if (words.length !== MASK_WORDS) throw new RangeError('Incomplete search mask.')
  const ys: number[] = [], xs: number[] = []
  for (let i = 0; i < words.length; i++) {
    let bits = words[i]!
    if (!bits) continue
    const y = Math.floor(i / WORDS_PER_ROW), x = (i % WORDS_PER_ROW) * 32
    while (bits) {
      ys.push(y)
      xs.push(x + 31 - Math.clz32(bits & -bits))
      bits &= bits - 1
    }
  }
  return { ys, xs }
}

/** _search stops under LEAST free points. */
export const LEAST = 2000
export const tooFew = (points: number) => points < LEAST

/** _search's window: ceil((3 + the start's largest shift at a corner) / 4) quarter pixels each way. */
export const reachOf = (s: Matrix) => Math.ceil((3 + shiftOf(s).reduce((a, v) => Math.max(a, Math.abs(v)), 0)) / 4)

/** _search's points: every k-th free point (k = max(1, len // 16384)), each (x, y) of its quarter size place and of
 * the start's moved place, rounded half to even (the first two clipped to the quarter frame). */
export const pointsOf = (ys: number[], xs: number[], s: Matrix) => {
  const k = Math.max(1, Math.floor(ys.length / 16384))
  const pts: number[] = []
  for (let i = 0; i < ys.length; i += k) {
    const x = 2 * xs[i]! + 0.5, y = 2 * ys[i]! + 0.5
    const d = s[6]! * x + s[7]! * y + s[8]!
    const sx = (s[0]! * x + s[1]! * y + s[2]!) / d, sy = (s[3]! * x + s[4]! * y + s[5]!) / d
    pts.push(Math.min(Math.max(roundEven((x - 1.5) / 4), 0), 479), Math.min(Math.max(roundEven((y - 1.5) / 4), 0), 269), roundEven((sx - 1.5) / 4), roundEven((sy - 1.5) / 4))
  }
  return pts
}

/** _search's least cost: over the shifts whose inside count is at least half the `n` points, the least mean (the
 * first of equals); its index (j side + i). `c`: per shift its sum and its count. */
export const bestOf = (c: Float32Array, n: number) => {
  let best = 0, least = Infinity
  for (let i = 0; i < c.length / 2; i++) {
    const v = c[2 * i + 1]! >= n / 2 ? f32(c[2 * i]! / Math.max(c[2 * i + 1]!, 1)) : Infinity
    if (v < least) { least = v; best = i }
  }
  return best
}

const spread = (v: number[]) => {
  const m = v.reduce((a, b) => a + b, 0) / v.length
  return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1))
}

/** Sort axis and first key of each later third for splitFree. The points must be in
 * raster order, so ties in any column are already ordered by row. */
export const searchCuts = (ys: number[], xs: number[]) => {
  const n = ys.length
  if (n < 3 || n !== xs.length) throw new RangeError('Expected three nonempty search parts.')
  const first = Math.ceil(n / 3), second = Math.ceil(2 * n / 3)
  if (spread(ys) >= spread(xs)) {
    const key = (i: number) => ys[i]! * PW + xs[i]!
    return new Int32Array([0, key(first), key(second), 0])
  }
  const ranks = new Uint32Array(PW + 1)
  for (const x of xs) ranks[x + 1]!++
  for (let x = 1; x < PW; x++) ranks[x]! += ranks[x - 1]!
  const cuts = new Int32Array([1, -1, -1, 0])
  for (let i = 0; i < n; i++) {
    const x = xs[i]!, rank = ranks[x]!++
    if (rank === first) cuts[1] = x * PH + ys[i]!
    if (rank === second) cuts[2] = x * PH + ys[i]!
  }
  return cuts
}

/** Reference partition for the host and GPU tests. Use the wider axis with y
 * winning ties, stable index order and the extra points in the earliest thirds. */
export const partsOf = (ys: number[], xs: number[]) => {
  const by = spread(ys) >= spread(xs) ? ys : xs
  const order = by.map((v, i) => [v, i] as const).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map(([, i]) => i)
  const third = Math.floor(order.length / 3), extra = order.length % 3
  const parts: number[][] = []
  let from = 0
  for (let p = 0; p < 3; p++) {
    const len = third + (p < extra ? 1 : 0)
    parts.push(order.slice(from, from + len))
    from += len
  }
  return parts
}

const shiftOf = (m: Matrix) => {
  const c = [[0, 0], [1919, 0], [0, 1079], [1919, 1079]]
  return c.flatMap(([x, y]) => {
    const d = x! * m[6]! + y! * m[7]! + m[8]!
    return [(x! * m[0]! + y! * m[1]! + m[2]!) / d - x!, (x! * m[3]! + y! * m[4]! + m[5]!) / d - y!]
  })
}
