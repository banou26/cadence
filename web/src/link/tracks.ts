/** The tracks' measurements on the card (src/wgsl/tracks.wgsl over link1's vote.wgsl, src/wgsl/measure.wgsl): the
 * `TrackOps` of src/link/solve.ts over a shot's every frame. Regions are link1's card's (src/link/card.ts). The
 * contract: out/agents/link2/browser.md. */

import type { Gpu, Pace } from '../device.ts'
import type { Matrix } from '../seeds/host.ts'
import type { Judged, StrictJob, TrackOps, VoteJob } from './solve.ts'

import { allOf, bind, pipeline, storage, uniform } from '../device.ts'
import { f32, roundEven } from '../host.ts'
import { STEP } from '../pace.ts'
import { IDENTITY_MATRIX } from '../seeds/host.ts'
import { tapDispatch, tapOn } from '../stages.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import judgedWgsl from '../wgsl/judged.wgsl?raw'
import tracksWgsl from '../wgsl/tracks.wgsl?raw'
import voteWgsl from '../wgsl/vote.wgsl?raw'
import { type Card, matrixWords, quickReadings } from './card.ts'
import { finer, inverse, mul } from './chains.ts'
import { searchEdge } from './solve.ts'
import { type alignmentTimes, alignOn, alignPipes } from './measure.ts'

const CELLS = 32400
/** ms a band of _search's cost table aims at (as _owned's and the alignments' submits) */
const SEARCH_AIM = 40
const PW = 960, PH = 540
const WORDS_PER_ROW = PW / 32, MASK_WORDS = PH * WORDS_PER_ROW
const translation = (dx: number, dy: number): Matrix => [1, 0, dx, 0, 1, dy, 0, 0, 1]
const strictSteps = (m: Matrix) => [mul(translation(-0.25, -0.25), m), m, mul(translation(0.25, 0.25), m)]
/** Holds the place of a matrix the card writes. Not one that `project` would take the short way for. */
const LATER: Matrix = [1, 1, 0, 0, 1, 0, 0, 0, 1]
/** The same numbers to the bit, the sign of a zero included. */
const same = (a: ArrayLike<number>, b: ArrayLike<number>) => a.length === b.length && Array.from(a).every((x, i) => Object.is(x, b[i]))

/** What `tracksOn` runs, its alignments included. A caller can ask for it ahead of the first shot that needs it. */
export const trackPipes = (device: GPUDevice, fullLuma: boolean) => {
  const code = arithmetic + '\n' + voteWgsl + '\n' + tracksWgsl
  const make = (e: string) => pipeline(device, `tracks ${e}`, code, fullLuma ? { FULL_LUMA: 1 } : {}, e)
  return allOf({
    pipes: allOf({
      strict: make('strict'), free: make('free'), packFree: make('packFree'), splitFree: make('splitFree'),
      quarter: make('quarter'), level: make('level'), cost: make('cost'), held: make('held'), times: make('times'),
      enlarge: pipeline(device, 'tracks enlarge', judgedWgsl, {}, 'enlarge'), found: pipeline(device, 'tracks found', judgedWgsl, {}, 'found'),
    }),
    align: alignPipes(device),
  })
}

/** The ops over `frames` (the buffers used by `card`, read at half precision), their f32 luma (`_measure`'s, one buffer
 * a frame, 1920 x 1080), on `card` (link1's, made over the same frames); (wire3) the alignments' submits wait on `pace`
 * (the card's on its own). */
export const tracksOn = async (g: Gpu, card: Card, frames: GPUBuffer[], luma32: (q: number) => GPUBuffer, tau: number, pace?: Pace, times?: ReturnType<typeof alignmentTimes>) => {
  const { device } = g
  // alignOn finds its own made.
  const { pipes } = await trackPipes(device, card.fullLuma)
  const al = await alignOn(g, pace, times)
  const parts: GPUBuffer[] = []
  const strictPace = quickReadings()
  const mask = storage(device, PW * PH * 4)
  let packed: GPUBuffer | undefined
  let q4: { a: GPUBuffer, b: GPUBuffer } | undefined
  const stats = { holds: 0, strict: 0, refined: 0, measures: 0, searches: 0, held: 0, reads: 0, least: 0, free: [] as number[], costLongest: 0, opsMs: {} as Record<string, number> }
  // the slowest ms one shift's cost took a point, of the bands measured (_search's table: wire2)
  let costRow = Infinity, costSetup = 0
  const made: GPUBuffer[] = []
  const { params, project } = card
  const run = (entry: keyof typeof pipes, res: (GPUBuffer | GPUBufferBinding | undefined)[], x: number, y = 1, pass?: GPUComputePassEncoder) => {
    if (tapOn()) {
      if (!pass) tapDispatch(card.dispatched, `tracks ${entry}`, x * y)
    }
    const p = pass ?? card.passOf()
    p.setPipeline(pipes[entry])
    p.setBindGroup(0, bind(device, pipes[entry], res))
    p.dispatchWorkgroups(x, y)
  }
  const settle = () => { for (const b of made.splice(0)) b.destroy() }

  /** Three diagonal offsets supply the nine positions about m. Add the workgroup sums in raster order. */
  const strict = async (jobs: StrictJob<number>[], required: number, kind: 'held' | 'share') => {
    if (required > jobs.length) throw new RangeError('more strict readings required than supplied')
    const out: number[] = []
    const held = kind === 'held'
    const words = 8100 * (held ? 1 : 2)
    while (out.length < required) {
      const group = jobs.slice(out.length, out.length + (strictPace.ready() ? 16 : 1))
      stats.strict += group.length
      if (kind === 'held') stats.holds += group.length
      const reads = group.map(({ q, region, m }, i): [GPUBuffer, number, number] => {
        const steps = strictSteps(m)
        const inputs = project(steps, { keep: 0.1, hold: Number(held) }, frames[q], frames[q + 1])
        const buffer = parts[i] ??= storage(device, 8100 * 2 * 4)
        inputs[4] = card.bufferOf(region)
        inputs[5] = buffer
        run('strict', inputs, 60, 135)
        return [buffer, 0, words * 4]
      })
      const data = await card.flush(reads)
      strictPace.seen(group.length, card.stats.lastGpu)
      stats.reads++
      settle()
      for (let i = 0; i < group.length; i++) {
        const sums = new Float32Array(data, i * words * 4, words)
        let total = 0, weight = 0
        if (held) {
          for (const value of sums) total += value
          out.push(f32(total) / 16)
        } else {
          for (let k = 0; k < words; k += 2) {
            total += sums[k]!
            weight += sums[k + 1]!
          }
          out.push(f32(total) / Math.max(f32(weight), 1e-9))
        }
      }
    }
    return out
  }

  // Each chunk prepares its pair after the previous solve on the same queue. Only a search
  // needs the full level, and it waits for the half level to finish before growing the buffer.
  let pictures: GPUBuffer | undefined
  const levelOf = (q: number, full: boolean) => {
    const [w, h] = full ? [1920, 1080] as const : [PW, PH] as const
    const size = 4 * w * h
    if (!pictures || pictures.size < 2 * size) {
      pictures?.destroy()
      pictures = storage(device, 2 * size)
    }
    const a = { buffer: pictures, offset: 0, size }, b = { buffer: pictures, offset: size, size }
    const prepare = (pass?: GPUComputePassEncoder) => {
      const u = params({ hold: full ? 1 : 0 })
      for (const [side, out] of [a, b].entries()) {
        run('level', [u, frames[q + side], undefined, undefined, undefined, undefined, undefined, undefined, out], w / 16, Math.ceil(h / 16), pass)
      }
    }
    return { w, h, a, b, prepare }
  }

  /** Queue the search for free points of `region` at pair q and give back where their mask lies: textured and not explained
   * by the identity to q + 1, nor by another track to a neighbour (_free). */
  const markFree = (q: number, region: number, others: Matrix[][]): [GPUBuffer, number, number] => {
    const free = (e: number, steps: Matrix[], hold: number) => {
      const inputs = project(steps, { hold }, frames[q], frames[e])
      inputs[4] = card.bufferOf(region)
      inputs[10] = mask
      run('free', inputs, 60, 34)
    }
    free(q + 1, [IDENTITY_MATRIX], 0)
    for (const e of [q - 1, q + 1]) {
      if (!others.length || e < 0 || e >= frames.length) continue
      free(e, others.map((o) => mul(o[e]!, inverse(o[q]!))), 1)
    }
    packed ??= storage(device, MASK_WORDS * 4)
    const inputs: (GPUBuffer | undefined)[] = []
    inputs[4] = card.bufferOf(region)
    inputs[10] = mask
    inputs[16] = packed
    run('packFree', inputs, Math.ceil(MASK_WORDS / 128))
    return [packed, 0, MASK_WORDS * 4]
  }

  const halfJob = ({ m, region }: StrictJob<number>) => ({ m: finer(m, 0.5), map: card.bufferOf(region), width: 240, factor: 4, cells: CELLS })
  const fullJob = (q: number, span: number, m: Matrix, region: number) => ({ a: luma32(q), b: luma32(q + span), m, map: card.bufferOf(region), width: 240, factor: 8, cells: CELLS })

  // Judgments run one at a time. Four matrices, two votes, one free mask
  // and a timestamp pair fit in 64 KiB, including the optional refinement.
  let judgment: { input: GPUBuffer, read: GPUBuffer } | undefined
  const paramsOfStep = new Uint32Array(12)
  const corners = new Float32Array(paramsOfStep.buffer, 0, 8)
  /** All that one read told of a step: its answers, by the words the card had for each question. */
  const judged = async ({ q, region, init, expected, refine, model, wide, others }: Judged<number>) => {
    const whole = al.whole([...(refine ? [[PW, 10] as [number, number]] : []), [1920, 6]])
    if (card.votesPerSubmit() < 2 || !whole.fits()) return
    // the votes' matrices follow this one
    const at = card.matrix(IDENTITY_MATRIX) + 1
    judgment ??= {
      input: device.createBuffer({ size: paramsOfStep.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      read: device.createBuffer({ size: 64 * 1024, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
    }
    corners.set(expected)
    paramsOfStep[8] = at
    device.queue.writeBuffer(judgment.input, 0, paramsOfStep)
    const glue = (entry: 'enlarge' | 'found') => {
      const inputs: (GPUBuffer | undefined)[] = [judgment!.input]
      if (entry === 'found') inputs[3] = card.matsBuffer
      else inputs[10] = al.jobs
      inputs[11] = al.states
      run(entry, inputs, 1)
    }
    if (refine) {
      const { prepare, ...level } = levelOf(q, false)
      prepare()
      al.queue(card.passOf(), 0, level, halfJob({ q, m: init, region }), model, tau / 2, 10)
      glue('enlarge')
    }
    al.queue(card.passOf(), 1, { w: 1920, h: 1080 }, fullJob(q, 1, init, region), model, tau, 6)
    glue('found')
    const votes = card.queue([null, init].map((base) => ({ q, region, asks: [{ seen: region, base, ms: [LATER] }] })), false)
    const free = markFree(q, wide, others)
    const reads: [GPUBuffer, number, number][] = [[al.states, 1024, 72], [card.matsBuffer, 72 * (at + 1), 72]]
    if (refine) reads.push([al.states, 0, 72], [al.states, 2048, 72])
    const wordsEnd = reads.length * 72
    reads.push(...votes.reads, free)
    const data = await card.flush(reads, judgment.read)
    settle()
    if (card.stats.lastGpu >= 0) whole.took(card.stats.lastGpu)
    const words = (i: number) => new Float32Array(data, 72 * i, 18)
    const matrixAt = (i: number): Matrix => {
      const v = words(i)
      return Array.from({ length: 9 }, (_, k) => v[k]! + v[9 + k]!)
    }
    return {
      q, region, model, init, wide, others,
      refined: refine ? matrixAt(2) : undefined, start: refine ? words(3) : matrixWords(init), measured: matrixAt(0), motion: words(1),
      votes: votes.answers(data, wordsEnd).map((a) => a.answers[0]![0]!), free: new Uint32Array(data, data.byteLength - free[2]),
    }
  }
  let told: Awaited<ReturnType<typeof judged>>
  const toldVote = ({ q, region, m, base }: VoteJob<number>) => {
    if (told?.q !== q || told.region !== region || !same(matrixWords(m), told.motion)) return undefined
    return base === null ? told.votes[0] : same(base, told.init) ? told.votes[1] : undefined
  }

  const ops: TrackOps<number> = {
    judge: async (step) => { told = await judged(step) },
    vote: async (q, region, m, base) => toldVote({ q, region, m, base }) ?? (await card.ask(q, region, [{ seen: region, base, ms: [m] }])).answers[0]![0]!,
    votes: async (jobs, required) => {
      if (required > jobs.length) throw new RangeError('more votes required than supplied')
      const known = jobs.map(toldVote)
      if (known.every((x) => x !== undefined)) return known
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
    refined: async (jobs, model) => {
      stats.refined += jobs.length
      if (!jobs.length) return []
      const [one] = jobs
      if (jobs.length === 1 && told?.refined && told.q === one!.q && told.region === one!.region && told.model === model && same(told.init, one!.m)) return [finer(told.refined, 2.0)]
      const chunks = jobs.map((job) => [{ ...halfJob(job), ...levelOf(job.q, false) }])
      const found = await al.alignMany({ w: PW, h: PH }, chunks, model, tau / 2, 10, card.take())
      return found.map(([m]) => finer(m!, 2.0))
    },
    measure: async (jobs, model) => {
      // the reference's chunks of 4 (each chunk's chosen points its jobs' union), every chunk in as few submits as the
      // card's measured time allows (link3; link2 read back each step of each chunk)
      const chunks = []
      for (let i = 0; i < jobs.length; i += 4) chunks.push(jobs.slice(i, i + 4).map((j) => fullJob(j.q, j.span, j.init, j.region)))
      stats.measures += chunks.length
      const [one] = jobs
      if (jobs.length === 1 && told?.q === one!.q && one!.span === 1 && told.region === one!.region && told.model === model && same(matrixWords(one!.init), told.start)) return [told.measured]
      return (await al.alignMany({ w: 1920, h: 1080, shareSamples: !tapOn() }, chunks, model, tau, 6, card.take())).flat()
    },
    search: async (q, start, region, others, model, interiorOnly) => {
      stats.searches++
      const known = told?.q === q && told.wide === region && told.others === others ? told.free : undefined
      told = undefined
      if (!known) stats.reads++
      const data = known ?? new Uint32Array(await card.flush([markFree(q, region, others)]))
      settle()
      const count = freeCount(data)
      stats.free.push(count)
      if (tooFew(count)) { stats.least++; return null }
      const { ys, xs } = coordinates(data, count)
      const s = start
      const reach = reachOf(s)
      const pts = pointsOf(ys, xs, s)
      const n = pts.length / 4
      const side = 2 * reach + 1
      // (wire2) the window's rows in bands, each band its own submit, awaited and timed: its height by the slowest ms a
      // shift row seen so far (the first band about 4,096 shifts); a window wider than a dispatch can hold is refused
      if (side > 65535) throw new Error(`_search's window of ${side} shifts a row: over the card's 65,535 workgroups`)
      // An unused prediction or a mask below LEAST needs no cost table.
      // Read these levels only after the host confirms a search.
      q4 ??= { a: storage(device, 480 * 270 * 4), b: storage(device, 480 * 270 * 4) }
      run('quarter', [undefined, frames[q], undefined, undefined, undefined, undefined, undefined, undefined, q4.a], 30, 17)
      run('quarter', [undefined, frames[q + 1], undefined, undefined, undefined, undefined, undefined, undefined, q4.b], 30, 17)
      const ptsBuf = storage(device, pts), costs = storage(device, side * side * 8)
      made.push(ptsBuf, costs)
      const p2 = f32(1 / (2 * tau))
      let table: ArrayBuffer | undefined
      for (let j0 = 0; j0 < side;) {
        const rows = bandRows(costRow, side - j0, side, n, j0 ? 0 : costSetup)
        if (!j0) card.timeTail()
        const win = uniform(device, new Int32Array([reach, n, j0, 0]))
        made.push(win)
        run('cost', [params({ p2 }), undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, q4.a, q4.b, ptsBuf, costs, win], side, rows)
        if (j0 + rows === side) table = await card.flush([[costs, 0, side * side * 8]])
        else await card.flushQueued()
        const ms = card.stats.lastGpu >= 0 ? card.stats.lastGpu : card.stats.lastWall
        // The two conversions have a fixed cost. Charging them per point on a tiny
        // window can turn one timer tick into dozens of waits on a later wide search.
        const tail = card.stats.lastTail
        if (tail >= 0) costSetup = Math.max(costSetup, ms - tail + STEP)
        costRow = costAfter(costRow, tail >= 0 ? tail + STEP : ms, rows, side, n)
        stats.costLongest = Math.max(stats.costLongest, ms)
        j0 += rows
      }
      const c = new Float32Array(table!)
      stats.reads++
      settle()
      const best = bestOf(c, n)
      const grid: [number, number] = [best % side - reach, Math.floor(best / side) - reach]
      if (interiorOnly && searchEdge(grid, reach)) return null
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
        const level = levelOf(q, f === 1)
        const got = await al.align(level, ms.map((m, i) => ({ m: finer(m, 1 / f), map: al.weights, at: i * PW * PH, width: PW, factor: f === 2 ? 1 : 2, cells: PW * PH })), model, tau / f, 10, card.take())
        ms = got.map((m) => finer(m, f))
      }
      settle()
      return { reach, best: grid, found: ms, cells }
    },
    carry: (region, m, enter) => card.carry(region, m, enter),
    heldOf: async (q, trend) => {
      stats.held++
      const out = card.fresh()
      const inputs = project([IDENTITY_MATRIX, trend], { p2: 1 / tau, p3: tau * tau }, frames[q], frames[q + 1])
      inputs[8] = card.bufferOf(out)
      run('held', inputs, Math.ceil(CELLS / 64))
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
    pictures?.destroy()
    packed?.destroy()
    judgment?.input.destroy()
    judgment?.read.destroy()
    q4?.a.destroy()
    q4?.b.destroy()
    for (const b of [...parts, mask]) b.destroy()
    al.destroy()
  }
  const canSkipRedraw = (jobs: StrictJob<number>[]) => jobs.every(({ q, m, region }) =>
    frames[q] && frames[q + 1] && card.bufferOf(region) &&
    m.length === 9 && strictSteps(m).every((step) => step.length === 9 && step.every((v) => Number.isFinite(f32(v)))))
  return { ops: timedOps, canSkipRedraw, stats, align: al, destroy }
}

/** Rows in the next search band. Start with about 4096 shifts, then reserve the measured setup
 * cost on the first band of each window and allow at least one row. */
export const bandRows = (costRow: number, left: number, side: number, n: number, setup = 0) =>
  Math.min(left, Math.max(1, Number.isFinite(costRow) ? Math.floor((SEARCH_AIM - setup) / (costRow * side * n)) : Math.floor(4096 / side)))
/** (wire3, the review of 5c6c457, 3) The slowest ms a shift and a point after a band of `rows` rows took `ms`: a
 * reading under the clock's step (0 on a small band) counts as one step, so it never makes the next band of the shot
 * the whole window, unmeasured (a band read as 0 did: 90 ms in one submit, 1,805 after a first search of side 3). */
export const costAfter = (costRow: number, ms: number, rows: number, side: number, n: number) => {
  const per = Math.max(ms, STEP) / (rows * side * n)
  return Number.isFinite(costRow) ? Math.max(costRow, per) : per
}

/** Expand a complete search mask in raster order. Point thinning and ties in the three parts depend on this order. */
export const freePoints = (words: Uint32Array) => coordinates(words, freeCount(words))

const freeCount = (words: Uint32Array) => {
  if (words.length !== MASK_WORDS) throw new RangeError('Incomplete search mask.')
  // Count set bits in pairs, nibbles and bytes, then sum the four bytes.
  let count = 0
  for (let i = 0; i < words.length; i++) {
    const word = words[i]!
    let bits = word - ((word >>> 1) & 0x55555555)
    bits = (bits & 0x33333333) + ((bits >>> 2) & 0x33333333)
    count += Math.imul((bits + (bits >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24
  }
  return count
}

// Both coordinate arrays fit in a single allocation of four bytes per point.
const coordinates = (words: Uint32Array, count: number) => {
  const coords = new Uint16Array(2 * count)
  const ys = coords.subarray(0, count), xs = coords.subarray(count)
  let at = 0
  for (let i = 0; i < words.length; i++) {
    let bits = words[i]!
    if (!bits) continue
    const y = Math.floor(i / WORDS_PER_ROW), x = (i % WORDS_PER_ROW) * 32
    while (bits) {
      ys[at] = y
      xs[at++] = x + 31 - Math.clz32(bits & -bits)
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
export const pointsOf = (ys: Uint16Array, xs: Uint16Array, s: Matrix) => {
  const k = Math.max(1, Math.floor(ys.length / 16384))
  const pts = new Int32Array(4 * Math.ceil(ys.length / k))
  let at = 0
  for (let i = 0; i < ys.length; i += k) {
    const x = 2 * xs[i]! + 0.5, y = 2 * ys[i]! + 0.5
    const d = s[6]! * x + s[7]! * y + s[8]!
    const sx = (s[0]! * x + s[1]! * y + s[2]!) / d, sy = (s[3]! * x + s[4]! * y + s[5]!) / d
    // The quarter-grid centre of an integer p is p / 2 - 1 / 4.
    pts[at++] = xs[i]! >> 1
    pts[at++] = ys[i]! >> 1
    pts[at++] = roundEven((sx - 1.5) / 4)
    pts[at++] = roundEven((sy - 1.5) / 4)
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

const spread = (v: ArrayLike<number>) => {
  let sum = 0
  for (let i = 0; i < v.length; i++) sum += v[i]!
  const mean = sum / v.length
  let square = 0
  for (let i = 0; i < v.length; i++) {
    const d = v[i]! - mean
    square += d * d
  }
  return Math.sqrt(square / (v.length - 1))
}

/** Sort axis and first key of each later third for splitFree. The points must be in
 * raster order, so ties in any column are already ordered by row. */
export const searchCuts = (ys: Uint16Array, xs: Uint16Array) => {
  const n = ys.length
  if (n < 3 || n !== xs.length) throw new RangeError('Expected three nonempty search parts.')
  const first = Math.ceil(n / 3), second = Math.ceil(2 * n / 3)
  if (spread(ys) >= spread(xs)) {
    const key = (i: number) => ys[i]! * PW + xs[i]!
    return new Int32Array([0, key(first), key(second), 0])
  }
  const ranks = new Uint32Array(PW + 1)
  for (let i = 0; i < n; i++) ranks[xs[i]! + 1]!++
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
