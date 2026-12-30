import { describe, expect, it, vi } from 'vite-plus/test'

import type { Frames, Make, MovedShot, Options } from '../../src/gate/attempt.ts'
import type { Costs, GateCard, Job, Read } from '../../src/gate/card.ts'
import type { Track } from '../../src/record/track.ts'

import { attempt, attemptBytes, framesOf, inputOf, kindOf, lowOf, RANGE } from '../../src/gate/attempt.ts'
import { bandsSize, BLOCK_DONE, callWordsAt, cardBytes, DETAIL, DONE, gateOn, holdWordsAt, MOST_HOLDS, MOST_OUTPUTS, PIECES, RESULT_WORDS, resultsSize } from '../../src/gate/card.ts'
import { carriedAt } from '../../src/gate/holds.ts'
import { CALL_PASSES, CALL_RAN, callsOf, DETAIL_ROWS, GROUP, MOST_CALLS, SPECTRUM_BYTES, spreadOf, SURFACE_BYTES } from '../../src/gate/drag.ts'
import { PATCHES } from '../../src/gate/moved.ts'
import { DEFAULT, TODAY } from '../../src/gate/policy.ts'
import { filledPieces, pairAt, REACH_WORDS } from '../../src/gate/seam.ts'
import { H, W } from '../../src/host.ts'
import { FAR, planOf } from '../../src/render/host.ts'
import { engine, engineBytes, LAYERS, SLOTS } from '../../src/render/index.ts'
import { inputsOf, outputsIn } from '../../src/record/index.ts'
import { packReadings } from '../../src/record/readings.ts'
import { checkedAt, instantsOf, nearest, stepAt } from '../../src/record/timeline.ts'
import { repairOf } from '../../src/source/host.ts'
import { curveOf } from '../../src/record/track.ts'
import { recorder } from '../render/recorder.ts'

// (slice 6, step 8a) One moved attempt (src/gate/attempt.ts) on a made-up device (tests/render/recorder.ts) with the
// engine's own code and a made-up card that records what it is asked and gives the reads a test says: the store's ranges
// and window, the batches in order, the stop, `stop: false`, wanted, the player's word, every error of the card and the
// engine, a dragged pair missing or where no call closes, the frames refused, every buffer made destroyed on each end,
// and the rows in order with their t and k. What the card computes is held by tests/gate/attempt.gpu.test.ts.

/** A track moving `px` px a frame (2 by default) over `count` frames (a translation the gate's tracks count as moving). */
const pan = (count: number, px = 2): Track => ({
  model: 'translation', support: 0.5, size: [H, W], frames: count,
  matrices: Float64Array.from({ length: 9 * count }, (_, i) => (i % 9 === 2 ? px * Math.floor(i / 9) : [0, 4, 8].includes(i % 9) ? 1 : 0)),
})
/** A still track also adds one reading per source frame bracketing an output. */
const still = (count: number): Track => ({ ...pan(count), matrices: Float64Array.from({ length: 9 * count }, (_, i) => ([0, 4, 8].includes(i % 9) ? 1 : 0)) })
/** A shot of `count` frames and its outputs at 2.5 a frame from -0.4, as 24 fps goes to 60. */
const shotOf = (count: number, tracks = [pan(count)]): MovedShot => ({
  tracks, lead: 0, tau: 0.01, count, instants: Array.from({ length: Math.round(2.5 * count) }, (_, k) => -0.4 + 0.4 * k),
})
const ZERO: Read = { bad: 0, ghost: 0, apart: 0, stuck: 0, torn: 0, carried: 0, badMost: 0, ghostMost: 0, stuckMost: 0, tornMost: 0, carriedMost: 0, bare: [0, 0, 0], pieces: [] }

type Script = {
  /** outputs a batch takes at most */
  take?: number
  offered?: (job: Job) => void
  /** the read of output k (its counts); a dragged pair is added where a call closes */
  readOf?: (k: number) => Partial<Read>
  /** outputs whose call gives no pair, or that get a pair where none closes */
  noPair?: number[], strayPair?: number[]
  /** the batch (from 0) whose submit throws, with these words */
  throwAt?: [number, string]
  /** Each output taken goes through the engine's outputOn, including its plan capacity check. */
  engineJobs?: boolean
  /** the batch (from 0) that gives no read, and the one that gives a read more than it took */
  empty?: number, more?: number
}

/** A made-up card on the recorder: it records each batch's places and the options it was made with, asks `pace` once a
 * batch (one submit), checks that the store holds every frame each output it takes reads by the output's own plan (frame
 * n and its neighbours in the shot, every candidate, every reading; not through attempt.ts framesOf: the engine's
 * layerOf throws else), makes two buffers of its own and a staging each batch, and gives the reads of the script. */
const madeUp = (shot: MovedShot, script: Script = {}) => {
  const asked: number[][] = []
  const edges: number[] = [], measuring: boolean[] = []
  const made: Parameters<Make['card']>[2][] = []
  const calls = new Set(callsOf(shot.instants.map((t) => nearest(t, shot.count)), spreadOf(shot.instants)))
  const card: Make['card'] = async (g, e, opts) => {
    opts?.beforeAllocate?.()
    made.push(opts)
    const own = [g.device.createBuffer({ size: 64, usage: 4 }), g.device.createBuffer({ size: 128, usage: 4 })]
    const stats = { batches: 0, outputs: 0, submits: 0, waitMs: 0, longestGpu: 0, longestWall: 0, ms: {}, pieces: {}, encoded: {}, longestOf: {}, proofs: 0, calls: 0 }
    const batch = async (jobs: Job[]) => {
      await opts?.pace?.()
      if (script.offered) jobs.forEach(script.offered)
      asked.push(jobs.map((j) => j.k!))
      const staging = g.device.createBuffer({ size: 16, usage: 1 | 8 })
      staging.destroy()
      if (script.throwAt?.[0] === stats.batches) throw new Error(script.throwAt[1])
      stats.submits++
      if (script.empty === stats.batches) {
        stats.batches++
        return []
      }
      const taken = jobs.slice(0, script.take ?? 5)
      for (const j of taken) {
        const p = j.plan
        edges.push(p.own)
        measuring.push(!!p.measureEdge)
        for (const m of [p.n, ...p.candidates.map((c) => c.m), ...p.readings.map((r) => r.frame), ...[p.n - 1, p.n + 1].filter((m) => m >= 0 && m < shot.count)]) e.layerOf(m)
        if (script.engineJobs) e.outputOn(j.plan, j.tau, own[0]!)
      }
      stats.batches++
      stats.outputs += taken.length
      const reads = taken.map((j) => {
        const k = j.k!
        const pair = (calls.has(k) && !script.noPair?.includes(k)) || script.strayPair?.includes(k)
        return { ...ZERO, ...script.readOf?.(k), ...(pair && { drag: [k % 2, 7] as const }) }
      })
      return script.more === stats.batches - 1 ? [...reads, { ...ZERO }] : reads
    }
    return { batch, destroy: () => own.forEach((b) => b.destroy()), stats, costs: {}, get bytes() { return 192 } } as unknown as GateCard
  }
  return { asked, edges, measuring, made, calls, make: { engine, card } as Make }
}

/** Frames for the store, each range recorded; `refuse` a range's words at its start frame. */
const provider = (refuse?: [number, string]) => {
  const ranges: [number, number][] = []
  const queued: number[] = []
  const frames: Frames = {
    range: async (from, to, store, queue) => {
      ranges.push([from, to])
      if (queue) queued.push(to)
      if (refuse?.[0] === from) return refuse[1]
      for (let m = from; m < to; m++) store.put(m, new Uint16Array(32))
      return undefined
    },
  }
  return { ranges, frames, queued }
}

const run = async (shot: MovedShot, script: Script = {}, opt: Options = {}, refuse?: [number, string]) => {
  const r = recorder()
  const m = madeUp(shot, script)
  const p = provider(refuse)
  const a = await attempt({ g: r.g, source: 'reference', table: new Float32Array(65536) }, shot, p.frames, { make: m.make, ...opt })
  // every buffer and texture made on the device in the attempt, and those still alive at its end
  const alive = r.made.filter((x) => !x.destroyed)
  return { a, r, asked: m.asked, edges: m.edges, measuring: m.measuring, calls: m.calls, ranges: p.ranges, made: r.made.length, alive }
}

it('reuses deferred jobs as the store advances through partial batches', async () => {
  const shot = shotOf(41)
  const jobs = new Set<Job>()
  const { a, asked } = await run(shot, { take: 1, offered: job => jobs.add(job) })
  expect(a.stage).toBe('judged')
  expect(asked.flat().length).toBeGreaterThan(shot.instants.length)
  expect(jobs.size).toBe(shot.instants.length)
  expect(a.outputs.map(o => o.k)).toEqual(shot.instants.map((_, k) => k))
})

it.for([1, 3, 18])('keeps picture positions through a partial final batch with up to %i reads', async (take) => {
  const instants = instantsOf(24053, 60132, 357, [2, 5])
  const shot = { ...shotOf(143), instants }
  const opts = { policy: DEFAULT, stop: false, fill: 'own' as const }
  const { a, calls } = await run(shot, { take }, opts)
  expect(a.stage).toBe('judged')
  expect(a.outputs.map((o) => o.k)).toEqual(instants.map((_, k) => k))
  expect(a.outputs.map((o) => o.t)).toEqual(instants)
  expect(a.outputs.flatMap((o) => o.drag ? [o.k] : [])).toEqual([...calls])
  const pack = (out: typeof a.outputs) => packReadings(shot.count, shot.tau * 255, out.map((o) => inputOf(o, true)))
  expect(pack(a.outputs).faults).toBeUndefined()
  const missing = await run(shot, { take, noPair: [2] }, opts)
  const inputs = inputsOf(pack(missing.a.outputs), instants, shot.count)
  expect(inputs.flatMap((o) => o.fault ? [o.t] : [])).toEqual([instants[2]])
  expect(inputs.at(-1)!.drag).toBeUndefined()
})

it('plans both sets of reversal endpoints before the first live batch at 120', async () => {
  const shot = { ...shotOf(4), firstOutput: 0, instants: instantsOf(0, 0, 20, stepAt(120)) }
  const r = recorder(), simulation = madeUp(shot, { take: 1, strayPair: [4, 14] })
  const result = await attempt({ g: r.g, source: 'reference', table: new Float32Array(65536) }, shot, provider().frames,
    { policy: DEFAULT, card: { readingsOnly: true }, make: simulation.make })
  expect(result.stage).toBe('judged')
  expect(simulation.made[0]?.primaryCalls).toEqual(new Set([8, 13]))
  expect(simulation.made[0]?.standardCalls).toEqual(new Set([4, 8, 14]))
  expect(result.outputs.flatMap((o) => o.read.drag ? [o.k] : [])).toEqual([4, 8, 13, 14])
  expect(result.outputs.some((o) => o.fault)).toBe(false)
})

it.for([1, 4, 17].flatMap(take => [0, 3].map(first => ({ take, first }))))(
  'shares an unchanged 60-grid triple across batches of $take outputs from movie output $first', async ({ take, first }) => {
  const shot = { ...shotOf(4, [still(4)]), firstOutput: first, instants: instantsOf(first ? 1 : 0, first, 20, stepAt(120)) }
  const previous = 13 - first, target = previous + 1
  const check = async (px: number, missing = false) => {
    const test = { ...shot, tracks: [pan(4, px)] }
    const strayPair = [...(first ? [] : [4]), ...(px === 0 ? [] : [target])]
    const simulation = madeUp(test, { take, strayPair, noPair: missing ? [previous] : [] })
    const result = await attempt({ g: recorder().g, source: 'reference', table: new Float32Array(65536) }, test, provider().frames,
      { policy: DEFAULT, card: { readingsOnly: true }, make: simulation.make })
    expect(result.stage).toBe('judged')
    expect(simulation.made[0]?.standardCalls).toEqual(new Set([...(first ? [5, 15] : [4, 8]), ...strayPair]))
    return result.outputs
  }
  const shared = await check(0)
  expect(shared[previous]!.drag).toEqual([previous % 2, 7])
  expect(shared[target]!.read.drag).toEqual(shared[previous]!.drag)
  expect(shared[target]!.drag).toBeUndefined()
  expect(shared.some((o) => o.fault)).toBe(false)
  expect((await check(0, true))[target]!.fault).toContain('no pair')
  expect((await check(0.0001))[target]!.read.drag).toEqual([target % 2, 7])
})

it('the default fill takes neighbours and the own fill keeps the thin strips of a slow pan', async () => {
  const shot = shotOf(6)
  const old = await run(shot)
  const own = await run(shot, {}, { fill: 'own' })
  expect(old.measuring).toEqual(shot.instants.map(() => false))
  expect(own.measuring).toEqual(shot.instants.map(() => true))
  expect(old.edges).toEqual(shot.instants.map(() => 0))
  expect(own.edges).toEqual(shot.instants.map((t) => {
    const d = (nearest(t, shot.count) - t) * 2
    return Math.abs(d) <= 1e-6 ? 0 : d < 0 ? 1 : 2
  }))
})

it('omits only unused live fills and keeps their frame history and reach checks', async () => {
  const shot = shotOf(60)
  const order = { fill: 'own' as const, stop: false }
  const script = { engineJobs: true, take: 7 }
  const full = await run(shot, script, order)
  const live = await run(shot, script, { ...order, card: { readingsOnly: true } })
  expect(live.a.stage).toBe('judged')
  expect(live.a.outputs).toEqual(full.a.outputs)
  expect(live.ranges).toEqual(full.ranges)
  expect(live.asked).toEqual(full.asked)
  const bytes = (calls: string[]) => calls.filter((line) => /^writeBuffer #\d+ 12272 /.test(line))
    .reduce((total, line) => total + Number(line.split(' ')[3]), 0)
  expect(bytes(full.r.calls)).toBeGreaterThan(0)
  expect(bytes(live.r.calls)).toBeLessThan(bytes(full.r.calls))
})

it('writes single-use positions straight to the queue table, including a last border candidate', async () => {
  const shot = { ...shotOf(12, [pan(12, 12)]), instants: [5.4] }
  const opts = { fill: 'own' as const }
  const script = { engineJobs: true }
  const full = await run(shot, script, opts)
  using copy = vi.spyOn(Float32Array.prototype, 'set')
  const live = await run(shot, script, { ...opts, card: { readingsOnly: true } })
  expect(live.a.stage).toBe('judged')
  const writes = (calls: string[]) => calls.filter((line) => line.startsWith('writeBuffer '))
  expect(writes(live.r.calls)).toEqual(writes(full.r.calls))
  expect(writes(live.r.calls).some((line) => line.includes(' 12272 '))).toBe(true)
  expect(copy.mock.calls.filter(([src]) => src.length >= H)).toHaveLength(0)
})

it.for([1, 7])('keeps the recorded bytes across partial batches of %i with both cached and single-use grids', async (take) => {
  const shot = { ...shotOf(12, [pan(12, 12), still(12), pan(12, -2.75)]), zone: new Uint32Array(256).fill(1234) }
  const script = { engineJobs: true, take }
  const opts = { fill: 'own' as const, slots: 2 }
  const full = await run(shot, script, opts)
  const live = await run(shot, script, { ...opts, card: { readingsOnly: true } })
  expect(live.a.stage).toBe('judged')
  expect(live.a.outputs).toEqual(full.a.outputs)
  expect(live.ranges).toEqual(full.ranges)
  expect(live.r.calls).toEqual(full.r.calls)
})

it('requires an own edge on every exposed side and validates the omitted layers', async () => {
  const tracks = [pan(32, 4)]
  const moved = { tracks, lead: 0, count: 32, tau: 0.01, curves: tracks.map(curveOf),
    fill: 'own' as const, measureEdge: true, readingsOnly: true }
  const p = planOf(moved, 14.2)
  const all = planOf({ ...moved, readingsOnly: false }, 14.2)
  expect(p.own).toBe(1)
  expect(p.candidates).toHaveLength(0)
  expect(p.borderHistory).toEqual(all.candidates.map(({ m }) => ({ m })))
  expect(framesOf(p, 32)).toEqual(framesOf(all, 32))
  expect(planOf(moved, 14.4).candidates.length).toBeGreaterThan(0)
  expect(planOf(moved, 14.2, true).candidates.length).toBeGreaterThan(0)
  const diagonal = pan(32, 4)
  for (let i = 0; i < diagonal.frames; i++) diagonal.matrices![9 * i + 5] = 8 * i
  const mixed = planOf({ ...moved, tracks: [diagonal], curves: [curveOf(diagonal)] }, 14.2)
  expect(mixed.own).toBe(1)
  expect(mixed.candidates.length).toBeGreaterThan(0)
  expect(mixed.borderHistory).toBeUndefined()
  const reach = new Uint32Array(REACH_WORDS)
  reach[pairAt(p.n, all.candidates[0]!.m, 0)] = 1
  expect(() => filledPieces(p, reach, 0)).toThrow('1 pieces of 0')
  const { g } = recorder()
  const e = await engine(g, 'tab')
  try {
    const missing = all.candidates.at(-1)!.m
    for (let i = 0; i < 32; i++) if (i !== missing) e.put(i, new Uint8Array(32))
    expect(() => e.outputOn(p, moved.tau, 'gate')).toThrow(`frame ${missing} is not in the store`)
    e.put(missing, new Uint8Array(32))
    expect(() => e.outputOn(p, moved.tau, 'gate')).not.toThrow()
    expect(() => e.outputOn({ ...p, borderHistory: Array(25).fill({ m: 0 }) }, moved.tau, 'gate')).toThrow('too many candidates')
  } finally { e.destroy() }
})

const BLOB = 101
const blobAt = (s: number) => (k: number) => (k === s ? { badMost: BLOB } : {})

describe('the store: ranges in order, never over a frame an output still reads', () => {
  it('an output reads the frames that tell a graphic from the picture, also where nothing else asks for them', () => {
    // a slow pan: only the frames ahead can fill its edge, and the first one behind that lies a pixel back is the third
    const tracks = [pan(20, 0.34)]
    const lowest = (zone?: Uint32Array) => framesOf(planOf({ tracks, lead: 0, tau: 0.01, curves: tracks.map((t) => curveOf(t)), count: 20, zone }, 10.4), 20)[0]
    expect([lowest(), lowest(new Uint32Array(256))]).toEqual([9, 7])
  })

  it('lowOf bounds from below every frame an output at t or after reads', () => {
    const shot = shotOf(60)
    const moved = { tracks: shot.tracks, lead: 0, tau: shot.tau, curves: shot.tracks.map((t) => curveOf(t)), count: shot.count }
    const lo = shot.instants.map((t) => framesOf(planOf(moved, t), shot.count)[0])
    shot.instants.forEach((t, k) => {
      expect(lowOf(t, shot.count)).toBeLessThanOrEqual(Math.min(...lo.slice(k)))
      expect(lowOf(t, shot.count)).toBeGreaterThanOrEqual(Math.max(0, Math.ceil(t - FAR) - 1))
    })
  })

  it('every frame read once, in ranges of RANGE from 0; each output\'s frames in the store when its batch runs', async () => {
    const shot = shotOf(60)
    const { a, ranges, asked, alive } = await run(shot)
    expect(a.stage).toBe('judged')
    expect(ranges[0]![0]).toBe(0)
    ranges.forEach(([from, to], i) => {
      expect(to - from).toBeGreaterThan(0)
      expect(to - from).toBeLessThanOrEqual(RANGE)
      if (i) expect(from).toBe(ranges[i - 1]![1])
    })
    expect(ranges.at(-1)![1]).toBe(60)
    // whole ranges but the last, and the store filled before the first batch: 32 layers
    expect(ranges.slice(0, -1).every(([f, t]) => t - f === RANGE)).toBe(true)
    expect(ranges.slice(0, 4)).toEqual([[0, 8], [8, 16], [16, 24], [24, 32]])
    expect(asked.flat().slice(0, 5)).toEqual([0, 1, 2, 3, 4])
    expect([a.cost.ranges, a.cost.frames]).toEqual([ranges.length, 60])
    expect(alive).toEqual([])
  })

  // (the review of step 8a, note 1) a card that takes every output it is offered, checked against each output's own
  // plan: a window one frame wider, a job offered with frame L, or framesOf without frame n's neighbours went red only on
  // the card before
  for (const count of [2, 3, 9, 33, 40, 41, 200, 329]) {
    for (const px of [0, 2, 40]) {
      it(`every output's frames in the store, every output taken: ${count} frames, ${px} px a frame`, async () => {
        const shot = shotOf(count, [pan(count, px)])
        const { a, ranges, asked, alive } = await run(shot, { take: Infinity }, { stop: false })
        expect([a.stage, a.words]).toEqual(['judged', undefined])
        expect(a.outputs.map((o) => o.k)).toEqual(shot.instants.map((_, k) => k))
        expect(asked.flat()).toEqual(shot.instants.map((_, k) => k))
        expect(ranges.at(-1)![1]).toBe(count)
        expect(alive).toEqual([])
      })
    }
  }

  it('a range refused: \'unreadable\' with its words, nothing judged, every buffer destroyed', async () => {
    const { a, asked, alive } = await run(shotOf(60), {}, {}, [32, 'the fourth read\'s frames came in another kind'])
    expect([a.stage, a.verdict, a.words, a.why, a.decision, a.outputs]).toEqual(['unreadable', 'repeat', 'the fourth read\'s frames came in another kind', 'not judged: the fourth read\'s frames came in another kind', undefined, []])
    expect(asked.length).toBeGreaterThan(0)
    expect(alive).toEqual([])
  })
})

describe('the stop', () => {
  // outputs between frames: 1 of every 5 is whole (t = 0, 2, 4, ... at k = 1, 6, 11, ...)
  const shot = shotOf(40)
  const s = 37

  it('fires at the first row over a bound: no batch after the one that holds it, the rows after it dropped', async () => {
    const { a, asked, alive } = await run(shot, { readOf: blobAt(s) })
    expect(a.stage).toBe('judged')
    expect([a.verdict, a.why]).toEqual(['repeat', `refused: ${PATCHES[0]!.says(BLOB)}`])
    expect(a.decision!.lines).toEqual([`moved ruled out: ${PATCHES[0]!.says(BLOB)}`])
    // the batches of 5 from 0: the one of 35 to 39 holds it; none after
    expect(asked.map((b) => b[0])).toEqual([0, 5, 10, 15, 20, 25, 30, 35])
    expect(a.cost.outputs).toBe(40)
    // every output up to the stop's, none after; its row the stop's
    expect(a.outputs.map((o) => o.k)).toEqual(Array.from({ length: s + 1 }, (_, k) => k))
    const rows = a.outputs.filter((o) => o.row)
    expect(a.stop).toEqual({ row: rows.length - 1, k: s, t: shot.instants[s] })
    expect(a.decision!.stop).toBe(rows.length - 1)
    expect(a.decision!.rows.length).toBe(rows.length)
    expect(a.unstopped).toBeUndefined()
    expect(alive).toEqual([])
  })

  it('stop: false scores every output; the decision is the same, made from the same rows; unstopped takes every row', async () => {
    const stopped = (await run(shot, { readOf: blobAt(s) })).a
    const { a, asked, alive } = await run(shot, { readOf: blobAt(s) }, { stop: false })
    expect(a.outputs.map((o) => o.k)).toEqual(shot.instants.map((_, k) => k))
    expect(asked.flat()).toEqual(expect.arrayContaining(shot.instants.map((_, k) => k)))
    expect(asked.at(-1)!.at(-1)).toBe(shot.instants.length - 1)
    expect(a.decision).toEqual(stopped.decision)
    expect(a.stop).toEqual(stopped.stop)
    expect([a.verdict, a.why]).toEqual([stopped.verdict, stopped.why])
    const between = shot.instants.filter((t) => t !== Math.floor(t)).length
    expect(a.unstopped!.rows.length).toBe(between)
    expect(a.unstopped!.stop).toBeUndefined()
    expect(a.unstopped!.why).toBe(`refused: ${PATCHES[0]!.says(BLOB)}`)
    // the rows of both up to the stop are one
    expect(a.unstopped!.rows.slice(0, stopped.decision!.rows.length)).toEqual(stopped.decision!.rows)
    expect(alive).toEqual([])
  })

  it('no row over a bound: every output, verdict moved (nothing to gain refuses a still picture: a moved share given)', async () => {
    const { a, alive } = await run(shot, { readOf: () => ({ apart: 2e5 }) })
    expect([a.stage, a.verdict, a.why, a.stop, a.decision!.stop]).toEqual(['judged', 'moved', 'moved', undefined, undefined])
    expect(a.outputs.length).toBe(shot.instants.length)
    expect(alive).toEqual([])
  })
})

describe('the rows in order, with t and k', () => {
  it('every output its place and instant; a row exactly where the instant lies between source frames, its t the output\'s; the card\'s pair where a call closes', async () => {
    const shot = shotOf(40)
    const { a, calls } = await run(shot, { readOf: (k) => ({ apart: 2e5 + k }), take: 7 }, { stop: false })
    expect(a.outputs.map((o) => [o.k, o.t, o.n])).toEqual(shot.instants.map((t, k) => [k, t, nearest(t, shot.count)]))
    for (const o of a.outputs) {
      expect(o.read.apart).toBe(2e5 + o.k)
      expect(o.row === undefined).toBe(o.t === Math.floor(o.t))
      if (o.row) expect(o.row.t).toBe(o.t)
      expect(o.drag).toEqual(calls.has(o.k) ? [o.k % 2, 7] : undefined)
    }
    expect(calls.size).toBeGreaterThan(10)
    // the pairs summed as the reference sums them
    const odd = [...calls].filter((k) => k % 2).length
    expect([a.decision!.scores.judged, a.decision!.scores.dragged]).toEqual([7 * calls.size, odd / (7 * calls.size)])
  })
})

describe('wanted and the player\'s word', () => {
  it.for(['codes', 'gateDetail'])('does no further allocation if the shot expires during %s compilation', async target => {
    const { g, made, calls } = recorder()
    const job = { g, source: 'reference' as const, table: new Float32Array(65536) }
    const compile = g.device.createComputePipelineAsync.bind(g.device)
    const paused = vi.fn(), resume = Promise.withResolvers<void>()
    using _compile = vi.spyOn(g.device, 'createComputePipelineAsync').mockImplementation(async d => {
      if (d.label === target) { paused(); await resume.promise }
      return compile(d)
    })
    let active = true
    const work = attempt(job, shotOf(4), provider().frames, { wanted: () => active })
    try { await vi.waitFor(() => expect(paused).toHaveBeenCalledOnce()) }
    finally { active = false; resume.resolve() }
    const before = calls.length
    const result = await work
    expect([result.stage, result.words]).toEqual(['left', 'no longer wanted'])
    expect(calls.slice(before).filter(c => /^(createBuffer|createTexture|writeBuffer|submit) /.test(c))).toEqual([])
    expect(made.filter(b => !b.destroyed)).toEqual([])
    expect(made.length > 0).toBe(target === 'gateDetail')
  })

  it('wanted false before a submit: \'left\', nothing judged after, no batch more, every buffer destroyed', async () => {
    let asks = 0
    const { a, asked, alive } = await run(shotOf(40), {}, { wanted: () => ++asks <= 11 })
    expect([a.stage, a.verdict, a.words, a.decision, a.outputs]).toEqual(['left', 'repeat', 'no longer wanted', undefined, []])
    // Two allocations, four ranges and five submits pass. The sixth submit ends it.
    expect(asked.length).toBe(5)
    expect(alive).toEqual([])
  })

  it('cancels before encoding if the shot ceases to be wanted during display work', async () => {
    const r = recorder({ timestamps: true })
    let wanted = true
    const result = await attempt({ g: r.g, source: 'reference', table: new Float32Array(65536) }, shotOf(4), provider().frames, {
      wanted: () => wanted,
      pace: () => Promise.resolve().then(() => { wanted = false }),
    })
    expect([result.stage, result.words]).toEqual(['left', 'no longer wanted'])
    expect(r.calls.filter((x) => x.startsWith('submit ') || x.startsWith('  dispatchWorkgroups '))).toEqual([])
    expect(r.made.every((b) => b.destroyed)).toBe(true)
  })

  it('waits once per request when the player always returns a resolved promise', async () => {
    let waits = 0
    const { a, asked, alive } = await run(shotOf(4), {}, { pace: () => {
      if (++waits > 2) throw new Error('repeated wait')
      return Promise.resolve()
    } })
    expect([a.stage, waits, asked.length]).toEqual(['judged', 2, 2])
    expect(alive).toEqual([])
  })

  it('wanted false before a range: \'left\', and the range is not read', async () => {
    const { a, ranges, alive } = await run(shotOf(40), {}, { wanted: () => false })
    expect([a.stage, ranges]).toEqual(['left', []])
    expect(alive).toEqual([])
  })

  it('the player\'s word throws (a seek): \'left\' with its words', async () => {
    let n = 0
    const { a, asked, alive } = await run(shotOf(40), {}, { pace: () => { if (++n === 3) throw new Error('a seek'); return undefined } })
    expect([a.stage, a.words]).toEqual(['left', 'the player\'s word: a seek'])
    expect(asked.length).toBe(2)
    expect(alive).toEqual([])
  })
})

it('judges all eight moving tracks and the identity at both bracketing frames', async () => {
  const tracks = Array.from({ length: 8 }, (_, n) => pan(12, n + 1))
  const shot = shotOf(12, [...tracks, { model: 'identity', frames: 12, size: [H, W], support: 0.1 }])
  const { a, alive } = await run(shot, { engineJobs: true, readOf: () => ({ apart: 2e5 }) })
  expect(a.stage).toBe('judged')
  expect(a.outputs).toHaveLength(shot.instants.length)
  expect(alive).toEqual([])
})

describe('every error ends as \'failed\' with its words: never a verdict, never an error that escapes', () => {
  it('the card throws in a batch', async () => {
    const { a, alive } = await run(shotOf(40), { throwAt: [2, 'gate: the masks of output 0 of the batch covered 0 rows of 1080'] })
    expect([a.stage, a.verdict, a.words, a.why, a.decision, a.outputs]).toEqual(['failed', 'repeat', 'gate: the masks of output 0 of the batch covered 0 rows of 1080', 'not judged: gate: the masks of output 0 of the batch covered 0 rows of 1080', undefined, []])
    expect(alive).toEqual([])
  })

  it('the engine still rejects a supplied plan with more than 18 readings', async () => {
    const shot = shotOf(20, [pan(20), ...Array.from({ length: 9 }, () => still(20))])
    const { a, alive } = await run(shot, { engineJobs: true })
    expect([a.stage, a.words, a.decision]).toEqual(['failed', 'render: too many candidates or readings', undefined])
    expect(alive).toEqual([])
  })

  it('a card error the device\'s scopes caught, though the batches came back', async () => {
    const r = recorder()
    const m = madeUp(shotOf(20))
    let pops = 0
    ;(r.device as unknown as { popErrorScope: () => Promise<unknown> }).popErrorScope = async () => (++pops === 1 ? { message: 'Out of memory' } : null)
    const a = await attempt({ g: r.g, source: 'reference', table: new Float32Array(65536) }, shotOf(20), provider().frames, { make: m.make })
    expect([a.stage, a.words, a.decision]).toEqual(['failed', 'the card: Out of memory', undefined])
    expect(r.g.uncaptured).toEqual(['Out of memory'])
    expect(r.made.filter((x) => !x.destroyed)).toEqual([])
  })

  it('the device\'s scopes fail (a lost device): \'failed\', nothing escapes', async () => {
    const r = recorder()
    const m = madeUp(shotOf(20))
    ;(r.device as unknown as { popErrorScope: () => Promise<unknown> }).popErrorScope = async () => { throw new Error('the device was lost') }
    const a = await attempt({ g: r.g, source: 'reference', table: new Float32Array(65536) }, shotOf(20), provider().frames, { make: m.make })
    expect([a.stage, a.verdict, a.words, a.decision]).toEqual(['failed', 'repeat', 'the card: the device was lost', undefined])
    expect(r.made.filter((x) => !x.destroyed)).toEqual([])
  })

  it('a dragged call that gave no pair is refused (moved.ts would read it as (0, 0)), and a pair where no call closes', async () => {
    const shot = shotOf(40)
    const calls = [...new Set(callsOf(shot.instants.map((t) => nearest(t, shot.count))))]
    const missing = await run(shot, { noPair: [calls[3]!] })
    expect([missing.a.stage, missing.a.words, missing.a.decision]).toEqual(['failed', `gate: output ${calls[3]} (t ${shot.instants[calls[3]!]}): a dragged call closes there and the card gave no pair; it is never judged as (0, 0)`, undefined])
    expect(missing.alive).toEqual([])
    const stray = await run(shot, { strayPair: [calls[3]! + 1] })
    expect([stray.a.stage, stray.a.words]).toEqual(['failed', `gate: output ${calls[3]! + 1} (t ${shot.instants[calls[3]! + 1]}): the card gave a dragged pair where no call closes`])
    expect(stray.alive).toEqual([])
  })

  it('(the review of step 8a, note 1) a batch that gives no read, or a read more than it took: \'failed\', never a loop', async () => {
    const empty = await run(shotOf(40), { empty: 1 })
    expect([empty.a.stage, empty.a.verdict, empty.a.words]).toEqual(['failed', 'repeat', `gate: a batch of ${empty.asked[1]!.length} outputs gave 0`])
    expect([empty.asked.length, empty.alive]).toEqual([2, []])
    // (every output offered taken, and one more)
    const more = await run(shotOf(40), { take: Infinity, more: 0 })
    expect([more.a.stage, more.a.words]).toEqual(['failed', `gate: a batch of ${more.asked[0]!.length} outputs gave ${more.asked[0]!.length + 1}`])
    expect(more.alive).toEqual([])
  })

  it('(the review of step 8a, note 3) a card error in an attempt that was also left: \'failed\' with the card\'s words', async () => {
    const r = recorder()
    const m = madeUp(shotOf(20))
    ;(r.device as unknown as { popErrorScope: () => Promise<unknown> }).popErrorScope = async () => ({ message: 'Out of memory' })
    const a = await attempt({ g: r.g, source: 'reference', table: new Float32Array(65536) }, shotOf(20), provider().frames, { make: m.make, wanted: () => false })
    expect([a.stage, a.words]).toEqual(['failed', 'the card: Out of memory; Out of memory; Out of memory'])
    expect(r.made.filter((x) => !x.destroyed)).toEqual([])
  })

  it('the provider throws', async () => {
    const r = recorder()
    const m = madeUp(shotOf(20))
    const a = await attempt({ g: r.g, source: 'reference', table: new Float32Array(65536) }, shotOf(20), { range: async () => { throw new Error('the decoder closed') } }, { make: m.make })
    expect([a.stage, a.words]).toEqual(['failed', 'the decoder closed'])
    expect(r.made.filter((x) => !x.destroyed)).toEqual([])
  })

  it('a table of the wrong length: the engine refuses it before it makes anything', async () => {
    const r = recorder()
    const m = madeUp(shotOf(20))
    const a = await attempt({ g: r.g, source: 'reference', table: new Float32Array(16) }, shotOf(20), provider().frames, { make: m.make })
    expect([a.stage, a.words, r.made.length]).toEqual(['failed', 'render: the table of values has the wrong length', 0])
  })

  it('instants out of order, and a lead that is no track', async () => {
    const shot = shotOf(20)
    const back = await run({ ...shot, instants: [0.4, 0.2] })
    expect([back.a.stage, back.a.words, back.made]).toEqual(['failed', 'gate: the instants are not in order', 0])
    const none = await run({ ...shot, lead: 3 })
    expect([none.a.stage, none.a.words]).toEqual(['failed', 'gate: no track 3 to lead'])
    // no output: never 'moved' from no row at all
    const empty = await run({ ...shot, instants: [] })
    expect([empty.a.stage, empty.a.verdict, empty.a.words, empty.made]).toEqual(['failed', 'repeat', 'gate: a shot with no outputs', 0])
  })
})

describe('the tab\'s device', () => {
  it('(the review of step 8a, note 2) a \'tab\' device: the engine reads bytes, its colour set to the repair, the card given the repair', async () => {
    const r = recorder()
    const shot = shotOf(20)
    const m = madeUp(shot)
    const repair = repairOf({ format: 'I420', matrix: 'bt709' })
    const sources: string[] = [], colours: unknown[] = []
    const make: Make = {
      engine: async (g, source, table, slots) => {
        sources.push(source)
        const e = await engine(g, source, table, slots)
        const setColour = e.setColour
        e.setColour = (x) => { colours.push(x); setColour(x) }
        return e
      },
      card: m.make.card,
    }
    const p = provider()
    const a = await attempt({ g: r.g, source: 'tab', repair }, shot, p.frames, { make, stop: false })
    expect([a.stage, a.words]).toEqual(['judged', undefined])
    expect(sources).toEqual(['tab'])
    expect(colours).toEqual([repair])
    expect(m.made.map((o) => o?.repair)).toEqual([repair])
    expect(r.made.filter((x) => !x.destroyed)).toEqual([])
  })
})

// (the second review of step 8a, 4) what only the awaited submits an output would show on the card, which
// attempt.gpu.test.ts prints and holds nowhere
describe('what the attempt hands its card and engine', () => {
  for (const slots of [undefined, 8]) {
    it(`the caller's costs, the same object, and the engine's slots (${slots ?? 'the player\'s'})`, async () => {
      const r = recorder()
      const costs: Costs = { masks: { rows: H, ms: 0.4, seen: [0.4] } }
      const got: { costs?: Costs, slots: number }[] = []
      const make: Make = {
        engine,
        card: async (_g, e, opts) => {
          got.push({ costs: opts?.costs, slots: e.slots })
          throw new Error('made up: no card')
        },
      }
      const a = await attempt({ g: r.g, source: 'reference', table: new Float32Array(65536) }, shotOf(20), provider().frames, { make, costs, slots })
      expect([a.stage, a.words]).toEqual(['failed', 'made up: no card'])
      expect(got).toHaveLength(1)
      expect(got[0]!.costs).toBe(costs)
      expect(got[0]!.slots).toBe(slots ?? SLOTS)
      expect(r.made.filter((x) => !x.destroyed)).toEqual([])
    })
  }

  it('marks only the first live batch after each timed native upload', async () => {
    const shot = shotOf(53)
    const p = provider(), m = madeUp(shot)
    const joined: number[] = []
    const card: Make['card'] = async (g, e, opts) => {
      const c = await m.make.card(g, e, opts)
      const batch = c.batch
      c.batch = (jobs, uploading) => {
        if (uploading) joined.push(p.ranges.at(-1)![1])
        return batch(jobs, uploading)
      }
      return c
    }
    const d = { g: recorder({ timestamps: true }).g, source: 'reference' as const, table: new Float32Array(65536) }
    const result = await attempt(d, shot, p.frames, { make: { engine, card }, card: { readingsOnly: true }, stop: false })
    expect(result.stage).toBe('judged')
    expect(joined).toEqual(p.queued)
    expect(joined.length).toBeGreaterThan(1)
    expect(joined.length).toBeLessThan(m.asked.length)
  })

  it('each batch is offered every output whose frames the store holds, up to MOST_OUTPUTS', async () => {
    let most = 0
    for (const count of [9, 33, 40, 200]) {
      for (const px of [2, 40]) {
        const shot = shotOf(count, [pan(count, px)])
        const moved = { tracks: shot.tracks, lead: 0, tau: shot.tau, curves: shot.tracks.map((t) => curveOf(t)), count }
        const m = madeUp(shot, { take: Infinity })
        const p = provider()
        // the frames read when each batch is asked: the store holds [L - LAYERS, L)
        const read: number[] = []
        const card: Make['card'] = async (g, e, opts) => {
          const c = await m.make.card(g, e, opts)
          const batch = c.batch
          c.batch = (jobs) => {
            read.push(p.ranges.at(-1)![1])
            return batch(jobs)
          }
          return c
        }
        const a = await attempt({ g: recorder({ timestamps: true }).g, source: 'reference', table: new Float32Array(65536) }, shot, p.frames, { make: { engine, card }, stop: false })
        expect([a.stage, a.words]).toEqual(['judged', undefined])
        expect(p.queued).toEqual([...new Set(read)])
        m.asked.forEach((offered, i) => {
          const next = offered.at(-1)! + 1, L = read[i]!
          most = Math.max(most, offered.length)
          if (offered.length === MOST_OUTPUTS || next === shot.instants.length) return
          const [lo, hi] = framesOf(planOf(moved, shot.instants[next]!), count)
          expect(hi >= L || lo < L - LAYERS).toBe(true)
        })
      }
    }
    // the store's 32 layers hold 52 outputs at 2.5 a frame, under MOST_OUTPUTS: the window bounds every batch here
    expect(most).toBe(52)
  })
})

describe('the card\'s own code on the made-up device', () => {
  it('the gate\'s card refuses the results no pass wrote: \'failed\' with its words; the bytes are the engine\'s and the card\'s; every buffer, texture and query set destroyed', async () => {
    const r = recorder({ timestamps: true, rate: () => 1 })
    let sets = 0, setsDestroyed = 0
    const createQuerySet = r.device.createQuerySet
    ;(r.device as unknown as { createQuerySet: (d: GPUQuerySetDescriptor) => unknown }).createQuerySet = (d) => {
      const q = createQuerySet(d)
      sets++
      const destroy = q.destroy
      q.destroy = () => { setsDestroyed++; destroy() }
      return q
    }
    const shot = shotOf(20)
    let bytes = 0
    const make: Make = {
      engine: async (...x) => { const e = await engine(...x); bytes += e.bytes; return e },
      card: async (...x) => { const c = await gateOn(...x); return c },
    }
    const a = await attempt({ g: r.g, source: 'reference', table: new Float32Array(65536) }, shot, provider().frames, { make })
    expect([a.stage, a.words, a.decision]).toEqual(['failed', 'gate: the masks of output 0 of the batch covered 0 rows of 1080', undefined])
    // the store's texture and the engine's buffers, then the card's
    expect(a.cost.engineBytes).toBe(bytes)
    expect(a.cost.bytes).toBe(a.cost.engineBytes + a.cost.cardBytes)
    expect(a.cost.cardBytes).toBeGreaterThan(38_750_272)
    expect(r.made.filter((x) => !x.destroyed)).toEqual([])
    expect([sets, setsDestroyed]).toEqual([1, 1])
  })

  it('a failed seam pipeline leaves no card buffers and can be compiled again on the same device', async () => {
    const r = recorder({ timestamps: true, rate: () => 1 })
    const compile = r.device.createComputePipelineAsync
    let tries = 0
    r.device.createComputePipelineAsync = async (d) => {
      if (d.label === 'seamRefine' && ++tries === 1) throw new Error('cannot make the seam pipeline')
      return await compile(d)
    }
    const device = { g: r.g, source: 'reference' as const, table: new Float32Array(65536) }
    const judge = () => attempt(device, shotOf(20), provider().frames, { fill: 'own', policy: DEFAULT })
    const failed = await judge()
    expect([failed.stage, failed.words, failed.verdict]).toEqual(['failed', 'cannot make the seam pipeline', 'repeat'])
    expect(r.made.filter((x) => !x.destroyed)).toEqual([])
    const retry = await judge()
    expect([tries, retry.words]).toEqual([2, 'gate: the masks of output 0 of the batch covered 0 rows of 1080'])
    expect(r.made.filter((x) => !x.destroyed)).toEqual([])
  })

  it('a batch\'s map rejected (a lost device): \'failed\' with its words, the staging destroyed too', async () => {
    const r = recorder({ timestamps: true, rate: () => 1 })
    const createBuffer = r.device.createBuffer
    ;(r.device as unknown as { createBuffer: (d: GPUBufferDescriptor) => unknown }).createBuffer = (d) => {
      const b = createBuffer(d) as unknown as { mapAsync: () => Promise<void> }
      if (d.usage & GPUBufferUsage.MAP_READ) b.mapAsync = async () => { throw new Error('the device was lost') }
      return b
    }
    const make: Make = { engine, card: gateOn }
    const a = await attempt({ g: r.g, source: 'reference', table: new Float32Array(65536) }, shotOf(20), provider().frames, { make })
    expect([a.stage, a.words]).toEqual(['failed', 'the device was lost'])
    expect(r.made.filter((x) => !x.destroyed)).toEqual([])
  })

  it('the engine\'s store: LAYERS layers', () => {
    expect([LAYERS, RANGE]).toEqual([32, 8])
  })
})

// (slice 6, the policy) judged by a policy (src/gate/policy.ts): every output scored, the decision decide's, the held
// outputs carried; the stop only where a 'shot' check fired and that stop is final; a dragged pair's fault held
describe('judged by a policy', () => {
  const shot = shotOf(40)
  const s = 37
  const moving = (k: number) => ({ apart: 2e5, ...blobAt(s)(k) })
  const words = `a patch of ${BLOB} made up pixels in a 15 px window of this output, over 100`

  it('a filled piece reaches the policy and an absent measurement fails the attempt', async () => {
    const piece = { m: 14, side: 0 as const, start: 0, depth: 8, mismatch: 50, reading: null, searched: false }
    const readOf = (k: number) => ({ apart: 2e5, pieces: k === s ? [piece] : [] })
    const { a } = await run(shot, { readOf }, { policy: DEFAULT, fill: 'own' })
    expect(a.held!.map((h) => [h.k, h.check])).toEqual([[s, 'edge']])
    expect(a.held![0]!.why).toContain('at the left edge, 8 px deep')
    const missing = await run(shot, { readOf: () => ({ pieces: undefined }) }, { policy: DEFAULT, fill: 'own' })
    expect([missing.a.stage, missing.a.words]).toEqual(['failed', 'gate: output 0 has no seam reading'])
  })

  it('the measured block reaches the edge policy on whole and intermediate outputs only in own fill', async () => {
    const readOf = (k: number) => ({ apart: 2e5, bare: [75, 157, k === 0 || k === s ? 8 : 7] as const })
    const { a } = await run(shot, { readOf }, { policy: DEFAULT, fill: 'own' })
    const why = "75 pixels in a 15 px square at the frame's edge (157 in all, 8 px deep) that no frame of the shot shows, in one output, over 15"
    expect(a.held!.map((h) => [h.k, h.check, h.why])).toEqual([[0, 'edge', why], [s, 'edge', why]])
    expect(a.outputs[s]!.read.bare).toEqual([75, 157, 8])
    const legacy = await run(shot, { readOf }, { policy: DEFAULT })
    expect(legacy.a.held).toEqual([])
  })

  it('DEFAULT: every output scored whatever the rows say; the blob\'s output held with its words and its row; moved', async () => {
    const { a, asked, alive } = await run(shot, { readOf: moving }, { policy: DEFAULT })
    expect([a.stage, a.verdict, a.why, a.stop]).toEqual(['judged', 'moved', 'moved', undefined])
    expect(asked.at(-1)!.at(-1)).toBe(shot.instants.length - 1)
    expect(a.outputs.map((o) => o.k)).toEqual(shot.instants.map((_, k) => k))
    expect(a.held!.map((h) => [h.k, h.t, h.check, h.why])).toEqual([[s, shot.instants[s], 'blob', words]])
    const o = a.outputs[s]!
    expect([o.held, o.row!.t, o.row!.blob]).toEqual([{ check: 'blob', why: words }, shot.instants[s], BLOB])
    // every other output between source frames shown, with its row; the held one is not among the decision's rows
    expect(a.decision!.rows.map((r) => r.t)).toEqual(a.outputs.filter((x) => x.row && !x.held).map((x) => x.t))
    expect(alive).toEqual([])
  })

  it('TODAY: the attempt without a policy, batch for batch', async () => {
    const plain = await run(shot, { readOf: moving })
    const today = await run(shot, { readOf: moving }, { policy: TODAY })
    expect(today.asked).toEqual(plain.asked)
    expect([today.a.verdict, today.a.why, today.a.stop, today.a.held]).toEqual([plain.a.verdict, plain.a.why, plain.a.stop, []])
    expect(today.a.outputs.map((o) => [o.k, o.t, o.row, o.held])).toEqual(plain.a.outputs.map((o) => [o.k, o.t, o.row, undefined]))
    const { verdict, why, lines, stop, rows, scores } = today.a.decision!
    expect({ verdict, why, lines, stop, rows, scores }).toEqual(plain.a.decision)
  })

  it('a \'shot\' check whose stop is final (dragged not skip): no batch after the one that holds it', async () => {
    const { a, asked, alive } = await run(shot, { readOf: moving }, { policy: { ...DEFAULT, blob: 'shot', dragged: 'keep' } })
    expect([a.verdict, a.why, a.decision!.lines]).toEqual(['repeat', `refused: ${PATCHES[0]!.says(BLOB)}`, [`moved ruled out: ${PATCHES[0]!.says(BLOB)}`]])
    expect(asked.map((b) => b[0])).toEqual([0, 5, 10, 15, 20, 25, 30, 35])
    expect(a.outputs.map((o) => o.k)).toEqual(Array.from({ length: s + 1 }, (_, k) => k))
    expect(a.stop).toMatchObject({ k: s, t: shot.instants[s] })
    expect(alive).toEqual([])
  })

  it('a \'shot\' check with dragged at skip: every batch sent, the same refusal from the whole attempt', async () => {
    const { a, asked } = await run(shot, { readOf: moving }, { policy: { ...DEFAULT, blob: 'shot' } })
    expect(asked.at(-1)!.at(-1)).toBe(shot.instants.length - 1)
    expect([a.verdict, a.why, a.stop!.k]).toEqual(['repeat', `refused: ${PATCHES[0]!.says(BLOB)}`, s])
    expect(a.outputs.map((o) => o.k)).toEqual(Array.from({ length: s + 1 }, (_, k) => k))
  })

  it('stop: false: every output, the decision of the whole', async () => {
    const { a, asked } = await run(shot, { readOf: moving }, { policy: { ...DEFAULT, blob: 'shot', dragged: 'keep' }, stop: false })
    expect(asked.at(-1)!.at(-1)).toBe(shot.instants.length - 1)
    expect(a.outputs.length).toBe(shot.instants.length)
    expect([a.verdict, a.stop!.k, a.unstopped]).toEqual(['repeat', s, undefined])
  })

  it('a whole instant over which a graphic could not be kept in place: held as its fault, over 16 pixels in a window', async () => {
    const instants = Array.from({ length: 100 }, (_, k) => 2 * k / 5)
    // output 5 lies at t = 2
    const doubted = (n: number, policy = DEFAULT, at = 5) => run({ ...shotOf(40), instants }, { readOf: (k) => ({ apart: 2e5, ...(k === at && { doubtMost: n }) }) }, { policy })
    const { a } = await doubted(17)
    expect(a.verdict).toBe('moved')
    expect(a.held!.map((h) => [h.k, h.t, h.check, h.why])).toEqual([[5, 2, 'fault', 'a moving picture torn at its edge: 17 pixels that no other frame shows, in one window of a whole instant, over 16']])
    expect((await doubted(16)).a.held).toEqual([])
    // an output between two source frames has a row for that
    expect((await doubted(17, DEFAULT, 6)).a.held!.map((h) => [h.k, h.check])).toEqual([[6, 'torn']])
    // a policy that holds nothing judges the shot as before
    expect((await doubted(17, TODAY)).a).toMatchObject({ stage: 'judged', held: [] })
  })

  it('(the review of step 8a, note 4) a dragged pair missing or stray: held as that output\'s fault, the shot judged; under TODAY failed as before', async () => {
    const calls = [...new Set(callsOf(shot.instants.map((t) => nearest(t, shot.count))))]
    const missing = await run(shot, { readOf: moving, noPair: [calls[3]!] }, { policy: DEFAULT })
    const says = `gate: output ${calls[3]} (t ${shot.instants[calls[3]!]}): a dragged call closes there and the card gave no pair; it is never judged as (0, 0)`
    expect([missing.a.stage, missing.a.verdict]).toEqual(['judged', 'moved'])
    expect(missing.a.held!.map((h) => [h.k, h.check, h.why])).toEqual([[calls[3], 'fault', says], [s, 'blob', words]])
    expect(missing.a.outputs[calls[3]!]!.fault).toBe(says)
    // its pair is not read: 7 judged a call, one call fewer
    expect(missing.a.decision!.scores.judged).toBe(7 * (calls.length - 1))
    const stray = await run(shot, { readOf: moving, strayPair: [calls[3]! + 1] }, { policy: DEFAULT })
    expect(stray.a.held!.map((h) => [h.k, h.check, h.why])).toEqual([[calls[3]! + 1, 'fault', `gate: output ${calls[3]! + 1} (t ${shot.instants[calls[3]! + 1]}): the card gave a dragged pair where no call closes`], [s, 'blob', words]])
    expect(stray.a.decision!.scores.judged).toBe(7 * calls.length)
    const today = await run(shot, { readOf: moving, noPair: [calls[3]!] }, { policy: TODAY })
    expect([today.a.stage, today.a.words]).toEqual(['failed', says])
    expect(today.alive).toEqual([])
  })

  it('(the review of step 8a, note 5) outputs but no row: moved, as the reference (each output is its source frame)', async () => {
    const one = { ...shotOf(2), instants: [0] }
    const { a } = await run(one, {}, { policy: DEFAULT })
    expect([a.stage, a.verdict, a.decision!.rows, a.held]).toEqual(['judged', 'moved', [], []])
  })
})

// (slice 6, step 8b) the bytes an attempt will allocate, from the sizes alone, asked before anything is made (the
// analyst makes room for them): the engine's as the engine counts them, the card's as card.test.ts holds them, the
// proofs where the card makes one (carriedAt of the outputs' own plans)
describe('(step 8b) the bytes of an attempt before it runs', () => {
  for (const source of ['reference', 'tab'] as const) {
    for (const slots of [8, 32]) {
      it(`the engine's: ${source}, ${slots} slots`, async () => {
        const e = await engine(recorder().g, source, source === 'reference' ? new Float32Array(65536) : undefined, slots)
        expect(engineBytes(source, slots)).toBe(e.bytes)
      })
    }
  }

  it.for([false, true])('counts reusable live reads and borrowed reversal storage with and without timestamps %s', (timestamps) => {
    const device = { g: recorder({ timestamps }).g, source: 'reference' as const }
    const shot = shotOf(20, [pan(20, 2)])
    const live = attemptBytes(device, shot, { card: { readingsOnly: true } })
    // The renderer already owns the spectra and surfaces. Two additional rows need only their block tops.
    const saved = GROUP * (2 * SPECTRUM_BYTES + SURFACE_BYTES - 2 * 256 * 3 * 8)
    expect(live.bytes - attemptBytes(device, shot).bytes).toBe(resultsSize() + (timestamps ? 256 + 16 * PIECES : 0) - saved)
    const edge = attemptBytes(device, shot, { fill: 'own', card: { readingsOnly: true } })
    expect(edge.bytes - attemptBytes(device, shot, { fill: 'own' }).bytes).toBe(65536 + (timestamps ? 256 : 0) - saved)
  })

  const proofsOf = (shot: MovedShot) => {
    const moved = { tracks: shot.tracks, lead: shot.lead, tau: shot.tau, curves: shot.tracks.map((t) => curveOf(t)), count: shot.count }
    return new Set(shot.instants.flatMap((t) => { const p = planOf(moved, t); return carriedAt({ tracks: shot.tracks, count: shot.count }, p) ? [p.n] : [] })).size
  }
  const kinds: [string, MovedShot, { moving: number, others: number }][] = [
    ['a still lead', shotOf(20, [still(20)]), { moving: 0, others: 0 }],
    ['a pan of 2 px a frame', shotOf(20, [pan(20, 2)]), { moving: 1, others: 0 }],
    ['a pan of 40 px a frame', shotOf(20, [pan(20, 40)]), { moving: 1, others: 0 }],
    ['two moving tracks, the second leading', { ...shotOf(30, [pan(30, 2), pan(30, 12)]), lead: 1 }, { moving: 2, others: 1 }],
    ['a pan of 12 px a frame and a still track', shotOf(9, [pan(9, 12), still(9)]), { moving: 1, others: 0 }],
    // held on threes, 30 px a step: its curve between knots, so at a whole instant its sample is not frame n's own
    ['a pan held on threes, 30 px a step', shotOf(24, [{ ...pan(24), matrices: Float64Array.from({ length: 9 * 24 }, (_, i) => (i % 9 === 2 ? 30 * Math.floor(Math.floor(i / 9) / 3) : [0, 4, 8].includes(i % 9) ? 1 : 0)) }]), { moving: 1, others: 0 }],
  ]
  for (const [name, shot, want] of kinds) {
    it(`the shot's kind, its proofs those the card makes: ${name}`, () => {
      const k = kindOf(shot)
      expect({ moving: k.moving, others: k.others }).toEqual(want)
      expect(k.proofs).toBe(proofsOf(shot))
    })
    it(`the bytes: the engine's and the card's of that kind: ${name}`, () => {
      const g = recorder({ timestamps: true }).g
      for (const source of ['reference', 'tab'] as const) {
        const k = kindOf(shot)
        const b = attemptBytes({ g, source }, shot, { slots: 8 })
        expect(b.engineBytes).toBe(engineBytes(source, 8))
        expect(b.cardBytes).toBe(cardBytes({ timestamps: true, moving: k.moving, ...(k.proofs && { proof: { tab: source === 'tab', others: k.others } }) }))
        expect(b.bytes).toBe(b.engineBytes + b.cardBytes)
        expect(attemptBytes({ g, source }, shot, { card: { proofs: false } }).cardBytes).toBe(cardBytes({ timestamps: true, moving: k.moving }))
      }
    })
  }
  it('the kinds above hold a shot with proofs and shots without', () => {
    expect(kinds.map(([, s]) => kindOf(s).proofs > 0)).toEqual([false, false, true, true, true, true])
  })

  // (the review of 8b, 6) the estimate EQUAL to what a judged attempt reports, end to end, with the card's own code on
  // the made-up device: before each batch the results the card checks are written as its passes would leave them (every
  // output's passes whole, its frame's own where the card prepares it, as card.ts `batch` decides: a frame other than
  // the last one prepared; every proof and every call whole), so every batch runs, every proof is made
  const judgedOn = async (source: 'reference' | 'tab', shot: MovedShot, fill?: Options['fill']) => {
    const r = recorder({ timestamps: true, rate: () => 1 })
    const made: { size: number, getMappedRange: () => ArrayBuffer }[] = []
    const create = r.device.createBuffer
    ;(r.device as unknown as { createBuffer: (x: GPUBufferDescriptor) => unknown }).createBuffer = (x) => {
      const b = create(x)
      made.push(b as unknown as typeof made[number])
      return b
    }
    const card: Make['card'] = async (g, e, opts) => {
      const from = made.length
      const c = await gateOn(g, e, opts)
      const words = new Uint32Array(made.slice(from).find((b) => b.size === resultsSize(opts?.seam !== undefined))!.getMappedRange())
      let last: number | undefined
      const batch = c.batch
      c.batch = async (jobs) => {
        words.fill(0)
        let was = last
        jobs.slice(0, MOST_OUTPUTS).forEach((j, k) => {
          const n = (j.base ?? 0) + j.plan.n
          words.set([H, H, H, H, ...(n !== was ? [H, H, H] : [0, 0, 0])], k * RESULT_WORDS + DONE)
          words[k * RESULT_WORDS + DETAIL] = DETAIL_ROWS
          words[k * RESULT_WORDS + BLOCK_DONE] = H
          was = n
        })
        for (let j = 0; j < MOST_HOLDS; j++) words.set([H, 0, H, 0, H, H, H, 0, 0, 0, 0, 3, 0, 0, 0, 3], holdWordsAt(j))
        for (let q = 0; q < MOST_CALLS; q++) CALL_PASSES.forEach((p, i) => { words[callWordsAt(q) + i] = CALL_RAN[p] })
        const got = await batch(jobs)
        last = (jobs[got.length - 1]!.base ?? 0) + jobs[got.length - 1]!.plan.n
        return got
      }
      return c
    }
    const d = source === 'reference' ? { g: r.g, source, table: new Float32Array(65536) } : { g: r.g, source, repair: repairOf({ format: 'NV12', matrix: 'bt709' }) }
    const frames: Frames = { range: async (from, to, store) => {
      for (let m = from; m < to; m++) store.put(m, source === 'tab' ? new Uint8Array(32) : new Uint16Array(32))
      return undefined
    } }
    const a = await attempt(d, shot, frames, { make: { engine, card }, policy: DEFAULT, fill })
    return { a, d, alive: r.made.filter((x) => !x.destroyed) }
  }
  for (const [name, shot] of kinds) {
    for (const source of ['reference', 'tab'] as const) {
      it(`judged with the card's own code, the bytes reported are those estimated: ${name}, ${source}`, async () => {
        const { a, d, alive } = await judgedOn(source, shot)
        expect([a.stage, a.outputs.length]).toEqual(['judged', shot.instants.length])
        // every proof the shot's kind counts was made
        expect(a.cost.proofs).toBe(kindOf(shot).proofs)
        const est = attemptBytes(d, shot)
        expect([a.cost.bytes, a.cost.engineBytes, a.cost.cardBytes]).toEqual([est.bytes, est.engineBytes, est.cardBytes])
        expect(alive).toEqual([])
      })
    }
  }

  it('at 120 pictures a second: the first output of each drawing after the first closes a call, and the estimate has room for two more details', async () => {
    const slow = shotOf(20, [pan(20, 12)]), fast = { ...slow, instants: Array.from({ length: 100 }, (_, k) => (k - 2) / 5) }
    const { a, d, alive } = await judgedOn('tab', fast)
    expect([a.stage, a.outputs.length]).toEqual(['judged', 100])
    expect(a.outputs.flatMap((o) => o.drag ? [o.k] : [])).toEqual(Array.from({ length: 19 }, (_, n) => 5 * n + 5))
    const estimate = attemptBytes(d, fast)
    expect(a.cost.bytes).toBe(estimate.bytes)
    expect(estimate.bytes - attemptBytes(d, slow).bytes).toBe(2 * W * DETAIL_ROWS * 4)
    expect(alive).toEqual([])
    // The film's first drawing has three outputs, too few to look back over, and no pair is missed there.
    const opening = await judgedOn('tab', { ...slow, instants: Array.from({ length: 98 }, (_, k) => k / 5) })
    expect(opening.a.stage).toBe('judged')
    expect(opening.a.outputs.flatMap((o) => o.drag ? [o.k] : [])).toEqual(Array.from({ length: 18 }, (_, n) => 5 * n + 8))
    expect(opening.a.outputs.filter((o) => o.fault)).toEqual([])
  })

  it.for([0, 1, 2, 101, 26949])('also measures the exact 60-grid reversals from source frame %i without changing the 120 checks', async (from) => {
    const fast = stepAt(120), slow = stepAt(60)
    const { first, outputs } = outputsIn(from, from + 7, from + 8, fast)
    const instants = instantsOf(from, first, outputs, fast)
    const shot = { ...shotOf(8, [pan(8, 12)]), instants, firstOutput: first }
    const { a, alive } = await judgedOn('tab', shot)
    expect(a.stage).toBe('judged')
    const source = instants.map((t) => nearest(t, 8))
    const ordinary = callsOf(source, 2)
    const even = outputsIn(from, from + 7, from + 8, slow)
    const standard = callsOf(instantsOf(from, even.first, even.outputs, slow).map((t) => nearest(t, 8)))
      .map((k) => (k + even.first) * 2 - first)
    expect(standard).toHaveLength(7)
    expect(a.outputs.flatMap((o) => o.drag ? [o.k] : [])).toEqual(ordinary)
    const union = [...new Set([...ordinary, ...standard])].sort((a, b) => a - b)
    expect(a.outputs.flatMap((o) => o.read.drag ? [o.k] : [])).toEqual(union)
    expect(a.outputs.some((o) => o.fault)).toBe(false)
    expect(alive).toEqual([])
  })

  // The film's first drawing has a single output at 48, so the change after it is not read.
  it.for([{ rate: 48, opening: 3 }, { rate: 36, opening: 2 }] as const)('at $rate pictures a second: the first output of each drawing closes a call, as far as the one before has two', async ({ rate, opening }) => {
    const step = checkedAt(stepAt(rate)), [, q] = step
    for (const from of [24, 0]) {
      const { first, outputs } = outputsIn(from, from + 19, Infinity, step)
      const shot = { ...shotOf(20, [pan(20, 12)]), instants: instantsOf(from, first, outputs, step) }
      const { a, d, alive } = await judgedOn('tab', shot)
      expect([a.stage, a.outputs.length, outputs]).toEqual(['judged', outputs, from ? 20 * q : 20 * q - 1])
      const calls = a.outputs.flatMap((o) => o.drag ? [o.k] : []), start = from ? q : opening
      expect(calls).toEqual(Array.from({ length: Math.ceil((outputs - start) / q) }, (_, n) => q * n + start))
      expect(a.outputs.filter((o) => o.fault)).toEqual([])
      expect(a.cost.bytes).toBe(attemptBytes(d, shot).bytes)
      expect(alive).toEqual([])
    }
  })

  it('an own-fill tab attempt includes the seam in its estimate before allocating the card', async () => {
    const shot = kinds[2]![1]
    const { a, d, alive } = await judgedOn('tab', shot, 'own')
    const estimate = attemptBytes(d, shot, { fill: 'own' })
    expect([a.stage, a.outputs.length]).toEqual(['judged', shot.instants.length])
    expect(a.outputs.every((o) => o.read.pieces?.length === 0)).toBe(true)
    expect(a.cost.bytes).toBe(estimate.bytes)
    expect(a.cost.bytes - attemptBytes(d, shot).bytes).toBe(resultsSize(true) - resultsSize(false) + bandsSize)
    expect(alive).toEqual([])
  })

  it('a range the provider gave up once the attempt was no longer wanted: \'left\', not unreadable; still wanted: unreadable', async () => {
    let want = true
    const frames: Frames = { range: async (from, to, store) => {
      if (from === 16) { want = false; return 'given up while its frames were read' }
      for (let m = from; m < to; m++) store.put(m, new Uint16Array(32))
      return undefined
    } }
    const r = recorder()
    const m = madeUp(shotOf(40))
    const a = await attempt({ g: r.g, source: 'reference', table: new Float32Array(65536) }, shotOf(40), frames, { make: m.make, wanted: () => want })
    expect([a.stage, a.words]).toEqual(['left', 'no longer wanted'])
    expect(r.made.filter((x) => !x.destroyed)).toEqual([])
  })

  it('an attempt reports the engine\'s bytes the estimate gave', async () => {
    const shot = shotOf(20)
    const { a, r } = await run(shot)
    expect(a.cost.engineBytes).toBe(attemptBytes({ g: r.g, source: 'reference' }, shot).engineBytes)
  })
})
