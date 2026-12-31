import { describe, expect, it, vi } from 'vite-plus/test'

import type { Judged, TrackOps } from '../../src/link/solve.ts'
import type { Matrix } from '../../src/seeds/host.ts'

import { storage } from '../../src/device.ts'
import { cardOn, matrixWords } from '../../src/link/card.ts'
import { finer } from '../../src/link/chains.ts'
import { alignmentTimes } from '../../src/link/measure.ts'
import { motionsOf, solveOf, zoomedOf } from '../../src/link/solve.ts'
import { tracksOn } from '../../src/link/tracks.ts'
import { IDENTITY_MATRIX, shift, translation } from '../../src/seeds/host.ts'
import { queuedMs, recorder, selectedPoints } from '../render/recorder.ts'

const cells = () => new Float32Array(32400)
const bytesOf = (b: GPUBuffer) => new Float32Array((b as unknown as { getMappedRange: () => ArrayBuffer }).getMappedRange())

/** The tracks on a recording card that is known to be quick. */
const quick = async (known = { votes: 3, quarters: 3, price: 0.1 }, rate = () => 10) => {
  const r = recorder({ timestamps: true, rate })
  selectedPoints(r, 131071)
  const frames = Array.from({ length: 24 }, () => storage(r.g.device, 16))
  const card = await cardOn(r.g, frames, 0.02, cells)
  const region = card.put(cells()), other = card.put(cells())
  for (let i = 0; i < known.votes; i++) await card.ask(0, region, [{ seen: region, base: null, ms: [IDENTITY_MATRIX] }])
  const times = alignmentTimes()
  for (let i = 0; i < known.quarters; i++) times.packer.seen(1, 0.1, true)
  if (known.price) {
    for (const w of [960, 1920]) times.levels.set(w, { prep: 0.1, step: 0.1, quarter: 0.1 })
    times.flight.landed([{ n: 2, sum: 10 }], [10 * known.price])
  }
  const tr = await tracksOn(r.g, card, frames, (q) => frames[q]!, 0.02, undefined, times)
  const submits = () => r.calls.filter((c) => c.startsWith('submit')).length
  const end = () => {
    tr.destroy()
    card.destroy()
    for (const b of frames) b.destroy()
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  }
  return { r, card, tr, region, other, frames, submits, end }
}

it('requires valid pictures, regions and converted matrices for every omitted check', async () => {
  const { tr, region, end, submits } = await quick()
  const job = { q: 1, region, m: translation(1, 2) }
  const before = submits()
  expect(tr.canSkipSample([job])).toBe(true)
  for (const bad of [{ q: 23 }, { region: -1 }, { m: translation(NaN, 0) }, { m: translation(0, Infinity) }]) {
    expect(tr.canSkipSample([job, { ...job, ...bad }])).toBe(false)
  }
  // Every input word fits, but a positive quarter pixel can overflow.
  const m = [3e38, 0, 0, 0, 1, 0, 3e38, 0, 1]
  expect(matrixWords(m).every(Number.isFinite)).toBe(true)
  expect(tr.canSkipSample([{ ...job, m }])).toBe(false)
  expect(submits()).toBe(before)
  end()
})

it('submits carried regions before the first alignment without a texture read on a complete move', async () => {
  const { r, card, tr, region, end } = await quick()
  const keys = Array.from({ length: 6 }, (_, q) => q)
  const chain = {
    states: new Map(keys.map(q => [q, 'move' as const])),
    picks: new Map(keys.map(q => [q, 1])), regions: new Map(keys.map(q => [q, region])),
  }
  const pairs = keys.map(() => ({ matrices: [IDENTITY_MATRIX, translation(8, 0)], models: ['identity', 'translation'], supports: [0, 0.1] }))
  const initial = card.stats.asks
  using take = vi.spyOn(card, 'take')
  using submit = vi.spyOn(r.device.queue, 'submit')
  const result = await solveOf({ ...tr.ops, canSkipSample: tr.canSkipSample }, pairs, chain, 2, 13, [])
  expect(result.todo).toHaveLength(12 + 11 + 9)
  expect(card.stats.asks).toBe(initial)
  const carried = take.mock.results[0]!.value.buffers
  expect(carried).toHaveLength(1)
  const first = submit.mock.calls[0]![0]
  expect(first).toHaveLength(2)
  expect(first[0]).toBe(carried[0])
  expect(r.stale).toEqual([])
  expect(card.take().buffers).toEqual([])
  end()
})

describe('a step measured in one read', () => {
  const init = translation(6.5, -2), expected = shift(init), half = translation(3.3125, -1.125), measured = translation(6.75, -2.25)
  const start = finer(half, 2)
  const others = [Array.from({ length: 24 }, () => IDENTITY_MATRIX)]
  /** `quick`, with the words the card would have made of that step. */
  const judged = async () => {
    const all = await quick()
    const states = bytesOf(all.tr.align.states)
    states.set(matrixWords(half), 0)
    states.set(matrixWords(measured), 256)
    states.set(matrixWords(start), 512)
    // the identity, then twice a base and the motion
    bytesOf(all.card.matsBuffer).set(matrixWords(measured), 2 * 18)
    const step: Judged<number> = { q: 3, region: all.region, init, expected, refine: true, model: 'translation', wide: all.other, others }
    const { ops } = all.tr
    return { ...all, step, ops, judge: () => ops.judge!(step) }
  }

  it('answers the questions of that step and asks the card for nothing more', async () => {
    const { r, ops, step: { q, region, wide }, judge, submits, end } = await judged()
    const before = submits()
    await judge()
    expect(submits() - before).toBe(1)
    expect(await ops.refined([{ q, region, m: init }], 'translation')).toEqual([start])
    expect(await ops.measure([{ q, span: 1, init: start, region }], 'translation')).toEqual([measured])
    expect(await ops.votes!([{ q, region, m: measured, base: null }, { q, region, m: measured, base: [...init] }], 1)).toHaveLength(2)
    expect(await ops.vote(q, region, measured, null)).toHaveLength(4)
    // nothing is free in the recording card's mask
    expect(await ops.search(q, init, wide, others, 'translation')).toBeNull()
    expect(r.made.filter((b) => b.bytes === 480 * 270 * 4)).toEqual([])
    expect(submits() - before).toBe(1)
    end()
  })

  it('shares the staging buffer and reads only the votes and matrices needed by each step', async () => {
    const { r, card, ops, step, end } = await judged()
    const totals = r.calls.find((l) => l.startsWith('createComputePipelineAsync ') && l.includes(' total '))?.split(' ')[1]
    expect(totals).toBeDefined()
    const vote = r.calls.find((l) => l.startsWith('createComputePipelineAsync ') && l.includes(' votePair '))?.split(' ')[1]
    expect(vote).toBeDefined()
    const buffers: GPUBuffer[] = []
    const flush = card.flush
    card.flush = (reads, spare) => {
      if (spare) buffers.push(spare)
      return flush(reads, spare)
    }
    const from = r.calls.length
    for (const refine of [true, false, true]) {
      const before = card.stats.readBytes
      await ops.judge!({ ...step, refine })
      expect(card.stats.readBytes - before).toBe((refine ? 4 : 2) * 72 + 2 * 64 + 64800 + 16)
    }
    expect(r.calls.slice(from)).not.toContain(`  setPipeline ${totals}`)
    expect(r.calls.slice(from).filter((line) => line === `  setPipeline ${vote}`)).toHaveLength(3)
    expect(buffers).toHaveLength(3)
    expect(new Set(buffers).size).toBe(1)
    end()
  })

  const next = (m: Matrix) => { const u = new Uint32Array(Float32Array.from(m).buffer); u[2]!++; return [...m.slice(0, 2), new Float32Array(u.buffer)[2]!, ...m.slice(3)] }
  it.for<[string, (ops: TrackOps<number>, step: Judged<number>, other: number) => Promise<unknown>]>([
    ['a start one digit off', (ops, { q, region }) => ops.measure([{ q, span: 1, init: next(start), region }], 'translation')],
    ['a start with the other zero', (ops, { q, region }) => ops.measure([{ q, span: 1, init: [1, -0, ...start.slice(2)], region }], 'translation')],
    ['another pair', (ops, { region }) => ops.measure([{ q: 4, span: 1, init: start, region }], 'translation')],
    ['a longer step', (ops, { q, region }) => ops.measure([{ q, span: 2, init: start, region }], 'translation')],
    ['another model', (ops, { q, region }) => ops.measure([{ q, span: 1, init: start, region }], 'similarity')],
    ['another region', (ops, { q }, other) => ops.measure([{ q, span: 1, init: start, region: other }], 'translation')],
    ['two motions together', (ops, { q, region }) => ops.measure([start, start].map((init) => ({ q, span: 1, init, region })), 'translation')],
    ['another motion to refine', (ops, { q, region }) => ops.refined([{ q, region, m: next(init) }], 'translation')],
    ['a refined motion of another model', (ops, { q, region }) => ops.refined([{ q, region, m: init }], 'similarity')],
    ['another motion to vote on', (ops, { q, region }) => ops.vote(q, region, next(measured), null)],
    ['a vote against another base', (ops, { q, region }) => ops.vote(q, region, measured, next(init))],
    ['a vote on another region', (ops, { q }, other) => ops.vote(q, other, measured, null)],
    ['a vote on another pair', (ops, { region }) => ops.vote(4, region, measured, null)],
    ['two votes of which it knows one', (ops, { q, region }) => ops.votes!([{ q, region, m: measured, base: null }, { q: 4, region, m: measured, base: null }], 2)],
    ['a motion to refine at another pair', (ops, { region }) => ops.refined([{ q: 4, region, m: init }], 'translation')],
    ['a motion to refine on another region', (ops, { q }, other) => ops.refined([{ q, region: other, m: init }], 'translation')],
    ['a search at another pair', (ops, { wide }) => ops.search(4, init, wide, others, 'translation')],
    ['a search beside other tracks', (ops, { q, wide }) => ops.search(q, init, wide, [...others], 'translation')],
    ['a search on another region', (ops, { q, region }) => ops.search(q, init, region, others, 'translation')],
  ])('asks the card again for %s', async ([, ask]) => {
    const { ops, step, region, other, judge, submits, end } = await judged()
    await judge()
    const before = submits()
    await ask(ops, step, step.region === region ? other : region)
    expect(submits()).toBeGreaterThan(before)
    end()
  })

  it('makes the pictures of a search again after another one', async () => {
    const { ops, step: { q, wide }, judge, submits, end } = await judged()
    await judge()
    const before = submits()
    for (const pair of [q, 4, q]) await ops.search(pair, init, wide, others, 'translation')
    expect(submits() - before).toBe(2)
    end()
  })

  it.for([
    { why: 'whose votes are not timed yet', votes: 0, quarters: 3, price: 0.1 },
    { why: 'that takes every quarter alone', votes: 3, quarters: 0, price: 0.1 },
    { why: 'whose alignments have no price', votes: 3, quarters: 3, price: 0 },
  ])('is left to its questions on a card $why', async (known) => {
    const { tr, region, submits, end } = await quick(known)
    const before = submits()
    await tr.ops.judge!({ q: 3, region, init, expected, refine: true, model: 'translation', wide: region, others })
    expect(submits()).toBe(before)
    end()
  })

  it('is left to its questions where both alignments do not fit 12 ms', async () => {
    // 3.1 ms estimated for the full size, 5.1 for the half one
    const { tr, region, submits, end } = await quick({ votes: 3, quarters: 3, price: 2 })
    for (const refine of [true, false]) {
      const before = submits()
      await tr.ops.judge!({ q: 3, region, init, expected, refine, model: 'translation', wide: region, others })
      expect(submits() - before).toBe(refine ? 0 : 1)
    }
    end()
  })

  it('is left to its questions once one took over 12 ms', async () => {
    let ns = 10
    const { tr, region, submits, end } = await quick(undefined, () => ns)
    const judge = async () => {
      const before = submits()
      await tr.ops.judge!({ q: 3, region, init, expected, refine: true, model: 'translation', wide: region, others })
      return submits() - before
    }
    expect(await judge()).toBe(1)
    // The two votes share 8100 groups. Two microseconds per group exceeds 12 ms.
    ns = 2000
    expect(await judge()).toBe(1)
    expect(await judge()).toBe(0)
    end()
  })

  it('learns from the alignments asked alone what a step will take', async () => {
    const { tr, region, submits, end } = await quick({ votes: 3, quarters: 3, price: 0 })
    const jobs = Array.from({ length: 4 }, (_, q) => ({ q, span: 1, region, init, m: init }))
    const step = { q: 3, region, init, expected, refine: true, model: 'translation', wide: region, others }
    const judge = async () => {
      const before = submits()
      await tr.ops.judge!(step)
      return submits() - before
    }
    await tr.ops.refined(jobs, 'translation')
    expect(await judge()).toBe(0)
    await tr.ops.measure(jobs, 'translation')
    expect(await judge()).toBe(1)
    end()
  })
})

it('prepares just one pair after the previous solve, even across a group of 64 chunks', async () => {
  const { r, tr, frames, region, end } = await quick()
  const size = 960 * 540 * 4
  const inputs: number[][] = [], pairs = new Set<GPUBuffer>()
  const make = r.device.createBindGroup
  r.device.createBindGroup = (d) => {
    const at = (binding: number) => ([...d.entries].find((e) => e.binding === binding)?.resource as GPUBufferBinding | undefined)
    const [out, a, b] = [at(8), at(1), at(2)]
    if (out?.size === size && a) {
      inputs.push([frames.indexOf(a.buffer), out.offset!])
      pairs.add(out.buffer)
    }
    if (at(15)) expect([a!.buffer, a!.offset]).toEqual([[...pairs][0], 0])
    if (at(14)) expect([b!.buffer, b!.offset]).toEqual([[...pairs][0], size])
    return make(d)
  }
  const jobs = Array.from({ length: 65 }, (_, i) => ({ q: i % 22, region, m: translation(i, 0) }))
  expect(await tr.ops.refined(jobs, 'similarity')).toHaveLength(65)
  expect(inputs).toEqual(jobs.flatMap(({ q }) => [[q, 0], [q + 1, size]]))
  expect(pairs.size).toBe(1)
  expect([...pairs][0]!.size).toBe(2 * size)
  const labels = new Map<string, string>()
  const passes: string[] = []
  for (const line of r.calls) {
    const p = /^createComputePipelineAsync (#\d+) (?:tracks|measure) (level|listRows|step) layout /.exec(line)
    if (p) labels.set(p[1]!, p[2]!)
    const used = /^  setPipeline (#\d+)$/.exec(line)
    if (used && labels.has(used[1]!)) passes.push(labels.get(used[1]!)!)
  }
  expect(passes).toEqual(jobs.flatMap(() => ['level', 'level', 'listRows', ...Array(10).fill('step')]))
  expect(r.stale).toEqual([])
  end()
})

it('releases both temporary pictures on an interrupted refinement', async () => {
  const r = recorder({ timestamps: true })
  const frames = [storage(r.g.device, 16), storage(r.g.device, 16)]
  const card = await cardOn(r.g, frames, 0.02, cells)
  const region = card.put(cells())
  let calls = 0
  const tr = await tracksOn(r.g, card, frames, (q) => frames[q]!, 0.02, () => {
    if (++calls === 2) throw new Error('cancelled')
  })
  const job = { q: 0, region, m: IDENTITY_MATRIX }
  await expect(tr.ops.refined([job, job], 'translation')).rejects.toThrow('cancelled')
  expect(r.made.filter((b) => b.bytes === 2 * 960 * 540 * 4)).toHaveLength(1)
  tr.destroy()
  card.destroy()
  for (const b of frames) b.destroy()
  expect(r.stale).toEqual([])
  expect(r.made.filter((b) => !b.destroyed)).toEqual([])
})

it('announces each step with the very questions it then asks', async () => {
  const n = 16, count = n - 1
  const moves = [5, 6, 7, 9, 10], states = new Map([...moves.map((q) => [q, 'move'] as const), [8, 'redraw'] as const].sort((a, b) => a[0] - b[0]))
  const chain = { states, picks: new Map(moves.map((q) => [q, 1])), regions: new Map([...states.keys()].map((q) => [q, q])) }
  const pairs = Array.from({ length: count }, () => ({ matrices: [IDENTITY_MATRIX, translation(5, 0)], models: ['identity', 'translation'], supports: [0, 0.1] }))
  const others = [Array.from({ length: n }, (_, i) => translation(i, 0)), Array.from({ length: n }, () => IDENTITY_MATRIX)]
  let step: Judged<number> | undefined, next = 100
  const judged: number[] = [], refined: number[] = [], searched: number[] = []
  let held: Matrix | undefined
  const ops: TrackOps<number> = {
    judge: async (x) => { expect(x.init).toBe(held); step = x; judged.push(x.q) },
    refined: async (jobs) => jobs.map(({ q, region, m }) => {
      expect([q, region, m === step!.init, step!.refine]).toEqual([step!.q, step!.region, true, true])
      refined.push(q)
      return m
    }),
    measure: async (jobs) => jobs.map(({ q, region, span, init }) => {
      expect([q, region, span, init === step!.init]).toEqual([step!.q, step!.region, 1, true])
      expect(shift(init)).toEqual(step!.expected.map((x) => expect.closeTo(x, 9)))
      return translation(init[2]! + 1.5, 0)
    }),
    votes: async (jobs, required) => {
      expect(jobs.map((j) => j.base)).toEqual(jobs.length === 2 && jobs[1]!.base ? [null, step!.init] : jobs.map(() => null))
      return jobs.slice(0, Math.max(required, jobs.length)).map(() => [0, 0.9, 0.2, 1])
    },
    vote: async () => [0, 0.9, 0.2, 1],
    search: async (q, start, region, with_) => {
      expect(start).toBe(step!.init)
      expect([q, region, with_ === step!.others]).toEqual([step!.q, step!.wide, true])
      expect(with_).toEqual([others[0]])
      searched.push(q)
      return null
    },
    holds: async () => 1, redrawnShare: async () => 0,
    carry: () => next++, heldOf: async (_q, trend) => { held = trend; return next++ }, times: () => next++,
  }
  const { states: got } = await motionsOf(ops, pairs, chain, 1, n, others)
  // the redraw between the moves starts from the curve, the steps beyond them from a refined motion
  expect(judged).toEqual([4, 3, 2, 1, 0, 11, 12, 13, 14])
  expect(refined).toEqual(judged)
  expect(searched).toEqual(judged)
  expect([...got.values()].filter((s) => s === 'move')).toHaveLength(count - 1)
})

const refinementRun = async (timestamps: boolean, pace: () => Promise<void> | undefined) => {
  const r = recorder({ timestamps, rate: (label, groups) => label === 'tracks level' ? 1_000_000 / groups : 0 })
  selectedPoints(r, 131071)
  const frames = Array.from({ length: 16 }, () => storage(r.g.device, 16))
  const card = await cardOn(r.g, frames, 0.02, cells, undefined, pace)
  const region = card.put(cells())
  const tr = await tracksOn(r.g, card, frames, (q) => frames[q]!, 0.02, pace, alignmentTimes(12))
  // With fifteen moves the zoom sample takes every floor(15 / 8) = 1 step.
  const pairs = Array.from({ length: 15 }, (_, q) => q)
  const refine = () => zoomedOf(tr.ops, frames.map((_, q) => translation(q, 0)),
    new Map(pairs.map((q) => [q, 'move' as const])), new Map(pairs.map((q) => [q, region])))
  const end = () => {
    tr.destroy()
    card.destroy()
    for (const b of frames) b.destroy()
    expect(r.stale).toEqual([])
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  }
  return { r, tr, refine, end }
}

it.for([true, false])('charges the levels of each zoom pair to its alignment with timestamps %s', async (timestamps) => {
  const { r, tr, refine, end } = await refinementRun(timestamps, () => undefined)
  const queued = queuedMs(r)
  try {
    await refine()
    expect(tr.stats.refined).toBe(15)
    expect(r.now()).toBeCloseTo(30)
    expect(Math.max(...queued)).toBeLessThanOrEqual(12)
    if (timestamps) expect(tr.align.stats.gpuMs).toBeCloseTo(r.now())
  } finally {
    end()
  }
})

it('drops refinements cancelled while waiting for playback', async () => {
  let cancelled = false
  const { r, refine, end } = await refinementRun(true, () => {
    if (cancelled) throw new Error('film stopped')
    return Promise.resolve().then(() => { cancelled = true })
  })
  try {
    await expect(refine()).rejects.toThrow('film stopped')
    expect(r.calls.filter((line) => line.startsWith('submit '))).toEqual([])
  } finally {
    end()
  }
})

it.for([false, true])('reuses first pictures across measured spans only in playback, recording %s', async (recording) => {
  const { r, tr, region, other, end } = await quick()
  const block = (span: number, id: number) => Array.from({ length: 4 }, (_, q) => ({
    q, span, region: id, init: translation(span + 5 * q, id),
  }))
  const jobs = [...block(1, region), ...block(2, other), ...block(4, region)]
  const { askTap, tapStop } = await import('../../src/stages.ts')
  if (recording) askTap({ type: 'diagnostic-stages', on: true }, () => {})
  try {
    const got = await tr.ops.measure(jobs, 'translation')
    expect(got).toHaveLength(jobs.length)
    const copies = r.calls.filter((c) => c.startsWith('copyBufferToBuffer ') && c.endsWith(' 129600'))
    expect(copies).toHaveLength(recording ? 12 : 8)
    expect(tr.align.stats.steps).toBe(18)
  } finally {
    if (recording) tapStop()
    end()
  }
  expect(r.stale).toEqual([])
})
