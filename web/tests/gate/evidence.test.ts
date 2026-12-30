import type { Matrix } from '../../src/record/track.ts'

import { readFileSync } from 'node:fs'
import { afterEach, describe, expect, it, vi } from 'vite-plus/test'

import { around, NO_GRID, NO_NOISE, orderOn, MOTION_WORDS, POSITION_WORDS, writeRecord } from '../../src/gate/evidence.ts'
import { gateOn } from '../../src/gate/card.ts'
import { GRID, OFF, rankOf } from '../../src/gate/order.ts'
import { engine } from '../../src/render/index.ts'
import { units16 } from '../../src/source/host.ts'
import type { Packer } from '../../src/gate/submits.ts'

import { AIM, packerFor } from '../../src/gate/submits.ts'
import { STEP } from '../../src/pace.ts'
import { planWords, queuedMs, recorder, watch } from '../render/recorder.ts'

// (speed-ev) The order's evidence on a made-up card that records every call (tests/render/recorder.ts). The records in
// ./calls/evidence-*.txt follow 4daadee with updated shader hashes (149b4cb, and pin1 steps 2, 3, 5, 5b and 5c for arithmetic.wgsl; evidence-fast-step.txt with its src/gate/evidence.ts on
// the clock of steps, after the review of 44821cc), before the evidence's bands were packed into submits: a card
// without timestamps makes them again call for call; a fast card and a slow one make the same passes with the same
// parameters in the same order, the same reads after them, in fewer submits or fewer waits. What the card computes from
// them is held by tests/gate/order.gpu.test.ts and tests/analyse/shadow.gpu.test.ts.

// ns a workgroup: the fast card's units take 0.1 to 0.3 ms (the 5090's), the slow card's 150 times that (the
// integrated GPU's 10 to 40 ms: a unit over the aim of 30 ms is cut in bands)
const FAST: Record<string, number> = { warpRows: 25, warpColumns: 20, noiseDiff: 15, noiseSample: 150, rowCounts: 5, rowScan: 5, scanRows: 5, listRows: 5, lightDiff: 30, cellMedians: 40, pairBits: 30, frontCounts: 15 }
const rateOf = (scale: number) => (label: string) => scale * FAST[label.replace('evidence ', '')]!
const table = new Float32Array(65536)
const t = (dx: number, dy: number): Matrix => [1, 0, dx, 0, 1, dy, 0, 0, 1]
const zoom = (s: number): Matrix => [s, 0, 3, 0, s, -2, 0, 0, 1]
// the stats the records hold, in their order
const STATS = ['reads', 'submits', 'paced', 'waitMs', 'readBytes', 'timed', 'longestGpu', 'gpuMs', 'longestOf'] as const

afterEach(() => { vi.restoreAllMocks() })

it('specializes both motion and hold checks only for an exactly scalable colour table', async () => {
  const { g, calls } = recorder()
  const values = units16().slice()
  const inspect = async (expected: number) => {
    const start = calls.length
    const order = await orderOn(g, values)
    const render = await engine(g, 'reference', values)
    const gate = await gateOn(g, render, { drags: false })
    const pipes = calls.slice(start).filter((s) => s.startsWith('createComputePipelineAsync '))
    for (const name of ['evidence warpRows', 'evidence pairBits', 'holds warpRows', 'holds holdsLight']) {
      const line = pipes.find((s) => s.includes(` ${name} `))
      expect(line, name).toBeDefined()
      expect(JSON.parse(line!.slice(line!.indexOf('{'))).UNIT16 ?? 0).toBe(expected)
    }
    gate.destroy()
    render.destroy()
    order.destroy()
  }
  await inspect(Math.fround(1 / 65535))
  values[65535] = 0.99
  await inspect(0)
})

it('a graphic\'s blocks and the eight about each, inside the picture', () => {
  const at = (x: number, y: number) => y * 120 + x
  const bits = (blocks: number[]) => blocks.reduce((words, b) => { words[b >> 5]! |= 1 << (b & 31); return words }, new Uint32Array(256))
  const near = (...blocks: [number, number][]) => Array.from({ length: 256 * 32 }, (_, b) => b).filter((b) => around(bits(blocks.map(([x, y]) => at(x, y))))[b >> 5]! >>> (b & 31) & 1)
  expect(near()).toEqual([])
  expect(near([31, 5])).toEqual([4, 5, 6].flatMap((y) => [30, 31, 32].map((x) => at(x, y))))
  expect(near([0, 0], [119, 67])).toEqual([at(0, 0), at(1, 0), at(0, 1), at(1, 1), at(118, 66), at(119, 66), at(118, 67), at(119, 67)])
  expect(near([10, 10], [11, 10])).toHaveLength(12)
})

it('the looks for a graphic leave no buffer behind', async () => {
  const { g, made } = recorder()
  const card = await orderOn(g, units16()), before = made.filter((b) => !b.destroyed).length
  const frame = g.device.createBuffer({ size: 16, usage: 128 })
  await card.graphic(() => frame, [[0, 4], [4, 8]], () => t(5, 0))
  frame.destroy()
  expect(made.filter((b) => !b.destroyed)).toHaveLength(before)
  card.destroy()
})

it.for([true, false])('reads each graphic pair together and counts after all batches, timestamps %s', async (timestamps) => {
  const runs: string[] = []
  const { g, stale, made } = recorder({ timestamps, rate: (name) => { runs.push(name); return 1 } })
  const card = await orderOn(g, units16(), { perRow: { markGraphic: 0.0001, countGraphic: 0.0001 } })
  const frame = g.device.createBuffer({ size: 16, usage: 128 })
  const looks = Array.from({ length: 19 }, (_, n) => [n, n + 1] as const)
  const steps: number[][] = []
  try {
    expect(await card.graphic(() => frame, looks, (a, b) => {
      steps.push([a, b])
      return t(b - a, 2)
    })).toEqual({ pixels: 0, lasting: 0 })
    expect(steps).toEqual(looks.flatMap(([a, b]) => [[a, b], [b, a]]))
    expect(runs.filter((name) => name === 'evidence markGraphic')).toHaveLength(looks.length)
    expect(runs.filter((name) => name === 'evidence countGraphic')).toHaveLength(1)
    expect(card.stats.reads).toBe(1)
    expect(stale).toEqual([])
  } finally {
    frame.destroy()
    card.destroy()
  }
  expect(made.every((m) => m.destroyed)).toBe(true)
})

it('writes both centres and inside flags for a graphic without calculating the four unused offsets', async () => {
  const r = recorder({ timestamps: true })
  const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
  const card = await orderOn(r.g, table)
  const uploads = planWords(r.device)
  const steps = [t(-2.125, 1.5), zoom(1.01)]
  try {
    await card.graphic(() => frame, [[0, 4]], (n) => steps[n ? 1 : 0]!)
    const plan = uploads[0]!
    for (const [i, m] of steps.entries()) {
      const f = new Float32Array(POSITION_WORDS + MOTION_WORDS)
      const u = new Uint32Array(f.buffer)
      writeRecord(f, u, 0, MOTION_WORDS, 0, m)
      const at = plan[i * MOTION_WORDS + 29]!
      for (const [lo, hi] of [[1920, 3840], [6840, 7920], [9000, 12000]] as const) {
        expect(u.subarray(MOTION_WORDS + lo, MOTION_WORDS + hi).every((v, k) => v === plan[at + lo + k])).toBe(true)
      }
      for (const [lo, hi] of [[0, 1920], [3840, 6840], [7920, 9000]] as const) {
        expect(plan.subarray(at + lo, at + hi).every((v) => v === 0)).toBe(true)
      }
    }
  } finally {
    frame.destroy()
    card.destroy()
  }
})

it('reuses distinct uniforms after submission, even across a cancelled read and a change of pass', async () => {
  const r = recorder({ timestamps: true, rate: () => 1 })
  const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
  const packer = { ...packerFor(), room: () => 30 }
  const perRow = { stillCounts: 0.0001, markGraphic: 0.0001, countGraphic: 0.0001 }
  for (const [key, per] of Object.entries(perRow)) packer.units[key] = { per, bands: 1 }
  const stop = new Error('seek')
  let cancel = false
  const card = await orderOn(r.g, table, { packer, perRow, pace: () => { if (cancel) throw stop } })
  const writes: { buffer: unknown, words: Uint32Array }[] = []
  const write = r.device.queue.writeBuffer
  r.device.queue.writeBuffer = (buffer, at, data, offset, size) => {
    if ((buffer as GPUBuffer).usage & GPUBufferUsage.UNIFORM) {
      const words = ArrayBuffer.isView(data) ? new Uint32Array(data.buffer, data.byteOffset, 16) : new Uint32Array(data, 0, 16)
      writes.push({ buffer, words: words.slice() })
    }
    write(buffer, at, data, offset, size)
  }
  try {
    await card.graphic(() => frame, [[0, 4]], () => t(5, 0))
    expect(writes).toHaveLength(2)
    const buffers = writes.map((w) => w.buffer)
    expect(new Set(buffers).size).toBe(2)
    cancel = true
    await expect(card.outside(() => frame, [2], 1)).rejects.toBe(stop)
    expect(writes).toHaveLength(2)
    cancel = false
    await card.outside(() => frame, [1, 3], 0.0123)
    expect(writes).toHaveLength(4)
    for (const [slot, { buffer, words }] of writes.slice(2).entries()) {
      const wanted = new Uint32Array(16)
      new Float32Array(wanted.buffer).set([0.0123, 0.0246, 0.0492, OFF])
      wanted.set([1080, slot], 6)
      expect(buffer).toBe(buffers[slot])
      expect(words).toEqual(wanted)
    }
    expect(r.stale).toEqual([])
  } finally {
    card.destroy()
    frame.destroy()
  }
  expect(r.made.every((b) => b.destroyed)).toBe(true)
})

it.for([true, false])('retires the uniform if its first write fails, timestamps %s', async (timestamps) => {
  const r = recorder({ timestamps })
  const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
  const card = await orderOn(r.g, table)
  const stop = new Error('lost')
  const write = r.device.queue.writeBuffer
  r.device.queue.writeBuffer = (b, ...args) => {
    if ((b as GPUBuffer).usage & GPUBufferUsage.UNIFORM) throw stop
    write(b, ...args)
  }
  try {
    await expect(card.outside(() => frame, [0], 0.02)).rejects.toBe(stop)
  } finally {
    frame.destroy()
    card.destroy()
  }
  expect(r.made.every((b) => b.destroyed)).toBe(true)
})

it.for([true, false])('releases noise buffers on failed setup, timestamps %s', async (timestamps) => {
  for (const fail of [1, 2, 3, 4, 5, 'plan', 'frame']) {
    const r = recorder({ timestamps })
    const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
    const card = await orderOn(r.g, table)
    const stop = new Error('lost')
    const write = r.device.queue.writeBuffer
    const start = r.made.length
    let rounds = 0
    r.device.queue.writeBuffer = (b, ...args) => {
      if ((b as GPUBuffer).usage & GPUBufferUsage.UNIFORM ? ++rounds === fail : fail === 'plan') throw stop
      write(b, ...args)
    }
    try {
      await expect(card.noise(() => {
        if (fail === 'frame') throw stop
        return frame
      }, [0], [fail === 'frame' ? [1, 0.1, 0, 0, 1, 0, 0, 0, 1] : t(1.25, -2.5)])).rejects.toBe(stop)
      expect(r.made.slice(start).filter((b) => !b.destroyed), String(fail)).toEqual([])
      if (fail === 5) {
        r.device.queue.writeBuffer = write
        await expect(card.noise(() => frame, [0], [t(1.25, 0)])).rejects.toBe(NO_NOISE)
        expect(r.stale).toEqual([])
      }
    } finally {
      frame.destroy()
      card.destroy()
    }
  }
})

it.for([true, false])('releases front allocations when the first frame is unavailable, host grid %s', async (hostGrid) => {
  const r = recorder({ timestamps: true })
  const card = await orderOn(r.g, table, { hostGrid })
  const stop = new Error('missing neighbour')
  const start = r.made.length
  try {
    const step = () => t(2.5, 0)
    await expect(card.fronts(() => { throw stop }, [{ n: 1, moving: true, step }], step, 0.02)).rejects.toBe(stop)
    expect(r.made.slice(start).every((b) => b.destroyed)).toBe(true)
  } finally {
    card.destroy()
  }
})

it('keeps truncated and sparse transforms out of the shared motion records', async () => {
  const r = recorder({ timestamps: true }), stop = new Error('stop')
  const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
  const card = await orderOn(r.g, table, { pace: () => { throw stop } })
  const uploads = planWords(r.device)
  const valid = t(2.125, 4.25), sparse = valid.slice()
  Reflect.deleteProperty(sparse, '2')
  const front = [valid, valid.slice(0, 8), sparse, [...valid]]
  try {
    await expect(card.fronts(() => frame, front.map((m, n) => ({ n: n + 1, moving: true, step: () => m })), () => valid, 0.02)).rejects.toBe(stop)
    const p = uploads[0]!
    const at = (i: number) => p[i * MOTION_WORDS + 29]!
    expect(at(1)).toBe(at(0))
    expect(at(13)).toBe(at(0))
    expect(new Set([at(0), at(5), at(7), at(9), at(11)]).size).toBe(5)
  } finally {
    frame.destroy()
    card.destroy()
  }
})

describe('the exact RGB noise selection', () => {
  it('the integer shader rank agrees at every possible sample count', () => {
    for (let n = 1; n <= Math.ceil(1920 * 1080 / 7); n++) {
      if (Math.floor(3 * n / 10) + 1 !== rankOf(n)) throw new Error(`rank differs at ${n}`)
    }
  })

  it('indexes every seventh overlapping pixel across thin bands and keeps the scan as a fallback', async () => {
    const r = recorder({ timestamps: true, rate: () => 1 })
    const sent = watch(r, 0)
    const bands: number[][] = []
    const write = r.device.queue.writeBuffer
    r.device.queue.writeBuffer = (b, at, data, offset, size) => {
      if (data instanceof Uint32Array && data.length === 16 && data[13]) bands.push(Array.from(data.subarray(5, 14)))
      write(b, at, data, offset, size)
    }
    const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
    const card = await orderOn(r.g, table, { perRow: { noiseSample: AIM / 2 } })
    const steps = [
      t(-1919, -1065), [1, 1e-12, 0, 0, 1, 0, 0, 0, 1], t(1920, 0),
      t(0.5, 1079.5), [480, 0, 0, 0, 540, 0, 0, 0, 1], [0, 0, 0, 0, 1, 0, 0, 0, 1],
    ]
    try {
      await expect(card.noise(() => frame, steps.map(() => 0), steps)).rejects.toBe(NO_NOISE)
      const stride = Math.ceil(1920 * 1080 / 7)
      expect(bands).toEqual([
        ...[[0, 1], [1, 0], [1, 0], [1, 1], [2, 0], [2, 0], [2, 0], [2, 1]].map((range) => [...range, 0, 1919, 1065, 1, 0, 0, 15]),
        [0, 275, 3, 0, 0, 1920, 3 * stride, 96, 1920],
        [0, 2, 4, 0, 0, 4, 4 * stride, 128, 8],
      ])
      const calls = sent()
      expect(calls.filter((c) => c.label === 'evidence noiseSample').map((c) => c.across)).toEqual([1, 1, 1, 1, 1, 1, 1, 1, 2, 1])
      expect(calls.filter((c) => c.label === 'evidence scanRows')).toHaveLength(3)
    } finally {
      card.destroy()
      frame.destroy()
    }
  })

  it('uploads only headers for direct noise and keeps exact spans and fallback positions', async () => {
    const r = recorder({ timestamps: true, rate: () => 1 })
    const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
    const card = await orderOn(r.g, table, { perRow: { noiseSample: 0.001 } })
    const uploads = planWords(r.device), spans: number[][] = []
    const write = r.device.queue.writeBuffer
    r.device.queue.writeBuffer = (b, at, data, offset, size) => {
      if (data instanceof Uint32Array && data.length === 16 && data[13]) {
        spans.push([...data.subarray(7, 11), data[13]])
      }
      write(b, at, data, offset, size)
    }
    const steps = [
      t(-0, 0), t(1920, 0), [-54, 0, 289, 0, 38, -41021, 0, 0, -38],
      [1, 1e-12, 0, 0, 1, 0, 0, 0, 1], [-1, 0, 10.5, 0, -1, 2.5, 0, 0, 1],
    ]
    try {
      await expect(card.noise(() => frame, steps.map(() => 0), steps)).rejects.toBe(NO_NOISE)
      expect(spans).toEqual([[0, 0, 0, 1920, 1920 * 1080], [2, 5, 0, 1352, 1352 * 1080], [4, 0, 0, 12, 48]])
      const plan = uploads[0]!, block = steps.length * MOTION_WORDS
      expect(plan).toHaveLength(block + POSITION_WORDS)
      expect(plan[23]).toBe(0x80000000)
      expect(plan[MOTION_WORDS + 29]).toBe(block)
      expect(plan[3 * MOTION_WORDS + 30]).toBe(1)
      const expected = new Float32Array(block + POSITION_WORDS)
      writeRecord(expected, new Uint32Array(expected.buffer), MOTION_WORDS, block, 0, steps[1]!)
      expect(plan.subarray(block)).toEqual(new Uint32Array(expected.buffer, block * 4))
    } finally {
      card.destroy()
      frame.destroy()
    }
  })

  const pixels = [1, 7, 8, 63, 64, 70, 71, 1920 * 1080]
  const complete = 4 << 24
  const runNoise = async (change?: (words: Uint32Array) => void, timestamps = false, outside?: number) => {
    const r = recorder({ timestamps, rate: () => 1 })
    const create = r.device.createBuffer
    r.device.createBuffer = (d) => {
      const b = create(d)
      if (d.size === 16 && (d.usage & GPUBufferUsage.STORAGE) && (d.usage & GPUBufferUsage.COPY_SRC) && outside !== undefined) {
        new Uint32Array((b as unknown as GPUBuffer).getMappedRange())[0] = outside
      }
      if (d.size === pixels.length * 16 && (d.usage & GPUBufferUsage.STORAGE)) {
        const words = new Uint32Array((b as unknown as GPUBuffer).getMappedRange())
        pixels.forEach((inside, i) => words.set([0x3bc00000, 0, 1, complete + inside], i * 4))
        change?.(words)
      }
      return b
    }
    const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
    const card = await orderOn(r.g, table, { pace: () => undefined })
    try {
      const requested: number[] = []
      const result = await card.noise(n => { requested.push(n); return frame },
        pixels.map((_, i) => i), pixels.map(() => t(1.25, 0)), outside !== undefined)
      return { ...result, stats: card.stats, calls: r.calls, requested }
    } finally {
      card.destroy()
      frame.destroy()
    }
  }

  it.for([false, true])('can prove motion at the full-frame threshold during the noise read, timestamps %s', async timestamps => {
    const control = await runNoise(undefined, timestamps)
    expect(control.motion).toBeUndefined()
    for (const changed of [0, 2073, 2074, 32 * 1920]) {
      const result = await runNoise(undefined, timestamps, changed)
      expect(!!result.motion).toBe(changed >= 2074)
      expect(result.requested.slice(-2)).toEqual([4, 5])
      expect(result.tau).toBe(control.tau)
      expect(result.lows).toEqual(control.lows)
      expect(result.stats.reads).toBe(1)
      expect(result.stats.readBytes).toBe(132 + (timestamps ? 16 * result.stats.bands : 0))
      expect(result.calls.filter(line => line.trim() === 'dispatchWorkgroups 120 2')).toHaveLength(1)
      expect(result.stats.perRow.stillCounts).toBeUndefined()
    }
    await expect(runNoise(undefined, timestamps, 32 * 1920 + 1)).rejects.toBe(NO_NOISE)
    await expect(runNoise(w => { w[2] = 0 }, timestamps, 2074)).rejects.toBe(NO_NOISE)
  })

  it.for([false, true])('reads one checked 16-byte result per pair with timestamps %s', async (timestamps) => {
    const { lows, tau, stats, calls } = await runNoise(undefined, timestamps)
    expect(lows).toEqual(pixels.map((inside) => {
      const count = Math.ceil(inside / 7)
      return { inside, count, k: rankOf(count), low: 0.005859375 }
    }))
    expect(tau).toBe(3.6 * 0.005859375)
    expect(stats.reads).toBe(1)
    expect(stats.paced).toBe(stats.submits)
    expect(stats.readBytes).toBe(128 + (timestamps ? 16 * stats.bands : 0))
    expect(calls.filter((line) => line.trim() === 'dispatchWorkgroups 64 8')).toHaveLength(4)
    expect(calls.filter((line) => line.trim() === 'dispatchWorkgroups 8')).toHaveLength(5)
  })

  it.for([
    ['empty', 3, complete], ['oversized', 3, complete + 1920 * 1080 + 1], ['unfinished', 3, (3 << 24) + 70],
    ['missing bin', 2, 0], ['too many values', 2, 11], ['rank outside bin', 1, 1],
    ['infinite', 0, 0x7f800000], ['NaN', 0, 0x7fc00000], ['negative', 0, 0xbf800000], ['sign bit', 0, 0x80000000],
  ] as const)('rejects a single %s result', async ([, j, value]) => {
    await expect(runNoise((w) => { w[5 * 4 + j] = value })).rejects.toBe(NO_NOISE)
  })

  it('allows an entire list of ties only when the residual rank is exact', async () => {
    const ties = (rank: number) => runNoise((w) => w.set([0, rank, 10], 5 * 4))
    expect((await ties(3)).lows[5]).toEqual({ inside: 70, count: 10, k: 4, low: 0 })
    await expect(ties(2)).rejects.toBe(NO_NOISE)
    await expect(ties(4)).rejects.toBe(NO_NOISE)
  })

  it('rejects inconsistent pair counts and releases all scratch buffers when interrupted', async () => {
    const r = recorder()
    const stop = new Error('stopped')
    const card = await orderOn(r.g, table, { pace: () => { throw stop } })
    const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
    try {
      await expect(card.noise(() => frame, [], [])).rejects.toBe(NO_NOISE)
      await expect(card.noise(() => frame, [0], [])).rejects.toBe(NO_NOISE)
      const steps = Array.from({ length: 17 }, () => t(0, 0))
      await expect(card.noise(() => frame, steps.map(() => 0), steps)).rejects.toBe(NO_NOISE)
      await expect(card.noise(() => frame, [0], [t(0, 0)])).rejects.toBe(stop)
    } finally {
      card.destroy()
      frame.destroy()
    }
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})

describe('lighting on the device', () => {
  const runGrid = async (readGrids = false, change?: (words: Uint32Array) => void, back = t(1, 0), front = t(0, 0), centres = [1, 3]) => {
    const r = recorder()
    // Without timestamps the height of a band follows the wall clock, which a busy machine stretches.
    let time = 0
    vi.spyOn(performance, 'now').mockImplementation(() => time += 0.01)
    const create = r.device.createBuffer
    r.device.createBuffer = (d) => {
      const b = create(d)
      if (d.size === 224 && (d.usage & GPUBufferUsage.STORAGE)) {
        // WebKit reports a size of zero after the readback releases its inputs.
        const destroy = b.destroy
        b.destroy = () => { destroy(); Object.assign(b, { size: 0 }) }
        const words = new Uint32Array((b as unknown as GPUBuffer).getMappedRange())
        for (let s = 0; s < 4; s++) words.set([s, s, s, 3], 8 + s * 4)
        change?.(words)
      }
      return b
    }
    const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
    const card = await orderOn(r.g, table, { readGrids })
    try {
      const samples = centres.map((n) => ({ n, step: () => front, moving: false }))
      const result = await card.fronts(() => frame, samples, () => back, 0.02)
      return { result, stats: card.stats, calls: r.calls }
    } finally {
      card.destroy()
      frame.destroy()
      expect(r.made.filter((b) => !b.destroyed)).toEqual([])
    }
  }

  it('shares identical transforms only within a front batch and retains separate diagnostic blocks', async () => {
    const moves = [t(0, 0), t(-0, 0), t(2, 0), t(2 + 2 ** -26, 0), [1, 0.2, 0, 0, 1, 0, 0, 0, 1]]
    for (const readGrids of [false, true]) {
      const r = recorder({ timestamps: true })
      const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
      const stop = new Error('seek')
      const card = await orderOn(r.g, table, { readGrids, pace: () => { throw stop } })
      const uploads = planWords(r.device)
      try {
        for (const delta of [1, 3]) {
          const picks = moves.map((m, i) => ({ n: i + 1, moving: false, step: () => [...m] }))
          const back = (n: number, m: number) => t((m - n) * delta, 0)
          await expect(card.fronts(() => frame, picks, back, 0.01)).rejects.toBe(stop)
          const plan = uploads.shift()!
          const steps = moves.flatMap((m) => [t(-delta, 0), m, t(delta, 0), m])
          const start = steps.length * MOTION_WORDS
          expect(plan.length).toBe(start + (readGrids ? 18 : 6) * POSITION_WORDS)
          const distinct = new Set<number>()
          steps.forEach((m, k) => {
            const f = new Float32Array(MOTION_WORDS + POSITION_WORDS)
            const words = new Uint32Array(f.buffer)
            writeRecord(f, words, 0, MOTION_WORDS, 0, m)
            const at = k * MOTION_WORDS, pos = plan[at + 29]!
            if (!words[30]) {
              expect(pos).toBeGreaterThanOrEqual(start)
              distinct.add(pos)
              expect(words.subarray(MOTION_WORDS).every((v, j) => v === plan[pos + j])).toBe(true)
              words[29] = pos
            }
            expect(plan.subarray(at, at + MOTION_WORDS)).toEqual(words.subarray(0, MOTION_WORDS))
          })
          expect(distinct.size).toBe(readGrids ? 18 : 6)
        }
      } finally {
        frame.destroy()
        card.destroy()
      }
      expect(r.made.every((b) => b.destroyed)).toBe(true)
    }
  })

  it('shares both lead warps at a repeated centre and keeps each front independent', async () => {
    const callCounts = async (centres: number[]) => {
      const { calls } = await runGrid(false, undefined, t(0.25, 0), t(0, 0.5), centres)
      return ['warpRows', 'warpColumns', 'lightDiff', 'pairBits'].map((name) => {
        const id = calls.find((s) => s.startsWith('createComputePipelineAsync ') && s.includes(` evidence ${name} `))!.split(' ')[1]
        return calls.filter((s) => s.trim() === `setPipeline ${id}`).length
      })
    }
    const separate = await callCounts([1, 3])
    const shared = await callCounts([1, 1])
    // The second track still needs both front warps, lighting and comparisons.
    expect(separate.map((n, i) => n - shared[i]!)).toEqual([2, 2, 0, 0])
  })

  it.for([
    { back: t(3, -2), front: t(0, 0), rows: false, columns: false },
    { back: t(0, 0), front: t(-2, 1 + 1e-8), rows: false, columns: false },
    { back: t(0.25, 0), front: t(0, 0), rows: true, columns: true },
    { back: t(0, 0), front: t(0, -0.5), rows: true, columns: true },
    { back: zoom(1.01), front: t(2, 0), rows: true, columns: false },
  ])('only interpolates the lighting samples that need a warp (%j)', async ({ back, front, rows, columns }) => {
    const { stats } = await runGrid(false, undefined, back, front)
    expect(stats.longestOf.warpRows !== undefined).toBe(rows)
    expect(stats.longestOf.warpColumns !== undefined).toBe(columns)
    expect(stats.longestOf.lightDiff).toBeDefined()
    expect(stats.longestOf.pairBits).toBeDefined()
  })

  it.for([false, true])('one readback and no grid upload, diagnostic grids %s', async (diagnostics) => {
    const { result, stats, calls } = await runGrid(diagnostics)
    expect(stats.reads).toBe(1)
    expect(stats.readBytes).toBe(224 + (diagnostics ? 4 * GRID * 4 : 0))
    expect(result.map((r) => r.grids?.length ?? 0)).toEqual(diagnostics ? [2 * GRID, 2 * GRID] : [0, 0])
    expect(calls.filter((s) => s.trim() === 'dispatchWorkgroups 3 4')).toHaveLength(1)
    expect(calls.some((s) => s.startsWith('writeBuffer ') && s.includes(` 0 ${4 * GRID * 4} `))).toBe(false)
  })

  it.for([[3, 2], [3, 0], [2, 1], [1, 0]])('refuses an incomplete grid report %j', async ([k, n]) => {
    await expect(runGrid(false, (w) => { w[20 + k!] = n! })).rejects.toBe(NO_GRID)
  })
  it('refuses equal invalid channel counts', async () => {
    await expect(runGrid(false, (w) => { w.fill(1920 * 1080 + 1, 20, 23) })).rejects.toBe(NO_GRID)
  })

  it.for([true, false])('releases the plan and cells if the first submission is interrupted, host grid %s', async (hostGrid) => {
    const r = recorder()
    const stop = new Error('seek')
    const card = await orderOn(r.g, table, { hostGrid, pace: () => { throw stop } })
    const frame = r.g.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE })
    try {
      const samples = [{ n: 1, step: () => t(0, 0), moving: false }]
      await expect(card.fronts(() => frame, samples, () => t(1, 0), 0.02)).rejects.toBe(stop)
    } finally {
      frame.destroy()
      card.destroy()
    }
    expect(r.made.filter((b) => !b.destroyed)).toEqual([])
  })
})

/** The calls without the making of the programs, whose order says nothing about the work. Each pass names its program by
 * its label, its source's hash, its entry and its constants. The other objects are numbered as they come up. */
const named = (calls: string[]) => {
  const names = new Map<string, string>(), sources = new Map<string, string>()
  let next = 1
  return calls.flatMap((line) => {
    const module = /^createShaderModule (#\d+) .+ ([0-9a-f]{8})$/.exec(line)
    const program = /^createComputePipelineAsync (#\d+) (.+) layout #- module (#\d+) (.+)$/.exec(line)
    if (module) sources.set(module[1]!, module[2]!)
    if (program) names.set(program[1]!, `${program[2]} of ${sources.get(program[3]!)} ${program[4]}`)
    if (/^(createShaderModule|getCompilationInfo|createComputePipelineAsync|pushErrorScope|popErrorScope)\b/.test(line)) return []
    return [line.replace(/#\d+/g, (id) => names.get(id) ?? names.set(id, `#${next++}`).get(id)!)]
  })
}

/** Shots as the shadow runs them on one card (its `perRow` kept across them, and `packer`, a new one by default; false:
 * each shot its own, as the harness's golden cases run): tau's
 * eight pairs (one step a zoom), then the fronts of `tracks` other tracks of three sampled frames each (the second a
 * zoom). A line `# shot k` before each. */
const run = async (card: { scale: number, timestamps: boolean, gap?: number, step?: number }, shots: number[], packer: Packer | false = packerFor(), takeUploads?: () => number) => {
  const r = recorder({ rate: rateOf(card.scale), timestamps: card.timestamps, gap: card.gap, step: card.step })
  const create = r.device.createBuffer
  r.device.createBuffer = (d) => {
    const b = create(d)
    if (d.size === (2 * 1080 * 17 + 16) * 4 && (d.usage & GPUBufferUsage.STORAGE)) {
      const rows = new Uint32Array((b as unknown as GPUBuffer).getMappedRange())
      rows.fill(1, rows.length - 16)
      expect(r.calls.pop()).toMatch(/^getMappedRange #/)
    }
    return b
  }
  vi.spyOn(performance, 'now').mockImplementation(r.now)
  const frames = Array.from({ length: 40 }, () => r.device.createBuffer({ size: 16, usage: 128 }) as unknown as GPUBuffer)
  const frame = (q: number) => frames[q]!
  const pace = () => { r.calls.push('pace'); return undefined }
  const queued = queuedMs(r)
  const perRow: Record<string, number> = {}
  const stats: Awaited<ReturnType<typeof orderOn>>['stats'][] = []
  for (const [k, others] of shots.entries()) {
    r.calls.push(`# shot ${k}`)
    const o = await orderOn(r.g, table, { tab: true, pace, perRow, hostNoise: true, hostGrid: true, takeUploads, ...(packer && { packer }) })
    const pairs = [1, 4, 7, 10, 13, 16, 19, 22]
    await o.noise(frame, pairs, pairs.map((n) => (n === 13 ? zoom(1.01) : t(0.25 + n / 100, -0.5))))
    for (let i = 0; i < others; i++) {
      const picks = [3, 11, 19].map((n) => n + i)
      const step = (n: number, m: number) => i === 1 ? zoom(1 + (m - n) / 100) : t(0, (m - n) * 0.25)
      await o.fronts(frame, picks.map((n) => ({ n, step, moving: i > 0 })), (n, m) => t((m - n) * 0.5, 0), 0.02)
    }
    r.calls.push(`# stats ${JSON.stringify(Object.fromEntries(STATS.map((k) => [k, o.stats[k]])))}`)
    stats.push(structuredClone(o.stats))
    o.destroy()
  }
  return { calls: named(r.calls), stats, queued }
}

const CARDS = {
  fast: { scale: 1, timestamps: true },
  slow: { scale: 150, timestamps: true },
  // units of 0.6 to 2.4 ms: over what may be packed, and several of them within the 12 ms that share a wait
  middle: { scale: 10, timestamps: true },
  'no-stamps': { scale: 1, timestamps: false },
  // the fast card's stamps in steps of 65,536 ns, as Chrome gives them without --enable-webgpu-developer-features: a
  // first band of 64 rows (0.012 ms) reads 0 or one step
  'fast-step': { scale: 1, timestamps: true, step: 65536 },
} as const
// a cold first shot with one other track, then warm shots with none, one and three
const SHOTS = [1, 0, 1, 3]
const before = (name: Exclude<keyof typeof CARDS, 'middle'>) =>
  named(readFileSync(new URL(`./calls/evidence-${name}.txt`, import.meta.url), 'utf8').trimEnd().split('\n'))

/** The calls that make the card's work and the reads, with nothing of how they are submitted, waited on or timed:
 * every object renamed by its first appearance here. Out: encoders and submits, the pace, waits and maps, the query
 * sets, and every buffer made to map or resolve (stagings and stamps) with their copies and destroys. In:
 * every buffer the passes or the reads use (its size, usage and bytes written), every bind group, every pass's
 * pipeline, bind group and dispatch in order, and each read's copy (its buffer and bytes, wherever it lands). */
const work = (calls: string[]) => {
  const out: string[] = []
  const hidden = new Set<string>()
  const names = new Map<string, string>()
  const name = (line: string) => line.replace(/#\d+/g, (id) => names.get(id) ?? names.set(id, `#${names.size + 1}`).get(id)!)
  for (const line of calls) {
    const head = line.trim().split(' ')[0]!
    const id = /#\d+/.exec(line)?.[0]
    if (['pace', 'submit', 'onSubmittedWorkDone', 'mapAsync', 'getMappedRange', 'unmap', 'resolveQuerySet', 'createCommandEncoder', 'finish'].includes(head) || line.startsWith('# stats')) continue
    if (head === 'createQuerySet' || (head === 'createBuffer' && Number(line.split(' ').at(-1)) & (1 | 512))) { hidden.add(id!); continue }
    if (head === 'destroy' && hidden.has(id!)) continue
    if (head === 'copyBufferToBuffer') {
      const [, src, , , , , size] = line.split(' ')
      if (!hidden.has(src!)) out.push(name(`copy ${src} ${size}`))
      continue
    }
    out.push(head === 'beginComputePass' ? 'pass' : name(line))
  }
  return out
}
const shotsOf = (calls: string[]) => {
  const out: string[][] = []
  for (const line of calls) { if (line.startsWith('# shot')) out.push([]); else out.at(-1)?.push(line) }
  return out
}
const count = (lines: string[], head: string) => lines.filter((l) => l.startsWith(head)).length
/** How many submits left before each wait. */
const waits = (calls: string[]) => {
  const out: number[] = []
  let sent = 0
  for (const line of calls) {
    if (line.startsWith('submit')) sent++
    if (line.startsWith('mapAsync') || line === 'onSubmittedWorkDone') { out.push(sent); sent = 0 }
  }
  return out
}

describe('the evidence\'s calls', () => {
  it('a card without timestamps: 4daadee\'s, call for call', async () => {
    const card = CARDS['no-stamps'], want = before('no-stamps')
    expect((await run(card, SHOTS)).calls).toEqual(want)
    // and with a packer of its own each shot (as the harness's golden cases run)
    expect((await run(card, SHOTS, false)).calls).toEqual(want)
  })

  it.for(['fast', 'middle'] as const)('a card without timestamps, its packer taught by a %s card: 4daadee\'s, call for call', async (name) => {
    // it neither packs nor shares a wait: a wall from submit to work done would time them all, not one band
    const taught = packerFor()
    await run(CARDS[name], [1, 0], taught)
    if (name === 'fast') expect(taught.room()).toBeGreaterThan(1)
    else expect(taught.alone()).toBe(true)
    expect((await run(CARDS['no-stamps'], SHOTS, taught)).calls).toEqual(before('no-stamps'))
  })

  it.for([['slow', true], ['slow', false], ['fast', true], ['fast', false], ['fast-step', true], ['fast-step', false]] as const)('a %s card (its packer carried: %s): 4daadee\'s passes, parameters and reads, in that order', async ([name, carried]) => {
    const { calls } = await run(CARDS[name], SHOTS, carried && packerFor())
    expect(calls).not.toEqual(before(name))
    const want = work(before(name))
    expect(want.length).toBeGreaterThan(3000)
    expect(work(calls)).toEqual(want)
  })

  it('every submit paced and every call awaited by one map on a fast card once it packs: a shot with shares 1 + 2 T', async () => {
    const { calls } = await run(CARDS.fast, SHOTS)
    const after = shotsOf(calls), was = shotsOf(before('fast'))
    // 4daadee: every band its own submit and every call's reads one more (31 + 1 for tau, 47 + 1 + 9 + 1 or 41 + 1 + 9 +
    // 1 a track); now the cold shot's first bands go alone, then each call is one submit
    expect(was.map((s) => count(s, 'submit'))).toEqual([86, 32, 79, 167])
    // (the review of 44821cc) a kind packs once a unit of it has run whole: the cold shot's first unit of each kind alone.
    // What follows shares its wait, where the cold shot had 27.
    expect(after.map((s) => waits(s).length)).toEqual([22, 1, 3, 7])
    for (const s of after.slice(1)) expect(count(s, 'onSubmittedWorkDone')).toBe(0)
    // a pace before every submit, on every card
    for (const c of [calls, (await run(CARDS.slow, SHOTS)).calls, (await run(CARDS.middle, SHOTS)).calls, before('no-stamps')]) {
      const heads = c.filter((l) => l === 'pace' || l.startsWith('submit')).map((l) => l.split(' ')[0])
      expect(heads.join(' ')).toBe('pace submit '.repeat(heads.length / 2).trim())
    }
  })

  it('on Chrome\'s clock of steps too: 1 + 2 T once warm, where a first band read as one step had stopped the packing', async () => {
    const p = packerFor()
    const { calls } = await run(CARDS['fast-step'], SHOTS, p)
    // 4daadee: 103, 32, 79, 167; the packing reading a band of 64 rows read as one step as its unit's 1.1 ms: 100, 31, 76,
    // 160
    expect(shotsOf(before('fast-step')).map((s) => count(s, 'submit'))).toEqual([103, 32, 79, 167])
    expect(shotsOf(calls).map((s) => waits(s).length).slice(1)).toEqual([1, 3, 7])
    expect(p.room()).toBeGreaterThan(10)
    // each 1080-row kind's unit as at most 0.4 ms (the 5090's 0.1 to 0.3, a step a band more)
    for (const k of ['warpRows', 'warpColumns', 'noiseDiff', 'lightDiff', 'pairBits', 'frontCounts']) expect(1080 * p.units[k]!.per).toBeLessThan(0.4)
  })

  it('the stats of a packed shot', async () => {
    const { stats } = await run(CARDS.fast, SHOTS)
    const s = stats[2]!
    // one track: tau's call, the fronts' two; 31 + 36 + 9 bands, each its own pass and two stamps
    expect({ submits: s.submits, paced: s.paced, reads: s.reads, timed: s.timed, bands: s.bands, over: s.over }).toEqual({ submits: 3, paced: 3, reads: 3, timed: 3, bands: 76, over: 0 })
    const reads = (2 * 1080 * 16 + 2 * 1080 + 16) * 4 + 8 * Math.ceil((1920 * 1080) / 7) * 4 + 6 * 3 * 48 * 27 * 2 * 4 + 3 * 16 * 4
    expect(s.readBytes).toBe(16 * 76 + reads)
    // the made-up card's clock runs only in passes: a submit's card time is its bands', and its wall too
    expect(s.gpuMs).toBeCloseTo(stats[2]!.waitMs, 9)
    expect(s.longestGpu).toBeLessThanOrEqual(AIM)
    expect(s.longestGpu).toBeGreaterThan(Math.max(...Object.values(s.longestOf)))
    expect(Object.keys(s.longestOf).sort()).toEqual(['cellMedians', 'frontCounts', 'lightDiff', 'noiseDiff', 'pairBits', 'scan', 'warpColumns', 'warpRows'])
    expect(s.longestOf.warpRows).toBeCloseTo(0.204, 9)
    // its ms a row: the kind's slowest band's, as before (the cold shot's band of rows 64 to 1,079)
    expect(s.perRow.warpRows).toBeCloseTo(0.192 / 1016, 12)
  })

  it('a pack\'s card time runs from its first pass to its last: the time between them counted, and a pack over its estimate', async () => {
    // 1 ms between two passes: about five bands (a pack is estimated a step over its bands' readings, and kept to within
    // 1.5 times and 1 ms)
    const { stats } = await run({ ...CARDS.fast, gap: 1_000_000 }, SHOTS)
    const s = stats[2]!
    const bands = Object.values(s.longestOf)
    expect(s.over).toBeGreaterThan(0)
    // a pack of n bands holds n - 1 gaps
    expect(s.gpuMs).toBeGreaterThan((s.bands - s.timed) * 1)
    expect(s.longestGpu).toBeGreaterThan(2 * Math.max(...bands))
    expect(s.submits).toBeGreaterThan(3)
    expect(stats.map((x) => x.long)).toEqual([0, 0, 0, 0])
  })

  it('a pack over twice the aim is counted, and the card packs no more: every band in its own submit', async () => {
    // 70 ms between two passes (the player's frames drawn inside a pack)
    const { calls, stats } = await run({ ...CARDS.fast, gap: 70_000_000 }, SHOTS)
    expect(stats[0]!.long).toBe(1)
    expect(stats.slice(1).map((x) => x.long)).toEqual([0, 0, 0])
    // 4daadee's bands, the reads of a call in its last band's submit
    for (const [k, n] of [31, 76, 160].entries()) expect(count(shotsOf(calls)[k + 1]!, 'submit')).toBe(n)
    expect(work(calls)).toEqual(work(before('fast')))
  })
})

describe('waits shared on a card that takes every band alone', () => {
  it('the bands of a fast card\'s recording, each its own submit, up to 16 or 12 ms before a wait', async () => {
    const { calls, stats } = await run(CARDS.middle, SHOTS)
    // the rows of a band are the same at both speeds: a whole unit is within the aim
    expect(work(calls)).toEqual(work(before('fast')))
    const shots = shotsOf(calls)
    // 4daadee waited 169, 63, 155 and 327 times: twice a band and once for each call's reads
    expect(shots.map((s) => waits(s).reduce((a, b) => a + b))).toEqual([83, 31, 76, 160])
    expect(shots.map((s) => waits(s).length)).toEqual([28, 4, 12, 28])
    for (const s of shots) expect(count(s, 'onSubmittedWorkDone')).toBe(0)
    expect(stats.map((s) => [s.bands, s.timed, s.submits, s.paced])).toEqual([83, 31, 76, 160].map((n) => [n, n, n, n]))
    // a warp's two passes, the difference and the scan are 5.2 ms estimated: twice that, and not the next warp's 2.1
    expect(waits(shots[1]!)).toEqual([8, 8, 8, 7])
  })

  it('a kind not timed yet goes alone, and a series holds 16 bands at most', async () => {
    // units of 0.3 to 0.7 ms on a card already judged slow
    const slow = packerFor()
    for (let i = 0; i < 3; i++) slow.seen(1, 40, true)
    const { calls } = await run({ scale: 3, timestamps: true }, [0, 0], slow)
    const [cold, warm] = shotsOf(calls).map(waits)
    // the first unit of each kind: 64 rows, then the rest
    expect(cold).toEqual([1, 1, 1, 1, 1, 1, 1, 16, 11])
    expect(warm).toEqual([16, 15])
  })

  it('charges pending colour uploads only until the first timestamp read', async () => {
    const slow = packerFor()
    slow.room = () => 0
    const uploads = vi.fn().mockReturnValueOnce(0).mockReturnValueOnce(8).mockReturnValueOnce(3).mockReturnValue(0)
    const { calls } = await run({ scale: 3, timestamps: true }, [0, 0, 0, 0], slow, uploads)
    const [, eight, three, none] = shotsOf(calls).map(waits)
    expect(eight).toEqual([8, 16, 7])
    expect(three).toEqual([13, 16, 2])
    expect(none).toEqual([16, 15])
    expect(uploads).toHaveBeenCalledTimes(4)
  })

  it('learns each band\'s time from its own stamps and tells the packer the first of a series', async () => {
    const p = packerFor(), seen = vi.spyOn(p, 'seen')
    const { calls, stats } = await run(CARDS.middle, [1, 0], p)
    // ten times the fast card's
    const fast = (await run(CARDS.fast, [1, 0])).stats[1]!.perRow
    for (const [kind, per] of Object.entries(fast)) expect(stats[1]!.perRow[kind], kind).toBeCloseTo(10 * per, 9)
    expect(p.units.warpRows).toEqual({ per: expect.closeTo((2.04 + STEP) / 1080, 12), bands: 1 })
    // every band of a series is priced, not only its first: by now each kind was read as one whole unit
    for (const [kind, u] of Object.entries(p.units)) expect(u.bands, kind).toBe(1)
    // a warm shot's four waits
    const all = seen.mock.calls.length
    const cold = packerFor(), told = vi.spyOn(cold, 'seen')
    await run(CARDS.middle, [1], cold)
    expect(waits(shotsOf(calls)[1]!)).toHaveLength(4)
    expect(all - told.mock.calls.length).toBe(4)
  })

  it('queues 12 ms at most by what the last packs took', async () => {
    // units of 0.24 to 0.96 ms
    const { calls, queued } = await run({ scale: 4, timestamps: true }, SHOTS)
    const sent = waits(calls)
    expect(Math.max(...queued.filter((_, i) => sent[i]! > 1))).toBeCloseTo(12, 0)
  })

  it('tells the packer of every pack, those behind another too', async () => {
    const p = packerFor(), seen = vi.spyOn(p, 'seen')
    const { calls } = await run(CARDS.fast, SHOTS, p)
    const packs = calls.join('\n').split('\nsubmit ').filter((s) => s.split('\nbeginComputePass ').length > 2).length
    expect(packs).toBeGreaterThan(calls.join('\n').split('\nmapAsync ').filter((s) => s.split('\nbeginComputePass ').length > 2).length)
    expect(seen.mock.calls.filter(([n]) => n > 1)).toHaveLength(packs)
  })

  it('packs again on a fast card whose first readings were slow', async () => {
    const p = packerFor()
    for (let i = 0; i < 3; i++) p.seen(1, 40, true)
    const { calls } = await run(CARDS.fast, SHOTS, p)
    expect(p.packs()).toBe(true)
    expect(waits(shotsOf(calls)[3]!)).toEqual(Array(7).fill(1))
    expect(work(calls)).toEqual(work(before('fast')))
  })

  // a warm shot of the middle card's, its pace or its device as `change` makes it
  const warm = async (change: (r: ReturnType<typeof recorder>, act: { pace: () => void }) => void, sign = () => 1) => {
    // the selection's pipelines have no rate
    const r = recorder({ rate: (label) => sign() * (rateOf(CARDS.middle.scale)(label) || 0), timestamps: true })
    vi.spyOn(performance, 'now').mockImplementation(r.now)
    const act = { pace: () => {} }
    const o = await orderOn(r.g, table, { tab: true, pace: () => { act.pace(); return undefined } })
    const frame = r.g.device.createBuffer({ size: 16, usage: 128 })
    const noise = () => o.noise(() => frame, [0, 2, 4, 6], Array.from({ length: 4 }, () => t(0.25, -0.5)))
    // nothing fills the made-up card's results
    await expect(noise()).rejects.toBe(NO_NOISE)
    const from = r.calls.length
    const perRow = structuredClone(o.stats.perRow)
    change(r, act)
    const end = () => { o.destroy(); frame.destroy(); expect(r.made.filter((b) => !b.destroyed)).toEqual([]) }
    return { r, o, noise, perRow, end, calls: () => r.calls.slice(from) }
  }

  it('stops a series at a cancelled submit and releases every buffer', async () => {
    const stop = new Error('seek')
    const { noise, calls, end } = await warm((_, act) => {
      let left = 3
      act.pace = () => { if (!left--) throw stop }
    })
    await expect(noise()).rejects.toBe(stop)
    expect(count(calls(), 'submit')).toBe(3)
    expect(count(calls(), 'mapAsync')).toBe(0)
    end()
  })

  it('releases every buffer when the device is lost behind a series', async () => {
    const lost = new Error('lost')
    const { noise, calls, end } = await warm((r) => {
      const create = r.device.createBuffer
      r.device.createBuffer = (d) => Object.assign(create(d), d.usage & 1 && { mapAsync: () => Promise.reject(lost) })
    })
    await expect(noise()).rejects.toBe(lost)
    expect(count(calls(), 'submit')).toBeGreaterThan(1)
    end()
  })

  it('a band whose stamps run backwards in a series does not learn the wait of the others', async () => {
    let left = Infinity
    const { noise, o, perRow, calls, end } = await warm(() => { left = 2 }, () => (left-- === 0 ? -1 : 1))
    await expect(noise()).rejects.toBe(NO_NOISE)
    expect(waits(calls())[0]).toBeGreaterThan(3)
    for (const [kind, per] of Object.entries(perRow)) expect(o.stats.perRow[kind], kind).toBeCloseTo(per, 12)
    end()
  })
})
