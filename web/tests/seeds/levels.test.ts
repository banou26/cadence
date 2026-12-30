import { expect, it, vi } from 'vite-plus/test'

import type { Seed } from '../../src/seeds/host.ts'
import type { Submitter } from '../../src/submit.ts'

import { storage } from '../../src/device.ts'
import { pacer } from '../../src/pace.ts'
import { IDENTITY_MATRIX, quantile, translation } from '../../src/seeds/host.ts'
import { alignPipes } from '../../src/seeds/align.ts'
import { seedsOn } from '../../src/seeds/index.ts'
import { LENGTHS, permutation, SHAPES, spectrumBytes, transformOn, transformPipes } from '../../src/seeds/transform.ts'
import { submitter, tally } from '../../src/submit.ts'
import { encode, recorder, watch } from '../render/recorder.ts'

it('expands the transform order without partitioning the line at each radix', () => {
  const reference = (line: number[]): number[] => {
    if (line.length === 1) return line
    const radix = line.length % 5 === 0 ? 5 : line.length % 3 === 0 ? 3 : 2
    return Array.from({ length: radix }, (_, r) => reference(line.filter((_, i) => i % radix === r))).flat()
  }
  const lengths = [1, 6, 30, ...LENGTHS]
  const expected = lengths.map((n) => Uint32Array.from(reference(Array.from({ length: n }, (_, i) => i))))
  using split = vi.spyOn(Array.prototype, 'filter')
  const actual = lengths.map(permutation)
  expect(split).not.toHaveBeenCalled()
  expect(actual).toEqual(expected)
  expect(() => permutation(7)).toThrow()
})

it('creates the single-scale settings only when asked and shares scale zero with the full search', async () => {
  const { g, calls } = recorder()
  const { device } = g
  using writes = vi.spyOn(device.queue, 'writeBuffer')
  const t = await transformOn(device)
  const scales = () => writes.mock.calls.flatMap(([, , data]) => {
    if (data.byteLength !== 32) return []
    const u = new Uint32Array(data as ArrayBuffer)
    return u[0] === 480 && u[1] === 270 && u[2] === 41 ? [u[4]] : []
  })
  expect(scales()).toEqual([0])
  const high = storage(device, 16), out = storage(device, 16)
  encode(g, ...[undefined, 0, 40, 17, 40].map(j => t.zoomed(high, out, j)))
  expect(scales()).toEqual([0, 40, 17])
  const groups = calls.filter(c => c.startsWith('  dispatchWorkgroups'))
  expect(groups).toEqual(['  dispatchWorkgroups 8 68 41', ...Array(4).fill('  dispatchWorkgroups 8 68 1')])
})

it.for([transformPipes, alignPipes])('shares concurrent compilation and retries a failure on the same device', async (make) => {
  const { g } = recorder()
  const { device } = g
  using compile = vi.spyOn(device, 'createComputePipelineAsync').mockRejectedValueOnce(new Error('first compile'))
  const first = make(device)
  const shared = make(device)
  const failures = await Promise.allSettled([first, shared])
  expect(failures.map(x => x.status)).toEqual(['rejected', 'rejected'])
  expect(shared).toBe(first)
  const retry = make(device)
  expect(retry).not.toBe(first)
  await retry
  const count = compile.mock.calls.length
  await make(device)
  expect(compile).toHaveBeenCalledTimes(count)
})

it('binds only the selected settings even beyond the uniform binding limit of 64 KiB', async () => {
  const { g, calls, stale } = recorder()
  const engine = await seedsOn(g)
  const frames = Array.from({ length: 360 }, () => storage(g.device, 16))
  const pairs = frames.slice(1).map((_, i): [number, number] => [i, i + 1])
  const tau = 4 / 255
  expect(Math.fround(tau * tau)).not.toBe(Math.fround(Math.fround(tau) ** 2))
  expect(Math.fround(1 / tau)).not.toBe(Math.fround(1 / Math.fround(tau)))
  const binds = vi.spyOn(g.device, 'createBindGroup')
  const writes = vi.spyOn(g.device.queue, 'writeBuffer')
  const sub = submitter(g, pacer())
  const timing = tally()
  await engine.bounds(frames, pairs, tau, sub, timing)
  await sub.settle(timing)
  expect(writes).toHaveBeenCalledTimes(1)
  const [buffer, , data] = writes.mock.calls[0]!
  const view = new DataView(data as ArrayBuffer)
  expect(view.byteLength).toBeGreaterThan(65536)
  expect(binds).toHaveBeenCalledTimes(pairs.length)
  for (const [i, [d]] of binds.mock.calls.entries()) {
    const settings = [...d.entries].find((e) => e.binding === 2)!.resource as GPUBufferBinding
    expect(settings.buffer).toBe(buffer)
    expect(settings.size).toBe(32)
    const at = settings.offset!
    expect(at % 256).toBe(0)
    expect(view.getFloat32(at + 8, true)).toBe(Math.fround(tau * tau))
    expect(view.getFloat32(at + 12, true)).toBe(Math.fround(1 / tau))
    expect(view.getUint32(at + 20, true)).toBe(i)
  }
  expect(calls.filter((c) => c === '  dispatchWorkgroups 15 135')).toHaveLength(pairs.length)
  expect(stale).toEqual([])
})

it('groups fast transforms in playback without changing dispatch order or timing them individually', async () => {
  let now = 0
  using _clock = vi.spyOn(performance, 'now').mockImplementation(() => (now += 0.01))
  const pairs: [number, number][] = [[0, 1], [1, 2], [3, 4], [4, 3]]
  const run = async (live: boolean) => {
    const sequence: string[] = []
    const r = recorder({ timestamps: true, rate: label => { sequence.push(label); return 1 } })
    const engine = await seedsOn(r.g)
    const frames = Array.from({ length: 5 }, () => storage(r.g.device, 16))
    let turns = 0
    const sub = submitter(r.g, pacer(12, 'refine'), live ? () => { turns++ } : undefined)
    const timing = tally()
    const result = await engine.seedsFor(frames, pairs, sub, timing)
    const { submits, gpu, waits } = await sub.settle(timing)
    const timed = r.calls.filter(c => c.startsWith('beginComputePass ') && c.includes(' stamps '))
    const stamps = r.calls.filter(c => c.startsWith('resolveQuerySet')).reduce((n, line) => n + Number(line.split(' ')[3]) / 2, 0)
    expect(stamps).toBe(timed.length)
    const reads = r.calls.filter(c => c.startsWith('getMappedRange')).length
    const dispatches = r.calls.filter(c => c.startsWith('  dispatchWorkgroups'))
    const timedSubmits = new Set(timed.map(c => c.split(' ')[2])).size
    expect(reads).toBe(timedSubmits + 2)
    if (live) expect(turns).toBe(submits)
    expect(waits).toBe(2)
    return { result, sequence, dispatches, submits, gpu, stamps, timedSubmits, reads }
  }
  const full = await run(false), live = await run(true)
  expect(live.result).toEqual(full.result)
  expect(live.sequence).toEqual(full.sequence)
  expect(live.dispatches).toEqual(full.dispatches)
  // Each workgroup covers a 64 by 4 tile, including the last partial tile in each direction.
  expect(live.dispatches.filter((d) => d === '  dispatchWorkgroups 8 68 41')).toHaveLength(pairs.length)
  expect(live.submits).toBeLessThan(full.submits)
  expect(full.gpu).toHaveProperty('scale columns')
  expect(full.gpu).toHaveProperty('scale rows')
  expect(live.gpu).not.toHaveProperty('scale rows')
  expect(live.gpu).toHaveProperty('zoom Q')
  expect(live.gpu).toHaveProperty('zoom H')
  // Five frames with one level pass and one transform per shape. Each pair
  // has one window pass per shape and five independent scale passes.
  const fixed = 5 * (1 + SHAPES.length) + pairs.length * (SHAPES.length + 5)
  expect(full.stamps - live.stamps).toBe(fixed)
  expect(live.timedSubmits).toBeLessThan(live.stamps)
  expect(full.reads - live.reads).toBe(fixed + live.stamps - live.timedSubmits)
})

it('uses two large buffers for all cross powers, window surfaces and zoom maps', async () => {
  const { g, made } = recorder()
  await transformOn(g.device)
  const bytes = 41 * spectrumBytes(270, 480)
  const large = made.filter((b) => b.bytes >= 480 * 270 * 4)
  expect(large.map((b) => b.bytes)).toEqual([bytes, bytes])
  expect(large.every((b) => !b.destroyed)).toBe(true)
})

it('reuses and releases the diagnostic line indices without taking the caller’s data', async () => {
  const { g, made } = recorder()
  const t = await transformOn(g.device)
  const data = storage(g.device, 4 * 960 * 16)
  const before = made.length
  encode(g, t.lines(960, 2, data, false), t.lines(960, 2, data, true), t.lines(480, 4, data, false))
  expect(made.slice(before).filter(b => b.bytes === 64 || b.bytes === 128).map(b => b.bytes)).toEqual([64, 128])
  t.destroy()
  expect(made.filter(b => !b.destroyed)).toHaveLength(1)
  data.destroy()
  expect(made.every(b => b.destroyed)).toBe(true)
})

it('uses only two frames of scratch storage for neighbouring, disjoint and reversed pairs', async () => {
  const { g, made } = recorder()
  const engine = await seedsOn(g)
  const frames = Array.from({ length: 6 }, () => storage(g.device, 16))
  const sub = submitter(g, pacer(), () => undefined)
  const sizes = async (pairs: [number, number][]) => {
    const before = made.length
    const timing = tally()
    await engine.seedsFor(frames, pairs, sub, timing)
    await sub.settle(timing)
    // The slots and alignment jobs depend on pair count. Only maps and spectra reach this size.
    const scratch = made.slice(before).filter((b) => b.bytes >= 480 * 270 * 4)
    expect(scratch.length).toBeGreaterThan(0)
    expect(scratch.filter((b) => !b.destroyed)).toEqual([])
    return scratch.map((b) => b.bytes)
  }
  const one = await sizes([[0, 1]])
  expect(one).not.toContain(41 * 480 * 270 * 4)
  // Two half-resolution maps per frame. No extra, same-sized correlation surface for the full window.
  expect(one.filter(bytes => bytes === 960 * 540 * 4)).toHaveLength(4)
  expect(await sizes([[0, 1], [1, 2], [3, 4], [4, 3], [4, 3], [5, 3]])).toEqual(one)
})

it('releases the current and spare frame when the next pair is interrupted', async () => {
  const { g, made } = recorder()
  const engine = await seedsOn(g)
  const frames = Array.from({ length: 4 }, () => storage(g.device, 16))
  const sender = submitter(g, pacer(), () => undefined)
  let levels = 0
  const sub: Submitter = {
    ...sender,
    fixed: async (jobs, timing) => {
      for (const [name] of jobs) if (name === 'levels' && ++levels === 3) throw new Error('interrupted')
      await sender.fixed(jobs, timing)
    },
  }
  const before = made.length
  await expect(engine.seedsFor(frames, [[0, 1], [2, 3]], sub, tally())).rejects.toThrow('interrupted')
  expect(made.slice(before).filter((b) => !b.destroyed && b.bytes >= 480 * 270 * 4)).toEqual([])
})

it.for(['zoom', 'chosen'])('reuses only the two current source levels in %s refinement', async (mode) => {
  const { g, calls } = recorder()
  const { device } = g
  const names = new Map<GPUBindGroupLayout, string>()
  const compile = device.createComputePipelineAsync.bind(device)
  device.createComputePipelineAsync = async (descriptor) => {
    const p = await compile(descriptor)
    names.set(p.getBindGroupLayout(0), p.label)
    return p
  }
  const engine = await seedsOn(g)
  const frames = Array.from({ length: 8 }, () => storage(device, 16))
  const list: [number, number][] = [[0, 1], [1, 2], [2, 3], [5, 6], [5, 6], [6, 5], [7, 6]]
  const half: number[] = [], quarter: number[] = []
  const sources = new Map<number, { name: string, buffers: GPUBuffer[] }>()
  const levels = new Map<GPUBuffer, string>()
  const bind = device.createBindGroup.bind(device)
  let refining = mode === 'chosen'
  device.createBindGroup = (descriptor) => {
    const group = bind(descriptor)
    const name = names.get(descriptor.layout)
    if (refining && name && ['halveFrame', 'halveMap', 'sums'].includes(name)) {
      const buffers: GPUBuffer[] = []
      for (const e of descriptor.entries) buffers[e.binding] = (e.resource as GPUBufferBinding).buffer
      sources.set((group as unknown as { id: number }).id, { name, buffers })
    }
    return group
  }
  const sub: Submitter = {
    ...submitter(g, pacer()),
    readBack: async (_t, entries) => {
      refining = true
      // Keep one translation in every pair and fit all chosen points in a single piece.
      const words = new Uint32Array(entries.reduce((n, [, size]) => n + size / 4, 0))
      if (mode === 'chosen') words.fill(4096)
      return words.buffer
    },
  }
  if (mode === 'zoom') await engine.seedsFor(frames, list, sub, tally())
  else {
    const seeds: Seed[] = [{ model: 'identity', matrix: IDENTITY_MATRIX }, { model: 'translation', matrix: translation(2, 0) }]
    await engine.pairsPasses(frames, list.map(() => seeds), list, 4 / 255, false, sub, tally(), undefined, 1)
  }
  // A fit can be bound before its reduction runs. Follow the slots at use, including a reused binding.
  const reads: string[][] = []
  for (const line of calls) {
    const id = /^  setBindGroup 0 #(\d+)$/.exec(line)?.[1]
    const src = id && sources.get(Number(id))
    if (!src) continue
    const { name, buffers } = src
    if (name === 'halveFrame') {
      const n = frames.indexOf(buffers[0]!)
      half.push(n)
      levels.set(buffers[2]!, 'H' + n)
    } else if (name === 'halveMap') {
      const n = Number(levels.get(buffers[1]!)!.slice(1))
      quarter.push(n)
      levels.set(buffers[2]!, 'Q' + n)
    } else {
      reads.push([levels.get(buffers[2]!)!, levels.get(buffers[3]!)!])
    }
  }
  expect(half).toEqual([0, 1, 2, 3, 5, 6, 7])
  expect(quarter).toEqual(mode === 'zoom' ? half : [])
  expect(levels.size).toBe(mode === 'zoom' ? 4 : 2)
  const passes = mode === 'zoom' ? ['Q', 'H'] : ['H']
  expect([...sources.values()].filter((x) => x.name === 'sums')).toHaveLength(list.length * passes.length)
  expect(reads).toEqual(list.flatMap(([a, b]) => passes.flatMap((p) => Array.from({ length: 10 }, () => [p + a, p + b]))))
})

it('reuses only the identity energy within the same refinement', async () => {
  const r = recorder()
  const calls = watch(r, 0)
  using bindings = vi.spyOn(r.device, 'createBindGroup')
  const engine = await seedsOn(r.g)
  const frames = [storage(r.g.device, 16), storage(r.g.device, 16)]
  const sub: Submitter = {
    ...submitter(r.g, pacer()),
    readBack: async (_t, entries) => new Uint32Array(entries.reduce((n, [, bytes]) => n + bytes / 4, 0)).fill(4096).buffer,
  }
  const moving: Seed = { model: 'translation', matrix: translation(2, 0) }
  const still: Seed = { model: 'identity', matrix: IDENTITY_MATRIX }
  using groups = vi.spyOn(sub, 'group')
  for (const [first, b] of [[still, 1], [moving, 1], [still, 0], [still, 1]] as const) {
    groups.mockClear()
    const at = r.calls.length, start = bindings.mock.calls.length
    await engine.pairsPasses(frames, [[first, moving]], [[0, b]], 4 / 255, false, sub, tally())
    const sent = calls(at)
    const direct = first === still
    const weights = groups.mock.calls.filter(([name]) => name === 'energies')
      .map(([, jobs]) => jobs.map((job) => typeof job === 'function' ? 1 : job[1]))
    expect(weights).toEqual(direct ? [[3], [2], [2]] : [[3], [3], [3]])
    expect(sent.filter((x) => x.label === 'prepRange')).toHaveLength(direct ? 1 : 3)
    const reads = bindings.mock.calls.slice(start).map(([d]) =>
      new Map([...d.entries].map((e) => [e.binding, (e.resource as GPUBufferBinding).buffer])))
    const scoring = reads.filter((m) => m.get(1) === frames[0] && m.has(8))
    expect(scoring).toHaveLength(3)
    for (const m of scoring) expect(m.get(2)).toBe(frames[b])
    const scoringJobs = sent.filter((x) => x.label === 'energies' || x.label === 'direct energies')
    expect(scoringJobs.map(x => x.across)).toEqual(direct ? [254, 127, 127] : [254, 254, 254])
    const flags = scoringJobs.map((x) => [x.label, x.words[3]])
    const later = direct ? ['direct energies', 1] : ['energies', 0]
    expect(flags).toEqual([['energies', 0], later, later])
  }
  for (const frame of frames) frame.destroy()
  expect(r.stale).toEqual([])
})

it('reuses transform bindings through one pair list only, keeping inputs and peak offsets separate', async () => {
  const { g, calls, stale } = recorder()
  const engine = await seedsOn(g)
  const frames = Array.from({ length: 10 }, () => storage(g.device, 16))
  const sub = submitter(g, pacer())
  const run = async () => {
    const start = calls.length
    const timing = tally()
    await engine.seedsFor(frames, Array.from({ length: 9 }, (_, i) => [i, i + 1]), sub, timing)
    await sub.settle(timing)
    const list = calls.slice(start)
    const fixed = list.slice(0, list.findIndex((line) => line.startsWith('mapAsync ')))
    const made = fixed.filter((line) => line.startsWith('createBindGroup ')).length
    const used = fixed.filter((line) => line.startsWith('  setBindGroup ')).length
    expect(made).toBeGreaterThanOrEqual(10 + 5 * 9)
    expect(made).toBeLessThan(used / 2)
    return { made, used }
  }
  const first = await run()
  expect(await run()).toEqual(first)
  expect(calls.filter(line => /^createBuffer #\d+ 1792 /.test(line))).toHaveLength(0)
  expect(stale).toEqual([])
})

it('reads both ranks of each noise pick in each round from adjacent states', async () => {
  const { g } = recorder()
  const engine = await seedsOn(g)
  const frames = Array.from({ length: 4 }, () => storage(g.device, 16))
  let round = 0
  const sub: Submitter = {
    ...submitter(g, pacer()),
    readBack: async (_t, entries) => {
      const buffer = new ArrayBuffer(entries.reduce((n, [, bytes]) => n + bytes, 0))
      if (entries.length === 1) return buffer
      expect(entries.map(([, bytes]) => bytes)).toEqual([64, 16, 32, 64, 16, 32])
      const u = new Uint32Array(buffer), f = new Float32Array(buffer)
      round++
      for (const i of [0, 1]) {
        const at = 28 * i
        u[at + 1] = 9000 + i
        u[at + 16] = 101
        f[at + 20] = (round + i) / 128
        f[at + 24] = (round + i + 1) / 128
      }
      return buffer
    },
  }
  const result = await engine.noise(frames, [20000, 0, 20000], sub, tally(), new Map())
  const value = (i: number) => quantile(101, i / 128, (i + 1) / 128)
  expect(result.gains).toEqual([9000, undefined, 9001])
  expect(result.rounds).toEqual([8 / 3 / 255, (value(1) + value(2)) / 2, (value(2) + value(3)) / 2])
})

it('submits both measured zoom fits with the two source reductions once their costs fit', async () => {
  const r = recorder({ timestamps: true, rate: () => 10 })
  const engine = await seedsOn(r.g)
  const frames = [storage(r.g.device, 16), storage(r.g.device, 16)]
  const pace = pacer(12)
  for (const name of ['halves', 'zoom Q', 'zoom H']) pace.took(name, 1, 0.1, true, true)
  const sender = submitter(r.g, pace, () => undefined)
  const stats = tally()
  await engine.seedsFor(frames, [[0, 1]], sender, stats)
  const result = await sender.settle(stats)
  // Both frames and the correlation are still cold. Two readbacks enclose the zoom fits.
  const preparation = 2 * (1 + SHAPES.length) + SHAPES.length + 5
  expect(result.submits).toBe(preparation + 1 + 2)
  expect(result.gpu).toHaveProperty('halves')
  expect(result.gpu).toHaveProperty('zoom Q')
  expect(result.gpu).toHaveProperty('zoom H')
  expect(r.stale).toEqual([])
  for (const frame of frames) frame.destroy()
})
