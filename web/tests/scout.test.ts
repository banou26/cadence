import { expect, it, vi } from 'vite-plus/test'

import { storage } from '../src/device.ts'
import { H, PIXELS, POINTS, W, noisePicks } from '../src/host.ts'
import { scout } from '../src/scout/index.ts'
import { prices } from '../src/stream/price.ts'
import { recorder } from './render/recorder.ts'

it('counts each linked pair in one pass and only stores a full identity reading on request', async () => {
  const { g, calls, made, stale } = recorder()
  const frames = Array.from({ length: 6 }, () => storage(g.device, 16))
  const residuals = () => made.filter((m) => m.bytes === POINTS * 4)
  const s = await scout(g, undefined, undefined, true)
  const before = calls.length
  const result = await s.run(frames, undefined, { deferStill: true })
  expect(result.bound?.counts).toHaveLength(5)
  const dispatches = calls.filter((c) => c.startsWith('  dispatchWorkgroups '))
  expect(dispatches).toHaveLength(result.picks!.length + 5)
  expect(dispatches.slice(-5)).toEqual(Array(5).fill('  dispatchWorkgroups 15 135'))
  expect(calls.slice(before).filter((c) => c.startsWith('writeBuffer '))).toHaveLength(2)
  expect(residuals()).toHaveLength(0)
  expect(await s.reading(frames[0]!, frames[1]!)).toHaveLength(POINTS)
  expect(residuals().length).toBeGreaterThan(0)
  expect(residuals().every((m) => m.destroyed)).toBe(true)
  expect(stale).toEqual([])
})

it('starts the live scout with only the identity pipelines and can still measure luma stillness on request', async () => {
  const { g, calls } = recorder()
  const compiled = () => calls.filter((line) => line.startsWith('createComputePipelineAsync ')).map((line) => line.split(' ')[2])
  const s = await scout(g, undefined, undefined, true)
  expect(compiled()).toEqual(['reading', 'bound'])
  const frames = Array.from({ length: 6 }, () => storage(g.device, 16))
  expect((await s.run(frames, undefined, { deferStill: true })).still).toBeUndefined()
  expect(compiled()).toEqual(['reading', 'bound'])
  expect((await s.run(frames)).still?.pairs).toHaveLength(8)
  expect((await s.run(frames)).verdict).toBe('still')
  expect(compiled()).toHaveLength(6)
  expect(new Set(compiled())).toEqual(new Set(['bound', 'choose', 'count', 'histogram', 'reading', 'samples']))
})

it('makes the lists of the still test only for a run that tests stillness, and only once', async () => {
  const { g, made } = recorder()
  const lists = () => made.filter((m) => m.bytes === 8 * Math.ceil(PIXELS / 7) * 4 || m.bytes === 8 * 256 * 4)
  const s = await scout(g)
  const frames = Array.from({ length: 6 }, () => storage(g.device, 16))
  expect((await s.run(frames, undefined, { deferStill: true })).still).toBeUndefined()
  expect(lists()).toHaveLength(0)
  expect((await s.run(frames)).still?.pairs).toHaveLength(8)
  expect((await s.run(frames)).verdict).toBe('still')
  expect(lists()).toHaveLength(2)
  expect(lists().some((m) => m.destroyed)).toBe(false)
  await s.destroy()
  expect(made.filter((m) => !m.destroyed)).toHaveLength(frames.length)
  for (const frame of frames) frame.destroy()
})

// Pairs four pictures apart over a shot of 120. The first 20 are at rest, so 80 of its 119 steps are.
const closer = Array.from({ length: 29 }, (_, q) => ({ a: 4 * q, b: 4 * q + 4, skipped: false, B: 0, candidates: [
  { model: 'identity' as const, matrix: [], support: q < 20 ? POINTS : 0 },
] }))
const picksAtRest = noisePicks(120).picks.filter((p) => p < 80).length

// The live loop prices a pan by this count (src/stream/price.ts). Without it the loop would begin every shot again.
it.for([
  { what: 'every pair of neighbours', frames: 48, moves: true, searched: 47 },
  { what: 'every second frame and 24 picks', frames: 96, moves: true, searched: 47 + 24 },
  { what: 'every fourth frame and 24 picks', frames: 120, moves: true, searched: 29 + 24 },
  { what: 'only the picks when no pair can move', frames: 48, moves: false, searched: 24 },
  { what: 'the steps of a closer look that were not at rest, and the other picks', frames: 120, moves: true, searched: 39 + picksAtRest, closer },
  { what: 'only those steps where no pick can move', frames: 120, moves: true, slow: true, searched: 39, closer },
])('counts the pairs it searched and times them without making their programs: $what', async ({ frames, moves, slow, searched, closer }) => {
  const r = recorder(), device = r.device as unknown as GPUDevice
  let wall = 0, reads = 0
  using _clock = vi.spyOn(performance, 'now').mockImplementation(() => wall)
  const pipeline = device.createComputePipelineAsync.bind(device), buffer = device.createBuffer.bind(device)
  const submit = device.queue.submit.bind(device.queue)
  device.createComputePipelineAsync = (d) => {
    wall += 1_000_000
    return pipeline(d)
  }
  device.queue.submit = (c) => {
    wall += 1
    submit(c)
  }
  // Every point moves in every pick (none does in a slow pan). The picks take five reads, then the bound of the linked pairs is asked.
  device.createBuffer = (d) => {
    const b = buffer(d)
    b.getMappedRange = () => {
      reads++
      return new Uint32Array(d.size / 4).fill(slow && reads === 1 || !moves && reads > 5 ? 0 : POINTS).buffer
    }
    return b
  }
  const s = await scout(r.g)
  const found = await s.run(Array.from({ length: frames }, () => storage(device, 16)), undefined, { seeds: true, deferStill: true, closer })
  expect(found.searched).toBe(searched)
  expect(found.pairs?.filter((p) => p.skipped)).toHaveLength(closer ? 80 : moves ? 0 : found.pairs!.length)
  // A submit takes 1 ms here and a program 1,000 seconds. The search makes 44 of them on its first shot.
  expect(found.searchMs).toBeGreaterThan(searched)
  expect(found.searchMs).toBeLessThan(1_000_000)
  expect(wall).toBeGreaterThan(44_000_000)

  // At 1 ms a pair and a frame, the live loop keeps enough time free for the whole search, and behind a closer look for the next
  // pan. (One over 48 pictures that steps on twos or threes is searched from picture to picture and can cost more than its price.)
  const price = prices(() => 0)
  for (const stage of ['linked', 'checked'] as const) price.took(stage, 1, 1)
  for (const stage of ['pair', 'linked', 'checked'] as const) price.took(stage, 100, 100)
  const next = closer ? price.pan(frames)!.checked : 0
  expect(price.pan(frames, closer)!.checked - next - 2 * frames).toBeGreaterThanOrEqual(searched)
})

it('shares only the fixed thresholds across successive shots and binds the full pair index', async () => {
  const { g, calls, stale } = recorder()
  const frames = Array.from({ length: 360 }, () => storage(g.device, 16))
  const scan = await scout(g, undefined, undefined, true)
  using writes = vi.spyOn(g.device.queue, 'writeBuffer')
  using bindings = vi.spyOn(g.device, 'createBindGroup')
  const settings = new Set<GPUBuffer>()
  for (const n of [6, 48, 360, 13, 47]) {
    bindings.mockClear()
    const result = await scan.run(frames.slice(0, n), undefined, { deferStill: true })
    const picks = result.picks!.length
    expect(bindings.mock.calls).toHaveLength(picks + result.bound!.counts.length)
    for (const [i, [descriptor]] of bindings.mock.calls.entries()) {
      const range = [...descriptor.entries].find((e) => e.binding === 2)!.resource as GPUBufferBinding
      const source = writes.mock.calls.find(([buffer]) => buffer === range.buffer)![2]
      const words = new DataView(source as ArrayBuffer, range.offset, 32)
      const tau = i < picks ? Math.fround(4 / 255) : 8 / 3 / 255
      expect(words.getFloat32(8, true)).toBe(Math.fround(tau * tau))
      expect(words.getFloat32(12, true)).toBe(Math.fround(1 / tau))
      expect(words.getUint32(20, true)).toBe(i < picks ? i : i - picks)
      settings.add(range.buffer)
    }
  }
  expect(settings.size).toBe(2)
  expect(writes).toHaveBeenCalledTimes(2)
  expect(calls.some(s => s.startsWith('submit '))).toBe(true)
  expect(stale).toEqual([])
})

it.for([false, true])('keeps one identity grid when motion search starts and isolates a diagnostic threshold, timestamps %s', async (timestamps) => {
  const { g, made, stale } = recorder({ timestamps, rate: () => 1 })
  const { device } = g
  const create = device.createBuffer.bind(device)
  using writes = vi.spyOn(device.queue, 'writeBuffer')
  using _create = vi.spyOn(device, 'createBuffer').mockImplementation((d) => {
    const b = create(d)
    if (d.usage & GPUBufferUsage.MAP_READ) b.getMappedRange = () => new Uint32Array(d.size / 4).fill(POINTS).buffer
    return b
  })
  const frames = Array.from({ length: 6 }, () => storage(device, 16))
  const scan = await scout(g, undefined, undefined, true)
  const result = await scan.run(frames, { tau: 0.123, stride: 1 }, { deferStill: true, seeds: true })
  expect(result.bound?.source).toBe('given')
  expect(result.searched).toBeGreaterThan(0)
  const grids = writes.mock.calls.filter(([, , data]) => data.byteLength === (W + H) * 4)
  expect(grids).toHaveLength(1)
  const diagnostic = writes.mock.calls.filter(([, , data]) => data instanceof ArrayBuffer && data.byteLength >= 32 &&
    new DataView(data).getFloat32(0, true) === Math.fround(0.123))
  expect(diagnostic).toHaveLength(1)
  expect(made.find(b => b.id === (diagnostic[0]![0] as GPUBuffer & { id: number }).id)?.destroyed).toBe(true)
  expect(made.filter((b) => !b.destroyed && b.bytes > 20_000_000)).toHaveLength(2)
  await scan.destroy()
  expect(made.filter((b) => !b.destroyed)).toEqual(made.slice(0, frames.length))
  for (const frame of frames) frame.destroy()
  expect(stale).toEqual([])
})

it('waits for a search whose first submission callback asks the scout to close', async () => {
  const { g, made, stale } = recorder()
  const frames = Array.from({ length: 6 }, () => storage(g.device, 16))
  const pause = Promise.withResolvers<void>()
  let closing: Promise<void> | undefined
  const scan = await scout(g, undefined, () => {
    if (closing) return
    closing = scan.destroy()
    return pause.promise
  }, true)
  const running = scan.run(frames, undefined, { deferStill: true })
  await new Promise(resolve => setTimeout(resolve, 0))
  try {
    expect(closing).toBeDefined()
    expect(made.some(b => b.destroyed)).toBe(false)
  } finally {
    pause.resolve()
    await running
    await closing
    for (const frame of frames) frame.destroy()
  }
  expect(stale).toEqual([])
  expect(made.every(b => b.destroyed)).toBe(true)
})

it.for([false, true])('finishes the active scout before releasing its own buffers, interrupted %s', async (interrupted) => {
  const { g, made, stale } = recorder()
  const frames = Array.from({ length: 5 }, () => storage(g.device, 16))
  const next = await scout(g, undefined, undefined, true)
  const before = made.length
  const pause = Promise.withResolvers<void>()
  const entered = Promise.withResolvers<void>()
  const scan = await scout(g, undefined, () => { entered.resolve(); return pause.promise }, true)
  const running = scan.run(frames, undefined, { deferStill: true })
  await entered.promise
  const closed = scan.destroy()
  expect(scan.destroy()).toBe(closed)
  await expect(scan.run(frames)).rejects.toThrow('Closed scout')
  expect(made.slice(before).some((b) => b.destroyed)).toBe(false)
  if (interrupted) {
    pause.reject(new Error('interrupted'))
    await expect(running).rejects.toThrow('interrupted')
  } else {
    pause.resolve()
    expect((await running).bound?.source).toBe('free')
  }
  await closed
  expect(made.slice(before).every((b) => b.destroyed)).toBe(true)
  expect((await next.run(frames, undefined, { deferStill: true })).bound?.source).toBe('free')
  await next.destroy()
  expect(made.filter((b) => !b.destroyed)).toEqual(made.slice(0, frames.length))
  expect(stale).toEqual([])
  for (const frame of frames) frame.destroy()
})
