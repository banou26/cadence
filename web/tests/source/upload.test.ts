import { afterEach, expect, it, vi } from 'vite-plus/test'

import { cutsOn } from '../../src/analyse/cuts-gpu.ts'
import { frameSource } from '../../src/source/index.ts'
import { engine } from '../../src/render/index.ts'
import { units16 } from '../../src/source/host.ts'
import { planeWindow } from '../../src/stream/planes.ts'
import { cellsOn, i420On } from '../../src/source/i420.ts'
import { i420Layout, REFERENCE } from '../../src/source/size.ts'
import { recorder } from '../render/recorder.ts'

afterEach(() => vi.restoreAllMocks())

const BULK = 4 * 1024 * 1024

const measured = async (direct = 1, padded = 0.1, size = REFERENCE, display = false, depth: 8 | 10 = 8) => {
  const { g, made, stale } = recorder()
  const bytes = i420Layout(size, depth).bytes
  const reader = display ? await cellsOn(g, depth, size, size) : await i420On(g, depth, true, size)
  const data = new Uint8Array(bytes + 10).fill(201).subarray(3, bytes + 3)
  const copies: { at: number, length: number, first: number, last: number, padding: boolean, source: ArrayBufferLike }[] = []
  let now = 0
  vi.spyOn(performance, 'now').mockImplementation(() => now)
  vi.spyOn(g.device.queue, 'writeBuffer').mockImplementation((target, at, src, offset = 0, count) => {
    const slice = ArrayBuffer.isView(src)
      ? new Uint8Array(src.buffer, src.byteOffset + offset, count ?? src.byteLength - offset)
      : new Uint8Array(src, offset, count)
    expect(at + slice.length).toBeLessThanOrEqual(target.size)
    expect(slice.length % 4).toBe(0)
    const used = Math.min(bytes - at, slice.length)
    copies.push({ at, length: slice.length, first: slice[0]!, last: slice[used - 1]!,
      padding: slice.subarray(used).every((n) => !n), source: slice.buffer })
    now += slice.length === BULK ? padded : direct
  })
  const layer = {} as GPUTextureView
  const put = (view = data) => 'pack' in reader ? reader.pack(view, layer) : reader.convert(view)
  const close = () => {
    reader.destroy()
    expect(made.every((b) => b.destroyed)).toBe(true)
    expect(stale).toEqual([])
  }
  return { put, data, bytes, copies, close }
}

it('reuses one zero-padded copy only after slow writes to the unscaled analysis grid', async () => {
  const { data, put, copies, bytes, close } = await measured()
  try {
    expect(() => put(data.subarray(1))).toThrow('incomplete')
    expect(copies).toHaveLength(0)
    for (let i = 1; i <= 10; i++) put(data.fill(i))
    expect(copies.slice(0, 3).map(c => c.length)).toEqual([bytes, bytes, bytes])
    const bulk = copies.slice(3)
    expect(bulk.map(c => c.length)).toEqual(Array(7).fill(BULK))
    expect(new Set(bulk.map(c => c.source)).size).toBe(1)
    expect(copies.map(c => c.last)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    expect(copies.every(c => c.first === c.last && c.padding && c.at === 0)).toBe(true)
    expect(() => put(new Uint8Array(bytes + 1))).toThrow('incomplete')
  } finally { close() }
})

it.for([8, 10] as const)('keeps resized %i-bit input tight through the last partial word of a sliced picture', async (depth) => {
  const size = depth === 8 ? { width: 1919, height: 1079 } : { width: 1279, height: 719 }
  const { data, put, copies, bytes, close } = await measured(1, 0.1, size, false, depth)
  try {
    expect(bytes % 4).not.toBe(0)
    for (let i = 1; i <= 10; i++) put(data.fill(i))
    expect(copies.map(c => c.length)).toEqual(Array(10).fill([bytes - bytes % 4, 4]).flat())
    expect(copies.map(c => c.at)).toEqual(Array(10).fill([0, bytes - bytes % 4]).flat())
    expect(copies.every((c, i) => c.first === 1 + Math.floor(i / 2) && c.first === c.last && c.padding)).toBe(true)
  } finally { close() }
})

it.for([
  [0, 0, false, 0],
  [0.1, 0.01, false, 0],
  [1, 0.5, false, 4],
  [1, 2, false, 4],
  [1, 0.1, true, 0],
] as const)('leaves quick writes and display alone and abandons slow padding, %j', async ([direct, padded, display, expected]) => {
  const { put, data, copies, close } = await measured(direct, padded, REFERENCE, display)
  try {
    for (let i = 0; i < 12; i++) put()
    expect(copies.filter(c => c.length === BULK)).toHaveLength(expected)
    expect(copies.at(-1)!.source).toBe(data.buffer)
  } finally { close() }
})

it.for([
  [1280, 720, 8, 1_382_400],
  [2273, 1230, 8, 4_194_300],
  [2048, 1365, 8, 4_194_304],
  [1920, 1080, 10, 6_220_800],
  [3840, 2160, 8, 12_441_600],
] as const)('never pads resized inputs or pictures already at the bulk threshold, %j', async ([width, height, depth, length]) => {
  const { put, bytes, data, copies, close } = await measured(1, 0.1, { width, height }, false, depth)
  try {
    expect(bytes).toBe(length)
    for (let i = 0; i < 9; i++) put()
    expect(copies).toHaveLength(9)
    expect(copies.every(c => c.length === length && c.source === data.buffer)).toBe(true)
  } finally { close() }
})

it.for([8, 10] as const)('converts %i-bit planes in the cut submission without a full RGBA target', async (depth) => {
  const { g, calls, made, stale } = recorder()
  const bytes = i420Layout(REFERENCE, depth).bytes
  const cache = planeWindow(bytes)
  cache.put(0, new Uint8Array(bytes))
  const feed = cache.source({ config: { codec: 'avc1.640028' }, units: [{ n: 0, key: true }], depth,
    data: async () => { throw new Error('Unexpected decode') } }, 0, 0, 0)
  const cuts = await cutsOn(g)
  const before = made.length
  const reader = await frameSource(g, feed, { native: true, onCut: (n, encode) => cuts.send(n, { kind: 'planes', encode }) })
  try {
    const result = await reader.range(0, 0)
    try {
      expect(result.verdict).toBe('frames')
      expect(result.luma).toHaveLength(1)
      expect(result.rgba.size).toBe(0)
      expect(made.slice(before).some(b => b.bytes === 1920 * 1080 * 8)).toBe(false)
      expect(cuts.stats.submits).toBe(1)
      expect(calls.filter(c => c.startsWith('submit '))).toHaveLength(1)
      await cuts.ops.frame(0)
      await expect(reader.range(0, 0, () => true)).rejects.toThrow('cut reader')
    } finally { result.luma.forEach(b => b.destroy()) }
  } finally {
    reader.close()
    cuts.destroy()
    cache.clear()
  }
  expect(stale).toEqual([])
  expect(made.every(b => b.destroyed)).toBe(true)
})

it.for([8, 10] as const)('writes verified %i-bit pictures directly to the gate history, one submit per frame', async (depth) => {
  const { g, calls, made, stale } = recorder()
  const bytes = i420Layout(REFERENCE, depth).bytes
  const cache = planeWindow(bytes)
  cache.put(0, new Uint8Array(bytes))
  const feed = cache.source({ config: { codec: 'avc1.640028' }, units: [{ n: 0, key: true }], depth,
    data: async () => { throw new Error('Unexpected decode') } }, 0, 0, 0)
  const e = await engine(g, 'reference', units16(), 2)
  const colour = vi.fn()
  const reader = await frameSource(g, feed, { native: true, luma: 'float32', onCard: colour })
  try {
    const at = calls.length
    for (const n of [0, 1, e.inStore.length]) {
      const got = await reader.range(0, 0, { put: (_, write) => e.putFromCard(n, write) })
      expect(got.verdict).toBe('frames')
      expect(e.layerOf(n)).toBe(n % e.inStore.length)
    }
    expect(() => e.layerOf(0)).toThrow('not in the store')
    expect(e.layerOf(1)).toBe(1)
    expect(colour).not.toHaveBeenCalled()
    expect(made.filter(b => b.bytes === REFERENCE.width * REFERENCE.height * 8)).toHaveLength(0)
    const issued = calls.slice(at)
    expect(issued.filter(c => c.startsWith('submit '))).toHaveLength(3)
    expect(issued.filter(c => c.startsWith('copyBufferToTexture'))).toHaveLength(0)
    expect(issued.filter(c => c.startsWith('createBindGroup '))).toHaveLength(2)
    expect(issued.filter(c => c.startsWith('createComputePipelineAsync '))).toHaveLength(1)
  } finally {
    reader.close()
    e.destroy()
    cache.clear()
  }
  expect(stale).toEqual([])
  expect(made.every(b => b.destroyed)).toBe(true)
})

it('abandons a gate upload while its conversion is still compiling', async () => {
  const { g, calls, made } = recorder()
  const bytes = i420Layout(REFERENCE, 8).bytes
  const cache = planeWindow(bytes)
  cache.put(0, new Uint8Array(bytes))
  const feed = cache.source({ config: { codec: 'avc1.640028' }, units: [{ n: 0, key: true }],
    data: async () => { throw new Error('Unexpected decode') } }, 0, 0, 0)
  const reader = await frameSource(g, feed, { native: true, luma: 'float32' })
  const pending = Promise.withResolvers<GPUComputePipeline>()
  const compile = vi.spyOn(g.device, 'createComputePipelineAsync').mockReturnValueOnce(pending.promise)
  const put = vi.fn()
  const result = reader.range(0, 0, { put }).catch((error: Error) => error.name)
  try {
    await vi.waitFor(() => expect(compile).toHaveBeenCalledOnce())
    reader.close()
    await vi.waitFor(async () => expect(await Promise.race([result, Promise.resolve('waiting')])).toBe('AbortError'))
  } finally {
    pending.resolve({} as GPUComputePipeline)
    reader.close()
    cache.clear()
  }
  expect(await result).toBe('AbortError')
  expect(put).not.toHaveBeenCalled()
  expect(calls.some(c => c.startsWith('submit '))).toBe(false)
  expect(made.every(b => b.destroyed)).toBe(true)
})

it.for([8, 10] as const)('links %i-bit planes before allocating one reusable colour target', async (depth) => {
  const { g, calls, made, stale } = recorder()
  const bytes = i420Layout(REFERENCE, depth).bytes
  const cache = planeWindow(bytes)
  cache.put(0, new Uint8Array(bytes))
  const feed = cache.source({ config: { codec: 'avc1.640028' }, units: [{ n: 0, key: true }], depth,
    data: async () => { throw new Error('Unexpected decode') } }, 0, 0, 0)
  const colour = vi.fn()
  const pictures = () => made.filter(b => b.bytes === REFERENCE.width * REFERENCE.height * 8)
  const reader = await frameSource(g, feed, { native: true, luma: 'float32', onCard: colour })
  try {
    await expect(reader.range(0, 0)).rejects.toThrow('scout luma')
    const result = await reader.range(0, 0, 'float32')
    try {
      expect(result.verdict).toBe('frames')
      expect(result.luma.map(b => b.size)).toEqual([REFERENCE.width * REFERENCE.height * 4])
      expect(pictures()).toHaveLength(0)
      expect(colour).not.toHaveBeenCalled()
    } finally { result.luma.forEach(b => b.destroy()) }
    await reader.range(0, 0, 'card')
    await reader.range(0, 0, 'card')
    expect(colour).toHaveBeenCalledTimes(2)
    expect(colour.mock.calls[0]![1]).toBe(colour.mock.calls[1]![1])
    expect(pictures()).toHaveLength(1)
    expect(calls.filter(c => c.startsWith('createComputePipelineAsync '))).toHaveLength(2)
  } finally {
    reader.close()
    cache.clear()
  }
  expect(stale).toEqual([])
  expect(made.every(b => b.destroyed)).toBe(true)
})
