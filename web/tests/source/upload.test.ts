import { afterEach, expect, it, vi } from 'vite-plus/test'

import { cutsOn } from '../../src/analyse/cuts-gpu.ts'
import * as completion from '../../src/completion.ts'
import { engine } from '../../src/render/index.ts'
import { units16 } from '../../src/source/host.ts'
import { planeCheck, readerLife } from '../../src/source/decode.ts'
import { frameSource } from '../../src/source/index.ts'
import { planeInput } from '../../src/source/upload.ts'
import { planeWindow } from '../../src/stream/planes.ts'
import { cellsOn, cutInput, i420On, type Scanned } from '../../src/source/i420.ts'
import { i420Layout, REFERENCE } from '../../src/source/size.ts'
import { recorder } from '../render/recorder.ts'

afterEach(() => vi.restoreAllMocks())

const BULK = 4 * 1024 * 1024

it.for(['storage', 'binding'])('releases every partial input after a resize %s failure and can reopen', async fault => {
  const { g, made } = recorder()
  const size = { width: 640, height: 360 }
  const close = vi.fn()
  const feed = {
    config: { codec: 'avc1', codedWidth: size.width, codedHeight: size.height }, units: [{ n: 0, key: true }],
    data: async () => Uint8Array.of(0), planes: () => ({ close, untilClosed: <T>(p: Promise<T>) => p, range: vi.fn() }),
  }
  const owner = new AbortController()
  const open = () => frameSource(g, feed, { native: true, signal: owner.signal })
  const error = new Error('resize setup interrupted')
  const create = g.device.createBuffer.bind(g.device)
  if (fault === 'storage') vi.spyOn(g.device, 'createBuffer').mockImplementation(d => {
    if (d.size === i420Layout(REFERENCE, 10).bytes) throw error
    return create(d)
  })
  else vi.spyOn(g.device, 'createBindGroup').mockImplementationOnce(() => { throw error })
  await expect(open()).rejects.toBe(error)
  expect(made.length).toBeGreaterThan(0)
  expect(made.filter(b => !b.destroyed)).toEqual([])
  expect(close).toHaveBeenCalledOnce()
  vi.restoreAllMocks()
  const src = await open()
  src.close()
  owner.abort()
  expect(close).toHaveBeenCalledTimes(2)
  expect(made.filter(b => !b.destroyed)).toEqual([])
})

it.for([true, false])('borrows only the verified scan window for bulk writes, fast=%s', async (fast) => {
  const { g, made, stale } = recorder()
  const { device } = g
  const { bytes } = i420Layout(REFERENCE)
  const check = planeCheck(bytes, true)!
  const data = new Uint8Array(bytes)
  const start = check.second.byteOffset
  const input = await cutInput(g, 8, REFERENCE)
  const luma = device.createBuffer({ size: 1920 * 1080 * 2, usage: GPUBufferUsage.STORAGE })
  const small = device.createBuffer({ size: 194400 * 4, usage: GPUBufferUsage.STORAGE })
  const slot = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM })
  let now = 0
  vi.spyOn(performance, 'now').mockImplementation(() => now)
  const writes: ArrayBufferLike[] = []
  vi.spyOn(device.queue, 'writeBuffer').mockImplementation((target, at, src, offset = 0, count) => {
    const buffer = ArrayBuffer.isView(src) ? src.buffer : src
    const size = count ?? src.byteLength
    expect(at + size).toBeLessThanOrEqual(target.size)
    if (buffer === check.second.buffer) {
      expect(offset).toBe(0)
      expect(size).toBe(BULK)
    }
    writes.push(buffer)
    now += size === BULK && fast ? 0.125 : 1
  })
  const bindings = vi.spyOn(device, 'createBindGroup')
  try {
    expect(start).toBe(1024 * 1024)
    for (let i = 0; i < 11; i++) {
      data.fill(i)
      check.second.set(data)
      expect(check.matches(data)).toBe(true)
      const second = i === 9 ? new Uint8Array(check.second.buffer, start + 1, bytes) : check.second
      const writer = input.prepare(data, luma, second)
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      writer(pass, small, slot)
      pass.end()
      device.queue.submit([encoder.finish()])
      const resource = [...bindings.mock.calls.at(-1)![0].entries][0]!.resource as GPUBufferBinding
      const borrowed = i >= 3 && i <= (fast ? 8 : 6)
      expect(writes.at(-1) === check.second.buffer).toBe(borrowed)
      expect(resource.offset ?? 0).toBe(borrowed ? start : 0)
      expect(resource.size).toBe(borrowed ? bytes : undefined)
    }
  } finally {
    input.destroy()
    for (const b of [luma, small, slot]) b.destroy()
  }
  expect(stale).toEqual([])
  expect(made.every(b => b.destroyed)).toBe(true)
})

it('keeps the verified offset from a bulk cut upload for the later colour conversion', async () => {
  const { g, made, stale } = recorder()
  const { device } = g
  const bytes = i420Layout(REFERENCE).bytes
  const data = new Uint8Array(bytes)
  const check = planeCheck(bytes, true)!
  const cut = await cutInput(g, 8, REFERENCE)
  const link = await i420On(g, 8, 'float32')
  const restore = await link.link!()
  const full = () => device.createBuffer({ size: 1920 * 1080 * 4, usage: GPUBufferUsage.STORAGE })
  const frame = full(), target = full()
  const small = device.createBuffer({ size: 194400 * 4, usage: GPUBufferUsage.STORAGE })
  const slot = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM })
  let now = 0
  vi.spyOn(performance, 'now').mockImplementation(() => now)
  const writes = vi.spyOn(device.queue, 'writeBuffer').mockImplementation(() => { now++ })
  const bindings = vi.spyOn(device, 'createBindGroup')
  const first = () => [...bindings.mock.calls.at(-1)![0].entries][0]!.resource as GPUBufferBinding
  let raw: GPUBufferBinding | undefined
  try {
    for (let i = 0; i < 5; i++) {
      const encode = cut.prepare(data, frame, check.second, i === 3 ? {
        extend: () => true,
        retain: (_, keep) => raw = keep(BULK),
      } : undefined)
      const enc = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      encode(pass, small, slot)
      pass.end()
      device.queue.submit([enc.finish()])
      if (i >= 3) {
        expect(writes.mock.calls.at(-1)![2]).toBe(check.second.buffer)
        expect(first().offset).toBe(check.second.byteOffset)
        expect(first().size).toBe(bytes)
      }
    }
    expect(raw?.buffer.size).toBe(BULK)
    const kept = raw!
    restore(data, target, 0, { frame, raw })
    raw = undefined
    link.convert(data)
    expect(first()).toEqual(kept)
    expect(writes).toHaveBeenCalledTimes(5)
  } finally {
    raw?.buffer.destroy()
    cut.destroy()
    link.destroy()
    for (const f of [frame, target, small, slot]) f.destroy()
  }
  expect(made.every(b => b.destroyed)).toBe(true)
  expect(stale).toEqual([])
})

it('charges the current bulk write to the input allowance even when a trial changes the next write', () => {
  const { g, made } = recorder()
  const bytes = i420Layout(REFERENCE).bytes
  const input = planeInput(g.device, bytes, true)
  const data = new Uint8Array(bytes)
  let now = 0
  vi.spyOn(performance, 'now').mockImplementation(() => now)
  const writes = vi.spyOn(g.device.queue, 'writeBuffer').mockImplementation((target, _, src, offset, count) => {
    expect(target.size).toBe(count ?? src.byteLength)
    now++
  })
  const take = (room: number) => {
    const own = input.keep(data, room)
    own?.buffer.destroy()
    return own?.buffer.size
  }
  try {
    for (let i = 0; i < 3; i++) expect(take(bytes)).toBe(bytes)
    expect(take(BULK - 1)).toBeUndefined()
    expect(writes).toHaveBeenCalledTimes(3)
    for (let i = 0; i < 4; i++) expect(take(BULK)).toBe(BULK)
    expect(take(bytes)).toBe(bytes)
    const before = made.length
    expect(input.keep(data.subarray(1), bytes)).toBeUndefined()
    expect(take(NaN)).toBeUndefined()
    expect(made).toHaveLength(before)
    writes.mockImplementationOnce(() => { throw new Error('queue failure') })
    expect(() => take(bytes)).toThrow('queue failure')
    expect(made.at(-1)?.destroyed).toBe(true)
  } finally { input.buffer.destroy() }
  expect(made.every(b => b.destroyed)).toBe(true)
})

it.for([8, 10] as const)('reuses only verified %i-bit inputs within the byte allowance, then drops them on close', async (depth) => {
  const { g, made, stale, calls } = recorder({ timestamps: true })
  const bytes = i420Layout(REFERENCE, depth).bytes
  const cache = planeWindow(bytes)
  const units = Array.from({ length: 4 }, (_, n) => ({ n, key: n === 0 }))
  for (const { n } of units) cache.put(n, new Uint8Array(bytes).fill(n + 1))
  const feed = cache.source({ config: { codec: 'avc1.640028' }, units, depth,
    data: async () => { throw new Error('Unexpected decode') } }, 0, 0, 3)
  const holds = feed.holds!
  feed.holds = (n, data) => n !== 1 && holds(n, data)
  const writes: number[] = []
  vi.spyOn(g.device.queue, 'writeBuffer').mockImplementation((target, at, src, offset = 0, count) => {
    const data = ArrayBuffer.isView(src) ? new Uint8Array(src.buffer, src.byteOffset + offset, count) : new Uint8Array(src, offset, count)
    expect(at + data.length).toBeLessThanOrEqual(target.size)
    if (data.length >= bytes) writes.push(data[0]!)
  })
  const read = async (allowance: number) => {
    const colour = vi.fn()
    const reader = await frameSource(g, feed, { native: true, luma: 'float32', onCard: colour, keepInputBytes: allowance })
    try {
      writes.length = 0
      const got = await reader.range(0, 3, 'float32')
      for (const f of got.luma) f.destroy()
      expect(writes).toEqual([1, 2, 3, 4])
      writes.length = 0
      if (allowance >= bytes) {
        const repeat = await reader.range(0, 0, 'float32')
        for (const f of repeat.luma) f.destroy()
        const target = g.device.createBuffer({ size: 1920 * 1080 * 8, usage: GPUBufferUsage.STORAGE })
        try {
          const planes = reader.planes!
          await planes.read(0, 0, async (_, data) => { expect(planes.convert(data, target)).toBe(target) })
          await reader.range(0, 0, 'gate', (_, encode) => {
            const encoder = g.device.createCommandEncoder()
            encode(encoder)
            g.device.queue.submit([encoder.finish()])
          })
        } finally { target.destroy() }
        expect(writes).toEqual([])
      }
      const start = calls.length
      await reader.range(0, 3, 'gate')
      expect(colour).toHaveBeenCalledTimes(4)
      expect(calls.slice(start).filter(c => c.startsWith('submit '))).toHaveLength(4)
      return writes.slice()
    } finally { reader.close() }
  }
  // Make the first three writes fast enough to stay on the original allocation size.
  vi.spyOn(performance, 'now').mockReturnValue(0)
  try {
    expect(await read(2 * bytes)).toEqual([2, 4])
    expect(await read(2 * bytes - 1)).toEqual([2, 3, 4])
    expect(await read(bytes - 1)).toEqual([1, 2, 3, 4])
  } finally { cache.clear() }
  expect(stale).toEqual([])
  expect(made.every(b => b.destroyed)).toBe(true)
})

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

it.for([8, 10] as const)('restores %i-bit cut luma into one rotating destination and reuses verified colour planes', async depth => {
  const { g, made, stale } = recorder({ timestamps: true })
  const { device } = g
  const bytes = i420Layout(REFERENCE, depth).bytes
  const full = 1920 * 1080 * 4
  const cache = planeWindow(bytes)
  const units = Array.from({ length: 5 }, (_, n) => ({ n, key: n === 0 }))
  for (const { n } of units) cache.put(n, new Uint8Array(bytes).fill(n + 1))
  const feed = cache.source({ config: { codec: 'avc1.640028' }, units, depth,
    data: async () => { throw new Error('Unexpected decode') } }, 0, 0, 4)
  const cuts = await cutsOn(g)
  const raw = new Map<GPUBuffer, GPUBufferBinding>()
  const scanned = new Map<number, Scanned>()
  const limit = 2 * bytes
  let count = 0
  vi.spyOn(performance, 'now').mockReturnValue(0)
  const reader = await frameSource(g, feed, {
    native: true, onCut: (n, encode) => cuts.send(n, { kind: 'planes', encode }),
    capture: {
      extend: () => count++ < 4,
      retain: (f, keep) => {
        const b = keep(limit - raw.size * bytes)
        if (b) raw.set(f, b)
        return b
      },
    },
  })
  try {
    const got = await reader.range(0, 4)
    try {
      expect(got.luma.map(f => f.size)).toEqual([full, full, full, full, full / 2])
      expect(raw.size).toBe(2)
      for (const n of [0, 1, 2, 3]) {
        const frame = got.luma[n]!
        scanned.set(n, { frame, raw: raw.get(frame) })
      }
    } finally {
      for (const [n, f] of got.luma.entries()) if (!scanned.has(n)) { f.destroy(); raw.get(f)?.buffer.destroy() }
    }
  } finally { reader.close(); cuts.destroy() }
  const holds = feed.holds!
  feed.holds = (n, data) => n !== 1 && holds(n, data)
  const writes: number[] = []
  vi.spyOn(device.queue, 'writeBuffer').mockImplementation((_target, _at, src, offset = 0, size) => {
    if ((size ?? src.byteLength) >= bytes) writes.push(new Uint8Array(ArrayBuffer.isView(src) ? src.buffer : src, offset, 1)[0]!)
  })
  const link = await frameSource(g, feed, { native: true, luma: 'float32', keepInputBytes: 2 * bytes, scanned, onCard: vi.fn() })
  try {
    const first = scanned.get(0)!.frame, third = scanned.get(2)!.frame
    const before = made.length
    const a = await link.range(0, 2, 'float32')
    const b = await link.range(3, 4, 'float32')
    try {
      expect([...scanned.keys()]).toEqual([1])
      expect(writes).toEqual([2, 5])
      expect(a.luma[1]).toBe(first)
      expect(b.luma[0]).toBe(third)
      expect(new Set([...a.luma, ...b.luma]).size).toBe(5)
      expect(made.slice(before).filter(b => b.bytes === full)).toHaveLength(2)
      writes.length = 0
      const planes = link.planes!
      await planes.read(2, 2, async (_, data) => { planes.convert(data) })
      expect(writes).toEqual([3])
      writes.length = 0
      await link.range(0, 4, 'gate')
      expect(writes).toEqual([2, 4])
    } finally { for (const f of [...a.luma, ...b.luma]) f.destroy() }
  } finally {
    link.close()
    for (const { frame, raw } of scanned.values()) { frame.destroy(); raw?.buffer.destroy() }
    cache.clear()
  }
  expect(stale).toEqual([])
  expect(made.every(b => b.destroyed)).toBe(true)
})

it.for(['wrong size', 'bind failure'])('leaves unclaimed cut storage with its owner on %s', async fault => {
  const { g, made, stale } = recorder()
  const { device } = g
  const bytes = i420Layout(REFERENCE).bytes
  const cache = planeWindow(bytes)
  cache.put(0, new Uint8Array(bytes))
  const feed = cache.source({ config: { codec: 'avc1.640028' }, units: [{ n: 0, key: true }],
    data: async () => { throw new Error('Unexpected decode') } }, 0, 0, 0)
  const frame = device.createBuffer({ size: 1920 * 1080 * (fault === 'wrong size' ? 2 : 4), usage: GPUBufferUsage.STORAGE })
  const raw = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE })
  const scanned = new Map([[0, { frame, raw: { buffer: raw } }]])
  const reader = await frameSource(g, feed, { native: true, luma: 'float32', scanned })
  try {
    if (fault === 'bind failure') vi.spyOn(device, 'createBindGroup').mockImplementationOnce(() => { throw new Error(fault) })
    await expect(reader.range(0, 0, 'float32')).rejects.toThrow(fault === 'wrong size' ? 'invalid' : fault)
    reader.close()
    expect(scanned.has(0)).toBe(true)
    expect(made.filter(b => !b.destroyed)).toHaveLength(2)
  } finally {
    frame.destroy()
    raw.destroy()
    cache.clear()
  }
  expect(stale).toEqual([])
  expect(made.every(b => b.destroyed)).toBe(true)
})

const history = async (depth: 8 | 10, gate?: () => Promise<void> | undefined, playing?: () => boolean, timestamps = true, keepInputBytes?: number) => {
  const { g, calls, made, stale } = recorder({ timestamps })
  const size = depth === 8 ? REFERENCE : { width: 640, height: 360 }
  const bytes = i420Layout(size, depth).bytes
  const cache = planeWindow(bytes)
  const units = Array.from({ length: 8 }, (_, n) => ({ n, key: n === 0 }))
  for (const { n } of units) cache.put(n, new Uint8Array(bytes).fill(n))
  const config = { codec: 'avc1.640028', codedWidth: size.width, codedHeight: size.height }
  const feed = cache.source({ config, units, depth, data: async () => { throw new Error('Unexpected decode') } }, 0, 0, 7)
  const e = await engine(g, 'reference', units16())
  const reader = await frameSource(g, feed, { native: true, luma: 'float32', gate, playing, keepInputBytes })
  const close = () => {
    reader.close()
    cache.clear()
    e.destroy()
    expect(stale).toEqual([])
    expect(made.every(b => b.destroyed)).toBe(true)
  }
  return { g, e, reader, calls, close, bytes }
}

it.for([8, 10] as const)('avoids a repeated upload only on the unscaled grid, depth %i', async (depth) => {
  const { e, reader, calls, close, bytes } = await history(depth, undefined, undefined, true, BULK * 2)
  try {
    const result = await reader.range(0, 0, 'float32')
    for (const f of result.luma) f.destroy()
    const before = calls.length
    await reader.range(0, 0, 'gate', (n, encode) => e.putFromCard(n, encode))
    const uploads = calls.slice(before).filter(c => c.startsWith('writeBuffer ') && c.includes(' 0 ' + bytes + ' '))
    expect(uploads).toHaveLength(depth === 8 ? 0 : 1)
  } finally { close() }
})

it.for([8, 10] as const)('submits the %i-bit conversion and history copy together before publishing each layer', async (depth) => {
  const { g, e, reader, calls, close } = await history(depth)
  let now = 0, count = 0
  const turns: number[] = []
  vi.spyOn(performance, 'now').mockImplementation(() => now)
  vi.spyOn(completion, 'nextTask').mockImplementation(async () => { turns.push(count) })
  const send = g.device.queue.submit.bind(g.device.queue)
  vi.spyOn(g.device.queue, 'submit').mockImplementation(commands => {
    expect(e.inStore[count]).toBe(-1)
    send(commands)
    count++
    now++
  })
  try {
    const first = calls.length
    const got = await reader.range(0, 7, 'gate', (n, encode) => e.putFromCard(n, encode))
    expect(got.verdict).toBe('frames')
    expect(count).toBe(8)
    expect(turns).toEqual([2, 4, 6, 8])
    expect(Array.from(e.inStore.slice(0, 8))).toEqual([0, 1, 2, 3, 4, 5, 6, 7])
    const sent = calls.slice(first)
    expect(sent).not.toContain('onSubmittedWorkDone')
    const uploads = sent.filter(c => /^(createCommandEncoder|  end|copyBufferToTexture|finish|submit) /.test(c) || c === '  end')
    expect(uploads.map(c => c.trim().split(' ')[0])).toEqual(
      Array.from({ length: 8 }, () => ['createCommandEncoder', 'end', 'copyBufferToTexture', 'finish', 'submit']).flat())
  } finally { close() }
})

it.for([false, true])('yields during earlier uploads and waits for their completion with timestamps %s', async (timestamps) => {
  let now = 0, draw = false, drawn = 0
  const takeDraw = () => {
    if (!draw) return
    draw = false
    return Promise.resolve().then(() => { drawn++ })
  }
  const { e, reader, calls, close } = await history(8, takeDraw, () => true, timestamps)
  vi.spyOn(performance, 'now').mockImplementation(() => now)
  const turns = vi.spyOn(completion, 'nextTask').mockImplementation(async () => { draw = true })
  try {
    const start = calls.length
    const result = await reader.range(0, 7, 'card', (n, encode) => {
      expect(drawn).toBe(Math.floor(n / 2))
      e.putFromCard(n, encode)
      now++
    })
    expect(result.verdict).toBe('frames')
    expect(turns).toHaveBeenCalledTimes(4)
    expect(drawn).toBe(4)
    expect(calls.slice(start).filter(c => c === 'onSubmittedWorkDone')).toHaveLength(1)
  } finally { close() }
})

it.for(['gate', 'card'] as const)('checks the playback clock again after a paused %s range uses the same reader', async (mode) => {
  let playing = false, now = 0
  const { e, reader, close } = await history(8, undefined, () => playing)
  vi.spyOn(performance, 'now').mockImplementation(() => now)
  const turns = vi.spyOn(completion, 'nextTask').mockResolvedValue(undefined)
  try {
    const send = (n: number, encode: (encoder: GPUCommandEncoder) => GPUBuffer) => { e.putFromCard(n, encode); now += 3 }
    expect((await reader.range(0, 3, mode, send)).verdict).toBe('frames')
    expect(turns).not.toHaveBeenCalled()
    playing = true
    expect((await reader.range(4, 7, mode, send)).verdict).toBe('frames')
    expect(turns).toHaveBeenCalledTimes(4)
  } finally { close() }
})

it('skips the extra turns while a whole upload takes under two milliseconds', async () => {
  const { e, reader, close } = await history(8)
  vi.spyOn(performance, 'now').mockReturnValue(0)
  const turn = vi.spyOn(completion, 'nextTask')
  try {
    await reader.range(0, 7, 'gate', (n, encode) => e.putFromCard(n, encode))
    expect(turn).not.toHaveBeenCalled()
  } finally { close() }
})

it.for([[1, 'task'], [1, 'draw'], [8, 'draw']] as const)('closing during a display wait cancels the handoff at %j', async ([count, phase]) => {
  const display = Promise.withResolvers<void>(), waiting = Promise.withResolvers<void>()
  let busy = false, now = 0
  const { reader, e, close } = await history(8, () => {
    if (!busy) return
    waiting.resolve()
    return display.promise
  }, undefined, true, 2 * BULK)
  vi.spyOn(performance, 'now').mockImplementation(() => now)
  vi.spyOn(completion, 'nextTask').mockImplementation(async () => {
    if (phase === 'task') {
      waiting.resolve()
      await display.promise
    } else busy = true
  })
  try {
    const linked = await reader.range(0, count - 1, 'float32')
    for (const f of linked.luma) f.destroy()
    const read = reader.range(0, count - 1, 'gate', (n, encode) => { e.putFromCard(n, encode); now += 3 })
    expect(await Promise.race([read.then(() => 'read'), waiting.promise.then(() => 'display')])).toBe('display')
    reader.close()
    await expect(read).rejects.toMatchObject({ name: 'AbortError' })
    if (count === 8) expect(e.inStore[4]).toBe(-1)
  } finally {
    display.resolve()
    close()
  }
})

it.for(['task', 'draw', 'after read'])('closing interrupts a direct upload during %s', async (phase) => {
  const { g, stale, made } = recorder({ timestamps: true })
  const { abort, untilClosed } = readerLife()
  const waiting = Promise.withResolvers<void>(), release = Promise.withResolvers<void>()
  let now = 0
  const bytes = new Uint8Array(i420Layout(REFERENCE).bytes)
  const reader = await frameSource(g, {
    config: { codec: 'avc1.640028' }, units: [{ n: 0, key: true }], data: async () => bytes,
    planes: () => ({
      untilClosed, close: abort,
      range: async (_a, _b, take) => {
        // This reader waits for the consumer directly, with no cancellation wrapper of its own.
        await take(0, bytes, [0, 0, 0], { native: true, format: 'I420', matrix: 'bt709' })
        now = 3
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      },
    }),
  }, {
    native: true, luma: 'float32',
    gate: () => {
      waiting.resolve()
      return release.promise
    },
  })
  const store = await engine(g, 'reference', units16())
  vi.spyOn(performance, 'now').mockImplementation(() => now)
  vi.spyOn(completion, 'nextTask').mockImplementation(async () => {
    if (phase === 'task') { waiting.resolve(); await release.promise }
  })
  try {
    const result = reader.range(0, 0, 'gate', (n, encode) => {
      store.putFromCard(n, encode)
      if (phase !== 'after read') now = 3
    }).then(() => 'finished', (error: Error) => error.name)
    expect(await Promise.race([waiting.promise.then(() => 'waiting'), result])).toBe('waiting')
    reader.close()
    expect(await Promise.race([result, new Promise((resolve) => setTimeout(() => resolve('blocked'), 0))])).toBe('AbortError')
  } finally {
    release.resolve()
    reader.close()
    store.destroy()
  }
  expect(stale).toEqual([])
  expect(made.every((b) => b.destroyed)).toBe(true)
})

it('a failed history submission cannot expose a previous picture in the same slot', async () => {
  const { g, e, reader, calls, close } = await history(8)
  try {
    await reader.range(0, 0, 'card', (n, encode) => e.putFromCard(n, encode))
    expect(calls).toContain('onSubmittedWorkDone')
    expect(e.layerOf(0)).toBe(0)
    vi.spyOn(g.device.queue, 'submit').mockImplementationOnce(() => { throw new Error('submit failed') })
    await expect(reader.range(0, 0, 'gate', (n, encode) => e.putFromCard(n + 32, encode))).rejects.toThrow('submit failed')
    expect(() => e.layerOf(0)).toThrow('not in the store')
    expect(() => e.layerOf(32)).toThrow('not in the store')
  } finally { close() }
})

it('submits a verified colour buffer for the next gate batch without waiting for the queue', async () => {
  const { g, calls, made, stale } = recorder({ timestamps: true })
  const bytes = i420Layout(REFERENCE).bytes
  const cache = planeWindow(bytes)
  cache.put(0, new Uint8Array(bytes))
  const feed = cache.source({ config: { codec: 'avc1.640028' }, units: [{ n: 0, key: true }],
    data: async () => { throw new Error('Unexpected decode') } }, 0, 0, 0)
  const colour = vi.fn()
  const reader = await frameSource(g, feed, { native: true, luma: 'float32', onCard: colour })
  try {
    const got = await reader.range(0, 0, 'gate')
    expect(got.verdict).toBe('frames')
    expect(colour).toHaveBeenCalledOnce()
    expect(calls.filter(c => c.startsWith('submit '))).toHaveLength(1)
    expect(calls).not.toContain('onSubmittedWorkDone')
    await reader.range(0, 0, 'card')
    expect(calls).toContain('onSubmittedWorkDone')
  } finally {
    reader.close()
    cache.clear()
  }
  expect(stale).toEqual([])
  expect(made.every(b => b.destroyed)).toBe(true)
})

it('still waits on refusal when no gate batch will follow the upload', async () => {
  const { g, calls } = recorder({ timestamps: true })
  const { abort, untilClosed } = readerLife()
  const reader = await frameSource(g, {
    config: { codec: 'avc1.640028' }, units: [{ n: 0, key: true }],
    data: async () => { throw new Error('Unexpected decode') },
    planes: () => ({ close: abort, untilClosed, range: async () => ({ verdict: 'refused', passes: 1, failed: [0], rejected: [0], flushed: [] }) }),
  }, { native: true, luma: 'float32', onCard: () => { throw new Error('Unexpected picture') } })
  try {
    expect((await reader.range(0, 0, 'gate')).verdict).toBe('refused')
    expect(calls).toContain('onSubmittedWorkDone')
  } finally { reader.close() }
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
