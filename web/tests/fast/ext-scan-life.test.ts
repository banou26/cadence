import { getEventListeners } from 'node:events'
import { setImmediate as turn } from 'node:timers/promises'
import { afterEach, expect, it, vi } from 'vite-plus/test'
import type { Feed } from '../../src/source/decode.ts'
import { extScanSource, type ExtScanOptions } from '../../src/source/ext-scan.ts'
import { recorder } from '../render/recorder.ts'

afterEach(() => { vi.unstubAllGlobals() })

const rig = (copyTo?: () => Promise<PlaneLayout[]>, flushFrom = Infinity) => {
  const { g, calls, made, stale } = recorder()
  const { device } = g
  device.createSampler = () => ({}) as GPUSampler
  device.importExternalTexture = () => ({}) as GPUExternalTexture
  const controller = new AbortController()
  const feed: Feed = {
    config: { codec: 'avc1.640028', codedWidth: 8, codedHeight: 8 }, data: async () => new Uint8Array(1),
    units: Array.from({ length: 3 }, (_, n) => ({ n, key: !n })),
  }
  const frames: { timestamp: number, closed: number }[] = []
  const delayed: number[] = []
  let emit: (n: number) => void
  let opened = 0, closed = 0
  const timestamps = vi.fn((n: number) => n)
  const metadata = vi.fn((_n: number): Record<string, unknown> => ({}))
  const configure = vi.fn(), cut = vi.fn()
  vi.stubGlobal('EncodedVideoChunk', function (chunk: EncodedVideoChunkInit) { return chunk })
  vi.stubGlobal('VideoDecoder', function ({ output }: VideoDecoderInit) {
    opened++
    emit = timestamp => {
      const frame = {
        timestamp, closed: 0, colorSpace: {}, format: copyTo ? 'NV12' : null,
        codedWidth: 12, codedHeight: 12, visibleRect: { x: 2, y: 4, width: 8, height: 8 },
        displayWidth: 8, displayHeight: 8, ...metadata(timestamp),
        allocationSize: () => 96, copyTo,
        close: () => { frame.closed++ },
      }
      frames.push(frame)
      output(frame as unknown as VideoFrame)
    }
    const decoder = {
      state: 'configured', decodeQueueSize: 0, addEventListener() {}, configure,
      decode: ({ timestamp }: EncodedVideoChunk) => {
        if (timestamp >= flushFrom) delayed.push(timestamp)
        else emit(timestamps(timestamp))
      },
      flush: async () => { delayed.splice(0).forEach(emit) },
      close: () => { closed++; decoder.state = 'closed' },
    }
    return decoder
  })
  const open = (gate?: ExtScanOptions['gate']) => extScanSource(g, feed, feed.config, { signal: controller.signal, onCut: cut, gate })
  const released = () => {
    expect(getEventListeners(controller.signal, 'abort')).toHaveLength(0)
    expect(closed).toBe(opened)
    expect(frames.filter(f => f.closed !== 1)).toEqual([])
    expect(made.filter(b => !b.destroyed)).toEqual([])
    expect(calls.filter(c => c.startsWith('destroy #'))).toHaveLength(made.length)
    expect(stale).toEqual([])
  }
  return { open, controller, device, configure, cut, made, calls, frames, feed, metadata, timestamps, released, emit: (n: number) => emit(n) }
}

it('addresses a cropped native plane from the first pixel actually copied', async () => {
  const r = rig(async () => [{ stride: 8, offset: 0 }])
  const reader = await r.open()
  try {
    const got = await reader.range(0, 1)
    expect(got.verdict).toBe('frames')
    got.luma.forEach(b => b.destroy())
  } finally {
    reader.close()
  }
  r.released()
})

it('keeps the next picture for the following range and waits for it before checking the previous one', async () => {
  const r = rig()
  const reader = await r.open()
  const seen: number[] = []
  const external = r.device.importExternalTexture.bind(r.device)
  r.device.importExternalTexture = d => {
    seen.push(r.frames.length)
    return external(d)
  }
  try {
    for (const n of [0, 1, 2]) {
      const got = await reader.range(n, n)
      expect(got.verdict).toBe('frames')
      got.luma.forEach(b => b.destroy())
    }
    expect(seen).toEqual([2, 3, 3, 4, 4, 4])
    expect(r.cut.mock.calls.map(([n]) => n)).toEqual([0, 1, 2])
  } finally {
    reader.close()
  }
  r.released()
})

it('never scans an AVC picture released only by flushing the decoder', async () => {
  const r = rig(undefined, 1000)
  r.feed.stamps = [0, 1000, 2000]
  const reader = await r.open()
  try {
    const got = await reader.range(0, 2)
    expect(got.verdict).toBe('refused')
    expect(got.flushed).toEqual([1, 2])
    expect(got.failed).toEqual([1, 2])
    expect(got.luma).toEqual([])
    expect(r.cut.mock.calls.map(([n]) => n)).toEqual([0])
  } finally {
    reader.close()
  }
  r.released()
})

it('cannot use the cut of a mismatched frame before a flush-only tail', async () => {
  const r = rig(undefined, 1)
  const create = r.device.createBuffer.bind(r.device)
  r.device.createBuffer = d => {
    const b = create(d)
    if (d.size === 4 && (d.usage & GPUBufferUsage.MAP_READ)) b.getMappedRange = () => Uint32Array.of(1).buffer
    return b
  }
  const reader = await r.open()
  try {
    const got = await reader.range(0, 2)
    expect(r.cut).toHaveBeenCalledOnce()
    expect(got.failed).toEqual([0, 1, 2])
    expect(got.flushed).toEqual([])
    expect(got.verdict).toBe('refused')
  } finally {
    reader.close()
  }
  r.released()
})

it('refuses an unrecognized timestamp after warm-up without offering another read', async () => {
  const r = rig()
  r.feed.stamps = [10, 20, 30]
  r.timestamps.mockImplementation(n => n < 0 ? n : n + 7)
  const reader = await r.open()
  try {
    const got = await reader.range(0, 1)
    expect(r.frames.slice(0, 2).map(f => f.timestamp)).toEqual([-1, 17])
    expect(got.verdict).toBe('refused')
    expect(got.failed).toEqual([0, 1])
    expect(got.flushed).toEqual([])
    expect(r.cut).not.toHaveBeenCalled()
  } finally {
    reader.close()
  }
  r.released()
})

it.for(['hev1.2.4.L120.90', 'hvc1.2.4.L120.90'])('submits the first %s key exactly once', async codec => {
  const r = rig()
  r.feed.config.codec = codec
  const reader = await r.open()
  try {
    const got = await reader.range(0, 1)
    got.luma.forEach(b => b.destroy())
    expect(r.frames.map(f => f.timestamp)).toEqual([0, 1, 2])
  } finally {
    reader.close()
  }
  r.released()
})

it.for([
  { visibleRect: { x: 0, y: 0, width: 9, height: 8 } },
  { displayWidth: 10 },
  { format: 'I420' },
  { colorSpace: { transfer: 'pq' } },
  { colorSpace: { fullRange: true } },
  { colorSpace: { matrix: 'bt2020-ncl' } },
])('rejects changes after the first calibrated picture (%j)', async change => {
  const r = rig()
  r.metadata.mockImplementation(n => n === 1 ? change : {})
  const reader = await r.open()
  try {
    const got = await reader.range(0, 2)
    expect(got.verdict).toBe('refused')
    expect(got.flushed).toEqual([])
    expect(r.cut.mock.calls.map(([n]) => n)).toEqual([0])
  } finally {
    reader.close()
  }
  r.released()
})

it('cancels opening during pipeline creation without waiting for a late compiler', async () => {
  const r = rig()
  const compiler = Promise.withResolvers<GPUComputePipeline>()
  r.device.createComputePipelineAsync = () => compiler.promise
  const opening = r.open().then(() => 'opened', (error: Error) => error.name)
  await turn()
  r.controller.abort()
  try {
    await turn()
    expect(await Promise.race([opening, Promise.resolve('waiting')])).toBe('AbortError')
  } finally {
    compiler.resolve({} as GPUComputePipeline)
    await turn()
  }
  expect(r.configure).not.toHaveBeenCalled()
  expect(r.made).toEqual([])
  r.released()
})

it.for(['pipeline', 'buffer', 'configure'] as const)('unwinds a failed %s during opening', async where => {
  const r = rig()
  const fail = () => { throw new Error(where) }
  if (where === 'pipeline') r.device.createComputePipelineAsync = fail
  if (where === 'buffer') {
    const create = r.device.createBuffer.bind(r.device)
    r.device.createBuffer = d => r.made.length === 3 ? fail() : create(d)
  }
  if (where === 'configure') r.configure.mockImplementation(fail)
  await expect(r.open()).rejects.toThrow(where)
  r.released()
})

it.for(['abort', 'close', 'reject', 'throw'] as const)('releases both frames when the verification gate stops by %s', async how => {
  const r = rig()
  const gate = Promise.withResolvers<void>()
  let waits = 0
  const reader = await r.open(() => {
    if (++waits !== 2) return
    if (how === 'throw') throw new Error('stopped')
    return gate.promise
  })
  const read = reader.range(0, 1).then(() => 'completed', (e: Error) => e.name === 'AbortError' ? e.name : e.message)
  try {
    await turn()
    expect(waits).toBe(2)
    r.emit(2)
    const before = r.calls.length
    if (how === 'abort') r.controller.abort()
    if (how === 'close') reader.close()
    if (how === 'reject') gate.reject(new Error('stopped'))
    await turn()
    expect(await Promise.race([read, Promise.resolve('pending')])).toBe(how === 'abort' || how === 'close' ? 'AbortError' : 'stopped')
    expect(r.calls.slice(before).some(c => c.startsWith('submit '))).toBe(false)
  } finally {
    reader.close()
    gate.resolve()
    await turn()
  }
  r.emit(3)
  expect(r.cut).toHaveBeenCalledOnce()
  expect(r.frames.map(f => f.timestamp)).toEqual([-1, 0, 1, 2, 3])
  r.released()
})

it('closes during the calibration copy without a late read or submission', async () => {
  const copied = Promise.withResolvers<PlaneLayout[]>()
  const copy = vi.fn(() => copied.promise)
  const r = rig(copy)
  const reader = await r.open()
  const read = reader.range(0, 1).then(() => 'completed', (e: Error) => e.name)
  try {
    await turn()
    expect(copy).toHaveBeenCalledOnce()
    r.controller.abort()
    await turn()
    expect(await Promise.race([read, Promise.resolve('pending')])).toBe('AbortError')
    r.released()
  } finally {
    copied.resolve([{ stride: 8, offset: 0 }])
    await turn()
    reader.close()
  }
  expect(r.cut).not.toHaveBeenCalled()
  expect(r.calls.some(c => c.startsWith('getMappedRange '))).toBe(false)
})

it('cancels a pending verification map and releases all buffers on abort', async () => {
  const r = rig()
  const mapped = Promise.withResolvers<void>()
  const wait = vi.fn(() => mapped.promise)
  const create = r.device.createBuffer.bind(r.device)
  r.device.createBuffer = d => {
    const b = create(d)
    if (d.size === 4 && (d.usage & GPUBufferUsage.MAP_READ)) b.mapAsync = wait
    return b
  }
  const reader = await r.open()
  const read = reader.range(0, 1).then(() => 'completed', (e: Error) => e.name)
  try {
    await turn()
    expect(wait).toHaveBeenCalledOnce()
    r.controller.abort()
    await turn()
    expect(await Promise.race([read, Promise.resolve('pending')])).toBe('AbortError')
    r.released()
  } finally {
    mapped.resolve()
    await turn()
    reader.close()
  }
  expect(r.calls.some(c => c.startsWith('getMappedRange '))).toBe(false)
})

it.for(['submit', 'cut', 'verification'] as const)('closes pending and queued frames after a %s exception', async where => {
  const r = rig()
  const reader = await r.open()
  const fail = () => { r.emit(2); throw new Error(where) }
  if (where === 'submit') r.device.queue.submit = fail
  else if (where === 'cut') r.cut.mockImplementation(fail)
  else {
    const take = r.device.importExternalTexture.bind(r.device)
    let imports = 0
    r.device.importExternalTexture = d => ++imports === 2 ? fail() : take(d)
  }
  try {
    await expect(reader.range(0, 1)).rejects.toThrow(where)
    r.released()
  } finally {
    reader.close()
  }
  r.released()
})

it('transfers only the successful luma buffers and closes the rest once', async () => {
  const r = rig()
  const reader = await r.open()
  const got = await reader.range(0, 1)
  expect(got.verdict).toBe('frames')
  expect(got.luma).toHaveLength(2)
  expect(r.cut.mock.calls.map(([n]) => n)).toEqual([0, 1])
  reader.close()
  reader.close()
  r.controller.abort()
  expect(r.made.filter(b => !b.destroyed)).toHaveLength(2)
  for (const b of got.luma) b.destroy()
  r.released()
})
