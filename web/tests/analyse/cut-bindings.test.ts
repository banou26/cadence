import { expect, it, vi } from 'vite-plus/test'

import { AHEAD, cutScan, cutsOn } from '../../src/analyse/cuts-gpu.ts'
import { storage } from '../../src/device.ts'
import * as scouting from '../../src/scout/index.ts'
import { frameReader, I420_BYTES, readerLife } from '../../src/source/decode.ts'
import { repairOf, UNIT } from '../../src/source/host.ts'
import { measureOn, recheck } from '../../src/stream/measure.ts'
import { planeWindow } from '../../src/stream/planes.ts'
import * as planes from '../../src/stream/planes.ts'
import { append, windowOf } from '../../src/stream/window.ts'
import { recorder } from '../render/recorder.ts'

vi.mock('../../src/link/exact.ts', () => ({ exactOf: async () => ({ exact: true }) }))

it('omits the RGBA table for native scans and rejects other inputs before taking a slot or a frame number', async () => {
  const { g } = recorder()
  const writes = vi.spyOn(g.device.queue, 'writeBuffer')
  const table = () => writes.mock.calls.some(([, , bytes]) => bytes === UNIT.buffer)
  const scan = await cutScan(g, false, undefined, 'planes')
  expect(table()).toBe(false)
  scan.restart(42)
  const other = () => scan.push({ kind: 'luma', data: new Float32Array(0) })
  for (let i = 0; i < 24; i++) expect(other).toThrow(/native cut writer/)
  expect(await scan.push({ kind: 'planes', encode: () => {} })).toMatchObject({ n: 42, cut: true, pair: null })
  scan.destroy()

  const general = await cutScan(g)
  expect(table()).toBe(true)
  general.destroy()
  writes.mockRestore()
})

it.for([1, 3, AHEAD])('maps the submitted prefix of a native cut batch once (%i frames)', async count => {
  const { g, made, calls, stale } = recorder()
  const scan = await cutsOn(g, false, 'planes')
  const create = g.device.createBuffer.bind(g.device)
  const words = 624 + 456 + 148 * 15
  using _create = vi.spyOn(g.device, 'createBuffer').mockImplementation(d => {
    const b = create(d)
    if (d.usage & GPUBufferUsage.MAP_READ) {
      const read = b.getMappedRange.bind(b)
      b.getMappedRange = () => {
        const raw = read()
        const data = new Uint32Array(raw)
        for (let i = 0; i < count; i++) {
          data[i * words] = i + 1
          data[(i + 1) * words - 1] = 0x80000000 + i
          data[i * words + 624] = 148
        }
        return raw
      }
    }
    return b
  })
  try {
    const { end } = scan.frameGroup(AHEAD)!
    const answers = []
    for (let i = 0; i < count; i++) {
      scan.send(i, { kind: 'planes', encode: () => {} })
      answers.push(scan.ops.frame(i).then(mask => [mask[0], scan.last.measured?.ok.at(-1)]))
      expect(scan.stats.submits).toBe(i + 1)
    }
    const maps = () => calls.filter(s => s.startsWith('mapAsync '))
    expect(maps()).toHaveLength(count === AHEAD ? 1 : 0)
    end()
    end()
    const result = await Promise.all(answers)
    expect(result.map(r => r[0])).toEqual(Array.from({ length: count }, (_, i) => i + 1))
    if (count > 1) expect(result.at(-1)?.[1]).toBe(0x80000000 + count - 1)
    expect(maps()).toHaveLength(1)
    expect(scan.stats.reads).toBe(1)
    const copies = calls.filter(s => s.startsWith('copyBufferToBuffer '))
    for (let i = 0; i < count; i++) {
      const first = i * words * 4
      expect(copies.slice(3 * i, 3 * i + 3).map(s => s.split(' ').slice(-2).map(Number))).toEqual([
        [first, 624 * 4], [first + 624 * 4, 456 * 4], [first + (624 + 456) * 4, 148 * 15 * 4],
      ])
    }
    expect(stale).toEqual([])
  } finally { scan.destroy() }
  expect(made.filter(b => !b.destroyed)).toEqual([])
})

it.for(['throw', 'reject', 'range'])('rejects every cut verdict when a shared mapping fails at %s', async where => {
  const { g, made } = recorder()
  const scan = await cutScan(g, false, undefined, 'planes', true)
  const create = g.device.createBuffer.bind(g.device)
  const error = new Error('lost frame batch')
  const fail = (): never => { throw error }
  using _create = vi.spyOn(g.device, 'createBuffer').mockImplementation(d => {
    const b = create(d)
    if (d.usage & GPUBufferUsage.MAP_READ) {
      if (where === 'range') b.getMappedRange = fail
      else b.mapAsync = where === 'throw' ? fail : () => Promise.reject(error)
    }
    return b
  })
  try {
    const { end } = scan.frameGroup(AHEAD)!
    const pending = Promise.allSettled(Array.from({ length: AHEAD }, () => scan.push({ kind: 'planes', encode: () => {} })))
    end()
    await scan.idle()
    expect(scan.waiting()).toBe(0)
    expect(await pending).toEqual(Array(AHEAD).fill({ status: 'rejected', reason: error }))
  } finally { scan.destroy() }
  expect(made.filter(b => !b.destroyed)).toEqual([])
  const raw = await cutsOn(g, false, 'planes')
  try {
    const { end } = raw.frameGroup(AHEAD)!
    const rows = Array.from({ length: AHEAD }, (_, n) => {
      raw.send(n, { kind: 'planes', encode: () => {} })
      return raw.ops.frame(n)
    })
    end()
    const settled = vi.fn()
    void Promise.allSettled(rows).then(settled)
    await vi.waitFor(() => expect(settled).toHaveBeenCalledWith(Array(AHEAD).fill({ status: 'rejected', reason: error })))
  } finally { raw.destroy() }
  expect(made.filter(b => !b.destroyed)).toEqual([])
})

it('discards an unfinished standalone cut group without requesting a map', async () => {
  const { g, calls, made } = recorder()
  const raw = await cutsOn(g, false, 'planes')
  raw.frameGroup(AHEAD)
  raw.send(0, { kind: 'planes', encode: () => {} })
  const pending = Promise.allSettled([raw.ops.frame(0)])
  raw.destroy()
  expect(await pending).toMatchObject([{ status: 'rejected', reason: { name: 'AbortError' } }])
  expect(calls.some(s => s.startsWith('mapAsync '))).toBe(false)
  expect(made.filter(b => !b.destroyed)).toEqual([])
})

it('closes every standalone cut group while earlier mappings are still pending', async () => {
  const { g, made } = recorder()
  const raw = await cutsOn(g, false, 'planes')
  const create = g.device.createBuffer.bind(g.device)
  const late = [Promise.withResolvers<void>(), Promise.withResolvers<void>()]
  const accessed = vi.fn()
  let mapped = 0
  using _create = vi.spyOn(g.device, 'createBuffer').mockImplementation(d => {
    const b = create(d)
    if (d.usage & GPUBufferUsage.MAP_READ) {
      b.mapAsync = () => late[mapped++]!.promise
      b.getMappedRange = accessed
    }
    return b
  })
  const reads = [1, 1, 2].map((count, n) => {
    raw.frameGroup(count)
    raw.send(n, { kind: 'planes', encode: () => {} })
    return raw.ops.frame(n)
  })
  const settled = vi.fn()
  void Promise.allSettled(reads).then(settled)
  try {
    expect(mapped).toBe(2)
    raw.destroy()
    raw.destroy()
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(made.filter(b => !b.destroyed).map(b => b.id)).toEqual([])
    expect(settled).toHaveBeenCalledWith(Array.from({ length: 3 }, () =>
      expect.objectContaining({ status: 'rejected', reason: expect.objectContaining({ name: 'AbortError' }) })))
  } finally {
    raw.destroy()
    late[0]!.resolve()
    late[1]!.reject(new Error('late map failure'))
    await Promise.allSettled(late.map(x => x.promise))
    await new Promise(resolve => setTimeout(resolve, 0))
  }
  expect(accessed).not.toHaveBeenCalled()
  expect(settled).toHaveBeenCalledOnce()
})

it.for(['discard', 'refuse', 'mapping', 'queue done'])('settles an interrupted cut batch without waiting on unrelated GPU work (%s)', async how => {
  const { g, made } = recorder()
  const read = Promise.withResolvers<void>()
  const queue = Promise.withResolvers<void>()
  const entered = vi.fn(), mapped = vi.fn(() => read.promise), accessed = vi.fn()
  using fence = vi.spyOn(g.device.queue, 'onSubmittedWorkDone').mockImplementation(() => queue.promise)
  const create = g.device.createBuffer.bind(g.device)
  using _create = vi.spyOn(g.device, 'createBuffer').mockImplementation(d => {
    const b = create(d)
    if (d.usage & GPUBufferUsage.MAP_READ) {
      b.mapAsync = mapped
      const data = b.getMappedRange.bind(b)
      b.getMappedRange = () => { accessed(); return data() }
    }
    return b
  })
  const stream = windowOf({
    id: 1, timescale: 90000, config: { codec: 'avc1.640028', codedWidth: 128, codedHeight: 96 },
    defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4,
  }, 0)
  append(stream, Array.from({ length: AHEAD + 1 }, (_, i) => ({ time: i / 24, key: i === 0 || i === AHEAD, data: Uint8Array.of(i) })))
  stream.planes = () => {
    const { untilClosed, abort } = readerLife()
    return {
      close: abort, untilClosed,
      range: async (first, last, take) => {
        const full = how === 'mapping' || how === 'queue done'
        for (let n = first; n <= (full ? last : first); n++) {
          await take(n, new Uint8Array(128 * 96 * 3 / 2), [0, 0, 0], { native: true, matrix: 'bt709', format: 'I420' })
        }
        entered()
        if (how === 'discard') await untilClosed(queue.promise)
        return { verdict: full ? 'frames' : 'refused', passes: 1, failed: full ? [] : [1], rejected: [], flushed: [] }
      },
    }
  }
  const scanner = await measureOn(g, stream, {
    active: () => true, yield: () => undefined, decision: vi.fn(),
    head: () => ({ time: 0, playing: false, epoch: 1, mode: 'auto', rate: 1 }),
  })
  const result = Promise.allSettled([scanner.scan(stream.groups[0]!)])
  let retiring: Promise<void> | undefined
  try {
    await vi.waitFor(() => expect(entered).toHaveBeenCalledOnce())
    if (how !== 'discard') {
      expect(fence).toHaveBeenCalled()
      expect(mapped).toHaveBeenCalledOnce()
    }
    if (how === 'queue done') {
      queue.resolve()
      await new Promise(resolve => setTimeout(resolve, 0))
    }
    const failed = vi.fn()
    void result.then(([outcome]) => failed(outcome!.status))
    scanner.pause('dispose')
    await vi.waitFor(() => expect(failed).toHaveBeenCalledWith('rejected'))
    const done = vi.fn()
    retiring = scanner.destroy().then(done)
    if (how === 'discard') expect(mapped).not.toHaveBeenCalled()
    await vi.waitFor(() => expect(done).toHaveBeenCalledOnce())
    expect(made.filter(b => !b.destroyed)).toEqual([])
  } finally {
    queue.resolve()
    if (how === 'queue done') read.resolve()
    else read.reject(new Error('late device reply'))
    await Promise.allSettled([read.promise, result])
    await (retiring ?? scanner.destroy())
  }
  expect(accessed).not.toHaveBeenCalled()
})

it('maps one decision buffer per live decode batch including the short tail', async () => {
  const { g, made, calls, stale } = recorder({ timestamps: true, rate: () => 100 })
  const create = g.device.createBuffer.bind(g.device)
  const words = 624 + 456 + 148 * 15
  const sizes: number[] = []
  using _create = vi.spyOn(g.device, 'createBuffer').mockImplementation(d => {
    const b = create(d)
    if ((d.usage & GPUBufferUsage.MAP_READ) && d.size % (words * 4) === 0) {
      sizes.push(d.size / (words * 4))
      const read = b.getMappedRange.bind(b)
      b.getMappedRange = () => {
        const raw = read()
        const u = new Uint32Array(raw)
        for (let i = 624; i < u.length; i += words) u[i] = 1
        return raw
      }
    }
    return b
  })
  const count = 2 * AHEAD + 2
  const source = windowOf({
    id: 1, timescale: 90000, config: { codec: 'avc1.640028', codedWidth: 128, codedHeight: 96 },
    defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4,
  }, 0)
  const bytes = 128 * 96 * 3 / 2
  const frames = planeWindow(bytes)
  for (let i = 0; i < count; i++) frames.put(i, new Uint8Array(bytes).fill(i))
  source.planes = frames.take(0, count - 1)!.pictures(0)
  append(source, Array.from({ length: count + 1 }, (_, i) => ({ time: i / 24, key: i === 0 || i === count, data: Uint8Array.of(i) })))
  const seen: number[] = []
  const scanner = await measureOn(g, source, {
    active: () => true, yield: () => undefined, decision: vi.fn(), sample: (_, data) => { seen.push(data[0]!) },
    head: () => ({ time: 0, playing: false, epoch: 1, mode: 'auto', rate: 1 }),
  })
  calls.length = 0
  try {
    await scanner.scan(source.groups[0]!)
    expect(seen).toEqual(Array.from({ length: count }, (_, n) => n))
    expect(sizes).toEqual([AHEAD, AHEAD, 2])
    expect(calls.filter(s => s.startsWith('mapAsync '))).toHaveLength(3)
    expect(calls.filter(s => s.startsWith('submit '))).toHaveLength(count)
    expect(stale).toEqual([])
  } finally { await scanner.destroy() }
  expect(made.filter(b => !b.destroyed)).toEqual([])
})

it('keeps submitted results when a later cut writer fails and the batch closes early', async () => {
  const { g, made, calls } = recorder()
  const scan = await cutScan(g, false, undefined, 'planes', true)
  const input = { kind: 'planes', encode: () => {} } as const
  try {
    expect(() => scan.frameGroup(AHEAD + 1)).toThrow(/batch/)
    const { end } = scan.frameGroup(AHEAD)!
    const first = scan.push(input)
    expect(() => scan.frameGroup(2)).toThrow(/batch/)
    expect(() => scan.push({ kind: 'planes', encode() { throw new Error('upload refused') } })).toThrow(/upload refused/)
    end()
    await expect(first).resolves.toMatchObject({ n: 0 })
    scan.restart(31)
    const { end: next } = scan.frameGroup(AHEAD)!
    end()
    const later = scan.push(input)
    expect(calls.filter(s => s.startsWith('mapAsync '))).toHaveLength(1)
    await scan.idle()
    next()
    await expect(later).resolves.toMatchObject({ n: 31 })
    expect(scan.stats.reads).toBe(2)
  } finally { scan.destroy() }
  expect(made.filter(b => !b.destroyed)).toEqual([])
})

it('observes every failed read even if an earlier failure stops ordered judgment', async () => {
  const { g, made } = recorder()
  const scan = await cutScan(g)
  const maps = Array.from({ length: AHEAD }, () => Promise.withResolvers<void>())
  const create = g.device.createBuffer.bind(g.device)
  let n = 0
  using _create = vi.spyOn(g.device, 'createBuffer').mockImplementation((info) => {
    const buffer = create(info)
    if (info.usage & GPUBufferUsage.MAP_READ) buffer.mapAsync = () => maps[n++]!.promise
    return buffer
  })
  try {
    const data = new Float32Array(135 * 240)
    const pending = Promise.allSettled(maps.map(() => scan.push({ kind: 'luma', data })))
    expect(n).toBe(AHEAD)
    const failure = new Error('first cut read')
    for (const read of maps.slice(1)) read.reject(new Error('later cut read'))
    await new Promise(resolve => setTimeout(resolve, 0))
    maps[0]!.reject(failure)
    const results = await pending
    await new Promise(resolve => setTimeout(resolve, 0))
    await scan.idle()
    expect(scan.waiting()).toBe(0)
    for (const result of results) {
      expect(result.status).toBe('rejected')
      if (result.status === 'rejected') expect(result.reason).toBe(failure)
    }
  } finally {
    scan.destroy()
  }
  expect(made.filter(b => !b.destroyed)).toEqual([])
})

it('keeps the slot and preceding frame when a native cut writer throws', async () => {
  const { g, made } = recorder()
  const scan = await cutsOn(g, false, 'planes')
  const slots = new Set<GPUBuffer>()
  const retry = () => scan.send(1, { kind: 'planes', encode: (_pass, _small, slot) => {
    slots.add(slot)
    throw new Error('interrupted upload')
  } })
  try {
    scan.send(0, { kind: 'planes', encode: () => {} })
    await scan.ops.frame(0)
    for (let i = 0; i < 24; i++) expect(retry).toThrow('interrupted upload')
    expect(scan.stats.submits).toBe(1)
    scan.send(1, { kind: 'planes', encode: (_pass, _small, slot) => { slots.add(slot) } })
    await scan.ops.frame(1)
    expect(scan.last.measured).toBeDefined()
    expect(slots.size).toBe(1)
  } finally {
    scan.destroy()
  }
  expect(made.filter((b) => !b.destroyed)).toEqual([])
})

it.for(['copy', 'finish', 'submit', 'map'] as const)('releases an unreturned cut read after a synchronous %s failure', async stage => {
  const { g, made } = recorder()
  const scan = await cutsOn(g, false, 'planes')
  const { device } = g
  const failure = new Error('interrupted cut')
  const fail = (): never => { throw failure }
  const create = device.createCommandEncoder.bind(device)
  const allocate = device.createBuffer.bind(device)
  using _encoder = vi.spyOn(device, 'createCommandEncoder').mockImplementationOnce(() => {
    const e = create()
    if (stage === 'copy') e.copyBufferToBuffer = fail
    if (stage === 'finish') e.finish = fail
    return e
  })
  using _allocate = vi.spyOn(device, 'createBuffer').mockImplementation(d => {
    const b = allocate(d)
    if (stage === 'map' && (d.usage & GPUBufferUsage.MAP_READ)) b.mapAsync = fail
    return b
  })
  using submit = vi.spyOn(device.queue, 'submit')
  if (stage === 'submit') submit.mockImplementationOnce(fail)
  try {
    expect(() => scan.send(0, { kind: 'planes', encode: () => {} })).toThrow(failure)
  } finally { scan.destroy() }
  expect(made.filter(b => !b.destroyed)).toEqual([])
})

it.for(['scan', 'retry', 'link', 'recheck', 'background'] as const)('closes a native reader during its second copy only on disposal (%s)', async action => {
  const { g, made } = recorder()
  const stream = windowOf({
    id: 1, timescale: 90_000, config: { codec: 'avc1.640028' },
    defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4,
  }, 0)
  const link = action === 'link'
  append(stream, Array.from({ length: link || action === 'recheck' ? 5 : 1 }, (_, n) => ({ time: n / 24, key: n === 0, data: Uint8Array.of(n) })), true)
  const makeWindow = planes.planeWindow, scout = scouting.scout
  using cache = vi.spyOn(planes, 'planeWindow')
  using search = vi.spyOn(scouting, 'scout')
  if (link) {
    // Keep just the last three pictures so linking needs a second decoder for the missing prefix.
    Object.assign(g.device, { limits: { maxBufferSize: 1 << 26 } })
    stream.planes = (feed, options) => frameReader(feed, options, 'i420')
    cache.mockImplementationOnce(bytes => makeWindow(bytes, 3 * bytes))
    search.mockImplementationOnce(async (...args) => ({
      ...await scout(...args),
      run: async () => ({
        n: 4, verdict: 'goes on' as const, stride: 1, pairs: [], waits: 0, submits: 0, awaited: 0, longestSubmit: 0,
        ms: { wall: 0, gpu: {} }, noise: { tau: 0.01, stepped: false, picks: [], moves: [], gains: [], rounds: [] },
      }),
    }))
  }
  let opened = 0
  const copying = vi.fn(), close = vi.fn()
  const resume = Promise.withResolvers<void>()
  vi.stubGlobal('EncodedVideoChunk', function (chunk: EncodedVideoChunkInit) { return chunk })
  vi.stubGlobal('VideoDecoder', function ({ output }: VideoDecoderInit) {
    const delay = ++opened === (link ? 2 : 1)
    return {
      state: 'configured', configure() {}, close, addEventListener() {}, decodeQueueSize: 0, flush: async () => {},
      decode({ timestamp }: EncodedVideoChunk) {
        let reads = 0
        output({
          timestamp, format: 'I420', visibleRect: { width: 1920, height: 1080 }, displayWidth: 1920, displayHeight: 1080,
          colorSpace: { matrix: 'bt709', fullRange: false }, close() {},
          async copyTo(_data: Uint8Array, { layout }: VideoFrameCopyToOptions) {
            if (++reads === 2 && delay) { copying(); await resume.promise }
            return layout
          },
        } as unknown as VideoFrame)
      },
    }
  })
  let active = true
  const scanner = await measureOn(g, stream, {
    simd: true, active: () => active, yield: () => undefined, decision: vi.fn(),
    head: () => ({ time: 0, playing: false, epoch: 1, mode: 'auto', rate: 1 }),
  })
  const owner = new AbortController()
  const check = () => recheck(g, stream, {
    span: { frames: [0, 3], first: 0, outputs: 10 }, reason: 'independent motion', share: 0.06,
    linked: {
      tau: 0.01, lead: 0, kind: { native: true, format: 'I420', matrix: 'bt709' },
      tracks: [{ model: 'translation', size: [1080, 1920], frames: 4, support: 0.9,
        matrices: Float64Array.from([0, 4, 8, 12].flatMap(x => [1, 0, x, 0, 1, 0, 0, 0, 1])),
      }],
    },
  }, () => active, () => undefined, false, () => false, owner.signal)
  const done = action === 'recheck' ? check() : link ? scanner.again(0, 3, []) : action === 'retry' ? scanner.again(0, 0) : scanner.scan(stream.groups[0]!)
  const result = Promise.allSettled([done])
  try {
    await vi.waitFor(() => expect(copying).toHaveBeenCalledOnce())
    using write = vi.spyOn(g.device.queue, 'writeBuffer')
    using submit = vi.spyOn(g.device.queue, 'submit')
    active = action === 'background'
    if (action === 'recheck') owner.abort()
    else if (active) scanner.pause()
    else scanner.pause('dispose')
    const closed = close.mock.calls.length
    resume.resolve()
    const [outcome] = await result
    if (active) {
      expect(closed).toBe(0)
      expect(outcome.status).toBe('fulfilled')
      expect(submit).toHaveBeenCalled()
    } else {
      expect(write).not.toHaveBeenCalled()
      expect(submit).not.toHaveBeenCalled()
      expect(closed).toBe(link ? 2 : 1)
      if (action === 'recheck') expect(outcome).toEqual({ status: 'fulfilled', value: undefined })
      else expect(outcome).toMatchObject({ status: 'rejected', reason: { name: 'AbortError' } })
    }
    expect(close).toHaveBeenCalledTimes(link ? 2 : 1)
  } finally {
    resume.resolve()
    await result
    await scanner.destroy()
    vi.unstubAllGlobals()
  }
  expect(made.filter(b => !b.destroyed)).toEqual([])
})

it.for(['retry', 'resize'])('allocates and uploads nothing when disposal interrupts %s compilation', async stage => {
  const { g, made } = recorder()
  const stream = windowOf({
    id: 1, timescale: 90_000, config: { codec: 'avc1.640028', ...(stage === 'resize' && { codedWidth: 1280, codedHeight: 720 }) },
    defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4,
  }, 0)
  const close = vi.fn(), range = vi.fn()
  stream.planes = () => ({ close, range, untilClosed: p => p })
  append(stream, [{ time: 0, key: true, data: Uint8Array.of(0) }], true)
  const scanner = await measureOn(g, stream, {
    active: () => true, yield: () => undefined, decision: vi.fn(),
    head: () => ({ time: 0, playing: false, epoch: 1, mode: 'auto', rate: 1 }),
  })
  const resume = Promise.withResolvers<void>(), compiling = vi.fn()
  const create = g.device.createComputePipelineAsync.bind(g.device)
  using _create = vi.spyOn(g.device, 'createComputePipelineAsync').mockImplementation(async descriptor => {
    if (descriptor.label === (stage === 'resize' ? 'scale I420' : 'I420 to RGB')) {
      compiling()
      await resume.promise
    }
    return create(descriptor)
  })
  const work = stage === 'resize' ? scanner.scan(stream.groups[0]!) : scanner.again(0, 0)
  const result = Promise.allSettled([work])
  try {
    await vi.waitFor(() => expect(compiling).toHaveBeenCalledOnce())
    const before = made.length
    using write = vi.spyOn(g.device.queue, 'writeBuffer')
    scanner.pause('dispose')
    const closed = close.mock.calls.length
    resume.resolve()
    const [outcome] = await result
    expect(closed).toBe(1)
    expect(write).not.toHaveBeenCalled()
    expect(made).toHaveLength(before)
    expect(outcome.status).toBe('rejected')
    expect(range).not.toHaveBeenCalled()
    expect(close).toHaveBeenCalledOnce()
  } finally {
    resume.resolve()
    await result
    await scanner.destroy()
  }
  expect(made.filter(b => !b.destroyed)).toEqual([])
})

it('takes the probe reader for the first native cut scan and closes it at the end', async () => {
  const { g } = recorder()
  const source = windowOf({
    id: 1, timescale: 90_000, config: { codec: 'avc1.640028' },
    defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4,
  }, 0)
  const saved = planeWindow(I420_BYTES)
  saved.put(0, new Uint8Array(I420_BYTES).fill(93))
  const retained = saved.take(0, 0)!
  const close = vi.fn()
  const probe = vi.fn<NonNullable<Parameters<typeof measureOn>[2]['probe']>>((group, feed) => {
    expect(group).toBe(source.groups[0])
    expect(feed.stamps?.[0]).toBe(0)
    const reader = retained.pictures(0)(feed, {})
    return { ...reader, close: () => { reader.close(); close() } }
  })
  const sample = vi.fn()
  const decision = vi.fn()
  append(source, [{ time: 0, key: true, data: Uint8Array.of(0) }], true)
  const scanner = await measureOn(g, source, {
    probe, sample, decision, active: () => true, yield: () => undefined,
    head: () => ({ time: 0, playing: false, epoch: 1, mode: 'auto', rate: 1 }),
  })
  try {
    await scanner.scan(source.groups[0]!)
    expect(probe).toHaveBeenCalledOnce()
    expect(close).toHaveBeenCalledOnce()
    expect(sample.mock.calls[0]![1].at(-1)).toBe(93)
    expect(decision).toHaveBeenCalledWith({ first: 0, last: 0, reason: 'one frame' })
  } finally {
    await scanner.destroy()
    retained.release()
  }
})

it('maps just the cut verdict in live playback, preserving scout and standalone timings', async () => {
  const { g, calls } = recorder({ timestamps: true, rate: () => 100 })
  const source = windowOf({
    id: 1, timescale: 90_000, config: { codec: 'avc1.640028' },
    defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4,
  }, 0)
  const planes = planeWindow(I420_BYTES)
  planes.put(0, new Uint8Array(I420_BYTES))
  source.planes = planes.take(0, 0)!.pictures(0)
  append(source, [{ time: 0, key: true, data: Uint8Array.of(0) }], true)
  const decision = vi.fn()
  const scanner = await measureOn(g, source, {
    active: () => true, yield: () => undefined, decision,
    head: () => ({ time: 0, playing: false, epoch: 1, mode: 'auto', rate: 1 }),
  })
  await scanner.scan(source.groups[0]!)
  await scanner.destroy()
  expect(decision).toHaveBeenCalledWith({ first: 0, last: 0, reason: 'one frame' })
  expect(calls.filter((s) => s.startsWith('mapAsync '))).toHaveLength(1)
  expect(calls.filter((s) => s.startsWith('createQuerySet '))).toHaveLength(1)
  expect(g.timestamps).toBe(true)

  calls.length = 0
  const timed = await cutScan(g)
  timed.restart(0)
  await timed.push({ kind: 'luma', data: new Float32Array(135 * 240) })
  expect(timed.stats.gpu.frame).toBeGreaterThan(0)
  expect(calls.filter((s) => s.startsWith('mapAsync '))).toHaveLength(2)
  timed.destroy()
})

it('retires the timestamp pool once after the last pending scan measurement', async () => {
  const { g, made, calls } = recorder({ timestamps: true, rate: () => 100 })
  const create = g.device.createBuffer.bind(g.device)
  const resume = Promise.withResolvers<void>()
  const wasMapped = vi.fn()
  using _create = vi.spyOn(g.device, 'createBuffer').mockImplementation(info => {
    const buffer = create(info)
    if ((info.usage & GPUBufferUsage.MAP_READ) && info.size === 16) {
      const map = buffer.mapAsync.bind(buffer)
      buffer.mapAsync = async (...args) => {
        wasMapped()
        await resume.promise
        await map(...args)
      }
    }
    return buffer
  })
  const scan = await cutsOn(g)
  const query = calls.find(c => c.startsWith('createQuerySet '))!.split(' ')[1]
  const destroyed = () => calls.filter(c => c === `destroy ${query}`)
  scan.send(0, { kind: 'luma', data: new Float32Array(135 * 240) })
  const pending = scan.ops.frame(0)
  scan.destroy()
  try {
    scan.destroy()
    expect(wasMapped).toHaveBeenCalledOnce()
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(destroyed()).toHaveLength(0)
  } finally { resume.resolve() }
  expect(await pending).toHaveLength(480)
  await new Promise(resolve => setTimeout(resolve, 0))
  expect(destroyed()).toHaveLength(1)
  expect(made.filter(b => !b.destroyed)).toHaveLength(0)
  expect(() => scan.send(1, { kind: 'luma', data: new Float32Array(0) })).toThrow('Closed')
})

it('starts afresh at every restart, and judges no frame while it is asked to wait', async () => {
  const { g } = recorder()
  const wait = vi.fn((): Promise<void> | undefined => undefined)
  const scan = await cutScan(g, false, wait)
  const push = () => scan.push({ kind: 'luma', data: new Float32Array(135 * 240) })
  // one restart more than the finder has places for frames
  for (let at = 200; at >= 0; at -= 10) {
    scan.restart(at, true)
    expect(await push()).toMatchObject({ n: at, cut: true, found: false, pair: null })
    expect(scan.end(at)).toEqual({ frames: [at, at], whole: true })
  }
  scan.restart(0)
  let go = () => {}
  wait.mockReturnValueOnce(new Promise<void>((r) => { go = r }))
  const judged = vi.fn()
  const last = push().then(judged)
  await new Promise((r) => setTimeout(r, 20))
  expect(judged).not.toHaveBeenCalled()
  go()
  await last
  scan.destroy()
})

it('refuses more frames ahead than it has places for, and a restart before their verdicts', async () => {
  const { g } = recorder()
  const scan = await cutScan(g, false, () => new Promise(() => {}))
  const push = () => scan.push({ kind: 'luma', data: new Float32Array(135 * 240) })
  scan.restart(0)
  for (let i = 0; i < AHEAD; i++) void push()
  expect(push).toThrow(/ahead/)
  expect(() => scan.restart(9)).toThrow(/not answered/)
  scan.destroy()
})

it('reuses scanner bindings by slot and pair while binding each new input buffer', async () => {
  const { g, calls } = recorder()
  const scanner = await cutsOn(g)
  const create = vi.spyOn(g.device, 'createBindGroup')
  const read = async (scan = scanner) => {
    const buffer = storage(g.device, 16)
    const from = calls.length
    create.mockClear()
    scan.send(0, { kind: 'rgba16', buffer })
    scan.send(1, { kind: 'rgba16', buffer })
    await scan.ops.frame(0)
    await scan.ops.frame(1)
    scan.forget()
    buffer.destroy()
    const log = calls.slice(from)
    const groups = log.filter((s) => s.includes('setBindGroup'))
    const dispatches = log.filter((s) => s.includes('dispatchWorkgroups'))
    return { groups, dispatches, buffer }
  }
  // A restart returns the two slots to a stack. The first and third runs use them in the same order.
  const first = await read()
  const reversed = await read()
  const again = await read()
  expect(again.dispatches).toEqual(first.dispatches)
  expect(again.dispatches.filter((line) => line === '  dispatchWorkgroups 144 1')).toHaveLength(2)
  expect(again.groups).toHaveLength(21)
  expect(create).toHaveBeenCalledTimes(2)
  for (const [d] of create.mock.calls) {
    const pixels = [...d.entries].find((e) => e.binding === 4)
    expect((pixels!.resource as GPUBufferBinding).buffer).toBe(again.buffer)
  }
  expect(again.groups.slice(1, 8)).toEqual(first.groups.slice(1, 8))
  expect(again.groups.slice(9)).toEqual(first.groups.slice(9))
  expect(again.groups.slice(1, 8)).toEqual(reversed.groups.slice(9, 16))
  for (let i = 1; i < 8; i++) expect(again.groups[i]).not.toBe(again.groups[i + 8])
  expect(again.groups.slice(16, 18)).not.toEqual(reversed.groups.slice(16, 18))
  expect(again.groups.slice(18, 20)).toEqual(reversed.groups.slice(18, 20))
  expect(again.groups[20]).not.toBe(reversed.groups[20])
  scanner.destroy()

  const next = await cutsOn(g)
  const fresh = await read(next)
  expect(fresh.dispatches).toEqual(first.dispatches)
  expect(create).toHaveBeenCalledTimes(21)
  expect(fresh.groups.some((group) => again.groups.includes(group))).toBe(false)
  next.destroy()
  create.mockRestore()
})

it.for(['rgba', 'card'] as const)('makes the buffer of a whole frame only once such a frame is given, and releases it (%s)', async (kind) => {
  const { g, calls, made } = recorder()
  const whole = () => made.filter((m) => m.bytes === 1080 * 1920 * 4)
  const scan = await cutsOn(g)
  const create = vi.spyOn(g.device, 'createBindGroup')
  const picture = storage(g.device, 16)
  scan.send(0, { kind: 'rgba16', buffer: picture })
  scan.send(1, { kind: 'rgba16', buffer: picture })
  await scan.ops.frame(0)
  await scan.ops.frame(1)
  create.mockClear()
  const from = calls.length
  await scan.ops.cells(0, new Uint8Array(480).fill(1))
  await scan.ops.cells(0, new Uint8Array(480))
  expect(whole()).toHaveLength(0)
  // One word a block for the shader, which reads 17 rows of 30. The second scene reuses the binding.
  expect(create).toHaveBeenCalledOnce()
  const bound = [...create.mock.calls[0]![0].entries].find((e) => e.binding === 4)!
  const { buffer } = bound.resource as GPUBufferBinding
  expect(buffer.size).toBe(17 * 30 * 4)
  const written = calls.slice(from).filter((s) => s.startsWith('writeBuffer '))
  expect(written).toHaveLength(2)
  for (const s of written) expect(s).toContain(`#${(buffer as unknown as { id: number }).id} 0 ${480 * 4} `)

  const repair = repairOf({ format: 'I420', matrix: 'bt709' })
  const input = { rgba: { kind: 'rgba', bytes: new Uint8Array(4), repair }, card: { kind: 'card', buffer: picture, repair } } as const
  for (const n of [2, 3]) {
    scan.send(n, input[kind])
    await scan.ops.frame(n)
  }
  expect(whole()).toHaveLength(1)
  scan.destroy()
  picture.destroy()
  expect(made.filter((m) => !m.destroyed)).toEqual([])
  create.mockRestore()
})

it('reduces sixteen partial peak lists before offering shifts, in scans and direct reads', async () => {
  const { g, calls } = recorder()
  const scan = await cutsOn(g)
  const submits = () => calls.filter((c) => c.includes('dispatchWorkgroups')).map((s) => s.trim())
  try {
    scan.send(0, { kind: 'luma', data: new Float32Array(135 * 240) })
    scan.send(1, { kind: 'luma', data: new Float32Array(135 * 240) })
    await scan.ops.frame(0)
    await scan.ops.frame(1)
    const peaks = ['dispatchWorkgroups 16 1', 'dispatchWorkgroups 1 1']
    expect(submits().slice(-3, -1)).toEqual(peaks)
    calls.length = 0
    await scan.peek.offer(new Float32Array(135 * 240))
    expect(submits()).toEqual(peaks)
  } finally {
    scan.destroy()
  }
})

it.for(['mapped', 'rejected'])('does not retain a late frame read after destruction (%s)', async (result) => {
  const { g, made } = recorder()
  const scan = await cutsOn(g, false, 'planes')
  const wait = Promise.withResolvers<void>()
  const create = g.device.createBuffer.bind(g.device)
  const spy = vi.spyOn(g.device, 'createBuffer').mockImplementation((d) => {
    const b = create(d)
    if (d.usage & GPUBufferUsage.MAP_READ) b.mapAsync = () => wait.promise
    return b
  })
  scan.send(0, { kind: 'planes', encode: () => {} })
  const value = scan.ops.frame(0)
  scan.destroy()
  spy.mockRestore()
  if (result === 'rejected') {
    wait.reject(new Error('map refused'))
    await expect(value).rejects.toThrow('map refused')
  } else {
    wait.resolve()
    await expect(value).resolves.toHaveLength(480)
  }
  expect(made.filter((b) => !b.destroyed)).toEqual([])
})

it('reuses the original pair when measuring zooms, and forgets it when the slot changes', async () => {
  const { g, calls, made } = recorder()
  const scan = await cutsOn(g, false, 'planes')
  const create = g.device.createBuffer.bind(g.device)
  const spy = vi.spyOn(g.device, 'createBuffer').mockImplementation((d) => {
    const b = create(d)
    if (d.usage & GPUBufferUsage.MAP_READ) {
      const range = b.getMappedRange.bind(b)
      b.getMappedRange = () => {
        const data = range()
        const u = new Uint32Array(data)
        const f = new Float32Array(data)
        if (u.length === 624 + 456 + 148 * 15) {
          u.fill(1, 0, 480)
          u.set([1, 0], 624)
        } else if (u.length === 456 + 148 * 15) {
          u[0] = 1
        } else if (u.length !== 9 * 15) {
          const measurements = (u.length - 960) / (456 + 148 * 15)
          for (let i = 0; i < measurements; i++) u[i * 456] = 1
          f.fill(1, u.length - 960)
        }
        return data
      }
    }
    return b
  })
  try {
    const push = async (n: number) => {
      scan.send(n, { kind: 'planes', encode: () => {} })
      await scan.ops.frame(n)
    }
    const shifts = () => calls.filter((c) => c.trim() === 'dispatchWorkgroups 8 148').length
    await push(0)
    await push(1)
    scan.last.measured!.ok.fill(0xffffffff)
    calls.length = 0
    expect(await scan.ops.motion(0, 1)).toEqual({ x: 0, motion: null })
    expect(shifts()).toBe(4)
    const before = scan.stats.submits
    expect(await scan.ops.share(0, 1, [0.05, 2, 5])).toBeNull()
    expect(scan.stats.submits).toBe(before)
    calls.length = 0
    await scan.ops.motion(1, 0)
    expect(shifts()).toBe(5)
    await scan.ops.motion(1, 0)
    expect(shifts()).toBe(9)
    scan.forget()
    expect(scan.last.measured).toBeUndefined()
    await push(0)
    await push(1)
    calls.length = 0
    await scan.ops.motion(1, 0)
    expect(shifts()).toBe(5)
    // A share with no usable shifts must actually measure the requested zoom.
    expect(await scan.ops.share(0, 1, [0.05, 2, 5])).toBe(0)
    expect(shifts()).toBe(6)
  } finally {
    spy.mockRestore()
    scan.destroy()
  }
  expect(made.filter((b) => !b.destroyed)).toEqual([])
})

it('intersects cut masks without a callback per block and keeps both source masks intact', async () => {
  const { g, stale } = recorder()
  const scan = await cutsOn(g, false, 'planes')
  const create = g.device.createBuffer.bind(g.device)
  const first = Uint8Array.from({ length: 480 }, (_, i) => Number(i % 5 !== 1))
  const second = Uint8Array.from({ length: 480 }, (_, i) => Number(i % 7 !== 3))
  const expected = first.map((x, i) => x & second[i]!)
  let source = first
  using _create = vi.spyOn(g.device, 'createBuffer').mockImplementation((d) => {
    const b = create(d)
    if (d.usage & GPUBufferUsage.MAP_READ) b.getMappedRange = () => {
      const words = new Uint32Array(d.size / 4)
      words.set(source)
      return words.buffer
    }
    return b
  })
  try {
    scan.send(0, { kind: 'planes', encode: () => {} })
    const a = await scan.ops.frame(0)
    using maps = vi.spyOn(Uint8Array.prototype, 'map')
    source = second
    scan.send(1, { kind: 'planes', encode: () => {} })
    const b = await scan.ops.frame(1)
    expect(maps.mock.contexts).not.toContain(a)
    expect(scan.last.measured!.tells).toEqual(expected)
    scan.last.measured!.tells.fill(0)
    expect(a).toEqual(first)
    expect(b).toEqual(second)
    expect(stale).toEqual([])
  } finally { scan.destroy() }
})
