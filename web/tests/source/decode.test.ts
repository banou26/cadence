import { afterEach, describe, expect, it, vi } from 'vite-plus/test'

import type { Gpu } from '../../src/device.ts'
import type { Feed, FrameReader, ReadOptions } from '../../src/source/decode.ts'
import type { VideoTrack } from '../../src/stream/mp4.ts'

import { pipeline } from '../../src/device.ts'
import { frameReader, I420_BYTES, keyIndex, nativeFeed, planeCheck, readerLife } from '../../src/source/decode.ts'
import { frameSource } from '../../src/source/index.ts'
import { append, feedOf, windowOf } from '../../src/stream/window.ts'

// The decoding half of the frame source against a decoder made here, in which the wrong frames this Chrome hands over
// can be provoked at will: a frame given after frames closed unread shows an earlier picture to a read made at once and
// its own a moment later (web/NOTES.md, the frames). What the reader must hold on every path: no frame that failed the
// check is handed on, a range that cannot be had right is refused, every VideoFrame is closed and every decoder it
// replaced is closed.

type World = {
  /** a frame given after this many frames closed unread shows an earlier picture to its first read */
  lateAfter: number
  /** frames whose every read, on every decoder, is the earlier picture (a wrong frame no second read can tell) */
  stuck: Set<number>
  /** frames that show an earlier picture to their first read on every decoder, whatever was read before them */
  late: Set<number>
  /** the first decoder made fails after this many chunks */
  failAfter?: number
  /** a frame given while the decoder is flushed is the picture of the group before, to every read (the hardware H.264
   * decoder at the stream's end) */
  flushStale?: boolean
  /** a new decoder's first frame is garbage to its first read (the hardware H.264 decoder) */
  firstGarbage?: boolean
  /** a new decoder's first frame is garbage to every read (the same decoder on the AMD part, some of the time) */
  firstStuck?: boolean
  /** every frame the first decoder gives is an earlier picture to its first read */
  lateOnFirst?: boolean
  /** frames whose first read throws (once) */
  throwOnce?: Set<number>
  /** a gate (ReadOptions `gate`) holds the reader: reads made meanwhile, and reads in all */
  held?: boolean
  readsHeld?: number
  reads?: number
  paused?: () => void
  copy?: () => Promise<void>
  flush?: () => Promise<void>
  lateOutput?: boolean
  planes?: { matrix?: string, transfer?: string, primaries?: string, fullRange?: boolean, height?: number,
    width?: number, displayWidth?: number, visibleWidth?: number, visibleHeight?: number, badStride?: boolean, changeV?: boolean, changeOnce?: Set<number>,
    layout?: (planes: PlaneLayout[]) => void,
    copied?: (bytes: Uint8Array) => void }
  // In a sliding feed the decoder carries microsecond timestamps across appends.
  live?: boolean
  open: number
  made: number
  closed: number
  frames: number
}

const GROUP = 10
const DELAY = 3
const content = (n: number) => (n % 250) + 1

let world: World
const fresh = (over: Partial<World> = {}): World => ({ lateAfter: Infinity, stuck: new Set(), late: new Set(), open: 0, made: 0, closed: 0, frames: 0, ...over })

type FakeFrame = { timestamp: number, format: null, colorSpace: { matrix: string }, closed: boolean, shown: number, copyTo: (dest: Uint8Array, options?: VideoFrameCopyToOptions) => Promise<void | PlaneLayout[]>, close: () => void }

const frameOf = (n: number, shown: number): FakeFrame => {
  world.open++
  world.frames++
  const f: FakeFrame = {
    timestamp: n, format: null, colorSpace: { matrix: 'bt709' }, closed: false, shown,
    copyTo: async (dest: Uint8Array) => {
      world.reads = (world.reads ?? 0) + 1
      if (world.held) world.readsHeld = (world.readsHeld ?? 0) + 1
      await world.copy?.()
      if (f.closed) throw new DOMException('closed', 'InvalidStateError')
      dest.fill(world.stuck.has(n) ? content(n - 5) : f.shown)
    },
    close: () => {
      if (!f.closed) world.open--
      f.closed = true
    },
  }
  return f
}

type Init = { output: (f: FakeFrame) => void, error: (e: Error) => void }

// a decoder of the stream below: units in groups of 10 from a key frame, B pictures two ahead (decode order 0, 3, 1, 2,
// 6, 4, 5, 9, 7, 8), each frame given once three more are decoded
function FakeDecoder(this: unknown, init: Init) {
  const id = world.made++
  const failAfter = id === 0 ? world.failAfter : undefined
  const chunks: { timestamp: number, type: string }[] = []
  const buffer: number[] = []
  let fed = 0
  const given: FakeFrame[] = []
  let flushing: (() => void)[] = []
  const listeners: (() => void)[] = []
  const d = {
    state: 'unconfigured' as string,
    get decodeQueueSize() { return chunks.length },
    configure: () => { d.state = 'configured' },
    addEventListener: (_: string, f: () => void) => { listeners.push(f) },
    decode: (chunk: { timestamp: number, type: string }) => {
      if (d.state !== 'configured') throw new DOMException('closed', 'InvalidStateError')
      if (fed === 0 && chunk.type !== 'key') throw new DOMException('key frame needed', 'DataError')
      chunks.push(chunk)
      fed++
      setTimeout(work, 0)
    },
    flush: () => world.flush?.() ?? new Promise<void>((resolve) => { flushing.push(resolve); setTimeout(work, 0) }),
    close: () => {
      if (d.state !== 'closed') world.closed++
      d.state = 'closed'
      chunks.length = 0
      if (world.lateOutput) queueMicrotask(() => init.output(frameOf(30, content(30))))
    },
    reset: () => { throw new Error('the reader never resets a decoder') },
  }
  // a frame shows its own picture, except to its first read when the frames given just before it were closed unread
  // (lateAfter of them), when it is one of the late ones, or when it is a new decoder's first (firstGarbage)
  const give = (n: number) => {
    const at = given.length
    const f = frameOf(n, content(n))
    given.push(f)
    if (world.planes) {
      const p = world.planes
      Object.assign(f, {
        format: 'I420', colorSpace: { matrix: p.matrix ?? 'bt709', fullRange: p.fullRange ?? false,
          transfer: p.transfer ?? null, primaries: p.primaries ?? null },
        displayWidth: p.displayWidth ?? p.width ?? 1920, displayHeight: p.height ?? 1080,
        visibleRect: { x: 0, y: 0, width: p.visibleWidth ?? p.width ?? 1920, height: p.visibleHeight ?? p.height ?? 1080 },
      })
      let reads = 0
      f.copyTo = async (dest: Uint8Array, opts?: VideoFrameCopyToOptions) => {
        if (opts?.layout) p.layout?.(opts.layout)
        dest.fill(content(world.live ? Math.round(n * 24 / 1e6) : n))
        p.copied?.(dest)
        if (world.throwOnce?.delete(n)) throw new DOMException('copyTo failed', 'OperationError')
        if (reads++ && (p.changeV || p.changeOnce?.delete(n))) dest[dest.length - 1] = 255
        return opts?.layout?.map(({ offset, stride }) => ({ offset, stride: stride + (p.badStride ? 1 : 0) }))
      }
      init.output(f)
      return
    }
    const copy = f.copyTo
    let read = false
    f.copyTo = async (dest) => {
      if (!read) {
        read = true
        if (world.throwOnce?.delete(n)) throw new DOMException('copyTo failed', 'OperationError')
        let unread = 0
        for (let i = at - 1; i >= 0 && given[i]!.closed && !(given[i] as FakeFrame & { read?: boolean }).read; i--) unread++
        const late = unread >= world.lateAfter || world.late.has(n) || (world.lateOnFirst === true && id === 0)
        f.shown = world.firstGarbage && at === 0 ? 0 : late ? content(n - 3) : content(n)
        ;(f as FakeFrame & { read?: boolean }).read = true
        await copy(dest)
        f.shown = world.firstStuck && at === 0 ? 0 : content(n)
        return
      }
      await copy(dest)
    }
    init.output(f)
  }
  // up to three chunks a task, so that several frames can wait in the page's queue at once
  const work = () => {
    if (d.state !== 'configured') return
    if (world.paused) return world.paused()
    for (let k = 0; k < 3 && chunks.length; k++) {
      const chunk = chunks.shift()!
      if (failAfter !== undefined && fed > failAfter) {
        d.state = 'closed'
        world.closed++
        init.error(new DOMException('Decoding error.', 'EncodingError'))
        return
      }
      buffer.push(chunk.timestamp)
      buffer.sort((a, b) => a - b)
      while (buffer.length > DELAY) give(buffer.shift()!)
      for (const f of listeners) f()
    }
    if (!chunks.length && flushing.length) {
      while (buffer.length) {
        const n = buffer.shift()!
        if (world.flushStale) world.stuck.add(n)
        give(n)
      }
      const done = flushing
      flushing = []
      for (const f of done) f()
    }
  }
  return d
}

function FakeChunk(this: unknown, init: { type: string, timestamp: number }) {
  return init
}

const g = globalThis as Record<string, unknown>
g.VideoDecoder = FakeDecoder
g.EncodedVideoChunk = FakeChunk
g.GPUTextureUsage = { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4 }

const FRAMES = 100
const order = (i: number) => {
  const group = Math.floor(i / GROUP) * GROUP, k = i % GROUP
  if (k === 0) return group
  const mini = Math.floor((k - 1) / 3) * 3, at = (k - 1) % 3
  return group + mini + (at === 0 ? 3 : at)
}
const feed: Feed = {
  config: { codec: 'fake' },
  units: Array.from({ length: FRAMES }, (_, i) => ({ n: order(i), key: i % GROUP === 0 })),
  data: async () => new Uint8Array(1),
}

// what a run hands on: frame -> the byte its every pixel was
const run = async (ranges: [number, number][], options: ReadOptions = {}) => {
  const reader = frameReader(feed, options)
  const taken = new Map<number, number>()
  const reads = []
  for (const [first, last] of ranges) {
    const got = new Map<number, number>()
    const read = await reader.range(first, last, async (n, rgba) => {
      // every pixel the same picture: the first, the middle and the last byte stand for it
      expect(rgba[0]).toBe(rgba[rgba.length >> 1])
      // a frame is handed on once a range, after it passed
      expect(got.has(n)).toBe(false)
      got.set(n, rgba[0]!)
    })
    if (read.verdict === 'frames') {
      expect([...got.keys()].sort((a, b) => a - b)).toEqual(Array.from({ length: last - first + 1 }, (_, k) => first + k))
      for (const [n, v] of got) taken.set(n, v)
    }
    reads.push(read)
    // nothing left open between ranges but the frames the decoder gives ahead of the range (the chunks in it, 8 at most)
    expect(world.open).toBeLessThanOrEqual(8 + DELAY + 1)
  }
  reader.close()
  return { taken, reads, wrong: [...taken].filter(([n, v]) => v !== content(n)).map(([n]) => n) }
}

const settleAll = async () => {
  for (let i = 0; i < 4; i++) await new Promise((resolve) => setTimeout(resolve, 0))
}

afterEach(async () => {
  await settleAll()
  // every frame given was closed, and every decoder made was closed
  expect(world.open).toBe(0)
  expect(world.closed).toBe(world.made)
})

it('shares cancellation across picture waits and drops each completed operation', async () => {
  world = fresh()
  const { signal, abort, untilClosed } = readerLife()
  const listen = vi.spyOn(signal, 'addEventListener')
  const copy = Promise.withResolvers<number>(), gate = Promise.withResolvers<void>()
  const additions = vi.spyOn(Set.prototype, 'add')
  const copying = untilClosed(copy.promise)
  const pending = additions.mock.contexts[0]
  additions.mockRestore()
  const waiting = Promise.allSettled([copying, untilClosed(gate.promise)])
  const error = new Error('failed read')
  for (let i = 0; i < 64; i++) expect(await untilClosed(Promise.resolve(i))).toBe(i)
  await expect(untilClosed(Promise.reject(error))).rejects.toBe(error)
  expect(pending).toHaveProperty('size', 2)
  await expect(untilClosed(new Proxy(Promise.resolve(), {}))).rejects.toBeInstanceOf(TypeError)
  expect(pending).toHaveProperty('size', 2)
  abort()
  expect(pending).toHaveProperty('size', 0)
  abort()
  copy.resolve(42)
  gate.reject(error)
  const closed = { status: 'rejected', reason: signal.reason }
  expect(await waiting).toEqual([closed, closed])
  expect(signal.reason).toMatchObject({ name: 'AbortError' })
  await expect(untilClosed(Promise.reject(error))).rejects.toBe(signal.reason)
  expect(listen.mock.calls.length).toBeLessThanOrEqual(1)
})

it('releases the following frame when the previous consumer is still waiting at close', async () => {
  world = fresh()
  const reader = frameReader(feed)
  const entered = Promise.withResolvers<void>(), blocked = Promise.withResolvers<void>()
  const seen: number[] = []
  const reading = reader.range(0, 1, n => {
    seen.push(n)
    entered.resolve()
    return blocked.promise
  }).then(() => 'completed', (e: Error) => e.name)
  try {
    await entered.promise
    expect(world.open).toBeGreaterThan(0)
    reader.close()
    await settleAll()
    expect(await Promise.race([reading, Promise.resolve('pending')])).toBe('AbortError')
    expect(world.open).toBe(0)
  } finally {
    blocked.reject(new Error('late consumer failure'))
    reader.close()
    await settleAll()
  }
  expect(seen).toEqual([0])
})

describe('the native planes of an 8 bit frame', () => {
  const avc: Feed = { ...feed, config: { codec: 'avc1.640028', codedWidth: 1920, codedHeight: 1080, hardwareAcceleration: 'prefer-hardware' } }
  it('selects the software decoder only after a checked native read, keeping the original configuration intact', async () => {
    const support = vi.fn(async () => ({ supported: true }))
    vi.stubGlobal('VideoDecoder', Object.assign(FakeDecoder, { isConfigSupported: support }))
    world = fresh({ planes: {} })
    try {
      expect((await nativeFeed(avc, 0))?.config.hardwareAcceleration).toBe('prefer-software')
      expect(avc.config.hardwareAcceleration).toBe('prefer-hardware')
      world.planes = { fullRange: true }
      expect(await nativeFeed(avc, 2)).toBeUndefined()
      world.planes = { changeV: true }
      expect(await nativeFeed(avc, 2)).toBeUndefined()
      support.mockResolvedValueOnce({ supported: false })
      expect(await nativeFeed(avc, 2)).toBeUndefined()
      expect(await nativeFeed({ ...avc, config: { ...avc.config, codec: 'hev1.2.4.L120' } }, 2)).toBeUndefined()
      expect(await nativeFeed({ ...avc, config: { ...avc.config, codedHeight: 720 } }, 2)).toBeUndefined()
      expect(support).toHaveBeenCalledTimes(5)
      expect(world.made).toBe(4)
    } finally {
      vi.unstubAllGlobals()
    }
  })
  it.for(['unconfigured', 'closed'])('retires a decoder whose configure call throws while %s', state => {
    world = fresh()
    const close = vi.fn(), failure = new TypeError('invalid config')
    vi.stubGlobal('VideoDecoder', function () {
      return { state, close, addEventListener() {}, configure() { throw failure } }
    })
    try {
      expect(() => frameReader(avc, {}, 'i420')).toThrow(failure)
      expect(close).toHaveBeenCalledTimes(state === 'closed' ? 0 : 1)
    } finally { vi.unstubAllGlobals() }
  })

  it.for(['support', 'decoder'])('aborts a stalled native probe without handing off a picture (%s)', async (stage) => {
    const support = Promise.withResolvers<{ supported: boolean }>()
    const waiting = Promise.withResolvers<void>()
    const controller = new AbortController(), keep = vi.fn()
    const stream: Feed = { ...avc, config: { ...avc.config, hardwareAcceleration: 'prefer-software' }, stamps: feed.units.map((u) => u.n) }
    world = fresh({ planes: {}, paused: waiting.resolve, lateOutput: true })
    vi.stubGlobal('VideoDecoder', Object.assign(FakeDecoder, { isConfigSupported: () => support.promise }))
    try {
      const seen = vi.fn()
      const configured = vi.fn()
      const opening = nativeFeed(stream, 0, controller.signal, { keep, configured }).then(seen, seen)
      if (stage === 'decoder') {
        support.resolve({ supported: true })
        await waiting.promise
      }
      controller.abort()
      await settleAll()
      expect(seen).toHaveBeenCalledWith(controller.signal.reason)
      expect(world.closed).toBe(Number(stage === 'decoder'))
      expect(configured).toHaveBeenCalledTimes(Number(stage === 'decoder'))
      expect(keep).not.toHaveBeenCalled()
      support.reject(new Error('late failure'))
      await opening
    } finally {
      support.resolve({ supported: true })
      vi.unstubAllGlobals()
    }
  })
  it('closing a file during the native probe releases the decoder while its copy is pending', async () => {
    const entered = Promise.withResolvers<void>(), waiting = Promise.withResolvers<void>()
    const signal = new AbortController()
    world = fresh({ planes: {} })
    const slow = { ...avc, data: async () => { entered.resolve(); await waiting.promise; return new Uint8Array(1) } }
    vi.stubGlobal('VideoDecoder', Object.assign(FakeDecoder, { isConfigSupported: async () => ({ supported: true }) }))
    try {
      const opening = nativeFeed(slow, 0, signal.signal)
      await entered.promise
      signal.abort()
      await expect(opening).rejects.toMatchObject({ name: 'AbortError' })
      expect(world.closed).toBe(1)
    } finally {
      waiting.resolve()
      vi.unstubAllGlobals()
    }
  })

  it.for(['empty', 'key', 'wrong successor', 'changed', 'error', 'verified', 'late key', 'late successor', 'cancel late', 'warm first'])('never flushes a short native probe (%s)', async (what) => {
    world = fresh()
    const units = Array.from({ length: 32 }, (_, n) => ({ n, key: !n }))
    const stream: Feed = {
      ...avc, config: { ...avc.config, codedWidth: 6, codedHeight: 4, hardwareAcceleration: 'prefer-software' },
      units, stamps: units.map(u => u.n * 1000),
    }
    const flush = vi.fn(async () => {})
    const abort = new AbortController()
    let submitted = 0, reads = 0, reader: FrameReader | undefined
    vi.stubGlobal('VideoDecoder', Object.assign(function (init: Init) {
      world.made++
      const send = (n: number, stamp = 1000 * n) => init.output(Object.assign(frameOf(stamp, n), {
        format: 'I420', colorSpace: { matrix: 'bt709', fullRange: false },
        visibleRect: { width: 6, height: 4 }, displayWidth: 6, displayHeight: 4,
        copyTo: async (bytes: Uint8Array, { layout }: VideoFrameCopyToOptions) => {
          reads++
          if (reads === 2 && what === 'error') init.error(new Error('decode failed'))
          bytes.fill(what === 'changed' ? reads : n)
          return layout
        },
      }))
      return {
        state: 'configured', decodeQueueSize: 0, addEventListener() {}, configure() {}, flush,
        decode({ timestamp }: { timestamp: number }) {
          if (timestamp < 0 || ++submitted < 32 || what === 'empty') return
          if (what === 'warm first') {
            setTimeout(() => { send(0, -1); setTimeout(() => { send(0); send(1) }, 0) }, 0)
            return
          }
          if (what === 'late key') { setTimeout(() => { send(0); send(1) }, 0); return }
          send(0)
          if (what === 'cancel late') { setTimeout(() => { abort.abort(); send(1) }, 0); return }
          if (what === 'late successor') { setTimeout(() => send(1), 0); return }
          if (what !== 'key') send(what === 'wrong successor' ? 2 : 1)
        },
        close() { world.closed++ },
      }
    }, { isConfigSupported: async () => ({ supported: true }) }))
    try {
      const opening = nativeFeed(stream, 0, abort.signal, { prefix: true, keep: r => { reader = r } })
      const success = what === 'verified' || what === 'warm first' || what === 'late key' || what === 'late successor'
      if (what === 'cancel late') await expect(opening).rejects.toMatchObject({ name: 'AbortError' })
      else expect(!!await opening).toBe(success)
      expect(!!reader).toBe(success)
      expect(submitted).toBe(32)
      expect(flush).not.toHaveBeenCalled()
      if (reader) expect(reads).toBe(what === 'warm first' ? 3 : 2)
    } finally {
      reader?.close()
      vi.unstubAllGlobals()
    }
  })

  it.for(['no timestamps', 'other configuration', 'nonzero start'])('requires a reusable short native probe (%s)', async (why) => {
    const stream: Feed = {
      ...avc, config: { ...avc.config, hardwareAcceleration: why === 'other configuration' ? 'prefer-hardware' : 'prefer-software' },
      stamps: why === 'no timestamps' ? undefined : feed.units.map(u => u.n),
    }
    world = fresh({ planes: {} })
    const keep = vi.fn()
    vi.stubGlobal('VideoDecoder', Object.assign(FakeDecoder, { isConfigSupported: async () => ({ supported: true }) }))
    try {
      expect(await nativeFeed(stream, why === 'nonzero start' ? 1 : 0, undefined, { prefix: true, keep })).toBeUndefined()
      expect(keep).not.toHaveBeenCalled()
      expect(world.frames).toBe(0)
    } finally { vi.unstubAllGlobals() }
  })

  it.for(['read', 'mismatch', 'hold', 'abort', 'prefix'])('can hand off the native probe and the queued pictures with stable timestamps (%s)', async (action) => {
    const packets: number[] = []
    const stream: Feed = {
      ...feed, config: { ...avc.config, codedWidth: 6, codedHeight: 4, hardwareAcceleration: 'prefer-software' },
      stamps: feed.units.map((u) => Math.round(1e6 * u.n / 24)),
      data: async (i) => { packets.push(i); return Uint8Array.of(i) },
    }
    const copies: number[] = []
    world = fresh({ live: true, planes: { width: 6, height: 4, copied: (data) => copies.push(data.buffer.byteLength) } })
    vi.stubGlobal('VideoDecoder', Object.assign(FakeDecoder, { isConfigSupported: async () => ({ supported: true }) }))
    let reader: FrameReader | undefined
    const waiting = Promise.withResolvers<void>()
    let held = action === 'hold' || action === 'abort'
    try {
      const got = await nativeFeed(stream, 0, undefined, {
        prefix: action === 'prefix', simd: true, gate: () => held ? waiting.promise : undefined, keep: (r) => { reader = r },
      })
      expect(got?.config).toBe(stream.config)
      expect(copies).toEqual([36, 36, 36])
      expect(reader).toBeDefined()
      const warm = reader!
      expect(world.closed).toBe(0)
      if (action === 'mismatch') {
        const stamps = stream.stamps!.slice()
        stamps[0]!++
        expect(() => warm.slide!({ ...stream, stamps }, 0)).toThrow(/lookahead/)
        expect(() => warm.slide!(stream, 1)).toThrow(/left the window/)
        return
      }
      warm.slide!(stream, 0)
      const seen: number[] = [], stored: Uint8Array[] = []
      const reading = warm.range(0, 11, async (n, bytes, _row, _kind, owner) => {
        expect(owner!.data).toBe(bytes)
        owner!.data = new Uint8Array(36)
        seen.push(n)
        stored.push(bytes)
      })
      if (held) {
        await settleAll()
        expect(seen).toEqual([])
        if (action === 'abort') warm.close()
        held = false
        waiting.resolve()
      }
      if (action === 'abort') {
        await expect(reading).rejects.toMatchObject({ name: 'AbortError' })
        expect(seen).toHaveLength(0)
        return
      }
      expect((await reading).verdict).toBe('frames')
      expect(seen).toEqual(Array.from({ length: 12 }, (_, n) => n))
      expect(stored.map((b) => b.at(-1))).toEqual(seen.map(content))
      expect(copies.filter((size) => size > 36)).toHaveLength(11)
      expect(copies).toHaveLength(25)
      expect(packets).toEqual(packets.map((_, i) => i))
      expect(world.made).toBe(1)
    } finally {
      waiting.resolve()
      reader?.close()
      vi.unstubAllGlobals()
    }
  })

  it('refuses a first picture that disagrees on its second ordinary read, with no retry or handoff', async () => {
    world = fresh({ planes: { changeOnce: new Set([0]) } })
    const keep = vi.fn()
    vi.stubGlobal('VideoDecoder', Object.assign(FakeDecoder, { isConfigSupported: async () => ({ supported: true }) }))
    const stream: Feed = { ...avc, config: { ...avc.config, hardwareAcceleration: 'prefer-software' }, stamps: feed.units.map((x) => x.n) }
    try {
      expect(await nativeFeed(stream, 0, undefined, { keep, simd: true })).toBeUndefined()
      expect(keep).not.toHaveBeenCalled()
      expect([world.made, world.closed]).toEqual([1, 1])
    } finally { vi.unstubAllGlobals() }
  })

  const one = async (planes?: World['planes']) => {
    world = fresh({ planes })
    const r = frameReader(feed, {}, 'i420')
    try {
      const sizes: number[] = []
      const read = await r.range(2, 2, async (_n, bytes) => { sizes.push(bytes.length) })
      return { sizes, verdict: read.verdict }
    } finally {
      r.close()
    }
  }
  it('copies a tightly packed I420 frame twice, through the last chroma sample', async () => {
    expect(await one({})).toEqual({ sizes: [3110400], verdict: 'frames' })
    expect(await one({ changeV: true })).toEqual({ sizes: [], verdict: 'refused' })
  })
  it('uses a fixed word count throughout an ordinary comparison', async () => {
    const width = 65, height = 31
    const stream: Feed = { ...avc, config: { ...avc.config, codedWidth: width, codedHeight: height } }
    const reads = new Set<ArrayBufferLike>()
    world = fresh({ planes: { width, height, copied: (bytes) => { reads.add(bytes.buffer) } } })
    const reader = frameReader(stream, {}, 'i420')
    try {
      using lengths = vi.spyOn(Uint32Array.prototype, 'length', 'get')
      const result = await reader.range(2, 2, async () => {})
      expect(result.verdict).toBe('frames')
      expect(reads.size).toBe(2)
      expect(lengths.mock.contexts.filter((view) => view instanceof Uint32Array && reads.has(view.buffer)).length).toBeLessThanOrEqual(2)
    } finally { reader.close() }
  })

  it.for([4, 5, 6, 7])('rejects changes in every word and trailing byte of an ordinary %i by 3 read', async (width) => {
    const height = 3, size = width * height + 4 * Math.ceil(width / 2)
    const stream: Feed = { ...avc, config: { ...avc.config, codedWidth: width, codedHeight: height } }
    let copy = 0
    world = fresh({ planes: { width, height, copied: (bytes) => {
      const position = (copy >> 1) - 1
      if (copy++ % 2 && position >= 0 && position < size) bytes[position] = bytes[position]! ^ 128
    } } })
    const reader = frameReader(stream, { tries: 1 }, 'i420')
    const seen: number[] = []
    try {
      const result = await reader.range(2, 3 + size, async (n) => { seen.push(n) })
      expect(seen).toEqual([2, 3 + size])
      expect(result.failed).toEqual(Array.from({ length: size }, (_, i) => i + 3))
      expect(copy).toBe(2 * (size + 2))
    } finally { reader.close() }
  })

  it('checks the last partial word of each variable-size frame and honours the actual plane strides', async () => {
    for (const [w, h] of [[854, 478], [641, 479], [480, 640], [1280, 720]] as const) {
      const stream = { ...avc, config: { ...avc.config, codedWidth: w, codedHeight: h } }
      const y = w * h, stride = Math.ceil(w / 2), uv = stride * Math.ceil(h / 2)
      for (const changeV of [false, true]) {
        const layout = vi.fn()
        world = fresh({ planes: { width: w, height: h, changeV, layout } })
        const r = frameReader(stream, { simd: true }, 'i420')
        const sizes: number[] = []
        try {
          const got = await r.range(2, 2, async (_, b) => { sizes.push(b.byteLength) })
          expect(got.verdict).toBe(changeV ? 'refused' : 'frames')
          expect(sizes).toEqual(changeV ? [] : [y + 2 * uv])
          expect(layout).toHaveBeenCalledWith([{ offset: 0, stride: w }, { offset: y, stride }, { offset: y + uv, stride }])
        } finally { r.close() }
      }
    }
  })
  it('checks complete SIMD blocks and every shorter final block without sharing picture bytes', () => {
    world = fresh()
    for (const bytes of [1, ...Array.from({ length: 65 }, (_, i) => i + 64), 641 * 479 + 2 * 321 * 240, 3840 * 2160 * 3 / 2]) {
      const check = planeCheck(bytes)!
      expect(check.first.byteLength).toBe(bytes)
      expect(check.second.byteLength).toBe(bytes)
      expect(check.second.byteOffset).toBe(Math.ceil(bytes / 64) * 64)
      expect(check.first.buffer).toBe(check.second.buffer)
      const frame = new Uint8Array(bytes + 1).subarray(1).fill(42)
      check.second.set(frame)
      expect(check.matches(frame)).toBe(true)
      for (const i of [0, Math.max(0, bytes - 64), bytes - 1]) {
        check.second[i] = 21
        expect(check.matches(check.first)).toBe(false)
        check.second[i] = 42
      }
      expect(check.matches(check.first)).toBe(true)
      expect(check.matches(frame.subarray(1))).toBe(false)
    }
    for (const size of [0, -1, NaN, 1.5, Infinity, 128 * 1024 * 1024 + 1]) expect(planeCheck(size)).toBeUndefined()
  })

  it('checks every scan block through the final byte when the first slot is reused', () => {
    world = fresh()
    const block = 1024 * 1024
    for (const tail of [0, 1, 17, 63, 64, 65]) {
      const bytes = 2 * block + tail
      const check = planeCheck(bytes, true)!
      expect(check.second.byteOffset).toBe(block)
      const frame = new Uint8Array(bytes + 7).subarray(7)
      frame.fill(1, 0, block)
      frame.fill(2, block, 2 * block)
      frame.fill(3, 2 * block)
      check.second.set(frame)
      expect(check.matches(frame)).toBe(true)
      for (const i of [0, block - 1, block, 2 * block - 1, bytes - 1]) {
        frame[i]! ^= 128
        expect(check.matches(frame)).toBe(false)
        frame[i]! ^= 128
      }
      expect(check.matches(frame)).toBe(true)
    }
  })

  const borrowed = ['neither', 'first', 'second'].flatMap((refusal) => [true, false].map((display) => ({ refusal, display })))
  it.for(borrowed)('checks both reads in one private buffer unless the decoder refuses $refusal (display=$display)', async ({ refusal, display }) => {
    const width = 641, height = 479
    const dataSize = width * height + 2 * 321 * 240
    const stream = { ...avc, config: { ...avc.config, codedWidth: width, codedHeight: height } }
    const copies = new Map<ArrayBufferLike, Set<number>>()
    let errors = 0
    world = fresh({ planes: { width, height, copied: (bytes) => {
      const destinations = copies.get(bytes.buffer) ?? new Set<number>()
      copies.set(bytes.buffer, destinations.add(bytes.byteOffset))
      const target = bytes.byteOffset === 0 ? 'first' : 'second'
      if (bytes.buffer.byteLength > dataSize && target === refusal) {
        errors++
        throw new TypeError('Private storage not supported')
      }
    } } })
    const reader = frameReader(stream, { simd: true, ...(display ? { display: { width, height } } : { borrow: true }) }, 'i420')
    const seen: number[] = []
    try {
      const result = await reader.range(2, 4, async (n, data, _row, _kind, slot) => {
        expect(data).toHaveLength(dataSize)
        expect(data.at(-1)).toBe(content(n))
        if (refusal === 'neither') {
          expect(slot).toBeUndefined()
          expect(data.buffer.byteLength).toBeGreaterThan(dataSize)
          expect(copies.get(data.buffer)).toEqual(new Set([0, Math.ceil(dataSize / 64) * 64]))
        } else expect(data.buffer.byteLength).toBe(dataSize)
        seen.push(n)
      })
      expect(result.verdict).toBe('frames')
      expect(result.rejected).toEqual(refusal === 'neither' ? [] : [2])
      expect(errors).toBe(refusal === 'neither' ? 0 : 1)
      expect(seen.toSorted((a, b) => a - b)).toEqual([2, 3, 4])
      if (refusal === 'neither') expect(copies.size).toBe(1)
    } finally { reader.close() }
  })

  it('retries a changed final chroma byte on a display read with private verification', async () => {
    const width = 854, height = 478
    const stream = { ...avc, config: { ...avc.config, codedWidth: width, codedHeight: height } }
    world = fresh({ planes: { width, height, changeOnce: new Set([2]) } })
    const reader = frameReader(stream, { simd: true, display: { width, height } }, 'i420')
    try {
      const take = vi.fn(async () => {})
      expect(await reader.range(2, 2, take)).toMatchObject({ verdict: 'frames', rejected: [2], passes: 2 })
      expect(take).toHaveBeenCalledOnce()
    } finally { reader.close() }
  })

  it('compares every SIMD lane, the plane boundaries and the last block of an offset view', () => {
    const a = planeCheck()!, b = planeCheck()!
    expect(a.second.buffer).not.toBe(b.second.buffer)
    const bytes = new Uint8Array(I420_BYTES + 7).subarray(7)
    for (let i = 0; i < bytes.length; i++) bytes[i] = i * 13 + 1
    a.second.set(bytes)
    expect(a.matches(bytes)).toBe(true)
    expect(b.matches(bytes)).toBe(false)
    const y = 1920 * 1080, u = y + y / 4
    for (const pos of [0, 63, 64, y - 1, y, u - 1, u, ...Array.from({ length: 64 }, (_, i) => I420_BYTES - 64 + i)]) {
      bytes[pos] = bytes[pos]! ^ 128
      expect(a.matches(bytes)).toBe(false)
      bytes[pos] = bytes[pos]! ^ 128
    }
    expect(a.matches(bytes)).toBe(true)
    expect(a.matches(bytes.subarray(1))).toBe(false)
  })

  it('keeps both reads and retries a mismatch when SIMD compilation is unavailable', async () => {
    vi.resetModules()
    const { frameReader: readerOf } = await import('../../src/source/decode.ts')
    const blocked = vi.fn(function () { throw new Error('No WASM') })
    vi.stubGlobal('WebAssembly', { Module: blocked })
    world = fresh({ planes: { changeOnce: new Set([2]) } })
    const reader = readerOf(feed, { simd: true }, 'i420')
    try {
      const read = await reader.range(2, 2, async () => {})
      expect(read).toMatchObject({ verdict: 'frames', rejected: [2], passes: 2 })
      expect(blocked).toHaveBeenCalledOnce()
    } finally {
      reader.close()
      vi.unstubAllGlobals()
      vi.resetModules()
    }
  })

  it('checks the second I420 read in private memory and gives out only transferable first reads', async () => {
    const second = new Set<ArrayBufferLike>()
    world = fresh({ planes: { changeOnce: new Set([3]), copied: (bytes) => {
      if (bytes.byteOffset) second.add(bytes.buffer)
    } } })
    const reader = frameReader(feed, { simd: true, ordered: true }, 'i420')
    const got: number[] = []
    try {
      const read = await reader.range(2, 5, async (n, bytes, _row, _kind, slot) => {
        expect(second.has(bytes.buffer)).toBe(false)
        expect(bytes.buffer.byteLength).toBe(I420_BYTES)
        slot!.data = new Uint8Array(I420_BYTES)
        const retained = structuredClone(bytes, { transfer: [bytes.buffer] })
        expect(retained.at(-1)).toBe(content(n))
        got.push(n)
      })
      expect(read.rejected).toEqual([3, 4, 5])
      expect(got).toEqual([2, 3, 4, 5])
      expect([...second].map((b) => b.byteLength)).toEqual([64 * 65536])
    } finally { reader.close() }
  })

  it('falls back to ordinary buffers on a fresh decode if a second copy into WASM fails', async () => {
    let failures = 0
    world = fresh({ planes: { copied: (bytes) => {
      if (bytes.byteOffset) { failures++; throw new TypeError('Unsupported destination') }
    } } })
    const reader = frameReader(feed, { simd: true }, 'i420')
    try {
      const read = await reader.range(2, 2, async () => {})
      expect(read).toMatchObject({ verdict: 'frames', rejected: [2], passes: 2 })
      expect(failures).toBe(1)
    } finally { reader.close() }
  })
  it('reuses a replacement only after both native reads agree', async () => {
    world = fresh({ planes: {} })
    const r = frameReader(feed, {}, 'i420')
    const held: Uint8Array[] = []
    let next: Uint8Array | undefined
    try {
      const read = await r.range(2, 5, async (_n, bytes, _row, _kind, owner) => {
        expect(owner?.data).toBe(bytes)
        if (next) expect(bytes).toBe(next)
        held.push(bytes)
        owner!.data = new Uint8Array(bytes.length)
        next = owner!.data
      })
      expect(read.verdict).toBe('frames')
      expect(held.map((data) => data.at(-1))).toEqual([2, 3, 4, 5].map(content))
    } finally { r.close() }
    world = fresh({ planes: { changeV: true } })
    const rejected = frameReader(feed, {}, 'i420')
    const take = vi.fn()
    try {
      expect((await rejected.range(2, 2, take)).verdict).toBe('refused')
      expect(take).not.toHaveBeenCalled()
    } finally { rejected.close() }
  })
  it('refuses an opaque frame, other colour or shape, or unexpected plane layout', async () => {
    expect((await one({ matrix: 'smpte170m', transfer: 'smpte170m', primaries: 'smpte170m' })).verdict).toBe('frames')
    for (const p of [undefined, { matrix: 'bt2020-ncl' }, { fullRange: true }, { height: 1078 }, { badStride: true },
      { displayWidth: 1440 }, { displayWidth: 1920, visibleWidth: 1918 }, { visibleHeight: 1078 }, { transfer: 'pq' }, { primaries: 'bt2020' }]) {
      expect(await one(p)).toEqual({ sizes: [], verdict: 'refused' })
    }
  })
})

describe('the fake decoder stands for this Chrome', () => {
  it('gives every frame in order, and with no check hands on earlier pictures after frames closed unread', async () => {
    world = fresh({ lateAfter: 2 })
    const ordered = await run([[0, 40]], { check: 'none' })
    expect(ordered.wrong).toEqual([])
    world = fresh({ lateAfter: 2 })
    const skipped = await run([[5, 5], [9, 9], [20, 20], [33, 33], [60, 61]], { check: 'none' })
    expect(skipped.wrong.length).toBeGreaterThan(2)
  })
})

vi.mock('../../src/device.ts', () => ({
  pipeline: vi.fn(async () => ({})), bind: () => ({}),
  storage: (device: GPUDevice, size: number) => device.createBuffer({ size, usage: 0 }),
  uniform: (device: GPUDevice) => device.createBuffer({ size: 32, usage: 0 }),
}))

const onCard = () => {
  const live = new Set<unknown>()
  let submits = 0, dispatches = 0, latest = 0
  const device = {
    createBuffer: ({ size } = { size: 0 }) => {
      const b = { size, destroy: () => live.delete(b) }
      live.add(b)
      return b
    },
    createTexture: () => device.createBuffer(),
    createCommandEncoder: () => ({
      beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() { dispatches++ }, end() {} }),
      finish: () => ({}),
    }),
    queue: {
      writeBuffer: (_b: unknown, _offset: number, data: Uint8Array) => { latest = data[0]! },
      writeTexture: () => {},
      submit: () => { submits++ }, onSubmittedWorkDone: async () => {},
    },
  }
  return { gpu: { device } as unknown as Gpu, live, submits: () => submits, dispatches: () => dispatches, latest: () => latest }
}

describe('one decoder and upload buffer across analysis passes', () => {
  it('times ordinary padding again after a verified bulk upload falls back during a retry', async () => {
    const bulk = 4 * 1024 * 1024
    let verified: ArrayBufferLike | undefined
    world = fresh({ planes: { copied: (data) => {
      if (data.buffer.byteLength !== bulk) return
      verified = data.buffer
      if (data[0] === content(8)) throw new Error('Private copy refused')
    } } })
    const card = onCard()
    const uploads: string[] = []
    let now = 0
    const time = vi.spyOn(performance, 'now').mockImplementation(() => now)
    card.gpu.device.queue.writeBuffer = (_target, _at, source) => {
      const buffer = ArrayBuffer.isView(source) ? source.buffer : source
      const borrowed = buffer === verified
      uploads.push(borrowed ? 'verified' : source.byteLength === bulk ? 'padded' : 'direct')
      now += borrowed ? 0.125 : 1
    }
    const kept: Uint8Array[] = []
    const src = await frameSource(card.gpu, feed, {
      native: true, ordered: true, simd: true,
      into: (_, bytes, _row, _kind, slot) => {
        expect(bytes.buffer.byteLength).toBe(I420_BYTES)
        kept.push(bytes)
        slot!.data = new Uint8Array(I420_BYTES)
      },
      onCut: () => {},
    })
    try {
      for (const first of [0, 6, 12]) {
        const got = await src.range(first, Math.min(first + 5, 13))
        for (const frame of got.luma) frame.destroy()
        expect(got.verdict).toBe('frames')
        if (first === 6) expect(got.rejected).toContain(8)
      }
      expect(kept.map(v => v.at(-1))).toEqual(Array.from({ length: 14 }, (_, i) => content(i)))
      expect(uploads).toEqual([...Array(3).fill('direct'), ...Array(5).fill('verified'),
        ...Array(4).fill('padded'), 'direct', 'direct'])
    } finally { time.mockRestore(); src.close() }
    expect(card.live.size).toBe(0)
  })

  it('never advances a sequential consumer past a picture that fails every retry', async () => {
    world = fresh({ late: new Set([2]) })
    const reader = frameReader(feed, { ordered: true, tries: 2 })
    const seen: number[] = []
    try {
      const got = await reader.range(0, 5, async (n) => { seen.push(n) })
      expect(got).toMatchObject({ verdict: 'refused', passes: 2, failed: [2, 3, 4, 5] })
      expect(seen).toEqual([0, 1])
    } finally { reader.close() }
    expect([world.closed, world.open]).toEqual([world.made, 0])
  })

  it.for(['mismatch', 'copy'] as const)('keeps a live cut scan consecutive across a transient %s failure', async (reason) => {
    const once = new Set([2])
    world = fresh(reason === 'mismatch' ? { planes: { changeOnce: once } } : { planes: {}, throwOnce: once })
    const card = onCard()
    const stored: number[] = [], scanned: number[] = []
    const src = await frameSource(card.gpu, feed, {
      native: true, ordered: true,
      into: (n, bytes, _row, _kind, slot) => {
        expect(bytes.at(-1)).toBe(content(n))
        stored.push(n)
        slot!.data = new Uint8Array(bytes.length)
      },
      onCard: (n) => { scanned.push(n) },
    })
    try {
      const range = await src.range(0, 5)
      for (const frame of range.luma) frame.destroy()
      expect(scanned).toEqual([0, 1, 2, 3, 4, 5])
      expect(stored).toEqual(scanned)
      expect(range.verdict).toBe('frames')
      expect(range.passes).toBe(2)
      expect(range.rejected).toContain(2)
      expect(card.submits()).toBe(6)
      const next = await src.range(6, 7)
      for (const frame of next.luma) frame.destroy()
      expect(next.passes).toBe(1)
      expect(scanned).toEqual([0, 1, 2, 3, 4, 5, 6, 7])
    } finally { src.close() }
    expect([world.made, world.closed, world.open, card.live.size]).toEqual([2, 2, 0, 0])
  })

  it.for([false, true])('converts both native outputs together unless luma is to have a pass of its own (separate=%s)', async (separate) => {
    world = fresh({ planes: {} })
    const card = onCard()
    const seen: GPUBuffer[] = []
    const src = await frameSource(card.gpu, feed, { native: true, separate, onCard: (_, rgb) => { seen.push(rgb) } })
    try {
      const scan = await src.range(0, 2)
      for (const frame of scan.luma) frame.destroy()
      const count = separate ? 6 : 3
      expect([new Set(scan.luma).size, card.submits(), card.dispatches()]).toEqual([3, count, count])
      const paint = await src.range(3, 3, 'card')
      expect([paint.luma, card.submits(), card.dispatches()]).toEqual([[], count + 1, count + 1])
      expect([seen.length, new Set(seen).size]).toEqual([4, 1])
    } finally { src.close() }
    expect(card.live.size).toBe(0)
  })

  it('writes only full precision luma for linking and still provides RGBA on the next read', async () => {
    world = fresh({ planes: {} })
    const card = onCard()
    const seen: number[] = []
    const src = await frameSource(card.gpu, feed, { native: true, onCard: (n) => { seen.push(n) } })
    try {
      const got = await src.range(2, 4, 'float32')
      expect(got.verdict).toBe('frames')
      expect(seen).toEqual([])
      expect(got.rgba.size).toBe(0)
      expect(got.luma.map((b) => b.size)).toEqual(Array(3).fill(1920 * 1080 * 4))
      expect([card.submits(), card.dispatches()]).toEqual([3, 3])
      for (const frame of got.luma) frame.destroy()
      const later = await src.range(5, 5, 'card')
      expect(later.luma).toEqual([])
      expect(seen).toEqual([5])
      expect(card.submits()).toBe(4)
    } finally { src.close() }
    expect(card.live.size).toBe(0)
  })

  it('overwrites returned full precision targets only on linking reads', async () => {
    world = fresh({ planes: {} })
    const card = onCard()
    const spare: GPUBuffer[] = []
    const src = await frameSource(card.gpu, feed, { native: true, spareLuma32: spare })
    try {
      const first = await src.range(0, 1, 'float32')
      spare.push(...first.luma)
      const scan = await src.range(2, 2)
      expect(spare).toHaveLength(2)
      scan.luma[0]!.destroy()
      const next = await src.range(3, 5, 'float32')
      expect(spare).toEqual([])
      expect(new Set([...first.luma, ...next.luma]).size).toBe(3)
      expect(card.dispatches()).toBe(6)
      for (const frame of next.luma) frame.destroy()
    } finally { src.close() }
    expect(card.live.size).toBe(0)
  })

  it('refuses an unverified linking range without handing on any luma', async () => {
    world = fresh({ planes: { changeV: true } })
    const card = onCard()
    const src = await frameSource(card.gpu, feed, { native: true })
    try {
      expect(await src.range(2, 2, 'float32')).toMatchObject({ verdict: 'refused', luma: [] })
      expect(card.submits()).toBe(0)
    } finally { src.close() }
    expect(card.live.size).toBe(0)
  })

  it('releases every full precision target when its second submission fails', async () => {
    world = fresh({ planes: {} })
    const card = onCard()
    const src = await frameSource(card.gpu, feed, { native: true })
    const submit = card.gpu.device.queue.submit.bind(card.gpu.device.queue)
    card.gpu.device.queue.submit = (commands) => {
      if (card.submits() === 1) throw new Error('link upload failed')
      submit(commands)
    }
    try { await expect(src.range(0, 2, 'float32')).rejects.toThrow('link upload failed') } finally { src.close() }
    expect(card.live.size).toBe(0)
  })

  it('requires verified native planes for direct full precision conversion', async () => {
    const card = onCard()
    const src = await frameSource(card.gpu, feed)
    try { await expect(src.range(0, 1, 'float32')).rejects.toThrow(/native/) } finally { src.close() }
    expect(card.live.size).toBe(0)
  })

  it('drops the half frame when the native conversion cannot be submitted', async () => {
    world = fresh({ planes: {} })
    const card = onCard()
    const src = await frameSource(card.gpu, feed, { native: true })
    card.gpu.device.queue.submit = () => { throw new Error('native upload failed') }
    try { await expect(src.range(0, 1)).rejects.toThrow('native upload failed') } finally { src.close() }
    expect(card.live.size).toBe(0)
  })

  it.for(['submit', 'writeTexture', 'onSubmittedWorkDone'] as const)('drops the whole range on a GPU error in %s', async (where) => {
    world = fresh()
    const card = onCard()
    const src = await frameSource(card.gpu, feed)
    const fail = () => { throw new Error('card error') }
    const queue = card.gpu.device.queue
    if (where === 'onSubmittedWorkDone') queue.onSubmittedWorkDone = async () => fail()
    else queue[where] = fail
    try { await expect(src.range(0, 2, () => true)).rejects.toThrow('card error') } finally { src.close() }
    expect(card.live.size).toBe(0)
  })

  it.for(['float32', 'textures'] as const)('closes a %s read even when the GPU never signals completion', async (kind) => {
    world = kind === 'float32' ? fresh({ planes: {} }) : fresh()
    const card = onCard()
    const entered = Promise.withResolvers<void>()
    card.gpu.device.queue.onSubmittedWorkDone = () => { entered.resolve(); return new Promise(() => {}) }
    const src = await frameSource(card.gpu, feed, { native: kind === 'float32' })
    const reading = src.range(0, 2, kind === 'float32' ? 'float32' : () => true).then(() => 'completed', (e: Error) => e.name)
    await entered.promise
    src.close()
    await settleAll()
    expect(await Promise.race([reading, Promise.resolve('pending')])).toBe('AbortError')
    expect(card.live.size).toBe(0)
  })

  it.for(['input', 'decoder', 'warm', 'gate', 'check', 'copy', 'observer', 'flush'])('closes a range blocked on %s without another decoder or a late upload', async (where) => {
    const entered = Promise.withResolvers<void>()
    const resumed = Promise.withResolvers<void>()
    const block = () => { entered.resolve(); return resumed.promise }
    let gates = 0, copies = 0
    world = fresh({
      lateOutput: true,
      paused: where === 'decoder' ? entered.resolve : undefined,
      copy: where === 'warm' ? block : where === 'copy' ? async () => { if (++copies === 2) await block() } : undefined,
      flush: where === 'flush' ? block : undefined,
    })
    const file = where === 'input' ? { ...feed, data: async () => { await block(); return new Uint8Array(1) } } : feed
    const card = onCard()
    const seen: number[] = []
    const src = await frameSource(card.gpu, file, {
      gate: () => where === 'gate' || (where === 'check' && ++gates === 2) ? block() : undefined,
      observe: where === 'observer' ? block : undefined,
      onCard: (n) => { seen.push(n) },
    })
    const first = where === 'flush' ? FRAMES - 1 : 0
    const reading = src.range(first, first, 'card').then(() => 'completed', (e: Error) => e.name)
    try {
      await entered.promise
      src.close()
      await settleAll()
      expect(await Promise.race([reading, Promise.resolve('pending')])).toBe('AbortError')
      await expect(src.range(0, 1, 'card')).rejects.toMatchObject({ name: 'AbortError' })
      expect([world.made, world.closed, world.open, card.live.size]).toEqual([1, 1, 0, 0])
    } finally {
      resumed.resolve()
      await settleAll()
      src.close()
    }
    expect([seen, card.latest(), world.made]).toEqual([[], 0, 1])
  })

  it('reads verified RGBA between luma ranges without making the half frames for it', async () => {
    world = fresh({ lateOnFirst: true })
    const card = onCard()
    const seen: number[] = [], inputs = new Set<GPUBuffer>()
    const src = await frameSource(card.gpu, feed, { onCard: (n, input) => {
      expect(card.latest()).toBe(content(n))
      seen.push(n)
      inputs.add(input)
    } })
    try {
      const first = await src.range(0, 1, 'card')
      expect(first.rejected.length).toBeGreaterThan(0)
      expect([first.verdict, first.luma, first.rgba.size, card.submits()]).toEqual(['frames', [], 0, 0])
      const second = await src.range(2, 4)
      expect(second.luma.length).toBe(3)
      for (const l of second.luma) l.destroy()
      const before = card.live.size
      const last = await src.range(5, 12, 'card')
      expect([last.luma, card.submits(), card.live.size]).toEqual([[], 3, before])
      expect(seen).toEqual(Array.from({ length: 13 }, (_, i) => i))
      expect(inputs.size).toBe(1)
    } finally { src.close() }
    expect(card.live.size).toBe(0)
  })

  it('releases the current frame too if its consumer throws', async () => {
    world = fresh()
    const card = onCard()
    const src = await frameSource(card.gpu, feed, { onCard: (n) => { if (n === 2) throw new Error('consumer failed') } })
    try { await expect(src.range(0, 3)).rejects.toThrow('consumer failed') } finally { src.close() }
    expect(card.live.size).toBe(0)
  })

  it('requires a consumer and keeps the player on its bytes-only path', async () => {
    world = fresh()
    const card = onCard()
    const seen: number[] = []
    vi.mocked(pipeline).mockClear()
    const src = await frameSource(card.gpu, feed, { luma: false, into: (n) => { seen.push(n) } })
    try {
      await expect(src.range(0, 2, 'card')).rejects.toThrow('onCard')
      const got = await src.range(0, 2)
      expect([seen, got.luma, card.latest(), card.submits()]).toEqual([[0, 1, 2], [], 0, 0])
      expect(card.live.size).toBe(0)
      expect(pipeline).not.toHaveBeenCalled()
    } finally { src.close() }
    expect(card.live.size).toBe(0)
  })

  it('rejects two destinations for the same display picture before opening the decoder', async () => {
    world = fresh()
    const card = onCard()
    await expect(frameSource(card.gpu, feed, {
      native: true, luma: false, display: { width: 1920, height: 1080, put: vi.fn() }, onCard: vi.fn(),
    })).rejects.toThrow('one destination')
    expect(world.made).toBe(0)
    expect(card.live.size).toBe(0)
  })

  it('needs just one upload buffer for a card consumer without luma', async () => {
    world = fresh()
    const card = onCard()
    const inputs = new Set<GPUBuffer>()
    vi.mocked(pipeline).mockClear()
    const src = await frameSource(card.gpu, feed, { luma: false, onCard: (_, input) => { inputs.add(input) } })
    try {
      const got = await src.range(0, 2, 'card')
      expect(got.luma).toEqual([])
      expect(inputs.size).toBe(1)
      expect(card.live).toEqual(inputs)
      expect(pipeline).not.toHaveBeenCalled()
    } finally { src.close() }
    expect(card.live.size).toBe(0)
  })
})

it('reads a picture shown before its key frame, but decoded after it, from the group before', () => {
  const units = [0, 1, 2, 5, 3, 4, 6].map((n) => ({ n, key: n === 0 || n === 5 }))
  const { keyBefore } = keyIndex({ config: { codec: 'avc1.640028' }, units, data: async () => new Uint8Array() })
  expect([0, 1, 2, 3, 4, 5, 6].map(keyBefore)).toEqual([0, 0, 0, 0, 0, 3, 3])
})

describe('the reader hands on no frame that failed the check', () => {
  it('in order: every frame, each its own picture, none rejected', async () => {
    world = fresh({ lateAfter: 2 })
    const r = await run([[0, 30], [31, 70], [71, 89]])
    expect(r.wrong).toEqual([])
    expect(r.taken.size).toBe(90)
    expect(r.reads.flatMap((x) => x.rejected)).toEqual([])
  })

  it('single frames after frames closed unread: the earlier pictures are rejected and decoded again, none handed on', async () => {
    world = fresh({ lateAfter: 2 })
    const ranges: [number, number][] = [[5, 5], [9, 9], [20, 20], [33, 33], [60, 61], [70, 70], [88, 89]]
    const r = await run(ranges)
    expect(r.wrong).toEqual([])
    expect(r.reads.every((x) => x.verdict === 'frames')).toBe(true)
    expect(r.reads.flatMap((x) => x.rejected).length).toBeGreaterThan(2)
  })

  it('ranges in order carry one decoder on: the frame after a range stays for the next', async () => {
    world = fresh({ lateAfter: 1 })
    const r = await run([[0, 9], [10, 19], [20, 33], [34, 50], [51, 60]])
    expect(r.wrong).toEqual([])
    expect(r.reads.flatMap((x) => x.rejected)).toEqual([])
    expect(world.made).toBe(1)
  })

  it('a new decoder whose first frame is garbage to its first read: a range that starts on a key frame is still had', async () => {
    world = fresh({ firstGarbage: true })
    const r = await run([[20, 25], [70, 70], [40, 42]])
    expect(r.wrong).toEqual([])
    expect(r.reads.every((x) => x.verdict === 'frames')).toBe(true)
    expect(r.reads.flatMap((x) => x.rejected)).toEqual([])
  })

  it('a new decoder whose first frame is garbage to every read: the stream\'s first frames are still had right', async () => {
    world = fresh({ firstStuck: true })
    const r = await run([[0, 5], [30, 32], [0, 0]])
    expect(r.wrong).toEqual([])
    expect(r.reads.every((x) => x.verdict === 'frames')).toBe(true)
  })

  it('seeks back and forth: each a new decoder, the one it replaces closed', async () => {
    world = fresh({ lateAfter: 3 })
    const r = await run([[50, 52], [10, 12], [80, 80], [3, 3], [40, 47]])
    expect(r.wrong).toEqual([])
    expect(world.made).toBeGreaterThanOrEqual(5)
  })

  it('a frame late at every try, in a range: the range is refused, the frames before it handed to no one', async () => {
    world = fresh({ late: new Set([27]) })
    const reader = frameReader(feed)
    const read = await reader.range(24, 30, async () => undefined)
    reader.close()
    expect(read.verdict).toBe('refused')
    expect(read.failed).toEqual([27])
    expect(read.rejected).toEqual([27, 27, 27])
    expect(read.passes).toBe(3)
  })

  it('a decoder that fails mid-range: the frames not given are decoded again on a new decoder', async () => {
    world = fresh({ failAfter: 10 })
    const r = await run([[0, 30]])
    expect(r.wrong).toEqual([])
    expect(r.reads[0]!.verdict).toBe('frames')
    expect(r.reads[0]!.rejected.length).toBeGreaterThan(0)
    expect(world.made).toBe(2)
  })

  it('a frame held when its decoder fails is rejected unread, not handed on with its first read alone', async () => {
    world = fresh({ failAfter: 10, lateOnFirst: true })
    const r = await run([[0, 30]])
    expect(r.wrong).toEqual([])
    expect(r.reads[0]!.verdict).toBe('frames')
    expect(world.made).toBe(2)
  })

  it('a read that throws is a rejection: the frame is decoded again, never lost from a range given whole', async () => {
    world = fresh({ throwOnce: new Set([12, 13, 25]) })
    const r = await run([[10, 20], [25, 25]])
    expect(r.wrong).toEqual([])
    expect(r.reads.map((x) => x.verdict)).toEqual(['frames', 'frames'])
    expect(r.reads.flatMap((x) => x.rejected)).toEqual([12, 13, 25])
    expect(r.taken.size).toBe(12)
  })

  it('the end of the stream: the frames only a flush gives are never handed on, nor decoded again', async () => {
    world = fresh({ lateAfter: 2, flushStale: true })
    const r = await run([[90, 99], [94, 96]])
    expect(r.wrong).toEqual([])
    expect(r.reads[0]!.verdict).toBe('refused')
    expect(r.reads[0]!.flushed).toEqual([97, 98, 99])
    // refused at once: the frames only a flush gives are not decoded again, nor any other frame of the range
    expect(r.reads[0]!.failed).toEqual(expect.arrayContaining([97, 98, 99]))
    expect(r.reads[0]!.rejected.filter((n) => n >= 97)).toEqual([97, 98, 99])
    expect(r.reads[0]!.passes).toBe(1)
    // the frames before them come by the decoder's own output, and are proven
    expect(r.reads[1]!.verdict).toBe('frames')
    expect(r.taken.size).toBe(3)
  })
})

describe('what the check cannot see', () => {
  it('the frames a flush gives as the group before, to every read, are handed on when they are only checked', async () => {
    world = fresh({ flushStale: true })
    const r = await run([[94, 99]], { flushed: 'check' })
    expect(r.wrong).toEqual([97, 98, 99])
  })

  it('a frame that is the earlier picture to every read is handed on: the check rests on the pixels arriving late', async () => {
    world = fresh({ stuck: new Set([40]) })
    const r = await run([[38, 42]])
    expect(r.wrong).toEqual([40])
  })
})

describe('a gate before each read (the analysis holding for playback)', () => {
  it.for(['throw', 'reject'])('does not retry the last picture when the second read is cancelled (%s)', async (how) => {
    world = fresh()
    const stop = new Error('Analysis expired')
    const take = vi.fn(async () => {})
    let gates = 0
    const reader = frameReader(feed, { gate: () => {
      if (++gates === 2) {
        if (how === 'throw') throw stop
        return Promise.reject(stop)
      }
    } })
    try {
      await expect(reader.range(17, 17, take)).rejects.toBe(stop)
      expect(take).not.toHaveBeenCalled()
      expect(world.made).toBe(1)
      expect(gates).toBe(2)
    } finally { reader.close() }
  })

  it('awaited before every whole read, both of the check\'s; no read while it holds; every frame right, in order', async () => {
    world = fresh({ lateAfter: 2 })
    let gates = 0
    const gate = () => {
      gates++
      world.held = true
      return new Promise<void>((r) => setTimeout(() => { world.held = false; r() }, 1))
    }
    const r = await run([[0, 20], [21, 33]], { gate })
    expect(r.wrong).toEqual([])
    expect(r.taken.size).toBe(34)
    expect(world.readsHeld ?? 0).toBe(0)
    // two reads of each frame handed on, each behind the gate (and the warm picture's, not)
    expect(gates).toBe(2 * 34)
    // open, it changes nothing
    world = fresh({ lateAfter: 2 })
    const open = await run([[0, 20], [21, 33]], { gate: () => undefined })
    expect(open.taken).toEqual(r.taken)
  })
})

describe('a persistent reader over a growing window', () => {
  const track: VideoTrack = {
    id: 1, timescale: 90_000, config: { codec: 'avc1.640028' },
    defaults: { flags: 0, size: 0, duration: 0 }, lengthSize: 4,
  }
  const sample = (i: number, key = false) => ({ time: i / 24, key, data: Uint8Array.of(i & 255) })

  const group = (first: number, count: number) => {
    const list = Array.from({ length: count }, (_, i) => sample(first + i, i === 0))
    if (count >= 4) [list[1], list[2], list[3]] = [list[3]!, list[1]!, list[2]!]
    return list
  }

  it('never replaces a probe decoder closed during the key callback', async () => {
    world = fresh({ live: true, planes: { width: 6, height: 4 } })
    const s = windowOf({ ...track, config: { ...track.config, codedWidth: 6, codedHeight: 4, hardwareAcceleration: 'prefer-software' } }, 0)
    append(s, [...group(0, 24), ...group(24, 8)])
    let reader: FrameReader | undefined
    vi.stubGlobal('VideoDecoder', Object.assign(FakeDecoder, { isConfigSupported: async () => ({ supported: true }) }))
    try {
      await nativeFeed(feedOf(s, 0, 23, 'prefix')!.feed, 0, undefined, { prefix: true, keep: r => { reader = r } })
      const read = reader!.range(0, 1, async () => {})
      queueMicrotask(() => reader!.close())
      await expect(read).rejects.toMatchObject({ name: 'AbortError' })
      expect(world.made).toBe(1)
    } finally {
      reader?.close()
      vi.unstubAllGlobals()
    }
  })

  it('preserves an ordinary reader’s single attempt after a decoder error between ranges', async () => {
    world = fresh({ planes: { width: 6, height: 4 } })
    let stop: () => void
    vi.stubGlobal('VideoDecoder', function (init: Init) {
      const d = FakeDecoder.call(undefined, init)
      stop = () => { d.close(); init.error(new Error('lost between ranges')) }
      return d
    })
    const reader = frameReader({ ...feed, config: { ...track.config, codedWidth: 6, codedHeight: 4 } }, { tries: 1 }, 'i420')
    try {
      expect((await reader.range(0, 2, async () => {})).verdict).toBe('frames')
      stop!()
      const read = await reader.range(3, 4, async () => {})
      expect(read).toMatchObject({ verdict: 'refused', failed: [3, 4], passes: 1 })
      expect(world.made).toBe(1)
    } finally {
      reader.close()
      vi.unstubAllGlobals()
    }
  })

  it('reserves the second lead beyond the highest requested decode slot, including a carried reader', async () => {
    world = fresh({ live: true, planes: { width: 6, height: 4 } })
    const units = Array.from({ length: 114 }, (_, n) => ({ n, key: !n }))
    const tail = { config: { ...track.config, codedWidth: 6, codedHeight: 4 }, data: feed.data }
    const first = frameReader({ ...tail, units }, {}, 'i420')
    try {
      expect(first.covered(0, 18)).toBe(true)
      expect(first.covered(0, 19)).toBe(false)
      expect(first.covered(15, 15)).toBe(true)
      expect(first.covered(-1, 8)).toBe(false)
      expect(first.covered(3, 2)).toBe(false)
      expect(first.covered(8, units.length)).toBe(false)
      // Leave the reader too far into the packet window to promise the second lead.
      const read = await first.range(0, 70, async () => {})
      expect(read.verdict).toBe('frames')
      expect(first.covered(0, 5)).toBe(false)
    } finally { first.close() }
    const reordered = units.slice()
    ;[reordered[17], reordered[19]] = [units[19]!, units[17]!]
    const other = frameReader({ ...tail, units: reordered }, {}, 'i420')
    try {
      expect(other.covered(12, 16)).toBe(true)
      expect(other.covered(12, 18)).toBe(false)
    } finally { other.close() }
  })

  it.for([false, true])('reindexes the short native reader before delivering reordered pictures, late decoder failure %s', async failed => {
    world = fresh({ live: true, planes: { width: 6, height: 4 } })
    const s = windowOf({ ...track, config: { ...track.config, codedWidth: 6, codedHeight: 4, hardwareAcceleration: 'prefer-software' } }, 0)
    append(s, [...group(0, 4), ...group(4, 28)])
    const packets: number[] = []
    const record = (feed: Feed) => ({ ...feed, data: (i: number) => { packets.push(i); return feed.data(i) } })
    const short = record(feedOf(s, 0, 3, 'prefix')!.feed)
    let reader: FrameReader | undefined
    let stop: () => void
    vi.stubGlobal('VideoDecoder', Object.assign(function (init: Init) {
      const d = FakeDecoder.call(undefined, init)
      stop = () => { d.close(); init.error(new Error('lost before handoff')) }
      return d
    }, { isConfigSupported: async () => ({ supported: true }) }))
    try {
      expect(await nativeFeed(short, 0, undefined, { prefix: true, keep: r => { reader = r } })).toBeDefined()
      expect(packets.length).toBeGreaterThan(5)
      if (failed) stop!()
      append(s, [...group(32, 24), ...group(56, 8)])
      const full = record(feedOf(s, 0, 3, true)!.feed)
      expect(short.units[5]!.n).toBe(5)
      expect(full.units[5]!.n).toBe(7)
      reader!.slide!(full, 0)
      const seen: number[] = []
      const read = await reader!.range(0, 15, async (n, bytes) => {
        expect(n).toBe(seen.length)
        seen.push(bytes[0]!)
      })
      expect(read.verdict).toBe('frames')
      expect(read.passes).toBe(1)
      expect(read.rejected).toEqual([])
      expect(seen).toEqual(Array.from({ length: 16 }, (_, n) => content(n)))
      if (!failed) expect(packets).toEqual(packets.map((_, i) => i))
      expect(world.made).toBe(failed ? 2 : 1)
    } finally {
      reader?.close()
      vi.unstubAllGlobals()
    }
  })

  it('keeps checked pictures across B frames in borrowed lookahead, short groups and the final key', async () => {
    world = fresh({ planes: {}, live: true, flushStale: true })
    const s = windowOf(track, 0)
    append(s, [...group(0, 12), ...group(12, 48)])
    const reader = frameReader(feedOf(s, 0, 11, true)!.feed, {}, 'i420')
    const seen: number[] = []
    let base = 0
    const take = async (n: number, bytes: Uint8Array) => {
      expect(n + base).toBe(seen.length)
      seen.push(bytes[0]!)
    }
    expect((await reader.range(0, 11, take)).verdict).toBe('frames')
    expect(world.made).toBe(1)
    append(s, [...group(60, 2), ...group(62, 3), ...group(65, 7)], true)
    for (const g of s.groups.slice(1)) {
      const more = feedOf(s, g.first, g.last, true)!
      reader.slide(more.feed, more.base - base)
      base = more.base
      expect((await reader.range(0, g.last - base, take)).verdict).toBe('frames')
    }
    reader.close()
    expect(world.made).toBe(1)
    expect(seen).toEqual(Array.from({ length: 72 }, (_, i) => content(i)))
    expect(world.frames).toBeLessThan(72 + 1 + 16)
  })

  it('rejects changed lookahead instead of associating a queued picture with another timestamp', async () => {
    world = fresh({ planes: {}, live: true })
    const s = windowOf(track, 0)
    append(s, [...group(0, 12), ...group(12, 48)])
    const reader = frameReader(feedOf(s, 0, 11, true)!.feed, {}, 'i420')
    try {
      expect((await reader.range(0, 11, async () => {})).verdict).toBe('frames')
      append(s, [], true)
      const { feed } = feedOf(s, 12, 59, true)!
      feed.stamps![0]!++
      expect(() => reader.slide(feed, 12)).toThrow(/lookahead/)
    } finally {
      reader.close()
    }
  })
})
