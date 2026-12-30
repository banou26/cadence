import type { Feed, FrameReader } from '../../src/source/decode.ts'

import { expect, it, vi } from 'vite-plus/test'
import { planeWindow } from '../../src/stream/planes.ts'

const feed: Feed = {
  config: { codec: 'avc1.640028' },
  units: Array.from({ length: 8 }, (_, n) => ({ n, key: n === 0 })),
  data: async () => { throw new Error('unexpected packet read') },
}

it('moves a complete second look into display ownership once, keeping the scan reserve', async () => {
  const cache = planeWindow(4, 4 * 8)
  const retry = cache.revisit(10, 15)!
  const sent: Uint8Array[] = []
  for (let n = 10; n <= 15; n++) {
    expect(retry.take()).toBeUndefined()
    const data = new Uint8Array(4).fill(n)
    sent.push(data)
    retry.put(n, data, { data })
  }
  const pending = retry.source(feed, 10)
  const display = retry.take()!
  expect(display).toBeDefined()
  expect(display.whole).toBe(true)
  expect(retry.take()).toBeUndefined()
  retry.release()
  expect(pending.holds?.(0, sent[0]!)).toBe(false)
  const reserve = cache.revisit(16, 16)!
  reserve.put(16, new Uint8Array(4))
  expect(reserve.take()).toBeUndefined()
  reserve.release()
  for (let n = 16; n < 26; n++) cache.put(n, new Uint8Array(4).fill(n))
  expect(cache.lend({ loan: 0 })).toHaveLength(0)
  const shown = display.pictures(8)({ ...feed, depth: 10 }, {})
  await shown.range(3, 7, async (n, bytes, _row, kind) => {
    expect(kind).toMatchObject({ native: true, format: 'I420', depth: 10 })
    expect(bytes).toBe(sent[n - 2])
    expect(bytes[0]).toBe(n + 8)
  })
  shown.close()
  display.release()
  expect(cache.lend({ loan: 0 })).toHaveLength(6)
})

it('borrows only free slots for a second look, exchanges exclusive buffers and copies writable decoder memory', async () => {
  const cache = planeWindow(4, 4 * 6)
  for (const n of [6, 7, 8, 9]) cache.put(n, new Uint8Array(4).fill(n))
  const display = cache.take(6, 7)!
  expect(cache.revisit(3, 5)).toBeUndefined()
  const retry = cache.revisit(4, 5)!
  const a = new Uint8Array(4).fill(4), owner = { data: a }
  retry.put(4, a, owner)
  expect(owner.data).not.toBe(a)
  owner.data.fill(99)
  expect(() => retry.source(feed, 2)).toThrow(/Incomplete/)
  expect(() => retry.put(4, a)).toThrow(/Unexpected/)
  const b = new Uint8Array(4).fill(5)
  retry.put(5, b)
  b.fill(99)
  expect(cache.lend({ loan: 0 })).toHaveLength(0)
  expect(cache.take(4, 5)).toBeUndefined()
  const retried = retry.source(feed, 2)
  const reader = retried.planes!(retried, {})
  const seen: number[] = []
  await reader.range(2, 3, async (n, bytes) => {
    if (n === 2) expect(bytes).toBe(a)
    expect(retried.holds?.(n, bytes)).toBe(true)
    seen.push(bytes[0]!)
  })
  expect(seen).toEqual([4, 5])
  reader.close()
  retry.release()
  retry.release()
  expect(retried.holds?.(2, a)).toBe(false)
  expect(cache.source(feed, 8, 8, 9)).not.toBe(feed)
  expect(cache.lend({ loan: 0 })).toHaveLength(2)
  display.release()
  expect(cache.lend({ loan: 0 })).toHaveLength(2)
})

it('can claim a paused pan during a second look that ends before scanning resumes', () => {
  const cache = planeWindow(4, 4 * 8)
  for (let n = 0; n < 5; n++) cache.put(n, new Uint8Array(4).fill(n))
  const claim = cache.offer(0, 4)!
  cache.advance(5)
  const retry = cache.revisit(10, 12)!
  for (let n = 10; n <= 12; n++) retry.put(n, new Uint8Array(4).fill(n))
  const display = claim()
  expect(display).toBeDefined()
  expect(cache.lend({ loan: 0 })).toHaveLength(0)
  retry.release()
  expect(cache.lend({ loan: 0 })).toHaveLength(3)
  display!.release()
})

it('exchanges exclusive buffers within the limit and never gives back a picture held by the renderer', async () => {
  const window = planeWindow(4, 12)
  const producer = { data: new Uint8Array(4) }
  const write = (n: number) => {
    const bytes = producer.data.fill(n)
    window.put(n, bytes, producer)
    expect(producer.data).not.toBe(bytes)
    expect(producer.data.byteLength).toBe(4)
    return bytes
  }
  const first = write(1)
  const second = write(2)
  const display = window.take(1, 1)!
  write(3)
  const fourth = write(4)
  expect(producer.data).toBe(second)
  producer.data.fill(55)
  const scan = window.source(feed, 0, 3, 4)
  const reader = scan.planes!(scan, {})
  await reader.range(4, 4, async (_, bytes, _row, _kind, owner) => {
    expect(owner).toBeUndefined()
    expect(bytes).toBe(fourth)
    expect(bytes[0]).toBe(4)
  })
  reader.close()
  const rendering = display.pictures(0)(feed, {})
  await rendering.range(1, 1, async (_, bytes) => {
    expect(bytes).toBe(first)
    expect(bytes[0]).toBe(1)
  })
  rendering.close()
  display.release()
  write(5)
  expect(producer.data).toBe(first)
})

it('never exchanges a borrowed subarray or an unrelated writable slot', () => {
  const frames = planeWindow(4, 8)
  const bytes = new Uint8Array(8).subarray(4)
  expect(() => frames.put(0, bytes, { data: bytes })).toThrow(/exclusive/)
  expect(() => frames.put(0, bytes, { data: new Uint8Array(4) })).toThrow(/exclusive/)
  expect(frames.source(feed, 0, 0, 0)).toBe(feed)
})

it('keeps a private bounded copy of the scan for the other reads of that shot', async () => {
  const frames = planeWindow(4, 12)
  const data = new Uint8Array(4)
  for (const n of [10, 11, 12, 13]) frames.put(n, data.fill(n))
  data.fill(0)
  expect(frames.source(feed, 8, 10, 12)).toBe(feed)
  expect(frames.source(feed, 8, 12, 14)).toBe(feed)
  const source = frames.source(feed, 8, 11, 13)
  const gate = vi.fn(async () => {})
  const reader = source.planes!(source, { gate })
  const received: number[][] = []
  const take = async (n: number, b: Uint8Array) => { received.push([n, ...b]) }
  expect((await reader.range(3, 5, take)).verdict).toBe('frames')
  await reader.range(3, 3, take)
  expect(received).toEqual([3, 4, 5, 3].map((n) => [n, ...Array(4).fill(n + 8)]))
  expect(gate).toHaveBeenCalledTimes(4)
  frames.put(14, data)
  await expect(reader.range(3, 3, take)).rejects.toThrow(/expired/)
  reader.close()
  await expect(reader.range(4, 4, take)).rejects.toMatchObject({ name: 'AbortError' })
})

it('refuses a hole, a wrong-sized plane or a read that escapes the measured shot', async () => {
  const frames = planeWindow(8, 24)
  expect(() => frames.put(0, new Uint8Array(4))).toThrow()
  for (const n of [0, 2]) frames.put(n, new Uint8Array(8))
  expect(frames.source(feed, 0, 0, 2)).toBe(feed)
  const source = frames.source(feed, 0, 2, 2)
  const reader = source.planes!(source, {})
  await expect(reader.range(0, 0, async () => {})).rejects.toThrow()
  reader.close()
  const blocked = source.planes!(source, { gate: () => new Promise<void>(() => {}) })
  const wait = blocked.range(2, 2, async () => {})
  blocked.close()
  await expect(wait).rejects.toMatchObject({ name: 'AbortError' })
})

it('hands off whole verified pictures for display without sharing writable scan slots', async () => {
  const frames = planeWindow(4, 12)
  const data = new Uint8Array(4)
  for (const n of [14, 15, 16]) frames.put(n, data.fill(n))
  expect(frames.take(13, 15)).toBeUndefined()
  const display = frames.take(14, 15)!
  expect(frames.take(14, 15)).toBeUndefined()
  expect(frames.source(feed, 12, 16, 16)).not.toBe(feed)
  for (let n = 17; n < 32; n++) frames.put(n, data.fill(n))
  const read = display.pictures(12)(feed, {})
  const seen: number[] = []
  const take = async (_n: number, bytes: Uint8Array) => { seen.push(bytes[0]!) }
  await read.range(2, 3, take)
  expect(seen).toEqual([14, 15])
  await expect(read.range(4, 4, take)).rejects.toThrow()
  read.close()
  display.release()
})

it('returns storage to the scan as soon as the renderer has consumed each frame', async () => {
  const cache = planeWindow(4, 4 * 8)
  const put = (n: number) => cache.put(n, new Uint8Array(4).fill(n))
  for (let n = 0; n < 6; n++) put(n)
  const display = cache.take(0, 5)!
  expect(display.whole).toBe(true)
  const read = display.pictures(0)(feed, {})
  const seen: number[] = []
  const take = async (_n: number, bytes: Uint8Array) => { seen.push(bytes[0]!) }
  await read.range(0, 2, take)
  for (let n = 6; n < 11; n++) put(n)
  expect(cache.source(feed, 6, 6, 10)).not.toBe(feed)
  await read.range(3, 5, take)
  expect(seen).toEqual([0, 1, 2, 3, 4, 5])
  await expect(read.range(0, 0, take)).rejects.toThrow(/expired/)
  read.close()
  display.release()
  display.release()
  for (let n = 11; n < 20; n++) put(n)
  expect(cache.source(feed, 12, 12, 19)).not.toBe(feed)
  expect(cache.source(feed, 11, 11, 19)).toBe(feed)
})

it('shares a fixed space between adjacent display shots and the advancing scan', async () => {
  const cache = planeWindow(4, 4 * 8)
  const put = (n: number) => cache.put(n, new Uint8Array(4).fill(n))
  for (let n = 0; n < 8; n++) put(n)
  const a = cache.take(0, 1)!
  const b = cache.take(2, 5)!
  expect(cache.take(6, 6)).toBeUndefined()
  for (let n = 8; n < 28; n++) put(n)
  expect(cache.source(feed, 20, 25, 27)).toBe(feed)
  expect(cache.source(feed, 20, 26, 27)).not.toBe(feed)
  const first = a.pictures(0)(feed, {})
  const second = b.pictures(0)(feed, {})
  const seen: number[] = []
  const see = async (_n: number, bytes: Uint8Array) => { seen.push(bytes[0]!) }
  await first.range(0, 1, see)
  first.close()
  a.release()
  a.release()
  for (let n = 28; n < 38; n++) put(n)
  expect(cache.source(feed, 30, 33, 37)).toBe(feed)
  expect(cache.source(feed, 30, 34, 37)).not.toBe(feed)
  await second.range(2, 5, see)
  second.close()
  b.release()
  expect(seen).toEqual([0, 1, 2, 3, 4, 5])
  await expect(b.pictures(0)(feed, {}).range(2, 5, see)).rejects.toThrow(/expired/)
  for (let n = 38; n < 50; n++) put(n)
  expect(cache.source(feed, 42, 42, 49)).not.toBe(feed)
  expect(cache.source(feed, 41, 41, 49)).toBe(feed)
})

it('can claim one complete unconsumed pan after resuming, never twice', () => {
  const window = planeWindow(4, 4 * 8)
  for (let i = 0; i < 6; i++) window.put(i, new Uint8Array(4).fill(i))
  const claim = window.offer(0, 3)!
  window.advance(4)
  window.put(6, new Uint8Array(4).fill(6))
  const got = claim()
  expect(got).toBeDefined()
  expect(claim()).toBeUndefined()
  expect(window.take(0, 3)).toBeUndefined()
  got!.release()
  expect(window.take(4, 6)).toBeDefined()
})

it('an unclaimed pan never evicts a later picture, even if only its tail remains', () => {
  const cache = planeWindow(4, 8 * 4)
  for (let n = 0; n < 4; n++) cache.put(n, new Uint8Array(4).fill(n))
  const claim = cache.offer(0, 3)!
  cache.advance(4)
  for (let n = 4; n <= 8; n++) cache.put(n, new Uint8Array(4).fill(n))
  expect(claim()).toBeUndefined()
  expect(cache.take(4, 8)).toBeDefined()
})

it('offers only the last complete pan and leaves room for the next scan', () => {
  const cache = planeWindow(4, 8 * 4)
  for (let n = 0; n < 8; n++) cache.put(n, new Uint8Array(4).fill(n))
  expect(cache.offer(0, 6)).toBeUndefined()
  const earlier = cache.offer(0, 3)!
  cache.advance(4)
  const later = cache.offer(4, 7)!
  cache.advance(8)
  expect(earlier()).toBeUndefined()
  expect(later()).toBeDefined()
  expect(cache.take(0, 1)).toBeUndefined()
})

it.for(['clear', 'trim', 'advance'] as const)('cannot claim a stale offer after %s', (end) => {
  const cache = planeWindow(4, 8 * 4)
  for (let n = 0; n < 4; n++) cache.put(n, new Uint8Array(4).fill(n))
  const claim = cache.offer(0, 3)!
  cache.advance(4)
  if (end === 'advance') cache.advance(5)
  else cache[end]()
  for (let n = 0; n < 4; n++) cache.put(n, new Uint8Array(4).fill(n))
  expect(claim()).toBeUndefined()
  expect(cache.take(0, 3)).toBeDefined()
})

/** Writes pictures and counts how many of the buffers that it gets for them were its own before. */
const writer = (cache: ReturnType<typeof planeWindow>) => {
  const producer = { data: new Uint8Array(4) }
  const made = new Set<Uint8Array>([producer.data])
  return (from: number, to: number) => {
    let reused = 0
    for (let n = from; n <= to; n++) {
      cache.put(n, producer.data.fill(n), producer)
      if (made.has(producer.data)) reused++
      made.add(producer.data)
    }
    return reused
  }
}

it.for(['trimSpare', 'trim'] as const)('shortens its spare list to one scan batch (%s) and hands over the offered pan unless the tab hides', async (end) => {
  const cache = planeWindow(4, 4 * 120)
  const write = writer(cache)
  expect(write(0, 59)).toBe(0)
  const claim = cache.offer(40, 59)!
  cache.advance(60)
  cache[end]()
  cache[end]()
  expect(write(60, 79)).toBe(12)
  const pan = claim()
  if (end === 'trim') return expect(pan).toBeUndefined()
  if (!pan) throw new Error('The offered pan is gone.')
  const seen: number[] = []
  const reader = pan.pictures(40)(feed, {})
  await reader.range(0, 19, async (_n, bytes) => { seen.push(bytes[0]!) })
  expect(seen).toEqual(Array.from({ length: 20 }, (_, i) => i + 40))
  reader.close()
  pan.release()
  expect(cache.source(feed, 60, 60, 79)).not.toBe(feed)
})

it.for(['replace', 'take', 'evict'])('revokes a paused pan when its slots change (%s)', (change) => {
  const cache = planeWindow(4, 8 * 4)
  const put = (n: number) => cache.put(n, new Uint8Array(4).fill(n))
  for (let n = 0; n < 4; n++) put(n)
  const claim = cache.offer(0, 3)!
  cache.advance(4)
  if (change === 'take') cache.take(0, 3)!.release()
  if (change === 'evict') for (let n = 4; n < 9; n++) put(n)
  if (change === 'replace') cache.put(1, new Uint8Array(4).fill(99))
  else for (let n = 0; n < 4; n++) put(n)
  expect(claim()).toBeUndefined()
})

it('protects a pending upload and frees a skipped prefix only when the upload completes', async () => {
  const cache = planeWindow(4, 4 * 8)
  const put = (n: number) => cache.put(n, new Uint8Array(4).fill(n))
  for (let i = 0; i < 6; i++) put(i)
  const display = cache.take(0, 5)!
  const read = display.pictures(0)(feed, {})
  const pending = Promise.withResolvers<void>()
  const result = read.range(3, 3, async (_n, bytes) => {
    await pending.promise
    expect(bytes[0]).toBe(3)
  })
  for (let i = 6; i < 18; i++) put(i)
  expect(cache.source(feed, 10, 15, 17)).toBe(feed)
  pending.resolve()
  await result
  for (let i = 18; i < 22; i++) put(i)
  expect(cache.source(feed, 16, 16, 21)).not.toBe(feed)
  await expect(read.range(1, 1, async () => {})).rejects.toThrow(/expired/)
  await read.range(4, 5, async (n, bytes) => { expect(bytes[0]).toBe(n) })
  read.close()
  display.release()
})

it('keeps a 192-frame 10-bit pan and six scan lookahead pictures inside the combined budget', () => {
  const cache = planeWindow(1, 215, 240)
  for (let n = 0; n < 198; n++) cache.put(n, Uint8Array.of(n))
  const pan = cache.take(0, 191)!
  expect(pan).toBeDefined()
  expect(cache.source(feed, 192, 192, 197)).not.toBe(feed)
  for (let n = 198; n < 240; n++) cache.put(n, Uint8Array.of(n))
  expect(cache.source(feed, 216, 216, 239)).toBe(feed)
  expect(cache.source(feed, 217, 217, 239)).not.toBe(feed)
  pan.release()
})

it('keeps the longer working window only for active reads or immediate display', () => {
  const cache = planeWindow(4, 4 * 180, 120, 180)
  const write = writer(cache)
  expect(write(0, 179)).toBe(0)
  expect(cache.source(feed, 0, 0, 179)).not.toBe(feed)
  expect(cache.offer(0, 108)).toBeUndefined()
  expect(cache.offer(0, 107)).toBeDefined()
  cache.advance(180)
  expect(write(180, 359)).toBe(120)
  expect(cache.take(180, 348)).toBeUndefined()
  const pan = cache.take(180, 347)!
  expect(pan).toBeDefined()
  write(360, 371)
  expect(cache.source(feed, 360, 360, 371)).not.toBe(feed)
  expect(cache.source(feed, 359, 359, 371)).toBe(feed)
  pan.release()
})

it('bounds the longer working window by the bytes of the actual picture', () => {
  const cache = planeWindow(8, 8 * 132 - 1, 120, 180)
  for (let n = 0; n < 180; n++) cache.put(n, new Uint8Array(8))
  expect(cache.source(feed, 49, 49, 179)).not.toBe(feed)
  expect(cache.source(feed, 48, 48, 179)).toBe(feed)
  expect(cache.take(49, 168)).toBeUndefined()
  expect(cache.take(49, 167)).toBeDefined()
})

it('decodes only the missing prefix of a portable shot longer than the plane window', async () => {
  const frames = planeWindow(4, 12)
  for (let n = 10; n <= 14; n++) frames.put(n, new Uint8Array(4).fill(n))
  const decoded: number[] = []
  const close = vi.fn()
  const portable: Feed = {
    ...feed,
    planes: () => ({
      close, untilClosed: (p) => p,
      range: async (a, b, take) => {
        for (let n = a; n <= b; n++) {
          decoded.push(n)
          await take(n, new Uint8Array(4).fill(n + 8), [0, 0, 0], { format: 'I420', matrix: 'bt709', native: true })
        }
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      },
    }),
  }
  const source = frames.source(portable, 8, 10, 14)
  const reader = source.planes!(source, {})
  const seen: number[] = []
  const take = async (_n: number, b: Uint8Array) => { seen.push(b[0]!) }
  expect((await reader.range(2, 6, take)).verdict).toBe('frames')
  await reader.range(5, 6, take)
  expect(seen).toEqual([10, 11, 12, 13, 14, 13, 14])
  expect(decoded).toEqual([2, 3])
  expect(frames.take(10, 14)).toBeUndefined()
  reader.close()
  expect(close).toHaveBeenCalledOnce()
})

it('evicts advanced frames for reuse without disturbing live frames or the combined budget', () => {
  const cache = planeWindow(4, 4 * 8)
  for (let n = 0; n < 8; n++) cache.put(n, new Uint8Array(4).fill(n))
  cache.advance(6)
  expect(cache.source(feed, 0, 0, 5)).toBe(feed)
  expect(cache.source(feed, 0, 6, 7)).not.toBe(feed)
  cache.trim()
  for (let n = 8; n < 12; n++) cache.put(n, new Uint8Array(4).fill(n))
  expect(cache.source(feed, 6, 6, 11)).not.toBe(feed)
  const display = cache.take(6, 11)!
  expect(display).toBeDefined()
  for (let n = 12; n < 16; n++) cache.put(n, new Uint8Array(4).fill(n))
  expect(cache.source(feed, 12, 13, 15)).toBe(feed)
  expect(cache.source(feed, 12, 14, 15)).not.toBe(feed)
  display.release()
})

const withDecoder = (range: FrameReader['range']): Feed => ({
  ...feed,
  planes: () => ({ close: () => {}, untilClosed: (p) => p, range }),
})

const native = { native: true, format: 'I420', matrix: 'bt709' } as const
const successfulRead = () => ({ verdict: 'frames' as const, rejected: [], failed: [], passes: 1, flushed: [] })

it.for(['use', 'release', 'close'])('reports only retained, ungated display pictures as buffered (%s)', async (action) => {
  const cache = planeWindow(4, 4 * 8)
  for (let n = 10; n <= 17; n++) cache.put(n, new Uint8Array(4).fill(n))
  const scan = cache.source(feed, 10, 10, 17)
  const borrow = scan.planes!(scan, {})
  expect(borrow.buffered?.(2)).toBe(false)
  borrow.close()
  const saved = cache.take(10, 17, true)!
  const gate = vi.fn()
  const paused = saved.pictures(10)(feed, { gate })
  expect(paused.buffered?.(2)).toBe(false)
  expect(gate).not.toHaveBeenCalled()
  paused.close()
  const before = vi.fn(() => () => ({
    close: vi.fn(), untilClosed: <T>(p: Promise<T>) => p, buffered: () => true,
    range: async (first: number, _last: number, take: Parameters<FrameReader['range']>[2]) => {
      await take(first, new Uint8Array(4).fill(first + 10), [0, 0, 0], native)
      return successfulRead()
    },
  }))
  const r = saved.pictures(10, before)(feed, {})
  const ready = (n: number) => r.buffered?.(n)
  expect([-1, 1, 2, 7, 8].map(ready)).toEqual([false, false, true, true, false])
  expect(before).not.toHaveBeenCalled()
  await r.range(0, 0, async () => {})
  expect([-1, 1, 2, 7, 8].map(ready)).toEqual([false, true, true, true, false])
  if (action === 'use') {
    await r.range(4, 4, async (_n, bytes) => { expect(bytes[0]).toBe(14) })
    expect([1, 2, 3, 4, 5].map(ready)).toEqual([false, false, false, false, true])
    await r.range(5, 7, async () => {})
  } else if (action === 'close') r.close()
  else saved.release()
  expect([1, 2, 4, 7].map(ready)).toEqual([false, false, false, false])
  r.close()
  saved.release()
  expect(cache.lend({ loan: 0 })).toHaveLength(6)
})

it.for(['cross', 'skip', 'jump', 'refuse', 'close'])('hands the final verified tail to the display after its prefix (%s)', async (action) => {
  const cache = planeWindow(4, 4 * 8)
  for (let n = 10; n <= 18; n++) cache.put(n, new Uint8Array(4).fill(n))
  expect(cache.take(10, 18)).toBeUndefined()
  const tail = cache.take(10, 18, true)!
  expect(tail.whole).toBe(false)
  expect(tail).toBeDefined()
  expect(cache.take(10, 18, true)).toBeUndefined()
  const close = vi.fn()
  const calls: number[][] = []
  const failed = { ...successfulRead(), verdict: 'refused' as const, failed: [4] }
  const stall = Promise.withResolvers<ReturnType<typeof successfulRead>>()
  const range: FrameReader['range'] = async (a, b, take) => {
    calls.push([a, b])
    if (action === 'close') return stall.promise
    if (action === 'refuse') return failed
    for (let n = a; n <= b; n++) await take(n, new Uint8Array(4).fill(n + 8), [0, 0, 0], native)
    return successfulRead()
  }
  const before = vi.fn((_last: number) => () => ({ close, untilClosed: <T>(p: Promise<T>) => p, buffered: (n: number) => n === 3, range }))
  const r = tail.pictures(8, before)(feed, {})
  const seen: number[] = []
  const read = async (n: number, data: Uint8Array) => {
    expect(data[0]).toBe(n + 8)
    seen.push(n)
  }
  expect(before).not.toHaveBeenCalled()
  if (action === 'close') {
    const waiting = r.range(2, 8, read)
    r.close()
    await expect(waiting).rejects.toMatchObject({ name: 'AbortError' })
    stall.resolve(successfulRead())
    expect(seen).toEqual([])
  } else if (action === 'refuse') {
    expect(await r.range(2, 8, read)).toBe(failed)
    expect(seen).toEqual([])
  } else {
    if (action !== 'jump') {
      await r.range(2, 2, read)
      expect(r.buffered?.(3)).toBe(true)
    }
    await r.range(action === 'cross' ? 3 : 7, 8, read)
    expect(r.buffered?.(3)).toBe(false)
    expect(calls).toEqual(action === 'jump' ? [] : action === 'skip' ? [[2, 2]] : [[2, 2], [3, 4]])
    expect(seen).toEqual(action === 'jump' ? [7, 8] : action === 'skip' ? [2, 7, 8] : [2, 3, 4, 5, 6, 7, 8])
    await expect(r.range(3, 3, read)).rejects.toThrow(/expired/)
    expect(close).toHaveBeenCalledTimes(action === 'jump' ? 0 : 1)
  }
  r.close()
  r.close()
  expect(before.mock.calls).toEqual(action === 'jump' ? [] : [[12]])
  expect(close).toHaveBeenCalledTimes(action === 'jump' ? 0 : 1)
  tail.release()
  tail.release()
  expect(cache.lend({ loan: 0 })).toHaveLength(6)
})

it('keeps a verified suffix on a second look without touching the scan or its loans', async () => {
  const cache = planeWindow(4, 4 * 10)
  for (let n = 6; n <= 11; n++) cache.put(n, new Uint8Array(4).fill(n))
  const previous = cache.take(6, 7)!
  const retry = cache.revisit(8, 13, true)!
  const owner = { data: new Uint8Array(4) }
  for (let n = 8; n <= 13; n++) {
    const data = owner.data.fill(n + 100)
    expect(retry.take()).toBeUndefined()
    retry.put(n, data, owner)
    expect(owner.data === data).toBe(n < 10)
    owner.data.fill(0)
  }
  expect(retry.take()).toBeUndefined()
  expect(cache.lend({ loan: 0 })).toHaveLength(0)
  previous.release()
  const calls: number[][] = []
  const input = withDecoder(async (a, b, take) => {
    calls.push([a, b])
    for (let n = a; n <= b; n++) await take(n, new Uint8Array(4).fill(n + 106), [0, 0, 0], native)
    return successfulRead()
  })
  const s = retry.source(input, 6)
  const r = s.planes!(s, {})
  for (const [a, b] of [[2, 7], [4, 6], [2, 3], [3, 4]] as const) {
    const seen: number[] = []
    await r.range(a, b, async (n, data) => {
      expect(s.holds?.(n, data)).toBe(n >= 4)
      seen.push(data[0]!)
    })
    expect(seen).toEqual(Array.from({ length: b - a + 1 }, (_, i) => 106 + a + i))
  }
  expect(calls).toEqual([[2, 3], [2, 3], [3, 3]])
  r.close()
  retry.release()
  retry.release()
  const scan = cache.source(feed, 6, 8, 11)
  const reader = scan.planes!(scan, {})
  await reader.range(2, 5, async (n, data) => { expect(data[0]).toBe(n + 6) })
  reader.close()
  expect(cache.lend({ loan: 0 })).toHaveLength(6)
  expect(cache.revisit(8, 13, true)).toBeUndefined()
})

it('takes only the affordable tail after a final second look, returning every other slot', async () => {
  const cache = planeWindow(4, 4 * 8)
  for (let n = 0; n < 3; n++) cache.put(n, new Uint8Array(4).fill(n))
  const prior = cache.take(0, 2)!
  const retry = cache.revisit(3, 10, true)!
  for (let n = 3; n <= 10; n++) {
    expect(retry.take(true)).toBeUndefined()
    retry.put(n, new Uint8Array(4).fill(n))
  }
  expect(retry.take()).toBeUndefined()
  const tail = retry.take(true)!
  expect(tail).toBeDefined()
  expect(tail.whole).toBe(false)
  expect(retry.take(true)).toBeUndefined()
  retry.release()
  expect(cache.lend({ loan: 0 })).toHaveLength(2)
  const display = tail.pictures(3)(feed, {})
  const seen: number[] = []
  await display.range(5, 7, async (_n, data) => { seen.push(data[0]!) })
  expect(seen).toEqual([8, 9, 10])
  display.close()
  tail.release()
  expect(cache.lend({ loan: 0 })).toHaveLength(3)
  prior.release()
  expect(cache.lend({ loan: 0 })).toHaveLength(3)
})

it('never follows a refused prefix with cached pictures on a second look', async () => {
  const cache = planeWindow(4, 4 * 4)
  const retry = cache.revisit(10, 15, true)!
  expect(() => retry.put(11, new Uint8Array(4))).toThrow(/Unexpected/)
  for (let n = 10; n <= 15; n++) {
    expect(() => retry.source(feed, 10)).toThrow(/Incomplete/)
    retry.put(n, new Uint8Array(4).fill(n))
  }
  const failed = { ...successfulRead(), verdict: 'refused' as const, failed: [1], flushed: [1] }
  const s = retry.source(withDecoder(async () => failed), 10)
  const r = s.planes!(s, {})
  const read = vi.fn(async () => {})
  expect(await r.range(0, 5, read)).toBe(failed)
  expect(read).not.toHaveBeenCalled()
  retry.release()
  await expect(r.range(2, 5, read)).rejects.toThrow(/expired/)
  r.close()
  expect(cache.lend({ loan: 0 })).toHaveLength(4)
})

it('recycles a restored prefix before evicting the next shot', async () => {
  const cache = planeWindow(4, 8 * 4)
  const put = (n: number) => cache.put(n, new Uint8Array(4).fill(n))
  for (let i = 0; i < 5; i++) put(i)
  const previous = cache.take(0, 4)!
  for (let i = 5; i <= 9; i++) put(i)
  previous.release()
  // The first two pictures are restored after picture 9, already in the next shot.
  const packet = withDecoder(async (a, b, take) => {
    for (let n = a; n <= b; n++) await take(n, new Uint8Array(4).fill(n + 5), [0, 0, 0], native)
    return successfulRead()
  })
  const source = cache.source(packet, 5, 5, 8)
  const reader = source.planes!(source, {})
  await reader.range(0, 3, async () => {})
  reader.close()
  const claim = cache.offer(5, 8)!
  cache.advance(9)
  for (let i = 10; i <= 15; i++) put(i)
  expect(claim()).toBeUndefined()
  expect(cache.source(feed, 9, 9, 15)).not.toBe(feed)
})

for (const exclusive of [true, false]) {
  it('restores a missing prefix once the preceding upload frees space, exclusive=' + exclusive, async () => {
    const frames = planeWindow(4, 4 * 8)
    for (let n = 4; n < 8; n++) frames.put(n, new Uint8Array(4).fill(n))
    const first = frames.take(4, 7)!
    for (let n = 8; n <= 14; n++) frames.put(n, new Uint8Array(4).fill(n))
    const reader = first.pictures(4)(feed, {})
    const received: number[] = []
    const read = async (_n: number, bytes: Uint8Array) => { received.push(bytes[0]!) }
    await reader.range(0, 2, read)
    const calls: number[] = []
    const buffer = { data: new Uint8Array(4) }
    const sent: Uint8Array[] = []
    const input = withDecoder(async (start, end, take) => {
      for (let n = start; n <= end; n++) {
        calls.push(n)
        sent.push(buffer.data)
        await take(n, buffer.data.fill(n + 7), [0, 0, 0], native, exclusive ? buffer : undefined)
        buffer.data.fill(255)
      }
      return successfulRead()
    })
    const source = frames.source(input, 7, 8, 13)
    const checking = source.planes!(source, {})
    await checking.range(1, 2, read)
    await checking.range(3, 6, read)
    await checking.range(1, 6, async (n, bytes) => {
      expect(source.holds?.(n, bytes)).toBe(true)
      expect(source.holds?.(n, bytes.slice())).toBe(false)
      await read(n, bytes)
    })
    expect(calls).toEqual([1, 2, 3])
    expect(received).toEqual([4, 5, 6, 8, 9, 10, 11, 12, 13, 8, 9, 10, 11, 12, 13])
    expect(frames.source(feed, 7, 14, 14)).not.toBe(feed)
    expect(frames.take(8, 13)).toBeUndefined()
    await reader.range(3, 3, read)
    expect(received.at(-1)).toBe(7)
    checking.close()
    reader.close()
    first.release()
    const second = frames.take(8, 13)!
    const display = second.pictures(7)(feed, {})
    await display.range(1, 6, async (n, bytes) => {
      expect(source.holds?.(n, bytes)).toBe(false)
      if (exclusive && n < 4) expect(bytes).toBe(sent[n - 1])
      expect(bytes[0]).toBe(n + 7)
    })
    display.close()
    second.release()
  })
}

it.for([2, 3])('reuses prefix pictures when display frees space during decoding at frame %i', async (when) => {
  const cache = planeWindow(4, 4 * 6)
  const put = (n: number) => cache.put(n, new Uint8Array(4).fill(n))
  put(0)
  put(1)
  const display = cache.take(0, 1)!
  for (let n = 2; n <= 7; n++) put(n)
  const calls: number[] = []
  const input = withDecoder(async (first, last, take) => {
    const picture = new Uint8Array(4)
    for (let n = first; n <= last; n++) {
      if (n === when) display.release()
      calls.push(n)
      await take(n, picture.fill(n), [0, 0, 0], native)
      picture.fill(255)
    }
    return successfulRead()
  })
  const source = cache.source(input, 0, 2, 6)
  const reader = source.planes!(source, {})
  const read = async (n: number, bytes: Uint8Array) => { expect(bytes[0]).toBe(n) }
  for (let i = 0; i < 3; i++) await reader.range(2, 6, read)
  expect(calls).toEqual(when === 2 ? [2, 3] : [2, 3, 2])
  expect(cache.source(feed, 0, 2, 7)).not.toBe(feed)
  reader.close()
})

it('discards the newly admitted prefix if the cached suffix is interrupted', async () => {
  const cache = planeWindow(4, 4 * 6)
  const put = (n: number) => cache.put(n, new Uint8Array(4).fill(n))
  put(0)
  put(1)
  const display = cache.take(0, 1)!
  for (let n = 2; n <= 7; n++) put(n)
  const decoded: number[] = []
  const input = withDecoder(async (first, last, take) => {
    for (let n = first; n <= last; n++) {
      if (n === 3 && decoded.length === 1) display.release()
      decoded.push(n)
      await take(n, new Uint8Array(4).fill(n), [0, 0, 0], native)
    }
    return successfulRead()
  })
  const source = cache.source(input, 0, 2, 6)
  const reader = source.planes!(source, {})
  try {
    await expect(reader.range(2, 6, async (n) => {
      if (n === 4) throw new Error('interrupted suffix')
    })).rejects.toThrow('interrupted suffix')
    expect(cache.source(feed, 0, 3, 7)).toBe(feed)
    expect(cache.source(feed, 0, 4, 7)).not.toBe(feed)
    const seen: number[] = []
    await reader.range(2, 6, async (_n, bytes) => { seen.push(bytes[0]!) })
    expect(decoded).toEqual([2, 3, 2, 3])
    expect(seen).toEqual([2, 3, 4, 5, 6])
    expect(cache.source(feed, 0, 2, 7)).not.toBe(feed)
  } finally { reader.close() }
})

it('keeps a partial or interrupted prefix private until a successful read', async () => {
  const frames = planeWindow(4, 4 * 6)
  frames.put(12, new Uint8Array(4).fill(12))
  let attempt = 0
  const input = withDecoder(async (start, end, take) => {
    expect([start, end]).toEqual([1, 2])
    for (const n of [2, 1]) {
      await take(n, new Uint8Array(4).fill(n + 9), [0, 0, 0], native)
      expect(frames.take(10, 12)).toBeUndefined()
    }
    if (++attempt === 1) return { verdict: 'refused', rejected: [1], failed: [1], passes: 1, flushed: [1] }
    if (attempt === 2) throw new Error('interrupted')
    return { verdict: 'frames', rejected: [1], failed: [], passes: 2, flushed: [] }
  })
  const source = frames.source(input, 9, 10, 12)
  const reader = source.planes!(source, {})
  const read = () => reader.range(1, 3, async () => {})
  expect((await read()).verdict).toBe('refused')
  expect(frames.take(10, 12)).toBeUndefined()
  await expect(read()).rejects.toThrow(/interrupted/)
  expect(frames.take(10, 12)).toBeUndefined()
  expect((await read()).verdict).toBe('frames')
  const second = source.planes!(source, {})
  const seen: number[] = []
  await second.range(1, 3, async (_n, bytes) => { seen.push(bytes[0]!) })
  expect(seen).toEqual([10, 11, 12])
  expect(attempt).toBe(3)
  expect(frames.take(10, 12)).toBeDefined()
  reader.close()
  second.close()
})

it('waits for room for the entire prefix and protects the next scan batch', async () => {
  const frames = planeWindow(4, 4 * 6)
  for (let n = 0; n <= 2; n++) frames.put(n, new Uint8Array(4).fill(n))
  const display = frames.take(0, 2)!
  for (let n = 3; n <= 7; n++) frames.put(n, new Uint8Array(4).fill(n))
  const slot = { data: new Uint8Array(4) }
  const initial = slot.data
  const prior = display.pictures(0)(feed, {})
  const calls: number[] = []
  const input = withDecoder(async (start, end, take) => {
    for (let n = start; n <= end; n++) {
      calls.push(n)
      await take(n, slot.data.fill(n), [0, 0, 0], native, slot)
    }
    return successfulRead()
  })
  const source = frames.source(input, 0, 3, 6)
  const reader = source.planes!(source, {})
  const check = async (n: number, bytes: Uint8Array) => { expect(bytes[0]).toBe(n) }
  await prior.range(0, 0, check)
  await reader.range(3, 6, check)
  expect(slot.data).toBe(initial)
  await prior.range(1, 1, check)
  await reader.range(3, 6, check)
  await reader.range(3, 6, check)
  expect(calls).toEqual([3, 4, 3, 4])
  await prior.range(2, 2, check)
  const ahead = frames.source(feed, 0, 7, 7).planes!(feed, {})
  await ahead.range(7, 7, check)
  ahead.close()
  prior.close()
  reader.close()
  display.release()
})

it('lends what no shot needs, and takes a picture for each buffer once its own room runs out', () => {
  const frames = planeWindow(1, 40)
  const decoder = { loan: 0 }, other = { loan: 0 }
  // How many bytes the decoder gets back for each of its pictures.
  const put = (first: number, count: number, from = decoder) => Array.from({ length: count }, (_, i) => {
    const owner = { data: Uint8Array.of(first + i), decoder: from }
    frames.put(first + i, owner.data, owner)
    return owner.data.length
  })
  expect(frames.lend(decoder)).toHaveLength(32)
  expect(frames.lend(decoder)).toEqual([])
  expect(put(0, 8)).toEqual(Array(8).fill(1))
  expect(put(8, 30)).toEqual(Array(30).fill(0))
  expect(decoder.loan).toBe(2)
  // Nothing is left to lend. A picture of a decoder without a loan is exchanged as ever.
  expect(frames.lend(other)).toEqual([])
  expect(put(38, 2, other)).toEqual([1, 1])
  // The loan of another decoder takes no picture from a shot.
  const kept = frames.take(0, 27)!
  expect(kept).toBeDefined()
  kept.release()
  frames.advance(40)
  frames.lost(decoder)
  expect(decoder.loan).toBe(0)
  expect(frames.lend(other)).toHaveLength(32)
  expect(frames.lend(decoder)).toHaveLength(8)
})

it('lends the buffers it has before new ones, and none that the display or another decoder still holds', () => {
  const frames = planeWindow(1, 12)
  const first = { loan: 0 }, second = { loan: 0 }
  for (let n = 0; n < 8; n++) frames.put(n, Uint8Array.of(n + 1))
  const shown = frames.take(0, 4)!
  frames.advance(8)
  expect(frames.lend(first).map((x) => x[0])).toEqual([8, 7, 6, 0, 0, 0, 0])
  // After a seek the decoder still has them.
  frames.clear()
  expect(frames.lend(second)).toEqual([])
  shown.release()
  expect(frames.lend(second)).toHaveLength(5)
})

it('keeps no finished buffer beyond its limit while a decoder has others on loan', () => {
  const frames = planeWindow(4, 4 * 40), write = writer(frames)
  expect(frames.lend({ loan: 0 })).toHaveLength(32)
  expect(write(0, 39)).toBe(0)
  frames.advance(40)
  expect(write(40, 79)).toBe(8)
})

it('lends a decoder at most 192 MiB of large pictures', () => {
  const frames = planeWindow(3840 * 2160 * 3, 1280 * 1024 * 1024, 240)
  expect(frames.lend({ loan: 0 })).toHaveLength(8)
})

it('keeps the start of a shot that it reads again only in room that no decoder has on loan', async () => {
  const frames = planeWindow(4, 4 * 8), decoder = { loan: 0 }
  for (const n of [1, 4, 5, 6, 7]) frames.put(n, new Uint8Array(4).fill(n))
  const source = frames.source(withDecoder(async (a, b, take) => {
    for (let n = a; n <= b; n++) await take(n, new Uint8Array(4).fill(n), [0, 0, 0], native)
    return successfulRead()
  }), 0, 2, 7)
  const reader = source.planes!(source, {})
  const read = (a: number, b: number) => reader.range(a, b, async () => {})
  const held = () => [2, 3].filter((n) => frames.source(feed, 0, n, n) !== feed)
  // With picture 1 gone there is room for one of the two that are missing.
  expect(frames.lend(decoder)).toHaveLength(3)
  frames.advance(2)
  await read(2, 7)
  expect(held()).toEqual([])
  frames.lost(decoder)
  await read(2, 2)
  expect(held()).toEqual([2])
  expect(frames.lend(decoder)).toHaveLength(3)
  await read(2, 7)
  expect(held()).toEqual([2])
  frames.lost(decoder)
  await read(2, 7)
  expect(held()).toEqual([2, 3])
  reader.close()
})

it('borrows a complete untouched shot from the spare stack once, including its original byte views', async () => {
  const cache = planeWindow(4, 4 * 8)
  const owned = Array.from({ length: 6 }, (_, i) => new Uint8Array(4).fill(10 + i))
  for (const [i, data] of owned.entries()) cache.put(10 + i, data, { data })
  cache.advance(14, 10)
  const retry = cache.revisit(10, 13)!
  expect(retry.cached).toBe(true)
  const prior = retry.source(feed, 8)
  const reader = prior.planes!(prior, {})
  const seen: number[] = []
  await reader.range(2, 5, async (n, bytes) => {
    expect(bytes).toBe(owned[n - 2])
    expect(prior.holds?.(n, bytes)).toBe(true)
    seen.push(bytes[0]!)
  })
  reader.close()
  expect(seen).toEqual([10, 11, 12, 13])
  const loan = { loan: 0 }
  expect(cache.lend(loan)).toHaveLength(2)
  const display = retry.take()!
  retry.release()
  expect(prior.holds?.(2, owned[0]!)).toBe(false)
  const shown = display.pictures(10)(feed, {})
  await shown.range(0, 3, async (n, bytes) => { expect(bytes).toBe(owned[n]) })
  shown.close()
  display.release()
  cache.lost(loan)
  const next = cache.source(feed, 10, 14, 15)
  const current = next.planes!(next, {})
  await current.range(4, 5, async (n, bytes) => { expect(bytes).toBe(owned[n]) })
  current.close()
  expect(cache.revisit(10, 13)!.cached).toBe(false)
  expect(cache.lend({ loan: 0 })).toHaveLength(6)
})

it.for(['overwrite', 'lend', 'clear', 'trim', 'idle', 'repeat', 'different', 'unchecked', 'unordered', 'short'])(
  'refuses stale or incomplete spare pictures after %s', (cause) => {
    const cache = planeWindow(4, 4 * 8, cause === 'short' ? 3 : 8, 8)
    const fill = (i: number) => cache.put(i, new Uint8Array(4).fill(i))
    for (const i of (cause === 'unordered' ? [10, 12, 11, 13] : [10, 11, 12, 13])) fill(i)
    cache.advance(14, cause === 'unchecked' ? undefined : 10)
    if (cause === 'overwrite') {
      fill(14)
      cache.advance(15)
    }
    if (cause === 'lend') {
      const loan = { loan: 0 }
      cache.lend(loan).forEach((frame) => frame.fill(99))
      cache.lost(loan)
    }
    if (cause === 'clear') cache.clear()
    if (cause === 'trim') cache.trim()
    if (cause === 'idle') cache.trimSpare()
    if (cause === 'repeat') cache.revisit(10, 13)!.release()
    const next = cache.revisit(cause === 'different' ? 9 : 10, 13)!
    expect(!!next.cached).toBe(false)
    expect(() => next.source(feed, 8)).toThrow(/Incomplete/)
    next.release()
    expect(cache.lend({ loan: 0 })).toHaveLength(8)
  },
)

it.for([0, 1, 3, 4])('uses older spare slots first when %i more scan pictures arrive', async (count) => {
  const cache = planeWindow(4, 4 * 10)
  const fill = (n: number) => cache.put(n, new Uint8Array(4).fill(n))
  for (let n = 0; n < 7; n++) fill(n)
  cache.advance(7)
  for (let n = 7; n < 11; n++) fill(n)
  cache.advance(11, 7)
  for (let n = 11; n < 11 + count; n++) fill(n)
  const retry = cache.revisit(7, 10)!
  expect(!!retry.cached).toBe(count <= 3)
  if (retry.cached) {
    const source = retry.source(feed, 7)
    const reader = source.planes!(source, {})
    const seen: number[] = []
    await reader.range(0, 3, async (i, bytes) => { seen.push(bytes[0]!) })
    reader.close()
    expect(seen).toEqual([7, 8, 9, 10])
  }
  retry.release()
  expect(cache.lend({ loan: 0 })).toHaveLength(10 - count)
})

it.for([0, 2, 3])('keeps a complete recent shot ahead of older spares across a cut batch and %i later pictures', async (later) => {
  const cache = planeWindow(4, 4 * 10, 6, 10)
  const put = (i: number) => {
    const data = new Uint8Array(4).fill(i)
    cache.put(i, data, { data })
    return data
  }
  // The next shot already owns its first two pictures when the previous eight are released.
  const originals = Array.from({ length: 10 }, (_, i) => put(i))
  cache.advance(8)
  originals.push(put(10), put(11))
  cache.advance(12, 8)
  for (let i = 0; i < later; i++) put(12 + i)
  const retry = cache.revisit(8, 11)!
  expect(retry.cached).toBe(later <= 2)
  if (retry.cached) {
    const source = retry.source(feed, 8)
    const reader = source.planes!(source, {})
    await reader.range(0, 3, async (n, bytes) => {
      expect(bytes).toBe(originals[n + 8])
      expect(bytes[0]).toBe(n + 8)
    })
    reader.close()
  }
  retry.release()
  expect(cache.lend({ loan: 0 })).toHaveLength(10 - later)
})

it('never revives a spare picture overwritten and returned by a different search', () => {
  const cache = planeWindow(4, 4 * 8)
  const first = new Uint8Array(4).fill(40), last = new Uint8Array(4).fill(41)
  cache.put(40, first, { data: first })
  cache.put(41, last, { data: last })
  cache.advance(42, 40)
  const other = cache.revisit(80, 80)!
  other.put(80, new Uint8Array(4).fill(80))
  other.release()
  expect(last[0]).toBe(80)
  const original = cache.revisit(40, 41)!
  expect(!!original.cached).toBe(false)
  expect(() => original.source(feed, 40)).toThrow(/Incomplete/)
  original.release()
})

it('protects a retry and an earlier display upload while both own their pictures', async () => {
  const cache = planeWindow(4, 4 * 8)
  for (let n = 0; n < 6; n++) cache.put(n, new Uint8Array(4).fill(n))
  const previous = cache.take(0, 1)!
  cache.advance(6, 2)
  const retry = cache.revisit(2, 5)!
  const source = retry.source(feed, 2)
  const display = previous.pictures(0)(feed, {})
  const reading = source.planes!(source, {})
  const uploaded = Promise.withResolvers<void>(), checked = Promise.withResolvers<void>()
  const upload = display.range(0, 0, async (_n, bytes) => {
    await uploaded.promise
    expect(bytes[0]).toBe(0)
  })
  const verify = reading.range(0, 3, async (n, bytes) => {
    await checked.promise
    expect(bytes[0]).toBe(2 + n)
    expect(source.holds?.(n, bytes)).toBe(true)
  })
  const decoder = { loan: 0 }
  const lend = () => cache.lend(decoder).map((x) => x.fill(99))
  try {
    expect(lend()).toHaveLength(2)
    uploaded.resolve()
    await upload
    expect(lend()).toHaveLength(1)
    cache.trim()
    checked.resolve()
    await verify
    await display.range(1, 1, async (_n, bytes) => { expect(bytes[0]).toBe(1) })
    expect(lend()).toHaveLength(1)
    retry.release()
    expect(lend()).toHaveLength(4)
    await expect(reading.range(0, 0, async () => {})).rejects.toThrow(/expired/)
  } finally {
    uploaded.resolve()
    checked.resolve()
    display.close()
    reading.close()
    previous.release()
    retry.release()
    cache.lost(decoder)
  }
})
