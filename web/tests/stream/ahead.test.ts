import type { Feed, FrameReader } from '../../src/source/decode.ts'
import type { Command, Decoded } from '../../src/stream/ahead.ts'
import type { VideoTrack } from '../../src/stream/mp4.ts'

import { expect, it, vi } from 'vite-plus/test'
import { planeWindow } from '../../src/stream/planes.ts'
import { decodeAhead, decodeGroup, decoderSlots, displayReader, packetJob } from '../../src/stream/ahead.ts'
import { append, feedOf, MAX_BYTES, windowOf } from '../../src/stream/window.ts'

const track: VideoTrack = {
  id: 1, timescale: 90000, config: { codec: 'avc1.640028' }, lengthSize: 4,
  defaults: { duration: 0, size: 0, flags: 0 },
}
const sample = (n: number, key = false) => ({ key, time: n / 24, data: Uint8Array.of(n) })
const group = (a: number) => Array.from({ length: 6 }, (_, i) => sample(a + i, i === 0))
const init = () => {
  const s = windowOf(track, 0)
  append(s, [...group(0), ...group(6), { ...sample(14, true), open: true }, sample(12), sample(13), sample(15)], true)
  return s
}

type Job = Extract<Command, { type: 'decode' }>

const verifyPackets = (job: Job, required: { n: number, key: boolean, data: Uint8Array }[]) => {
  expect(job.index).toBeInstanceOf(Uint32Array)
  expect(job.index).toHaveLength(required.length * 2 + 1)
  let at = job.index.byteLength
  for (const [i, { n, key, data }] of required.entries()) {
    expect(job.index[2 * i]).toBe(at)
    expect(job.index[2 * i + 1]).toBe(2 * (n - job.base) + Number(key))
    expect(new Uint8Array(job.index.buffer, at, data.length)).toEqual(data)
    at += data.length
  }
  expect(job.index.at(-1)).toBe(at)
  expect(job.index.buffer.byteLength).toBe(at)
}

const setup = (count = 2, s = init()) => {
  const ended = vi.fn()
  const returned = vi.fn()
  const started: number[] = []
  const sent: number[] = []
  const jobs: Job[] = []
  const readers = (f: Feed): FrameReader => ({
    close: ended, untilClosed: (p) => p,
    range: async (a, b, take) => {
      const packets = await Promise.all(f.units.map((_, i) => f.data(i)))
      const order = f.units.map((x, i) => [x.n, (packets[i] as Uint8Array)[0]!] as const).sort(([a], [b]) => a - b)
      started.push(order[0]![1])
      const frame = new Uint8Array(1)
      for (let i = a; i <= b; i++) await take(i, frame.fill(order[i]![1]), [0, 0, 0], { format: 'I420', matrix: 'bt709' })
      return { verdict: 'frames', rejected: [], failed: [], flushed: [], passes: 1 }
    },
  })
  const workers: { terminate: ReturnType<typeof vi.fn>, worker: Worker }[] = []
  const spawn = () => {
    const terminate = vi.fn()
    const w = {
      terminate,
      onmessage: null,
      postMessage: (command: Command, transfer: Transferable[] = []) => {
        const copy = structuredClone(command, { transfer })
        if (copy.type === 'return') returned()
        else if (copy.type === 'decode') jobs.push(copy)
        queueMicrotask(() => handle(copy))
      },
    } as unknown as Worker
    const handle = decodeGroup(readers, (result: Decoded, transfer) => {
      const copy = structuredClone(result, { transfer })
      if (copy.type === 'frame') sent.push(copy.n)
      queueMicrotask(() => w.onmessage?.(new MessageEvent('message', { data: copy })))
    }, 2)
    workers.push({ terminate, worker: w })
    return w
  }
  const ahead = decodeAhead(s, spawn, count, 2)
  const at = (i: number) => {
    const g = s.groups[i]!
    const { feed, base } = feedOf(s, g.first, g.last)!
    const r = ahead.forGroup(g)!(feed, {})
    return { r, a: g.first - base, b: g.last - base }
  }
  return { s, started, sent, returned, workers, at, ahead, ended, readers, spawn, jobs }
}

it.for([false, true])('rebuilds a queued job if its open predecessor changes origin (evict %s)', async evict => {
  const s = windowOf({ ...track, config: { codec: 'hev1.1.6.L90.90' } }, 0)
  const { at, readers, jobs, ahead } = setup(2, s)
  s.planes = readers
  const open = (key: number) => [
    { ...sample(key, true), open: true }, ...[-2, -1, 1, 2, 3].map(n => sample(key + n)),
  ]
  append(s, [...group(0), ...open(8), ...open(14), sample(18, true)])
  ahead.advance(6)
  expect(jobs.map(x => x.base)).toEqual([0, 6])
  const { r, a, b } = at(1)
  const seen: number[] = []
  const take = async (_n: number, bytes: Uint8Array) => { seen.push(bytes[0]!) }
  try {
    await r.range(a, a + 1, take)
    if (evict) append(s, [{ ...sample(19), data: new Uint8Array(MAX_BYTES - 18) }])
    await r.range(a + 2, b, take)
    ahead.advance(12)
    const next = at(evict ? 1 : 2)
    await next.r.range(next.a, next.b, take)
    expect(seen).toEqual(Array.from({ length: 12 }, (_, i) => i + 6))
    expect(jobs.map(x => x.base)).toEqual(evict ? [0, 6, 8] : [0, 6])
  } finally { ahead.close() }
})

it.for([
  { first: 8, last: 10, from: 6, through: 11 },
  { first: 12, last: 13, from: 6, through: 17 },
  { first: 14, last: 19, from: 12, through: 23 },
  { first: 18, last: 19, from: 12, through: 23 },
  { first: 20, last: 22, from: 18, through: 23 },
  { first: 22, last: 28, from: 18, through: 29 },
  { first: 31, last: 34, from: 30, through: 35 },
  { first: 8, last: 34, from: 6, through: 35 },
])('transfers only complete groups needed to display $first through $last', async ({ first, last, from, through }) => {
  const { readers, spawn, jobs, returned, sent } = setup()
  const s = windowOf(track, 0)
  s.planes = readers
  const reordered = (ns: number[]) => ns.map((n, i) => ({
    ...sample(n, !i), open: !i && n > Math.min(...ns), data: Uint8Array.of(99, n, 88, 77).subarray(1, 2 + n % 2),
  }))
  append(s, [...group(0), ...reordered([6, 10, 8, 7, 9, 11]), ...reordered([14, 12, 13, 17, 15, 16]),
    ...reordered([20, 23, 18, 19, 21, 22]), ...reordered([24, 28, 25, 26, 27, 29]), ...group(30)], true)
  const { base, samples, feed } = feedOf(s, 7, 34)!
  const source = displayReader(spawn, base, samples, last, readers)(feed, {})
  const got: number[] = []
  const read = async (n: number, bytes: Uint8Array) => {
    expect(bytes[0]).toBe(n + base)
    got.push(n + base)
  }
  try {
    expect(jobs).toHaveLength(0)
    await source.range(first - base, first - base, read)
    expect(jobs).toHaveLength(1)
    const job = jobs[0]!
    expect(job).toMatchObject({ first, last, base: from })
    const needed = samples.slice(from - base, through + 1 - base)
    verifyPackets(job, needed)
    await vi.waitFor(() => expect(source.buffered?.(first + 1 - base)).toBe(true))
    const next = Math.min(first + 2, last)
    await source.range(next - base, last - base, read)
    expect(sent).toEqual(Array.from({ length: last - first + 1 }, (_, i) => first + i))
    expect(got).toEqual([first, ...sent.slice(next - first)])
    expect(returned).toHaveBeenCalledTimes(sent.length)
    expect(samples.every((p) => p.data[0] === p.n)).toBe(true)
  } finally { source.close() }
})

it('begins display at a seek, advances across an open group and recycles skipped pictures', async () => {
  const { s, sent, returned, workers, spawn, readers } = setup()
  const { feed, base, samples } = feedOf(s, 7, 15)!
  const view = displayReader(spawn, base, samples, 15, readers)(feed, {})
  const got: number[][] = []
  const take = async (n: number, bytes: Uint8Array) => { got.push([n, bytes[0]!]) }
  expect(base).toBe(6)
  expect(workers).toHaveLength(0)
  expect(view.buffered?.(2)).toBe(false)
  await view.range(2, 3, take)
  await vi.waitFor(() => expect(sent).toEqual([8, 9, 10, 11]))
  expect(view.buffered?.(3)).toBe(false)
  expect(view.buffered?.(4)).toBe(true)
  expect(view.buffered?.(5)).toBe(false)
  await view.range(6, 9, take)
  expect(got).toEqual([[2, 8], [3, 9], [6, 12], [7, 13], [8, 14], [9, 15]])
  expect(returned).toHaveBeenCalledTimes(8)
  expect(samples.every((p) => p.data.length === 1)).toBe(true)
  await expect(view.range(9, 9, take)).rejects.toThrow(/order/)
  view.close()
  view.close()
  expect(view.buffered?.(10)).toBe(false)
  expect(workers[0]!.terminate).toHaveBeenCalledOnce()
  await expect(view.range(9, 9, take)).rejects.toMatchObject({ name: 'AbortError' })
})

it.for(['resume', 'close'])('checks display priority again when a worker picture arrives (%s)', async (finish) => {
  const { s, sent, returned, ahead } = setup()
  const { feed } = feedOf(s, 0, 5)!
  const pause = Promise.withResolvers<void>()
  let blocked = false
  ahead.advance(0)
  const reader = ahead.forGroup(s.groups[0]!)!(feed, { gate: () => blocked ? pause.promise : undefined })
  const take = vi.fn(async () => {})
  const pending = reader.range(0, 0, take)
  blocked = true
  try {
    await vi.waitFor(() => expect(sent).toContain(0))
    expect(take).not.toHaveBeenCalled()
    expect(returned).not.toHaveBeenCalled()
    if (finish === 'close') {
      reader.close()
      await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
      expect(take).not.toHaveBeenCalled()
    } else {
      blocked = false
      pause.resolve()
      await pending
      expect(take).toHaveBeenCalledOnce()
      expect(returned).toHaveBeenCalledOnce()
    }
  } finally {
    pause.resolve()
    await pending.catch(() => {})
    ahead.close()
  }
})

it('closes a pending display read and uses the direct reader when worker creation is unavailable', async () => {
  const { s, workers, spawn, readers } = setup()
  const { feed, base, samples } = feedOf(s, 7, 15)!
  const view = displayReader(spawn, base, samples, 15, readers)(feed, {})
  const take = vi.fn(async () => {})
  const pending = view.range(1, 2, take)
  view.close()
  await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
  expect(workers[0]!.terminate).toHaveBeenCalledOnce()
  expect(take).not.toHaveBeenCalled()
  const direct = displayReader(() => { throw new Error('blocked') }, base, samples, 15, readers)(feed, {})
  await direct.range(1, 2, take)
  expect(direct.buffered?.(3)).toBe(false)
  expect(take).toHaveBeenCalledTimes(2)
  direct.close()
})

it('keeps display indices and original packets if posting a trimmed job fails', async () => {
  const { s, readers, started } = setup()
  s.planes = readers
  const { feed, base, samples } = feedOf(s, 7, 15)!
  const terminate = vi.fn()
  const postMessage = vi.fn(() => { throw new Error('blocked') })
  const spawn = () => ({ terminate, postMessage }) as unknown as Worker
  const r = displayReader(spawn, base, samples, 15, readers)(feed, {})
  const seen: number[][] = []
  await r.range(8, 9, async (n, bytes) => { seen.push([n, bytes[0]!]) })
  r.close()
  expect(postMessage).toHaveBeenCalledWith(expect.objectContaining({ base: 12, first: 14, last: 15 }), expect.any(Array))
  expect(terminate).toHaveBeenCalledOnce()
  expect(started).toEqual([6])
  expect(seen).toEqual([[8, 14], [9, 15]])
})

it('does not offer a queued display picture once a pause or a decode error can block it', async () => {
  for (const gate of [undefined, () => undefined]) {
    const { s, readers, sent, spawn, workers } = setup()
    const { feed, base, samples } = feedOf(s, 7, 15)!
    const view = displayReader(spawn, base, samples, 15, readers)(feed, { gate })
    await view.range(2, 3, async () => {})
    await vi.waitFor(() => expect(sent).toHaveLength(4))
    expect(view.buffered?.(4)).toBe(!gate)
    const { worker } = workers[0]!
    worker.onmessage!(new MessageEvent('message', { data: { type: 'error', reason: 'decode stopped' } }))
    expect(view.buffered?.(4)).toBe(false)
    await expect(view.range(4, 4, async () => {})).rejects.toThrow(/decode stopped/)
    view.close()
  }
})

it('prepares two groups, recycles buffers after the consumer finishes and handles open groups in order', async () => {
  const { s, started, sent, returned, workers, at, ahead, ended } = setup()
  const result: number[] = []
  ahead.advance(0)
  ahead.advance(0)
  await vi.waitFor(() => expect(sent).toHaveLength(4))
  expect(workers).toHaveLength(2)
  expect(started).toEqual([0, 6])
  expect([...sent].sort((a, b) => a - b)).toEqual([0, 1, 6, 7])
  expect(returned).not.toHaveBeenCalled()
  for (const i of [0, 1, 2]) {
    const { r, a, b } = at(i)
    const take = async (_n: number, data: Uint8Array) => {
      const value = data[0]!
      await Promise.resolve()
      expect(data[0]).toBe(value)
      result.push(value)
    }
    await r.range(a, a, take)
    await r.range(a + 1, b, take)
    r.close()
    ahead.advance(s.groups[i]!.last + 1)
  }
  expect(started).toEqual([0, 6, 6])
  expect(ended).toHaveBeenCalledTimes(3)
  expect(workers).toHaveLength(2)
  expect(result).toEqual(Array.from({ length: 16 }, (_, i) => i))
  expect(returned).toHaveBeenCalledTimes(16)
  expect(s.groups.flatMap((g) => g.samples).every((x) => x.data.byteLength === 1)).toBe(true)
  ahead.close()
  for (const w of workers) expect(w.terminate).toHaveBeenCalledOnce()
})

it.for(['scan', 'seek', 'evict', 'stop', 'pending', 'failed', 'interrupted', 'post failed', 'tail evicted'])(
  'lets a lone HEVC worker read the next group with its predecessor (%s)', async (action) => {
    const { s, ahead, at, jobs, workers, returned } = setup(1)
    s.track = { ...track, config: { codec: 'hvc1.2.4.L120.B0' } }
    const before = s.groups[1]!, after = s.groups[2]!
    const seen: number[] = []
    const take = async (n: number, bytes: Uint8Array) => {
      expect(bytes[0]).toBe(n + before.first)
      seen.push(n + before.first)
    }
    try {
      ahead.advance(6)
      ahead.advance(6)
      expect(workers).toHaveLength(1)
      expect(jobs).toHaveLength(1)
      expect(jobs[0]).toMatchObject({ first: 6, last: 15, base: 6 })
      verifyPackets(jobs[0]!, before.samples.concat(after.samples))
      if (action === 'seek' || action === 'evict') {
        if (action === 'evict') s.groups.splice(0, 2)
        ahead.advance(12)
        expect(workers[0]!.terminate).toHaveBeenCalledOnce()
        if (action === 'evict') expect(ahead.forGroup(after)).toBeUndefined()
        else {
          expect(jobs[1]).toMatchObject({ first: 12, last: 15, base: 6 })
          const second = at(2)
          await second.r.range(second.a, second.b, take)
          expect(seen).toEqual([12, 13, 14, 15])
          second.r.close()
        }
        return
      }
      const first = at(1)
      await expect(first.r.range(first.a, first.b + 1, take)).rejects.toThrow(/order/)
      if (action === 'pending') {
        const pause = Promise.withResolvers<void>(), started = Promise.withResolvers<void>()
        const reading = first.r.range(first.a, first.b, async (n) => {
          if (n === first.b) { started.resolve(); await pause.promise }
        })
        await started.promise
        ahead.advance(12)
        pause.resolve()
        await expect(reading).rejects.toMatchObject({ name: 'AbortError' })
        expect(workers[0]!.terminate).toHaveBeenCalledOnce()
        expect(returned).toHaveBeenCalledTimes(5)
        return
      }
      await first.r.range(first.a, first.b, take)
      const fail = () => {
        workers[0]!.worker.onmessage!(new MessageEvent('message', { data: { type: 'error', reason: 'damaged packet' } }))
      }
      if (action === 'interrupted') fail()
      first.r.close()
      await expect(first.r.range(first.a, first.b, take)).rejects.toMatchObject({ name: 'AbortError' })
      if (action === 'post failed' || action === 'tail evicted') {
        const post = vi.spyOn(workers[0]!.worker, 'postMessage')
        if (action === 'post failed') {
          post.mockImplementationOnce(() => { throw new Error('handoff failed') })
          expect(() => ahead.advance(12)).toThrow('handoff failed')
        } else {
          s.groups.pop()
          ahead.advance(12)
          expect(post).not.toHaveBeenCalled()
        }
        ahead.close()
        expect(workers[0]!.terminate).toHaveBeenCalledOnce()
        return
      }
      ahead.advance(12)
      ahead.advance(12)
      expect(ahead.forGroup(before)).toBeUndefined()
      expect(jobs).toHaveLength(1)
      const second = at(2)
      if (action === 'stop') {
        second.r.close()
        await expect(second.r.range(second.a, second.b, take)).rejects.toMatchObject({ name: 'AbortError' })
      } else if (action === 'failed' || action === 'interrupted') {
        if (action === 'failed') fail()
        await expect(second.r.range(second.a, second.b, take)).rejects.toThrow('damaged packet')
      } else {
        await expect(second.r.range(second.a + 2, second.b, take)).rejects.toThrow(/order/)
        await second.r.range(second.a, second.a, take)
        await second.r.range(second.a + 1, second.b, take)
        expect(returned).toHaveBeenCalledTimes(10)
        expect(seen).toEqual(Array.from({ length: 10 }, (_, i) => i + 6))
      }
      second.r.close()
      ahead.advance(16)
      expect(workers[0]!.terminate).toHaveBeenCalledTimes(action === 'scan' ? 0 : 1)
    } finally { ahead.close() }
  })

it.for(['first also needs a predecessor', 'late', 'no leading pictures', 'two workers'])(
  'retains independent job boundaries for HEVC (%s)', (action) => {
    const { s, ahead, jobs } = setup(action === 'two workers' ? 2 : 1)
    s.track = { ...track, config: { codec: 'hev1.2.4.L120.B0' } }
    const before = s.groups[1]!, after = s.groups[2]!
    if (action === 'first also needs a predecessor') {
      before.samples[0]!.open = true
      before.samples[0]!.n = 7
      before.samples[1]!.n = 6
    }
    if (action === 'late') s.groups.pop()
    if (action === 'no leading pictures') {
      after.samples[0]!.n = 12
      after.samples[1]!.n = 14
    }
    try {
      ahead.advance(6)
      if (action === 'late') s.groups.push(after)
      if (action !== 'two workers') ahead.advance(12)
      expect(jobs[0]).toMatchObject({ first: 6, last: 11, base: action === 'first also needs a predecessor' ? 0 : 6 })
      expect(jobs[1]).toMatchObject({ first: 12, last: 15, base: action === 'no leading pictures' ? 12 : 6 })
    } finally { ahead.close() }
  })

it('lends only for the current group of a continuous HEVC read', async () => {
  const { s, sent, returned, ahead } = setup(1)
  s.track = { ...track, config: { codec: 'hvc1.2.4.L120.B0' } }
  try {
    ahead.advance(6, planeWindow(1, 32))
    await vi.waitFor(() => expect(sent).toHaveLength(6))
    expect(returned).toHaveBeenCalledTimes(4)
  } finally { ahead.close() }
})

it.for(['packed', 'planes', 'first', 'retry', 'after', 'deliver', 'cancel', 'skip', 'batch'])(
  'recovers only the missing end of the first HEVC group on an early packet failure (%s)', async (when) => {
    const batch = when === 'batch', slots = batch ? 5 : 1
    const s = windowOf({ ...track, config: { codec: 'hvc1.2.4.L120.B0' } }, 0)
    const tail = batch ? [16, 17, 18, 19].map((n) => sample(n)) : []
    append(s, [...group(0), ...group(6), { ...sample(14, true), open: true }, sample(12), sample(13), sample(15), ...tail], true)
    const later = s.groups[2]!, earlier = s.groups[1]!
    const reads: number[] = [], sent: number[] = []
    const entered = Promise.withResolvers<void>(), resume = Promise.withResolvers<void>()
    const closed = vi.fn(), terminated = vi.fn()
    const readers: Parameters<typeof decodeGroup>[0] = (f, options) => ({
      close: closed, untilClosed: (p) => p,
      range: async (start, end, take) => {
        reads.push(f.units.length)
        for (let n = start; n <= end; n++) {
          if (when === 'deliver' && n === 2) await f.data(6)
          if (batch && n === 13) throw new Error('late failure')
          if (reads.length === 1 && n === 4 && when !== 'after' && !batch) {
            await f.data(when === 'first' ? 5 : 6)
            throw new Error('original failure')
          }
          if (reads.length === 1 && n === 6 && when === 'after') throw new Error('later failure')
          if (reads.length === 2 && n === 4) {
            if (when === 'retry') throw new Error('prefix failure')
            if (when === 'cancel' || when === 'skip') { entered.resolve(); await resume.promise }
          }
          if (when === 'planes') await options.onPlanes!(n, Uint8Array.of(n), Uint8Array.of(4), Uint8Array.of(5))
          else await take(n, Uint8Array.of(n, 4, 5), [0, 0, 0], { format: 'I420', matrix: 'bt709' })
        }
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      },
    })
    const spawn = () => {
      let stopped = false
      const worker = {
        terminate: () => { terminated(); stopped = true },
        onmessage: (_e: unknown) => {},
        postMessage: (m: Command, transfer: Transferable[] = []) => {
          const data = structuredClone(m, { transfer })
          queueMicrotask(() => { if (!stopped) handle(data) })
        },
      }
      const handle = decodeGroup(readers, (m, transfer) => {
        if (stopped) return
        if (m.type === 'frame') {
          if (m.n === 8 && when === 'deliver') throw new Error('transfer failed')
          sent.push(m.n)
        }
        const data = structuredClone(m, { transfer })
        queueMicrotask(() => worker.onmessage({ data }))
      }, slots)
      return worker as unknown as Worker
    }
    const ahead = decodeAhead(s, spawn, 1, slots)
    const output: number[] = []
    const take = async (n: number, bytes: Uint8Array) => {
      expect([...bytes]).toEqual([n, 4, 5])
      output.push(n + 6)
    }
    try {
      ahead.advance(6)
      const first = ahead.forGroup(earlier)!(feedOf(s, 6, 11)!.feed, {})
      const reading = first.range(0, 5, take)
      if (when === 'cancel' || when === 'skip') {
        await Promise.race([entered.promise, reading])
        if (when === 'skip') ahead.advance(16)
        else ahead.close()
        resume.resolve()
        await expect(reading).rejects.toMatchObject({ name: 'AbortError' })
        expect(terminated).toHaveBeenCalledOnce()
        expect(output).toEqual([6, 7, 8, 9])
        return
      }
      if (when === 'first' || when === 'retry' || when === 'deliver') {
        await expect(reading).rejects.toThrow(when === 'first' ? 'original failure' : when === 'retry' ? 'prefix failure' : 'transfer failed')
        expect(reads).toEqual(when === 'retry' ? [10, 6] : [10])
        expect(sent).toEqual(when === 'deliver' ? [6, 7] : [6, 7, 8, 9])
        return
      }
      await reading
      expect(output).toEqual([6, 7, 8, 9, 10, 11])
      expect(sent).toEqual(output)
      first.close()
      ahead.advance(12)
      const second = ahead.forGroup(later)!(feedOf(s, 12, later.last)!.feed, {})
      if (batch) {
        // With five slots, an extra turn before reporting the error
        // would let a complete six-picture batch pass to the scanner.
        await expect(second.range(6, 11, take)).rejects.toThrow('late failure')
        second.close()
        return
      }
      await expect(second.range(6, 9, take)).rejects.toThrow(when === 'after' ? 'later failure' : 'original failure')
      expect(reads).toEqual(when === 'after' ? [10] : [10, 6])
      expect(closed).toHaveBeenCalledTimes(reads.length)
      expect(sent).toEqual(output)
      second.close()
    } finally { ahead.close(); resume.resolve() }
  })

it('returns replacement buffers to the portable worker and leaves the checked pictures attached', async () => {
  const { ahead, at, returned } = setup()
  ahead.advance(0)
  const { r, a, b } = at(0)
  const frames = planeWindow(1, 6)
  const held: Uint8Array[] = [], returnedSlots: Uint8Array[] = []
  await r.range(a, b, async (n, bytes, _row, _kind, owner) => {
    expect(owner?.data).toBe(bytes)
    frames.put(n, bytes, owner)
    held.push(bytes)
    returnedSlots.push(owner!.data)
    expect(bytes[0]).toBe(n)
  })
  expect(returned).toHaveBeenCalledTimes(6)
  expect(held.map((bytes) => bytes[0])).toEqual([0, 1, 2, 3, 4, 5])
  expect(returnedSlots.every((bytes) => bytes.buffer.byteLength === 0)).toBe(true)
  r.close()
  ahead.close()
})

it('decodes further ahead while the scan has buffers to lend, and keeps no more pictures than before once it needs them', async () => {
  const { s, ahead, at, sent, returned, workers } = setup()
  const frames = planeWindow(1, 8)
  ahead.advance(0, frames)
  // Four slots per worker beyond its own two hold both groups.
  await vi.waitFor(() => expect(sent).toHaveLength(12))
  expect([...sent].sort((a, b) => a - b)).toEqual(Array.from({ length: 12 }, (_, i) => i))
  expect(returned).toHaveBeenCalledTimes(8)
  const { r, a, b } = at(0)
  await r.range(a, b, async (n, bytes, _row, _kind, owner) => { frames.put(n, bytes, owner) })
  r.close()
  // Four pictures paid off the first loan. Two got replacements.
  expect(returned).toHaveBeenCalledTimes(10)
  frames.advance(6)
  ahead.advance(6, frames)
  await vi.waitFor(() => expect(sent).toHaveLength(16))
  expect(returned).toHaveBeenCalledTimes(12)
  ahead.advance(16, frames)
  for (const w of workers) expect(w.terminate).toHaveBeenCalledOnce()
  // With the decoders gone, all the buffers can be lent again.
  expect(frames.lend({ loan: 0 })).toHaveLength(8)
  expect(s.groups).toHaveLength(3)
  ahead.close()
})

it('keeps the room a short group cannot use available for a second read', async () => {
  const { ahead, sent, returned } = setup()
  const frames = planeWindow(1, 36)
  ahead.advance(0, frames)
  ahead.advance(0, frames)
  await vi.waitFor(() => expect(sent).toHaveLength(12))
  expect(returned).toHaveBeenCalledTimes(8)
  expect(frames.lend({ loan: 0 })).toHaveLength(28)
  ahead.close()
})

it.for([
  { width: 320, height: 240, ten: false, slots: 32 },
  { width: 1920, height: 1080, ten: false, slots: 32 },
  { width: 1920, height: 1080, ten: true, slots: 16 },
  { width: 1921, height: 1080, ten: true, slots: 15 },
  { width: 3840, height: 2160, ten: true, slots: 4 },
  { width: 7680, height: 4320, ten: true, slots: 1 },
])('lends only enough to finish a group at $width x $height, ten bit $ten', ({ width, height, ten, slots }) => {
  const depth = ten ? 10 : 8
  const s = windowOf({ ...track, depth, config: { ...track.config, codedWidth: width, codedHeight: height } }, 0)
  expect(decoderSlots({ width, height }, depth)).toBe(slots)
  const order = [slots, slots + 1, slots + 60]
  let n = 0
  for (const length of order) append(s, Array.from({ length }, (_, i) => sample(n++, !i)))
  append(s, [], true)
  const counts: number[] = []
  const spawn = () => {
    const i = counts.push(0) - 1
    return {
      terminate() {},
      postMessage(m: Command) { if (m.type === 'return') counts[i]!++ },
    } as unknown as Worker
  }
  const frames = planeWindow(4, 4 * 96)
  const ahead = decodeAhead(s, spawn, 2)
  try {
    ahead.advance(0, frames)
    expect(counts).toEqual([0, 1])
    ahead.advance(slots, frames)
    expect(counts).toEqual([0, 1, 32])
    ahead.advance(n, frames)
    expect(frames.lend({ loan: 0 })).toHaveLength(32)
  } finally { ahead.close() }
})

it('closes the decoders without work, and starts others for the next group', async () => {
  const { ahead, at, workers } = setup()
  const frames = planeWindow(1, 8)
  ahead.advance(0, frames)
  const { r, a, b } = at(0)
  await r.range(a, b, async () => {})
  r.close()
  // The first decoder goes on to the third group, and the second one has the group in between.
  ahead.advance(6, frames)
  ahead.rest(frames)
  expect(workers.map((w) => w.terminate.mock.calls.length)).toEqual([0, 0])
  const second = at(1)
  await second.r.range(second.a, second.b, async () => {})
  second.r.close()
  ahead.advance(12, frames)
  ahead.rest(frames)
  expect(workers.map((w) => w.terminate.mock.calls.length)).toEqual([0, 1])
  ahead.close()
})

it('does not pool a decoder whose last replacement is still with the consumer', async () => {
  const { ahead, at, workers, returned } = setup()
  const entered = Promise.withResolvers<void>()
  const release = Promise.withResolvers<void>()
  ahead.advance(0)
  const { r, a, b } = at(0)
  const pending = r.range(a, b, async (n, _bytes, _row, _kind, slot) => {
    if (n !== b) return
    slot!.data = new Uint8Array(1)
    entered.resolve()
    await release.promise
  })
  try {
    await entered.promise
    expect(returned).toHaveBeenCalledTimes(5)
    ahead.advance(6)
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
    expect(workers[0]!.terminate).toHaveBeenCalledOnce()
    expect(workers).toHaveLength(3)
  } finally {
    release.resolve()
    ahead.close()
  }
})

it('drops skipped input and rejects an interrupted or out-of-order read', async () => {
  const { ahead, at, workers } = setup()
  ahead.advance(0)
  ahead.advance(6)
  expect(workers[0]!.terminate).toHaveBeenCalledOnce()
  const { r, a, b } = at(1)
  await expect(r.range(a + 1, b, async () => {})).rejects.toThrow(/order/)
  const pending = r.range(a, b, async () => {})
  ahead.close()
  await expect(pending).rejects.toMatchObject({ name: 'AbortError' })
  ahead.close()
  expect(workers.every((w) => w.terminate.mock.calls.length === 1)).toBe(true)
})

it('can use the direct decoder if the browser cannot start nested workers', () => {
  const s = init()
  const start = vi.fn(() => { throw new Error('blocked') })
  const ahead = decodeAhead(s, start, 2)
  ahead.advance(0)
  expect(ahead.forGroup(s.groups[0]!)).toBeUndefined()
  ahead.advance(6)
  expect(start).toHaveBeenCalledOnce()
  ahead.close()
})

it('transfers an exact packed copy to each decoder without detaching packets shared across an open group', () => {
  const s = init()
  const samples = s.groups.flatMap((g) => g.samples)
  for (const p of samples) p.data = Uint8Array.of(99, p.n, 17, 29, 88).subarray(1, 2 + p.n % 3)
  const before = samples.map((p) => [...p.data])
  const jobs: { job: Job, buffers: Transferable[], detached: boolean }[] = []
  const spawn = () => ({
    terminate() {},
    postMessage(message: Command, buffers: Transferable[] = []) {
      const copy = structuredClone(message, { transfer: buffers })
      if (message.type !== 'decode' || copy.type !== 'decode') return
      const detached = message.index.buffer.byteLength === 0
      jobs.push({ job: copy, buffers, detached })
    },
  }) as unknown as Worker
  const ahead = decodeAhead(s, spawn, 2)
  try {
    ahead.advance(6)
    expect(jobs).toHaveLength(2)
    for (const [i, { job, buffers, detached }] of jobs.entries()) {
      const required = samples.slice(6, i === 0 ? 12 : 16)
      expect(buffers).toHaveLength(1)
      expect(detached).toBe(true)
      verifyPackets(job, required)
    }
    expect(samples.map((p) => [...p.data])).toEqual(before)
  } finally { ahead.close() }
})

it('packs large absolute picture numbers without narrowing them or including gaps in sliced packets', async () => {
  const { readers, spawn, jobs } = setup()
  const origin = 2 ** 42 + 17
  const data = Uint8Array.of(10, 11, 12, 88, 90, 13, 14, 15, 16)
  const packets = [0, 3, 1, 2].map((n, i) => ({
    n: origin + n, key: i === 0, data: data.subarray([0, 5, 2, 6][i]!, [2, 6, 3, 9][i]!),
  }))
  const view = displayReader(spawn, origin, packets, origin + 3, readers)({ config: track.config, units: [], data: vi.fn() }, {})
  try {
    const got: number[] = []
    await view.range(0, 3, async (_n, bytes) => { got.push(bytes[0]!) })
    verifyPackets(jobs[0]!, packets)
    expect(got).toEqual([10, 12, 14, 13])
    expect(data).toEqual(Uint8Array.of(10, 11, 12, 88, 90, 13, 14, 15, 16))
  } finally { view.close() }
})

it.for([-1, 1.5, NaN, Infinity, 2 ** 31])('rejects an invalid position before packing it into a word (%s)', (n) => {
  const packet = { n, key: true, data: Uint8Array.of(1) }
  expect(() => packetJob({ first: 0, last: 0, base: 0 }, [packet])).toThrow(/packet position/)
})

it.for([false, true])('sizes an open group by its own pictures and keeps outstanding loans, recycled %s', async (recycled) => {
  const { ahead, at, jobs, returned, workers } = setup()
  const frames = planeWindow(1, 36)
  try {
    if (recycled) {
      ahead.advance(0, frames)
      expect(returned).toHaveBeenCalledTimes(8)
      const { r, a, b } = at(0)
      // Returning all six slots leaves four on loan to this worker.
      await r.range(a, b, async () => {})
      r.close()
    }
    const before = returned.mock.calls.length
    ahead.advance(recycled ? 6 : 12, frames)
    const open = jobs.at(-1)!
    expect(open).toMatchObject({ first: 12, last: 15, base: 6 })
    expect(open.index).toHaveLength(2 * 10 + 1)
    // The open group needs just four pictures, plus no slots for its six dependencies.
    expect(returned.mock.calls.length - before).toBe(recycled ? 0 : 2)
    expect(workers).toHaveLength(recycled ? 2 : 1)
  } finally { ahead.close() }
})

it('lets the next group keep reading after a late close of its predecessor', async () => {
  const { ahead, at, workers, returned } = setup(1)
  const seen: number[] = []
  const take = async (n: number) => { seen.push(n) }
  try {
    ahead.advance(6)
    const first = at(1)
    await first.r.range(first.a, first.b, take)
    ahead.advance(12)
    const second = at(2)
    await second.r.range(second.a, second.a, take)
    first.r.close()
    await second.r.range(second.a + 1, second.b, take)
    second.r.close()
    expect(seen).toEqual(Array.from({ length: 10 }, (_, i) => i))
    expect(workers).toHaveLength(1)
    expect(returned).toHaveBeenCalledTimes(10)
  } finally { ahead.close() }
})
