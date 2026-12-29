import type { Borrower, Feed, FrameReader, WritableFrame } from '../source/decode.ts'
import type { packetReaders } from './decoder.ts'
import type { planeWindow } from './planes.ts'
import type { Group, Window } from './window.ts'

import { readerLife } from '../source/decode.ts'
import { BT709 } from '../source/host.ts'
import { ready } from './window.ts'

type Packet = { n: number, key: boolean, data: Uint8Array<ArrayBuffer> }
type Readers = NonNullable<Feed['planes']>
type Frame = WritableFrame & { type: 'frame', n: number }
type Decoder = Borrower & { worker: Worker }
type Loans = Pick<ReturnType<typeof planeWindow>, 'lend' | 'lost'>
export type Decoded = Frame | { type: 'error', reason: string }
export type Command =
  | { type: 'decode', first: number, last: number, base: number, packets: Packet[] }
  | { type: 'return', data: Uint8Array<ArrayBuffer> }

/** The decoder side of a worker. A picture consumes one slot until the scan returns its buffer.
 * A job covers a complete group, so the portable decoder can drain its own reordered pictures. */
export const decodeGroup = (readers: ReturnType<typeof packetReaders>, send: (m: Decoded, transfer: Transferable[]) => void, limit: number) => {
  const spare: Uint8Array<ArrayBuffer>[] = []
  let wake: (() => void) | undefined
  let slots = limit
  const decode = async ({ first, last, base, packets }: Extract<Command, { type: 'decode' }>) => {
    const feed: Feed = {
      config: { codec: '' }, units: packets.map(({ n, key }) => ({ n: n - base, key })),
      data: async (i) => packets[i]!.data,
    }
    const deliver = async (n: number, bytes: Uint8Array, u?: Uint8Array, v?: Uint8Array) => {
      if (!slots && !spare.length) await new Promise<void>((resolve) => { wake = resolve })
      if (!spare.length) slots--
      const data = spare.pop() ?? new Uint8Array(bytes.length + (u?.length ?? 0) + (v?.length ?? 0))
      data.set(bytes)
      if (u && v) {
        data.set(u, bytes.length)
        data.set(v, bytes.length + u.length)
      }
      send({ type: 'frame', n: n + base, data }, [data.buffer])
    }
    const reader = readers(feed, { separate: deliver })
    try {
      const result = await reader.range(first - base, last - base, (n, bytes) => deliver(n, bytes))
      if (result.verdict !== 'frames') throw new Error('Incomplete portable decode.')
    } finally {
      reader.close()
    }
  }
  return (m: Command) => {
    if (m.type === 'return') {
      spare.push(m.data)
      wake?.()
      wake = undefined
    } else {
      void decode(m).catch((e: unknown) => send({ type: 'error', reason: e instanceof Error ? e.message : 'Video decode failed.' }, []))
    }
  }
}

const jobFor = (decoder: Decoder, request: Extract<Command, { type: 'decode' }>, display = false) => {
  const { worker } = decoder
  const { signal, abort, untilClosed } = readerLife()
  const { first, last, base } = request
  const queue: Frame[] = []
  let wake: (() => void) | undefined
  let failed: Error | undefined
  let next = first, returned = 0
  const notify = () => {
    wake?.()
    wake = undefined
  }
  const fail = (message: string) => { failed = new Error(message); notify() }
  worker.onmessage = ({ data }: MessageEvent<Decoded>) => {
    if (data.type === 'error') return fail(data.reason)
    if (data.n !== next + queue.length || data.n > last) return fail('Unexpected decoded frame.')
    queue.push({ ...data, decoder })
    notify()
  }
  worker.onerror = worker.onmessageerror = () => fail('The background video decoder could not run.')
  let from = 0, input = request.packets
  if (display) {
    // Complete groups cover the same indices in decode and presentation
    // order. A leading picture needs the preceding group's key.
    from = first - base
    while (from > 0 && (!input[from]!.key || input[from]!.n > first)) from--
    let end = last + 1 - base
    while (end < input.length && !input[end]!.key) end++
    if (from || end < input.length) input = input.slice(from, end)
  }
  // The window keeps the original packets. Transfer their payload once
  // so the recipient can read every packet as a view of the same buffer.
  const packed = new Uint8Array(input.reduce((n, p) => n + p.data.byteLength, 0))
  let offset = 0
  const packets = input.map(({ n, key, data }) => {
    const copy = new Uint8Array(packed.buffer, offset, data.byteLength)
    copy.set(data)
    offset += data.byteLength
    return { n, key, data: copy }
  })
  worker.postMessage({ ...request, base: base + from, packets }, [packed.buffer])
  const reader: Readers = (feed, { gate }) => {
    const range: FrameReader['range'] = async (a, b, take) => {
      signal.throwIfAborted()
      if (a + base < next || (!display && a + base !== next) || b + base > last || b < a) throw new Error('Video pictures must be read in order.')
      for (let i = next - base; i <= b; i++) {
        const pause = gate?.()
        if (pause) await untilClosed(pause)
        if (!failed && !queue.length) {
          await untilClosed(new Promise<void>((resolve) => { wake = resolve }))
          signal.throwIfAborted()
          const display = !failed && gate?.()
          if (display) await untilClosed(display)
        }
        signal.throwIfAborted()
        if (failed) throw failed
        const frame = queue.shift()!
        next++
        if (i >= a) await untilClosed(take(i, frame.data, BT709, { native: true, format: 'I420', matrix: 'bt709', depth: feed.depth }, frame))
        const { data } = frame
        if (data.length) worker.postMessage({ type: 'return', data } satisfies Command, [data.buffer])
        returned++
      }
      return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
    }
    const buffered = (n: number) => display && !gate && !signal.aborted && !failed && queue[0]?.n === n + base
    return { range, untilClosed, close: abort, buffered }
  }
  // An interrupted final consumer may have taken its picture without returning a slot.
  return { reader, decoder, abort, finished: () => returned === last - first + 1 && !failed }
}

/** Overlap a large portable decode with drawing. Start at the first requested picture.
 * A forward jump recycles each unused slot. Closing abandons the job and all its waits. */
export const displayReader = (spawn: () => Worker, base: number, packets: Packet[], last: number, fallback: Readers): Readers =>
  (feed, options) => {
    const { signal, abort, untilClosed } = readerLife()
    let worker: Worker | undefined, reader: FrameReader | undefined
    const range: FrameReader['range'] = async (a, b, take, t) => {
      signal.throwIfAborted()
      if (!reader) {
        try {
          worker = spawn()
          reader = jobFor({ worker, loan: 0 }, { type: 'decode', base, packets, first: a + base, last }, true).reader(feed, options)
        } catch {
          worker?.terminate()
          worker = undefined
          reader = fallback(feed, options)
        }
      }
      return reader.range(a, b, take, t)
    }
    const close = () => {
      if (signal.aborted) return
      abort()
      reader?.close()
      worker?.terminate()
    }
    const buffered = (n: number) => !signal.aborted && !!reader?.buffered?.(n)
    return { range, close, untilClosed, buffered }
  }

/** Prepare at most two closed groups while the scan checks the previous shot. Cloning compressed packets
 * keeps the window usable for seeks and rendering. A skipped group abandons its worker and every wait.
 * A key frame group is often longer than the pictures a worker may hold. So while the scan has buffers left, `loans`
 * lets the workers go on for longer. */
export const decodeAhead = (s: Window, spawn: () => Worker, count: number) => {
  const pool: Decoder[] = []
  const jobs = new Map<Group, ReturnType<typeof jobFor>>()
  let disabled = false
  const drop = (decoder: Decoder, loans?: Loans) => {
    decoder.worker.terminate()
    loans?.lost(decoder)
  }
  const advance = (next: number, loans?: Loans) => {
    for (const [group, job] of jobs) {
      if (group.first >= next && s.groups.includes(group)) continue
      job.abort()
      if (job.finished()) pool.push(job.decoder)
      else drop(job.decoder, loans)
      jobs.delete(group)
    }
    if (disabled) return
    for (const [i, group] of s.groups.entries()) {
      if (jobs.size >= count || !ready(s, group)) break
      if (group.first < next || jobs.has(group)) continue
      const leading = group.samples[0]!.n > group.first
      if (leading && !i) continue
      let decoder: Decoder | undefined
      try {
        decoder = pool.pop() ?? { worker: spawn(), loan: 0 }
        const previous = leading ? s.groups[i - 1] : undefined
        const packets = previous ? previous.samples.concat(group.samples) : group.samples
        jobs.set(group, jobFor(decoder, { type: 'decode', first: group.first, last: group.last,
          base: previous?.first ?? group.first, packets }))
      } catch {
        if (decoder) drop(decoder, loans)
        disabled = true
        break
      }
    }
    for (const { decoder } of jobs.values()) for (const data of loans?.lend(decoder) ?? []) {
      decoder.worker.postMessage({ type: 'return', data } satisfies Command, [data.buffer])
    }
  }
  /** Close the workers that have nothing to do, and with them their buffers. */
  const rest = (loans: Loans) => { for (const decoder of pool.splice(0)) drop(decoder, loans) }
  const close = () => {
    disabled = true
    for (const job of jobs.values()) { job.abort(); drop(job.decoder) }
    jobs.clear()
    for (const decoder of pool.splice(0)) drop(decoder)
  }
  return { advance, rest, close, forGroup: (g: Group) => jobs.get(g)?.reader }
}
