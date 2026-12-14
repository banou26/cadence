import type { Feed, FrameReader } from '../source/decode.ts'
import type { Group, Window } from './window.ts'

import { keyIndex, readerLife } from '../source/decode.ts'
import { BT709 } from '../source/host.ts'
import { ready } from './window.ts'

type Packet = { n: number, key: boolean, data: Uint8Array<ArrayBuffer> }
type Readers = NonNullable<Feed['planes']>
type Frame = { type: 'frame', n: number, data: Uint8Array<ArrayBuffer> }
export type Decoded = Frame | { type: 'error', reason: string }
export type Command =
  | { type: 'decode', first: number, last: number, base: number, packets: Packet[] }
  | { type: 'return', data: Uint8Array<ArrayBuffer> }

/** The decoder side of a worker. A picture consumes one slot until the scan returns its buffer.
 * A job covers a complete group, so the portable decoder can drain its own reordered pictures. */
export const decodeGroup = (readers: Readers, send: (m: Decoded, transfer: Transferable[]) => void, limit: number) => {
  const spare: Uint8Array<ArrayBuffer>[] = []
  let wake: (() => void) | undefined
  let slots = limit
  const decode = async ({ first, last, base, packets }: Extract<Command, { type: 'decode' }>) => {
    const feed: Feed = {
      config: { codec: '' }, units: packets.map(({ n, key }) => ({ n: n - base, key })),
      data: async (i) => packets[i]!.data,
    }
    const reader = readers(feed, {})
    try {
      const result = await reader.range(first - base, last - base, async (n, bytes) => {
        if (!slots && !spare.length) await new Promise<void>((resolve) => { wake = resolve })
        if (!spare.length) slots--
        const data = spare.pop() ?? new Uint8Array(bytes.length)
        data.set(bytes)
        send({ type: 'frame', n: n + base, data }, [data.buffer])
      })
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

const jobFor = (worker: Worker, group: Group, previous?: Group) => {
  const { signal, abort, untilClosed } = readerLife()
  const { first, last } = group
  const base = previous?.first ?? first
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
    queue.push(data)
    notify()
  }
  worker.onerror = worker.onmessageerror = () => fail('The background video decoder could not run.')
  const packets = previous ? previous.samples.concat(group.samples) : group.samples
  worker.postMessage({ type: 'decode', first, last, base, packets } satisfies Command)
  const reader: Readers = (feed, { gate }) => {
    const { keyBefore } = keyIndex(feed)
    const range: FrameReader['range'] = async (a, b, take) => {
      signal.throwIfAborted()
      if (a + base !== next || b + base > last || b < a) throw new Error('The cut scan must read in order.')
      for (let i = a; i <= b; i++) {
        const pause = gate?.()
        if (pause) await untilClosed(pause)
        if (!failed && !queue.length) await untilClosed(new Promise<void>((resolve) => { wake = resolve }))
        signal.throwIfAborted()
        if (failed) throw failed
        const frame = queue.shift()!
        next++
        await untilClosed(take(i, frame.data, BT709, { native: true, format: 'I420', matrix: 'bt709', depth: feed.depth }, frame))
        const { data } = frame
        worker.postMessage({ type: 'return', data } satisfies Command, [data.buffer])
        returned++
      }
      return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
    }
    return { range, keyBefore, untilClosed, close: abort }
  }
  // An interrupted final consumer may have taken its picture without returning a slot.
  return { reader, worker, abort, finished: () => returned === last - first + 1 && !failed }
}

/** Prepare at most two closed groups while the scan checks the previous shot. Cloning compressed packets
 * keeps the window usable for seeks and rendering. A skipped group abandons its worker and every wait. */
export const decodeAhead = (s: Window, spawn: () => Worker, count: number) => {
  const pool: Worker[] = []
  const jobs = new Map<Group, ReturnType<typeof jobFor>>()
  let disabled = false
  const advance = (next: number) => {
    for (const [group, job] of jobs) {
      if (group.first >= next && s.groups.includes(group)) continue
      job.abort()
      if (job.finished()) pool.push(job.worker)
      else job.worker.terminate()
      jobs.delete(group)
    }
    if (disabled) return
    for (const [i, group] of s.groups.entries()) {
      if (jobs.size >= count || !ready(s, group)) break
      if (group.first < next || jobs.has(group)) continue
      const leading = group.samples[0]!.n > group.first
      if (leading && !i) continue
      let worker: Worker | undefined
      try {
        worker = pool.pop() ?? spawn()
        jobs.set(group, jobFor(worker, group, leading ? s.groups[i - 1] : undefined))
      } catch {
        worker?.terminate()
        disabled = true
        break
      }
    }
  }
  const close = () => {
    disabled = true
    for (const job of jobs.values()) { job.abort(); job.worker.terminate() }
    jobs.clear()
    for (const worker of pool.splice(0)) worker.terminate()
  }
  return { advance, close, forGroup: (g: Group) => jobs.get(g)?.reader }
}
