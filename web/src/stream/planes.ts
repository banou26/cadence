import type { Feed, FrameReader, WritableFrame } from '../source/decode.ts'

import { keyIndex, readerLife } from '../source/decode.ts'
import { BT709 } from '../source/host.ts'

export type Pictures = (base: number) => NonNullable<Feed['planes']>
export type Retained = { pictures: Pictures, release: () => void }

const picturesOf = (a: number, b: number, get: (n: number) => Uint8Array | undefined, used?: (n: number) => void): Pictures =>
  (base) => (f, { gate }) => {
    const { keyBefore } = keyIndex(f)
    const { signal, abort, untilClosed } = readerLife()
    const range: FrameReader['range'] = async (first, last, take) => {
      signal.throwIfAborted()
      if (first > last || first + base < a || last + base > b) throw new Error('Read outside the checked shot.')
      for (let n = first; n <= last; n++) {
        const wait = gate?.()
        if (wait) await untilClosed(wait)
        signal.throwIfAborted()
        const bytes = get(n + base)
        if (!bytes) throw new Error('The checked picture expired.')
        await untilClosed(take(n, bytes, BT709, { native: true, format: 'I420', matrix: 'bt709', depth: f.depth }))
        used?.(n + base)
      }
      return { verdict: 'frames', rejected: [], failed: [], passes: 0, flushed: [] }
    }
    return { range, close: abort, keyBefore, untilClosed }
  }

/** The scan is the sole writer. Analysis borrows its pixels until the scan resumes. The display can
 * take complete shots for one forward read. Each picture counts against the same limit until uploaded. */
export const planeWindow = (frameBytes: number, budget = 640 * 1024 * 1024, limit = 120) => {
  const count = Math.min(limit, Math.floor(budget / frameBytes))
  if (count < 1) throw new Error('No room for a decoded picture.')
  const scan = Math.max(1, Math.min(12, Math.floor(count / 4)))
  const slots = new Map<number, Uint8Array<ArrayBuffer>>()
  const spare: Uint8Array<ArrayBuffer>[] = []
  let retained = 0
  const put = (n: number, bytes: Uint8Array, owner?: WritableFrame) => {
    if (bytes.length !== frameBytes) throw new Error('Unexpected size of a decoded picture.')
    if (owner && (owner.data !== bytes || bytes.buffer.byteLength !== frameBytes)) {
      throw new Error('Expected an exclusive frame buffer.')
    }
    let slot = slots.get(n)
    const oldest = slots.keys().next().value
    if (!slot && oldest !== undefined && slots.size + retained >= count) {
      slot = slots.get(oldest)
      slots.delete(oldest)
    }
    slot ??= spare.pop() ?? new Uint8Array(frameBytes)
    if (owner) {
      slots.set(n, owner.data)
      owner.data = slot
    } else {
      // A borrowed view into decoder memory must be copied before the next read.
      slot.set(bytes)
      slots.set(n, slot)
    }
  }
  const get = (n: number) => slots.get(n)
  const complete = (a: number, b: number) => {
    if (b < a || b - a + 1 > count) return false
    for (let n = a; n <= b; n++) if (!get(n)) return false
    return true
  }
  const source = (feed: Feed, base: number, a: number, b: number): Feed => {
    if (complete(a, b)) return { ...feed, planes: picturesOf(a, b, get)(base) }
    const decode = feed.planes
    if (!decode || !get(b)) return feed
    // A long portable shot needs the decoder only up to the first retained picture. The checks
    // read the entire shot several times and must see the same absolute frame numbers on every pass.
    let split = b
    while (split > a && get(split - 1)) split--
    const memory = picturesOf(split, b, get)(base)
    const planes: Feed['planes'] = (f, options) => {
      const prefix = decode(feed, options)
      const suffix = memory(f, options)
      const range: FrameReader['range'] = async (first, last, read, stages) => {
        if (first + base >= split) return suffix.range(first, last, read, stages)
        const got = await prefix.range(first, Math.min(last, split - base - 1), read, stages)
        if (got.verdict !== 'frames' || last + base < split) return got
        await suffix.range(split - base, last, read, stages)
        return got
      }
      return { ...prefix, range, close: () => { prefix.close(); suffix.close() } }
    }
    return { ...feed, planes }
  }
  const take = (a: number, b: number): Retained | undefined => {
    if (retained + b - a + 1 > count - scan || !complete(a, b)) return
    const frames = new Map<number, Uint8Array<ArrayBuffer>>()
    for (let n = a; n <= b; n++) {
      frames.set(n, get(n)!)
      slots.delete(n)
    }
    retained += frames.size
    // Display reads are monotone. A seek can skip a prefix before the first read.
    let next = a
    const used = (through: number) => {
      while (next <= through) {
        if (spare.length < scan) spare.push(frames.get(next)!)
        frames.delete(next++)
        retained--
      }
    }
    return {
      pictures: picturesOf(a, b, (n) => frames.get(n), used),
      release: () => {
        next = b + 1
        retained -= frames.size
        frames.clear()
      },
    }
  }
  // Reuse finished pictures before allocating. A retained picture stays outside this pool until display reads it.
  const advance = (first: number) => {
    for (const [n, bytes] of slots) if (n < first) {
      slots.delete(n)
      spare.push(bytes)
    }
  }
  const trim = () => { if (spare.length > scan) spare.length = scan }
  const clear = () => { slots.clear(); spare.length = 0 }
  return { put, source, take, advance, trim, clear }
}
