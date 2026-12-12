import type { Feed, FrameReader } from '../source/decode.ts'

import { keyIndex, readerLife } from '../source/decode.ts'
import { BT709 } from '../source/host.ts'

export type Pictures = (base: number) => NonNullable<Feed['planes']>

const picturesOf = (a: number, b: number, get: (n: number) => Uint8Array | undefined): Pictures =>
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
      }
      return { verdict: 'frames', rejected: [], failed: [], passes: 0, flushed: [] }
    }
    return { range, close: abort, keyBefore, untilClosed }
  }

/** The scan is the sole writer. Analysis borrows its pixels until the scan resumes. A portable decoder
 * can also give one complete shot to the renderer, removing those slots before writing any more pixels. */
export const planeWindow = (frameBytes: number, budget = 640 * 1024 * 1024) => {
  const count = Math.min(120, Math.floor(budget / frameBytes))
  if (count < 1) throw new Error('No room for a decoded picture.')
  const slots: ({ n: number, data: Uint8Array } | undefined)[] = []
  const put = (n: number, bytes: Uint8Array) => {
    if (bytes.length !== frameBytes) throw new Error('Unexpected size of a decoded picture.')
    const i = n % count
    const slot = slots[i] ??= { n, data: new Uint8Array(frameBytes) }
    slot.data.set(bytes)
    slot.n = n
  }
  const get = (n: number) => {
    const slot = slots[n % count]
    return slot?.n === n ? slot.data : undefined
  }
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
  const take = (a: number, b: number) => {
    if (!complete(a, b)) return
    const frames = Array.from({ length: b - a + 1 }, (_, i) => get(a + i)!)
    for (let n = a; n <= b; n++) slots[n % count] = undefined
    return picturesOf(a, b, (n) => frames[n - a])
  }
  return { put, source, take }
}
