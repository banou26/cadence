import type { Feed, FrameReader } from '../source/decode.ts'

import { keyIndex, readerLife } from '../source/decode.ts'
import { BT709 } from '../source/host.ts'

/** Reuse the portable decoder's checked planes during a shot's synchronous analysis. The scan is the sole
 * writer and waits for that analysis before advancing. The display always has an independent reader. */
export const planeWindow = (frameBytes: number, budget = 640 * 1024 * 1024) => {
  const count = Math.min(120, Math.floor(budget / frameBytes))
  if (count < 1) throw new Error('No room for a decoded picture.')
  const slots: { n: number, data: Uint8Array }[] = []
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
  const source = (feed: Feed, base: number, a: number, b: number): Feed => {
    if (b - a + 1 > count) return feed
    for (let n = a; n <= b; n++) if (!get(n)) return feed
    const planes: Feed['planes'] = (f, { gate }) => {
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
    return { ...feed, planes }
  }
  return { put, source }
}
