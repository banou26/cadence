import type { Borrower, Feed, FrameReader, Read, WritableFrame } from '../source/decode.ts'

import { readerLife } from '../source/decode.ts'
import { BT709 } from '../source/host.ts'

export type Pictures = (base: number, before?: (last: number) => Feed['planes']) => NonNullable<Feed['planes']>
/** A whole display claim can supply every drawing without opening a decoder for a missing prefix. */
export type Retained = { pictures: Pictures, release: () => void, whole?: boolean }
export type Claim = () => Retained | undefined

const picturesOf = (a: number, b: number, get: (n: number) => Uint8Array | undefined, used?: (n: number) => void, split = a): Pictures =>
  (base, before) => (f, options) => {
    const { signal, abort, untilClosed } = readerLife()
    let prefix: FrameReader | undefined
    const closePrefix = () => { prefix?.close(); prefix = undefined }
    const range: FrameReader['range'] = async (first, last, take, stages) => {
      signal.throwIfAborted()
      if (first > last || first + base < a || last + base > b) throw new Error('Read outside the checked shot.')
      let got: Read | undefined
      if (first + base < split) {
        if (!get(split)) throw new Error('The checked picture expired.')
        prefix ??= before?.(split - 1)?.(f, options)
        if (!prefix) throw new Error('Missing decoder for the start of the checked shot.')
        got = await untilClosed(prefix.range(first, Math.min(last, split - base - 1), take, stages))
        if (got.verdict !== 'frames' || last + base < split) return got
        first = split - base
      }
      // Only the display reads forwards. Its decoder can retire at the first cached picture.
      if (used && prefix) closePrefix()
      for (let n = first; n <= last; n++) {
        const wait = options.gate?.()
        if (wait) await untilClosed(wait)
        signal.throwIfAborted()
        const bytes = get(n + base)
        if (!bytes) throw new Error('The checked picture expired.')
        await untilClosed(take(n, bytes, BT709, { native: true, format: 'I420', matrix: 'bt709', depth: f.depth }))
        used?.(n + base)
      }
      return got ?? { verdict: 'frames', rejected: [], failed: [], passes: 0, flushed: [] }
    }
    const buffered = (n: number) => {
      const i = n + base
      if (!used || options.gate || signal.aborted || i < a || i > b) return false
      return i < split ? !!get(split) && !!prefix?.buffered?.(n) : !!get(i)
    }
    return { range, close: () => { abort(); closePrefix() }, untilClosed, buffered }
  }

// A decoder has at most 32 buffers on loan, and no more than this. In a simulation twice as many read 8% faster.
const LOAN = 192 * 1024 * 1024

/** The scan is the sole writer. Analysis borrows its pixels until the scan resumes. The display can
 * take verified pictures for one forward read. Only active work can use slots above the idle limit. */
export const planeWindow = (frameBytes: number, budget = 640 * 1024 * 1024, idle = 120, active = idle) => {
  const count = Math.min(active, Math.floor(budget / frameBytes))
  if (count < 1) throw new Error('No room for a decoded picture.')
  const scan = Math.max(1, Math.min(12, Math.floor(count / 4)))
  const loan = Math.min(32, Math.floor(LOAN / frameBytes))
  const slots = new Map<number, Uint8Array<ArrayBuffer>>()
  const spare: Uint8Array<ArrayBuffer>[] = []
  // A complete retry sits at the bottom of the spare stack. No slot
  // is pinned. Invalidate before the first overwrite, even if refilled.
  let recent: { first: number, end: number } | undefined
  const reuse = () => {
    if (recent && spare.length === recent.end - recent.first) recent = undefined
    return spare.pop()
  }
  // A second look ends before the next scan. Charge its pictures to the
  // window, but leave the display's two-batch reserve based on lasting claims.
  let retained = 0, lent = 0, temporary = 0
  const available = () => count - slots.size - retained - lent - temporary
  const room = (pictures = 1) => pictures <= available()
  /** Give a decoder buffers that no shot needs, besides those of its own. It pays them back as the room here runs out,
   * each with a picture that takes no buffer in exchange. */
  const lend = (decoder: Borrower, need = loan) => {
    const out: Uint8Array<ArrayBuffer>[] = []
    for (; decoder.loan < Math.min(loan, need) && room(); decoder.loan++, lent++) out.push(reuse() ?? new Uint8Array(frameBytes))
    return out
  }
  /** This decoder is gone, and the buffers with it. */
  const lost = (decoder: Borrower) => {
    lent -= decoder.loan
    decoder.loan = 0
  }
  let offered: { first: number, end: number } | undefined
  const overlaps = (first: number, last = first) => offered && first < offered.end && last >= offered.first
  const discardOffer = () => {
    if (!offered) return
    for (let n = offered.first; n < offered.end; n++) {
      const bytes = slots.get(n)
      if (bytes) {
        slots.delete(n)
        spare.push(bytes)
      }
    }
    offered = undefined
  }
  const capture = (bytes: Uint8Array, owner?: WritableFrame, recycled?: Uint8Array<ArrayBuffer>) => {
    if (bytes.length !== frameBytes) throw new Error('Unexpected size of a decoded picture.')
    if (owner && (owner.data !== bytes || bytes.buffer.byteLength !== frameBytes)) {
      throw new Error('Expected an exclusive frame buffer.')
    }
    const free = recycled ?? reuse()
    const repaid = !free && !room() && owner?.decoder?.loan ? owner.decoder : undefined
    if (repaid) {
      repaid.loan--
      lent--
    }
    const slot = free ?? new Uint8Array(repaid ? 0 : frameBytes)
    if (owner) {
      const picture = owner.data
      owner.data = slot
      return picture
    }
    // A borrowed view into decoder memory must be copied before the next read.
    slot.set(bytes)
    return slot
  }
  const put = (n: number, bytes: Uint8Array, owner?: WritableFrame) => {
    // A restored prefix can be newer in map order than the next shot.
    // Recycle the entire offer before evicting any other picture.
    if (offered && (overlaps(n) || (!slots.has(n) && slots.size + retained >= count))) discardOffer()
    let slot = slots.get(n)
    const oldest = slots.keys().next().value
    const evict = !slot && oldest !== undefined && slots.size + retained >= count
    if (evict) slot = slots.get(oldest)
    const picture = capture(bytes, owner, slot)
    if (evict) slots.delete(oldest)
    slots.set(n, picture)
  }
  const get = (n: number) => slots.get(n)
  const displayFrom = (first: number, last: number) => Math.max(first, last + 1 - (count - scan - retained))
  // A second look runs between scans. It can borrow unused slots, never
  // the open shot's pictures, a display offer or a decoder's loan.
  const revisit = (a: number, b: number, partial = false) => {
    const first = Math.max(a, b + 1 - available())
    if (first > b || (!partial && first > a)) return
    const cached = first === a && recent?.first === a && recent.end === b + 1
    const frames = cached ? spare.splice(0, b - a + 1) : []
    if (cached) {
      recent = undefined
      temporary += frames.length
    }
    let next = a + frames.length
    const put = (n: number, bytes: Uint8Array, owner?: WritableFrame) => {
      if (n !== next || n > b || !room()) throw new Error('Unexpected picture on a second look.')
      next++
      if (n < first) return
      frames.push(capture(bytes, owner))
      temporary++
    }
    const source = (feed: Feed, base: number): Feed => {
      if (frames.length !== b - first + 1) throw new Error('Incomplete pictures on a second look.')
      const get = (n: number) => frames[n - first]
      const planes = picturesOf(a, b, get, undefined, first)(base, () => feed.planes)
      return { ...feed, holds: (n, bytes) => get(n + base) === bytes, planes }
    }
    const release = () => {
      temporary -= frames.length
      while (frames.length && spare.length < scan) spare.push(frames.pop()!)
      frames.length = 0
    }
    const take = (tail = false): Retained | undefined => {
      const from = displayFrom(first, b)
      if (frames.length !== b - first + 1 || from > b || (!tail && from > a)) return
      const pictures = new Map<number, Uint8Array<ArrayBuffer>>()
      for (let n = from; n <= b; n++) pictures.set(n, frames[n - first]!)
      temporary -= frames.length
      frames.length = 0
      return display(from, b, pictures, a)
    }
    return { put, source, release, take, cached }
  }
  const complete = (a: number, b: number) => {
    if (b < a || b - a + 1 > count) return false
    for (let n = a; n <= b; n++) if (!get(n)) return false
    return true
  }
  const source = (feed: Feed, base: number, a: number, b: number): Feed => {
    const holds = (n: number, bytes: Uint8Array) => get(n + base) === bytes
    if (complete(a, b)) return { ...feed, holds, planes: picturesOf(a, b, get)(base) }
    const decode = feed.planes
    if (!decode || !get(b)) return feed
    // The renderer may have returned enough slots during motion search to fit the whole shot.
    // Never evict its verified suffix or the next shot's lookahead to restore a missing prefix.
    let split = b
    while (split > a && get(split - 1)) split--
    const memory = picturesOf(a, b, get)(base)
    let refill = false
    const planes: Feed['planes'] = (f, options) => {
      if (split === a) return memory(f, options)
      const prefix = decode(feed, options)
      const suffix = memory(f, options)
      const range: FrameReader['range'] = async (first, last, read, stages) => {
        if (first + base >= split) return suffix.range(first, last, read, stages)
        const boundary = split - base
        const pending = new Map<number, Uint8Array<ArrayBuffer>>()
        const got = await prefix.range(first, Math.min(last, boundary - 1), async (n, bytes, row, kind, owner) => {
          // Display can finish uploads while the decoder works from the preceding key.
          refill ||= room(split - a)
          if (!refill) return read(n, bytes, row, kind, owner)
          await read(n, bytes, row, kind)
          const i = n + base
          if (i >= a && i < split && !get(i) && room(pending.size + 1)) {
            pending.set(i, capture(bytes, owner))
          }
        }, stages)
        if (got.verdict !== 'frames') return got
        if (last >= boundary) await suffix.range(boundary, last, read, stages)
        // A retry can deliver frames out of order. Publish only a successful range,
        // then extend the suffix for subsequent reads, never for the one in progress.
        for (const [i, bytes] of pending) {
          if (overlaps(i)) discardOffer()
          slots.set(i, bytes)
        }
        while (split > a && get(split - 1)) split--
        return got
      }
      return { ...prefix, range, close: () => { prefix.close(); suffix.close() } }
    }
    return { ...feed, holds, planes }
  }
  const canTake = (a: number, b: number, limit = count) => retained + b - a + 1 <= limit - scan && complete(a, b)
  const take = (a: number, b: number, partial = false): Retained | undefined => {
    const first = partial ? displayFrom(a, b) : a
    if (!canTake(first, b)) return
    const frames = new Map<number, Uint8Array<ArrayBuffer>>()
    for (let n = first; n <= b; n++) {
      frames.set(n, get(n)!)
      slots.delete(n)
    }
    if (overlaps(first, b)) discardOffer()
    return display(first, b, frames, a)
  }
  const display = (a: number, b: number, frames: Map<number, Uint8Array<ArrayBuffer>>, origin = a): Retained => {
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
      pictures: picturesOf(origin, b, (n) => frames.get(n), used, a),
      whole: a === origin,
      release: () => {
        next = b + 1
        retained -= frames.size
        frames.clear()
      },
    }
  }
  // On a visible pause, leave one pan in the scan slots. New pictures
  // can still evict it. Take ownership only when the display needs it.
  const offer = (first: number, last: number): Claim | undefined => {
    if (!canTake(first, last, Math.min(idle, count))) return
    const shot = { first, end: last + 1 }
    offered = shot
    return () => {
      if (offered !== shot) return
      const pixels = take(first, last)
      if (!pixels) discardOffer()
      return pixels
    }
  }
  // Reuse finished pictures before allocating, as far as the limit goes. A retained picture stays outside this pool until display reads it.
  const advance = (first: number, again?: number) => {
    if (offered?.end !== first) offered = undefined
    const keepFrom = offered?.first ?? first
    if (!offered && again !== undefined && again < first) {
      // The cut batch can already contain the next shot's first pictures.
      // Let those replace older spares when the complete shot fits.
      const older = idle - (first - again)
      if (older >= 0 && spare.length > older && complete(again, first - 1)) spare.length = older
    }
    const at = spare.length
    let next = again
    for (const [n, bytes] of slots) if (n < keepFrom) {
      slots.delete(n)
      if (spare.length < idle && room(spare.length + 1)) {
        next = next === n ? n + 1 : undefined
        spare.push(bytes)
      }
    }
    recent = again !== undefined && again < first && next === first ? { first: again, end: first } : undefined
    if (recent && at) spare.unshift(...spare.splice(at))
  }
  /** Give back finished buffers beyond one scan batch, leaving an offered pan in place. */
  const trimSpare = () => {
    recent = undefined
    if (spare.length > scan) spare.length = scan
  }
  const trim = () => {
    discardOffer()
    trimSpare()
  }
  const clear = () => { offered = undefined; recent = undefined; slots.clear(); spare.length = 0 }
  return { put, source, has: (n: number) => slots.has(n), complete, take, offer, advance, trim, trimSpare, clear, lend, lost, revisit }
}
