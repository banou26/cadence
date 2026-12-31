import type { Row } from './host.ts'

import comparison from './check.wasm?url&inline'
import { BT709, FRAME_BYTES, rowOf } from './host.ts'
import { i420Layout, REFERENCE, sourceSize, type Size } from './size.ts'

/** A unit of the stream as the demuxer gives it, in decode order: the frame it shows (its presentation time in source
 * frames) and whether it is a key frame. */
export type Unit = { n: number, key: boolean }

/** What the source takes from whoever demuxes: the decoder's configuration, every unit's frame and
 * key flag in decode order (a container's index; the frames run over 0 .. units.length - 1, each once), and a unit's
 * bytes on request. */
export type Feed = {
  config: VideoDecoderConfig, units: Unit[], data: (i: number) => Promise<BufferSource>
  /** Stable microsecond timestamps in decode order when a reader continues across packet windows. */
  stamps?: number[]
  /** When WebCodecs only supplies RGB, an optional decoder of the same packets can supply the original I420 planes. */
  planes?: (feed: Feed, options: ReadOptions) => FrameReader
  /** True only for a verified view that stays immutable until the current shot's analysis ends. */
  holds?: (n: number, bytes: Uint8Array) => boolean
  /** Ten-bit planar samples occupy one little-endian word each. Other sources use eight bits. */
  depth?: 8 | 10
}

/** How a frame is proven to be the picture its time names before it is handed on (web/NOTES.md, the frames).
 * `again`: the frame read whole is kept open until the decoder's next frame is out (or a flush has given every frame),
 * then read whole again, and the two reads must be equal to the byte. Here an earlier picture is handed over only to a
 * read made at once, and is the right one a moment later (every wrong frame provoked, decode1). `none` hands on what was
 * read (for measurements only). */
export type Check = 'again' | 'none'

export type ReadOptions = {
  /** Output grid for display-only reads. These reads cannot exchange buffers with the scan. */
  display?: Size
  /** Allow a private first read. The consumer can use it until its callback returns, never transfer it. */
  borrow?: boolean
  check?: Check
  /** For a sequential consumer, retry the rest of the requested range after a gap. */
  ordered?: boolean
  /** Allow the embedded SIMD check for two native I420 reads. */
  simd?: boolean
  /** decodes of a frame the check rejects before its range is given up */
  tries?: number
  /** a frame the decoder gives only while it is flushed: never handed on (`refuse`: the hardware H.264 decoder gave the
   * stream's last frames as pictures of the group before, the same to every read; decode1) or proven like any other */
  flushed?: 'refuse' | 'check'
  /** every whole read, with whether it is handed on, the check's own second read where it made one, and whether it was
   * refused for coming from a flush: for measurements against a ground truth */
  observe?: (n: number, rgba: Uint8Array, row: Row, passed: boolean, again?: Uint8Array, flushed?: boolean) => void | Promise<void>
  /** awaited before each whole read of a frame when it gives a promise (the analysis holds while playback is short); the
   * frame stays open meanwhile */
  gate?: () => Promise<void> | undefined
}

/** Where a range's time went, ms: waiting for the decoder, copyTo of whole frames, the check (the second read and the
 * comparison), the luma made on the card (the frame written and the pass submitted, and the range's work done at its
 * end), and the wall time; frames out of the decoder and whole reads. */
export type Stages = { decode: number, copy: number, check: number, luma: number, wall: number, frames: number, reads: number }

export const stages = (): Stages => ({ decode: 0, copy: 0, check: 0, luma: 0, wall: 0, frames: 0, reads: 0 })

/** What a range came to: `frames` (every frame of it passed the check and was handed to `take`) or `refused` (some
 * frame could not be had right within the tries: the frames handed to `take` must then be dropped, and the range is not
 * to be converted); the frames the check rejected (each decoded again) and those that failed every try; decoder passes. */
export type Read = { verdict: 'frames' | 'refused', rejected: number[], failed: number[], passes: number, flushed: number[] }

const RGBA = { format: 'RGBA', colorSpace: 'srgb' } as VideoFrameCopyToOptions

/** Bytes of the three tightly packed 8 bit planes at the size the converter reads. */
export const I420_BYTES = i420Layout(REFERENCE).bytes

let compiled: WebAssembly.Module | null | undefined

/** Check both packed reads including the last partial SIMD block. A scan
 * keeps its first read transferable, so it needs only a block of scratch
 * space beside the second read. Other readers can borrow both slots. */
export const planeCheck = (bytes = I420_BYTES, scan = false) => {
  if (compiled === null || !Number.isInteger(bytes) || bytes < 1 || bytes > 128 * 1024 * 1024) return
  try {
    if (!compiled) {
      const code = Uint8Array.from(atob(comparison.split(',')[1]!), (c) => c.charCodeAt(0))
      compiled = new WebAssembly.Module(code)
    }
    const { memory, same } = new WebAssembly.Instance(compiled).exports as {
      memory: WebAssembly.Memory, same: (offset: number, size: number) => number,
    }
    const stride = Math.ceil(bytes / 64) * 64
    const block = scan ? Math.min(stride, 1024 * 1024) : stride
    const pages = Math.ceil((block + stride) / 65536)
    if (pages > 1) memory.grow(pages - 1)
    const first = new Uint8Array(memory.buffer, 0, Math.min(block, bytes))
    const second = new Uint8Array(memory.buffer, block, bytes)
    return {
      first, second,
      matches: (data: Uint8Array) => {
        if (data.byteLength !== bytes) return false
        if (block === stride) {
          if (data !== first) first.set(data)
          return same(block, stride) === 1
        }
        for (let at = 0; at < bytes; at += block) {
          const part = data.subarray(at, at + block)
          first.set(part)
          const count = Math.min(block, stride - at)
          // Only the second slot still has zero padding after the first block.
          if (part.length < count) first.fill(0, part.length, count)
          if (!same(block + at, count)) return false
        }
        return true
      },
    }
  } catch {
    compiled = null
    return
  }
}

const sdr = (tag?: string | null) => tag === 'bt709' || tag === 'smpte170m' || tag === 'bt470bg'

const nativeCopy = (config: VideoDecoderConfig) => {
  const { width, height } = sourceSize(config)
  const { u, v, stride, bytes } = i420Layout({ width, height })
  const planes = [{ offset: 0, stride: width }, { offset: u, stride }, { offset: v, stride }]
  const copy = async (frame: VideoFrame, data: Uint8Array<ArrayBuffer>) => {
    const { matrix, fullRange, transfer, primaries } = frame.colorSpace
    if (frame.format !== 'I420' || !sdr(matrix) || fullRange !== false ||
      (transfer != null && !sdr(transfer)) || (primaries != null && !sdr(primaries)) ||
      frame.visibleRect?.width !== width || frame.visibleRect.height !== height ||
      (frame.displayWidth !== width || frame.displayHeight !== height) &&
      (!config.displayAspectWidth || !config.displayAspectHeight ||
        Math.abs(frame.displayWidth - frame.displayHeight * config.displayAspectWidth / config.displayAspectHeight) > 1)) {
      throw new Error('Expected limited range SDR I420 matching the video dimensions.')
    }
    const layout = await frame.copyTo(data, { layout: planes })
    if (layout.length !== 3 || planes.some((p, i) => layout[i]?.offset !== p.offset || layout[i]?.stride !== p.stride)) {
      throw new Error('unexpected I420 layout')
    }
    return layout
  }
  return { bytes, copy }
}

// Cache the count from the view. WebKit was slower with the byte quotient as the loop bound.
const equal = (a: Uint8Array, b: Uint8Array) => {
  if (a.byteLength !== b.byteLength) return false
  const x = new Uint32Array(a.buffer, a.byteOffset, Math.floor(a.byteLength / 4))
  const words = x.length
  const y = new Uint32Array(b.buffer, b.byteOffset, words)
  for (let i = 0; i < words; i++) if (x[i] !== y[i]) return false
  for (let i = words * 4; i < a.byteLength; i++) if (a[i] !== b[i]) return false
  return true
}

/** The decoder's format and matrix. With `native` the reader kept the I420 planes, converted on the card to RGBA16. */
export type Kind = { format: VideoPixelFormat | null, matrix: VideoMatrixCoefficients | null | undefined, native?: true, depth?: 8 | 10 }

/** A frame can share the same store and colour conversion only with frames of the same kind. */
export const sameKind = (a: Kind, b: Kind) =>
  a.format === b.format && a.matrix === b.matrix && a.native === b.native && (a.depth ?? 8) === (b.depth ?? 8)

/** A decoder in the background, and how many buffers of the frame consumer it has on loan to decode further ahead. */
export type Borrower = { loan: number }
/** When supplied to a frame consumer, the reader will reuse this slot after the callback.
 * Retain its bytes only by replacing them with an exclusive buffer of the same size, or with an empty one for a buffer
 * that `decoder` had on loan. A verified second read belongs to the reader and is valid only during the callback. */
export type WritableFrame = { data: Uint8Array<ArrayBuffer>, decoder?: Borrower, verified?: Uint8Array<ArrayBuffer> }
type Probe = Pick<ReadOptions, 'gate' | 'simd'> & { prefix?: boolean }
type Pending = WritableFrame & { borrowed: boolean, frame: VideoFrame, row: Row, n: number, kind: Kind }

/** How many units past the last wanted frame's own the decoder is fed before it is flushed for the frames it holds: the
 * reference episode's reorder reaches 12 frames ahead and 2 behind, the chunks waiting in the decoder 8. */
export const LEAD = 48

/** Chunks waiting in the decoder before the feed waits. */
const QUEUED = 8

/** The time of the stream's first key unit fed once more ahead of itself (no frame has it). */
const WARM = -1

/** Interrupt a wait without retaining the other waits of a film. The caller owns any late result. */
export const untilAbort = (signal: AbortSignal) =>
  <T>(work: Promise<T>) => new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason)
    if (signal.aborted) abort()
    else signal.addEventListener('abort', abort, { once: true })
    void work.then(resolve, reject).then(() => signal.removeEventListener('abort', abort))
  })

/** An operation on a reader stops waiting when that reader closes. */
export const readerLife = () => {
  const controller = new AbortController()
  const { signal } = controller
  // A single reader can have several outstanding copies and consumer waits.
  // Keep only their reject callbacks instead of installing a listener per picture.
  const pending = new Set<(reason: unknown) => void>()
  const untilClosed = <T>(work: Promise<T>) => new Promise<T>((resolve, reject) => {
    if (signal.aborted) reject(signal.reason)
    else pending.add(reject)
    const fail = (error: unknown) => { pending.delete(reject); reject(error) }
    try {
      void work.then(value => { pending.delete(reject); resolve(value) }, fail)
    } catch (error) {
      fail(error)
    }
  })
  const abort = () => {
    controller.abort()
    for (const reject of pending) reject(signal.reason)
    pending.clear()
  }
  return { signal, untilClosed, abort }
}

/** Index a verified presentation sequence in decode order, including pictures before an open group's key. */
export const keyIndex = (feed: Feed) => {
  const unitOf = new Int32Array(feed.units.length).fill(-1)
  feed.units.forEach((u, i) => {
    if (!(u.n >= 0 && u.n < feed.units.length && unitOf[u.n] === -1)) throw new Error(`unit ${i} shows frame ${u.n}: the frames must run over 0 .. ${feed.units.length - 1}, each once`)
    unitOf[u.n] = i
  })
  // the last key unit at or before frame n's own that shows n or an earlier frame: a picture shown before its key
  // frame but decoded after it (a leading picture of an open group) needs the group before
  const keyBefore = (n: number) => {
    for (let i = unitOf[n]!; i >= 0; i--) if (feed.units[i]!.key && feed.units[i]!.n <= n) return i
    throw new Error(`no key frame before frame ${n}`)
  }
  return { keyBefore, unitOf }
}

/** A window may slide only at a group boundary on the same stream. Every submitted packet
 * still in the window must keep its presentation timestamp, even if its picture is pending. */
export const checkSlide = (feed: Feed, more: Feed, removed: number, next: number) => {
  if (!feed.stamps || !more.stamps || !Number.isInteger(removed) || removed < 0 || removed > next || more.config !== feed.config) {
    throw new Error('Different packet stream.')
  }
  for (let i = removed; i < next; i++) {
    if (feed.stamps[i] !== more.stamps[i - removed]) throw new Error('Changed decoder lookahead.')
  }
}

// A queued picture can outlive the packet window that sent it. Resolve its timestamp only when
// taking it, after the next window has established the presentation order of the lookahead.
const stampIndex = (feed: Feed) => {
  if (!feed.stamps) return
  const index = new Map<number, number>()
  for (let i = 0; i < feed.units.length; i++) {
    const t = feed.stamps[i]!
    if (!Number.isSafeInteger(t) || t < 0 || index.has(t)) throw new Error('Invalid packet timestamp.')
    index.set(t, feed.units[i]!.n)
  }
  return index
}

const makeReader = (feed: Feed, options: ReadOptions = {}, layout: 'rgba' | 'i420' = 'rgba') => {
  const { signal, untilClosed, abort } = readerLife()
  let index = keyIndex(feed), times = stampIndex(feed)
  const keyBefore = (n: number) => index.keyBefore(n)
  const check = options.check ?? 'again'
  const tries = options.tries ?? 3
  const flushed = options.flushed ?? 'refuse'
  const native = layout === 'i420' ? nativeCopy(feed.config) : undefined
  const size = native?.bytes ?? FRAME_BYTES
  const copy: (frame: VideoFrame, bytes: Uint8Array<ArrayBuffer>) => Promise<unknown> =
    native?.copy ?? ((frame, bytes) => frame.copyTo(bytes, RGBA))
  const borrow = options.display || options.borrow
  let verifier = options.simd && native && check === 'again' && !options.observe ? planeCheck(size, !borrow) : undefined
  let second = verifier?.second ?? new Uint8Array(size)
  const useOrdinaryStorage = () => {
    verifier = undefined
    second = new Uint8Array(size)
  }
  const spare: Uint8Array<ArrayBuffer>[] = []
  let probed: Pending | undefined
  const fresh8 = () => spare.pop() ?? new Uint8Array(size)

  // the decoder, its queue of frames out, and where its feed stands
  const queue: VideoFrame[] = []
  const byFlush = new WeakSet<VideoFrame>()
  let flushing = false
  const errors: string[] = []
  let waiters: (() => void)[] = []
  const poke = () => { const woken = waiters; waiters = []; for (const wake of woken) wake() }
  const wait = () => new Promise<void>((resolve) => { waiters.push(resolve) })
  // A seek is a new decoder: in this Chrome a hardware decoder decodes nothing after reset() or flush() (HEVC and H.264
  // alike, every time: "Decoding error" after 16 chunks; findings, decode1), and a software one would not miss it.
  const make = () => {
    const d = new VideoDecoder({
      output: (frame) => {
        if (signal.aborted || d !== decoder) frame.close()
        else {
          if (flushing) byFlush.add(frame)
          queue.push(frame)
        }
        poke()
      },
      error: (error) => { if (d === decoder) errors.push(`${error.name}: ${error.message}`); poke() },
    })
    try {
      d.addEventListener('dequeue', poke)
      d.configure(feed.config)
      return d
    } catch (error) {
      if (d.state !== 'closed') d.close()
      throw error
    }
  }
  let decoder = make()
  let next = 0          // the next unit to feed
  let handled = -1      // the highest frame taken from the queue since the decoder was made (frames come out in order)
  let fresh = true      // nothing fed to this decoder yet, or flushed: the next pass makes a new one
  let used = false      // the decoder has been fed
  let warm = false      // the next unit is fed twice: first under the time WARM, a picture no one asks for
  const reset = () => {
    for (const f of queue.splice(0)) f.close()
    if (used || decoder.state !== 'configured') {
      if (decoder.state !== 'closed') decoder.close()
      decoder = make()
    }
    errors.length = 0
    used = false
    next = 0
    handled = -1
    fresh = true
  }
  /** Continue between ranges on the same stream. Both windows start at a group boundary. */
  const slide = (more: Feed, removed: number) => {
    signal.throwIfAborted()
    if (probed && removed) throw new Error('The verified first picture left the window.')
    checkSlide(feed, more, removed, next)
    index = keyIndex(more)
    times = stampIndex(more)
    feed = more
    next -= removed
    handled -= removed
  }
  const ok = () => !signal.aborted && !errors.length && decoder.state === 'configured'

  // The last decode can post an output after its dequeue. Give it
  // one more task without flushing a partial stream.
  const lateOutput = async () => {
    while (ok() && !queue.length && decoder.decodeQueueSize > 0) await wait()
    if (ok() && !queue.length) await untilClosed(new Promise<void>(resolve => setTimeout(resolve, 0)))
  }

  /** One pass of the decoder over frames `want` (ascending): from the key frame before the first, or carried on when
   * none of them is taken yet and the feed stands at or past that key (`force`: always from the key, on a new decoder).
   * Frames out that are not wanted are read too (`readAll`) or closed. Each wanted frame is read
   * whole and proven; `accept` takes those that pass, `reject` the rest. */
  const decodePass = async (want: number[], force: boolean, readAll: boolean, accept: (p: Pending) => Promise<void>, reject: (n: number, final?: boolean) => void, t: Stages, prefix = false) => {
    const wanted = new Set(want)
    const key = keyBefore(want[0]!)
    signal.throwIfAborted()
    if (force || fresh || want[0]! <= handled || next < key) {
      reset()
      // a new decoder's first picture is never one asked for: the hardware H.264 decoder gives it as garbage to its first
      // read, on every new decoder (decode1), so a range that starts on a key frame starts one group earlier
      next = feed.units[key]!.n === want[0]! && want[0]! > 0 ? keyBefore(want[0]! - 1) : key
      // the stream's first group has none before it: its key unit is fed once more ahead of itself, under a time no
      // frame has, so that this decoder's first picture is that one (the hardware H.264 decoder on the AMD part gave a
      // new decoder's first picture wrong to both reads, frame 0 handed on wrong in 2 of 4 runs; play1)
      warm = feed.units[next]!.n === want[0]!
    }
    let held: Pending | undefined
    let delivered = 0
    // `later`: the second read comes after the decoder's next frame is out, or after a flush gave every frame; a frame
    // held when the decoder failed has neither and is rejected unread (decoded again on a new decoder)
    const settle = async (later = true) => {
      if (!held) return
      const h = held
      held = undefined
      // The live cut detector cannot accept the following frame before a retry fills
      // the gap. Retry the rest of this small batch without buffering extra pictures.
      let passed = later && (!options.ordered || h.n === want[delivered]), again: Uint8Array<ArrayBuffer> | undefined
      try {
        if (check === 'again' && passed) {
          const g = options.gate?.()
          if (g) await untilClosed(g)
          const c0 = performance.now()
          try {
            await untilClosed(copy(h.frame, second))
            passed = verifier ? verifier.matches(h.data) : equal(h.data, second)
            again = second
            t.check += performance.now() - c0
          } catch {
            // Only a failed read can be retried. A refused destination
            // needs ordinary storage on the next decode.
            if (verifier && !signal.aborted) useOrdinaryStorage()
            passed = false
          }
        }
      } finally {
        h.frame.close()
      }
      signal.throwIfAborted()
      const observed = options.observe?.(h.n, h.data, h.row, passed, again)
      if (observed) await untilClosed(observed)
      signal.throwIfAborted()
      if (passed) {
        if (verifier && !h.borrowed) h.verified = again
        await untilClosed(accept(h))
        delivered++
      } else reject(h.n)
      if (!h.borrowed && probed !== h) spare.push(h.data)
    }
    const handle = async (frame: VideoFrame) => {
      const n = times && frame.timestamp !== WARM ? times.get(frame.timestamp) : frame.timestamp
      if (n === undefined) throw new Error('Unexpected decoded timestamp.')
      handled = Math.max(handled, n)
      t.frames++
      // the next frame is out: the frame held is read again now
      await settle()
      signal.throwIfAborted()
      if (!wanted.has(n)) {
        // the warm picture is read too: a frame read right after one closed unread can be an earlier picture
        if (readAll || n === WARM) await untilClosed(copy(frame, second).catch(() => undefined))
        return
      }
      wanted.delete(n)
      const g = options.gate?.()
      if (g) await untilClosed(g)
      const direct = borrow ? verifier?.first : undefined
      const rgba = direct ?? fresh8()
      const c0 = performance.now()
      try {
        await untilClosed(copy(frame, rgba))
      } catch {
        signal.throwIfAborted()
        if (direct) useOrdinaryStorage()
        else spare.push(rgba)
        reject(n)
        return
      }
      t.copy += performance.now() - c0
      t.reads++
      // All native readers give the same unconverted planes to the reference BT.709 analysis.
      const kind: Kind = { format: frame.format, matrix: native ? 'bt709' : frame.colorSpace.matrix, ...(native && { native: true }) }
      const pending: Pending = { frame, borrowed: !!direct, data: rgba, row: native ? BT709 : rowOf(frame.format, frame.colorSpace.matrix), n, kind }
      // given by a flush: read once for whoever observes, never handed on, and not decoded again (a new decoder gives it
      // by a flush again)
      if (flushed === 'refuse' && byFlush.has(frame)) {
        const observed = options.observe?.(n, rgba, pending.row, false, undefined, true)
        if (observed) await untilClosed(observed)
        if (!direct) spare.push(rgba)
        reject(n, true)
        return
      }
      held = pending
      if (check === 'none') await settle()
    }
    // a frame out of the queue: closed here unless it is the one held for its second read
    const takeOne = async () => {
      const frame = queue.shift()!
      try {
        await handle(frame)
      } finally {
        if (held?.frame !== frame) frame.close()
      }
    }
    // one unit into the decoder, or a wait while QUEUED are in it
    const step = async () => {
      signal.throwIfAborted()
      if (decoder.decodeQueueSize >= QUEUED) {
        const d0 = performance.now()
        await wait()
        t.decode += performance.now() - d0
        return
      }
      const u = feed.units[next]!
      const data = await untilClosed(feed.data(next))
      if (!ok()) return
      if (warm) {
        decoder.decode(new EncodedVideoChunk({ type: 'key', timestamp: WARM, data }))
        warm = false
      }
      decoder.decode(new EncodedVideoChunk({ type: u.key ? 'key' : 'delta', timestamp: feed.stamps?.[next] ?? u.n, data }))
      next++
      used = true
      fresh = false
    }
    try {
      // feed while frames are wanted, up to LEAD units past the last one's (a frame the decoder never gives must not
      // make it decode the rest of the stream); a frame out is handled at once, so no frame waits in the queue
      const end = Math.min(feed.units.length, Math.max(...want.map((n) => index.unitOf[n]!)) + LEAD)
      while (wanted.size && (queue.length || next < end) && ok()) {
        // once the last frame asked for is taken, the frames out after it stay in the queue for the next range (the
        // frame held is read again as soon as one is out, without taking it)
        while (queue.length && wanted.size) await takeOne()
        if (wanted.size && next < end) await step()
      }
      // the end of the stream (or of the lead): the decoder gives every frame it holds, and is not used again
      const flushAll = async () => {
        const d0 = performance.now()
        // the chunks fed are taken in first, and what they give is handled: only what the flush itself gives is marked
        while (ok() && decoder.decodeQueueSize > 0) {
          await wait()
          while (queue.length) await takeOne()
        }
        signal.throwIfAborted()
        flushing = true
        await untilClosed(decoder.flush().catch((e: Error) => { errors.push(`flush ${e.name}: ${e.message}`) }))
        flushing = false
        t.decode += performance.now() - d0
        while (queue.length) await takeOne()
        fresh = true
      }
      if (wanted.size && ok()) {
        if (prefix) {
          // The warm-up picture can arrive alone before the real key.
          while (ok() && wanted.size) {
            await lateOutput()
            if (!queue.length) break
            await takeOne()
          }
        } else await flushAll()
      }
      // the frame held proven against the next frame out, or the end of a flush
      if (held) {
        const stop = Math.min(feed.units.length, next + LEAD)
        while (!queue.length && next < stop && ok() && !fresh) await step()
        if (!queue.length && ok() && !fresh) await (prefix ? lateOutput() : flushAll())
        await settle(queue.length > 0 || (fresh && ok()))
      }
    } finally {
      // a frame still held (an exception on the way) is closed unread
      if (held) {
        held.frame.close()
        if (!held.borrowed) spare.push(held.data)
        reject(held.n)
        held = undefined
      }
    }
    // a frame not given (a decoder error closes the decoder: the next pass makes a new one) is rejected; frames out past
    // the range are left in the queue for a range that carries the decode on
    if (!ok()) fresh = true
    for (const n of wanted) reject(n)
  }

  // The format probe gets one attempt with ordinary destinations. Only
  // after it passes can the live scan use its own gate and SIMD slots.
  const probe = async (first: number, live?: Probe) => {
    signal.throwIfAborted()
    if (used || probed) throw new Error('Cannot probe an active decoder.')
    await decodePass([first], false, false, async (p) => { probed = p }, () => {}, stages(), live?.prefix)
    signal.throwIfAborted()
    if (!probed || live?.prefix && (!ok() || !queue.length || times?.get(queue[0]!.timestamp) !== first + 1)) return false
    if (live) {
      options = { ...options, gate: live.gate }
      if (live.simd) {
        verifier = planeCheck(size, true)
        second = verifier?.second ?? second
      }
    }
    return true
  }

  /** Frames first .. last, each that passed handed to `take` in order of its retries (frame order within a pass). */
  const range = async (first: number, last: number, take: (n: number, rgba: Uint8Array, row: Row, kind: Kind, slot?: WritableFrame) => Promise<void>, t: Stages = stages()): Promise<Read> => {
    signal.throwIfAborted()
    if (probed) {
      const p = probed
      if (first !== p.n || first > last) throw new Error('Unexpected start of a verified scan.')
      const wait = options.gate?.()
      if (wait) await untilClosed(wait)
      signal.throwIfAborted()
      probed = undefined
      await untilClosed(take(first, p.data, p.row, p.kind, p))
      signal.throwIfAborted()
      // The decoder can fail between a successful probe and its first
      // scan. Keep the checked key and start the suffix on a fresh reader.
      if (!ok()) fresh = true
      first++
      spare.push(p.data)
    }
    const rejected: number[] = []
    const final = new Set<number>()
    let todo = Array.from({ length: last - first + 1 }, (_, k) => first + k)
    let passes = 0
    // a frame only a flush gives refuses the range at once: nothing of it is decoded again
    for (let attempt = 0; attempt < tries && todo.length && !todo.some((n) => final.has(n)); attempt++) {
      const failed: number[] = []
      passes++
      // a frame rejected is decoded again on a new decoder that reads every frame it gives
      await decodePass(todo, attempt > 0, attempt > 0, (p) => take(p.n, p.data, p.row, p.kind, p.borrowed ? undefined : p), (n, last) => {
        failed.push(n)
        if (last) final.add(n)
      }, t)
      signal.throwIfAborted()
      rejected.push(...failed)
      todo = failed.sort((a, b) => a - b)
    }
    return { verdict: todo.length ? 'refused' : 'frames', rejected, failed: todo, passes, flushed: [...final].sort((a, b) => a - b) }
  }

  const close = () => {
    if (signal.aborted) return
    probed = undefined
    abort()
    poke()
    for (const f of queue.splice(0)) f.close()
    if (decoder.state !== 'closed') decoder.close()
  }

  // A carried reader can already be past the batch's own packets.
  // Its last picture still needs the full lead for its successor.
  const covered = (first: number, last: number) => {
    const capacity = feed.units.length - LEAD
    if (next > capacity || first < 0 || last < first || last >= index.unitOf.length) return false
    for (let n = first; n <= last; n++) if (index.unitOf[n]! + LEAD > capacity) return false
    return true
  }
  return { range, close, untilClosed, slide, probe, covered }
}

/** The decoding half of the frame source, for one stream: `range` decodes frames first .. last in order from the key
 * frame before, reads each whole by VideoFrame.copyTo as RGBA (or native I420 when requested), proves it by the check,
 * and hands each frame that passed to `take` (its bytes are the reader's again once `take` resolves). Ranges asked in order carry the decode on; any
 * other is a seek, made on a new decoder. Every VideoFrame is closed on every path, and a decoder replaced is closed.
 * `close` ends the reader for good, interrupting pending reads with AbortError even if the file or decoder stalls. */
export const frameReader = (...args: Parameters<typeof makeReader>) => {
  const { range, close, untilClosed, slide, covered } = makeReader(...args)
  return { range, close, untilClosed, slide, covered }
}
export type FrameReader = Omit<ReturnType<typeof frameReader>, 'slide' | 'covered'> & {
  /** Both decode-order limits fit in the current packet window. */
  covered?: (first: number, last: number) => boolean
  slide?: ReturnType<typeof frameReader>['slide']
  /** The next ordered read can use this picture without waiting for its decoder. */
  buffered?: (n: number) => boolean
}

/** Try the native 8 bit path before reserving the renderer. Decoder support alone does not establish
 * the colour range, format, visible size or layout of its frames. Leave the original feed usable on failure.
 * A live scan can begin adapter discovery after configuration. Only a verified first picture
 * can hand its decoder to the scan.
 * A prefix must verify the key with its successor without flushing. */
export const nativeFeed = async (feed: Feed, first: number, signal?: AbortSignal,
  live?: Probe & { configured?: () => void, keep: (reader: FrameReader) => void }): Promise<Feed | undefined> => {
  signal?.throwIfAborted()
  if (!feed.config.codec?.startsWith('avc1.') || !feed.config.codedWidth || !feed.config.codedHeight) return
  const config: VideoDecoderConfig = feed.config.hardwareAcceleration === 'prefer-software' ? feed.config
    : { ...feed.config, hardwareAcceleration: 'prefer-software' }
  const candidate = { ...feed, config }
  let reader: FrameReader | undefined
  const close = () => reader?.close()
  try {
    const support = VideoDecoder.isConfigSupported(config)
    const supported = await (signal ? untilAbort(signal)(support) : support)
    signal?.throwIfAborted()
    if (!supported.supported) return
    const raw = makeReader(candidate, { ordered: true }, 'i420')
    reader = raw
    signal?.addEventListener('abort', close, { once: true })
    const shared = first === 0 && feed.stamps && config === feed.config ? live : undefined
    if (live?.prefix && !shared) return
    if (!live?.prefix) shared?.configured?.()
    const passed = await raw.probe(first, shared)
    signal?.throwIfAborted()
    if (!passed) return
    if (shared) {
      shared.keep(raw)
      reader = undefined
    }
    return candidate
  } catch {
    signal?.throwIfAborted()
    return undefined
  } finally {
    signal?.removeEventListener('abort', close)
    close()
  }
}
