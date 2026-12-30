import type { Feed, FrameReader, Read, ReadOptions, Stages } from '../source/decode.ts'

import { checkSlide, keyIndex, readerLife } from '../source/decode.ts'
import { BT709 } from '../source/host.ts'
import { i420Layout, REFERENCE, sourceSize, type Size } from '../source/size.ts'

type Decoder = {
  memory: WebAssembly.Memory, _initialize: () => void, description: (n: number, hevc: number, depth: number) => number, start: () => number,
  dimensions?: (width: number, height: number) => number,
  input: (n: number) => number, send: (n: number, key: number) => number, receive: (first: number, separate: number) => number,
  picture: () => number, plane?: (n: number) => number, reset: () => void,
}

// The decoder needs no filesystem, inherited environment or terminal. The WASI clock reports nanoseconds.
const instance = (module: WebAssembly.Module, description: Uint8Array, hevc: boolean, depth: number, { width, height }: Size) => {
  const closed = () => 8
  const env = {
    environ_get: () => 0,
    environ_sizes_get: (count: number, bytes: number) => {
      const view = new DataView(m.memory.buffer)
      view.setUint32(count, 0, true)
      view.setUint32(bytes, 0, true)
      return 0
    },
    clock_time_get: (_id: number, _precision: bigint, at: number) => {
      new DataView(m.memory.buffer).setBigUint64(at, BigInt(Math.floor(performance.now() * 1e6)), true)
      return 0
    },
    proc_exit: () => { throw new Error('The video decoder stopped.') },
    fd_read: closed, fd_write: closed, fd_close: closed, fd_seek: closed, fd_prestat_get: closed,
    fd_prestat_dir_name: closed, fd_fdstat_get: closed, fd_fdstat_set_flags: closed, path_open: closed,
  }
  const m = new WebAssembly.Instance(module, { wasi_snapshot_preview1: env }).exports as unknown as Decoder
  m._initialize()
  const start = m.description(description.byteLength, Number(hevc), depth)
  if (!start) throw new Error('Invalid video configuration.')
  new Uint8Array(m.memory.buffer, start, description.byteLength).set(description)
  if (m.dimensions) {
    if (m.dimensions(width, height)) throw new Error('Could not allocate the decoded video picture.')
  } else if (width !== REFERENCE.width || height !== REFERENCE.height) {
    throw new Error('Update the Cadence video decoder to support this picture size.')
  }
  if (m.start()) throw new Error('Could not start the video decoder.')
  return m
}

// Nested timers cost at least 4 ms after five turns. Alternate with a
// message so playback gets a turn and pending timers keep running too.
const nextTask = (message: boolean) => new Promise<void>((resolve) => {
  if (!message || typeof MessageChannel === 'undefined') {
    setTimeout(resolve, 0)
    return
  }
  const { port1, port2 } = new MessageChannel()
  port1.onmessage = () => {
    port1.close()
    port2.close()
    resolve()
  }
  port2.postMessage(0)
})

type PacketOptions = ReadOptions & {
  /** A background worker can copy disjoint planes directly to its transfer slot instead of taking a packed picture. */
  onPlanes?: (n: number, y: Uint8Array, u: Uint8Array, v: Uint8Array) => Promise<void>
}

/** A reader of the same compressed samples as WebCodecs, for a browser that exposes only converted colour.
 * Each reader owns its instance until close or a failed read. Its output stays in module memory until the next receive, including while
 * the consumer awaits the GPU. It is the decoder's own picture, often a reference for later ones: never write into it. */
export const packetReaders = (module: WebAssembly.Module, description: Uint8Array, hevc = false, depth: 8 | 10 = 8, dedicated?: Size) => {
  const pool: Decoder[] = []
  let size = dedicated
  return (feed: Feed, options: PacketOptions): FrameReader => {
    const next = dedicated ?? sourceSize(feed.config)
    size ??= next
    if (next.width !== size.width || next.height !== size.height) throw new Error('Video dimensions changed within the stream.')
    const { bytes: frameBytes, u, v } = i420Layout(size, depth)
    const luma = u * (depth === 10 ? 2 : 1)
    const chroma = (v - u) * (depth === 10 ? 2 : 1)
    let index = keyIndex(feed)
    const keyBefore = (n: number) => index.keyBefore(n)
    const { signal, abort, untilClosed } = readerLife()
    const create = () => instance(module, description, hevc, depth, next)
    let current: Decoder | undefined = pool.pop() ?? create()
    let at = -1, last = -1, flushed = false, busy = false, base = 0
    let message = false
    // The decoder can still hold reordered pictures numbered from the first window.
    // Keep numbering packets from there until a seek resets the decoder.
    const slide = (more: Feed, removed: number) => {
      signal.throwIfAborted()
      if (busy) throw new Error('Overlapping video reads.')
      checkSlide(feed, more, removed, at)
      index = keyIndex(more)
      feed = more
      at = flushed ? -1 : at - removed
      last -= removed
      base += removed
    }
    const range = async (first: number, end: number, take: Parameters<FrameReader['range']>[2], t?: Stages): Promise<Read> => {
      signal.throwIfAborted()
      if (busy) throw new Error('Overlapping video reads.')
      const key = keyBefore(first)
      if (end < first || end >= feed.units.length) throw new Error('Invalid video range.')
      busy = true
      try {
        const m = current ??= create()
        const onPlanes = m.plane && options.onPlanes
        // One null packet starts the drain. A later forward read can still
        // receive reordered pictures without decoding the final group again.
        if (at < key || first <= last) {
          m.reset()
          base = 0
          at = key
          last = feed.units[key]!.n - 1
          flushed = false
        }
        let yielded = dedicated ? 0 : performance.now()
        while (last < end) {
          if (!dedicated && performance.now() - yielded > 8) {
            await untilClosed(nextTask(message))
            message = !message
            yielded = performance.now()
          }
          const wait = options.gate?.()
          if (wait) await untilClosed(wait)
          signal.throwIfAborted()
          const start = t ? performance.now() : 0
          const picture = m.receive(first + base, Number(!!onPlanes))
          if (picture === -1) {
            if (flushed) throw new Error('Incomplete video decode.')
            if (at === feed.units.length) {
              if (m.send(-1, 0)) throw new Error('Could not finish the video decode.')
              flushed = true
            } else {
              const packet = feed.units[at]!
              const b = await untilClosed(feed.data(at++))
              signal.throwIfAborted()
              const bytes = ArrayBuffer.isView(b) ? new Uint8Array(b.buffer, b.byteOffset, b.byteLength) : new Uint8Array(b)
              const target = m.input(bytes.length)
              if (!target) throw new Error('Invalid video packet size.')
              new Uint8Array(m.memory.buffer, target, bytes.length).set(bytes)
              if (m.send(packet.n + base, Number(packet.key))) throw new Error('The video decoder rejected a packet.')
            }
            if (t) t.decode += performance.now() - start
            continue
          }
          if (picture === -3) throw new Error('Live conversion requires limited range SDR 4:2:0 video.')
          if (picture === -6) throw new Error('Decoded video dimensions differ from the track.')
          if (picture < 0) throw new Error('The video decoder rejected a picture.')
          const n = picture - base
          if (n !== last + 1 || n < 0) throw new Error('The video decoder did not return consecutive pictures.')
          last = n
          if (t) {
            t.frames++
            t.decode += performance.now() - start
          }
          if (n < first) continue
          const startOfFrame = m.picture()
          if (t) t.reads++
          if (startOfFrame) {
            const b = new Uint8Array(m.memory.buffer, startOfFrame, frameBytes)
            await untilClosed(take(n, b, BT709, { format: 'I420', matrix: 'bt709', native: true, depth }))
          } else {
            if (!onPlanes) throw new Error('Missing decoded picture.')
            const plane = (i: number, bytes: number) => {
              const start = m.plane!(i)
              if (!start) throw new Error('Missing decoded plane.')
              return new Uint8Array(m.memory.buffer, start, bytes)
            }
            await untilClosed(onPlanes(n, plane(0, luma), plane(1, chroma), plane(2, chroma)))
          }
        }
        return { verdict: 'frames', rejected: [], failed: [], passes: 1, flushed: [] }
      } catch (error) {
        // A rejected slice can leave partial coefficients across a reset.
        // A later read must start on a fresh instance.
        current = undefined
        at = -1
        throw error
      } finally {
        busy = false
      }
    }
    const close = () => {
      if (signal.aborted) return
      abort()
      if (current && !busy && at >= 0 && pool.length < 3) {
        current.reset()
        pool.push(current)
      }
      current = undefined
    }
    return { range, close, untilClosed, slide }
  }
}

export type Portable = { module: WebAssembly.Module, description: Uint8Array, hevc: boolean, depth: 8 | 10, size: Size }

/** Compile the optional decoder once for the session and its dedicated decoding workers. */
export const decoderFrom = async (url: string, config: VideoDecoderConfig, depth: 8 | 10 = 8) => {
  if (!(config.description instanceof Uint8Array)) throw new Error('Missing video configuration.')
  const response = await fetch(url)
  if (!response.ok) throw new Error('Could not load the video decoder.')
  const stream = typeof WebAssembly.compileStreaming === 'function' && response.headers.get('content-type') === 'application/wasm'
  const module = stream ? await WebAssembly.compileStreaming(response) : await WebAssembly.compile(await response.arrayBuffer())
  const size = sourceSize(config)
  if ((size.width !== REFERENCE.width || size.height !== REFERENCE.height) &&
    !WebAssembly.Module.exports(module).some((e) => e.name === 'dimensions' && e.kind === 'function')) {
    throw new Error('Update the Cadence video decoder to support this picture size.')
  }
  return { module, description: config.description, hevc: !config.codec.startsWith('avc1.'), depth, size }
}
