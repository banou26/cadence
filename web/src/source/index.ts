import type { Gpu } from '../device.ts'
import type { FrameReader, Kind, ReadOptions, Stages, WritableFrame } from './decode.ts'
import type { Row } from './host.ts'

import { onSubmittedWorkDone } from '@banou/ponyfill/webgpu'
import { nextTask } from '../completion.ts'
import { bind, pipeline, storage, uniform } from '../device.ts'
import { H, W } from '../host.ts'
import arithmetic from '../wgsl/arithmetic.wgsl?raw'
import rgbaWgsl from '../wgsl/rgba.wgsl?raw'
import { frameReader, stages } from './decode.ts'
import { FRAME_BYTES, lumaParams, UNIT } from './host.ts'
import { cellsOn, cutInput, i420On, type Capture, type CutWriter, type Scanned } from './i420.ts'
import { sourceSize, type Size } from './size.ts'

export type { Check, Feed, Kind, Stages, Unit } from './decode.ts'

export type Options = ReadOptions & {
  /** Closing the owner interrupts both decoder reads and pending GPU setup. */
  signal?: AbortSignal
  /** Playback can resume between reads of one native source. */
  playing?: () => boolean
  /** Hand a display frame to the texture ring. The caller must run the writer before returning. */
  display?: Size & { put: (n: number, kind: Kind, write: (layer: GPUTextureView) => void) => void }
  /** Submit this frame through the cut detector synchronously. A cut read
   * makes half precision luma and never materializes the full RGB picture. */
  onCut?: (n: number, encode: CutWriter, kind: Kind) => void
  /** Group consecutive cut results. End on a short decode, cancel on a failed read. */
  groupCuts?: (count: number, signal?: AbortSignal) => { end: () => void, cancel: (reason: unknown) => void } | undefined
  /** Keep enough information to reconstruct the same luma at full precision after the scout. */
  capture?: Capture
  /** Successful reads take ownership by deleting an entry. The caller releases any unclaimed entries. */
  scanned?: Map<number, Scanned>
  /** Unused full precision luma buffers on this device. A linking read takes ownership
   * of each buffer it removes and overwrites every pixel before handing it on. */
  spareLuma32?: GPUBuffer[]
  /** Additional GPU bytes for verified planes shared by linking, colour and the output checks.
   * Close this reader before the shot ends and the feed can recycle those views. */
  keepInputBytes?: number
  /** Read native I420 planes. The card consumer gets the converted RGBA16 buffer. */
  native?: boolean
  /** Make native luma in a pass of its own, as for RGBA frames. Only the comparison of the two conversions asks for it. */
  separate?: boolean
  /** Checked bytes, RGBA or native I420. The reader may overwrite them on return unless the consumer replaces slot.data. */
  into?: (n: number, bytes: Uint8Array, row: Row, kind: Kind, slot?: WritableFrame) => void
  /** each frame handed on, once its RGBA is in this source's buffer on the card: a caller on the same device may copy it
   * in a submit of its own made before this returns (the next frame is written over it after) */
  onCard?: (n: number, rgba: GPUBuffer, kind: Kind) => void
  /** Make the scout's luma by default. A live linking read needs only full
   * precision luma and colour. A page that plays a record needs neither luma. */
  luma?: boolean | 'float32'
}

/** A range of frames as the source gives it: each frame's luma (W x H half precision, two pixels a word, as the scout
 * reads it, or one float32 per pixel when requested for linking), the RGBA of the frames asked to be kept
 * (rgba8unorm or native rgba16uint), or `refused`: the range's frames could not
 * be had right within the tries, so nothing of it is handed on and the range is not to be converted (principle 4: a
 * shot is repeated rather than shown with a defect). The caller destroys what it is given. */
export type Got = {
  first: number
  last: number
  verdict: 'frames' | 'refused'
  luma: GPUBuffer[]
  rgba: Map<number, GPUTexture>
  /** frames rejected by the check (each decoded again), and those that failed every try */
  rejected: number[]
  failed: number[]
  /** decoder passes run (a decode from a key frame on a new decoder each, or the decode carried on) */
  passes: number
  /** frames only a flush gave, so never handed on (decode.ts `flushed`) */
  flushed: number[]
  ms: Stages
}

/** The frame source on one adapter, for one stream. `range` gives frames first .. last, decoded in order from the key
 * frame before, each read by VideoFrame.copyTo as RGBA (the one way in that does not leak here), proven by the check
 * (src/source/decode.ts), its luma made on the card. Ranges asked in order carry the decode on; any other is a seek. */
export const frameSource = async (g: Gpu, feed: Parameters<typeof frameReader>[0], options: Options = {}) => {
  const { device } = g
  const { signal } = options
  signal?.throwIfAborted()
  const makeLuma = options.luma !== false
  const display = options.display
  if (display && (makeLuma || !options.native)) throw new Error('Display reads cannot supply analysis buffers.')
  if (display && options.onCard) throw new Error('A display frame needs one destination.')
  const fused = !!options.native && makeLuma && !options.separate
  const { onCut } = options
  const direct = options.luma === 'float32'
  if (direct && (!fused || onCut)) throw new Error('Direct linking needs a native colour source.')
  if (onCut && (!fused || options.onCard)) throw new Error('A cut reader needs native luma alone.')
  const pipe = makeLuma && !fused ? await pipeline(device, 'rgba', arithmetic + '\n' + rgbaWgsl) : undefined
  signal?.throwIfAborted()
  const web = options.native && feed.planes ? undefined : frameReader(feed, options, options.native ? 'i420' : 'rgba')
  const reader: FrameReader = web ?? feed.planes!(feed, options)
  let stopped = false
  const stop = () => {
    if (stopped) return
    stopped = true
    signal?.removeEventListener('abort', stop)
    reader.close()
  }
  signal?.addEventListener('abort', stop, { once: true })
  let cells: Awaited<ReturnType<typeof cellsOn>> | undefined
  let cuts: Awaited<ReturnType<typeof cutInput>> | undefined
  let native: Awaited<ReturnType<typeof i420On>> | undefined
  let spare: GPUBuffer | undefined
  let unit: GPUBuffer | undefined, input: GPUBuffer | undefined
  const rows = new Map<string, GPUBuffer>()
  const close = () => {
    stop()
    cells?.destroy()
    cuts?.destroy()
    native?.destroy()
    spare?.destroy()
    spare = undefined
    for (const b of [unit, input, ...rows.values()]) b?.destroy()
  }
  try {
    signal?.throwIfAborted()
    const size = sourceSize(feed.config)
    if (display) cells = await cellsOn(g, feed.depth, size, display, signal)
    else if (onCut) cuts = await cutInput(g, feed.depth, size, signal)
    else if (options.native) native = await i420On(g, feed.depth, direct ? 'float32' : fused, size, undefined, signal)
    signal?.throwIfAborted()
    if (pipe) unit = storage(device, UNIT)
    if (!native && (pipe || options.onCard)) input = storage(device, FRAME_BYTES)
  } catch (error) {
    close()
    throw error
  }
  const rowBuffer = (row: Row) => {
    const key = row.join()
    if (!rows.has(key)) rows.set(key, uniform(device, lumaParams(row, !!native)))
    return rows.get(key)!
  }

  const toLuma = pipe && ((pixels: GPUBuffer, row: Row, luma: GPUBuffer) => {
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bind(device, pipe, [pixels, unit, rowBuffer(row), luma]))
    pass.dispatchWorkgroups(Math.min(65535, Math.ceil(W * H / 2 / 256)), Math.ceil(W * H / 2 / 256 / 65535))
    pass.end()
    device.queue.submit([encoder.finish()])
  })

  /** Frames first .. last. A function keeps selected RGBA textures beside the luma. With `card`, upload the
   * checked frames for `onCard` or the display ring. `draw` queues one verified native frame for immediate
   * display. The caller must await the draw on this same queue before publishing its image.
   * `gate` queues the last native upload before a timed batch on this same queue.
   * A direct history upload runs the conversion synchronously on its copy encoder.
   * Yield to display requests before starting the timed checks.
   * `float32` on a native scan returns only the linking luma and skips the RGBA callback.
   * Discard all copies on refusal. */
  const range = async (first: number, last: number, mode?: 'card' | 'draw' | 'gate' | 'float32' | ((n: number) => boolean),
    upload?: (n: number, encode: (encoder: GPUCommandEncoder) => GPUBuffer, kind: Kind) => void): Promise<Got> => {
    const queued = mode === 'draw' || mode === 'gate'
    const keep = queued ? 'card' : mode ?? (() => false)
    if (direct && keep !== 'float32' && keep !== 'card') throw new Error('Direct linking cannot read scout luma.')
    if (mode === 'gate' && (!direct || !g.timestamps)) throw new Error('Queued uploads need timed native checks.')
    if (onCut && mode !== undefined) throw new Error('A cut reader cannot retain full frames.')
    if (mode === 'draw' && (first !== last || !options.native || makeLuma)) throw new Error('draw needs one native display frame')
    if (upload && (!direct || keep !== 'card')) throw new Error('A history upload needs a direct native picture.')
    if (keep === 'card' && !upload && !options.onCard && !display) throw new Error('card range needs an onCard consumer')
    const t = stages()
    const w0 = performance.now()
    let link: ((data: Uint8Array, frame: GPUBuffer, allowance: number, previous?: Scanned) => void) | undefined
    if (keep === 'float32') {
      if (!native?.link) throw new Error('float32 range needs a native scan source')
      link = await reader.untilClosed(native.link())
    }
    const luma = new Map<number, GPUBuffer>()
    const rgba = new Map<number, GPUTexture>()
    const drop = () => {
      for (const b of luma.values()) b.destroy()
      for (const x of rgba.values()) x.destroy()
    }
    // Cached pictures can all arrive in one task. Give the worker a
    // chance to receive a display request before testing its priority.
    let since = w0
    const displayDue = () => performance.now() - since >= 2 && options.playing?.() !== false
    const displayTurn = async () => {
      await reader.untilClosed(nextTask())
      const wait = options.gate?.()
      if (wait) await reader.untilClosed(wait)
      since = performance.now()
    }
    let read
    const group = onCut && options.groupCuts?.(last - first + 1, signal)
    try {
      read = await reader.range(first, last, async (n, bytes, row, kind, slot) => {
        signal?.throwIfAborted()
        options.into?.(n, bytes, row, kind, slot)
        if (keep !== 'card' && !makeLuma) return
        const start = performance.now()
        if (upload && native) {
          upload(n, (encoder) => native.convert(bytes, undefined, undefined, encoder), kind)
          t.luma += performance.now() - start
          if (displayDue()) await displayTurn()
          return
        }
        if (cells && display) {
          display.put(n, kind, (layer) => cells.pack(bytes, layer))
          t.luma += performance.now() - start
          return
        }
        const frame = keep === 'card' ? undefined : link
          ? spare ?? options.spareLuma32?.pop() ?? storage(device, W * H * 4)
          : storage(device, W * H * (onCut && options.capture?.extend() ? 4 : 2))
        if (frame) {
          spare = undefined
          luma.get(n)?.destroy()
          luma.set(n, frame)
          if (cuts && onCut) {
            onCut(n, cuts.prepare(bytes, frame, slot?.verified, options.capture), kind)
            t.luma += performance.now() - start
            return
          }
          if (link) {
            const allowance = options.keepInputBytes ?? 0
            const held = (allowance > 0 || options.scanned?.size) && feed.holds?.(n, bytes)
            const previous = held ? options.scanned?.get(n) : undefined
            link(bytes, frame, held ? allowance : 0, previous)
            if (previous) {
              // The queue reads the packed words before the next command writes this buffer.
              options.scanned!.delete(n)
              spare = previous.frame
            }
            t.luma += performance.now() - start
            return
          }
        }
        const pixels = native ? native.convert(bytes, undefined, fused ? frame : undefined) : input!
        if (!native) device.queue.writeBuffer(pixels, 0, bytes)
        if (typeof keep === 'function') {
          toLuma?.(pixels, row, frame!)
          if (keep(n)) {
            const texture = device.createTexture({ size: [W, H], format: native ? 'rgba16uint' : 'rgba8unorm', usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC })
            rgba.set(n, texture)
            if (native) {
              const enc = device.createCommandEncoder()
              enc.copyBufferToTexture({ buffer: pixels, bytesPerRow: W * 8 }, { texture }, [W, H])
              device.queue.submit([enc.finish()])
            } else device.queue.writeTexture({ texture }, bytes, { bytesPerRow: W * 4 }, [W, H])
          }
        }
        t.luma += performance.now() - start
        options.onCard?.(n, pixels, kind)
      }, t)
      group?.end()
      if (!queued || read.verdict !== 'frames') {
        const l0 = performance.now()
        await reader.untilClosed(onSubmittedWorkDone(device.queue))
        t.luma += performance.now() - l0
      } else if (upload && displayDue()) await displayTurn()
    } catch (error) {
      group?.cancel(error)
      drop()
      throw error
    }
    t.wall = performance.now() - w0
    const { verdict, rejected, failed, passes, flushed } = read
    if (verdict === 'refused') {
      drop()
      return { first, last, verdict, luma: [], rgba: new Map(), rejected, failed, passes, flushed, ms: t }
    }
    const frames = luma.size ? Array.from({ length: last - first + 1 }, (_, k) => luma.get(first + k)!) : []
    return { first, last, verdict, luma: frames, rgba, rejected, failed, passes, flushed, ms: t }
  }

  // The order samples a few frames per track. Keep checked planes on the host and expand only one set of
  // samples at a time. These reads share the same decoder as range and run between its calls.
  const planes = native && { read: reader.range, convert: native.convert, foreground: native.foreground, retain: native.retain }
  return { range, close, planes, slide: reader.slide, buffered: reader.buffered, covered: reader.covered }
}
export type FrameSource = Awaited<ReturnType<typeof frameSource>>
