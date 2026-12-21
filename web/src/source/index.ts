import type { Gpu } from '../device.ts'
import type { FrameReader, Kind, ReadOptions, Stages, WritableFrame } from './decode.ts'
import type { Row } from './host.ts'

import { gpuWait } from '../completion.ts'
import { bind, pipeline, storage, uniform } from '../device.ts'
import { stamps } from '../pace.ts'
import { H, W } from '../host.ts'
import { arithmetic } from '../wgsl/arithmetic.ts'
import rgbaWgsl from '../wgsl/rgba.wgsl?raw'
import { frameReader, stages } from './decode.ts'
import { FRAME_BYTES, lumaParams, UNIT } from './host.ts'
import { i420On } from './i420.ts'
import { sourceSize } from './size.ts'

export type { Check, Feed, Kind, Stages, Unit } from './decode.ts'

export type Options = ReadOptions & {
  /** Unused full precision luma buffers on this device. A linking read takes ownership
   * of each buffer it removes and overwrites every pixel before handing it on. */
  spareLuma32?: GPUBuffer[]
  /** Read native I420 planes. The card consumer gets the converted RGBA16 buffer. */
  native?: boolean
  /** Keep luma in a separate pass to measure it alone (timestamp queries, where the device has them). */
  timed?: boolean
  /** Checked bytes, RGBA or native I420. The reader may overwrite them on return unless the consumer replaces slot.data. */
  into?: (n: number, bytes: Uint8Array, row: Row, kind: Kind, slot?: WritableFrame) => void
  /** each frame handed on, once its RGBA is in this source's buffer on the card: a caller on the same device may copy it
   * in a submit of its own made before this returns (the next frame is written over it after; wire1: the cut scan) */
  onCard?: (n: number, rgba: GPUBuffer, kind: Kind) => void
  /** make each frame's luma (the scout's; default true): a page that plays from a record needs none */
  luma?: boolean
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
  const makeLuma = options.luma !== false
  if (options.display && (makeLuma || !options.native && options.onCard)) throw new Error('Display reads cannot supply analysis buffers.')
  const fused = !!options.native && makeLuma && !options.timed
  const pipe = makeLuma && !fused ? await pipeline(device, 'rgba', arithmetic() + '\n' + rgbaWgsl) : undefined
  const web = options.native && feed.planes ? undefined : frameReader(feed, options, options.native ? 'i420' : 'rgba')
  const reader: FrameReader = web ?? feed.planes!(feed, options)
  const native = options.native ? await i420On(g, feed.depth, fused, sourceSize(feed.config), options.display, options.display?.compact)
    .catch((error: unknown) => { reader.close(); throw error }) : undefined
  const unit = pipe && storage(device, UNIT)
  const clock = pipe && options.timed && g.timestamps ? stamps(device) : undefined
  const timings: Promise<void>[] = []
  const input = !native && (pipe || options.onCard) ? storage(device, FRAME_BYTES) : undefined
  const rows = new Map<string, GPUBuffer>()
  const rowBuffer = (row: Row) => {
    const key = row.join()
    if (!rows.has(key)) rows.set(key, uniform(device, lumaParams(row, !!native)))
    return rows.get(key)!
  }

  const toLuma = pipe && (async (pixels: GPUBuffer, row: Row, luma: GPUBuffer, t: Stages) => {
    const slot = clock && await reader.untilClosed(clock.take())
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass(slot ? { timestampWrites: slot.writes } : undefined)
    pass.setPipeline(pipe)
    pass.setBindGroup(0, bind(device, pipe, [pixels, unit, rowBuffer(row), luma]))
    pass.dispatchWorkgroups(Math.min(65535, Math.ceil(W * H / 2 / 256)), Math.ceil(W * H / 2 / 256 / 65535))
    pass.end()
    slot?.encode(encoder)
    device.queue.submit([encoder.finish()])
    if (slot) {
      const timing = slot.read().then(([a, b]) => { if (b >= a) t.lumaGpu += Number(b - a) / 1e6 })
      void timing.catch(() => undefined)
      timings.push(timing)
    }
  })

  /** Frames first .. last. A function keeps selected RGBA textures beside the luma. With `card`, upload the
   * checked frames for `onCard` alone. `draw` queues one verified native frame for immediate
   * display. The caller must await the draw on this same queue before publishing its image.
   * `float32` on a native scan returns only the linking luma and skips the RGBA callback.
   * Discard all copies on refusal. */
  const range = async (first: number, last: number, mode: 'card' | 'draw' | 'float32' | ((n: number) => boolean) = () => false): Promise<Got> => {
    if (mode === 'draw' && (first !== last || !native || makeLuma)) throw new Error('draw needs one native display frame')
    const keep = mode === 'draw' ? 'card' : mode
    if (keep === 'card' && !options.onCard) throw new Error('card range needs an onCard consumer')
    const t = stages()
    const w0 = performance.now()
    let link: ((data: Uint8Array, frame: GPUBuffer) => void) | undefined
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
    let read
    try {
      read = await reader.range(first, last, async (n, bytes, row, kind, slot) => {
        options.into?.(n, bytes, row, kind, slot)
        if (keep !== 'card' && !makeLuma) return
        const start = performance.now()
        const frame = keep === 'card' ? undefined : link
          ? options.spareLuma32?.pop() ?? storage(device, W * H * 4)
          : storage(device, W * H * 2)
        if (frame) {
          luma.get(n)?.destroy()
          luma.set(n, frame)
          if (link) {
            link(bytes, frame)
            t.luma += performance.now() - start
            return
          }
        }
        const pixels = native ? native.convert(bytes, undefined, fused ? frame : undefined) : input!
        if (!native) device.queue.writeBuffer(pixels, 0, bytes)
        if (typeof keep === 'function') {
          if (toLuma) await toLuma(pixels, row, frame!, t)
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
      if (mode !== 'draw' || read.verdict !== 'frames') {
        const l0 = performance.now()
        await reader.untilClosed(Promise.all([gpuWait(device, device.queue.onSubmittedWorkDone()), ...timings.splice(0)]))
        t.luma += performance.now() - l0
      }
    } catch (error) {
      timings.length = 0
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

  const close = () => {
    reader.close()
    native?.destroy()
    for (const b of [unit, input, ...rows.values()]) b?.destroy()
  }

  // The order samples a few frames per track. Keep checked planes on the host and expand only one set of
  // samples at a time. These reads share the same decoder as range and run between its calls.
  const planes = native && { read: reader.range, convert: native.convert, foreground: native.foreground, retain: native.retain }
  return { range, close, keyBefore: reader.keyBefore, planes, slide: reader.slide, buffered: reader.buffered }
}
export type FrameSource = Awaited<ReturnType<typeof frameSource>>
