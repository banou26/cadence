import type { Gpu } from '../device.ts'
import type { Feed, Kind, Stages } from './decode.ts'
import type { CutWriter } from './i420.ts'
import { largePicture, sourceSize, type Size } from './size.ts'
import type { Got } from './index.ts'

import { mapAsync } from '@banou/ponyfill/webgpu'
import { bind, pipeline, storage } from '../device.ts'
import { H, W } from '../host.ts'
import extCutWgsl from '../wgsl/ext-cut.wgsl?raw'
import { checkSlide, keyIndex, LEAD, readerLife, stages, untilAbort } from './decode.ts'

const QUEUED = 8
const WARM = -1
const CAL_W = 60
const CAL_H = 34
const CAL_N = CAL_W * CAL_H

const srgbToLin = (c: number) => {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)
}

const linToBt709 = (v: number) => {
  return v < 0.018 ? 4.5 * v : 1.099 * Math.pow(v, 0.45) - 0.099
}

const calChannel = (v: number, mode: number) => {
  const c = Math.max(0, Math.min(1, v))
  if (mode === 0 || c === 0 || c === 1) return c
  const l = srgbToLin(c)
  if (mode === 1) return Math.pow(l, 1 / 1.961)
  if (mode === 2) return linToBt709(l)
  return Math.pow(l, 1 / 2.2)
}

/** Convert an 8-bit Y plane sample to normalized [0, 1] BT.709 video luma. */
export const lumaCodeToUnit = (code: number, fullRange: boolean) =>
  fullRange ? Math.max(0, Math.min(1, code / 255)) : Math.max(0, Math.min(1, (code - 16) / 219))

/** Pick the transfer-curve calibration mode (0..3) that minimizes luma MAE (in 8-bit codes) against native Y. */
export const chooseCalMode = (rgba: Float32Array, yRef: Float32Array): { mode: number, mae: number } => {
  const n = Math.min(yRef.length, Math.floor(rgba.length / 4))
  if (n <= 0) return { mode: 0, mae: 999 }
  let bestMode = 0
  let bestMae = Infinity
  for (let mode = 0; mode < 4 && bestMae !== 0; mode++) {
    let sum = 0
    for (let i = 0; i < n; i++) {
      const o = i * 4
      const r = calChannel(rgba[o]!, mode)
      const g = rgba[o + 1] === rgba[o] ? r : calChannel(rgba[o + 1]!, mode)
      const b = rgba[o + 2] === rgba[o + 1] ? g : calChannel(rgba[o + 2]!, mode)
      const y = Math.max(0, Math.min(1, 0.2126 * r + 0.7152 * g + 0.0722 * b))
      sum += Math.abs(y - yRef[i]!) * 255
      // The earlier curve wins ties. Dividing by the full count makes
      // every partial score a lower bound on the final mean error.
      if (sum / n >= bestMae) break
    }
    if (mode === 0 && !Number.isFinite(sum)) return { mode: 0, mae: Infinity }
    const mae = sum / n
    if (mae < bestMae) {
      bestMae = mae
      bestMode = mode
    }
  }
  return { mode: bestMode, mae: bestMae }
}

/** Default calibration mode when VideoFrame.copyTo cannot supply a native Y plane (for example macOS HEVC IOSurface). */
export const defaultCalMode = (
  transfer: VideoTransferCharacteristics | null | undefined,
  fullRange: boolean | null | undefined,
  userAgent: string,
): number => {
  if (transfer === 'iec61966-2-1') return 0
  if (transfer === 'bt709' && !fullRange) return /Mac OS X|Macintosh/i.test(userAgent) ? 1 : 2
  return 0
}

/** Whether this source and adapter can try a texture scan before checking decoder support. */
export const mayUseTextures = (
  config: VideoDecoderConfig, size: Size, vendor: string | undefined, nativePlanes: boolean,
): boolean => {
  if (typeof VideoDecoder === 'undefined') return false
  const codec = config.codec ?? ''
  if (codec.startsWith('avc1.')) {
    // Reopening AVC after the ordered probe failed can return frame 2 before
    // frame 1. On NVIDIA the verified plane reader is also faster.
    if (!nativePlanes || vendor === 'nvidia') return false
  } else {
    // Opaque HEVC textures can agree with a second read yet carry an older drawing.
    if (vendor !== 'apple' || !(codec.startsWith('hvc1.') || codec.startsWith('hev1.'))) return false
  }
  return size.width > 960 && size.height > 540 && !largePicture(size)
}

/** Select a supported external-texture scan in the measured resolution and device range. */
export const canZeroCopy = async (
  config: VideoDecoderConfig, size: Size, vendor: string | undefined, nativePlanes: boolean,
): Promise<VideoDecoderConfig | undefined> => {
  if (!mayUseTextures(config, size, vendor, nativePlanes)) return
  const hwConfig: VideoDecoderConfig = { ...config }
  delete hwConfig.hardwareAcceleration
  try {
    const sup = await VideoDecoder.isConfigSupported(hwConfig)
    return sup.supported ? hwConfig : undefined
  } catch {
    return
  }
}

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

export type ExtScanOptions = {
  signal?: AbortSignal
  ordered?: boolean
  gate?: () => Promise<void> | undefined
  onCut: (n: number, encode: CutWriter, kind: Kind) => void
}

/** Hardware WebCodecs scan source using zero-copy importExternalTexture into cutScan and f16 luma. */
export const extScanSource = async (g: Gpu, feed: Feed, hwConfig: VideoDecoderConfig, options: ExtScanOptions) => {
  const { device } = g
  const { signal } = options
  signal?.throwIfAborted()
  const programs = Promise.all([
    pipeline(device, 'ext cutScan', extCutWgsl, {}, 'extCutScan'),
    pipeline(device, 'ext verify', extCutWgsl, {}, 'extVerify'),
    pipeline(device, 'ext calSample', extCutWgsl, {}, 'extCalSample'),
  ])
  const [pCut, pVer, pCal] = await (signal ? untilAbort(signal)(programs) : programs)
  signal?.throwIfAborted()
  const { signal: lifeSignal, untilClosed, abort } = readerLife()
  const samp = device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  })
  const calWord = new Uint32Array(4)

  const avc = feed.config.codec.startsWith('avc1.')
  const { width, height } = sourceSize(feed.config)
  const { displayAspectWidth, displayAspectHeight } = feed.config
  const invalid = new Error('Unexpected picture in the external scan.')
  let colour: VideoColorSpace | undefined, format: VideoPixelFormat | null
  let calibrated = false
  let calMode = 0
  let index = keyIndex(feed)
  let times = stampIndex(feed)
  const queue: VideoFrame[] = []
  const errors: string[] = []
  let waiters: (() => void)[] = []
  const poke = () => {
    const woken = waiters
    waiters = []
    for (const w of woken) w()
  }
  const wait = () => new Promise<void>((resolve) => { waiters.push(resolve) })

  const make = () => {
    const d = new VideoDecoder({
      output: (frame) => {
        if (lifeSignal.aborted || d !== decoder) frame.close()
        else queue.push(frame)
        poke()
      },
      error: (error) => {
        if (d === decoder) errors.push(`${error.name}: ${error.message}`)
        poke()
      },
    })
    try {
      d.addEventListener('dequeue', poke)
      d.configure(hwConfig)
      return d
    } catch (error) {
      if (d.state !== 'closed') d.close()
      throw error
    }
  }

  let decoder = make()
  const buffers: GPUBuffer[] = []
  const close = () => {
    if (lifeSignal.aborted) return
    signal?.removeEventListener('abort', close)
    abort()
    poke()
    for (const f of queue.splice(0)) f.close()
    if (decoder.state !== 'closed') decoder.close()
    for (const b of buffers) b.destroy()
  }
  const buffer = (size: number, usage: GPUBufferUsageFlags) => {
    const b = device.createBuffer({ size, usage })
    buffers.push(b)
    return b
  }
  let calBuf: GPUBuffer, calOut: GPUBuffer, calRead: GPUBuffer, errOut: GPUBuffer, errRead: GPUBuffer
  try {
    calBuf = buffer(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
    calOut = buffer(CAL_N * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    calRead = buffer(CAL_N * 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)
    errOut = buffer(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST)
    errRead = buffer(4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)
    signal?.throwIfAborted()
  } catch (error) {
    close()
    throw error
  }
  signal?.addEventListener('abort', close, { once: true })

  let next = 0
  let handled = -1
  let fresh = true
  let used = false
  let warm = false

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

  const ok = () => !lifeSignal.aborted && !errors.length && decoder.state === 'configured'

  const calibrate = async (frame: VideoFrame) => {
    const fmt = frame.format
    if (fmt === 'NV12' || fmt === 'I420') {
      // Submit external texture sampling synchronously before any await.
      const ext = device.importExternalTexture({ source: frame })
      const enc = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pCal)
      pass.setBindGroup(0, bind(device, pCal, [ext, samp, calOut]))
      pass.dispatchWorkgroups(4, 3)
      pass.end()
      enc.copyBufferToBuffer(calOut, 0, calRead, 0, CAL_N * 16)
      device.queue.submit([enc.finish()])

      const raw = new Uint8Array(frame.allocationSize())
      const [layout] = await Promise.all([
        untilClosed(frame.copyTo(raw)),
        untilClosed(mapAsync(calRead, device.queue, GPUMapMode.READ)),
      ])
      lifeSignal.throwIfAborted()
      let rgba: Float32Array
      try {
        rgba = new Float32Array(calRead.getMappedRange().slice(0))
      } finally {
        calRead.unmap()
      }
      const stride = layout[0]!.stride
      const offset = layout[0]!.offset
      // copyTo defaults to the visible rectangle. The layout already starts at its origin.
      const vw = frame.visibleRect?.width ?? frame.codedWidth
      const vh = frame.visibleRect?.height ?? frame.codedHeight
      const full = frame.colorSpace.fullRange === true
      const yRef = new Float32Array(CAL_N)
      for (let gy = 0; gy < CAL_H; gy++) {
        const y = Math.min(vh - 1, Math.floor(((gy * 32 + 16) * vh) / H))
        for (let gx = 0; gx < CAL_W; gx++) {
          const x = Math.min(vw - 1, Math.floor(((gx * 32 + 16) * vw) / W))
          const code = raw[offset + y * stride + x]!
          yRef[gy * CAL_W + gx] = lumaCodeToUnit(code, full)
        }
      }
      const picked = chooseCalMode(rgba, yRef)
      if (!Number.isFinite(picked.mae) || picked.mae >= 2.0) {
        throw new Error(`Zero-copy luma calibration MAE too high: ${picked.mae.toFixed(2)}`)
      }
      calMode = picked.mode
    } else {
      const ua = typeof navigator !== 'undefined' ? navigator.userAgent : ''
      calMode = defaultCalMode(frame.colorSpace.transfer, frame.colorSpace.fullRange, ua)
    }
    calWord[0] = calMode
    device.queue.writeBuffer(calBuf, 0, calWord)
    colour = frame.colorSpace
    format = fmt
    calibrated = true
  }

  const checkPicture = (frame: VideoFrame) => {
    const { visibleRect, displayWidth, displayHeight, colorSpace: c } = frame
    if (visibleRect?.width !== width || visibleRect.height !== height ||
        (displayWidth !== width || displayHeight !== height) && (!displayAspectWidth || !displayAspectHeight ||
          Math.abs(displayWidth - displayHeight * displayAspectWidth / displayAspectHeight) > 1)) throw invalid
    const transfer: string | null = c.transfer
    if (transfer === 'pq' || transfer === 'hlg' ||
        colour && (colour.transfer !== transfer || colour.fullRange !== c.fullRange || colour.matrix !== c.matrix ||
          colour.primaries !== c.primaries || format !== frame.format)) throw invalid
  }

  const verifyHeld = (held: { frame: VideoFrame, luma: GPUBuffer }) => {
    try {
      const ext = device.importExternalTexture({ source: held.frame })
      const enc = device.createCommandEncoder()
      const pass = enc.beginComputePass()
      pass.setPipeline(pVer)
      pass.setBindGroup(0, bind(device, pVer, [ext, samp, held.luma, errOut, calBuf]))
      pass.dispatchWorkgroups(Math.ceil(W / 64), Math.ceil(H / 64))
      pass.end()
      device.queue.submit([enc.finish()])
    } finally {
      held.frame.close()
    }
  }

  const slide = (more: Feed, removed: number) => {
    lifeSignal.throwIfAborted()
    checkSlide(feed, more, removed, next)
    index = keyIndex(more)
    times = stampIndex(more)
    feed = more
    next -= removed
    handled -= removed
  }

  const covered = (first: number, last: number) => {
    const capacity = feed.units.length - LEAD
    if (next > capacity || first < 0 || last < first || last >= index.unitOf.length) return false
    for (let n = first; n <= last; n++) if (index.unitOf[n]! + LEAD > capacity) return false
    return true
  }

  const range = async (first: number, last: number): Promise<Got> => {
    lifeSignal.throwIfAborted()
    const t: Stages = stages()
    const w0 = performance.now()
    const want = Array.from({ length: last - first + 1 }, (_, k) => first + k)
    const wanted = new Set(want)
    const flushed: number[] = []
    const luma = new Map<number, GPUBuffer>()
    let held: { n: number, frame: VideoFrame, luma: GPUBuffer } | undefined
    const drop = () => {
      for (const b of luma.values()) b.destroy()
      luma.clear()
    }
    const refuse = (failed: number[], tail: number[] = []): Got => {
      drop()
      return { first, last, verdict: 'refused', luma: [], rgba: new Map(), rejected: failed, failed, passes: 1, flushed: tail, ms: t }
    }
    const step = async () => {
      lifeSignal.throwIfAborted()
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
    const handle = async (frame: VideoFrame, drained: boolean) => {
      const n = times && frame.timestamp !== WARM ? times.get(frame.timestamp) : frame.timestamp
      if (n === undefined || !Number.isSafeInteger(n) || n < WARM || n >= feed.units.length) throw invalid
      handled = Math.max(handled, n)
      t.frames++
      if (held) {
        const g = options.gate?.()
        if (g) await untilClosed(g)
        lifeSignal.throwIfAborted()
        const prev = held
        held = undefined
        verifyHeld(prev)
      }
      if (!wanted.has(n)) return
      // AVC can release an earlier picture under the requested timestamp on flush.
      // Even a second read of that surface would agree.
      if (drained && avc) {
        flushed.push(n)
        return
      }
      checkPicture(frame)
      wanted.delete(n)
      const g = options.gate?.()
      if (g) await untilClosed(g)
      lifeSignal.throwIfAborted()
      if (!calibrated) await calibrate(frame)
      lifeSignal.throwIfAborted()

      const l0 = performance.now()
      const frameBuf = storage(device, W * H * 2)
      luma.set(n, frameBuf)
      // Import and submit cutScan synchronously inside the same task so GPUExternalTexture stays valid.
      const ext = device.importExternalTexture({ source: frame })
      const kind: Kind = { format: frame.format, matrix: 'bt709', native: true, depth: feed.depth }
      options.onCut(n, (pass, small, slot) => {
        pass.setPipeline(pCut)
        pass.setBindGroup(0, bind(device, pCut, [ext, samp, small, frameBuf, slot, calBuf]))
        pass.dispatchWorkgroups(W / 64, H / 8)
      }, kind)
      t.luma += performance.now() - l0
      t.reads++
      held = { n, frame, luma: frameBuf }
    }
    const takeOne = async (drained = false) => {
      const frame = queue.shift()!
      try {
        await handle(frame, drained)
      } finally {
        if (held?.frame !== frame) frame.close()
      }
    }
    const flush = async () => {
      const d0 = performance.now()
      while (ok() && decoder.decodeQueueSize > 0) {
        await wait()
        while (queue.length) await takeOne()
      }
      lifeSignal.throwIfAborted()
      if (!ok()) return
      await untilClosed(decoder.flush().catch((e: Error) => { errors.push(`flush ${e.name}: ${e.message}`) }))
      t.decode += performance.now() - d0
      while (queue.length) await takeOne(true)
      fresh = true
    }

    try {
      const key = index.keyBefore(first)
      if (fresh || first <= handled || next < key) {
        reset()
        next = feed.units[key]!.n === first && first > 0 ? index.keyBefore(first - 1) : key
        // A duplicate HEVC key can displace the following pictures while their timestamps still agree.
        warm = avc && feed.units[next]!.n === first
      }

      const clr = device.createCommandEncoder()
      clr.clearBuffer(errOut, 0, 4)
      device.queue.submit([clr.finish()])

      const end = Math.min(feed.units.length, Math.max(...want.map((n) => index.unitOf[n]!)) + LEAD)
      while (wanted.size && (queue.length || next < end) && ok()) {
        while (queue.length && wanted.size) await takeOne()
        if (wanted.size && next < end) await step()
      }
      if (wanted.size && ok()) await flush()
      // Match the native reader. Verify the last surface after the decoder releases
      // its successor, leaving that picture in the queue for the next range.
      if (held && !fresh) {
        const stop = Math.min(feed.units.length, next + LEAD)
        while (!queue.length && next < stop && ok()) await step()
        if (!queue.length && ok()) await flush()
      }
      lifeSignal.throwIfAborted()
      if (held) {
        const prev = held
        held = undefined
        verifyHeld(prev)
      }
      if (!ok()) {
        fresh = true
        drop()
        throw new Error(errors[0] ?? 'Hardware video decode failed.')
      }
      const enc = device.createCommandEncoder()
      enc.copyBufferToBuffer(errOut, 0, errRead, 0, 4)
      device.queue.submit([enc.finish()])
      await untilClosed(mapAsync(errRead, device.queue, GPUMapMode.READ))
      lifeSignal.throwIfAborted()
      let errCount = 0
      try {
        errCount = new Uint32Array(errRead.getMappedRange())[0]!
      } finally {
        errRead.unmap()
      }
      t.wall = performance.now() - w0
      // A verified first cut may close the preceding shot before an AVC flush-only tail.
      // A mismatch anywhere in this batch invalidates that exception.
      if (errCount > 0) return refuse(want)
      if (wanted.size) return refuse([...wanted], flushed)
      const frames = want.map((n) => luma.get(n)!)
      return { first, last, verdict: 'frames', luma: frames, rgba: new Map(), rejected: [], failed: [], passes: 1, flushed: [], ms: t }
    } catch (error) {
      if (held) {
        held.frame.close()
        held = undefined
      }
      close()
      if (error === invalid) return refuse(want)
      drop()
      throw error
    }
  }

  return { range, close, slide, covered, planes: undefined, buffered: undefined }
}
export type ExtScanSource = Awaited<ReturnType<typeof extScanSource>>
