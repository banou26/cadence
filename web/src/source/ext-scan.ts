import type { Gpu } from '../device.ts'
import type { Feed, Kind, Stages } from './decode.ts'
import type { CutWriter } from './i420.ts'
import { largePicture, type Size } from './size.ts'
import type { Got } from './index.ts'

import { bind, pipeline, storage } from '../device.ts'
import { H, W } from '../host.ts'
import extCutWgsl from '../wgsl/ext-cut.wgsl?raw'
import { checkSlide, keyIndex, LEAD, readerLife, stages } from './decode.ts'

const QUEUED = 8
const WARM = -1
const CAL_W = 60
const CAL_H = 34
const CAL_N = CAL_W * CAL_H

const srgbToLin = (v: number) => {
  const c = Math.max(0, Math.min(1, v))
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)
}

const linToBt709 = (l: number) => {
  const v = Math.max(0, l)
  return v < 0.018 ? 4.5 * v : 1.099 * Math.pow(v, 0.45) - 0.099
}

const calChannel = (v: number, mode: number) => {
  const c = Math.max(0, Math.min(1, v))
  if (mode === 0) return c
  const l = srgbToLin(c)
  if (mode === 1) return Math.pow(Math.max(0, l), 1 / 1.961)
  if (mode === 2) return linToBt709(l)
  return Math.pow(Math.max(0, l), 1 / 2.2)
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
  for (let mode = 0; mode < 4; mode++) {
    let sum = 0
    for (let i = 0; i < n; i++) {
      const o = i * 4
      const r = calChannel(rgba[o]!, mode)
      const g = calChannel(rgba[o + 1]!, mode)
      const b = calChannel(rgba[o + 2]!, mode)
      const y = Math.max(0, Math.min(1, 0.2126 * r + 0.7152 * g + 0.0722 * b))
      sum += Math.abs(y - yRef[i]!) * 255
    }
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

/** Return a hardware-capable WebCodecs config for zero-copy external-texture scanning above 540p, or undefined. */
export const canZeroCopy = async (config: VideoDecoderConfig, size: Size): Promise<VideoDecoderConfig | undefined> => {
  if (typeof VideoDecoder === 'undefined') return
  const codec = config.codec ?? ''
  if (!codec.startsWith('avc1.') && !codec.startsWith('hvc1.') && !codec.startsWith('hev1.')) return
  if (size.width <= 960 || size.height <= 540 || largePicture(size)) return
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
  const { signal: lifeSignal, untilClosed, abort } = readerLife()
  const stop = () => {
    if (!lifeSignal.aborted) {
      signal?.removeEventListener('abort', stop)
      abort()
      poke()
      for (const f of queue.splice(0)) f.close()
      if (decoder.state !== 'closed') decoder.close()
    }
  }
  signal?.addEventListener('abort', stop, { once: true })

  const [pCut, pVer, pCal] = await Promise.all([
    pipeline(device, 'ext cutScan', extCutWgsl, {}, 'extCutScan'),
    pipeline(device, 'ext verify', extCutWgsl, {}, 'extVerify'),
    pipeline(device, 'ext calSample', extCutWgsl, {}, 'extCalSample'),
  ])
  lifeSignal.throwIfAborted()

  const samp = device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
  })
  const calBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const calOut = device.createBuffer({ size: CAL_N * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC })
  const calRead = device.createBuffer({ size: CAL_N * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const errOut = device.createBuffer({ size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
  const errRead = device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const calWord = new Uint32Array(4)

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
    if (calibrated) return
    const tr: string | null = frame.colorSpace.transfer
    if (tr === 'pq' || tr === 'hlg') throw new Error(`Unsupported zero-copy HDR transfer: ${tr}`)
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
        untilClosed(calRead.mapAsync(GPUMapMode.READ)),
      ])
      let rgba: Float32Array
      try {
        rgba = new Float32Array(calRead.getMappedRange().slice(0))
      } finally {
        calRead.unmap()
      }
      const stride = layout[0]!.stride
      const offset = layout[0]!.offset
      const vx = frame.visibleRect?.x ?? 0
      const vy = frame.visibleRect?.y ?? 0
      const vw = frame.visibleRect?.width ?? frame.codedWidth
      const vh = frame.visibleRect?.height ?? frame.codedHeight
      const full = frame.colorSpace.fullRange === true
      const yRef = new Float32Array(CAL_N)
      for (let gy = 0; gy < CAL_H; gy++) {
        const y = vy + Math.min(vh - 1, Math.floor(((gy * 32 + 16) * vh) / H))
        for (let gx = 0; gx < CAL_W; gx++) {
          const x = vx + Math.min(vw - 1, Math.floor(((gx * 32 + 16) * vw) / W))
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
    calibrated = true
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

  const close = () => {
    stop()
    calBuf.destroy()
    calOut.destroy()
    calRead.destroy()
    errOut.destroy()
    errRead.destroy()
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
    const key = index.keyBefore(first)
    if (fresh || first <= handled || next < key) {
      reset()
      next = feed.units[key]!.n === first && first > 0 ? index.keyBefore(first - 1) : key
      warm = feed.units[next]!.n === first
    }

    const clr = device.createCommandEncoder()
    clr.clearBuffer(errOut, 0, 4)
    device.queue.submit([clr.finish()])

    const luma = new Map<number, GPUBuffer>()
    let held: { n: number, frame: VideoFrame, luma: GPUBuffer } | undefined
    const drop = () => {
      for (const b of luma.values()) b.destroy()
      luma.clear()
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
    const handle = async (frame: VideoFrame) => {
      const n = times && frame.timestamp !== WARM ? times.get(frame.timestamp) : frame.timestamp
      if (n === undefined) throw new Error('Unexpected decoded timestamp.')
      handled = Math.max(handled, n)
      t.frames++
      if (held) {
        const prev = held
        held = undefined
        const g = options.gate?.()
        if (g) await untilClosed(g)
        lifeSignal.throwIfAborted()
        verifyHeld(prev)
      }
      if (!wanted.has(n)) return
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
    const takeOne = async () => {
      const frame = queue.shift()!
      try {
        await handle(frame)
      } finally {
        if (held?.frame !== frame) frame.close()
      }
    }

    try {
      const end = Math.min(feed.units.length, Math.max(...want.map((n) => index.unitOf[n]!)) + LEAD)
      while (wanted.size && (queue.length || next < end) && ok()) {
        while (queue.length && wanted.size) await takeOne()
        if (wanted.size && next < end) await step()
      }
      if (wanted.size && ok()) {
        const d0 = performance.now()
        while (ok() && decoder.decodeQueueSize > 0) {
          await wait()
          while (queue.length) await takeOne()
        }
        lifeSignal.throwIfAborted()
        await untilClosed(decoder.flush().catch((e: Error) => { errors.push(`flush ${e.name}: ${e.message}`) }))
        t.decode += performance.now() - d0
        while (queue.length) await takeOne()
        fresh = true
      }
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
      if (wanted.size) {
        drop()
        return { first, last, verdict: 'refused', luma: [], rgba: new Map(), rejected: [...wanted], failed: [...wanted], passes: 1, flushed: [], ms: t }
      }
      const enc = device.createCommandEncoder()
      enc.copyBufferToBuffer(errOut, 0, errRead, 0, 4)
      device.queue.submit([enc.finish()])
      await untilClosed(errRead.mapAsync(GPUMapMode.READ))
      let errCount = 0
      try {
        errCount = new Uint32Array(errRead.getMappedRange())[0]!
      } finally {
        errRead.unmap()
      }
      t.wall = performance.now() - w0
      if (errCount > 0) {
        drop()
        return { first, last, verdict: 'refused', luma: [], rgba: new Map(), rejected: want, failed: want, passes: 1, flushed: [], ms: t }
      }
      const frames = want.map((n) => luma.get(n)!)
      return { first, last, verdict: 'frames', luma: frames, rgba: new Map(), rejected: [], failed: [], passes: 1, flushed: [], ms: t }
    } catch (error) {
      if (held) {
        held.frame.close()
        held = undefined
      }
      drop()
      throw error
    }
  }

  return { range, close, slide, covered, planes: undefined, buffered: undefined }
}
export type ExtScanSource = Awaited<ReturnType<typeof extScanSource>>
