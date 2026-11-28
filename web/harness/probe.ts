import type { Gpu } from '../src/device.ts'

import { bind, open, pipeline, scoped, storage } from '../src/device.ts'
import { WHITE } from '../src/host.ts'
import busyWgsl from './busy.wgsl?raw'
import externalWgsl from './external.wgsl?raw'

// What the browser gives for the source's frames (spec 2.2, P1 to P5): which decoder takes the stream, what comes out,
// how fast, and what each way into WebGPU delivers against the frames the reference decodes. Measurement only: the
// engine's own way in is written in src/source once this has answered.

type Unit = { offset: number, size: number, key: boolean, n: number }
type Clip = { codec: string, stream: Record<string, string | number>, units: Unit[], data: Uint8Array }
type Accel = 'no-preference' | 'prefer-hardware' | 'prefer-software'

const clips = new Map<string, Promise<Clip>>()
const clip = (name: string) => {
  if (!clips.has(name)) {
    clips.set(name, (async () => {
      const index = await (await fetch(`/golden/clips/${name}.json`)).json()
      const data = new Uint8Array(await (await fetch(`/golden/clips/${name}.es`)).arrayBuffer())
      if (data.byteLength !== index.bytes) throw new Error(`${name}: ${data.byteLength} bytes, the index says ${index.bytes}`)
      return { ...index, data } as Clip
    })())
  }
  return clips.get(name)!
}

export const codecs = { hevc: 'hev1.2.4.L120.B0', h264: 'avc1.640028' } as Record<string, string>

const config = (c: Clip, hardwareAcceleration: Accel, codec = codecs[c.codec]!): VideoDecoderConfig =>
  ({ codec, hardwareAcceleration, codedWidth: Number(c.stream.width), codedHeight: Number(c.stream.height) })

export const support = async () => {
  const rows = []
  for (const codec of ['hev1.2.4.L120.B0', 'hvc1.2.4.L120.B0', 'hev1.1.6.L120.B0', 'avc1.640028']) {
    for (const hardwareAcceleration of ['no-preference', 'prefer-hardware', 'prefer-software'] as const) {
      const answer = await VideoDecoder.isConfigSupported({ codec, hardwareAcceleration, codedWidth: 1920, codedHeight: 1080 })
      rows.push({ codec, hardwareAcceleration, supported: answer.supported })
    }
  }
  return { userAgent: navigator.userAgent, rows }
}

type Decoded = { fed: number, out: number, errors: string[], ms: number, firstAfter: number }

// Feeds `count` access units in decode order and hands every frame to `onFrame` one at a time, in output order; the
// frame is closed after it. At most 8 chunks wait in the decoder and 4 frames in the queue, so a hardware decoder's
// small pool of pictures is never held.
const decode = async (c: Clip, cfg: VideoDecoderConfig, count: number, onFrame: (frame: VideoFrame) => unknown): Promise<Decoded> => {
  const queue: VideoFrame[] = []
  const errors: string[] = []
  let out = 0
  let fed = 0
  let firstAfter = -1
  // the feeder and the consumer each wait here; one event wakes both, and each looks again at what it waits for
  let waiters: (() => void)[] = []
  const poke = () => { const woken = waiters; waiters = []; for (const wake of woken) wake() }
  const waitForPoke = () => new Promise<void>((resolve) => { waiters.push(resolve) })
  const decoder = new VideoDecoder({
    output: (frame) => {
      if (firstAfter < 0) firstAfter = fed
      queue.push(frame)
      poke()
    },
    error: (error) => { errors.push(`${error.name}: ${error.message}`); poke() },
  })
  decoder.addEventListener('dequeue', poke)
  const t0 = performance.now()
  decoder.configure(cfg)
  let flushed = false
  const consumer = (async () => {
    while (true) {
      const frame = queue.shift()
      if (frame) {
        try {
          await onFrame(frame)
        } finally {
          frame.close()
        }
        out++
        poke()
        continue
      }
      if (flushed || errors.length) return
      await waitForPoke()
    }
  })()
  for (const unit of c.units.slice(0, count)) {
    while ((decoder.decodeQueueSize >= 8 || queue.length >= 4) && !errors.length) await waitForPoke()
    if (errors.length || decoder.state === 'closed') break
    decoder.decode(new EncodedVideoChunk({ type: unit.key ? 'key' : 'delta', timestamp: unit.n, data: c.data.subarray(unit.offset, unit.offset + unit.size) }))
    fed++
  }
  if (!errors.length && decoder.state === 'configured') await decoder.flush().catch((e: Error) => errors.push(`flush ${e.name}: ${e.message}`))
  flushed = true
  poke()
  await consumer
  const ms = performance.now() - t0
  if (decoder.state !== 'closed') decoder.close()
  for (const frame of queue) frame.close()
  return { fed, out, errors, ms, firstAfter }
}

const describe = (frame: VideoFrame) => ({
  format: frame.format,
  codedWidth: frame.codedWidth,
  codedHeight: frame.codedHeight,
  displayWidth: frame.displayWidth,
  displayHeight: frame.displayHeight,
  colorSpace: frame.colorSpace.toJSON(),
})

/** P2: what comes out of one decoder configuration, over the first `count` units. */
export const formats = async (name: string, accel: Accel, count = 240) => {
  const c = await clip(name)
  const seen = new Map<string, number>()
  const stamps: number[] = []
  let first: ReturnType<typeof describe> | undefined
  const run = await decode(c, config(c, accel), count, (frame) => {
    const d = describe(frame)
    first ??= d
    const key = JSON.stringify(d)
    seen.set(key, (seen.get(key) ?? 0) + 1)
    stamps.push(frame.timestamp)
  })
  const expected = c.units.slice(0, count).map((u) => u.n).sort((a, b) => a - b)
  const inOrder = stamps.every((t, i) => i === 0 || t > stamps[i - 1]!)
  const missing = expected.filter((n) => !stamps.includes(n))
  return { name, accel, codec: config(c, accel).codec, ...run, first, kinds: [...seen].map(([k, v]) => ({ ...JSON.parse(k), frames: v })), inOrder, exact: stamps.every((t) => expected.includes(t)), missing: missing.slice(0, 20), missingCount: missing.length }
}

// ---- P3: the decode rate, alone and beside a canvas presenting and a compute load ----

const gpus = new Map<string, Promise<Gpu>>()
const gpuFor = (power: 'default' | 'low-power') => {
  if (!gpus.has(power)) gpus.set(power, open(power))
  return gpus.get(power)!
}

type Load = { gpu: Gpu, run: () => Promise<void>, ms: number, iterations: number }

const timed = async (g: Gpu, encode: (pass: GPUComputePassEncoder) => void) => {
  const { device } = g
  const set = device.createQuerySet({ type: 'timestamp', count: 2 })
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC })
  const read = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginComputePass({ timestampWrites: { querySet: set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } })
  encode(pass)
  pass.end()
  encoder.resolveQuerySet(set, 0, 2, resolve, 0)
  encoder.copyBufferToBuffer(resolve, 0, read, 0, 16)
  device.queue.submit([encoder.finish()])
  await read.mapAsync(GPUMapMode.READ)
  const [a, b] = new BigUint64Array(read.getMappedRange())
  const ms = Number(b! - a!) / 1e6
  read.unmap()
  for (const x of [read, resolve]) x.destroy()
  set.destroy()
  return ms
}

/** A compute pass that takes about `target` ms of GPU time (iterations calibrated by timestamp queries). */
const load = async (power: 'default' | 'low-power', target: number): Promise<Load> => {
  const gpu = await gpuFor(power)
  const { device } = gpu
  const pipe = await pipeline(device, 'busy', busyWgsl)
  const out = storage(device, 4 * 65536)
  const params = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
  const group = bind(device, pipe, [out, params])
  const encodeWith = (iterations: number) => (pass: GPUComputePassEncoder) => {
    device.queue.writeBuffer(params, 0, new Uint32Array([iterations, 0, 0, 0]))
    pass.setPipeline(pipe)
    pass.setBindGroup(0, group)
    pass.dispatchWorkgroups(256)
  }
  let iterations = 64
  let ms = await timed(gpu, encodeWith(iterations))
  for (let i = 0; i < 6; i++) {
    iterations = Math.max(1, Math.round(iterations * target / Math.max(ms, 0.01)))
    ms = await timed(gpu, encodeWith(iterations))
  }
  const run = async () => {
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    encodeWith(iterations)(pass)
    pass.end()
    device.queue.submit([encoder.finish()])
    await device.queue.onSubmittedWorkDone()
  }
  return { gpu, run, ms, iterations }
}

const presenter = async () => {
  const gpu = await gpuFor('default')
  const canvas = document.createElement('canvas')
  canvas.width = 1280
  canvas.height = 720
  document.body.append(canvas)
  const context = canvas.getContext('webgpu') as GPUCanvasContext
  context.configure({ device: gpu.device, format: navigator.gpu.getPreferredCanvasFormat() })
  let frames = 0
  let stop = false
  const t0 = performance.now()
  const draw = () => {
    if (stop) return
    const encoder = gpu.device.createCommandEncoder()
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [frames % 2, 0.2, 0.4, 1] }] })
    pass.end()
    gpu.device.queue.submit([encoder.finish()])
    frames++
    requestAnimationFrame(draw)
  }
  requestAnimationFrame(draw)
  return () => {
    stop = true
    canvas.remove()
    return { frames, hz: frames / ((performance.now() - t0) / 1000) }
  }
}

/** P3: frames a second over `count` units, each frame closed at once, best of `runs` after a warm-up. */
export const rate = async (name: string, accel: Accel, count: number, condition: { canvas?: boolean, loadMs?: number, power?: 'default' | 'low-power' } = {}, runs = 3) => {
  const c = await clip(name)
  const work = condition.loadMs ? await load(condition.power ?? 'default', condition.loadMs) : undefined
  const results = []
  for (let i = 0; i <= runs; i++) {
    const stopCanvas = condition.canvas ? await presenter() : undefined
    const run = await decode(c, config(c, accel), count, () => work?.run())
    const canvas = stopCanvas?.()
    results.push({ warmup: i === 0, fps: run.out / (run.ms / 1000), ...run, canvas })
  }
  const best = results.filter((r) => !r.warmup).sort((a, b) => b.fps - a.fps)[0]
  return { name, accel, count, condition, loadCalibrated: work && { ms: work.ms, iterations: work.iterations, info: work.gpu.info }, best, results }
}

// ---- P4 and P5: what each way into WebGPU delivers, against the reference's frames ----

const LUMA = [0.2126, 0.7152, 0.0722].map((w) => Math.fround(Math.fround(w) / Math.fround(65535)))
const GAIN = WHITE / 65535
const f16 = Math.f16round
const MARKS = [0.0625, 0.146, 0.25, 0.291, 0.5, 1.164, 2]

type Ref = { luma: Float32Array, rgb: Uint16Array, clipped: Uint8Array, y: Uint16Array, u: Uint16Array, v: Uint16Array }

const refs = new Map<string, Promise<Ref>>()
const ref = (name: string, n: number, width: number, height: number) => {
  const key = `${name}-${n}`
  if (!refs.has(key)) {
    refs.set(key, (async () => {
      const rgb = new Uint16Array(await (await fetch(`/golden/clips/${key}.rgb48`)).arrayBuffer())
      const yuv = new Uint16Array(await (await fetch(`/golden/clips/${key}.yuv`)).arrayBuffer())
      const size = width * height
      if (rgb.length !== 3 * size || yuv.length !== size * 1.5) throw new Error(`${key}: wrong sizes`)
      const luma = new Float32Array(size)
      const clipped = new Uint8Array(size)
      for (let i = 0; i < size; i++) {
        const r = rgb[3 * i]!, g = rgb[3 * i + 1]!, b = rgb[3 * i + 2]!
        luma[i] = f16(Math.fround(Math.fround(Math.fround(r * LUMA[0]!) + Math.fround(g * LUMA[1]!)) + Math.fround(b * LUMA[2]!)))
        clipped[i] = r === 0 || g === 0 || b === 0 || r === 65535 || g === 65535 || b === 65535 ? 1 : 0
      }
      return { luma, rgb, clipped, y: yuv.subarray(0, size), u: yuv.subarray(size, size * 1.25), v: yuv.subarray(size * 1.25) }
    })())
  }
  return refs.get(key)!
}

const histogram = () => ({ counts: MARKS.map(() => 0), n: 0, sum: 0, max: 0 })
type Histogram = ReturnType<typeof histogram>
const add = (h: Histogram, d: number) => {
  h.n++
  h.sum += d
  if (d > h.max) h.max = d
  for (let k = 0; k < MARKS.length; k++) if (d > MARKS[k]!) h.counts[k]!++
}
const summary = (h: Histogram) => ({ n: h.n, mean: h.n ? h.sum / h.n : 0, max: h.max, over: Object.fromEntries(MARKS.map((m, k) => [m, h.n ? h.counts[k]! / h.n : 0])) })

// BT.709 and BT.601 limited range at 10 bits, chroma from its own 2 x 2 block: the matrix a browser used is the one
// whose prediction lies nearer what it delivered.
const predict = (r: Ref, width: number, i: number, matrix: 709 | 601) => {
  const x = i % width, row = (i - x) / width
  const c = (row >> 1) * (width >> 1) + (x >> 1)
  const y = (r.y[i]! - 64) / 876, cb = (r.u[c]! - 512) / 896, cr = (r.v[c]! - 512) / 896
  const [kr, kb] = matrix === 709 ? [0.2126, 0.0722] : [0.299, 0.114]
  const kg = 1 - kr - kb
  const R = y + 2 * (1 - kr) * cr
  const B = y + 2 * (1 - kb) * cb
  const G = (y - kr * R - kb * B) / kg
  return [R, G, B].map((v) => Math.min(1, Math.max(0, v)))
}

type Delivered = { rgb?: Float32Array, y?: Uint16Array, ybits?: number, ms: number }

const compare = (r: Ref, d: Delivered, width: number) => {
  const size = r.luma.length
  const luma = histogram(), lumaClipped = histogram(), channels = histogram(), row601 = histogram()
  const fit = { 709: 0, 601: 0, n: 0 }
  let yOff = 0, yMax = 0
  for (let i = 0; i < size; i++) {
    let l: number
    if (d.rgb) {
      const R = d.rgb[4 * i]!, G = d.rgb[4 * i + 1]!, B = d.rgb[4 * i + 2]!
      l = f16(Math.fround(Math.fround(R * 0.2126) + Math.fround(G * 0.7152)) + Math.fround(B * 0.0722))
      // a browser that converted with BT.601 gives Y back through that matrix's own luma row
      if (!r.clipped[i]) add(row601, Math.abs(f16(GAIN * (0.299 * R + 0.587 * G + 0.114 * B)) - r.luma[i]!) * 255)
      const c = Math.max(Math.abs(R * 65535 - r.rgb[3 * i]!), Math.abs(G * 65535 - r.rgb[3 * i + 1]!), Math.abs(B * 65535 - r.rgb[3 * i + 2]!)) / 257
      add(channels, c)
      if ((i & 15) === 0) {
        for (const m of [709, 601] as const) {
          const p = predict(r, width, i, m)
          fit[m] += (Math.abs(p[0]! - R) + Math.abs(p[1]! - G) + Math.abs(p[2]! - B)) / 3 * 255
        }
        fit.n++
      }
    } else {
      const top = d.ybits === 10 ? 876 : 219
      l = f16(GAIN * (d.y![i]! - top / 876 * 64) / top)
      const e = Math.abs((d.ybits === 10 ? d.y![i]! : d.y![i]! << 2) - r.y[i]!)
      if (e) yOff++
      if (e > yMax) yMax = e
    }
    add(r.clipped[i] ? lumaClipped : luma, Math.abs(l - r.luma[i]!) * 255)
  }
  return {
    ms: d.ms,
    luma: summary(luma),
    lumaClipped: summary(lumaClipped),
    channels: d.rgb ? summary(channels) : undefined,
    matrixFit: d.rgb ? { bt709: fit[709] / fit.n, bt601: fit[601] / fit.n } : undefined,
    lumaFromRow601: d.rgb ? summary(row601) : undefined,
    yAgainstDecoder: d.y ? { differing: yOff / size, largest10bit: yMax } : undefined,
  }
}

const levels = (d: Delivered, width: number, row: number) => {
  const seen = new Set<number>()
  for (let x = 0; x < width; x++) {
    const i = row * width + x
    seen.add(d.rgb ? d.rgb[4 * i + 1]! : d.y![i]!)
  }
  return seen.size
}

const readTexture = async (device: GPUDevice, texture: GPUTexture, bytesPerTexel: number) => {
  const { width, height } = texture
  const row = Math.ceil((width * bytesPerTexel) / 256) * 256
  const staging = device.createBuffer({ size: row * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const encoder = device.createCommandEncoder()
  encoder.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow: row }, [width, height])
  device.queue.submit([encoder.finish()])
  await staging.mapAsync(GPUMapMode.READ)
  const src = new Uint8Array(staging.getMappedRange())
  const out = new Uint8Array(width * height * bytesPerTexel)
  for (let y = 0; y < height; y++) out.set(src.subarray(y * row, y * row + width * bytesPerTexel), y * width * bytesPerTexel)
  staging.unmap()
  staging.destroy()
  return out.buffer
}

const toFloat = (buffer: ArrayBuffer, format: GPUTextureFormat) =>
  format === 'rgba8unorm'
    ? Float32Array.from(new Uint8Array(buffer), (v) => v / 255)
    : format === 'rgba16float'
      ? Float32Array.from(new Float16Array(buffer))
      : new Float32Array(buffer)

type Way = (g: Gpu, frame: VideoFrame) => Promise<Delivered>

const external: Way = async (g, frame) => {
  const { device } = g
  const pipe = await pipeline(device, 'external', externalWgsl)
  const width = frame.displayWidth, height = frame.displayHeight
  const out = storage(device, width * height * 16)
  const t0 = performance.now()
  const texture = device.importExternalTexture({ source: frame })
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginComputePass()
  pass.setPipeline(pipe)
  pass.setBindGroup(0, bind(device, pipe, [texture, out]))
  pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16))
  pass.end()
  device.queue.submit([encoder.finish()])
  await device.queue.onSubmittedWorkDone()
  const ms = performance.now() - t0
  const staging = device.createBuffer({ size: width * height * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const e2 = device.createCommandEncoder()
  e2.copyBufferToBuffer(out, 0, staging, 0, width * height * 16)
  device.queue.submit([e2.finish()])
  await staging.mapAsync(GPUMapMode.READ)
  const rgb = new Float32Array(staging.getMappedRange().slice(0))
  staging.unmap()
  for (const b of [staging, out]) b.destroy()
  return { rgb, ms }
}

const copied = (format: GPUTextureFormat, bytes: number): Way => async (g, frame) => {
  const { device } = g
  const texture = device.createTexture({ size: [frame.displayWidth, frame.displayHeight], format, usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING })
  const t0 = performance.now()
  device.queue.copyExternalImageToTexture({ source: frame }, { texture }, [frame.displayWidth, frame.displayHeight])
  await device.queue.onSubmittedWorkDone()
  const ms = performance.now() - t0
  const rgb = toFloat(await readTexture(device, texture, bytes), format)
  texture.destroy()
  return { rgb, ms }
}

const planes: Way = async (g, frame) => {
  const { device } = g
  const width = frame.displayWidth, height = frame.displayHeight
  const t0 = performance.now()
  const buffer = new ArrayBuffer(frame.allocationSize())
  const layout = await frame.copyTo(buffer)
  // TypeScript's VideoPixelFormat lists no 10 bit format; Chrome may give I420P10 or P010
  const format = String(frame.format)
  const wide = format.includes('P10') || format === 'P010' || format.includes('P12')
  const stride = layout[0]!.stride
  const y = new Uint16Array(width * height)
  const view = new DataView(buffer, layout[0]!.offset)
  for (let row = 0; row < height; row++) {
    for (let x = 0; x < width; x++) y[row * width + x] = wide ? view.getUint16(row * stride + 2 * x, true) : view.getUint8(row * stride + x)
  }
  if (format === 'P010') for (let i = 0; i < y.length; i++) y[i] = y[i]! >> 6
  const texture = device.createTexture({ size: [width, height], format: 'r16uint', usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING })
  device.queue.writeTexture({ texture }, y, { bytesPerRow: width * 2 }, [width, height])
  await device.queue.onSubmittedWorkDone()
  const ms = performance.now() - t0
  texture.destroy()
  return { y, ybits: wide ? 10 : 8, ms }
}

const rgbaCopy: Way = async (_g, frame) => {
  const width = frame.displayWidth, height = frame.displayHeight
  const t0 = performance.now()
  const buffer = new Uint8Array(width * height * 4)
  await frame.copyTo(buffer, { format: 'RGBA', colorSpace: 'srgb' } as VideoFrameCopyToOptions)
  const ms = performance.now() - t0
  return { rgb: Float32Array.from(buffer, (v) => v / 255), ms }
}

const WAYS: Record<string, Way> = {
  'W1 importExternalTexture': external,
  'W2 copyExternalImageToTexture rgba8unorm': copied('rgba8unorm', 4),
  'W2 copyExternalImageToTexture rgba16float': copied('rgba16float', 8),
  'W2 copyExternalImageToTexture rgba32float': copied('rgba32float', 16),
  'W3 copyTo planes, Y by writeTexture': planes,
  'W4 copyTo RGBA': rgbaCopy,
}

/** P4 and P5: every way on the frames `at` of a clip, against the reference's frames; `ramp` names a row to count levels on. */
export const ways = async (name: string, accel: Accel, at: number[], power: 'default' | 'low-power' = 'default', ramp?: number, count?: number) => {
  const c = await clip(name)
  const g = await gpuFor(power)
  const wanted = new Set(at)
  const rows: Record<string, unknown>[] = []
  const last = Math.max(...c.units.map((u, i) => (wanted.has(u.n) ? i : 0)))
  const run = await decode(c, config(c, accel), count ?? last + 8, async (frame) => {
    if (!wanted.has(frame.timestamp)) return
    const r = await ref(name, frame.timestamp, frame.displayWidth, frame.displayHeight)
    for (const [way, fn] of Object.entries(WAYS)) {
      try {
        const d = await scoped(g.device, way, () => fn(g, frame))
        rows.push({ n: frame.timestamp, way, format: frame.format, ...compare(r, d, frame.displayWidth), levels: ramp === undefined ? undefined : levels(d, frame.displayWidth, ramp) })
      } catch (error) {
        rows.push({ n: frame.timestamp, way, format: frame.format, error: String(error) })
      }
    }
  })
  return { name, accel, power, info: g.info, run, rows, uncaptured: [...g.uncaptured] }
}
