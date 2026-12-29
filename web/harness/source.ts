import type { Gpu, Power } from '../src/device.ts'
import type { Feed, FrameSource, Got, Stages } from '../src/source/index.ts'
import type { Row } from '../src/source/host.ts'

import { open, read, storage } from '../src/device.ts'
import { cutsOn } from '../src/analyse/cuts-gpu.ts'
import { shadowOn } from '../src/analyse/shadow.ts'
import { gateOn } from '../src/gate/card.ts'
import { orderOn } from '../src/gate/evidence.ts'
import { f16bits, f32, H, W } from '../src/host.ts'
import { feedOfMkv, urlBytes } from './mkv.ts'
import { BT709, lumaOf, lumaParams, units16 } from '../src/source/host.ts'
import { planOf, shotOf } from '../src/render/host.ts'
import { engine } from '../src/render/index.ts'
import { frameReader, I420_BYTES, stages } from '../src/source/decode.ts'
import { frameSource } from '../src/source/index.ts'
import { cellsOn, i420On } from '../src/source/i420.ts'
import { i420Layout, rgbaPitch, sourceSize, type Size } from '../src/source/size.ts'
import { decoderFrom, packetReaders } from '../src/stream/decoder.ts'
import { videoSamples, videoTrack } from '../src/stream/mp4.ts'
import { planeWindow } from '../src/stream/planes.ts'
import { append, feedOf as streamFeed, ready, windowOf } from '../src/stream/window.ts'
import { clipOf, judge, lcg, lookBack, thumbOf, truthOf, verdictOf } from './frames.ts'

// The frame source (src/source) driven as the engine drives it, every read judged against the ground truth of
// harness/frames.ts: seeks, a stream's two ends, and the pattern that gave wrong frames.

const post = async (name: string, body: string) => {
  const response = await fetch(`/out/${name}`, { method: 'POST', body })
  if (!response.ok) throw new Error(`/out/${name}: ${response.status}`)
}

const codecOf = (codec: string) => (codec === 'hevc' ? 'hev1.2.4.L120.B0' : 'avc1.640028')

const hash = async (data: BufferSource) =>
  Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), (x) => x.toString(16).padStart(2, '0')).join('')

/** Read a fragmented MP4 and seek back into the last group. With a packet limit, first read
 * the closed groups using unfinished lookahead, then continue on that decoder once it closes. */
export const lastPictures = async (base64: string, limit?: number, mode: boolean | 'display' | { decoderUrl: string } = false) => {
  const data = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0)).buffer
  const track = videoTrack(data)
  const s = windowOf(track, 0)
  const packets = videoSamples(track, data, 0)
  append(s, packets.slice(0, limit), limit === undefined)
  if (!s.groups.length || !ready(s, s.groups.at(-1)!)) throw new Error('The last closed group is still waiting.')
  const last = s.next - 1
  const { feed } = streamFeed(s, 0, last, limit !== undefined)!
  const portable = typeof mode === 'object' ? await decoderFrom(mode.decoderUrl, track.config, track.depth) : undefined
  const reader = portable
    ? packetReaders(portable.module, portable.description, portable.hevc, portable.depth, portable.size)(feed, {})
    : frameReader(feed, {
      ordered: mode === true, simd: !!mode,
      ...(mode === 'display' && { display: sourceSize(feed.config) }),
    }, 'i420')
  const read = async (first: number, end = last, base = 0) => {
    const pictures: [number, string][] = []
    for (let i = first; i <= end; i += 6) {
      const r = await reader.range(i, Math.min(i + 5, end), async (n, bytes) => {
        pictures.push([n + base, await hash(new Uint8Array(bytes))])
      })
      if (r.verdict !== 'frames') throw new Error(`Unverified end pictures ${r.failed.join(', ')}`)
    }
    return pictures
  }
  try {
    const all = await read(0)
    if (limit === undefined) return { all, tail: await read(Math.max(0, last - 3)) }
    append(s, packets.slice(limit), true)
    const more = streamFeed(s, last + 1, s.next - 1, true)!
    if (!reader.slide) throw new Error('The reader cannot continue into the next window.')
    reader.slide(more.feed, more.base)
    const end = s.next - 1 - more.base
    const after = await read(0, end, more.base)
    return { all, after, tail: await read(Math.max(0, end - 3), end, more.base) }
  } finally {
    reader.close()
  }
}

// 'timed' keeps the original separate luma pass. Disable timestamps on both paths so only the
// conversion differs.
const compareScans = async (g: Gpu, depth: 8 | 10, bytes: Uint8Array) => {
  const memory = planeWindow(bytes.length)
  memory.put(0, bytes)
  const feed = memory.source({ config: { codec: 'avc1.640028' }, units: [{ n: 0, key: true }], depth, data: async () => { throw new Error('Unexpected decode') } }, 0, 0, 0)
  const shadow = await shadowOn(g, feed, () => undefined, { native: true })
  const full: GPUBuffer[] = []
  let rgb: GPUBuffer
  let linking = false
  const source = (separate: boolean) => frameSource(g, feed, {
    native: true, separate, onCard: (_, buffer, kind) => {
      rgb = buffer
      if (linking) full.push(shadow.luma32(buffer, kind))
    },
  })
  const reference = new Float32Array(W * H)
  const half = new Uint16Array(W * H)
  const sample = async (src: FrameSource) => {
    const result = await src.range(0, 0)
    const luma = result.luma[0]!
    try {
      const codes = new Uint16Array(await read(g.device, rgb, W * H * 8))
      const weights = lumaParams(BT709, true)
      for (let i = 0; i < reference.length; i++) {
        const red = f32(codes[4 * i]! * weights[0]!)
        const green = f32(codes[4 * i + 1]! * weights[1]!)
        const blue = f32(codes[4 * i + 2]! * weights[2]!)
        reference[i] = f32(f32(red + green) + blue)
        half[i] = f16bits(reference[i]!)
      }
      const values = new Uint16Array(await read(g.device, luma, W * H * 2))
      let wrong = 0
      for (let i = 0; i < values.length; i++) if (values[i] !== half[i]) wrong++
      return { rgb: await hash(codes), luma: await hash(values), wrong }
    } finally { luma.destroy() }
  }
  const separate = await source(true), fused = await source(false)
  const link = async (direct: boolean) => {
    linking = true
    try {
      const got = await fused.range(0, 0, direct ? 'float32' : 'card')
      full.push(...got.luma)
      if (got.verdict !== 'frames' || full.length !== 1) throw new Error('Incomplete link batch')
      const values = new Float32Array(await read(g.device, full[0]!, W * H * 4))
      let wrong = 0
      for (let i = 0; i < values.length; i++) if (values[i] !== reference[i]) wrong++
      return { hash: await hash(values), wrong }
    } finally {
      linking = false
      for (const buffer of full.splice(0)) buffer.destroy()
    }
  }
  try {
    const hashes = { separate: await sample(separate), fused: await sample(fused) }
    const original = await link(false), direct = await link(true)
    const linkHashes = { separate: original.hash, fused: direct.hash, reference: await hash(reference) }
    return { ...hashes, linkHashes, linkErrors: { separate: original.wrong, fused: direct.wrong } }
  } finally {
    separate.close()
    fused.close()
    shadow.destroy()
    memory.clear()
  }
}

/** Compare every cut sample, half luma and gate history texel against the full-colour path,
 * including slot offsets and the partially covered chroma cells of a resize. */
export const compareCutInput = async (power: Power, depth: 8 | 10, size: Size) => {
  const g = await open(power)
  const cut = await cutsOn(g)
  const bytes = i420Layout(size, depth).bytes
  const cache = planeWindow(bytes)
  const data = depth === 8 ? new Uint8Array(bytes) : new Uint16Array(bytes / 2)
  for (let i = 0; i < data.length; i++) data[i] = (i * 53 ^ i >> 9 ^ i >> 17 ^ 121) & ((1 << depth) - 1)
  cache.put(0, new Uint8Array(data.buffer))
  const feed = cache.source({
    config: { codec: 'avc1.640028', codedWidth: size.width, codedHeight: size.height }, depth,
    units: [{ n: 0, key: true }], data: async () => { throw new Error('Unexpected decode') },
  }, 0, 0, 0)
  const compareLayer = async () => {
    let buffer: GPUBuffer | undefined
    const src = await frameSource(g, feed, { native: true, luma: 'float32', onCard: (_, b) => { buffer = b } })
    const { device } = g
    const texture = device.createTexture({
      size: [W, H, 2], format: 'rgba16uint', usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.STORAGE_BINDING,
    })
    const layer = texture.createView({ dimension: '2d', baseArrayLayer: 1, arrayLayerCount: 1 })
    const result = storage(device, W * H * 8)
    try {
      await src.range(0, 0, 'card')
      if (!buffer) throw new Error('Missing reference picture')
      const expected = await hash(await read(device, buffer, result.size))
      const got = await src.range(0, 0, { put: (_, write) => write(layer) })
      if (got.verdict !== 'frames') throw new Error('Missing history picture')
      const enc = device.createCommandEncoder()
      enc.copyTextureToBuffer({ texture, origin: [0, 0, 1] }, { buffer: result, bytesPerRow: W * 8 }, [W, H])
      device.queue.submit([enc.finish()])
      return { expected, stored: await hash(await read(device, result, result.size)) }
    } finally {
      result.destroy()
      texture.destroy()
      src.close()
    }
  }
  const run = async (direct: boolean) => {
    const n = Number(direct)
    const src = await frameSource(g, feed, direct
      ? { native: true, onCut: (_, encode) => cut.send(n, { kind: 'planes', encode }) }
      : { native: true, onCard: (_, buffer) => cut.send(n, { kind: 'rgba16', buffer }) })
    try {
      const got = await src.range(0, 0)
      try {
        if (got.verdict !== 'frames' || got.luma.length !== 1) throw new Error('Missing luma')
        await cut.ops.frame(n)
        return { small: await hash(await cut.peek.small(n)), luma: await hash(await read(g.device, got.luma[0]!, W * H * 2)) }
      } finally { for (const frame of got.luma) frame.destroy() }
    } finally { src.close() }
  }
  try {
    const full = await run(false), direct = await run(true)
    return { full, direct, history: await compareLayer(), original: await hash(await cut.peek.small(0)), errors: [...g.uncaptured] }
  } finally {
    cache.clear()
    cut.destroy()
    g.device.destroy()
  }
}

/** Read a retained analysis picture after the next decode overwrites all transient buffers. */
export const retainedColours = async (power: Power, depth: 8 | 10) => {
  const g = await open(power)
  try {
    const size = { width: 3840, height: 2160 }
    const convert = await i420On(g, depth, true, size)
    const target = storage(g.device, W * H * 8)
    try {
      const bytes = i420Layout(size, depth).bytes
      const input = depth === 8 ? new Uint8Array(bytes) : new Uint16Array(bytes / 2)
      for (let i = 0; i < input.length; i++) input[i] = (31 * i ^ (i >> 11)) & ((1 << depth) - 1)
      const picture = new Uint8Array(input.buffer)
      const original = convert.convert(picture)
      const first = await hash(await read(g.device, original, target.size))
      const retained = convert.retain!(picture)
      try {
        const next = convert.convert(picture.fill(0))
        retained.convert(target)
        const saved = await hash(await read(g.device, target, target.size))
        const second = await hash(await read(g.device, next, target.size))
        return { first, saved, second, errors: [...g.uncaptured] }
      } finally { retained.destroy() }
    } finally {
      target.destroy()
      convert.destroy()
    }
  } finally { g.device.destroy() }
}

/** Identical striped drawings at a pan of one period, with only one ambiguous
 * neighbour, a moving foreground, and contrast below the visible change limit. */
export const repeatedDetail = async (power: Power) => {
  const g = await open(power)
  try {
    const pattern = (high: number) => {
      const row = new Uint16Array(4 * W)
      for (let x = 0; x < W; x += 6) row.fill(high * 257, x * 4, (x + 3) * 4)
      const pixels = new Uint16Array(4 * W * H)
      for (let y = 0; y < H; y++) pixels.set(row, 4 * W * y)
      return storage(g.device, pixels)
    }
    const order = await orderOn(g, units16(), { periodic: 'plain' })
    const strong = pattern(200), faint = pattern(12)
    const move = (x: number) => [1, 0, x, 0, 1, 0, 0, 0, 1]
    try {
      const rows = await order.fronts((n) => n >= 9 ? faint : strong,
        [1, 4, 7, 10].map((n) => ({ n, moving: n === 7, step: () => move(0) })),
        (n, m) => move(n === 4 && m === 5 ? 12 : 6 * (m - n)), 0.02)
      return { counts: rows.map((r) => r.count), errors: g.uncaptured }
    } finally {
      strong.destroy()
      faint.destroy()
      order.destroy()
    }
  } finally { g.device.destroy() }
}

/** Move a sampled texture with the proposed track, leave half or all of it
 * still, or move it against the track. Measure the change to the next drawing.
 * Weighed by strength, the texture is soft: drawings have far less in their fine frequencies than noise has. */
export const sampledReversals = async (power: Power, size: Size, dx: number, dy: number, byStrength: boolean) => {
  const g = await open(power)
  try {
    const { width: w, height: h } = size
    const random = lcg(73265)
    let texture = Float32Array.from({ length: w * h }, () => 16 + Math.floor(220 * random()))
    const near = [-2, -1, 0, 1, 2]
    if (byStrength) texture = texture.map((_, i) => near.reduce((sum, y) => sum + near.reduce((row, x) => row + texture[(Math.floor(i / w) + y + h) % h * w + (i % w + x + w) % w]!, 0), 0) / 25)
    const pixels = new Uint8Array(i420Layout(size).bytes).fill(128)
    const count = 3, tau = 0.014
    const shot = shotOf({
      frames: [0, count - 1], first: 0, outputs: 8, verdict: 'moved',
      moved: { lead: 0, tau, tracks: [{
        model: 'translation', frames: count, size: [H, W], support: 1,
        matrices: Float64Array.from([0, 1, 2].flatMap((n) => [1, 0, n * dx, 0, 1, n * dy, 0, 0, 1])),
      }] },
    }, 'own')
    const input = await i420On(g, 8, false, size)
    const e = await engine(g, 'reference', units16(), 4)
    const card = await gateOn(g, e, { readingsOnly: true, sourceSize: size, byStrength })
    const results = []
    try {
      for (const motion of ['pan', 'half', 'still', 'reverse']) {
        e.forget()
        card.forget()
        for (let n = 0; n < count; n++) {
          const shift = n * (dx ? dx * w / W : dy * h / H) * (motion === 'reverse' ? -1 : 1)
          const length = dx ? w : h
          for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
            const still = motion === 'still' || (motion === 'half' && x < w / 2)
            const at = (dx ? x : y) - (still ? 0 : shift)
            const low = (Math.floor(at) + length) % length, high = (low + 1) % length
            const a = texture[dx ? y * w + low : low * w + x]!
            const b = texture[dx ? y * w + high : high * w + x]!
            pixels[y * w + x] = Math.round(a + (b - a) * (at - Math.floor(at)))
          }
          e.putFromCard(n, input.convert(pixels))
        }
        for (const [k, t] of [0, 0.4, 0.8].entries()) {
          const [row] = await card.batch([{ shot, k, plan: planOf(shot, t), tau }])
          if (k === 2) results.push(row!.drag)
        }
      }
      return { results, errors: g.uncaptured }
    } finally {
      card.destroy()
      e.destroy()
      input.destroy()
    }
  } finally { g.device.destroy() }
}

/** A clean pan with something else in it, and how much of it the next drawing takes back, read as the reference does and as the live player does.
 * blocks: thin lines, one every 128 px, over faint blocks of 4 x 4 that stick to the screen, as a codec leaves them in flat areas.
 * dust: a fine texture in the middle, and at both sides flat paint with specks of 5 px that drift against the camera.
 * lines: a fine texture above, and below it thick lines along the pan, which say nothing about it, over such blocks a few codes high.
 * against: not clean. A fine texture at the right, and beside it flat discs with soft edges that go the other way. */
export const cleanPan = async (power: Power, kind: 'blocks' | 'dust' | 'lines' | 'against') => {
  const g = await open(power)
  try {
    const against = kind === 'against', dust = kind === 'dust', lines = kind === 'lines'
    const size = { width: W, height: H }, dx = against ? 3 : 5, count = 3, tau = against ? 0.012 : 0.02, random = lcg(4711)
    const blocks = Uint8Array.from({ length: H * W / 16 }, () => (lines ? 8 : 3) * random())
    const drawn = Uint8Array.from({ length: W * H }, (_, i) => {
      const y = Math.floor(i / W)
      if (dust ? Math.abs(i % W - W / 2) < 500 : lines ? y < H / 2 : against && i % W > 0.8 * W) return 80 * random()
      return lines && y % 64 < 4 ? 60 : 0
    })
    if (kind === 'blocks') for (let y = 0; y < H; y++) for (let i = 0; i < W / 128; i++) {
      const middle = 64 + 128 * i + 24 * Math.sin(y / (60 + 7 * i) + i)
      for (let x = Math.ceil(middle - 2); x < middle + 2; x++) drawn[y * W + x] = 40 * (2 - Math.abs(x - middle))
    }
    const discs = new Float32Array(W * H)
    for (let i = 0; i < (against ? 400 : 0); i++) {
      const cx = W * random(), cy = H * random(), r = 30 + 90 * random(), level = 160 * random() - 80, far = Math.ceil(r + 6)
      for (let y = Math.max(0, Math.ceil(cy - far)); y < Math.min(H, cy + far); y++) for (let x = Math.ceil(cx - far); x < cx + far; x++) {
        const at = y * W + (x + W) % W
        discs[at]! += (level - discs[at]!) * Math.max(0, Math.min(1, (r - Math.hypot(x - cx, y - cy)) / 12 + 0.5))
      }
    }
    const specks = Array.from({ length: dust ? 900 : 0 }, () => [Math.floor(W * random()), Math.floor(H * random())] as const).filter(([x]) => Math.abs(x - W / 2) > 560)
    const shot = shotOf({
      frames: [0, count - 1], first: 0, outputs: 8, verdict: 'moved',
      moved: { lead: 0, tau, tracks: [{
        model: 'translation', frames: count, size: [H, W], support: 1,
        matrices: Float64Array.from([0, 1, 2].flatMap((n) => [1, 0, n * dx, 0, 1, 0, 0, 0, 1])),
      }] },
    }, 'own')
    const input = await i420On(g, 8, false, size), pixels = new Uint8Array(i420Layout(size).bytes).fill(128)
    const e = await engine(g, 'reference', units16(), 4), back: (readonly [number, number] | undefined)[] = []
    try {
      for (let n = 0; n < count; n++) {
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
          pixels[y * W + x] = against && x < 0.8 * W ? 120 + discs[y * W + (x + n * dx) % W]!
            : 150 - drawn[y * W + (x - n * dx + W) % W]! + (dust || against ? 0 : blocks[(y >> 2) * W / 4 + (x >> 2)]!)
        }
        for (const [x, y] of specks) for (let j = 0; j < 5; j++) for (let i = 0; i < 5; i++) pixels[(y + j + 7 * n) % H * W + (x + i - 4 * n + W) % W] = 60
        e.putFromCard(n, input.convert(pixels))
      }
      for (const byStrength of [false, true]) {
        const card = await gateOn(g, e, { readingsOnly: true, byStrength })
        try {
          for (const [k, t] of [0, 0.4, 0.8].entries()) {
            const [row] = await card.batch([{ shot, k, plan: planOf(shot, t), tau }])
            if (k === 2) back.push(row!.drag)
          }
        } finally { card.destroy() }
      }
      return { back, errors: g.uncaptured }
    } finally {
      e.destroy()
      input.destroy()
    }
  } finally { g.device.destroy() }
}

/** Compare packed display history to full RGBA16 on the same device, through preparation,
 * fractional motion, border selection and final codes, for a pan and for a zoom out. */
export const compareHistory = async (power: Power, size: Size, depth: 8 | 10, source: Size = size, replace = false) => {
  const g = await open(power)
  const { device } = g
  const { width: w, height: h } = size
  const moves = {
    translation: (i: number) => [1, 0, 9 * i, 0, 1, -5 * i, 0, 0, 1],
    // The drawings after it fill its border, each pixel from 64 samples.
    similarity: (i: number) => { const s = 0.988 ** i; return [s, 0, (1 - s) * w / 2, 0, s, (1 - s) * h / 2, 0, 0, 1] },
  }
  const shots = (['translation', 'similarity'] as const).map((model) => shotOf({
    frames: [0, 3], first: 0, outputs: 10, verdict: 'moved',
    moved: { lead: 0, tau: 0.01, tracks: [{
      model, frames: 4, size: [h, w], support: 1, matrices: Float64Array.from([0, 1, 2, 3].flatMap(moves[model])),
    }] },
  }, 'own'))
  const render = async (compact: boolean) => {
    const e = await engine(g, compact ? 'i420' : 'reference', units16(), 2, size)
    const input = compact ? await cellsOn(g, depth, source, size) : await i420On(g, depth, false, source, size)
    const output = storage(device, w * h * 4)
    try {
      const length = i420Layout(source, depth).bytes
      const data = depth === 8 ? new Uint8Array(length) : new Uint16Array(length / 2)
      const bytes = new Uint8Array(data.buffer)
      const base = replace && compact ? e.inStore.length : 0
      if (base && 'pack' in input) {
        for (let i = 0; i < 4; i++) e.putCells(i, (layer) => input.pack(bytes, layer))
      }
      for (let n = 0; n < 4; n++) {
        for (let i = 0; i < data.length; i++) data[i] = ((i * 53 + n * 201) ^ (i >> 3) ^ (i >> 9)) & ((1 << depth) - 1)
        if ('pack' in input) e.putCells(n + base, (layer) => input.pack(bytes, layer))
        else e.putFromCard(n, input.convert(bytes))
      }
      const moved: string[] = []
      for (const shot of shots) {
        // A nine by five step has one whole axis at 0.4 and the other at 2/9.
        const times = shot.tracks[0]!.model === 'translation' ? [1.4, 1.25, 1 + 2 / 9] : [1.4]
        for (const t of times) {
          const encoder = device.createCommandEncoder()
          const pass = encoder.beginComputePass()
          for (const job of [e.prepare(1, base), e.output(planOf(shot, t), shot.tau, output, base)]) (typeof job === 'function' ? job : job[0])(pass)
          pass.end()
          device.queue.submit([encoder.finish()])
          moved.push(await hash(await read(device, output, w * h * 4)))
        }
      }
      return { base: await hash(await read(device, e.sides.P, w * h * 16)), moved }
    } finally {
      output.destroy()
      input.destroy()
      e.destroy()
    }
  }
  try {
    return { full: await render(false), compact: await render(true), errors: [...g.uncaptured] }
  } finally { device.destroy() }
}

/** Convert a greyscale test picture. Return the three channels without row padding so the
 * host can check every pixel, including the last partial pair and the final Cr sample. */
export const planeGrid = async (power: Power, source: Size, target: Size, depth: 8 | 10, input: number[]) => {
  const g = await open(power)
  try {
    const converter = await i420On(g, depth, false, source, target)
    try {
      const bytes = new Uint8Array((depth === 10 ? Uint16Array.from(input) : Uint8Array.from(input)).buffer)
      if (bytes.length !== i420Layout(source, depth).bytes) throw new Error('Incorrect test plane length')
      const picture = converter.convert(bytes)
      const codes = new Uint16Array(await read(g.device, picture, picture.size))
      const rgb: number[] = []
      for (let y = 0; y < target.height; y++) for (let x = 0; x < target.width; x++) {
        const i = 4 * (y * rgbaPitch(target.width) + x)
        rgb.push(codes[i]!, codes[i + 1]!, codes[i + 2]!)
      }
      return { rgb, errors: [...g.uncaptured] }
    } finally { converter.destroy() }
  } finally { g.device.destroy() }
}

/** Hash the native planes, converted RGBA16 and both lumas independently. The synthetic pattern
 * also compares separate and combined conversions. */
export const planeSamples = async (power: Power, file?: string, first = 0, count = 1, depth: 8 | 10 = 8) => {
  const g = await open(power)
  try {
    const frames: [number, string, string, ...string[]][] = []
    let comparison: Awaited<ReturnType<typeof compareScans>> | undefined
    const linked: string[] = []
    if (!file) {
      const pixels = depth === 10 ? new Uint16Array(I420_BYTES) : new Uint8Array(I420_BYTES)
      for (let i = 0; i < pixels.length; i++) pixels[i] = ((i * 53) ^ (i >> 2) ^ (i >> 9) ^ (i >> 17) ^ 121) & ((1 << depth) - 1)
      comparison = await compareScans(g, depth, new Uint8Array(pixels.buffer))
      frames.push([0, await hash(pixels), comparison.fused.rgb])
    } else {
      const feed = await feedOfMkv(await urlBytes(`/golden/${file}`), [24000, 1001], 'prefer-software')
      const sh = await shadowOn(g, feed, () => undefined)
      const raw = new Map<number, Uint8Array<ArrayBuffer>>(), full = new Map<number, GPUBuffer>()
      const src = await frameSource(g, feed, {
        native: true,
        into: (n, bytes) => { raw.set(n, bytes.slice()) },
        onCard: (n, rgb, kind) => { full.set(n, sh.luma32(rgb, kind)) },
      })
      try {
        const got = await src.range(first, first + count - 1, () => true)
        if (got.verdict !== 'frames') throw new Error(`I420 read refused at ${got.failed.join(', ')}`)
        try {
          for (const [i, luma] of got.luma.entries()) {
            const n = first + i
            const pixels = storage(g.device, W * H * 8)
            const enc = g.device.createCommandEncoder()
            enc.copyTextureToBuffer({ texture: got.rgba.get(n)! }, { buffer: pixels, bytesPerRow: W * 8 }, [W, H])
            g.device.queue.submit([enc.finish()])
            const rgb = await read(g.device, pixels, pixels.size)
            pixels.destroy()
            frames.push([n, await hash(raw.get(n)!), await hash(rgb), await hash(await read(g.device, luma, W * H * 2)), await hash(await read(g.device, full.get(n)!, W * H * 4))])
          }
        } finally {
          for (const x of [...got.rgba.values(), ...got.luma]) x.destroy()
        }
        const direct = await src.range(first, first + count - 1, 'float32')
        try {
          if (direct.verdict !== 'frames') throw new Error('Linking read refused')
          for (const frame of direct.luma) linked.push(await hash(await read(g.device, frame, W * H * 4)))
        } finally {
          for (const b of direct.luma) b.destroy()
        }
      } finally {
        for (const b of full.values()) b.destroy()
        src.close()
        sh.destroy()
      }
    }
    return { frames: frames.sort(([a], [b]) => a - b), linked, comparison, uncaptured: [...g.uncaptured] }
  } finally {
    g.device.destroy()
  }
}

/** A clip of the harness as the demuxer would hand it to the source. */
export const feedOf = async (name: string, accel: HardwareAcceleration): Promise<Feed> => {
  const clip = await clipOf(name)
  return {
    config: { codec: codecOf(clip.index.codec), hardwareAcceleration: accel, codedWidth: Number(clip.index.stream.width), codedHeight: Number(clip.index.stream.height) },
    units: clip.index.units.map((u) => ({ n: u.n, key: u.key })),
    data: clip.data,
  }
}

type Judged = { n: number, passed: boolean, flushed?: boolean, kind: string, by: number, own: number, best: number, second?: { kind: string, by: number, own: number } }

/** Every whole read the source makes, judged: the frame's luma at the thumbs' points from its RGBA, against the
 * reference's frames around it; where the check read the frame again and the two differ, the second read too. */
const observer = async (clip: string, same = 0.35) => {
  const truth = await truthOf(clip)
  const judged: Judged[] = []
  const judgeOne = async (n: number, rgba: Uint8Array, row: Row) => {
    const thumb = thumbOf(rgba, row, truth.meta)
    const { d, D } = await judge(truth, n, thumb)
    const v = verdictOf(d, D, same)
    let by = v.by, best = d[8 + v.by] ?? 0
    if (v.kind === 'wrong') {
      const back = await lookBack(truth, n, thumb)
      if (back.d < best) { by = back.by; best = back.d }
    }
    return { kind: v.kind, by, own: d[8]!, best }
  }
  const observe = async (n: number, rgba: Uint8Array, row: Row, passed: boolean, again?: Uint8Array, flushed?: boolean) => {
    const first = await judgeOne(n, rgba, row)
    const second = again && !passed ? await judgeOne(n, again, row) : undefined
    judged.push({ n, passed, ...(flushed && { flushed }), ...first, ...(second && { second: { kind: second.kind, by: second.by, own: second.own } }) })
  }
  const tally = () => {
    const wrong = (j: Judged) => j.kind === 'wrong'
    // refused by the check (a frame a flush gave is counted apart)
    const rejectedRight = judged.filter((j) => !j.passed && !j.flushed && !wrong(j))
    return {
      reads: judged.length,
      handedWrong: judged.filter((j) => j.passed && wrong(j)).length,
      caught: judged.filter((j) => !j.passed && !j.flushed && wrong(j)).length,
      flushedRefused: judged.filter((j) => j.flushed).length,
      flushedWrong: judged.filter((j) => j.flushed && wrong(j)).length,
      rightRejected: rejectedRight.length,
      // of the right reads rejected, those whose second read differed and was itself right (both reads within the
      // ground truth's reach of the frame: the check is finer than the truth there) and those not read again
      rightRejectedBothRight: rejectedRight.filter((j) => j.second && j.second.kind !== 'wrong').length,
      rightRejectedUnread: rejectedRight.filter((j) => !j.second).length,
      caughtSecondRight: judged.filter((j) => !j.passed && !j.flushed && wrong(j) && j.second && j.second.kind !== 'wrong').length,
      handedRight: judged.filter((j) => j.passed && j.kind === 'right').length,
      handedHeld: judged.filter((j) => j.passed && j.kind === 'held').length,
      handedUndecided: judged.filter((j) => j.passed && j.kind === 'undecided').length,
      undecided: judged.filter((j) => j.kind === 'undecided').map((j) => ({ n: j.n, passed: j.passed, own: j.own, best: j.best })),
      staleBy: judged.filter(wrong).reduce<Record<number, number>>((a, j) => { a[j.by] = (a[j.by] ?? 0) + 1; return a }, {}),
      wrongReads: judged.filter(wrong).map((j) => ({ n: j.n, passed: j.passed, by: j.by, own: j.own, best: j.best, second: j.second })),
      rejectedRight: rejectedRight.map((j) => ({ n: j.n, kind: j.kind, own: j.own, second: j.second })),
    }
  }
  return { observe, tally, judged }
}

const add = (a: Stages, b: Stages) => {
  for (const k of Object.keys(a) as (keyof Stages)[]) a[k] += b[k]
}

/** The card's luma of a frame against the host's from the same RGBA, every pixel: the source's own arithmetic. */
export const sourceLuma = async (clip: string, accel: HardwareAcceleration, power: Power, frames: number[]) => {
  const g = await open(power)
  const kept = new Map<number, { rgba: Uint8Array, row: Row }>()
  const src = await frameSource(g, await feedOf(clip, accel), {
    observe: (n, rgba, row) => { kept.set(n, { rgba: rgba.slice(), row }) },
  })
  const out = []
  for (const n of frames) {
    const got = await src.range(n, n, () => true)
    if (got.verdict !== 'frames') { out.push({ n, verdict: got.verdict }); continue }
    const bits = new Uint16Array(await read(g.device, got.luma[0]!, W * H * 2))
    const { rgba, row } = kept.get(n)!
    let differing = 0
    for (let i = 0; i < W * H; i++) if (bits[i] !== lumaOf(rgba, i, row)) differing++
    // the RGBA kept for the pictures is the read the luma was made from
    const texture = got.rgba.get(n)!
    const staging = g.device.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    const encoder = g.device.createCommandEncoder()
    encoder.copyTextureToBuffer({ texture }, { buffer: staging, bytesPerRow: W * 4 }, [W, H])
    g.device.queue.submit([encoder.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    const back = new Uint8Array(staging.getMappedRange())
    let kept4 = 0
    for (let i = 0; i < back.length; i++) if (back[i] !== rgba[i]) kept4++
    staging.unmap()
    staging.destroy()
    out.push({ n, verdict: got.verdict, differing, keptDiffering: kept4, row })
    for (const b of got.luma) b.destroy()
    for (const x of got.rgba.values()) x.destroy()
  }
  src.close()
  g.device.destroy()
  return { info: g.info, frames: out, uncaptured: [...g.uncaptured] }
}

/** The ranges a run asks for: `skip`, single frames after runs of 1 to 8 frames closed unread; `ends`, the stream's first
 * frames on a fresh decoder (the hardware H.264 decoder's first frame came out as garbage) and its last, which only a
 * flush gives; `seek`, 40 random single frames. */
const plans = (total: number, kind: 'skip' | 'ends' | 'seek') => {
  const single = (n: number) => ({ first: n, last: n })
  if (kind === 'ends') return [{ first: 0, last: 23 }, { first: total - 24, last: total - 1 }]
  if (kind === 'seek') {
    const random = lcg(1)
    return Array.from({ length: 40 }, () => single(Math.floor(random() * (total - 1))))
  }
  const skips = [1, 2, 3, 4, 5, 6, 8]
  const out = []
  for (let n = skips[0]!, c = 1; n < total; n += 1 + skips[c++ % skips.length]!) out.push(single(n))
  return out
}

/** The source over at most `limit` ranges of a plan, every read judged. */
export const sourceRun = async (clip: string, accel: HardwareAcceleration, power: Power, kind: 'skip' | 'ends' | 'seek', label: string, limit = Infinity) => {
  const g = await open(power)
  const obs = await observer(clip)
  const feed = await feedOf(clip, accel)
  const src = await frameSource(g, feed, { observe: obs.observe })
  const t = stages()
  const ranges = plans(feed.units.length, kind).slice(0, limit)
  let refused = 0, handed = 0, passes = 0, rejected = 0, flushed = 0
  const refusedRanges: Got['first'][] = []
  const t0 = performance.now()
  for (const r of ranges) {
    const got = await src.range(r.first, r.last)
    add(t, got.ms)
    passes += got.passes
    rejected += got.rejected.length
    flushed += got.flushed.length
    if (got.verdict === 'refused') { refused++; refusedRanges.push(r.first) } else handed += got.luma.length
    for (const b of got.luma) b.destroy()
  }
  const seconds = (performance.now() - t0) / 1000
  src.close()
  const answer = {
    clip, accel, power, kind, info: g.info, ranges: ranges.length, handed, refused, refusedRanges: refusedRanges.slice(0, 50), passes, rejected, flushed,
    seconds, stages: t, perFrame: Object.fromEntries((['wall', 'decode', 'copy', 'check', 'luma'] as const).map((k) => [k, t[k] / Math.max(1, t.reads)])),
    judged: obs.tally(), uncaptured: [...g.uncaptured],
  }
  await post(`source/${label}.json`, JSON.stringify(answer))
  g.device.destroy()
  const { judged } = answer
  return { ...answer, judged: { ...judged, wrongReads: judged.wrongReads.slice(0, 40), rejectedRight: judged.rejectedRight.slice(0, 40) } }
}
