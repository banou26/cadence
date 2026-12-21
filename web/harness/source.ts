import type { Gpu, Power } from '../src/device.ts'
import type { Feed, FrameSource, Got, Options, Stages } from '../src/source/index.ts'
import type { Row } from '../src/source/host.ts'

import { open, read, storage } from '../src/device.ts'
import { shadowOn } from '../src/analyse/shadow.ts'
import { gateOn } from '../src/gate/card.ts'
import { orderOn } from '../src/gate/evidence.ts'
import { f16bits, f32, H, W } from '../src/host.ts'
import { feedOfMkv, urlBytes } from '../src/play/mkv.ts'
import { scout, unreadable } from '../src/scout/index.ts'
import { BT709, lumaOf, lumaParams, units16 } from '../src/source/host.ts'
import { planOf, shotOf } from '../src/render/host.ts'
import { engine } from '../src/render/index.ts'
import { frameReader, I420_BYTES, stages } from '../src/source/decode.ts'
import { frameSource } from '../src/source/index.ts'
import { i420On } from '../src/source/i420.ts'
import { i420Layout, rgbaPitch, sourceSize, type Size } from '../src/source/size.ts'
import { videoSamples, videoTrack } from '../src/stream/mp4.ts'
import { planeWindow } from '../src/stream/planes.ts'
import { append, feedOf as streamFeed, ready, windowOf } from '../src/stream/window.ts'
import { clipOf, judge, lcg, lookBack, thumbOf, truthOf, verdictOf } from './frames.ts'
import { seedsRow } from './scout.ts'

// The frame source (src/source) driven as the engine will drive it, every read judged against the ground truth of
// harness/frames.ts: the whole episode in order, the scout fed by it, seeks, and the patterns that gave wrong frames.

const post = async (name: string, body: string) => {
  const response = await fetch(`/out/${name}`, { method: 'POST', body })
  if (!response.ok) throw new Error(`/out/${name}: ${response.status}`)
}

const codecOf = (codec: string) => (codec === 'hevc' ? 'hev1.2.4.L120.B0' : 'avc1.640028')

const hash = async (data: BufferSource) =>
  Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), (x) => x.toString(16).padStart(2, '0')).join('')

/** Read a fragmented MP4 and seek back into the last group. With a packet limit, first read
 * the closed groups using unfinished lookahead, then continue on that decoder once it closes. */
export const lastPictures = async (base64: string, limit?: number, simd: boolean | 'display' = false) => {
  const data = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0)).buffer
  const track = videoTrack(data)
  const s = windowOf(track, 0)
  const packets = videoSamples(track, data, 0)
  append(s, packets.slice(0, limit), limit === undefined)
  if (!s.groups.length || !ready(s, s.groups.at(-1)!)) throw new Error('The last closed group is still waiting.')
  const last = s.next - 1
  const { feed } = streamFeed(s, 0, last, limit !== undefined)!
  const reader = frameReader(feed, {
    ordered: simd === true, simd: !!simd,
    ...(simd === 'display' && { display: { ...sourceSize(feed.config), compact: false } }),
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
    reader.slide(more.feed, more.base)
    const end = s.next - 1 - more.base
    const after = await read(0, end, more.base)
    return { all, after, tail: await read(Math.max(0, end - 3), end, more.base) }
  } finally {
    reader.close()
  }
}

// 'timed' keeps the original separate luma pass. Disable timestamps on both paths so only the
// conversion differs. Each timed batch includes the six uploads and waits for the queue once.
const compareScans = async (g: Gpu, depth: 8 | 10, bytes: Uint8Array, benchmark: boolean) => {
  const batch = benchmark ? 6 : 1
  const memory = planeWindow(bytes.length)
  const units = Array.from({ length: batch }, (_, n) => ({ n, key: n === 0 }))
  for (const { n } of units) memory.put(n, bytes)
  const feed = memory.source({ config: { codec: 'avc1.640028' }, units, depth, data: async () => { throw new Error('Unexpected decode') } }, 0, 0, batch - 1)
  const shadow = await shadowOn(g, feed, () => undefined, { native: true })
  const full: GPUBuffer[] = []
  let rgb: GPUBuffer
  let linking = false
  const source = (timed: boolean) => frameSource({ ...g, timestamps: false }, feed, {
    native: true, timed, onCard: (_, buffer, kind) => {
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
  const link = async (direct: boolean, n: number, verify: boolean) => {
    linking = true
    try {
      const got = await fused.range(0, n - 1, direct ? 'float32' : 'card')
      full.push(...got.luma)
      if (got.verdict !== 'frames' || full.length !== n) throw new Error('Incomplete link batch')
      if (!verify) return { ms: got.ms.wall / n }
      const values = new Float32Array(await read(g.device, full[0]!, W * H * 4))
      let wrong = 0
      for (let i = 0; i < values.length; i++) if (values[i] !== reference[i]) wrong++
      return { ms: got.ms.wall / n, hash: await hash(values), wrong }
    } finally {
      linking = false
      for (const buffer of full.splice(0)) buffer.destroy()
    }
  }
  try {
    const hashes = { separate: await sample(separate), fused: await sample(fused) }
    const original = await link(false, 1, true), direct = await link(true, 1, true)
    const linkHashes = { separate: original.hash!, fused: direct.hash!, reference: await hash(reference) }
    const linkErrors = { separate: original.wrong!, fused: direct.wrong! }
    const ms = { separate: [] as number[], fused: [] as number[] }
    const linkMs = { separate: [] as number[], fused: [] as number[] }
    if (benchmark) {
      const order = ['separate', 'fused'] as const
      for (let i = 0; i < 12; i++) {
        const paths = i % 2 ? [...order].reverse() : order
        for (const path of paths) {
          const got = await (path === 'fused' ? fused : separate).range(0, batch - 1)
          for (const frame of got.luma) frame.destroy()
          if (got.luma.length !== batch) throw new Error('Incomplete timing batch')
          ms[path].push(got.ms.wall / batch)
        }
        for (const path of paths) linkMs[path].push((await link(path === 'fused', batch, false)).ms)
      }
    }
    return { ...hashes, msPerFrame: ms, linkHashes, linkErrors, linkMsPerFrame: linkMs }
  } finally {
    separate.close()
    fused.close()
    shadow.destroy()
    memory.clear()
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
 * still, or move it against the track. Measure the change to the next drawing. */
export const sampledReversals = async (power: Power, size: Size, dx: number, dy: number) => {
  const g = await open(power)
  try {
    const { width: w, height: h } = size
    const random = lcg(73265)
    const texture = Uint8Array.from({ length: w * h }, () => 16 + Math.floor(220 * random()))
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
    const card = await gateOn(g, e, { readingsOnly: true, sourceSize: size })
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

/** Compare packed display history to full RGBA16 on the same device, through preparation,
 * fractional motion, border selection and final codes, for a pan and for a zoom out. */
export const compareHistory = async (power: Power, size: Size, depth: 8 | 10, source: Size = size) => {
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
    const input = await i420On(g, depth, false, source, size, compact)
    const output = storage(device, w * h * 4)
    try {
      const length = i420Layout(source, depth).bytes
      const data = depth === 8 ? new Uint8Array(length) : new Uint16Array(length / 2)
      for (let n = 0; n < 4; n++) {
        for (let i = 0; i < data.length; i++) data[i] = ((i * 53 + n * 201) ^ (i >> 3) ^ (i >> 9)) & ((1 << depth) - 1)
        e.putFromCard(n, input.convert(new Uint8Array(data.buffer)))
      }
      const moved: string[] = []
      for (const shot of shots) {
        const encoder = device.createCommandEncoder()
        const pass = encoder.beginComputePass()
        for (const job of [e.prepare(1), e.output(planOf(shot, 1.4), shot.tau, output)]) (typeof job === 'function' ? job : job[0])(pass)
        pass.end()
        device.queue.submit([encoder.finish()])
        moved.push(await hash(await read(device, output, w * h * 4)))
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
 * also compares separate and combined conversions, optionally timing alternating batches. */
export const planeSamples = async (power: Power, file?: string, first = 0, count = 1, depth: 8 | 10 = 8, benchmark = false) => {
  const g = await open(power)
  try {
    const frames: [number, string, string, ...string[]][] = []
    let comparison: Awaited<ReturnType<typeof compareScans>> | undefined
    const linked: string[] = []
    if (!file) {
      const pixels = depth === 10 ? new Uint16Array(I420_BYTES) : new Uint8Array(I420_BYTES)
      for (let i = 0; i < pixels.length; i++) pixels[i] = ((i * 53) ^ (i >> 2) ^ (i >> 9) ^ (i >> 17) ^ 121) & ((1 << depth) - 1)
      comparison = await compareScans(g, depth, new Uint8Array(pixels.buffer), benchmark)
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

type Plan = { first: number, last: number }[]

const plans = async (clip: string, kind: string, seed = 1) => {
  const index = (await clipOf(clip)).index
  const total = index.units.length
  if (kind === 'order') return Array.from({ length: Math.ceil(total / 96) }, (_, k) => ({ first: 96 * k, last: Math.min(total, 96 * k + 96) - 1 }))
  if (kind.startsWith('skip')) {
    // single frames after runs of 1 to 8 unread frames (skipS), or three after 10 to 185 (skipL): the frames' trigger
    const [skips, reads] = kind === 'skipS' ? [[1, 2, 3, 4, 5, 6, 8], 1] : [[10, 20, 50, 100, 185, 13, 30], 3]
    const out: Plan = []
    let n = 0, c = 0
    while (n < total) {
      n += skips[c++ % skips.length]!
      if (n + reads > total) break
      out.push({ first: n, last: n + reads - 1 })
      n += reads
    }
    return out
  }
  // the stream's first frames on a fresh decoder (the hardware H.264 decoder's first frame came out as garbage) and its
  // last, which only a flush gives
  if (kind === 'ends') return [{ first: 0, last: 23 }, { first: total - 24, last: total - 1 }]
  if (kind.startsWith('seek')) {
    const random = lcg(seed)
    const count = Number(kind.slice(4) || 300)
    return Array.from({ length: count }, () => {
      const n = Math.floor(random() * (total - 1))
      return { first: n, last: n }
    })
  }
  throw new Error(`no plan ${kind}`)
}

/** The source over a plan of ranges (`order`: the episode in ranges of 96; `skipS`, `skipL`: the patterns that gave
 * wrong frames; `seek300`: random single frames; `ends`: the first and last 24 frames), every read judged unless `blind`
 * (then only timed). */
export const sourceRun = async (clip: string, accel: HardwareAcceleration, power: Power, kind: string, options: Options = {}, label = kind, blind = false, limit = Infinity) => {
  const g = await open(power)
  const obs = blind ? undefined : await observer(clip)
  const src = await frameSource(g, await feedOf(clip, accel), { ...options, ...(obs && { observe: obs.observe }) })
  const t = stages()
  const ranges = (await plans(clip, kind)).slice(0, limit)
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
    clip, accel, power, kind, options, info: g.info, ranges: ranges.length, handed, refused, refusedRanges: refusedRanges.slice(0, 50), passes, rejected, flushed,
    seconds, stages: t, perFrame: Object.fromEntries((['wall', 'decode', 'copy', 'check', 'luma', 'lumaGpu'] as const).map((k) => [k, t[k] / Math.max(1, t.reads)])),
    ...(obs && { judged: obs.tally() }), uncaptured: [...g.uncaptured],
  }
  await post(`source/${label}.json`, JSON.stringify(answer))
  g.device.destroy()
  const { judged, ...summary } = answer as typeof answer & { judged?: ReturnType<NonNullable<typeof obs>['tally']> }
  return { ...summary, judged: judged && { ...judged, wrongReads: judged.wrongReads.slice(0, 40), rejectedRight: judged.rejectedRight.slice(0, 40) } }
}

type Shot = { shot: number, first: number, n: number }

/** The scout with its seeds over the episode, every shot's frames from the source (proof b): a shot the source refuses
 * gets the verdict `unreadable`. */
export const sourceScout = async (clip: string, accel: HardwareAcceleration, shots: Shot[], label: string, seeds = true, judged = false) => {
  const g = await open('default')
  const s = await scout(g)
  const obs = judged ? await observer(clip) : undefined
  const src = await frameSource(g, await feedOf(clip, accel), obs ? { observe: obs.observe } : {})
  const dummy = storage(g.device, 16)
  const rows: Record<string, unknown>[] = []
  const t = stages()
  const t0 = performance.now()
  for (const sh of shots) {
    if (sh.n < 4 || sh.n > 360) {
      const r = await s.run(Array.from({ length: sh.n }, () => dummy))
      rows.push({ shot: sh.shot, n: sh.n, verdict: r.verdict })
      continue
    }
    const got = await src.range(sh.first, sh.first + sh.n - 1)
    add(t, got.ms)
    if (got.verdict === 'refused') {
      rows.push({ shot: sh.shot, n: sh.n, verdict: unreadable(sh.n).verdict, rejected: got.rejected, failed: got.failed, flushed: got.flushed })
      continue
    }
    const r = await s.run(got.luma, undefined, { seeds })
    for (const b of got.luma) b.destroy()
    rows.push({ shot: sh.shot, n: sh.n, verdict: r.verdict, rejected: got.rejected, wall: r.ms.wall, stillTau: r.still?.tau, m4: r.m4, free: r.free, ...seedsRow(r) })
    if (rows.length % 25 === 0) await post(`source/${label}-partial.json`, JSON.stringify({ rows }))
  }
  src.close()
  dummy.destroy()
  const answer = { clip, info: g.info, seconds: (performance.now() - t0) / 1000, stages: t, rows, ...(obs && { judged: obs.tally() }), uncaptured: [...g.uncaptured] }
  await post(`source/${label}.json`, JSON.stringify(answer))
  g.device.destroy()
  return { seconds: answer.seconds, shots: rows.length, unreadable: rows.filter((r) => r.verdict === 'unreadable').length, judged: obs && { ...obs.tally(), wrongReads: [], rejectedRight: [] } }
}
