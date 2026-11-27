import type { Power } from '../src/device.ts'

import { open } from '../src/device.ts'
import { rowOf } from '../src/source/host.ts'

// Which frames WebCodecs hands over are the picture their timestamp names, by what the page does (decode1, part 1).
// The ground truth is the reference's decode itself: every frame of the clip decoded in software by ffmpeg, its Y plane
// at every 4th row and column (tools/clip.py thumbs). A frame read here (VideoFrame.copyTo as RGBA, the luma row of the
// matrix it was converted with at the same points) is compared, by the mean absolute difference in 8 bit codes, with
// the reference's frames n - 8 .. n + 8; the reference's frames are compared with frame n the same way, so that a held
// drawing (two source frames the same picture) can be told from a wrong frame afterwards.

type Unit = { offset: number, size: number, key: boolean, n: number }
type Index = { codec: string, stream: Record<string, string | number>, bytes: number, units: Unit[] }
type Accel = 'prefer-hardware' | 'prefer-software' | 'no-preference'

export const REACH = 8
const W = 1920, H = 1080

const post = async (name: string, body: string) => {
  const response = await fetch(`/out/${name}`, { method: 'POST', body })
  if (!response.ok) throw new Error(`/out/${name}: ${response.status}`)
}

const ranged = async (url: string, start: number, size: number) => {
  const response = await fetch(url, { headers: { Range: `bytes=${start}-${start + size - 1}` } })
  if (response.status !== 206) throw new Error(`${url} ${start}+${size}: ${response.status}`)
  const bytes = new Uint8Array(await response.arrayBuffer())
  if (bytes.length !== size) throw new Error(`${url} ${start}+${size}: ${bytes.length} bytes`)
  return bytes
}

/** A clip's units by index, read from the stream in blocks of at least 8 MB by ranges, so a decode in order makes a few
 * hundred requests and a seek one. */
export const clipOf = async (name: string) => {
  const index = await (await fetch(`/golden/clips/${name}.json`)).json() as Index
  const url = `/golden/clips/${name}.es`
  let block = { start: 0, bytes: new Uint8Array(0) }
  const data = async (i: number) => {
    const u = index.units[i]!
    if (u.offset < block.start || u.offset + u.size > block.start + block.bytes.length) {
      const size = Math.min(index.bytes - u.offset, Math.max(u.size, 8 << 20))
      block = { start: u.offset, bytes: await ranged(url, u.offset, size) }
    }
    return block.bytes.subarray(u.offset - block.start, u.offset - block.start + u.size)
  }
  // the key frame at or before the unit that shows n (no leading pictures in either clip: tools check)
  const at = new Int32Array(index.units.length)
  index.units.forEach((u, i) => { at[u.n] = i })
  const keyBefore = (n: number) => {
    for (let i = at[n]!; i >= 0; i--) if (index.units[i]!.key) return i
    throw new Error(`${name}: no key frame before ${n}`)
  }
  return { name, index, data, keyBefore, unitOf: (n: number) => at[n]! }
}
export type Clip = Awaited<ReturnType<typeof clipOf>>

type Thumbs = { frames: number, bits: number, step: number, at: number, width: number, height: number }

/** The reference's thumbs, in blocks of 32 frames kept in a small cache, as values in 8 bit codes of luma. */
export const truthOf = async (name: string) => {
  const meta = await (await fetch(`/golden/clips/${name}-thumbs.json`)).json() as Thumbs
  const size = meta.width * meta.height
  const value = Float32Array.from({ length: 1 << meta.bits }, (_, y) => (meta.bits === 10 ? 255 * (y - 64) / 876 : 255 * (y - 16) / 219))
  const blocks = new Map<number, Promise<Float32Array[]>>()
  const BLOCK = 32
  const block = (b: number) => {
    if (!blocks.has(b)) {
      const first = b * BLOCK, count = Math.min(BLOCK, meta.frames - first)
      blocks.set(b, ranged(`/golden/clips/${name}.thumbs`, first * size * 2, count * size * 2).then((bytes) => {
        const codes = new Uint16Array(bytes.buffer, bytes.byteOffset, count * size)
        return Array.from({ length: count }, (_, k) => {
          const out = new Float32Array(size)
          for (let i = 0, o = k * size; i < size; i++) out[i] = value[codes[o + i]!]!
          return out
        })
      }))
      if (blocks.size > 12) blocks.delete(blocks.keys().next().value!)
    }
    return blocks.get(b)!
  }
  const frame = async (n: number) => (n < 0 || n >= meta.frames ? undefined : (await block(Math.floor(n / BLOCK)))[n % BLOCK])
  return { meta, size, frame }
}
export type Truth = Awaited<ReturnType<typeof truthOf>>

/** A frame's luma at the thumbs' points, in 8 bit codes, from its RGBA. */
export const thumbOf = (rgba: Uint8Array, row: [number, number, number], t: Thumbs, width = W) => {
  const out = new Float32Array(t.width * t.height)
  let k = 0
  for (let y = t.at; y < H; y += t.step) {
    for (let x = t.at; x < width; x += t.step) {
      const i = 4 * (y * width + x)
      out[k++] = row[0] * rgba[i]! + row[1] * rgba[i + 1]! + row[2] * rgba[i + 2]!
    }
  }
  return out
}

export const distance = (a: Float32Array, b: Float32Array) => {
  let s = 0
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i]! - b[i]!)
  return s / a.length
}

const round3 = (x: number) => Math.round(x * 1000) / 1000

/** Against the ground truth: the distance of the frame read to the reference's frames n - REACH .. n + REACH (d), and of
 * the reference's frame n to the same (D); null past the clip's ends. */
export const judge = async (truth: Truth, n: number, thumb: Float32Array) => {
  const own = await truth.frame(n)
  const d: (number | null)[] = [], D: (number | null)[] = []
  const frames: (Float32Array | undefined)[] = []
  for (let j = -REACH; j <= REACH; j++) {
    const r = await truth.frame(n + j)
    frames.push(r)
    d.push(r ? round3(distance(thumb, r)) : null)
  }
  // the reference's frames against its frame n, needed only when the read is not nearest its own (a right read's D is
  // left null)
  const nearest = d.every((v, k) => k === REACH || v === null || d[REACH]! < v)
  for (const r of frames) D.push(r && own && !nearest ? round3(distance(own, r)) : null)
  return { d, D }
}

/** A right read lies within this many codes of its own picture at the mean (measured: right reads of the HEVC episode
 * 0.24 at the median, 2.4 at most; of the H.264 one in hardware 4.2 at most, on a flash), garbage 50 to 120. */
export const ABS = 8
export const UNDECIDED = 0.05

/** What a read is, from its distances: right (within ABS of its own picture and nearer it than any frame within REACH
 * that is another picture), `held` (right, and nearer still to a neighbour that is the same picture in the reference: D
 * under `same`), else wrong, `by` frames off (the nearest other picture). A read far from every frame (garbage) is wrong
 * even where it lies nearest its own frame. */
export const verdictOf = (d: (number | null)[], D: (number | null)[], same: number) => {
  const own = d[REACH]!
  let by = 0, best = Infinity, near = 0, nearest = Infinity
  d.forEach((v, k) => {
    if (k === REACH || v === null) return
    if (v < nearest) { nearest = v; near = k - REACH }
    const twin = D[k] !== null && D[k]! <= same
    if (!twin && v < best) { best = v; by = k - REACH }
  })
  const margin = best / Math.max(own, 1e-6)
  if (own <= ABS && own < best) return nearest < own ? { kind: 'held' as const, by: near, margin } : { kind: 'right' as const, by: 0, margin }
  // nearer another picture by under 5% of its own distance: the truth cannot tell (a still credit under grain, every
  // frame 0.2 to 0.4 codes from the next, the read 1.0 from all), counted apart
  if (own <= ABS && own - best < UNDECIDED * own) return { kind: 'undecided' as const, by, margin }
  return { kind: 'wrong' as const, by, margin }
}

/** Where a wrong read's picture comes from, looking back past REACH: the nearest of the reference's frames n - 48 ..
 * n - REACH - 1, and its distance. */
export const lookBack = async (truth: Truth, n: number, thumb: Float32Array) => {
  let by = 0, best = Infinity
  for (let j = -48; j < -REACH; j++) {
    const r = await truth.frame(n + j)
    if (!r) continue
    const v = distance(thumb, r)
    if (v < best) { best = v; by = j }
  }
  return { by, d: round3(best) }
}

// ---- the patterns ----

/** What the page does. A run is segments, each decoded from a key frame after a reset (`reset`), a flush (`flush`) or
 * straight on (`on`); within a segment, `read` says which frames are read (the rest are closed unread). */
export type Pattern = {
  clip: string
  accel: Accel
  latency?: boolean
  /** the device the frame goes to after it is read (the RGBA written to the card and its luma made), none if absent */
  power?: Power
  segments: { from: number, wants: number[], how: 'reset' | 'flush' | 'new' | 'on', flushAfter?: number }[]
  /** how many chunks may wait in the decoder, and frames in the page's queue, before the feed waits (8 and 4) */
  queue?: number
  waiting?: number
  /** unread frames are closed in the output callback (`output`) or by the consumer in turn (`consumer`, default) */
  closeIn?: 'output' | 'consumer'
  /** frames the consumer keeps open before it takes the oldest (frames kept alive in numbers) */
  hold?: number
  /** ms the consumer waits before it reads a frame (read late), and before a second read of the same frame */
  delay?: number
  twice?: number
  /** keep the frame read open until the next output arrives, then close it */
  untilNext?: boolean
  /** a fingerprint of every frame, read or not: copyTo of rows `rows` (each `height` rows, the full width), before the full read */
  fingerprint?: { rows: number[], height: number }
  /** a check: the read frame kept open and its fingerprint's rows read again once the next frame is out (`next`) or
   * after that many ms, against the same rows of the full read */
  again?: 'next' | number
  /** a check: a second decoder fed the same chunks, every frame of it fingerprinted at once, against the full read */
  twin?: boolean
  /** the same threshold for `held`, in codes */
  same?: number
  label: string
}

type Read = { n: number, out: number, fed: number, start: number, byFlush?: boolean, d: (number | null)[], D: (number | null)[], kind: string, by: number, margin: number,
  ms: number, second?: { d: (number | null)[], kind: string, by: number, ms: number, equal: boolean }, fp?: number[], fpMs?: number, fpAgain?: boolean,
  back?: { by: number, d: number }, againEqual?: boolean, againMs?: number, twinEqual?: boolean | null }

const PRINT_ROWS = [134, 404, 674, 944]
const rowsOf = (rgba: Uint8Array, rows: number[], height: number) => {
  const out = new Uint8Array(rows.length * height * W * 4)
  rows.forEach((y, k) => out.set(rgba.subarray(y * W * 4, (y + height) * W * 4), k * height * W * 4))
  return out
}
const equalBytes = (a: Uint8Array, b: Uint8Array) => a.length === b.length && a.every((v, i) => v === b[i])

export const fingerprintOf = async (frame: VideoFrame, rows: number[], height: number, into: Uint8Array) => {
  let at = 0
  for (const y of rows) {
    await frame.copyTo(into.subarray(at, at + W * 4 * height), { format: 'RGBA', colorSpace: 'srgb', rect: { x: 0, y, width: W, height } } as VideoFrameCopyToOptions)
    at += W * 4 * height
  }
  return into.subarray(0, at)
}

const hash = (bytes: Uint8Array) => {
  let h = 2166136261
  for (let i = 0; i < bytes.length; i += 4) h = Math.imul(h ^ (bytes[i]! | (bytes[i + 1]! << 8) | (bytes[i + 2]! << 16)), 16777619)
  return h >>> 0
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

/** One pattern over a clip: every frame read is judged against the ground truth. */
export const pattern = async (p: Pattern) => {
  const clip = await clipOf(p.clip)
  const truth = await truthOf(p.clip)
  const g = p.power ? await open(p.power) : undefined
  const same = p.same ?? 0.35
  const rgba = new Uint8Array(W * H * 4)
  const again = new Uint8Array(W * H * 4)
  const fpBytes = new Uint8Array(W * 4 * 64)
  const gpuBuffer = g && g.device.createBuffer({ size: W * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
  const reads: Read[] = []
  const errors: string[] = []
  const stamps: number[] = []
  let fed = 0, outs = 0
  const wanted = new Set<number>()
  const seen = new Set<number>()
  const missing = new Set<number>()
  const queue: VideoFrame[] = []
  let waiters: (() => void)[] = []
  const poke = () => { const woken = waiters; waiters = []; for (const wake of woken) wake() }
  const waitForPoke = () => new Promise<void>((resolve) => { waiters.push(resolve) })
  const toRead = (n: number) => wanted.has(n)
  const formats = new Map<string, number>()
  const config: VideoDecoderConfig = {
    codec: clip.index.codec === 'hevc' ? 'hev1.2.4.L120.B0' : 'avc1.640028', hardwareAcceleration: p.accel,
    codedWidth: Number(clip.index.stream.width), codedHeight: Number(clip.index.stream.height),
    ...(p.latency !== undefined && { optimizeForLatency: p.latency }),
  }
  let session = 0
  let flushing = false
  const makeDecoder = () => {
    const d = new VideoDecoder({
      output: (frame) => {
        outs++
        const key = `${frame.format} ${frame.colorSpace.matrix} ${frame.codedWidth}x${frame.codedHeight}`
        formats.set(key, (formats.get(key) ?? 0) + 1)
        stamps.push(frame.timestamp)
        const meta = frame as VideoFrame & { fed?: number, out?: number, session?: number, sinceStart?: number, byFlush?: boolean }
        meta.fed = fed
        meta.byFlush = flushing
        meta.out = outs
        meta.session = session
        meta.sinceStart = outs - sessionStart
        if (p.closeIn === 'output' && !toRead(frame.timestamp) && !p.fingerprint) {
          frame.close()
          seen.add(frame.timestamp)
          missing.delete(frame.timestamp)
        } else queue.push(frame)
        poke()
      },
      error: (error) => { errors.push(`${error.name}: ${error.message}`); poke() },
    })
    d.addEventListener('dequeue', poke)
    d.configure(config)
    return d
  }
  let sessionStart = 0
  let decoder = makeDecoder()
  // the twin: every frame fingerprinted the moment it is out, then closed, kept by its timestamp
  const twinPrints = new Map<number, Promise<Uint8Array>>()
  let twinChain = Promise.resolve()
  const makeTwin = () => {
    const d = new VideoDecoder({
      output: (frame) => {
        const n = frame.timestamp
        const printed = twinChain.then(async () => {
          try {
            return (await fingerprintOf(frame, PRINT_ROWS, 2, new Uint8Array(PRINT_ROWS.length * 2 * W * 4))).slice()
          } finally {
            frame.close()
          }
        })
        twinChain = printed.then(() => undefined, () => undefined)
        twinPrints.set(n, printed)
        poke()
      },
      error: (error) => { errors.push(`twin ${error.name}: ${error.message}`); poke() },
    })
    d.addEventListener('dequeue', poke)
    d.configure(config)
    return d
  }
  let twin = p.twin ? makeTwin() : undefined
  let pendingAgain: { frame: VideoFrame, rows: Uint8Array, read: Read, at: number } | undefined
  const finishAgain = async () => {
    if (!pendingAgain) return
    const { frame, rows, read, at } = pendingAgain
    pendingAgain = undefined
    if (typeof p.again === 'number') await sleep(Math.max(0, p.again - (performance.now() - at)))
    read.againMs = round3(performance.now() - at)
    const now = await fingerprintOf(frame, PRINT_ROWS, 2, new Uint8Array(rows.length))
    read.againEqual = equalBytes(now, rows)
    frame.close()
  }
  let done = false
  let lastRead: VideoFrame | undefined
  const readFrame = async (frame: VideoFrame) => {
    const n = frame.timestamp
    const meta = frame as VideoFrame & { fed?: number, out?: number, sinceStart?: number, byFlush?: boolean }
    let fp: number[] | undefined, fpMs: number | undefined, fpBytesKept: Uint8Array | undefined
    if (p.fingerprint) {
      const f0 = performance.now()
      const bytes = await fingerprintOf(frame, p.fingerprint.rows, p.fingerprint.height, fpBytes)
      fpMs = performance.now() - f0
      fp = [hash(bytes)]
      fpBytesKept = bytes.slice()
    }
    if (!toRead(n)) return
    if (p.delay) await sleep(p.delay)
    const t0 = performance.now()
    await frame.copyTo(rgba, { format: 'RGBA', colorSpace: 'srgb' } as VideoFrameCopyToOptions)
    const ms = performance.now() - t0
    if (g && gpuBuffer) {
      g.device.queue.writeBuffer(gpuBuffer, 0, rgba)
      await g.device.queue.onSubmittedWorkDone()
    }
    const row = rowOf(frame.format, frame.colorSpace.matrix)
    const thumb = thumbOf(rgba, row, truth.meta)
    const { d, D } = await judge(truth, n, thumb)
    const v = verdictOf(d, D, same)
    const read: Read = { n, out: meta.out ?? -1, fed: meta.fed ?? -1, start: meta.sinceStart ?? -1, byFlush: meta.byFlush, d, D, kind: v.kind, by: v.by, margin: round3(v.margin), ms: round3(ms) }
    if (v.kind === 'wrong') read.back = await lookBack(truth, n, thumb)
    if (fp && fpBytesKept) {
      read.fp = fp
      read.fpMs = round3(fpMs!)
      // the fingerprint's rows as the full read has them: did the frame change between the two reads?
      let at = 0, equal = true
      for (const y of p.fingerprint!.rows) {
        const part = rgba.subarray(y * W * 4, (y + p.fingerprint!.height) * W * 4)
        for (let i = 0; i < part.length && equal; i++) if (part[i] !== fpBytesKept[at + i]) equal = false
        at += part.length
      }
      read.fpAgain = equal
    }
    if (p.twice !== undefined) {
      if (p.twice) await sleep(p.twice)
      const s0 = performance.now()
      await frame.copyTo(again, { format: 'RGBA', colorSpace: 'srgb' } as VideoFrameCopyToOptions)
      const sms = performance.now() - s0
      let equal = true
      for (let i = 0; i < again.length; i += 4) if (again[i] !== rgba[i] || again[i + 1] !== rgba[i + 1] || again[i + 2] !== rgba[i + 2]) { equal = false; break }
      const j2 = await judge(truth, n, thumbOf(again, row, truth.meta))
      const v2 = verdictOf(j2.d, j2.D, same)
      read.second = { d: j2.d, kind: v2.kind, by: v2.by, ms: round3(sms), equal }
    }
    if (twin) {
      const print = twinPrints.get(n)
      read.twinEqual = print ? equalBytes(await print, rowsOf(rgba, PRINT_ROWS, 2)) : null
    }
    reads.push(read)
    return read
  }
  let stalled = false, stalls = 0, busy = false
  const failedSegments: { from: number, fed: number, error: string }[] = []
  const consumer = (async () => {
    while (true) {
      const hold = p.hold ?? 0
      if (queue.length > hold || ((done || stalled) && queue.length)) {
        stalled = false
        busy = true
        const frame = queue.shift()!
        // the next frame is out: the frame read before it is read again now
        if (p.again === 'next') await finishAgain()
        let read: Read | undefined
        try {
          read = await readFrame(frame)
        } catch (error) {
          errors.push(`read ${frame.timestamp}: ${String(error)}`)
        }
        seen.add(frame.timestamp)
        missing.delete(frame.timestamp)
        twinPrints.delete(frame.timestamp)
        if (p.again !== undefined && read) {
          pendingAgain = { frame, rows: rowsOf(rgba, PRINT_ROWS, 2), read, at: performance.now() }
          if (typeof p.again === 'number') await finishAgain()
        } else if (p.untilNext && toRead(frame.timestamp)) {
          lastRead?.close()
          lastRead = frame
        } else frame.close()
        busy = false
        poke()
        continue
      }
      if (done) return
      await waitForPoke()
    }
  })()
  const t0 = performance.now()
  const queueLimit = p.queue ?? 8, waitingLimit = p.waiting ?? 4
  // frames given while a flush runs are marked (the last frame before a flush has come out wrong)
  const flush = async () => {
    flushing = true
    await decoder.flush().catch((e: Error) => { errors.push(`flush ${e.name}: ${e.message}`) })
    flushing = false
  }
  // waits for the decoder or the consumer; a second with neither moving is a stall (a decoder out of pictures while the
  // page holds them): the consumer then takes a frame it would have held
  const progress = async () => {
    const before = outs + reads.length + fed
    const late = await Promise.race([waitForPoke().then(() => false), sleep(1000).then(() => true)])
    if (late && outs + reads.length + fed === before && queue.length) {
      stalled = true
      stalls++
      poke()
    }
  }
  for (const seg of p.segments) {
    if (errors.length > 20) break
    // a decoder an error closed is made again, and the error kept
    if (decoder.state === 'closed' && seg.how !== 'new') {
      session++
      sessionStart = outs
      decoder = makeDecoder()
    }
    if (seg.how === 'reset') {
      decoder.reset()
      decoder.configure(config)
      twin?.reset()
      twin?.configure(config)
      twinPrints.clear()
    } else if (seg.how === 'new') {
      // in this Chrome a hardware decoder decodes nothing after a reset or a flush (findings): a seek is a new decoder
      if (decoder.state !== 'closed') decoder.close()
      session++
      sessionStart = outs
      decoder = makeDecoder()
      if (twin) {
        if (twin.state !== 'closed') twin.close()
        twin = makeTwin()
        twinPrints.clear()
      }
    } else if (seg.how === 'flush') {
      await Promise.all([flush(), twin?.flush()])
    }
    for (const n of seg.wants) wanted.add(n)
    missing.clear()
    for (const n of seg.wants) if (!seen.has(n)) missing.add(n)
    const left = () => missing.size > 0
    // an error ends this segment only; it is counted, and the next segment has a decoder made again
    const e0 = errors.length
    const failing = () => errors.length > e0 || decoder.state !== 'configured'
    for (let i = seg.from; i < clip.index.units.length && left() && (seg.flushAfter === undefined || i <= seg.flushAfter); i++) {
      while ((decoder.decodeQueueSize >= queueLimit || (twin && twin.decodeQueueSize >= queueLimit) || queue.length >= waitingLimit + (p.hold ?? 0)) && !failing()) await progress()
      if (failing()) break
      const u = clip.index.units[i]!
      const data = await clip.data(i)
      if (failing()) break
      decoder.decode(new EncodedVideoChunk({ type: u.key ? 'key' : 'delta', timestamp: u.n, data }))
      if (twin?.state === 'configured') twin.decode(new EncodedVideoChunk({ type: u.key ? 'key' : 'delta', timestamp: u.n, data }))
      fed++
    }
    // a flush in the middle of a group, or the end of the units: the decoder gives every frame it holds
    if (!failing() && (seg.flushAfter !== undefined || left())) await Promise.all([flush(), twin?.flush().catch(() => undefined)])
    if (failing()) failedSegments.push({ from: seg.from, fed, error: errors[e0] ?? decoder.state })
    // the segment's frames are all handed to the consumer, and its last read done, before the next seek
    while ((queue.length || busy) && errors.length === e0) await progress()
    while (busy) await progress()
    for (const n of seg.wants) missing.delete(n)
  }
  done = true
  poke()
  await consumer
  await finishAgain()
  lastRead?.close()
  if (twin && twin.state !== 'closed') twin.close()
  const seconds = (performance.now() - t0) / 1000
  if (decoder.state !== 'closed') decoder.close()
  for (const f of queue) f.close()
  gpuBuffer?.destroy()
  let outOfOrder = 0
  for (let i = 1; i < stamps.length; i++) if (stamps[i]! <= stamps[i - 1]!) outOfOrder++
  const count = (kind: string) => reads.filter((r) => r.kind === kind).length
  const summary = {
    label: p.label, clip: p.clip, accel: p.accel, latency: p.latency, power: p.power, info: g?.info, fed, outs, outOfOrder, errors: errors.slice(0, 20), errorCount: errors.length, failedSegments: failedSegments.length, failedFirst: failedSegments.slice(0, 10), stalls,
    reads: reads.length, right: count('right'), held: count('held'), wrong: count('wrong'),
    secondWrong: reads.filter((r) => r.second && r.second.kind === 'wrong').length,
    secondDiffers: reads.filter((r) => r.second && !r.second.equal).length,
    fpChanged: reads.filter((r) => r.fpAgain === false).length,
    seconds, msMedian: reads.length ? reads.map((r) => r.ms).sort((a, b) => a - b)[reads.length >> 1] : 0,
    formats: undefined as unknown, uncaptured: g ? [...g.uncaptured] : [],
  }
  summary.formats = [...formats].map(([key, count]) => ({ key, count }))
  await post(`frames/${p.label}.json`, JSON.stringify({ pattern: { ...p, segments: p.segments.length }, summary, reads }))
  g?.device.destroy()
  return summary
}

/** Seeks alone, every frame closed at once: after `how` (a reset, a flush, or a new decoder), the units from the key
 * frame before each target to 20 past it; what the decoder said, a seek at a time. */
export const seekProbe = async (name: string, accel: Accel, how: 'reset' | 'flush' | 'new', targets: number[], extra = 20, readAll = false) => {
  const sink = new Uint8Array(W * H * 4)
  let chain = Promise.resolve()
  const clip = await clipOf(name)
  const config: VideoDecoderConfig = { codec: clip.index.codec === 'hevc' ? 'hev1.2.4.L120.B0' : 'avc1.640028', hardwareAcceleration: accel, codedWidth: 1920, codedHeight: 1080 }
  const rows: Record<string, unknown>[] = []
  let errors: string[] = []
  let outs: number[] = []
  let waiters: (() => void)[] = []
  const poke = () => { const woken = waiters; waiters = []; for (const wake of woken) wake() }
  const make = () => {
    const d = new VideoDecoder({
      output: (f) => {
        outs.push(f.timestamp)
        if (readAll) chain = chain.then(() => f.copyTo(sink, { format: 'RGBA', colorSpace: 'srgb' } as VideoFrameCopyToOptions)).then(() => f.close(), () => f.close())
        else f.close()
        poke()
      },
      error: (e) => { errors.push(`${e.name}: ${e.message}`); poke() },
    })
    d.addEventListener('dequeue', poke)
    d.configure(config)
    return d
  }
  let decoder = make()
  let previous = -1
  for (const t of targets) {
    const key = clip.keyBefore(t)
    if (how === 'reset') {
      decoder.reset()
      decoder.configure(config)
    } else if (how === 'flush') {
      await decoder.flush().catch((e: Error) => errors.push(`flush ${e.name}`))
    } else {
      decoder.close()
      decoder = make()
    }
    errors = []
    outs = []
    let fed = 0, i = key
    const last = Math.min(clip.index.units.length - 1, clip.unitOf(t) + extra)
    for (; i <= last && decoder.state === 'configured' && !errors.length; i++) {
      while (decoder.decodeQueueSize >= 8 && !errors.length) await Promise.race([new Promise<void>((resolve) => waiters.push(resolve)), sleep(500)])
      const u = clip.index.units[i]!
      const data = await clip.data(i)
      if (decoder.state !== 'configured') break
      decoder.decode(new EncodedVideoChunk({ type: u.key ? 'key' : 'delta', timestamp: u.n, data }))
      fed++
    }
    const t0 = performance.now()
    while (!outs.includes(t) && !errors.length && performance.now() - t0 < 2000) await Promise.race([new Promise<void>((resolve) => waiters.push(resolve)), sleep(100)])
    await chain
    rows.push({ t, key, previousKey: previous, fed, stoppedAt: i, outs: outs.length, got: outs.includes(t), firstOut: outs[0], state: decoder.state, errors: [...errors] })
    previous = key
    if (decoder.state === 'closed') decoder = make()
  }
  if (decoder.state !== 'closed') decoder.close()
  return { name, accel, how, rows, failed: rows.filter((r) => (r.errors as string[]).length || !r.got).length }
}

/** A seeded generator, so a pattern repeated gives the same frames. */
export const lcg = (seed: number) => {
  let s = seed >>> 0
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0
    return s / 2 ** 32
  }
}

export type Kind =
  | { kind: 'order', from: number, to: number }
  | { kind: 'skip', from: number, to: number, skips: number[], reads: number }
  | { kind: 'seek', count: number, seed: number, after: number, how: 'reset' | 'flush' | 'new', first?: number, last?: number }
  | { kind: 'flushmid', count: number, seed: number }

/** A pattern from its kind and the page's options: the segments are made here from the clip's own index. */
export const planned = async (k: Kind, options: Omit<Pattern, 'segments'>) => {
  const clip = await clipOf(options.clip)
  const total = clip.index.units.length
  const range = (a: number, b: number) => Array.from({ length: Math.max(0, b - a) }, (_, i) => a + i)
  let segments: Pattern['segments']
  if (k.kind === 'order') {
    segments = [{ from: clip.keyBefore(k.from), wants: range(k.from, Math.min(total, k.to)), how: 'on' }]
  } else if (k.kind === 'skip') {
    const wants: number[] = []
    let n = k.from, c = 0
    while (n < Math.min(total, k.to)) {
      n += k.skips[c++ % k.skips.length]!
      for (let r = 0; r < k.reads && n < Math.min(total, k.to); r++) wants.push(n++)
    }
    segments = [{ from: clip.keyBefore(k.from), wants, how: 'on' }]
  } else if (k.kind === 'seek') {
    const random = lcg(k.seed)
    const first = k.first ?? 0, last = (k.last ?? total) - k.after - 1
    segments = Array.from({ length: k.count }, () => {
      const target = first + Math.floor(random() * (last - first))
      return { from: clip.keyBefore(target), wants: range(target, target + k.after + 1), how: k.how }
    })
  } else {
    const random = lcg(k.seed)
    const keys = clip.index.units.flatMap((u, i) => (u.key ? [i] : []))
    segments = Array.from({ length: k.count }, () => {
      const g = Math.floor(random() * (keys.length - 1))
      const key = keys[g]!, next = keys[g + 1]!
      const at = key + 1 + Math.floor(random() * Math.max(1, next - key - 2))
      return { from: key, wants: range(key, at + 1).map((i) => clip.index.units[i]!.n), how: 'new' as const, flushAfter: at }
    })
  }
  return pattern({ ...options, segments })
}
