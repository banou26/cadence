/// <reference types="node" />
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { expect, it, vi } from 'vite-plus/test'

import { I420_BYTES, stages } from '../../src/source/decode.ts'
import { decodeGroup, displayReader, packetJob, type Command } from '../../src/stream/ahead.ts'
import { decoderFrom, packetReaders } from '../../src/stream/decoder.ts'
import { videoSamples, videoTrack } from '../../src/stream/mp4.ts'
import { append, feedOf, ready, windowOf } from '../../src/stream/window.ts'

const decoder = process.env.CADENCE_DECODER

it.for(['application/wasm', 'application/wasm; charset=utf-8', 'application/octet-stream', 'no streaming'])(
  'starts compiling while receiving the decoder only with a supported media type (%s)', async (type) => {
    const contentType = type === 'no streaming' ? 'application/wasm' : type
    const response = new Response(Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0), { headers: { 'content-type': contentType } })
    const compile = vi.spyOn(WebAssembly, 'compileStreaming')
    if (type === 'no streaming') vi.stubGlobal('WebAssembly', Object.create(WebAssembly, { compileStreaming: { value: undefined } }))
    vi.stubGlobal('fetch', async () => response)
    try {
      const { module } = await decoderFrom('/decoder.wasm', { codec: 'avc1.640028', description: new Uint8Array(8) })
      expect(WebAssembly.Module.exports(module)).toEqual([])
      expect(compile).toHaveBeenCalledTimes(Number(type === 'application/wasm'))
      expect(response.bodyUsed).toBe(true)
    } finally {
      vi.unstubAllGlobals()
      compile.mockRestore()
    }
  })

it.for(['application/wasm', 'application/octet-stream'])('rejects a broken decoder once for %s', async (type) => {
  const headers = { 'content-type': type }
  const bad = new Response(Uint8Array.of(0, 97, 115), { headers })
  const missing = new Response('not found', { status: 404, headers })
  const fetch = vi.fn().mockResolvedValueOnce(bad).mockResolvedValueOnce(missing)
  vi.stubGlobal('fetch', fetch)
  try {
    const load = () => decoderFrom('/bad.wasm', { codec: 'avc1.640028', description: new Uint8Array(8) })
    await expect(load()).rejects.toBeInstanceOf(WebAssembly.CompileError)
    expect(fetch).toHaveBeenCalledOnce()
    await expect(load()).rejects.toThrow('Could not load the video decoder.')
    expect(missing.bodyUsed).toBe(false)
    expect(fetch).toHaveBeenCalledTimes(2)
  } finally {
    vi.unstubAllGlobals()
  }
})

it.for(['application/wasm', 'application/octet-stream'])('detects missing size support for %s before choosing the decoder for large pictures', async (type) => {
  const empty = Uint8Array.of(0, 97, 115, 109, 1, 0, 0, 0)
  vi.stubGlobal('fetch', async () => new Response(empty, { headers: { 'content-type': type } }))
  try {
    const config = { codec: 'avc1.640033', description: new Uint8Array(8), codedWidth: 3840, codedHeight: 2160 }
    await expect(decoderFrom('/old.wasm', config)).rejects.toThrow(/Update the Cadence video decoder/)
  } finally {
    vi.unstubAllGlobals()
  }
})
const ffmpeg = (args: string[], input?: Uint8Array) =>
  execFileSync('ffmpeg', ['-v', 'error', '-nostdin', ...args], { input, maxBuffer: 120 << 20 })

it.for([[8, true], [10, true], [8, false]] as const)('copies odd-sized %i-bit pictures with plane support %s', async ([depth, planes]) => {
  const scale = depth === 10 ? 2 : 1
  const y = 15 * scale, c = 6 * scale, size = y + 2 * c
  const memory = new WebAssembly.Memory({ initial: 1 })
  const starts = [512, 1024, 768]
  const request: number[] = []
  let pending = -1, separate = 0
  const stub = function () {
    return { exports: {
      memory, _initialize() {}, description: () => 16, dimensions: () => 0, start: () => 0,
      reset: () => { pending = -1 }, input: () => 32,
      send: (n: number) => { pending = n; return 0 },
      receive: (_first: number, split: number) => {
        if (pending < 0) return -1
        const n = pending
        pending = -1
        request.push(split)
        separate = split
        const bytes = Uint8Array.from({ length: size }, (_, k) => k + n)
        new Uint8Array(memory.buffer, 128, size).set(bytes)
        for (const [i, part] of [bytes.subarray(0, y), bytes.subarray(y, y + c), bytes.subarray(y + c)].entries()) {
          new Uint8Array(memory.buffer, starts[i]!, part.length).set(part)
        }
        return n
      },
      picture: () => separate ? 0 : 128,
      ...(planes && { plane: (i: number) => starts[i] }),
    } }
  }
  vi.stubGlobal('WebAssembly', Object.create(WebAssembly, { Instance: { value: stub } }))
  const packets = [0, 1].map(n => ({ n, key: !n, data: Uint8Array.of(n) }))
  try {
    const readers = packetReaders({} as WebAssembly.Module, new Uint8Array(8), depth === 10, depth, { width: 5, height: 3 })
    const options = { separate: true, gate: () => undefined }
    const luma = readers({ config: { codec: '' }, units: packets, data: async i => packets[i]!.data }, options)
    try {
      const timing = stages()
      let reads = 0
      vi.stubGlobal('performance', { now: () => ++reads })
      const got = await luma.range(0, 0, async (_, data) => {
        expect(data).toEqual(Uint8Array.from({ length: size }, (_, i) => i))
      })
      expect(got.verdict).toBe('frames')
      expect(reads).toBe(0)
      await luma.range(1, 1, async () => {}, timing)
      expect(timing).toMatchObject({ frames: 1, reads: 1, decode: 2 })
      expect(request.splice(0)).toEqual([0, 0])
    } finally { luma.close() }
    const done = Promise.withResolvers<void>()
    const images: Uint8Array[] = []
    const handle = decodeGroup(readers, (out, transfer) => {
      if (out.type === 'error') return done.reject(new Error(out.reason))
      const copy = structuredClone(out, { transfer })
      images.push(copy.data.slice())
      if (out.n === 1) done.resolve()
      else setTimeout(() => handle({ type: 'return', data: copy.data }), 0)
    }, 1)
    handle(packetJob({ first: 0, last: 1, base: 0 }, packets))
    await done.promise
    expect(request).toEqual(planes ? [1, 1] : [0, 0])
    expect(images).toEqual([0, 1].map(n => Uint8Array.from({ length: size }, (_, k) => k + n)))
    expect(memory.buffer.byteLength).toBe(65536)
  } finally { vi.unstubAllGlobals() }
})

it.for(['packet', 'consumer', 'cancel'])('replaces a failed instance only on another read and pools only clean ones (%s)', async (when) => {
  let made = 0
  const Memory = WebAssembly.Memory
  const stub = function () {
    const id = ++made
    const bytes = new Memory({ initial: 1 })
    const picture = new Uint8Array(bytes.buffer, 64, 6)
    let pending = -1
    return { exports: {
      memory: bytes, _initialize() {}, description: () => 16, dimensions: () => 0, start: () => 0,
      reset: () => { pending = -1 }, input: () => 32, picture: () => 64,
      send: (n: number) => {
        if (when === 'packet' && id === 1 && n === 1) return -1
        picture.fill(10 * id + n)
        pending = n
        return 0
      },
      receive: () => { const n = pending; pending = -1; return n },
    } }
  }
  vi.stubGlobal('WebAssembly', Object.create(WebAssembly, { Instance: { value: stub } }))
  const feed = {
    config: { codec: 'avc1', codedWidth: 2, codedHeight: 2 },
    units: [0, 1, 2].map((n) => ({ n, key: n !== 1 })), data: async () => Uint8Array.of(0),
  }
  const gate = Promise.withResolvers<void>(), entered = Promise.withResolvers<void>()
  try {
    const factory = packetReaders({} as WebAssembly.Module, new Uint8Array(8))
    const r = factory(feed, {})
    let borrowed: Uint8Array | undefined
    const attempt = r.range(0, 1, async (n, data) => {
      if (!n) return
      borrowed = data
      if (when === 'consumer') throw new Error('consumer')
      entered.resolve()
      await gate.promise
    })
    if (when === 'cancel') {
      await entered.promise
      await expect(r.range(2, 2, async () => {})).rejects.toThrow(/Overlapping/)
      r.close()
      await expect(attempt).rejects.toMatchObject({ name: 'AbortError' })
      await expect(r.range(2, 2, async () => {})).rejects.toMatchObject({ name: 'AbortError' })
    } else {
      await expect(attempt).rejects.toThrow(when === 'packet' ? /rejected a packet/ : /consumer/)
      await expect(r.range(2, 1, async () => {})).rejects.toThrow(/Invalid video range/)
    }
    expect(made).toBe(1)
    const retry = when === 'cancel' ? factory(feed, {}) : r
    const seen: number[] = []
    const take = async (_n: number, bytes: Uint8Array) => { seen.push(bytes[0]!) }
    await retry.range(2, 2, take)
    expect(made).toBe(2)
    retry.close()
    retry.close()
    const reused = factory(feed, {})
    await reused.range(0, 0, take)
    reused.close()
    expect(seen).toEqual([22, 20])
    expect(made).toBe(2)
    if (when === 'cancel') expect(borrowed?.[0]).toBe(11)
  } finally {
    gate.resolve()
    vi.unstubAllGlobals()
  }
})

it.skipIf(!decoder).for([
  [720, 480, false], [854, 478, false], [1280, 720, true], [3840, 2160, true], [7680, 4320, true],
] as const)('decodes the complete portable picture at %j and checks its size against the track', { timeout: 60_000 }, async ([w, h, hevc]) => {
  const format = hevc ? 'yuv420p10le' : 'yuv420p'
  const matrix = h < 500 ? 'smpte170m' : 'bt709'
  const count = w > 3840 ? 1 : 3
  const data = ffmpeg([
    '-f', 'lavfi', '-i', `testsrc2=s=${w}x${h}:r=24`, '-frames:v', String(count), '-threads', '2', '-preset', 'ultrafast',
    '-c:v', hevc ? 'libx265' : 'libx264', '-pix_fmt', format, '-colorspace', matrix, '-color_range', 'tv',
    '-color_primaries', matrix, '-color_trc', matrix,
    ...(hevc ? ['-x265-params', 'log-level=error:pools=1:frame-threads=2'] : []),
    '-movflags', 'empty_moov+default_base_moof+frag_keyframe', '-f', 'mp4', '-',
  ])
  const bytes = new Uint8Array(data).buffer
  const track = videoTrack(bytes)
  const movie = windowOf(track, 0)
  append(movie, videoSamples(track, bytes, 0), true)
  const { feed } = feedOf(movie, 0, count - 1)!
  const module = await WebAssembly.compile(new Uint8Array(readFileSync(decoder!)))
  const factory = packetReaders(module, track.config.description as Uint8Array, hevc, track.depth)
  const reference = ffmpeg(['-threads', '2', '-i', 'pipe:0', '-pix_fmt', format, '-f', 'rawvideo', '-'], data)
  const length = w * h * (hevc ? 3 : 1.5)
  expect(reference.length).toBe(count * length)
  const reader = factory(feed, {})
  const seen: number[] = []
  let memory = 0
  await reader.range(0, count - 1, async (n, picture) => {
    memory = picture.buffer.byteLength
    expect(picture.byteLength).toBe(length)
    expect(Buffer.compare(picture, reference.subarray(n * length, (n + 1) * length))).toBe(0)
    seen.push(n)
  })
  reader.close()
  expect(seen).toEqual(Array.from({ length: count }, (_, n) => n))
  // A stream that keeps six pictures of this size needs nearly the whole GiB, so none may be allocated beside the decoder's own.
  if (w === 7680) expect(memory).toBeLessThan(2 * length)
  const wrong = packetReaders(module, track.config.description as Uint8Array, hevc, track.depth)(
    { ...feed, config: { ...feed.config, codedWidth: w + 2 } }, {})
  try {
    await expect(wrong.range(0, 0, async () => {})).rejects.toThrow(/dimension/)
  } finally { wrong.close() }
})

it.skipIf(!decoder)('discards partial AVC coefficients when seeking after a rejected slice', async () => {
  const data = ffmpeg([
    '-filter_threads', '1', '-f', 'lavfi', '-i', 'testsrc2=s=426x238:r=24000/1001', '-frames:v', '48',
    '-threads', '1', '-c:v', 'libx264', '-preset', 'fast', '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_range', 'tv',
    '-color_trc', 'bt709', '-color_primaries', 'bt709', '-g', '12', '-bf', '0',
    '-x264-params', 'scenecut=0:open-gop=0:b-adapt=0:ref=4:qp=19:8x8dct=0:cabac=0:weightp=0',
    '-movflags', 'empty_moov+default_base_moof+frag_keyframe', '-f', 'mp4', '-',
  ])
  const reference = ffmpeg(['-threads', '1', '-i', 'pipe:0', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'], data)
  const bytes = new Uint8Array(data).buffer
  const track = videoTrack(bytes), s = windowOf(track, 0)
  const packets = videoSamples(track, bytes, 0)
  const broken = packets[1]!.data, at = Math.floor(broken.length / 4)
  broken.fill(0, at, at + 32)
  append(s, packets, true)
  expect(s.groups[1]!.first).toBe(12)
  const factory = packetReaders(await WebAssembly.compile(new Uint8Array(readFileSync(decoder!))), track.config.description as Uint8Array)
  s.planes = factory
  const reader = factory(feedOf(s, 0, 23)!.feed, {})
  try {
    await expect(reader.range(0, 11, async () => {})).rejects.toThrow(/rejected a packet/)
    let next = 12
    await reader.range(12, 23, async (n, picture) => {
      expect(n).toBe(next++)
      const offset = n * picture.length
      expect(Buffer.compare(picture, reference.subarray(offset, offset + picture.length))).toBe(0)
    })
    expect(next).toBe(24)
  } finally { reader.close() }
})

const openHevc = async () => {
  const movie = ffmpeg([
    '-f', 'lavfi', '-i', 'testsrc2=s=352x240:r=24000/1001', '-frames:v', '72', '-threads', '1',
    '-c:v', 'libx265', '-preset', 'fast', '-pix_fmt', 'yuv420p10le', '-bf', '3', '-g', '12',
    '-x265-params', 'pools=none:frame-threads=1:open-gop=1:b-adapt=0:scenecut=0:log-level=error',
    '-movflags', 'empty_moov+default_base_moof+frag_keyframe', '-f', 'mp4', '-',
  ])
  const reference = ffmpeg(['-threads', '1', '-i', 'pipe:0', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'], movie)
  const bytes = new Uint8Array(movie).buffer
  const track = videoTrack(bytes), s = windowOf(track, 0)
  const readers = packetReaders(await WebAssembly.compile(new Uint8Array(readFileSync(decoder!))),
    track.config.description as Uint8Array, true, 10, { width: 352, height: 240 })
  s.planes = readers
  append(s, videoSamples(track, bytes, 0), true)
  return { s, readers, reference }
}

it.skipIf(!decoder)('drains the first HEVC group before reporting a damaged second key', async () => {
  const { s, readers, reference } = await openHevc()
  const first = s.groups[0]!, second = s.groups[1]!
  const key = second.samples[0]!
  expect(key.n).toBeGreaterThan(second.first)
  key.data = key.data.slice(0, Math.floor(key.data.length / 2))
  const pictures: Uint8Array[] = []
  const problem = Promise.withResolvers<string>()
  const completed = Promise.withResolvers<void>()
  const handle = decodeGroup(readers, (message, transfer) => {
    if (message.type === 'error') return problem.resolve(message.reason)
    const frame = structuredClone(message, { transfer })
    expect(frame.n).toBe(pictures.length)
    pictures.push(frame.data)
    if (pictures.length === second.first) completed.resolve()
  }, 32)
  const job = packetJob({ first: 0, last: second.last, base: 0 }, first.samples.concat(second.samples))
  handle({ ...job, boundary: second.first })
  await expect(Promise.race([completed.promise, problem.promise])).resolves.toBeUndefined()
  handle({ type: 'continue' })
  expect(await problem.promise).toMatch(/rejected a packet/)
  expect(pictures).toHaveLength(first.samples.length)
  const bytes = 352 * 240 * 3
  for (const [n, picture] of pictures.entries()) {
    expect(Buffer.compare(picture, reference.subarray(n * bytes, (n + 1) * bytes))).toBe(0)
  }
})

it.skipIf(!decoder)('keeps the required open HEVC group when trimming a display job', async () => {
  const { s, readers, reference } = await openHevc()
  const g = s.groups[3]!, previous = s.groups[2]!
  const { feed, samples, base } = feedOf(s, s.groups[1]!.samples[0]!.n, 71)!
  expect(base).toBeGreaterThan(0)
  expect(previous.samples[0]!.n).toBeGreaterThan(previous.first)
  expect(g.samples[0]!.n).toBeGreaterThan(g.first)
  for (const first of [g.first, g.samples[0]!.n]) {
    const start = first === g.first ? previous.first : g.first
    const jobs: Extract<Command, { type: 'decode' }>[] = []
    const spawn = () => {
      const worker = {
        terminate() {}, onmessage: (_e: unknown) => {},
        postMessage(m: Command, transfer: Transferable[]) {
          const copy = structuredClone(m, { transfer })
          if (copy.type === 'decode') jobs.push(copy)
          handle(copy)
        },
      }
      const handle = decodeGroup(readers, (m, transfer) => worker.onmessage({ data: structuredClone(m, { transfer }) }), 2)
      return worker as unknown as Worker
    }
    const r = displayReader(spawn, base, samples, g.last, readers)(feed, {})
    let next = first
    try {
      await r.range(first - base, g.last - base, async (n, picture) => {
        expect(n + base).toBe(next)
        const offset = next++ * 352 * 240 * 3
        expect(Buffer.compare(picture, reference.subarray(offset, offset + 352 * 240 * 3))).toBe(0)
      })
    } finally { r.close() }
    expect(next).toBe(g.last + 1)
    expect(jobs).toHaveLength(1)
    expect(jobs[0]!.base).toBe(start)
    expect(jobs[0]!.index).toHaveLength(2 * (g.last - start + 1) + 1)
  }
})

it.skipIf(!decoder).for(['seek', 'reuse'] as const)('discards queued HEVC pictures on %s between reordered frames', { timeout: 30_000 }, async (reset) => {
  const data = ffmpeg([
    '-f', 'lavfi', '-i', 'testsrc2=s=352x240:r=24000/1001', '-frames:v', '10', '-threads', '1',
    '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le', '-bf', '3', '-g', '5',
    '-x265-params', 'pools=none:frame-threads=1:open-gop=0:b-adapt=0:scenecut=0:log-level=error',
    '-movflags', 'empty_moov+default_base_moof+frag_keyframe', '-f', 'mp4', '-',
  ])
  const reference = ffmpeg(['-threads', '1', '-i', 'pipe:0', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'], data)
  const bytes = new Uint8Array(data).buffer
  const track = videoTrack(bytes)
  const movie = windowOf(track, 0)
  append(movie, videoSamples(track, bytes, 0), true)
  const { feed } = feedOf(movie, 0, 9)!
  const factory = packetReaders(await WebAssembly.compile(new Uint8Array(readFileSync(decoder!))),
    track.config.description as Uint8Array, true, track.depth)
  const seen: number[] = []
  const take = async (n: number, picture: Uint8Array) => {
    const size = 352 * 240 * 3
    expect(Buffer.compare(picture, reference.subarray(n * size, (n + 1) * size))).toBe(0)
    seen.push(n)
  }
  // Decoding the second key releases pictures 3 and 4 together. Leave 4 unread.
  let reader = factory(feed, {})
  try {
    await reader.range(0, 3, take)
    if (reset === 'reuse') {
      reader.close()
      reader = factory(feed, {})
    }
    await reader.range(0, 1, take)
    expect(seen).toEqual([0, 1, 2, 3, 0, 1])
  } finally { reader.close() }
})

it.skipIf(!decoder)('discards damaged HEVC preroll but refuses a requested picture that lacks a reference', { timeout: 30_000 }, async () => {
  const data = ffmpeg([
    '-f', 'lavfi', '-i', 'testsrc2=s=352x240:r=24000/1001', '-frames:v', '20', '-threads', '1',
    '-c:v', 'libx265', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p10le', '-bf', '0', '-g', '8',
    '-x265-params', 'pools=none:frame-threads=1:scenecut=0:open-gop=0:log-level=error',
    '-movflags', 'empty_moov+default_base_moof+frag_keyframe', '-f', 'mp4', '-',
  ])
  const reference = ffmpeg(['-threads', '1', '-i', 'pipe:0', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-'], data)
  const bytes = new Uint8Array(data).buffer
  const track = videoTrack(bytes)
  const packets = videoSamples(track, bytes, 0).filter((_, i) => i !== 11)
  expect(packets[8]!.key && packets[15]!.key).toBe(true)
  // Hide the last key from the seek index. Reaching it requires consuming
  // the preceding group, which is missing picture 11.
  const window = (base: number) => ({
    config: track.config, data: async (i: number) => packets[i + base]!.data,
    stamps: packets.slice(base).map((p) => Math.round(p.time * 1e6)),
    units: packets.slice(base).map((_, n) => ({ n, key: n === 0 || n + base === 8 })),
  })
  const feed = window(8)
  const factory = packetReaders(await WebAssembly.compile(new Uint8Array(readFileSync(decoder!))),
    track.config.description as Uint8Array, true, track.depth)
  const seen: number[] = []
  const take = async (n: number, picture: Uint8Array) => {
    seen.push(n)
    const at = (n < 3 ? n + 8 : n + 9) * picture.length
    expect(Buffer.compare(picture, reference.subarray(at, at + picture.length))).toBe(0)
  }
  const reader = factory(feed, {})
  try {
    await reader.range(7, 10, take)
    expect(seen.splice(0)).toEqual([7, 8, 9, 10])
    await expect(reader.range(0, 6, take)).rejects.toThrow('The video decoder rejected a picture.')
    expect(seen.splice(0)).toEqual([0, 1, 2])
    await reader.range(7, 10, take)
    expect(seen).toEqual([7, 8, 9, 10])
  } finally { reader.close() }

  for (const first of [3, 7]) {
    const rolling = factory(window(0), {})
    try {
      await rolling.range(0, 7, async () => {})
      rolling.slide!(feed, 8)
      seen.length = 0
      if (first === 3) {
        await expect(rolling.range(first, first, take)).rejects.toThrow('The video decoder rejected a picture.')
        expect(seen).toEqual([])
      } else {
        await rolling.range(first, 10, take)
        expect(seen).toEqual([7, 8, 9, 10])
      }
    } finally { rolling.close() }
  }
})

it.skipIf(!decoder).for(['AVC', 'HEVC'] as const)('the portable %s decoder agrees with native FFmpeg across B frames, resets and seeks', { timeout: 60_000 }, async (name) => {
  const hevc = name === 'HEVC'
  const format = hevc ? 'yuv420p10le' : 'yuv420p'
  const frameBytes = I420_BYTES * (hevc ? 2 : 1)
  const data = ffmpeg([
    '-f', 'lavfi', '-i', 'testsrc2=s=1920x1080:r=24000/1001', '-frames:v', '16', '-threads', '2', '-g', '8', '-bf', '3',
    '-c:v', hevc ? 'libx265' : 'libx264', '-pix_fmt', format, '-colorspace', 'bt709', '-color_range', 'tv',
    ...(hevc ? ['-preset', 'ultrafast', '-x265-params', 'log-level=error:pools=1:frame-threads=2:scenecut=0:open-gop=1'] : []),
    '-movflags', 'empty_moov+default_base_moof+frag_keyframe', '-f', 'mp4', '-',
  ])
  const reference = ffmpeg(['-threads', '2', '-i', 'pipe:0', '-map', '0:v:0', '-fps_mode', 'passthrough', '-pix_fmt', format, '-f', 'rawvideo', '-'], data)
  const bytes = new Uint8Array(data).buffer
  const track = videoTrack(bytes)
  expect(track.depth).toBe(hevc ? 10 : 8)
  const w = windowOf(track, 0)
  const module = await WebAssembly.compile(new Uint8Array(readFileSync(decoder!)))
  const factory = packetReaders(module, track.config.description as Uint8Array, hevc, track.depth)
  w.planes = factory
  const hash = (b: Uint8Array) => createHash('sha256').update(b).digest('hex')
  const seen: number[] = []
  const take = async (n: number, b: Uint8Array) => {
    expect(hash(b)).toEqual(hash(reference.subarray(n * frameBytes, (n + 1) * frameBytes)))
    seen.push(n)
  }
  const packets = videoSamples(track, bytes, 0)
  const secondKey = packets.findIndex((p, i) => i > 0 && p.key)
  expect(secondKey).toBeGreaterThan(0)
  append(w, packets.slice(0, secondKey + 1))
  expect(w.groups).toHaveLength(1)
  expect(w.next).toBe(secondKey)
  expect(ready(w, w.groups[0]!)).toBe(true)
  const early = factory(feedOf(w, 0, secondKey - 1)!.feed, {})
  await early.range(0, secondKey - 1, take)
  early.close()
  expect(seen.splice(0)).toEqual(Array.from({ length: secondKey }, (_, n) => n))
  append(w, packets.slice(secondKey + 1), true)
  expect(w.next).toBe(16)
  expect(w.groups).toHaveLength(2)
  const { feed } = feedOf(w, 0, 15)!
  expect(feed.units.some((u, i) => u.n !== i)).toBe(true)
  const first = factory(feed, {})
  await first.range(0, 7, take)
  await first.range(8, 15, take)
  await first.range(2, 3, take)
  first.close()
  // Simulate one slow receive per picture. Every turn must still let work
  // through, and no run of nested timers should build up.
  const turns = factory(feed, {})
  let now = 0, timer = 0, posted = 0
  const clock = vi.spyOn(performance, 'now').mockImplementation(() => now)
  const Channel = MessageChannel
  vi.stubGlobal('MessageChannel', function () { posted++; return new Channel() })
  const schedule = setTimeout
  vi.stubGlobal('setTimeout', (callback: () => void, delay: number) => {
    if (delay === 0) timer++
    return schedule(callback, delay)
  })
  try {
    await turns.range(0, 15, async () => { now += 9 })
    expect(timer + posted).toBe(15)
    expect(posted).toBe(7)
  } finally {
    turns.close()
    vi.unstubAllGlobals()
    clock.mockRestore()
  }
  const again = factory(feed, {})
  await again.range(11, 12, take)
  again.close()
  expect(seen).toEqual([...Array.from({ length: 16 }, (_, n) => n), 2, 3, 11, 12])
  const fetched: number[] = []
  const step = factory({ ...feed, data: (i) => { fetched.push(i); return feed.data(i) } }, {})
  for (let n = 0; n < 16; n++) await step.range(n, n, take)
  expect(fetched).toEqual(feed.units.map((_, i) => i))
  await step.range(0, 0, take)
  expect(fetched[16]).toBe(0)
  step.close()
  // Some of the packets already sent for the next group are still waiting inside the decoder.
  // Rebase those pictures without replaying the keyframe or losing their presentation order.
  const start = feedOf(w, 0, 15, true)!
  const next = feedOf(w, w.groups[1]!.samples[0]!.n, 15, true)!
  const asks: number[] = []
  const counted = (d: typeof start) => ({ ...d.feed, data: (i: number) => {
    asks.push(i + d.base)
    return d.feed.data(i)
  } })
  const reusable = factory(counted(start), {})
  const split = Math.max(next.base, 10)
  seen.splice(0)
  await reusable.range(0, split, take)
  expect(next.base).toBeGreaterThan(0)
  const changed = counted(next)
  changed.stamps = changed.stamps!.map((v, i) => i ? v : v + 1)
  expect(() => reusable.slide!(changed, next.base)).toThrow(/lookahead/)
  reusable.slide!(counted(next), next.base)
  await reusable.range(split + 1 - next.base, 15 - next.base, (n, b) => take(n + next.base, b))
  expect(asks).toEqual(feed.units.map((_, i) => i))
  expect(seen).toEqual(feed.units.map((_, i) => i))
  const key = next.feed.units[0]!.n
  await reusable.range(key, key, (n, b) => take(n + next.base, b))
  expect(seen.at(-1)).toBe(key + next.base)
  reusable.close()
  let separate = 0
  const worker: typeof factory = (feed, options) => factory(feed, {
    ...options, onPlanes: (...args) => { separate++; return options.onPlanes!(...args) },
  })
  for (const [i, group] of w.groups.entries()) {
    const previous = group.samples[0]!.n > group.first ? w.groups[i - 1] : undefined
    const packets = previous ? previous.samples.concat(group.samples) : group.samples
    const got: string[] = []
    await new Promise<void>((resolve, reject) => {
      const handle = decodeGroup(worker, (out) => {
        if (out.type === 'error') { reject(new Error(out.reason)); return }
        got.push(hash(out.data))
        handle({ type: 'return', data: out.data })
        if (out.n === group.last) resolve()
      }, 1)
      handle(packetJob({ first: group.first, last: group.last, base: previous?.first ?? group.first }, packets))
    })
    expect(got).toEqual(group.times.map((_, j) => {
      const at = (group.first + j) * frameBytes
      return hash(reference.subarray(at, at + frameBytes))
    }))
  }
  // AVC stores 1088 rows here. The visible 1080 rows end before chroma begins.
  if (!hevc) {
    expect(WebAssembly.Module.exports(module)).toContainEqual({ name: 'plane', kind: 'function' })
    expect(separate).toBe(16)
  }
  await expect(again.range(0, 0, take)).rejects.toMatchObject({ name: 'AbortError' })
  const held = factory(feed, { gate: () => new Promise(() => {}) })
  const blocked = held.range(0, 0, take)
  held.close()
  await expect(blocked).rejects.toMatchObject({ name: 'AbortError' })
})
