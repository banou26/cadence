import { describe, expect, it, vi } from 'vite-plus/test'
import { createHash } from 'node:crypto'
import { verifyClip } from './corpus.ts'

import { hevcCodec, videoSamples, videoTrack } from '../../src/stream/mp4.ts'
import { append, windowOf } from '../../src/stream/window.ts'

const bytes = (...values: number[]) => Uint8Array.from(values)
const u32 = (...values: number[]) => bytes(...values.flatMap((x) => [x >>> 24, x >>> 16, x >>> 8, x]))
const join = (...parts: Uint8Array[]) => bytes(...parts.flatMap((x) => [...x]))
const ascii = (s: string) => new TextEncoder().encode(s)
const box = (name: string, ...parts: Uint8Array[]) =>
  join(u32(8 + parts.reduce((n, a) => n + a.length, 0)), ascii(name), ...parts)
const pad = (n: number) => new Uint8Array(n)

const identity = u32(65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
const init = (codec = 'avc1', width = 1920, extra = pad(0), matrix = identity, version = 0, height = 1080, displayWidth = width,
  header = box('avcC', bytes(1, 100, 0, 40, 255, 225, 0, 1, 103, 1, 0, 1, 104)), multiplexed = true) => {
  const entry = box(codec, pad(24), u32((width << 16) + height), pad(50), header, extra)
  const table = box('stbl', box('stsd', u32(0, 1), entry))
  const handler = (kind: string) => box('hdlr', pad(8), ascii(kind))
  const media = box('mdia', box('mdhd', u32(0x1000000), pad(16), u32(90_000)), handler('vide'), box('minf', table))
  const video = box('trak', box('tkhd', u32(version << 24), pad(version ? 16 : 8), u32(3),
    pad(version ? 28 : 24), matrix, u32(displayWidth << 16, height << 16)), media)
  const audio = box('trak', box('mdia', handler('soun')))
  return box('moov', multiplexed ? audio : pad(0), video, box('mvex', box('trex', u32(0, 3, 1, 3750, 6, 0x1010000)))).buffer
}

const sample = (kind: number, value: number) => bytes(0, 0, 0, 2, kind, value)
const fragment = (offset = 0, count = 3, hevc?: number, shifts = [0, 3750, -3750], multiplexed = true) => {
  const header = box('tfhd', u32(0x20038, 3, 3750, 6, 0x1010000))
  const t = box('tfdt', u32(0x1000000, 0, 900000))
  const moof = (n: number) => box('moof',
    multiplexed ? box('traf', box('tfhd', u32(0x20000, 2))) : pad(0),
    box('traf', header, t, box('trun', u32(0x1000805, count, n, 0x2000000, ...shifts))),
  )
  return join(moof(moof(0).length + 8 + offset), box('mdat', sample(hevc === undefined ? 101 : hevc << 1, 10), sample(65, 12), sample(1, 11)))
}

it('requires video alone in the reference and video samples in every declared fragment', () => {
  const video = new Uint8Array(init('avc1', 1920, pad(0), identity, 0, 1080, 1920, undefined, false))
  const part = fragment(0, 3, undefined, undefined, false)
  const verify = (header: Uint8Array, ...parts: Uint8Array[]) => {
    const data = join(header, ...parts)
    const shot = { type: 'shot' as const, start: 10, end: 10 + 2 / 24 + 1 / 24, converted: false,
      reason: 'still', outputs: 0, held: 0, heldOutputs: [] }
    verifyClip({
      id: 'test', sha256: createHash('sha256').update(data).digest('hex'),
      initBytes: header.length, sizes: parts.map(p => p.length), pts: 0, decoder: 'webcodecs', shots: [shot],
      final: { revision: 1, decisions: [shot], plans: [] },
    }, data)
  }
  expect(() => verify(video, part)).not.toThrow()
  expect(() => verify(new Uint8Array(init()), part)).toThrow(/track/i)
  expect(() => verify(video, fragment())).toThrow(/track/i)
  expect(() => verify(join(video, part), part)).toThrow(/initialization/i)
  expect(() => verify(video, join(new Uint8Array(init()), part))).toThrow(/initialization/i)
  expect(() => verify(video, part, box('free', pad(12)))).toThrow(/samples/i)
  const empty = fragment(0, 0, undefined, [], false)
  expect(() => verify(video, join(part, empty))).toThrow(/samples/i)
  expect(() => verify(video, join(empty, part))).toThrow(/samples/i)
  expect(() => verify(video, part, box('moof', box('traf', box('tfhd', u32(0x20000, 2)))))).toThrow(/track/i)
})

describe('the fragments passed to MediaSource', () => {
  it('reads video configuration and track defaults independently of the audio track', () => {
    const original = init()
    const track = videoTrack(original)
    expect(track).toMatchObject({
      id: 3, timescale: 90000, lengthSize: 4, defaults: { duration: 3750, size: 6, flags: 0x1010000 },
      config: { codec: 'avc1.640028', codedWidth: 1920, codedHeight: 1080, hardwareAcceleration: 'prefer-software' },
    })
    new Uint8Array(original).fill(0)
    expect((track.config.description as Uint8Array)[1]).toBe(100)
  })

  it('accepts an upright square-pixel track with limited range BT.709 or unspecified HD colour', () => {
    for (const spec of [1, 2]) {
      const details = join(box('pasp', u32(10, 10)), box('colr', ascii('nclx'), bytes(0, spec, 0, spec, 0, spec, 0)))
      expect(videoTrack(init('avc1', 1920, details, identity, 1)).id).toBe(3)
    }
  })

  it('keeps the actual picture dimensions for either track header version', () => {
    for (const [w, h] of [[640, 480], [854, 480], [1280, 720], [1440, 1080], [3840, 2160], [720, 1280], [641, 479]] as const) {
      for (const v of [0, 1]) {
        expect(videoTrack(init('avc1', w, pad(0), identity, v, h)).config).toMatchObject({ codedWidth: w, codedHeight: h })
      }
    }
  })

  it('distinguishes the storage and display of anamorphic BT.601 SD video', () => {
    const tags = join(box('pasp', u32(8, 9)), box('colr', ascii('nclx'), bytes(0, 6, 0, 6, 0, 6, 0)))
    for (const display of [640, 720]) {
      const t = videoTrack(init('avc1', 720, tags, identity, 0, 480, display))
      expect(t.config).toMatchObject({ codedWidth: 720, codedHeight: 480, displayAspectWidth: 720, displayAspectHeight: 540 })
    }
    expect(videoTrack(init('avc1', 720, box('pasp', u32(16, 15)), identity, 1, 576)).config)
      .toMatchObject({ codedWidth: 720, codedHeight: 576, displayAspectWidth: 768, displayAspectHeight: 576 })
  })

  it('reads the codec, depth and random access points of a 10 bit HEVC track', () => {
    const parts = [bytes(1, 2, 32, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 120, 240, 0, 252, 253, 250, 250, 0, 0, 15, 1), bytes(32, 0, 1, 0, 2, 64, 1)]
    const hevc = videoTrack(init('hvc1', 1920, pad(0), identity, 0, 1080, 1920, box('hvcC', ...parts)))
    expect(hevc).toMatchObject({ depth: 10, lengthSize: 4, config: { codec: 'hev1.2.4.L120.90' } })
    expect(hevcCodec(bytes(1, 0x61, 0x60, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 93))).toBe('hev1.A1.6.H93.90')
    const kinds = (type: number) => videoSamples(hevc, fragment(0, 3, type).buffer, 0).map((s) => [s.key, s.open])
    expect(kinds(19)[0]).toEqual([true, undefined])
    expect(kinds(20)[0]).toEqual([true, undefined])
    expect(kinds(21)[0]).toEqual([true, true])
    expect(kinds(1)[0]).toEqual([false, undefined])
    const cra = fragment(0, 3, 21, [7500, -3750, -3750]).buffer
    const sought = windowOf(hevc, 10)
    append(sought, videoSamples(hevc, cra, 0), true)
    expect(sought.bytes).toBe(6)
    expect(sought.groups[0]!.samples[0]!.data.buffer.byteLength).toBe(6)
    const continuous = videoSamples(hevc, cra, 0, false)
    expect(new Set(continuous.map((p) => p.data.buffer)).size).toBe(1)
    expect(continuous.map((p) => p.data[5])).toEqual([10, 12, 11])
  })

  it('leaves rotated, cropped, invalid, protected and HDR pictures to the host', () => {
    const rotated = u32(0, 65536, 0, -65536, 0, 0, 1080 << 16, 0, 1 << 30)
    expect(() => videoTrack(init('avc1', 1920, pad(0), rotated))).toThrow()
    for (const detail of [
      box('clap', pad(32)), box('pasp', u32(0, 0)), box('sinf', pad(8)),
      box('colr', ascii('nclx'), bytes(0, 1, 0, 1, 0, 1, 128)), box('colr', ascii('nclc'), bytes(0, 1, 0, 1, 0, 9)),
      box('colr', ascii('nclx'), bytes(0, 9, 0, 16, 0, 9, 0)), box('colr', ascii('prof'), pad(20)),
    ]) expect(() => videoTrack(init('avc1', 1920, detail))).toThrow()
    const later = box('avcC', bytes(2, 100, 0, 40, 255, 225, 0))
    expect(() => videoTrack(init('avc1', 1920, pad(0), identity, 0, 1080, 1920, later))).toThrow(/unknown AVC configuration/)
  })

  it('keeps decode order, signed composition offsets, the player offset and independent bytes', () => {
    const original = fragment()
    const result = videoSamples(videoTrack(init()), original.buffer, -10)
    expect(result.map((s) => s.key)).toEqual([true, false, false])
    expect(result.map((s) => Math.round(s.time * 24))).toEqual([0, 2, 1])
    expect(original.at(-1)).toBe(11)
    original.fill(0)
    expect(result.map((s) => s.data.at(-1))).toEqual([10, 12, 11])
  })

  it('keeps contiguous video in one buffer per group with no container bytes', () => {
    const track = videoTrack(init())
    const samples = videoSamples(track, openGop(49, 24, IDR), 0)
    const s = windowOf(track, 0)
    append(s, samples, true)
    const stores = s.groups.map((g) => g.samples[0]!.data.buffer)
    expect(new Set(stores).size).toBe(3)
    for (const [i, g] of s.groups.entries()) {
      expect(g.samples.every((x) => x.data.buffer === stores[i])).toBe(true)
      expect(stores[i]!.byteLength).toBe(g.bytes)
      expect(g.samples.map((x) => x.data)).toEqual(g.samples.map((_, n) => n ? P : IDR))
    }
  })

  it('reads multiple movie fragments and sample runs, with a continuous data offset', () => {
    const moof = (n: number) => box('moof', box('traf', box('tfhd', u32(0x20000, 3)), box('tfdt', u32(0, 45000)),
      box('trun', u32(0x701, 1, n, 3750, 6, 0x2000000)), box('trun', u32(0, 1))))
    const run = join(moof(moof(0).length + 8), box('mdat', sample(65, 4), sample(1, 5)))
    const r = videoSamples(videoTrack(init()), join(fragment(), run).buffer, -0.5)
    expect(r.map((s) => s.data.at(-1))).toEqual([10, 12, 11, 4, 5])
    expect(r.at(-2)).toMatchObject({ time: 0, key: false })
    expect(r.at(-1)!.time).toBeCloseTo(1 / 24)
    const stores = [...new Set(r.map((x) => x.data.buffer))]
    expect(stores.map((b) => b.byteLength)).toEqual([18, 12])
  })

  it('confines each run to one payload and allows new offsets in either direction', () => {
    const track = videoTrack(init())
    const a = box('mdat', sample(1, 1), sample(1, 2))
    const b = join(u32(1), ascii('mdat'), u32(0, 28), sample(1, 3), sample(1, 4))
    const moof = (at: number, count: number, shift: number) => box('moof', box('traf',
      box('tfhd', u32(0x20000, 3)), box('tfdt', u32(0, 0)),
      box('trun', u32(1, 2, at + a.length + 16)),
      box('trun', u32(1, 0, -1)),
      box('trun', u32(1, count, at + 8 + shift))))
    const at = moof(0, 0, 0).length
    const input = (count: number, shift: number) => join(moof(at, count, shift), a, b).buffer
    expect(videoSamples(track, input(2, 0), 0).map((s) => s.data.at(-1))).toEqual([3, 4, 1, 2])
    for (const data of [input(3, 0), input(2, 1), input(1, -1)]) {
      const copy = vi.spyOn(data, 'slice')
      expect(() => videoSamples(track, data, 0)).toThrow(/Incomplete video sample/)
      expect(copy).not.toHaveBeenCalled()
    }
  })

  it('inherits a signed offset to an earlier payload through an empty run', () => {
    const payload = box('mdat', sample(1, 11), sample(1, 12))
    const moof = (offset: number) => box('moof', box('traf',
      box('tfhd', u32(0x20000, 3)), box('tfdt', u32(0, 0)),
      box('trun', u32(1, 0, offset)), box('trun', u32(0, 2))))
    const read = (offset: number) => videoSamples(videoTrack(init()), join(payload, moof(offset)).buffer, 0)
    expect(read(-12).map((s) => s.data.at(-1))).toEqual([11, 12])
    for (const offset of [-13, -11]) expect(() => read(offset)).toThrow(/Incomplete video sample/)
  })

  it('copies no payload before validating the last movie fragment of an append', () => {
    const bad = join(fragment(), fragment(-1)).buffer
    const copy = vi.spyOn(bad, 'slice')
    expect(() => videoSamples(videoTrack(init()), bad, 0)).toThrow(/Incomplete video sample/)
    expect(copy).not.toHaveBeenCalled()
  })

  it('rejects another format, a partial box, and a run outside media data', () => {
    expect(() => videoTrack(init('encv'))).toThrow(/H.264/)
    expect(() => videoTrack(init('avc1', 0))).toThrow(/dimension/)
    expect(() => videoTrack(init('avc1', 60000, pad(0), identity, 0, 60000))).toThrow(/dimension/)
    expect(() => videoTrack(init('avc1', 720, box('pasp', u32(8, 9)), identity, 0, 480, 800))).toThrow(/display/)
    expect(() => videoTrack(init().slice(0, -1))).toThrow()
    const track = videoTrack(init())
    for (const data of [fragment(1), fragment(-1), fragment(0, 7000), u32(1, 0, 0xffffffff, 10)]) {
      expect(() => videoSamples(track, data.buffer, 0)).toThrow()
    }
    expect(videoSamples(track, box('free', pad(8)).buffer, 0)).toEqual([])
  })
})

// Length-prefixed NAL units (lengthSize 4).
const nal = (...unit: number[]) => join(u32(unit.length), bytes(...unit))
const IDR = nal(0x65, 0x88, 0x84)
// x264 --open-gop: a non-IDR I picture led by a recovery point SEI (payloadType 6, recovery_frame_cnt 0,
// exact_match 1), marked as a sync sample by the muxer.
const RECOVERY = join(nal(0x06, 0x06, 0x01, 0xc8, 0x80), nal(0x21, 0x88, 0x84))
const P = nal(0x41, 0x9a, 0x02)

/** One IDR, then a sync sample every `keyint` pictures that is a recovery point I picture (or an IDR), 24 fps,
 * no B frames. */
const openGop = (count: number, keyint: number, key = RECOVERY) => {
  const samples = Array.from({ length: count }, (_, i) =>
    i === 0 ? { data: IDR, flags: 0x2000000 } : i % keyint ? { data: P, flags: 0x1010000 } : { data: key, flags: 0x2000000 })
  const tfhd = box('tfhd', u32(0x20008, 3, 3750))
  const tfdt = box('tfdt', u32(0x1000000, 0, 0))
  const moof = (offset: number) => box('moof', box('traf', tfhd, tfdt,
    box('trun', u32(0x601, count, offset, ...samples.flatMap((x) => [x.data.length, x.flags])))))
  return join(moof(moof(0).length + 8), box('mdat', ...samples.map((x) => x.data))).buffer
}

// TODAY'S LIMIT (library README, Scope of this alpha): H.264 needs an IDR picture at least every 480 frames
// (20 seconds at 24 fps). Open-GOP H.264 stays original and the host gets `original` with the reason below,
// or, in a run that starts after a seek, no event at all. Starting a
// decode at a picture that is not an IDR needs real files on every decoder first. Turn these round then.
describe('open-GOP H.264, a stated limit of this alpha', () => {
  it('reads only IDR pictures as random access points, not recovery point I pictures', () => {
    const result = videoSamples(videoTrack(init()), openGop(49, 24), 0)
    expect(result.map((x) => Math.round(x.time * 24))).toEqual(Array.from({ length: 49 }, (_, i) => i))
    expect(result.filter((x) => x.key).map((x) => Math.round(x.time * 24))).toEqual([0])
  })

  it('ends the run as the original after twenty seconds without another IDR picture', () => {
    const track = videoTrack(init())
    const s = windowOf(track, 0)
    expect(() => append(s, videoSamples(track, openGop(500, 24), 0))).toThrow('No usable random access point in twenty seconds.')
    expect(s.groups).toEqual([])
    // The same film with an IDR picture every second closes its groups.
    const closed = windowOf(track, 0)
    append(closed, videoSamples(track, openGop(500, 24, IDR), 0))
    expect(closed.groups.length).toBeGreaterThan(10)
  })

  it('waits without an event in a run that starts after a seek past the only IDR picture', () => {
    const track = videoTrack(init())
    const s = windowOf(track, 1)
    // 599 pictures after the first IDR: recovery points and P pictures only. Nothing is kept and nothing throws.
    append(s, videoSamples(track, openGop(600, 24), 0).slice(1))
    expect(s.groups).toEqual([])
    expect(s.pending).toEqual([])
  })
})
