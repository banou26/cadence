/// <reference types="node" />
import { existsSync, openSync, readFileSync, readSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vite-plus/test'

import type { Bytes } from '../../src/play/mkv.ts'

import { indexOf, laces } from '../../src/play/mkv.ts'
import { ascOf, opusSamples, startOf, trackOf } from '../../src/play/track.ts'

const size = (n: number) => [0x10, (n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff]
const el = (id: number[], body: number[]) => [...id, ...size(body.length), ...body]
const uint = (id: number[], v: number) => el(id, [(v >> 8) & 0xff, v & 0xff])
const text = (id: number[], s: string) => el(id, [...new TextEncoder().encode(s)])
const f64 = (id: number[], v: number) => { const b = new DataView(new ArrayBuffer(8)); b.setFloat64(0, v); return el(id, [...new Uint8Array(b.buffer)]) }
const bytesOf = (b: Uint8Array): Bytes => ({ size: b.length, read: async (o, n) => b.slice(o, o + n) })

// An Opus packet of one 20 ms CELT frame (TOC 0xfc: config 31, stereo, code 0) and its filler
const opus = (fill: number, n: number) => [0xfc, ...Array.from({ length: n - 1 }, () => fill)]
const OPUS_HEAD = [0x4f, 0x70, 0x75, 0x73, 0x48, 0x65, 0x61, 0x64, 1, 2, 0x38, 1, 0x80, 0xbb, 0, 0, 0, 0, 0]

const audioTrack = (number: number, opts: { def?: number, name?: string, lang?: string, codec?: string, priv?: number[] }) => el([0xae], [
  ...uint([0xd7], number), ...uint([0x83], 2), ...text([0x86], opts.codec ?? 'A_OPUS'), ...el([0x63, 0xa2], opts.priv ?? OPUS_HEAD),
  ...(opts.def === undefined ? [] : uint([0x88], opts.def)), ...(opts.name ? text([0x53, 0x6e], opts.name) : []),
  ...(opts.lang ? text([0x22, 0xb5, 0x9c], opts.lang) : []),
  ...el([0x56, 0xaa], [0x63, 0x2e, 0xa0]), ...el([0x56, 0xbb], [0x04, 0xc4, 0xb4, 0x00]),
  ...el([0xe1], [...f64([0xb5], 48000), ...uint([0x9f], 2)]),
])
// a block on track `t`, `rel` ms after its cluster, its flags and its bytes after the flags
const block = (t: number, rel: number, flags: number, data: number[]) => [0x80 | t, (rel >> 8) & 0xff, rel & 0xff, flags, ...data]

const made = () => {
  const video = el([0xae], [...uint([0xd7], 1), ...uint([0x83], 1), ...text([0x86], 'V_MPEG4/ISO/AVC'), ...el([0x63, 0xa2], [1, 0x64, 0, 0x28, 0xff, 0xe1, 0, 0])])
  const a = opus(1, 5), b = opus(2, 300), c = opus(3, 7), d = opus(4, 4)
  const cluster = el([0x1f, 0x43, 0xb6, 0x75], [
    ...uint([0xe7], 0),
    ...el([0xa3], block(1, 0, 0x80, [9, 9])),
    // track 3 (not the default) laced: never read as the sound
    ...el([0xa3], block(3, 0, 0x80, [9])),
    // Xiph lacing: three frames, sizes 5 and 300 (255 + 45), the last the rest
    ...el([0xa3], block(2, 0, 0x82, [2, 5, 255, 45, ...a, ...b, ...c])),
    // EBML lacing: 4, then 7 as the difference +3 (one byte: 0x80 | (3 + 63)), then the rest
    ...el([0xa3], block(2, 60, 0x86, [2, 0x84, 0x80 | 66, ...d, ...c, ...a])),
    // fixed lacing: two frames of 4 bytes
    ...el([0xa3], block(2, 120, 0x84, [1, ...d, ...d])),
    // a block group with its DiscardPadding before its block: 2.5 ms dropped from the end
    ...el([0xa0], [...el([0x75, 0xa2], [0x26, 0x25, 0xa0]), ...el([0xa1], block(2, 160, 0, a))]),
  ])
  const tracks = el([0x16, 0x54, 0xae, 0x6b], [...video, ...audioTrack(3, { def: 0, name: 'commentary', lang: 'eng' }), ...audioTrack(2, { lang: 'jpn', name: 'main' })])
  const segment = el([0x18, 0x53, 0x80, 0x67], [...el([0x15, 0x49, 0xa9, 0x66], el([0x2a, 0xd7, 0xb1], [0x0f, 0x42, 0x40])), ...tracks, ...cluster])
  return { file: Uint8Array.from([...el([0x1a, 0x45, 0xdf, 0xa3], [0x42, 0x86, 0x81, 0x01]), ...segment]), a, b, c, d }
}

describe('the sound\'s track in a made Matroska file', () => {
  it('lists every audio track, picks the default one, splits its laced blocks and counts each packet\'s samples', async () => {
    const { file, a, b, c, d } = made()
    const index = await indexOf(bytesOf(file))
    expect(index.audio.map((x) => [x.number, x.default, x.language, x.name, x.rate, x.channels])).toEqual([[3, false, 'eng', 'commentary', 48000, 2], [2, true, 'jpn', 'main', 48000, 2]])
    expect(index.audio[1]).toMatchObject({ delay: 6_500_000, preroll: 80_000_000 })
    const frames = index.sound!.frames
    expect(index.sound!.track.number).toBe(2)
    const got = frames.map((f) => Array.from(file.slice(f.offset, f.offset + f.size)))
    expect(got).toEqual([a, b, c, d, c, a, d, d, a])
    expect(frames.map((f) => f.lace)).toEqual([0, 1, 2, 0, 1, 2, 0, 1, 0])
    expect(frames.map((f) => f.discard)).toEqual([undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, 2_500_000])
    const t = trackOf(index)!
    expect(t.config).toMatchObject({ codec: 'opus', sampleRate: 48000, numberOfChannels: 2 })
    // the first packet at minus the pre-skip (312), each 960 after the one before; the last trims 120 samples
    expect(t.packets.map((p) => p.sample)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8].map((i) => i * 960 - 312))
    expect(t.packets.at(-1)!.trim).toBe(120)
    expect(t.jumps).toBe(0)
    expect(t.preroll).toBe(24000)
    expect(startOf(t, 0)).toBe(0)
    expect(startOf(t, 24000 + 1000)).toBe(1)
    expect(startOf(t, 1e9)).toBe(8)
  })

  it('reads the three lacings by their own rules', () => {
    expect(laces(Uint8Array.from([2, 255, 0, 3]), 0x82, 1 + 3 + 300)).toEqual([{ at: 4, size: 255 }, { at: 259, size: 3 }, { at: 262, size: 42 }])
    // EBML: 300 as a two byte size (0x41 0x2c), then -2 (0x80 | (63 - 2))
    expect(laces(Uint8Array.from([2, 0x41, 0x2c, 0x80 | 61]), 0x86, 4 + 300 + 298 + 10)).toEqual([{ at: 4, size: 300 }, { at: 304, size: 298 }, { at: 602, size: 10 }])
    expect(laces(Uint8Array.from([3]), 0x84, 1 + 40)).toEqual([0, 1, 2, 3].map((i) => ({ at: 1 + 10 * i, size: 10 })))
    expect(laces(Uint8Array.from([]), 0x80, 12)).toEqual([{ at: 0, size: 12 }])
    expect(() => laces(Uint8Array.from([2]), 0x84, 1 + 40)).toThrow()
  })

  it('counts an Opus packet\'s samples from its TOC: SILK, hybrid and CELT frames, one, two or many', () => {
    expect(opusSamples(0xfc, 0)).toBe(960)
    expect(opusSamples(0x00, 0)).toBe(480)
    expect(opusSamples((3 << 3) | 1, 0)).toBe(5760)
    expect(opusSamples((13 << 3) | 2, 0)).toBe(1920)
    expect(opusSamples((16 << 3) | 3, 0x85)).toBe(600)
    expect(opusSamples((30 << 3) | 3, 0x03)).toBe(1440)
  })

  it('reads an AudioSpecificConfig: LC at 44.1 and 48 kHz, HE-AAC by explicit SBR', () => {
    expect(ascOf(Uint8Array.from([0x12, 0x10]))).toEqual({ aot: 2, core: 44100, out: 44100 })
    expect(ascOf(Uint8Array.from([0x11, 0x90]))).toEqual({ aot: 2, core: 48000, out: 48000 })
    // object type 5, core 24 kHz (index 6), 2 channels, extension rate 48 kHz (index 3), then LC (2)
    expect(ascOf(Uint8Array.from([0x2b, 0x11, 0x88, 0x00]))).toEqual({ aot: 5, core: 24000, out: 48000 })
  })

  it('re-anchors at a packet missing (20 ms), never at a block time rounded to the ms (check-sound1)', async () => {
    const { file } = made()
    const index = await indexOf(bytesOf(file))
    const shift = (from: number, ms: number) => ({ ...index, sound: { ...index.sound!, frames: index.sound!.frames.map((f, i) => (i >= from ? { ...f, time: f.time + ms } : f)) } })
    // block 120 ms starts a block of its own (lace 0): 20 ms later, as if one Opus packet were not in the file
    const gap = trackOf(shift(6, 20))!
    expect(gap.jumps).toBe(1)
    expect(gap.packets[6]!.sample).toBe(140 * 48 - 312)
    const rounded = trackOf(shift(6, 1))!
    expect(rounded.jumps).toBe(0)
    expect(rounded.packets[6]!.sample).toBe(6 * 960 - 312)
  })

  it('reads a negative DiscardPadding as negative, and trims nothing by it (check-sound1)', async () => {
    const { file } = made()
    // the block group's DiscardPadding, 2.5 ms (0x2625a0), made -2.5 ms in the same three bytes (0xd9da60)
    const at = file.findIndex((_, i) => file[i] === 0x75 && file[i + 1] === 0xa2 && file[i + 6] === 0x26 && file[i + 7] === 0x25 && file[i + 8] === 0xa0)
    expect(at).toBeGreaterThan(0)
    const neg = file.slice()
    neg.set([0xd9, 0xda, 0x60], at + 6)
    const index = await indexOf(bytesOf(neg))
    expect(index.sound!.frames.at(-1)!.discard).toBe(-2_500_000)
    expect(trackOf(index)!.packets.at(-1)!.trim).toBe(0)
  })

  it('re-anchors the count where the block times jump (a gap in the stream), and says when a codec is not played', async () => {
    const { file } = made()
    const index = await indexOf(bytesOf(file))
    const gap = { ...index, sound: { ...index.sound!, frames: index.sound!.frames.map((f, i) => (i >= 6 ? { ...f, time: f.time + 500 } : f)) } }
    const t = trackOf(gap)!
    expect(t.jumps).toBe(1)
    expect(t.packets[6]!.sample).toBe((120 + 500) * 48 - 312)
    const ac3 = trackOf({ ...index, sound: { ...index.sound!, track: { ...index.sound!.track, codec: 'A_AC3' } } })!
    expect(ac3.config).toBeUndefined()
    expect(ac3.why).toMatch(/AC3/)
  })
})

// The track of three real episodes, Opus 48 kHz, AAC 44.1 and 48 kHz ($CADENCE_GOLDEN/<name>.mkv, links to the files),
// against what ffmpeg demuxes and decodes of it (tools/sound.py into $CADENCE_GOLDEN/sound/): every packet's bytes,
// and each packet's first sample against the count of the samples ffmpeg decodes before it. Skipped without them.
const GOLDEN = process.env.CADENCE_GOLDEN ?? ''
const diskBytes = (path: string): Bytes => {
  const fd = openSync(path, 'r')
  return {
    size: statSync(path).size,
    read: async (offset, length) => {
      const out = new Uint8Array(length)
      let got = 0
      while (got < length) {
        const n = readSync(fd, out, got, length - got, offset + got)
        if (!n) break
        got += n
      }
      return out.subarray(0, got)
    },
  }
}

describe.for(['ep', 'ys', 'lh'])('the sound\'s track of the episode %s', (name) => {
  const have = !!GOLDEN && existsSync(join(GOLDEN, `${name}.mkv`)) && existsSync(join(GOLDEN, 'sound', `${name}.json`))
  it.skipIf(!have)('gives every packet ffmpeg gives, byte for byte, each at the sample ffmpeg\'s decode puts it', async () => {
    const want = JSON.parse(readFileSync(join(GOLDEN, 'sound', `${name}.json`), 'utf8')) as { sizes: number[], frames: number[], rate: number, channels: number, samples: number }
    const file = diskBytes(join(GOLDEN, `${name}.mkv`))
    const t = trackOf(await indexOf(file))!
    expect(t.config).toBeDefined()
    expect(t.rate).toBe(want.rate)
    expect(t.channels).toBe(want.channels)
    expect(t.jumps).toBe(0)
    expect(t.packets.map((p) => p.size)).toEqual(want.sizes)
    const all = readFileSync(join(GOLDEN, 'sound', `${name}-packets.bin`))
    let at = 0, differing = 0
    for (const p of t.packets) {
      const got = await file.read(p.offset, p.size)
      if (!all.subarray(at, at + p.size).equals(got)) differing++
      at += p.size
    }
    expect(differing).toBe(0)
    // ffmpeg's first frame is the first packet less what the decoder drops of it (the pre-skip); every packet after
    // starts where the samples decoded before it end
    let sum = 0, misplaced = 0
    for (let i = 1; i < t.packets.length; i++) {
      sum += want.frames[i - 1]!
      if (t.packets[i]!.sample !== sum) misplaced++
    }
    expect(misplaced).toBe(0)
    const last = t.packets.at(-1)!
    expect(last.sample + last.samples - last.trim).toBe(want.samples)
  }, 300_000)
})
