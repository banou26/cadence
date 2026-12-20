import { describe, expect, it } from 'vite-plus/test'

import type { Index } from '../../src/play/mkv.ts'

import { acceptsNative, nativeRecord } from '../../src/analyse/measured.ts'
import { plainOf } from '../../src/play/mkv.ts'
import { parse, stringify } from '../../src/record/index.ts'

// A file the page does not know (wire1): no record given, no reference analysis of its name. It plays as the original,
// every frame at its own time: a record with no shot, its rate read from the video's own block times.

const indexAt = (fps: number, count: number, scale = 1_000_000): Index => ({
  codec: 'V_MPEG4/ISO/AVC', priv: new Uint8Array(0), width: 1920, height: 1080, scale, audio: [],
  // presentation times rounded to the track's ticks, in decode order (B frames: not sorted; the last frame's time the
  // largest, as in a file)
  blocks: Array.from({ length: count }, (_, i) => ({ offset: i, size: 1, time: Math.round(((i % 3 === 1 && i + 1 < count ? i + 1 : i % 3 === 2 ? i - 1 : i) * 1e9) / fps / scale), key: i % 48 === 0 })),
})

describe('the record of a file played as the original', () => {
  it('reads the timing of a feature-length file without passing every block as an argument', () => {
    const index = indexAt(24, 200_000)
    const record = plainOf(index, 'movie.mkv')
    expect(record.media.frames).toBe(200_000)
    expect(record.fpsIn).toEqual([24, 1])
  })

  it('its rate from the mean frame time: 23.976, 24, 25 and 29.97 told apart on ms ticks', () => {
    expect(plainOf(indexAt(24000 / 1001, 34092), 'a.mkv').fpsIn).toEqual([24000, 1001])
    expect(plainOf(indexAt(24, 34092), 'a.mkv').fpsIn).toEqual([24, 1])
    expect(plainOf(indexAt(25, 2000), 'a.mkv').fpsIn).toEqual([25, 1])
    expect(plainOf(indexAt(30000 / 1001, 2000), 'a.mkv').fpsIn).toEqual([30000, 1001])
    // none near: the mean itself, in thousandths of a frame a second
    expect(plainOf(indexAt(23, 2000), 'a.mkv').fpsIn).toEqual([23000, 1000])
  })
  it('no shot, every frame of the file, its size; outputs at two and a half times the rate; parse takes it', () => {
    const r = plainOf(indexAt(24000 / 1001, 1000), 'mine.mkv')
    expect(r.shots).toEqual([])
    expect(r.media).toEqual({ name: 'mine.mkv', first: 0, frames: 1000, size: [1080, 1920] })
    expect(r.fpsOut).toEqual([60000, 1001])
    expect(plainOf(indexAt(25, 100), 'b').fpsOut).toEqual([125, 2])
    expect(parse(stringify(r))).toEqual(r)
  })
})

describe('an empty record for analysis from the file', () => {
  const file = (rate = 24000 / 1001) => ({ ...indexAt(rate, 1000), priv: Uint8Array.of(1, 100, 0, 40) })
  it.for([24, 24000 / 1001])('starts from the video alone, in decode order at %s fps', (rate) => {
    const r = nativeRecord(file(rate), 'movie.mkv')!
    expect(r.shots).toEqual([])
    expect(r.attempts).toBe(0)
    expect(r.policy).toMatchObject({ fill: 'own', edge: 'skip', edge_deep: 8, held_share: 0.5 })
    expect(r.media).toEqual({ name: 'movie.mkv', first: 0, frames: 1000, size: [1080, 1920] })
    expect(r.decode).toMatchObject({ codec: 'avc1.640028', hardware: false })
    expect(parse(stringify(r))).toEqual(r)
    expect(acceptsNative(r, 'avc1.640028', true)).toBe(true)
    expect(acceptsNative(r, 'avc1.640028', false)).toBe(false)
    expect(acceptsNative(r, 'avc1.64001f', true)).toBe(false)
    for (const commit of ['i420-v6', 'i420-v8', 'i420-v9', 'i420-v10', 'i420-v11']) {
      const earlier = { ...r, made: { ...r.made, commit } }
      expect(acceptsNative(earlier, 'avc1.640028', true)).toBe(false)
    }
  })

  it('recognises a complete decimal 23.976 fps index and rejects a later clock change', () => {
    const x = { ...indexAt(23.976, 35_000), priv: file().priv }
    const result = nativeRecord(x, 'movie.mkv')
    expect(result?.fpsIn).toEqual([24000, 1001])
    x.blocks[34_998]!.time = Math.round(34_998 * 1001 / 24)
    expect(nativeRecord(x, 'movie.mkv')).toBeUndefined()
  })

  it('preserves the actual sample dimensions in a local record at different sizes', () => {
    for (const [width, height] of [[640, 480], [1280, 720], [720, 1280], [3840, 2160]] as const) {
      const r = nativeRecord({ ...file(), width, height }, 'movie.mkv')!
      expect(r?.media.size).toEqual([height, width])
      expect(parse(stringify(r))).toEqual(r)
    }
  })

  it('leaves other codecs, invalid dimensions, rates and untrustworthy timestamps at source timing', () => {
    const x = file()
    for (const index of [file(25), file(30), { ...x, width: 0 }, { ...x, height: NaN }, { ...x, codec: 'V_MPEGH/ISO/HEVC' },
      { ...x, priv: new Uint8Array(0) }, { ...x, blocks: [] }, { ...x, scale: 0 }]) {
      expect(nativeRecord(index, 'x')).toBeUndefined()
    }
    for (const time of [0, Number.NaN, 99999, x.blocks[6]!.time + 8]) {
      const index = file()
      index.blocks[6]!.time = time
      expect(nativeRecord(index, 'x')).toBeUndefined()
    }
  })
})
