import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test'

import type { Page } from 'playwright'

import { existsSync } from 'node:fs'

import { call, openHarness, writeResult } from './rig.ts'

// The sound (sound1) in the rig, which is muted and renders every context to no device: the default track of two
// episodes of different codecs decoded in a worker as the player decodes it, each sample held to ffmpeg's decode of
// the same track ($CADENCE_GOLDEN/sound/<name>.f32 by tools/sound.py; ep.mkv and ys.mkv links to the files).

const GOLDEN = process.env.CADENCE_GOLDEN ?? ''

let page: Page
let close: () => Promise<void>

beforeAll(async () => {
  for (const file of ['ep.mkv', 'ys.mkv', 'sound/ep.f32', 'sound/ys.f32']) {
    if (!existsSync(`${GOLDEN}/${file}`)) throw new Error(`${file} is missing from $CADENCE_GOLDEN: the .mkv are links to the episodes, sound/ is tools/sound.py's`)
  }
  ({ page, close } = await openHarness())
})
afterAll(async () => close?.())

type Place = { place: number, first: number, at: number, gaps: number, worst: number, snr: number, lag: number, samples: number, stats: { errors: string[] } }

describe('the sound decoded in a worker', () => {
  // Opus by libopus on both sides: equal to float rounding from a seek too, given half a second of pre-roll (the
  // file's 80 ms left up to 7e-3 in the first tenth of a second); AAC by ffmpeg's decoder on both sides: equal
  it.for([
    ['ep', 'Opus', [0, 300.5, 1000.25], 1e-5],
    ['ys', 'AAC', [0, 412.3, 1200.7], 1e-6],
  ] as const)('gives %s\'s %s samples as ffmpeg decodes them, 10 s at three places, each at its sample', async ([name, _codec, places, tolerance]) => {
    const r = await call(page, 'soundSamples', [`${name}.mkv`, name, [...places], 10], 300_000) as { error?: string, jumps: number, results: Place[] }
    writeResult(`sound-samples-${name}.json`, r)
    expect(r.error).toBeUndefined()
    expect(r.jumps).toBe(0)
    for (const p of r.results) {
      expect(p.samples).toBe(10 * (name === 'ep' ? 48000 : 44100))
      expect(p.first).toBe(p.at)
      expect(p.gaps).toBe(0)
      expect(p.stats.errors).toEqual([])
      expect(p.worst).toBeLessThan(tolerance)
      expect(p.snr).toBeGreaterThan(100)
    }
  })
})

describe('the sound through its output', () => {
  // every sample the worklet gave, tapped after it, at the sample the output said it played at that frame: a sample
  // missing or doubled anywhere misplaces every one after it
  it.for([
    ['ep', 1000.25, 1e-5, { every: 1000, ms: 200 }],
    ['ys', 412.3, 1e-6, undefined],
  ] as const)('plays %s for a minute paused ten times, each sample as ffmpeg decodes it, silence between', async ([name, from, tolerance, block]) => {
    const r = await call(page, 'soundJoins', [{ file: `${name}.mkv`, name, from, seconds: 60, pauses: 10, hold: 250, tolerance, block }], 300_000)
    const stats = r.stats as { errors: string[], jumps: number }
    writeResult(`sound-joins-${name}.json`, r)
    expect(r.failure).toBeUndefined()
    expect(stats.errors).toEqual([])
    expect(stats.jumps).toBe(0)
    expect(r.spans).toBe(11)
    expect(r.compared).toBeGreaterThan(59 * (name === 'ep' ? 48000 : 44100))
    expect(r.over).toBe(0)
    expect(r.worst).toBeLessThan(tolerance)
    expect(r.loud).toBe(0)
    expect(r.underruns).toBe(0)
    expect(r.resumes).toHaveLength(10)
    for (const [stopped, resumed, underrun] of r.resumes) {
      expect(resumed).toBe(stopped)
      expect(underrun).toBe(false)
    }
    if (block) expect(r.blocks).toBeGreaterThanOrEqual(55)
  })
})
